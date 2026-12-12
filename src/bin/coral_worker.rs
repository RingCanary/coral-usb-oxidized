use coral_usb_oxidized::{
    CoralEngine, DenseOverride, EngineConfig, EngineError, EngineStatus, ModelSpec, PreparedModel,
    SetupProfile,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::env;
use std::error::Error;
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const FRAME_MAGIC: &[u8; 4] = b"CRL1";
const MAX_HEADER_BYTES: usize = 64 * 1024;
const DEFAULT_MAX_PAYLOAD_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ManifestFile {
    version: u32,
    models: HashMap<String, ManifestModelEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ManifestModelEntry {
    file: String,
    input_bytes: usize,
    wire_output_bytes: usize,
    output_bytes: usize,
    #[serde(default)]
    package_index: Option<usize>,
    #[serde(default)]
    execution_index: Option<usize>,
    #[serde(default)]
    expected_event_tag: Option<u8>,
    #[serde(default)]
    description: Option<String>,
}

impl ManifestModelEntry {
    fn spec(&self) -> ModelSpec {
        ModelSpec {
            input_bytes: self.input_bytes,
            wire_output_bytes: self.wire_output_bytes,
            output_bytes: self.output_bytes,
            package_index: self.package_index,
            execution_index: self.execution_index,
            expected_event_tag: self.expected_event_tag,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct DenseSpecReq {
    dtype: String,
    rows: usize,
    cols: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct RequestHeader {
    #[serde(default)]
    id: u64,
    op: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    template: Option<String>,
    #[serde(default)]
    tflite_bytes: Option<usize>,
    #[serde(default)]
    input_bytes: Option<usize>,
    #[serde(default)]
    wire_output_bytes: Option<usize>,
    #[serde(default)]
    output_bytes: Option<usize>,
    #[serde(default)]
    package_index: Option<usize>,
    #[serde(default)]
    execution_index: Option<usize>,
    #[serde(default)]
    expected_event_tag: Option<u8>,
    #[serde(default)]
    dense: Option<DenseSpecReq>,
    #[serde(default)]
    count: Option<usize>,
    #[serde(default)]
    replace: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
struct DeviceInfoJson {
    bus: u8,
    address: u8,
    vid_pid: String,
    runtime: bool,
}

#[derive(Debug, Clone, Serialize)]
struct ModelInfoJson {
    name: String,
    input_bytes: usize,
    wire_output_bytes: usize,
    output_bytes: usize,
    cached: bool,
    resident: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ResponseHeader {
    id: u64,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    op: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_us: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fnv1a64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    online: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resident: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    active_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    device: Option<DeviceInfoJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    invocations: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_switches: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    recoveries: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    models: Option<Vec<ModelInfoJson>>,
}

impl ResponseHeader {
    fn ok(id: u64, op: &str) -> Self {
        Self {
            id,
            ok: true,
            op: Some(op.to_string()),
            version: None,
            code: None,
            phase: None,
            index: None,
            message: None,
            count: None,
            output_bytes: None,
            elapsed_us: None,
            fnv1a64: None,
            online: None,
            resident: None,
            active_model: None,
            device: None,
            generation: None,
            invocations: None,
            model_switches: None,
            recoveries: None,
            models: None,
        }
    }

    fn err(id: u64, code: &str, message: impl Into<String>) -> Self {
        Self {
            id,
            ok: false,
            op: None,
            version: None,
            code: Some(code.to_string()),
            phase: None,
            index: None,
            message: Some(message.into()),
            count: None,
            output_bytes: None,
            elapsed_us: None,
            fnv1a64: None,
            online: None,
            resident: None,
            active_model: None,
            device: None,
            generation: None,
            invocations: None,
            model_switches: None,
            recoveries: None,
            models: None,
        }
    }

    fn from_engine_error(id: u64, err: &EngineError) -> Self {
        let mut resp = Self::err(id, err.code(), err.to_string());
        resp.phase = err.phase().map(|p| p.as_str().to_string());
        resp.index = err.batch_index();
        resp
    }

    fn attach_status(&mut self, status: &EngineStatus, active_model: Option<&String>) {
        self.online = Some(status.online);
        self.resident = Some(status.resident);
        self.active_model = active_model.cloned();
        self.device = status.device.map(|d| DeviceInfoJson {
            bus: d.bus,
            address: d.address,
            vid_pid: format!("{:04x}:{:04x}", d.vendor_id, d.product_id),
            runtime: d.is_runtime(),
        });
        self.generation = Some(status.generation);
        self.invocations = Some(status.invocations);
        self.model_switches = Some(status.model_switches);
        self.recoveries = Some(status.recoveries);
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn validate_safe_basename(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name == "."
        || name == ".."
        || name.contains("..")
    {
        return Err(format!("unsafe manifest filename '{}'", name));
    }
    Ok(())
}

fn read_frame<R: Read>(
    reader: &mut R,
    max_payload_bytes: usize,
) -> io::Result<Option<(Vec<u8>, Vec<u8>)>> {
    let mut prefix = [0u8; 16];
    let mut read_so_far = 0usize;
    while read_so_far < prefix.len() {
        let n = reader.read(&mut prefix[read_so_far..])?;
        if n == 0 {
            if read_so_far == 0 {
                return Ok(None);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated frame prefix",
            ));
        }
        read_so_far += n;
    }

    if &prefix[0..4] != FRAME_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid frame magic {:02x?}", &prefix[0..4]),
        ));
    }

    let header_len = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as usize;
    let payload_len_u64 = u64::from_le_bytes([
        prefix[8], prefix[9], prefix[10], prefix[11], prefix[12], prefix[13], prefix[14],
        prefix[15],
    ]);

    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "header_len {} out of bounds (1..={})",
                header_len, MAX_HEADER_BYTES
            ),
        ));
    }
    let payload_len = usize::try_from(payload_len_u64).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidData, "payload_len exceeds usize::MAX")
    })?;
    if payload_len > max_payload_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "payload_len {} exceeds max_payload_bytes {}",
                payload_len, max_payload_bytes
            ),
        ));
    }

    let mut header = vec![0u8; header_len];
    reader.read_exact(&mut header)?;
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader.read_exact(&mut payload)?;
    }

    Ok(Some((header, payload)))
}

fn write_frame<W: Write>(
    writer: &mut W,
    header: &ResponseHeader,
    payload: &[u8],
) -> io::Result<()> {
    let header_bytes = serde_json::to_vec(header)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    let header_len = u32::try_from(header_bytes.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "response header too large"))?;
    let payload_len = payload.len() as u64;

    writer.write_all(FRAME_MAGIC)?;
    writer.write_all(&header_len.to_le_bytes())?;
    writer.write_all(&payload_len.to_le_bytes())?;
    writer.write_all(&header_bytes)?;
    if !payload.is_empty() {
        writer.write_all(payload)?;
    }
    writer.flush()
}

trait InferenceBackend {
    fn load(&mut self, model: Arc<PreparedModel>) -> Result<(), EngineError>;
    fn invoke_batch(&mut self, inputs: &[u8], count: usize) -> Result<Vec<u8>, EngineError>;
    fn reset(&mut self) -> Result<(), EngineError>;
    fn status(&self) -> EngineStatus;
}

impl InferenceBackend for CoralEngine {
    fn load(&mut self, model: Arc<PreparedModel>) -> Result<(), EngineError> {
        CoralEngine::load(self, model)
    }

    fn invoke_batch(&mut self, inputs: &[u8], count: usize) -> Result<Vec<u8>, EngineError> {
        CoralEngine::invoke_batch(self, inputs, count)
    }

    fn reset(&mut self) -> Result<(), EngineError> {
        CoralEngine::reset(self)
    }

    fn status(&self) -> EngineStatus {
        CoralEngine::status(self)
    }
}

struct WorkerState<B: InferenceBackend> {
    backend: B,
    models_dir: Option<PathBuf>,
    manifest: HashMap<String, ManifestModelEntry>,
    cached_models: HashMap<String, Arc<PreparedModel>>,
    active_model: Option<String>,
}

impl<B: InferenceBackend> WorkerState<B> {
    fn new(
        backend: B,
        models_dir: Option<PathBuf>,
        manifest: HashMap<String, ManifestModelEntry>,
    ) -> Self {
        Self {
            backend,
            models_dir,
            manifest,
            cached_models: HashMap::new(),
            active_model: None,
        }
    }

    fn read_manifest_model_bytes(
        &self,
        name: &str,
    ) -> Result<(Vec<u8>, ManifestModelEntry), String> {
        let entry = self
            .manifest
            .get(name)
            .ok_or_else(|| format!("unknown manifest model '{}'", name))?
            .clone();
        validate_safe_basename(&entry.file)?;
        let dir = self
            .models_dir
            .as_ref()
            .ok_or_else(|| "models_dir not configured".to_string())?;
        let path = dir.join(&entry.file);
        let bytes =
            fs::read(&path).map_err(|err| format!("failed to read {}: {}", path.display(), err))?;
        Ok((bytes, entry))
    }

    fn ensure_prepared(&mut self, name: &str) -> Result<Arc<PreparedModel>, (String, String)> {
        if let Some(m) = self.cached_models.get(name) {
            return Ok(Arc::clone(m));
        }
        let (bytes, entry) = self
            .read_manifest_model_bytes(name)
            .map_err(|msg| ("unknown_model".to_string(), msg))?;
        let prepared = PreparedModel::from_tflite(&bytes, entry.spec(), None)
            .map_err(|err| (err.code().to_string(), err.to_string()))?;
        let arc = Arc::new(prepared);
        self.cached_models
            .insert(name.to_string(), Arc::clone(&arc));
        Ok(arc)
    }

    fn handle_request(
        &mut self,
        req: RequestHeader,
        payload: &[u8],
    ) -> (ResponseHeader, Vec<u8>, bool) {
        let id = req.id;
        match req.op.as_str() {
            "ping" => {
                let mut resp = ResponseHeader::ok(id, "ping");
                resp.version = Some("CRL1");
                (resp, Vec::new(), false)
            }
            "status" => {
                let mut resp = ResponseHeader::ok(id, "status");
                let st = self.backend.status();
                if !st.resident {
                    self.active_model = None;
                }
                resp.attach_status(&st, self.active_model.as_ref());
                (resp, Vec::new(), false)
            }
            "models" => {
                let mut list = Vec::new();
                let mut seen = std::collections::BTreeSet::new();
                for (name, entry) in &self.manifest {
                    seen.insert(name.clone());
                    list.push(ModelInfoJson {
                        name: name.clone(),
                        input_bytes: entry.input_bytes,
                        wire_output_bytes: entry.wire_output_bytes,
                        output_bytes: entry.output_bytes,
                        cached: self.cached_models.contains_key(name),
                        resident: self.active_model.as_deref() == Some(name.as_str()),
                        description: entry.description.clone(),
                    });
                }
                for (name, prepared) in &self.cached_models {
                    if seen.contains(name) {
                        continue;
                    }
                    let spec = prepared.spec();
                    list.push(ModelInfoJson {
                        name: name.clone(),
                        input_bytes: spec.input_bytes,
                        wire_output_bytes: spec.wire_output_bytes,
                        output_bytes: spec.output_bytes,
                        cached: true,
                        resident: self.active_model.as_deref() == Some(name.as_str()),
                        description: Some("dynamic".to_string()),
                    });
                }
                list.sort_by(|a, b| a.name.cmp(&b.name));
                let mut resp = ResponseHeader::ok(id, "models");
                resp.models = Some(list);
                (resp, Vec::new(), false)
            }
            "load" => {
                let Some(model_name) = req.model.clone() else {
                    return (
                        ResponseHeader::err(id, "invalid_request", "load requires 'model'"),
                        Vec::new(),
                        false,
                    );
                };
                if !req.replace.unwrap_or(true) && self.cached_models.contains_key(&model_name) {
                    return (
                        ResponseHeader::err(
                            id,
                            "model_exists",
                            format!("model '{}' already exists", model_name),
                        ),
                        Vec::new(),
                        false,
                    );
                }

                let (tflite_slice, owned_template, base_spec, weights_slice) =
                    if let Some(template_name) = req.template.as_deref() {
                        match self.read_manifest_model_bytes(template_name) {
                            Ok((bytes, entry)) => (None, Some(bytes), Some(entry.spec()), payload),
                            Err(msg) => {
                                return (
                                    ResponseHeader::err(id, "unknown_template", msg),
                                    Vec::new(),
                                    false,
                                );
                            }
                        }
                    } else {
                        let tflite_len = req.tflite_bytes.unwrap_or(payload.len());
                        if tflite_len == 0 || tflite_len > payload.len() {
                            return (
                                ResponseHeader::err(
                                    id,
                                    "invalid_request",
                                    format!(
                                        "invalid tflite_bytes {} for payload length {}",
                                        tflite_len,
                                        payload.len()
                                    ),
                                ),
                                Vec::new(),
                                false,
                            );
                        }
                        (
                            Some(&payload[..tflite_len]),
                            None,
                            None,
                            &payload[tflite_len..],
                        )
                    };

                let tflite_bytes: &[u8] = match (tflite_slice, owned_template.as_deref()) {
                    (Some(s), _) => s,
                    (None, Some(s)) => s,
                    _ => unreachable!(),
                };

                let spec = if let Some(mut s) = base_spec {
                    if let Some(v) = req.input_bytes {
                        s.input_bytes = v;
                    }
                    if let Some(v) = req.wire_output_bytes {
                        s.wire_output_bytes = v;
                    }
                    if let Some(v) = req.output_bytes {
                        s.output_bytes = v;
                    }
                    if req.package_index.is_some() {
                        s.package_index = req.package_index;
                    }
                    if req.execution_index.is_some() {
                        s.execution_index = req.execution_index;
                    }
                    if req.expected_event_tag.is_some() {
                        s.expected_event_tag = req.expected_event_tag;
                    }
                    s
                } else {
                    let (Some(input_bytes), Some(output_bytes)) =
                        (req.input_bytes, req.output_bytes)
                    else {
                        return (
                            ResponseHeader::err(
                                id,
                                "invalid_request",
                                "load without template requires input_bytes and output_bytes",
                            ),
                            Vec::new(),
                            false,
                        );
                    };
                    let wire_output_bytes = req.wire_output_bytes.unwrap_or(output_bytes);
                    ModelSpec {
                        input_bytes,
                        wire_output_bytes,
                        output_bytes,
                        package_index: req.package_index,
                        execution_index: req.execution_index,
                        expected_event_tag: req.expected_event_tag,
                    }
                };

                let i8_buf: Vec<i8>;
                let dense_override = if let Some(dense) = req.dense {
                    match dense.dtype.as_str() {
                        "u8" => Some(DenseOverride::U8 {
                            rows: dense.rows,
                            cols: dense.cols,
                            data: weights_slice,
                        }),
                        "i8" => {
                            i8_buf = weights_slice.iter().map(|&b| b as i8).collect();
                            Some(DenseOverride::I8 {
                                rows: dense.rows,
                                cols: dense.cols,
                                data: &i8_buf,
                            })
                        }
                        other => {
                            return (
                                ResponseHeader::err(
                                    id,
                                    "invalid_request",
                                    format!("unsupported dense dtype '{}', expected u8|i8", other),
                                ),
                                Vec::new(),
                                false,
                            );
                        }
                    }
                } else {
                    if !weights_slice.is_empty() {
                        return (
                            ResponseHeader::err(
                                id,
                                "invalid_request",
                                format!(
                                    "unexpected {} trailing payload bytes without dense spec",
                                    weights_slice.len()
                                ),
                            ),
                            Vec::new(),
                            false,
                        );
                    }
                    None
                };

                let started = Instant::now();
                let prepared = match PreparedModel::from_tflite(tflite_bytes, spec, dense_override)
                {
                    Ok(p) => Arc::new(p),
                    Err(err) => {
                        return (
                            ResponseHeader::from_engine_error(id, &err),
                            Vec::new(),
                            false,
                        );
                    }
                };
                self.cached_models
                    .insert(model_name.clone(), Arc::clone(&prepared));
                if let Err(err) = self.backend.load(prepared) {
                    self.active_model = None;
                    return (
                        ResponseHeader::from_engine_error(id, &err),
                        Vec::new(),
                        false,
                    );
                }
                self.active_model = Some(model_name);
                let mut resp = ResponseHeader::ok(id, "load");
                resp.elapsed_us = Some(started.elapsed().as_micros() as u64);
                let st = self.backend.status();
                resp.attach_status(&st, self.active_model.as_ref());
                (resp, Vec::new(), false)
            }
            "select" => {
                let Some(model_name) = req.model.clone() else {
                    return (
                        ResponseHeader::err(id, "invalid_request", "select requires 'model'"),
                        Vec::new(),
                        false,
                    );
                };
                let prepared = match self.ensure_prepared(&model_name) {
                    Ok(p) => p,
                    Err((code, msg)) => {
                        return (ResponseHeader::err(id, &code, msg), Vec::new(), false);
                    }
                };
                let started = Instant::now();
                if let Err(err) = self.backend.load(prepared) {
                    self.active_model = None;
                    return (
                        ResponseHeader::from_engine_error(id, &err),
                        Vec::new(),
                        false,
                    );
                }
                self.active_model = Some(model_name);
                let mut resp = ResponseHeader::ok(id, "select");
                resp.elapsed_us = Some(started.elapsed().as_micros() as u64);
                let st = self.backend.status();
                resp.attach_status(&st, self.active_model.as_ref());
                (resp, Vec::new(), false)
            }
            "invoke" => {
                let model_name = match req.model.clone().or_else(|| self.active_model.clone()) {
                    Some(m) => m,
                    None => {
                        return (
                            ResponseHeader::err(
                                id,
                                "not_resident",
                                "invoke requires 'model' when no model is resident",
                            ),
                            Vec::new(),
                            false,
                        );
                    }
                };
                let prepared = match self.ensure_prepared(&model_name) {
                    Ok(p) => p,
                    Err((code, msg)) => {
                        return (ResponseHeader::err(id, &code, msg), Vec::new(), false);
                    }
                };
                let spec = prepared.spec();
                let count = req.count.unwrap_or(1);

                if let Err(err) = self.backend.load(prepared) {
                    self.active_model = None;
                    return (
                        ResponseHeader::from_engine_error(id, &err),
                        Vec::new(),
                        false,
                    );
                }
                self.active_model = Some(model_name);

                let started = Instant::now();
                match self.backend.invoke_batch(payload, count) {
                    Ok(out) => {
                        let elapsed_us = started.elapsed().as_micros() as u64;
                        let mut resp = ResponseHeader::ok(id, "invoke");
                        resp.count = Some(count);
                        resp.output_bytes = Some(spec.output_bytes);
                        resp.elapsed_us = Some(elapsed_us);
                        resp.fnv1a64 = Some(format!("0x{:016x}", fnv1a64(&out)));
                        let st = self.backend.status();
                        resp.attach_status(&st, self.active_model.as_ref());
                        (resp, out, false)
                    }
                    Err(err) => {
                        let st = self.backend.status();
                        if !st.resident {
                            self.active_model = None;
                        }
                        let mut resp = ResponseHeader::from_engine_error(id, &err);
                        resp.attach_status(&st, self.active_model.as_ref());
                        (resp, Vec::new(), false)
                    }
                }
            }
            "unload" => {
                let Some(model_name) = req.model.clone() else {
                    return (
                        ResponseHeader::err(id, "invalid_request", "unload requires 'model'"),
                        Vec::new(),
                        false,
                    );
                };
                self.cached_models.remove(&model_name);
                let resp = ResponseHeader::ok(id, "unload");
                (resp, Vec::new(), false)
            }
            "reset" => {
                let started = Instant::now();
                match self.backend.reset() {
                    Ok(()) => {
                        self.active_model = None;
                        let mut resp = ResponseHeader::ok(id, "reset");
                        resp.elapsed_us = Some(started.elapsed().as_micros() as u64);
                        let st = self.backend.status();
                        resp.attach_status(&st, None);
                        (resp, Vec::new(), false)
                    }
                    Err(err) => {
                        self.active_model = None;
                        (
                            ResponseHeader::from_engine_error(id, &err),
                            Vec::new(),
                            false,
                        )
                    }
                }
            }
            "shutdown" => {
                let resp = ResponseHeader::ok(id, "shutdown");
                (resp, Vec::new(), true)
            }
            other => (
                ResponseHeader::err(id, "unknown_op", format!("unknown op '{}'", other)),
                Vec::new(),
                false,
            ),
        }
    }
}

fn serve_stream<R: Read, W: Write, B: InferenceBackend>(
    mut reader: R,
    mut writer: W,
    worker: &mut WorkerState<B>,
    max_payload_bytes: usize,
) -> io::Result<bool> {
    while let Some((header_bytes, payload)) = read_frame(&mut reader, max_payload_bytes)? {
        let req: RequestHeader = match serde_json::from_slice(&header_bytes) {
            Ok(v) => v,
            Err(err) => {
                let resp = ResponseHeader::err(0, "invalid_json", err.to_string());
                write_frame(&mut writer, &resp, &[])?;
                continue;
            }
        };
        let (resp, out_payload, should_shutdown) = worker.handle_request(req, &payload);
        write_frame(&mut writer, &resp, &out_payload)?;
        if should_shutdown {
            return Ok(true);
        }
    }
    Ok(false)
}

struct CliConfig {
    stdio: bool,
    listen: Option<String>,
    firmware: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    timeout_ms: u64,
    client_timeout_ms: u64,
    max_payload_bytes: usize,
    reset_on_switch: bool,
    reinit_on_switch: bool,
    setup_profile: SetupProfile,
}

fn usage(program: &str) {
    eprintln!(
        "Usage: {program} (--stdio | --listen HOST:PORT) [options]\n\n\
Options:\n\
  --stdio                   Serve CRL1 framed RPC on stdin/stdout\n\
  --listen HOST:PORT        Serve CRL1 framed RPC over TCP (one client at a time)\n\
  --firmware PATH           apex_latest_single_ep.bin for cold boot/recovery\n\
  --models-dir PATH         Directory with manifest.json and staged .tflite files\n\
  --timeout-ms N            USB transfer timeout in ms (default: 6000)\n\
  --client-timeout-ms N     TCP client read/write timeout in ms (default: 30000)\n\
  --max-payload-bytes N     Maximum binary frame payload in bytes (default: 134217728)\n\
  --reset-on-switch         Force USB reset when switching between models\n\
  --reinit-on-switch        Re-apply CSR runtime setup (no USB reset) when switching models\n\
  --setup-libedgetpu        Use libedgetpu 95-step setup sequence\n\
  -h, --help                Show help"
    );
}

fn parse_args() -> Result<CliConfig, Box<dyn Error>> {
    let args: Vec<String> = env::args().collect();
    let program = args
        .first()
        .cloned()
        .unwrap_or_else(|| "coral_worker".to_string());

    let mut cfg = CliConfig {
        stdio: false,
        listen: None,
        firmware: None,
        models_dir: None,
        timeout_ms: 6_000,
        client_timeout_ms: 30_000,
        max_payload_bytes: DEFAULT_MAX_PAYLOAD_BYTES,
        reset_on_switch: false,
        reinit_on_switch: false,
        setup_profile: SetupProfile::XrayWritesOnly,
    };

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                usage(&program);
                std::process::exit(0);
            }
            "--stdio" => cfg.stdio = true,
            "--listen" => {
                i += 1;
                cfg.listen = Some(args.get(i).ok_or("--listen requires HOST:PORT")?.clone());
            }
            "--firmware" => {
                i += 1;
                cfg.firmware = Some(PathBuf::from(
                    args.get(i).ok_or("--firmware requires PATH")?,
                ));
            }
            "--models-dir" => {
                i += 1;
                cfg.models_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--models-dir requires PATH")?,
                ));
            }
            "--timeout-ms" => {
                i += 1;
                cfg.timeout_ms = args.get(i).ok_or("--timeout-ms requires N")?.parse()?;
            }
            "--client-timeout-ms" => {
                i += 1;
                cfg.client_timeout_ms = args
                    .get(i)
                    .ok_or("--client-timeout-ms requires N")?
                    .parse()?;
            }
            "--max-payload-bytes" => {
                i += 1;
                cfg.max_payload_bytes = args
                    .get(i)
                    .ok_or("--max-payload-bytes requires N")?
                    .parse()?;
            }
            "--reset-on-switch" => cfg.reset_on_switch = true,
            "--reinit-on-switch" => cfg.reinit_on_switch = true,
            "--setup-libedgetpu" => cfg.setup_profile = SetupProfile::LibedgetpuKnownGood,
            other => return Err(format!("unknown argument: {}", other).into()),
        }
        i += 1;
    }

    if cfg.stdio == cfg.listen.is_some() {
        return Err("specify exactly one of --stdio or --listen HOST:PORT".into());
    }
    Ok(cfg)
}

fn load_manifest(models_dir: &Path) -> Result<HashMap<String, ManifestModelEntry>, Box<dyn Error>> {
    let manifest_path = models_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)?;
    let parsed: ManifestFile = serde_json::from_str(&raw)?;
    if parsed.version != 1 {
        return Err(format!("unsupported manifest version {}", parsed.version).into());
    }
    for (name, entry) in &parsed.models {
        validate_safe_basename(&entry.file)?;
        entry.spec().validate()?;
        let model_path = models_dir.join(&entry.file);
        if !model_path.is_file() {
            return Err(format!(
                "manifest model '{}' file missing: {}",
                name,
                model_path.display()
            )
            .into());
        }
    }
    Ok(parsed.models)
}

fn handle_tcp_client<B: InferenceBackend>(
    stream: TcpStream,
    worker: &mut WorkerState<B>,
    timeout: Duration,
    max_payload_bytes: usize,
) -> io::Result<bool> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let reader = BufReader::new(stream.try_clone()?);
    let writer = BufWriter::new(stream);
    serve_stream(reader, writer, worker, max_payload_bytes)
}

fn main() -> Result<(), Box<dyn Error>> {
    let cfg = parse_args()?;
    let firmware = match cfg.firmware.as_ref() {
        Some(path) => Some(fs::read(path)?),
        None => None,
    };
    let manifest = match cfg.models_dir.as_ref() {
        Some(dir) => load_manifest(dir)?,
        None => HashMap::new(),
    };

    let engine_cfg = EngineConfig {
        firmware,
        timeout: Duration::from_millis(cfg.timeout_ms),
        setup: cfg.setup_profile,
        reset_on_switch: cfg.reset_on_switch,
        reinit_on_switch: cfg.reinit_on_switch,
        ..EngineConfig::default()
    };

    let engine = CoralEngine::open(engine_cfg)?;
    let st = engine.status();
    if let Some(dev) = st.device {
        eprintln!(
            "coral_worker ready: bus={} addr={} id={:04x}:{:04x} models={} reset_on_switch={} reinit_on_switch={}",
            dev.bus,
            dev.address,
            dev.vendor_id,
            dev.product_id,
            manifest.len(),
            cfg.reset_on_switch,
            cfg.reinit_on_switch
        );
    }

    let mut worker = WorkerState::new(engine, cfg.models_dir, manifest);

    if cfg.stdio {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let reader = BufReader::new(stdin.lock());
        let writer = BufWriter::new(stdout.lock());
        serve_stream(reader, writer, &mut worker, cfg.max_payload_bytes)?;
        return Ok(());
    }

    let addr = cfg.listen.unwrap();
    let listener = TcpListener::bind(&addr)?;
    eprintln!("coral_worker listening on {}", listener.local_addr()?);
    let client_timeout = Duration::from_millis(cfg.client_timeout_ms);

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(err) => {
                eprintln!("accept error: {}", err);
                continue;
            }
        };
        let peer = stream
            .peer_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        match handle_tcp_client(stream, &mut worker, client_timeout, cfg.max_payload_bytes) {
            Ok(true) => {
                eprintln!("shutdown requested by {}", peer);
                break;
            }
            Ok(false) => {}
            Err(err) => {
                eprintln!("client {} disconnected with error: {}", peer, err);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_usb_oxidized::CoralUsbDeviceInfo;
    use std::io::Cursor;

    struct FakeBackend {
        resident: Option<Arc<PreparedModel>>,
        invocations: u64,
        switches: u64,
        generation: u64,
    }

    impl FakeBackend {
        fn new() -> Self {
            Self {
                resident: None,
                invocations: 0,
                switches: 0,
                generation: 1,
            }
        }
    }

    impl InferenceBackend for FakeBackend {
        fn load(&mut self, model: Arc<PreparedModel>) -> Result<(), EngineError> {
            if let Some(curr) = &self.resident {
                if Arc::ptr_eq(curr, &model) {
                    return Ok(());
                }
                self.switches += 1;
            }
            self.resident = Some(model);
            Ok(())
        }

        fn invoke_batch(&mut self, inputs: &[u8], count: usize) -> Result<Vec<u8>, EngineError> {
            let model = self.resident.as_ref().ok_or(EngineError::NotResident)?;
            let spec = model.spec();
            if inputs.len() != spec.input_bytes * count {
                return Err(EngineError::InvalidInput {
                    expected: spec.input_bytes * count,
                    actual: inputs.len(),
                });
            }
            self.invocations += count as u64;
            let mut out = Vec::with_capacity(spec.output_bytes * count);
            for i in 0..count {
                let first = inputs[i * spec.input_bytes];
                out.extend(std::iter::repeat_n(
                    first.wrapping_add(1),
                    spec.output_bytes,
                ));
            }
            Ok(out)
        }

        fn reset(&mut self) -> Result<(), EngineError> {
            self.resident = None;
            self.generation += 1;
            Ok(())
        }

        fn status(&self) -> EngineStatus {
            EngineStatus {
                online: true,
                resident: self.resident.is_some(),
                device: Some(CoralUsbDeviceInfo {
                    bus: 4,
                    address: 3,
                    vendor_id: 0x18d1,
                    product_id: 0x9302,
                }),
                generation: self.generation,
                invocations: self.invocations,
                model_switches: self.switches,
                recoveries: 0,
            }
        }
    }

    fn encode_req(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(FRAME_MAGIC);
        buf.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_json.as_bytes());
        buf.extend_from_slice(payload);
        buf
    }

    #[test]
    fn frame_codec_roundtrip_and_rejection() {
        let req = encode_req(r#"{"id":7,"op":"ping"}"#, b"abc");
        let mut cur = Cursor::new(req);
        let (hdr, pay) = read_frame(&mut cur, 1024).unwrap().unwrap();
        assert_eq!(hdr, br#"{"id":7,"op":"ping"}"#);
        assert_eq!(pay, b"abc");
        assert!(read_frame(&mut cur, 1024).unwrap().is_none());

        // Bad magic rejected
        let mut bad = Cursor::new(b"BAD!000000000000".to_vec());
        assert!(read_frame(&mut bad, 1024).is_err());

        // Oversized payload rejected before allocation
        let mut huge = Vec::new();
        huge.extend_from_slice(FRAME_MAGIC);
        huge.extend_from_slice(&10u32.to_le_bytes());
        huge.extend_from_slice(&(2048u64).to_le_bytes());
        assert!(read_frame(&mut Cursor::new(huge), 1024).is_err());
    }

    #[test]
    fn worker_handles_ping_status_and_reconnect_persistence() {
        let mut worker = WorkerState::new(FakeBackend::new(), None, HashMap::new());

        // Client 1: ping + status
        let mut stream1 = encode_req(r#"{"id":1,"op":"ping"}"#, &[]);
        stream1.extend_from_slice(&encode_req(r#"{"id":2,"op":"status"}"#, &[]));
        let mut out1 = Vec::new();
        let shutdown = serve_stream(Cursor::new(stream1), &mut out1, &mut worker, 1024).unwrap();
        assert!(!shutdown);

        let mut cur1 = Cursor::new(out1);
        let (h1, p1) = read_frame(&mut cur1, 1024).unwrap().unwrap();
        let v1: serde_json::Value = serde_json::from_slice(&h1).unwrap();
        assert_eq!(v1["ok"], true);
        assert_eq!(v1["version"], "CRL1");
        assert!(p1.is_empty());

        let (h2, _) = read_frame(&mut cur1, 1024).unwrap().unwrap();
        let v2: serde_json::Value = serde_json::from_slice(&h2).unwrap();
        assert_eq!(v2["ok"], true);
        assert_eq!(v2["online"], true);
        assert_eq!(v2["generation"], 1);

        // Client 2 reconnects: reset increments generation on persistent worker, then shutdown
        let mut stream2 = encode_req(r#"{"id":3,"op":"reset"}"#, &[]);
        stream2.extend_from_slice(&encode_req(r#"{"id":4,"op":"shutdown"}"#, &[]));
        let mut out2 = Vec::new();
        let shutdown2 = serve_stream(Cursor::new(stream2), &mut out2, &mut worker, 1024).unwrap();
        assert!(shutdown2);

        let mut cur2 = Cursor::new(out2);
        let (h3, _) = read_frame(&mut cur2, 1024).unwrap().unwrap();
        let v3: serde_json::Value = serde_json::from_slice(&h3).unwrap();
        assert_eq!(v3["generation"], 2);
    }

    #[test]
    fn safe_basename_validation() {
        assert!(validate_safe_basename("mobilenet.tflite").is_ok());
        assert!(validate_safe_basename("../secret.tflite").is_err());
        assert!(validate_safe_basename("sub/model.tflite").is_err());
        assert!(validate_safe_basename("").is_err());
    }
}
