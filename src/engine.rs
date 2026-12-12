use crate::control_plane::{
    VendorControlStep, VendorDirection, EDGETPUXRAY_RUNTIME_SETUP_SEQUENCE,
    LIBEDGETPU_KNOWN_GOOD_SETUP_SEQUENCE,
};
use crate::error::CoralError;
use crate::flatbuffer::{extract_serialized_executables_from_tflite, SerializedExecutableBlob};
use crate::param_pack::{
    pack_dense_row_major_i8_to_stream, pack_dense_row_major_u8_to_stream, DenseParamPackError,
};
use crate::usb::{
    CoralUsbDeviceInfo, DescriptorTag, EdgeTpuUsbDriver, EventPacket, DEFAULT_DESCRIPTOR_CHUNK_SIZE,
};
use std::collections::BTreeSet;
use std::fmt;
use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

const EXECUTABLE_TYPE_STAND_ALONE: i16 = 0;
const EXECUTABLE_TYPE_PARAMETER_CACHING: i16 = 1;
const EXECUTABLE_TYPE_EXECUTION_ONLY: i16 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupProfile {
    XrayWritesOnly,
    XrayFull,
    LibedgetpuKnownGood,
}

impl SetupProfile {
    fn steps(self) -> Vec<VendorControlStep> {
        match self {
            SetupProfile::XrayWritesOnly => EDGETPUXRAY_RUNTIME_SETUP_SEQUENCE
                .iter()
                .copied()
                .filter(|step| step.direction == VendorDirection::Out)
                .collect(),
            SetupProfile::XrayFull => EDGETPUXRAY_RUNTIME_SETUP_SEQUENCE.to_vec(),
            SetupProfile::LibedgetpuKnownGood => LIBEDGETPU_KNOWN_GOOD_SETUP_SEQUENCE.to_vec(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub firmware: Option<Vec<u8>>,
    pub timeout: Duration,
    pub reenumeration_timeout: Duration,
    pub reset_settle: Duration,
    pub chunk_size: usize,
    pub setup: SetupProfile,
    pub verify_setup_reads: bool,
    pub recover_once: bool,
    pub max_total_recoveries: u64,
    pub reset_on_switch: bool,
    pub reinit_on_switch: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            firmware: None,
            timeout: Duration::from_millis(6_000),
            reenumeration_timeout: Duration::from_secs(10),
            reset_settle: Duration::from_millis(1_200),
            chunk_size: DEFAULT_DESCRIPTOR_CHUNK_SIZE,
            setup: SetupProfile::XrayWritesOnly,
            verify_setup_reads: false,
            recover_once: true,
            max_total_recoveries: 2,
            reset_on_switch: false,
            reinit_on_switch: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelSpec {
    pub input_bytes: usize,
    pub wire_output_bytes: usize,
    pub output_bytes: usize,
    pub package_index: Option<usize>,
    pub execution_index: Option<usize>,
    pub expected_event_tag: Option<u8>,
}

impl ModelSpec {
    pub const fn new(input_bytes: usize, wire_output_bytes: usize, output_bytes: usize) -> Self {
        Self {
            input_bytes,
            wire_output_bytes,
            output_bytes,
            package_index: None,
            execution_index: None,
            expected_event_tag: None,
        }
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        if self.input_bytes == 0 {
            return Err(EngineError::InvalidModel(
                "input_bytes must be greater than 0".to_string(),
            ));
        }
        if self.output_bytes == 0 {
            return Err(EngineError::InvalidModel(
                "output_bytes must be greater than 0".to_string(),
            ));
        }
        if self.output_bytes > self.wire_output_bytes {
            return Err(EngineError::InvalidModel(format!(
                "output_bytes ({}) exceeds wire_output_bytes ({})",
                self.output_bytes, self.wire_output_bytes
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DenseOverride<'a> {
    U8 {
        rows: usize,
        cols: usize,
        data: &'a [u8],
    },
    I8 {
        rows: usize,
        cols: usize,
        data: &'a [i8],
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Program {
    pub(crate) instructions: Vec<Vec<u8>>,
    pub(crate) parameters: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct PreparedModel {
    spec: ModelSpec,
    preload: Vec<Program>,
    execute: Program,
}

impl PreparedModel {
    pub fn from_tflite(
        bytes: &[u8],
        spec: ModelSpec,
        weights: Option<DenseOverride<'_>>,
    ) -> Result<Self, EngineError> {
        spec.validate()?;
        let executables = extract_serialized_executables_from_tflite(bytes)
            .map_err(|err| EngineError::InvalidModel(err.to_string()))?;
        Self::from_executables(&executables, spec, weights)
    }

    pub(crate) fn from_executables(
        executables: &[SerializedExecutableBlob],
        spec: ModelSpec,
        weights: Option<DenseOverride<'_>>,
    ) -> Result<Self, EngineError> {
        spec.validate()?;
        if executables.is_empty() {
            return Err(EngineError::InvalidModel(
                "model contains no serialized executables".to_string(),
            ));
        }

        let packages: BTreeSet<usize> = executables.iter().map(|e| e.package_index).collect();
        let selected_package = match spec.package_index {
            Some(pkg) => {
                if !packages.contains(&pkg) {
                    return Err(EngineError::InvalidModel(format!(
                        "requested package_index {} not found (available: {:?})",
                        pkg, packages
                    )));
                }
                pkg
            }
            None => {
                if packages.len() > 1 {
                    return Err(EngineError::InvalidModel(format!(
                        "ambiguous multi-package model ({:?}); specify package_index",
                        packages
                    )));
                }
                *packages.iter().next().unwrap()
            }
        };

        let pkg_execs: Vec<&SerializedExecutableBlob> = executables
            .iter()
            .filter(|e| e.package_index == selected_package)
            .collect();

        let execute_blob = if let Some(exec_idx) = spec.execution_index {
            let matches: Vec<&&SerializedExecutableBlob> = pkg_execs
                .iter()
                .filter(|e| e.executable_index == exec_idx)
                .collect();
            if matches.len() != 1 {
                return Err(EngineError::InvalidModel(format!(
                    "expected exactly 1 executable at index {}, found {}",
                    exec_idx,
                    matches.len()
                )));
            }
            let blob = *matches[0];
            if blob.executable_type != EXECUTABLE_TYPE_EXECUTION_ONLY
                && blob.executable_type != EXECUTABLE_TYPE_STAND_ALONE
            {
                return Err(EngineError::InvalidModel(format!(
                    "executable index {} has unsupported execution type {}",
                    exec_idx, blob.executable_type
                )));
            }
            blob
        } else {
            let exec_only: Vec<&&SerializedExecutableBlob> = pkg_execs
                .iter()
                .filter(|e| e.executable_type == EXECUTABLE_TYPE_EXECUTION_ONLY)
                .collect();
            let standalone: Vec<&&SerializedExecutableBlob> = pkg_execs
                .iter()
                .filter(|e| e.executable_type == EXECUTABLE_TYPE_STAND_ALONE)
                .collect();

            if exec_only.len() == 1 {
                *exec_only[0]
            } else if exec_only.len() > 1 {
                return Err(EngineError::InvalidModel(format!(
                    "ambiguous EXECUTION_ONLY executables ({}); specify execution_index",
                    exec_only.len()
                )));
            } else if standalone.len() == 1 {
                *standalone[0]
            } else if standalone.len() > 1 {
                return Err(EngineError::InvalidModel(format!(
                    "ambiguous STAND_ALONE executables ({}); specify execution_index",
                    standalone.len()
                )));
            } else {
                return Err(EngineError::InvalidModel(
                    "no EXECUTION_ONLY or STAND_ALONE executable found".to_string(),
                ));
            }
        };

        if execute_blob.instruction_bitstreams.is_empty()
            || execute_blob
                .instruction_bitstreams
                .iter()
                .any(|c| c.is_empty())
        {
            return Err(EngineError::InvalidModel(
                "execution executable has empty instruction bitstream".to_string(),
            ));
        }

        let mut preload: Vec<Program> =
            if execute_blob.executable_type == EXECUTABLE_TYPE_EXECUTION_ONLY {
                pkg_execs
                    .iter()
                    .filter(|e| e.executable_type == EXECUTABLE_TYPE_PARAMETER_CACHING)
                    .map(|e| {
                        if e.instruction_bitstreams.is_empty()
                            || e.instruction_bitstreams.iter().any(|c| c.is_empty())
                        {
                            return Err(EngineError::InvalidModel(format!(
                                "PARAMETER_CACHING executable {} has empty instruction bitstream",
                                e.executable_index
                            )));
                        }
                        Ok(Program {
                            instructions: e.instruction_bitstreams.clone(),
                            parameters: e.parameters_stream.clone(),
                        })
                    })
                    .collect::<Result<Vec<_>, EngineError>>()?
            } else {
                Vec::new()
            };

        let mut execute = Program {
            instructions: execute_blob.instruction_bitstreams.clone(),
            parameters: execute_blob.parameters_stream.clone(),
        };

        if let Some(override_weights) = weights {
            let packed = match override_weights {
                DenseOverride::U8 { rows, cols, data } => {
                    pack_dense_row_major_u8_to_stream(rows, cols, data)?
                }
                DenseOverride::I8 { rows, cols, data } => {
                    pack_dense_row_major_i8_to_stream(rows, cols, data)?
                }
            };

            let mut target_streams: Vec<&mut Vec<u8>> = preload
                .iter_mut()
                .filter(|p| !p.parameters.is_empty())
                .map(|p| &mut p.parameters)
                .collect();
            if !execute.parameters.is_empty() {
                target_streams.push(&mut execute.parameters);
            }

            if target_streams.len() != 1 {
                return Err(EngineError::InvalidModel(format!(
                    "dense weight override requires exactly 1 non-empty parameter stream, found {}",
                    target_streams.len()
                )));
            }
            let expected_len = target_streams[0].len();
            if packed.len() != expected_len {
                return Err(EngineError::InvalidModel(format!(
                    "packed dense weights length ({}) does not match template parameter stream ({})",
                    packed.len(),
                    expected_len
                )));
            }
            *target_streams[0] = packed;
        }

        Ok(Self {
            spec,
            preload,
            execute,
        })
    }

    pub fn spec(&self) -> ModelSpec {
        self.spec
    }

    pub fn preload_parameter_bytes(&self) -> usize {
        self.preload.iter().map(|p| p.parameters.len()).sum()
    }

    pub fn execute_instruction_bytes(&self) -> usize {
        self.execute.instructions.iter().map(|c| c.len()).sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Open,
    Firmware,
    Setup,
    Preload,
    Instructions,
    Parameters,
    Input,
    Event,
    Output,
    Reset,
}

impl Phase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Phase::Open => "open",
            Phase::Firmware => "firmware",
            Phase::Setup => "setup",
            Phase::Preload => "preload",
            Phase::Instructions => "instructions",
            Phase::Parameters => "parameters",
            Phase::Input => "input",
            Phase::Event => "event",
            Phase::Output => "output",
            Phase::Reset => "reset",
        }
    }
}

#[derive(Debug)]
pub enum EngineError {
    InvalidModel(String),
    InvalidInput {
        expected: usize,
        actual: usize,
    },
    Dense(DenseParamPackError),
    NotResident,
    MissingFirmware,
    Usb {
        phase: Phase,
        source: CoralError,
    },
    OutputTimeout {
        filled: usize,
        expected: usize,
    },
    ZeroProgress {
        filled: usize,
        expected: usize,
    },
    UnexpectedEvent {
        expected: u8,
        actual: u8,
    },
    Batch {
        index: usize,
        source: Box<EngineError>,
    },
    RecoveryFailed {
        original: Box<EngineError>,
        recovery: Box<EngineError>,
    },
}

impl EngineError {
    pub fn code(&self) -> &'static str {
        match self {
            EngineError::InvalidModel(_) => "invalid_model",
            EngineError::InvalidInput { .. } => "invalid_input",
            EngineError::Dense(_) => "dense_pack_error",
            EngineError::NotResident => "not_resident",
            EngineError::MissingFirmware => "missing_firmware",
            EngineError::Usb { .. } => "usb_error",
            EngineError::OutputTimeout { .. } => "usb_output_timeout",
            EngineError::ZeroProgress { .. } => "usb_zero_progress",
            EngineError::UnexpectedEvent { .. } => "unexpected_event",
            EngineError::Batch { source, .. } => source.code(),
            EngineError::RecoveryFailed { .. } => "recovery_failed",
        }
    }

    pub fn phase(&self) -> Option<Phase> {
        match self {
            EngineError::Usb { phase, .. } => Some(*phase),
            EngineError::OutputTimeout { .. } | EngineError::ZeroProgress { .. } => {
                Some(Phase::Output)
            }
            EngineError::UnexpectedEvent { .. } => Some(Phase::Event),
            EngineError::Batch { source, .. } => source.phase(),
            EngineError::RecoveryFailed { original, .. } => original.phase(),
            _ => None,
        }
    }

    pub fn batch_index(&self) -> Option<usize> {
        match self {
            EngineError::Batch { index, .. } => Some(*index),
            EngineError::RecoveryFailed { original, .. } => original.batch_index(),
            _ => None,
        }
    }

    fn is_recoverable(&self) -> bool {
        match self {
            EngineError::Usb {
                phase:
                    Phase::Preload
                    | Phase::Instructions
                    | Phase::Parameters
                    | Phase::Input
                    | Phase::Event
                    | Phase::Output,
                source,
            } => !matches!(source, CoralError::PermissionDenied),
            EngineError::OutputTimeout { .. }
            | EngineError::ZeroProgress { .. }
            | EngineError::UnexpectedEvent { .. } => true,
            _ => false,
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::InvalidModel(msg) => write!(f, "invalid model: {}", msg),
            EngineError::InvalidInput { expected, actual } => write!(
                f,
                "invalid input size: expected {} bytes, got {}",
                expected, actual
            ),
            EngineError::Dense(err) => write!(f, "dense weight packing error: {}", err),
            EngineError::NotResident => write!(f, "no model is currently resident on the Coral"),
            EngineError::MissingFirmware => {
                write!(
                    f,
                    "Coral is in boot mode (1a6e:089a) and no firmware was configured"
                )
            }
            EngineError::Usb { phase, source } => {
                write!(f, "USB error during {}: {}", phase.as_str(), source)
            }
            EngineError::OutputTimeout { filled, expected } => write!(
                f,
                "output read timed out after {} of {} wire bytes",
                filled, expected
            ),
            EngineError::ZeroProgress { filled, expected } => write!(
                f,
                "output read returned 0 bytes after {} of {} wire bytes",
                filled, expected
            ),
            EngineError::UnexpectedEvent { expected, actual } => write!(
                f,
                "unexpected event tag: expected {}, got {}",
                expected, actual
            ),
            EngineError::Batch { index, source } => {
                write!(f, "batch item {} failed: {}", index, source)
            }
            EngineError::RecoveryFailed { original, recovery } => write!(
                f,
                "operation failed ({}) and recovery also failed ({})",
                original, recovery
            ),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<DenseParamPackError> for EngineError {
    fn from(value: DenseParamPackError) -> Self {
        EngineError::Dense(value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineStatus {
    pub online: bool,
    pub resident: bool,
    pub device: Option<CoralUsbDeviceInfo>,
    pub generation: u64,
    pub invocations: u64,
    pub model_switches: u64,
    pub recoveries: u64,
}

pub(crate) trait Transport: Sized {
    fn connect(cfg: &EngineConfig) -> Result<Self, EngineError>;
    fn reconnect_after_reset(self, cfg: &EngineConfig) -> Result<Self, EngineError>;
    fn reapply_setup(&self, cfg: &EngineConfig) -> Result<(), EngineError>;
    fn device_info(&self) -> CoralUsbDeviceInfo;
    fn send(&self, tag: DescriptorTag, data: &[u8]) -> Result<(), CoralError>;
    fn event(&self, timeout: Duration) -> Result<EventPacket, CoralError>;
    fn read(&self, dst: &mut [u8], timeout: Duration) -> Result<usize, CoralError>;
}

struct UsbTransport {
    driver: EdgeTpuUsbDriver,
}

impl UsbTransport {
    fn open_single_device(timeout: Duration) -> Result<EdgeTpuUsbDriver, EngineError> {
        let devices = EdgeTpuUsbDriver::list_devices().map_err(|source| EngineError::Usb {
            phase: Phase::Open,
            source,
        })?;
        if devices.is_empty() {
            return Err(EngineError::Usb {
                phase: Phase::Open,
                source: CoralError::DeviceNotFound,
            });
        }
        if devices.len() > 1 {
            return Err(EngineError::Usb {
                phase: Phase::Open,
                source: CoralError::ProtocolError(format!(
                    "expected 1 Coral USB device, found {}",
                    devices.len()
                )),
            });
        }
        EdgeTpuUsbDriver::open_first_prefer_runtime(timeout).map_err(|source| EngineError::Usb {
            phase: Phase::Open,
            source,
        })
    }

    fn poll_runtime(
        cfg: &EngineConfig,
        min_wait: Duration,
        phase: Phase,
    ) -> Result<EdgeTpuUsbDriver, EngineError> {
        if !min_wait.is_zero() {
            std::thread::sleep(min_wait);
        }
        let deadline = Instant::now() + cfg.reenumeration_timeout;
        let mut last_err;

        loop {
            match Self::open_single_device(cfg.timeout) {
                Ok(mut driver) => {
                    if driver.is_runtime_device() {
                        driver
                            .set_descriptor_chunk_size(cfg.chunk_size)
                            .map_err(|source| EngineError::Usb {
                                phase: Phase::Setup,
                                source,
                            })?;
                        return Ok(driver);
                    }
                    last_err = CoralError::ProtocolError(format!(
                        "device still in boot mode ({:04x}:{:04x})",
                        driver.device_info().vendor_id,
                        driver.device_info().product_id
                    ));
                    drop(driver);
                }
                Err(EngineError::Usb { source, .. }) => {
                    if matches!(source, CoralError::PermissionDenied) {
                        return Err(EngineError::Usb { phase, source });
                    }
                    last_err = source;
                }
                Err(other) => return Err(other),
            }

            if Instant::now() >= deadline {
                return Err(EngineError::Usb {
                    phase,
                    source: last_err,
                });
            }
            std::thread::sleep(Duration::from_millis(150));
        }
    }

    fn claim_and_setup(
        mut driver: EdgeTpuUsbDriver,
        cfg: &EngineConfig,
    ) -> Result<Self, EngineError> {
        driver
            .set_descriptor_chunk_size(cfg.chunk_size)
            .map_err(|source| EngineError::Usb {
                phase: Phase::Setup,
                source,
            })?;
        // Setting configuration 1 may fail with Busy when already configured;
        // claiming interface 0 immediately validates device accessibility.
        let _ = driver.set_configuration_1();
        driver
            .claim_interface0()
            .map_err(|source| EngineError::Usb {
                phase: Phase::Setup,
                source,
            })?;
        let steps = cfg.setup.steps();
        driver
            .apply_vendor_steps(&steps, cfg.verify_setup_reads)
            .map_err(|source| EngineError::Usb {
                phase: Phase::Setup,
                source,
            })?;
        Ok(Self { driver })
    }
}

impl Transport for UsbTransport {
    fn connect(cfg: &EngineConfig) -> Result<Self, EngineError> {
        let driver = Self::open_single_device(cfg.timeout)?;
        let runtime_driver = if !driver.is_runtime_device() {
            let firmware = cfg.firmware.as_ref().ok_or(EngineError::MissingFirmware)?;
            driver
                .upload_firmware_single_ep(firmware)
                .map_err(|source| EngineError::Usb {
                    phase: Phase::Firmware,
                    source,
                })?;
            let _ = driver.reset_device();
            drop(driver);
            Self::poll_runtime(cfg, Duration::from_millis(800), Phase::Firmware)?
        } else {
            driver
        };

        Self::claim_and_setup(runtime_driver, cfg)
    }

    fn reconnect_after_reset(mut self, cfg: &EngineConfig) -> Result<Self, EngineError> {
        self.driver.release_claimed_interface();
        let _ = self.driver.reset_device();
        drop(self.driver);
        let runtime_driver = Self::poll_runtime(cfg, cfg.reset_settle, Phase::Reset)?;
        Self::claim_and_setup(runtime_driver, cfg)
    }

    fn reapply_setup(&self, cfg: &EngineConfig) -> Result<(), EngineError> {
        let steps = cfg.setup.steps();
        self.driver
            .apply_vendor_steps(&steps, cfg.verify_setup_reads)
            .map_err(|source| EngineError::Usb {
                phase: Phase::Setup,
                source,
            })
    }

    fn device_info(&self) -> CoralUsbDeviceInfo {
        self.driver.device_info()
    }

    fn send(&self, tag: DescriptorTag, data: &[u8]) -> Result<(), CoralError> {
        self.driver.send_descriptor_payload(tag, data)
    }

    fn event(&self, timeout: Duration) -> Result<EventPacket, CoralError> {
        self.driver.read_event_packet_with_timeout(timeout)
    }

    fn read(&self, dst: &mut [u8], timeout: Duration) -> Result<usize, CoralError> {
        self.driver.read_output_into(dst, timeout)
    }
}

enum Session<T> {
    Offline,
    Ready(T),
    Resident {
        driver: T,
        model: Arc<PreparedModel>,
    },
}

pub(crate) struct EngineCore<T: Transport> {
    config: EngineConfig,
    session: Session<T>,
    generation: u64,
    invocations: u64,
    model_switches: u64,
    recoveries: u64,
}

impl<T: Transport> EngineCore<T> {
    pub(crate) fn open(config: EngineConfig) -> Result<Self, EngineError> {
        let driver = T::connect(&config)?;
        Ok(Self {
            config,
            session: Session::Ready(driver),
            generation: 1,
            invocations: 0,
            model_switches: 0,
            recoveries: 0,
        })
    }

    pub(crate) fn status(&self) -> EngineStatus {
        let (online, resident, device) = match &self.session {
            Session::Offline => (false, false, None),
            Session::Ready(d) => (true, false, Some(d.device_info())),
            Session::Resident { driver, .. } => (true, true, Some(driver.device_info())),
        };
        EngineStatus {
            online,
            resident,
            device,
            generation: self.generation,
            invocations: self.invocations,
            model_switches: self.model_switches,
            recoveries: self.recoveries,
        }
    }

    pub(crate) fn reset(&mut self) -> Result<(), EngineError> {
        let old = mem::replace(&mut self.session, Session::Offline);
        let driver = match old {
            Session::Offline => T::connect(&self.config)?,
            Session::Ready(d) | Session::Resident { driver: d, .. } => {
                d.reconnect_after_reset(&self.config)?
            }
        };
        self.generation += 1;
        self.session = Session::Ready(driver);
        Ok(())
    }

    fn preload_on_driver(
        driver: &T,
        model: &PreparedModel,
        timeout: Duration,
    ) -> Result<(), EngineError> {
        for prog in &model.preload {
            for chunk in &prog.instructions {
                driver
                    .send(DescriptorTag::Instructions, chunk)
                    .map_err(|source| EngineError::Usb {
                        phase: Phase::Preload,
                        source,
                    })?;
            }
            if !prog.parameters.is_empty() {
                driver
                    .send(DescriptorTag::Parameters, &prog.parameters)
                    .map_err(|source| EngineError::Usb {
                        phase: Phase::Preload,
                        source,
                    })?;
            }
            // PARAMETER_CACHING completes with an event packet on EP 0x82.
            // Draining it prevents EP 0x82 FIFO saturation across model switches.
            let _ = driver.event(timeout.min(Duration::from_millis(500)));
        }
        Ok(())
    }

    fn recover_and_preload(
        &mut self,
        driver: Option<T>,
        target: Arc<PreparedModel>,
        original: EngineError,
    ) -> Result<(), EngineError> {
        if !self.config.recover_once
            || !original.is_recoverable()
            || self.recoveries >= self.config.max_total_recoveries
        {
            self.session = Session::Offline;
            return Err(original);
        }

        let reconnected = match driver {
            Some(d) => d.reconnect_after_reset(&self.config),
            None => T::connect(&self.config),
        };
        let fresh = match reconnected {
            Ok(d) => d,
            Err(recovery) => {
                self.session = Session::Offline;
                return Err(EngineError::RecoveryFailed {
                    original: Box::new(original),
                    recovery: Box::new(recovery),
                });
            }
        };

        if let Err(recovery) = Self::preload_on_driver(&fresh, &target, self.config.timeout) {
            self.session = Session::Offline;
            return Err(EngineError::RecoveryFailed {
                original: Box::new(original),
                recovery: Box::new(recovery),
            });
        }

        self.generation += 1;
        self.recoveries += 1;
        self.session = Session::Resident {
            driver: fresh,
            model: target,
        };
        Ok(())
    }

    pub(crate) fn load(&mut self, model: Arc<PreparedModel>) -> Result<(), EngineError> {
        if let Session::Resident { model: current, .. } = &self.session {
            if Arc::ptr_eq(current, &model) {
                return Ok(());
            }
        }

        let old = mem::replace(&mut self.session, Session::Offline);
        let (driver, was_resident) = match old {
            Session::Offline => (T::connect(&self.config)?, false),
            Session::Ready(d) => (d, false),
            Session::Resident { driver: d, .. } => {
                if self.config.reset_on_switch {
                    let fresh = d.reconnect_after_reset(&self.config)?;
                    self.generation += 1;
                    (fresh, true)
                } else {
                    if self.config.reinit_on_switch {
                        if let Err(err) = d.reapply_setup(&self.config) {
                            self.model_switches += 1;
                            return self.recover_and_preload(Some(d), model, err);
                        }
                    }
                    (d, true)
                }
            }
        };

        match Self::preload_on_driver(&driver, &model, self.config.timeout) {
            Ok(()) => {
                if was_resident {
                    self.model_switches += 1;
                }
                self.session = Session::Resident { driver, model };
                Ok(())
            }
            Err(err) => {
                if was_resident {
                    self.model_switches += 1;
                }
                self.recover_and_preload(Some(driver), model, err)
            }
        }
    }

    fn execute_one_on_driver(
        driver: &T,
        model: &PreparedModel,
        input: &[u8],
        wire_buf: &mut [u8],
        timeout: Duration,
    ) -> Result<(), EngineError> {
        let spec = model.spec;
        for chunk in &model.execute.instructions {
            driver
                .send(DescriptorTag::Instructions, chunk)
                .map_err(|source| EngineError::Usb {
                    phase: Phase::Instructions,
                    source,
                })?;
        }
        if !model.execute.parameters.is_empty() {
            driver
                .send(DescriptorTag::Parameters, &model.execute.parameters)
                .map_err(|source| EngineError::Usb {
                    phase: Phase::Parameters,
                    source,
                })?;
        }
        driver
            .send(DescriptorTag::InputActivations, input)
            .map_err(|source| EngineError::Usb {
                phase: Phase::Input,
                source,
            })?;

        let event = driver.event(timeout).map_err(|source| EngineError::Usb {
            phase: Phase::Event,
            source,
        })?;
        if let Some(expected_tag) = spec.expected_event_tag {
            if event.tag != expected_tag {
                return Err(EngineError::UnexpectedEvent {
                    expected: expected_tag,
                    actual: event.tag,
                });
            }
        }

        let deadline = Instant::now() + timeout;
        let mut filled = 0usize;
        while filled < wire_buf.len() {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .filter(|d| *d >= Duration::from_millis(1))
                .ok_or(EngineError::OutputTimeout {
                    filled,
                    expected: wire_buf.len(),
                })?;

            let n = driver
                .read(&mut wire_buf[filled..], remaining)
                .map_err(|source| EngineError::Usb {
                    phase: Phase::Output,
                    source,
                })?;
            if n == 0 {
                return Err(EngineError::ZeroProgress {
                    filled,
                    expected: wire_buf.len(),
                });
            }
            filled += n;
        }
        Ok(())
    }

    pub(crate) fn invoke(&mut self, input: &[u8]) -> Result<Vec<u8>, EngineError> {
        self.invoke_batch(input, 1)
    }

    pub(crate) fn invoke_batch(
        &mut self,
        inputs: &[u8],
        count: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let model = match &self.session {
            Session::Resident { model, .. } => Arc::clone(model),
            Session::Ready(_) | Session::Offline => return Err(EngineError::NotResident),
        };
        let spec = model.spec;

        if count == 0 {
            if !inputs.is_empty() {
                return Err(EngineError::InvalidInput {
                    expected: 0,
                    actual: inputs.len(),
                });
            }
            return Ok(Vec::new());
        }

        let expected_input_bytes =
            spec.input_bytes
                .checked_mul(count)
                .ok_or(EngineError::InvalidInput {
                    expected: usize::MAX,
                    actual: inputs.len(),
                })?;
        if inputs.len() != expected_input_bytes {
            return Err(EngineError::InvalidInput {
                expected: expected_input_bytes,
                actual: inputs.len(),
            });
        }

        let total_output_bytes = spec
            .output_bytes
            .checked_mul(count)
            .ok_or_else(|| EngineError::InvalidModel("output batch size overflow".into()))?;

        let mut output = Vec::with_capacity(total_output_bytes);
        let mut wire_buf = vec![0u8; spec.wire_output_bytes];

        for idx in 0..count {
            let row = &inputs[idx * spec.input_bytes..(idx + 1) * spec.input_bytes];
            let first_attempt = match &self.session {
                Session::Resident { driver, model } => Self::execute_one_on_driver(
                    driver,
                    model,
                    row,
                    &mut wire_buf,
                    self.config.timeout,
                ),
                _ => return Err(EngineError::NotResident),
            };

            match first_attempt {
                Ok(()) => {
                    output.extend_from_slice(&wire_buf[..spec.output_bytes]);
                    self.invocations += 1;
                }
                Err(err) => {
                    let old = mem::replace(&mut self.session, Session::Offline);
                    let old_driver = match old {
                        Session::Resident { driver, .. } | Session::Ready(driver) => Some(driver),
                        Session::Offline => None,
                    };
                    let err_summary = err.to_string();
                    if let Err(rec_err) =
                        self.recover_and_preload(old_driver, Arc::clone(&model), err)
                    {
                        return Err(if count == 1 {
                            rec_err
                        } else {
                            EngineError::Batch {
                                index: idx,
                                source: Box::new(rec_err),
                            }
                        });
                    }

                    let retry_attempt = match &self.session {
                        Session::Resident { driver, model } => Self::execute_one_on_driver(
                            driver,
                            model,
                            row,
                            &mut wire_buf,
                            self.config.timeout,
                        ),
                        _ => Err(EngineError::NotResident),
                    };
                    match retry_attempt {
                        Ok(()) => {
                            output.extend_from_slice(&wire_buf[..spec.output_bytes]);
                            self.invocations += 1;
                        }
                        Err(retry_err) => {
                            self.session = Session::Offline;
                            let wrapped = EngineError::RecoveryFailed {
                                original: Box::new(EngineError::Usb {
                                    phase: Phase::Output,
                                    source: CoralError::ProtocolError(err_summary),
                                }),
                                recovery: Box::new(retry_err),
                            };
                            return Err(if count == 1 {
                                wrapped
                            } else {
                                EngineError::Batch {
                                    index: idx,
                                    source: Box::new(wrapped),
                                }
                            });
                        }
                    }
                }
            }
        }

        Ok(output)
    }
}

pub struct CoralEngine {
    core: EngineCore<UsbTransport>,
}

impl CoralEngine {
    pub fn open(config: EngineConfig) -> Result<Self, EngineError> {
        Ok(Self {
            core: EngineCore::open(config)?,
        })
    }

    pub fn load(&mut self, model: Arc<PreparedModel>) -> Result<(), EngineError> {
        self.core.load(model)
    }

    pub fn invoke(&mut self, input: &[u8]) -> Result<Vec<u8>, EngineError> {
        self.core.invoke(input)
    }

    pub fn invoke_batch(&mut self, inputs: &[u8], count: usize) -> Result<Vec<u8>, EngineError> {
        self.core.invoke_batch(inputs, count)
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        self.core.reset()
    }

    pub fn status(&self) -> EngineStatus {
        self.core.status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::usb_ids::{CORAL_USB_PRODUCT_ID_INITIALIZED, CORAL_USB_VENDOR_ID_INITIALIZED};
    use std::cell::RefCell;
    use std::collections::VecDeque;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Op {
        Connect,
        Reset,
        Send(DescriptorTag, Vec<u8>),
        Event,
        Read(usize),
    }

    #[derive(Debug)]
    enum ReadPlan {
        Bytes(Vec<u8>),
        Error(CoralError),
    }

    #[derive(Default)]
    struct Script {
        ops: Vec<Op>,
        send_errors: VecDeque<Option<CoralError>>,
        events: VecDeque<Result<EventPacket, CoralError>>,
        reads: VecDeque<ReadPlan>,
        reconnect_errors: VecDeque<Option<EngineError>>,
    }

    thread_local! {
        static SCRIPT: RefCell<Script> = RefCell::new(Script::default());
    }

    fn reset_script(script: Script) {
        SCRIPT.with(|s| *s.borrow_mut() = script);
    }

    fn take_ops() -> Vec<Op> {
        SCRIPT.with(|s| s.borrow().ops.clone())
    }

    struct MockTransport;

    impl Transport for MockTransport {
        fn connect(_cfg: &EngineConfig) -> Result<Self, EngineError> {
            SCRIPT.with(|s| s.borrow_mut().ops.push(Op::Connect));
            Ok(Self)
        }

        fn reconnect_after_reset(self, _cfg: &EngineConfig) -> Result<Self, EngineError> {
            SCRIPT.with(|s| {
                let mut st = s.borrow_mut();
                st.ops.push(Op::Reset);
                if let Some(Some(err)) = st.reconnect_errors.pop_front() {
                    return Err(err);
                }
                Ok(Self)
            })
        }

        fn reapply_setup(&self, _cfg: &EngineConfig) -> Result<(), EngineError> {
            Ok(())
        }

        fn device_info(&self) -> CoralUsbDeviceInfo {
            CoralUsbDeviceInfo {
                bus: 4,
                address: 3,
                vendor_id: CORAL_USB_VENDOR_ID_INITIALIZED,
                product_id: CORAL_USB_PRODUCT_ID_INITIALIZED,
            }
        }

        fn send(&self, tag: DescriptorTag, data: &[u8]) -> Result<(), CoralError> {
            SCRIPT.with(|s| {
                let mut st = s.borrow_mut();
                st.ops.push(Op::Send(tag, data.to_vec()));
                if let Some(Some(err)) = st.send_errors.pop_front() {
                    return Err(err);
                }
                Ok(())
            })
        }

        fn event(&self, _timeout: Duration) -> Result<EventPacket, CoralError> {
            SCRIPT.with(|s| {
                let mut st = s.borrow_mut();
                st.ops.push(Op::Event);
                st.events.pop_front().unwrap_or(Ok(EventPacket {
                    tag: 4,
                    offset: 0,
                    length: 0,
                }))
            })
        }

        fn read(&self, dst: &mut [u8], _timeout: Duration) -> Result<usize, CoralError> {
            SCRIPT.with(|s| {
                let mut st = s.borrow_mut();
                st.ops.push(Op::Read(dst.len()));
                match st.reads.pop_front() {
                    Some(ReadPlan::Bytes(bytes)) => {
                        let n = bytes.len().min(dst.len());
                        dst[..n].copy_from_slice(&bytes[..n]);
                        Ok(n)
                    }
                    Some(ReadPlan::Error(err)) => Err(err),
                    None => {
                        dst.fill(0xab);
                        Ok(dst.len())
                    }
                }
            })
        }
    }

    fn dummy_model(
        name: u8,
        input_bytes: usize,
        wire_output_bytes: usize,
        output_bytes: usize,
        param_len: usize,
    ) -> Arc<PreparedModel> {
        let blobs = vec![
            SerializedExecutableBlob {
                package_index: 0,
                executable_index: 0,
                executable_type: EXECUTABLE_TYPE_EXECUTION_ONLY,
                payload: vec![],
                instruction_bitstreams: vec![vec![0xE0 + name, 0x01]],
                parameters_stream: vec![],
                parameter_region: None,
            },
            SerializedExecutableBlob {
                package_index: 0,
                executable_index: 1,
                executable_type: EXECUTABLE_TYPE_PARAMETER_CACHING,
                payload: vec![],
                instruction_bitstreams: vec![vec![0xC0 + name, 0x02]],
                parameters_stream: vec![0xA0 + name; param_len],
                parameter_region: Some((0, param_len)),
            },
        ];
        Arc::new(
            PreparedModel::from_executables(
                &blobs,
                ModelSpec::new(input_bytes, wire_output_bytes, output_bytes),
                None,
            )
            .unwrap(),
        )
    }

    #[test]
    fn resident_batch_preloads_once_and_trims_wire_padding() {
        let mut script = Script::default();
        // Fragmented 1008-byte output across two reads: 512 + 496
        let mut part1 = vec![0u8; 512];
        for (i, b) in part1.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let mut part2 = vec![0u8; 496];
        for (i, b) in part2.iter_mut().enumerate() {
            *b = ((512 + i) % 251) as u8;
        }
        script.reads.push_back(ReadPlan::Bytes(part1.clone()));
        script.reads.push_back(ReadPlan::Bytes(part2.clone()));
        script.reads.push_back(ReadPlan::Bytes(vec![7u8; 1008]));
        reset_script(script);

        let model = dummy_model(1, 4, 1008, 1001, 16);
        let mut eng = EngineCore::<MockTransport>::open(EngineConfig::default()).unwrap();
        eng.load(Arc::clone(&model)).unwrap();
        // Repeated load of same Arc must emit zero USB traffic
        eng.load(Arc::clone(&model)).unwrap();

        let out = eng.invoke_batch(&[1, 2, 3, 4, 5, 6, 7, 8], 2).unwrap();
        assert_eq!(out.len(), 2002);
        assert_eq!(&out[..512], &part1[..]);
        assert_eq!(&out[512..1001], &part2[..489]);
        assert_eq!(&out[1001..2002], &vec![7u8; 1001][..]);

        let ops = take_ops();
        let param_sends = ops
            .iter()
            .filter(|op| matches!(op, Op::Send(DescriptorTag::Parameters, _)))
            .count();
        let input_sends = ops
            .iter()
            .filter(|op| matches!(op, Op::Send(DescriptorTag::InputActivations, _)))
            .count();
        assert_eq!(param_sends, 1);
        assert_eq!(input_sends, 2);
        assert_eq!(eng.status().invocations, 2);
        assert_eq!(eng.status().recoveries, 0);
    }

    #[test]
    fn model_switch_preloads_new_model_without_reset() {
        reset_script(Script::default());
        let a = dummy_model(1, 4, 8, 8, 8);
        let b = dummy_model(2, 4, 8, 8, 12);
        let mut eng = EngineCore::<MockTransport>::open(EngineConfig::default()).unwrap();
        eng.load(Arc::clone(&a)).unwrap();
        eng.load(Arc::clone(&b)).unwrap();
        eng.load(Arc::clone(&a)).unwrap();

        let ops = take_ops();
        assert!(!ops.contains(&Op::Reset));
        assert_eq!(eng.status().model_switches, 2);
        assert_eq!(eng.status().generation, 1);
    }

    #[test]
    fn failed_switch_recovers_once_and_loads_target() {
        let mut script = Script::default();
        // Model A preload: 2 sends (ok, ok). Model B preload: fail on 1st send -> reset -> 2 sends ok.
        script.send_errors.push_back(None);
        script.send_errors.push_back(None);
        script
            .send_errors
            .push_back(Some(CoralError::UsbError(rusb::Error::Timeout)));
        reset_script(script);

        let a = dummy_model(1, 4, 8, 8, 8);
        let b = dummy_model(2, 4, 8, 8, 12);
        let mut eng = EngineCore::<MockTransport>::open(EngineConfig::default()).unwrap();
        eng.load(Arc::clone(&a)).unwrap();
        eng.load(Arc::clone(&b)).unwrap();

        let ops = take_ops();
        assert_eq!(ops.iter().filter(|o| matches!(o, Op::Reset)).count(), 1);
        assert_eq!(eng.status().recoveries, 1);
        assert_eq!(eng.status().generation, 2);
        assert!(eng.status().resident);
    }

    #[test]
    fn invoke_failure_retries_only_failed_batch_item() {
        let mut script = Script::default();
        // Preload A: 2 sends. Item 0: instr + input (ok), output=11.
        // Item 1: instr + input (ok), read returns zero progress -> reset + preload A + retry item 1 -> output=22.
        script.reads.push_back(ReadPlan::Bytes(vec![0x11; 8]));
        script.reads.push_back(ReadPlan::Bytes(vec![])); // zero progress triggers recovery
        script.reads.push_back(ReadPlan::Bytes(vec![0x22; 8]));
        reset_script(script);

        let a = dummy_model(1, 4, 8, 8, 8);
        let mut eng = EngineCore::<MockTransport>::open(EngineConfig::default()).unwrap();
        eng.load(Arc::clone(&a)).unwrap();

        let out = eng.invoke_batch(&[1, 2, 3, 4, 5, 6, 7, 8], 2).unwrap();
        assert_eq!(&out[..8], &[0x11; 8]);
        assert_eq!(&out[8..16], &[0x22; 8]);
        assert_eq!(eng.status().recoveries, 1);
        assert_eq!(eng.status().invocations, 2);
    }

    #[test]
    fn recovery_exhaustion_leaves_engine_offline() {
        let mut script = Script::default();
        script.reads.push_back(ReadPlan::Bytes(vec![])); // fail 1
        script.reads.push_back(ReadPlan::Bytes(vec![])); // fail 2 after recovery
        reset_script(script);

        let a = dummy_model(1, 4, 8, 8, 8);
        let mut eng = EngineCore::<MockTransport>::open(EngineConfig::default()).unwrap();
        eng.load(Arc::clone(&a)).unwrap();

        let err = eng.invoke(&[1, 2, 3, 4]).unwrap_err();
        assert!(matches!(err, EngineError::RecoveryFailed { .. }));
        assert!(!eng.status().online);
        assert!(!eng.status().resident);
    }

    #[test]
    fn invalid_batch_rejected_before_usb_traffic() {
        reset_script(Script::default());
        let a = dummy_model(1, 4, 8, 8, 8);
        let mut eng = EngineCore::<MockTransport>::open(EngineConfig::default()).unwrap();
        eng.load(Arc::clone(&a)).unwrap();
        let before = take_ops().len();

        let err = eng.invoke_batch(&[1, 2, 3], 1).unwrap_err();
        assert!(matches!(
            err,
            EngineError::InvalidInput {
                expected: 4,
                actual: 3
            }
        ));
        assert_eq!(take_ops().len(), before);
    }

    #[test]
    fn dense_override_packs_weights_and_rejects_mismatches() {
        let blobs = vec![
            SerializedExecutableBlob {
                package_index: 0,
                executable_index: 0,
                executable_type: EXECUTABLE_TYPE_EXECUTION_ONLY,
                payload: vec![],
                instruction_bitstreams: vec![vec![1, 2]],
                parameters_stream: vec![],
                parameter_region: None,
            },
            SerializedExecutableBlob {
                package_index: 0,
                executable_index: 1,
                executable_type: EXECUTABLE_TYPE_PARAMETER_CACHING,
                payload: vec![],
                instruction_bitstreams: vec![vec![3, 4]],
                parameters_stream: vec![0u8; 64 * 64],
                parameter_region: Some((0, 64 * 64)),
            },
        ];

        let mut weights = vec![128u8; 64 * 64];
        weights[0] = 255;
        let prepared = PreparedModel::from_executables(
            &blobs,
            ModelSpec::new(64, 64, 64),
            Some(DenseOverride::U8 {
                rows: 64,
                cols: 64,
                data: &weights,
            }),
        )
        .unwrap();
        assert_eq!(prepared.preload_parameter_bytes(), 4096);
        assert_eq!(prepared.preload[0].parameters[0], 255);

        // Wrong dimensions must fail cleanly
        let bad = PreparedModel::from_executables(
            &blobs,
            ModelSpec::new(64, 64, 64),
            Some(DenseOverride::U8 {
                rows: 128,
                cols: 64,
                data: &vec![0u8; 128 * 64],
            }),
        );
        assert!(bad.is_err());
    }

    #[test]
    fn lifetime_recovery_cap_prevents_reset_storms() {
        let mut script = Script::default();
        script.reads.push_back(ReadPlan::Bytes(vec![])); // fail 1 -> rec 1
        script.reads.push_back(ReadPlan::Bytes(vec![0x11; 8])); // retry ok
        script.reads.push_back(ReadPlan::Bytes(vec![])); // fail 2 -> cap reached, no reset
        reset_script(script);

        let a = dummy_model(1, 4, 8, 8, 8);
        let cfg = EngineConfig {
            max_total_recoveries: 1,
            ..EngineConfig::default()
        };
        let mut eng = EngineCore::<MockTransport>::open(cfg).unwrap();
        eng.load(Arc::clone(&a)).unwrap();

        assert_eq!(eng.invoke(&[1, 2, 3, 4]).unwrap(), vec![0x11; 8]);
        assert_eq!(eng.status().recoveries, 1);

        let err = eng.invoke(&[1, 2, 3, 4]).unwrap_err();
        assert!(matches!(err, EngineError::ZeroProgress { .. }));
        assert_eq!(
            take_ops().iter().filter(|o| matches!(o, Op::Reset)).count(),
            1
        );
        assert!(!eng.status().online);
    }
}
