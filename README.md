# Coral USB Oxidized

Rust-first SDK and reverse-engineering workspace for the Google Coral USB Accelerator.

The native Rust path uses `rusb` to load firmware, send instructions and weights,
and collect outputs from the Edge TPU. It can replay compiled models and
materialize specific Dense and Conv2D variants. The delegate examples require
the optional `legacy-runtime` feature.

## Start Here

- [Pi bridge](docs/pi_bridge.md) — build on a workstation, run on a remote Coral
- [Workload fit](docs/workload_fit.md) — video, Blender and LLM experiments
- [Native runtime and supported shapes](docs/active_path.md)
- [Capture corpus](captures/README.md) and [documentation index](docs/index.md)

## Remote Pi quick start

On the **workstation** with Rust, `uv`, `curl` and SSH access to a 64-bit Pi
with Docker and a dedicated USB bus:

```bash
export PI_HOST=dsh-pi     # SSH alias or user@host
rustup target add aarch64-unknown-linux-musl
scripts/pi_bridge.sh status
scripts/pi_bridge.sh setup
scripts/pi_bridge.sh probe
scripts/pi_bridge.sh bench
```

`setup` cross-compiles locally. `bench` initializes the stick if needed and
checks ten outputs per Dense model against the published hashes. The bridge
starts on demand over SSH. Older research harnesses under `scripts/` use
lab-specific paths and may compile on the Pi.

With FFmpeg installed on the workstation, run the persistent Coral worker or full video/audio analysis & auto-editing engine:

```bash
# Persistent SSH stdio worker benchmark (~0.28 ms/row on dense_2688)
python3 scripts/coral_client.py bench --model dense_2688 --rows 32

# Full video + audio analysis & FFmpeg auto-editing end-to-end test on Pi 5
uv run --no-project --with numpy python scripts/test_coral_media_e2e.py

# Analyze & auto-edit your own clip
uv run --no-project --with numpy python scripts/coral_media_engine.py clip.mp4 \
  --out-dir /tmp/coral-edit --audio-coral both --edit-mode highlight --target-duration 30

# Run full 18-layer Gemma-3-270M or the 3-model decision/reranker benchmark suite on Pi 5 Coral
uv run --no-project --with numpy --with tokenizers python scripts/coral_gemma3_270m.py --coral-layers 18 --prefill-bench
uv run --no-project --with numpy --with tokenizers python scripts/run_decision_suite.py
```

For a custom quantized linear layer, run the [projection parity example](docs/pi_bridge.md#check-a-custom-linear-projection).

## Conv2D research status

- Phase 4: single-op Conv2D `k=3`, same-product family rooted at `16x64`
- Phase 6: `H=8`, `EO=6496`, `p32/p64/p128`, widths `72..192` in steps of 4
- Phase 7: `H=12`, `EO=6512`, `p32/p64/p128`, widths `64..192` in steps of 8

The [published results](docs/phase7_full_control_boundary_2026-03-16.md) cover
more shapes than this checkout can replay. Bundled Conv2D `.tflite` pairs cover
Phase 7 `12x128` (anchor) and `12x176/184/192` for all three channel counts.

## Direct USB setup (optional, Debian host with a locally attached stick)

### 1) System packages

```bash
sudo apt-get update
sudo apt-get install -y \
  git curl build-essential pkg-config libusb-1.0-0-dev
```

### 2) USB permissions

```bash
cat <<'EOF' | sudo tee /etc/udev/rules.d/71-edgetpu.rules >/dev/null
SUBSYSTEMS=="usb", ATTRS{idVendor}=="1a6e", ATTRS{idProduct}=="089a", MODE="0664", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEMS=="usb", ATTRS{idVendor}=="18d1", ATTRS{idProduct}=="9302", MODE="0664", GROUP="plugdev", TAG+="uaccess"
EOF
sudo usermod -aG plugdev "$USER"
sudo udevadm control --reload-rules
sudo udevadm trigger
```

### 3) Active smoke checks

```bash
cargo check --lib
cargo run --example rusb_control_plane_probe -- --verbose-configs
cargo run --example rusb_serialized_exec_replay -- --help
```

### 4) Compatibility stack, only if explicitly needed

```bash
sudo apt-get install -y gnupg
sudo mkdir -p /etc/apt/keyrings
curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | \
  sudo gpg --dearmor -o /etc/apt/keyrings/coral-edgetpu.gpg
echo "deb [signed-by=/etc/apt/keyrings/coral-edgetpu.gpg] https://packages.cloud.google.com/apt coral-edgetpu-stable main" | \
  sudo tee /etc/apt/sources.list.d/coral-edgetpu.list >/dev/null
sudo apt-get update
sudo apt-get install -y libedgetpu1-std libedgetpu-dev libtensorflow-lite-dev
```

See `docs/legacy_compatibility.md` for when that stack is still useful.

## Quick Entry Points

Offline checks on the workstation:

```bash
cargo test --locked --all-targets
python3 captures/importers/validate_frontier00_contract.py
cargo run --bin conv_k3_eo_emit -- --family-spec templates/phase7_conv2d_k3_h12_corridor_6512/family.json --channels 64 --target-height 12 --target-width 192 --out-report /tmp/conv_k3_eo_emit_phase7.json
```

Compatibility examples:

```bash
cargo run --features legacy-runtime --example basic_usage
cargo run --features legacy-runtime --example cpu_vs_edgetpu_mvp -- --help
```

Offline compiled-artifact inspection:

```bash
python3 tools/extract_edgetpu_package.py extract /tmp/model_edgetpu.tflite --out /tmp/edgetpu_extract
python3 tools/parse_edgetpu_executable.py /tmp/edgetpu_extract/package_000
```

## Documentation Map

- `docs/index.md`: docs landing page
- `docs/active_path.md`: current runtime path, published families, validation entry points
- `docs/examples.md`: runnable examples, workflows, and workload deep dives
- `docs/legacy_compatibility.md`: non-active delegate/compiler/TFLite surfaces
- `docs/archive_index.md`: historical notes and archive routing
- `tools/README.md`: current tool taxonomy
- `WORKLOG.md`: chronological work log

## Device Behavior

Coral USB commonly appears as:

- Initial: `1a6e:089a`
- After init/runtime activity: `18d1:9302`

Both IDs are expected and should be covered by udev rules.
