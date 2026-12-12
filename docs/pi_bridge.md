# Run Coral jobs over SSH

`scripts/pi_bridge.sh` uses one SSH connection per job. USB stays local to
the Raspberry Pi, including the firmware upload and any re-enumeration.
There is no USB/IP export, listening port or idle daemon to start.

## Install once, from the workstation

- Linux workstation: Rust via rustup, `uv`, `curl`, `tar`, `sha256sum`, SSH.
- Pi: 64-bit Linux, `lsusb`, `flock`, Docker access for the SSH user, and
  exactly one Coral on a bus with only the root hub and stick. The account
  must be able to connect without an interactive SSH prompt.

```bash
export PI_HOST=dsh-pi  # default; SSH config handles usernames and keys
rustup target add aarch64-unknown-linux-musl
scripts/pi_bridge.sh status  # 1a6e:089a = cold, 18d1:9302 = running
scripts/pi_bridge.sh setup
scripts/pi_bridge.sh probe   # open and claim interface 0
scripts/pi_bridge.sh bench   # cold boot if needed, then three Dense checks
```

`setup` builds static ARM64 binaries on the workstation with vendored libusb.
It downloads the [single-endpoint firmware](https://github.com/google-coral/libedgetpu/tree/14eee1a076aa1af7ec1ae3c752be79ae2604a708/driver/usb)
and [compiled MobileNet V1](https://github.com/google-coral/test_data/tree/104342d2d3480b3e66203073dac24f4e2dbb4c41),
verifies both SHA-256 values, and copies runtime files to
`~/.local/share/coral-usb-oxidized/` on the Pi. Repeat after changing the
binaries, models or `scripts/pi/run.sh`. The Pi only pulls the Debian runtime
image and runs jobs. It needs neither Cargo nor the legacy delegate stack.

Jobs use a one-CPU, network-disabled container, a read-only runtime mount
and temporary batch files in RAM. The bridge locks one job at a time per
SSH account. It mounts just the selected USB bus because the stick changes
address on cold boot. If the bus is shared, move the stick to a dedicated
USB 3 port. If opening it fails, check the device node's group permissions
for both USB IDs. Stop other users of the stick before running a job.

## Batch protocol

Send a complete batch on standard input. Diagnostics go to stderr; stdout
contains concatenated raw output rows only. Check the exit status and length.
Use 1–999 rows, preferably small batches. Startup, resets, model loading and
SSH transfer are outside the `Run timing` figures.

| Command | Bytes per input row | Bytes per output row |
| --- | ---: | ---: |
| `dense N` | 2,688 raw activation bytes | 2,688 raw activations |
| `project N` | 2,688 bytes after one weight matrix per job | 2,688 raw activations |
| `frames N` | 224 × 224 × 3 RGB bytes | 1,001 quantized class scores |

`dense` uses fixed weights from the bundled 2688-square template. Test a
repeatable input against the [reference hashes](dense_gemm_replay_benchmark_2026-03-06.md):

```bash
python3 -c 'import sys; sys.stdout.buffer.write(bytes(i % 251 for i in range(2688)))' |
  scripts/pi_bridge.sh dense 1 > /tmp/coral-row.bin
```

Expect `fnv1a64=0xfbbb82020e13d160` on the **Output** line. `bench`
checks the reference hashes automatically for ten runs of each model.

## Classify video samples

```bash
python3 scripts/classify_video.py clip.mp4 --fps 1 --frames 8
```

FFmpeg decodes and resizes the samples locally. The script sends the RGB
batch over SSH and prints one ImageNet label and quantized score per sample.
By default it fetches and verifies `imagenet_labels.txt` from the same Coral
test-data revision as the model. Use `--labels PATH` for an offline copy.
The USB reply is **1,008** bytes per row; the runner drops seven trailing
padding bytes. Reading only 1,001 bytes from the device causes a USB overflow.

## Check a custom linear projection

`project N` accepts one row-major matrix `W[output,input]` (2,688² bytes)
followed by `N` input rows. Encode both signed weights and activations as
**offset binary** (`q + 128`). Raw two's-complement weights can saturate the
output. The template fixes the requantization scale; this is a single linear
operation, without bias, attention, or a tokenizer.

Run from the repo root. All CPU reference math happens on the workstation:

```bash
uv run --no-project --with numpy python - <<'PY'
import subprocess
import numpy as np

n = 2688
rng = np.random.default_rng(42)
w = rng.integers(-8, 9, (n, n), dtype=np.int8)
x = rng.integers(-16, 17, (16, n), dtype=np.int8)

def wire(a):
    return (a.astype(np.int16) + 128).astype(np.uint8).tobytes()

y = subprocess.check_output(["scripts/pi_bridge.sh", "project", "16"],
                            input=wire(w) + wire(x))
acc = x.astype(np.int32) @ w.astype(np.int32).T
expected = np.rint(acc / 127).clip(-128, 127)
assert y == wire(expected)
print(f"{len(y)} output bytes matched")
PY
```

See [workload fit and measurements](workload_fit.md) for how to interpret
the timing and what to try next.
