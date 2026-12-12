#!/usr/bin/env bash
# Keep the USB protocol local to the Pi. Send one job per SSH connection.
set -euo pipefail
host=${PI_HOST:-dsh-pi}
ssh_pi() { ssh -T -o BatchMode=yes -- "$host" "$@"; }

usage() {
    echo "Usage: PI_HOST=dsh-pi $0 setup | status | probe | bench | dense ROWS | project ROWS | frames COUNT" >&2
}

mode=${1:-}
case "$mode" in
    setup)
        cd "$(dirname "$0")/.."
        target=aarch64-unknown-linux-musl
        export PATH="$HOME/.cargo/bin:$PATH"
        # Zig compiles vendored libusb. Rust's own linker handles static musl.
        RUSTFLAGS="-C linker=rust-lld" uvx --from cargo-zigbuild==0.24.1 \
            --with ziglang==0.14.1 cargo-zigbuild zigbuild \
            --locked --release --target "$target" --features rusb/vendored \
            --example rusb_control_plane_probe --example rusb_serialized_exec_replay
        bin="${CARGO_TARGET_DIR:-target}/$target/release/examples"
        stage=$(mktemp -d)
        trap 'rm -rf "$stage"' EXIT
        cp "$bin"/{rusb_control_plane_probe,rusb_serialized_exec_replay} \
            scripts/pi/run.sh templates/dense_*_quant_edgetpu.tflite \
            templates/dense_2688x2688_family_profile.json "$stage/"
        curl -fsSL --retry 3 -o "$stage/firmware.bin" \
            https://raw.githubusercontent.com/google-coral/libedgetpu/14eee1a076aa1af7ec1ae3c752be79ae2604a708/driver/usb/apex_latest_single_ep.bin
        curl -fsSL --retry 3 -o "$stage/mobilenet.tflite" \
            https://raw.githubusercontent.com/google-coral/test_data/104342d2d3480b3e66203073dac24f4e2dbb4c41/mobilenet_v1_1.0_224_quant_edgetpu.tflite
        cd "$stage"
        sha256sum -c - <<'HASHES'
3b07311b174b81fd14fd2c887f40d646c0ebf2f140cc5ee5cf8befa0f3e3dc7f  firmware.bin
c1c8272e77dc8712fbb0e14be822c266fa1706671cbee8ef1631dc9739df6b6f  mobilenet.tflite
HASHES
        # Expand HOME and other remote variables on the Pi.
        # shellcheck disable=SC2016
        tar -cf - . | ssh_pi '
            set -eu
            exec 9>"$HOME/.coral-usb-oxidized.lock"
            flock -n 9 || { echo "Coral bridge busy" >&2; exit 1; }
            test "$(uname -m)" = aarch64
            docker image inspect debian:trixie-slim >/dev/null 2>&1 || docker pull debian:trixie-slim
            dir="$HOME/.local/share/coral-usb-oxidized"
            mkdir -p "$dir"
            tar -xf - -C "$dir"
        '
        exit ;;
    status) ssh_pi 'lsusb | grep -E " (1a6e:089a|18d1:9302) "'; exit ;;
    probe|bench) [[ $# == 1 ]] || { usage; exit 2; }; exec </dev/null ;;
    frames|dense|project)
        [[ $# == 2 && $2 =~ ^[1-9][0-9]{0,2}$ ]] || { usage; exit 2; }
        ;;
    *) usage; exit 2 ;;
esac

# A cold boot changes the device number. Mount the dedicated bus directory
# so libusb can rediscover the runtime device without exposing other buses.
# Only the validated mode and row count expand locally.
# shellcheck disable=SC2016
ssh_pi "set -- $mode ${2:-};" '
    set -eu
    exec 9>"$HOME/.coral-usb-oxidized.lock"
    flock -n 9 || { echo "Coral bridge busy" >&2; exit 1; }
    devices=$(lsusb)
    bus=$(echo "$devices" | awk "/ (1a6e:089a|18d1:9302) / {print \$2}")
    case "$bus" in
        [0-9][0-9][0-9]) ;;
        *) echo "Expected one Coral USB device" >&2; exit 1 ;;
    esac
    if [ "$(echo "$devices" | grep -c "^Bus $bus ")" != 2 ]; then
        echo "USB bus $bus is shared; use a dedicated port" >&2
        exit 1
    fi
    path=/dev/bus/usb/$bus
    node=$(echo "$devices" | awk "/ (1a6e:089a|18d1:9302) / {print substr(\$4,1,3)}")
    exec docker run --rm -i --network none --read-only --cap-drop ALL --cpus 1 \
        --user "$(id -u):$(stat -c %g "$path/$node")" \
        --mount "type=bind,src=$HOME/.local/share/coral-usb-oxidized,dst=/coral,readonly" \
        --tmpfs /tmp:size=192m --mount "type=bind,src=$path,dst=$path" \
        --device-cgroup-rule "c 189:* rw" -w /coral debian:trixie-slim bash run.sh "$@"
'
