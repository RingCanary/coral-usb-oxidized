#!/usr/bin/env bash
# Keep the USB protocol local to the Pi. Cross-compile on the workstation only.
set -euo pipefail
host=${PI_HOST:-dsh-pi}
ssh_pi() { ssh -T -o BatchMode=yes -- "$host" "$@"; }

usage() {
    cat >&2 <<EOF
Usage: PI_HOST=dsh-pi $0 <command> [args...]

Setup & inspection:
  setup                       Cross-compile on workstation and stage binaries + verified models on Pi
  status                      Show Coral USB state and coral-worker daemon status
  probe                       Open and claim Coral USB interface 0
  bench                       Verify 10x Dense 2048/2304/2688 replay hashes

Persistent inference worker (recommended):
  serve                       Run persistent CRL1 RPC worker over SSH stdio (zero open ports)
  start [--tailnet] [--port P] [--reset-on-switch]
                              Start persistent coral-worker TCP daemon container on Pi
  stop                        Stop and remove coral-worker daemon container
  logs [--tail N]             Print coral-worker daemon logs

One-shot batch commands:
  dense ROWS                  Run bundled 2688x2688 Dense on stdin rows
  project ROWS                Run custom 2688x2688 weights + stdin rows
  frames COUNT                Run MobileNet V1 224 on stdin RGB24 frames
EOF
}

mode=${1:-}
shift || true

case "$mode" in
    setup)
        cd "$(dirname "$0")/.."
        target=aarch64-unknown-linux-musl
        export PATH="$HOME/.cargo/bin:$PATH"
        # Zig compiles vendored libusb. Rust's own linker handles static musl.
        RUSTFLAGS="-C linker=rust-lld" uvx --from cargo-zigbuild==0.24.1 \
            --with ziglang==0.14.1 cargo-zigbuild zigbuild \
            --locked --release --target "$target" --features rusb/vendored \
            --bin coral_worker \
            --example rusb_control_plane_probe --example rusb_serialized_exec_replay
        rel="${CARGO_TARGET_DIR:-target}/$target/release"
        stage=$(mktemp -d)
        trap 'rm -rf "$stage"' EXIT
        mkdir -p "$stage/models"
        cp "$rel/coral_worker" \
            "$rel/examples/rusb_control_plane_probe" \
            "$rel/examples/rusb_serialized_exec_replay" \
            scripts/pi/run.sh scripts/pi/entrypoint.sh \
            templates/dense_*_quant_edgetpu.tflite \
            templates/dense_2688x2688_family_profile.json \
            "$stage/"
        chmod +x "$stage/entrypoint.sh" "$stage/run.sh" "$stage/coral_worker"
        cp scripts/pi/manifest.json "$stage/models/"
        cp templates/dense_*_quant_edgetpu.tflite "$stage/models/"

        curl -fsSL --retry 3 -o "$stage/firmware.bin" \
            https://raw.githubusercontent.com/google-coral/libedgetpu/14eee1a076aa1af7ec1ae3c752be79ae2604a708/driver/usb/apex_latest_single_ep.bin
        curl -fsSL --retry 3 -o "$stage/mobilenet.tflite" \
            https://raw.githubusercontent.com/google-coral/test_data/104342d2d3480b3e66203073dac24f4e2dbb4c41/mobilenet_v1_1.0_224_quant_edgetpu.tflite
        curl -fsSL --retry 3 -o "$stage/models/mobilenet_embed.tflite" \
            https://raw.githubusercontent.com/google-coral/test_data/104342d2d3480b3e66203073dac24f4e2dbb4c41/mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu.tflite
        curl -fsSL --retry 3 -o "$stage/models/voice_commands_v0.8.tflite" \
            https://raw.githubusercontent.com/google-coral/project-keyword-spotter/43a5fd0578c75c9140b4f057de74f2dbac96ceff/models/voice_commands_v0.8_edgetpu.tflite
        cp "$stage/mobilenet.tflite" "$stage/models/mobilenet.tflite"

        cd "$stage"
        sha256sum -c - <<'HASHES'
3b07311b174b81fd14fd2c887f40d646c0ebf2f140cc5ee5cf8befa0f3e3dc7f  firmware.bin
c1c8272e77dc8712fbb0e14be822c266fa1706671cbee8ef1631dc9739df6b6f  mobilenet.tflite
c1c8272e77dc8712fbb0e14be822c266fa1706671cbee8ef1631dc9739df6b6f  models/mobilenet.tflite
33a249155302975d7e28f72a5250903cdf7f7afb7bd1ceec3d2cd8ca9ce6a609  models/mobilenet_embed.tflite
0febad33deb61fcf1c3b65a2542f40b24c3480bec7813296b82c503bf99f02cb  models/voice_commands_v0.8.tflite
HASHES

        # Expand HOME and other remote variables on the Pi.
        # shellcheck disable=SC2016
        tar -cf - . | ssh_pi '
            set -eu
            if docker ps -q -f name=^/coral-worker$ | grep -q .; then
                echo "Stop coral-worker daemon before running setup (scripts/pi_bridge.sh stop)" >&2
                exit 1
            fi
            exec 9>"$HOME/.coral-usb-oxidized.lock"
            flock -n 9 || { echo "Coral bridge busy" >&2; exit 1; }
            test "$(uname -m)" = aarch64
            docker image inspect debian:trixie-slim >/dev/null 2>&1 || docker pull debian:trixie-slim
            dir="$HOME/.local/share/coral-usb-oxidized"
            mkdir -p "$dir/models"
            tar -xf - -C "$dir"
        '
        exit ;;

    status)
        # shellcheck disable=SC2016
        ssh_pi '
            set -eu
            lsusb | grep -E " (1a6e:089a|18d1:9302) " || echo "Coral USB: not detected"
            state=$(docker inspect -f "{{.State.Status}} {{range \$p, \$conf := .NetworkSettings.Ports}}{{\$p}}->{{(index \$conf 0).HostIp}}:{{(index \$conf 0).HostPort}} {{end}}" coral-worker 2>/dev/null || true)
            if [ -n "$state" ]; then
                echo "coral-worker daemon: $state"
            else
                echo "coral-worker daemon: stopped"
            fi
        '
        exit ;;

    serve)
        extra_flags=()
        while (($# > 0)); do
            case "$1" in
                --reset-on-switch|--reinit-on-switch) extra_flags+=("$1"); shift ;;
                *) echo "unknown serve option: $1" >&2; exit 2 ;;
            esac
        done
        # Persistent CRL1 binary-framed worker over SSH stdio (zero open ports).
        # shellcheck disable=SC2016
        exec ssh -T -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -- "$host" \
            "set -- ${extra_flags[*]};" '
            set -eu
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
            touch "$HOME/.coral-usb-oxidized.lock"
            exec docker run --rm -i --network none --read-only --cap-drop ALL \
                --security-opt no-new-privileges --cpus 1 \
                --user "$(id -u):$(stat -c %g "$path/$node")" \
                --mount "type=bind,src=$HOME/.local/share/coral-usb-oxidized,dst=/coral,readonly" \
                --mount "type=bind,src=$HOME/.coral-usb-oxidized.lock,dst=/lock" \
                --tmpfs /tmp:size=128m --mount "type=bind,src=$path,dst=$path" \
                --device-cgroup-rule "c 189:* rw" -w /coral \
                debian:trixie-slim ./entrypoint.sh --stdio \
                --firmware /coral/firmware.bin --models-dir /coral/models "$@"
        ' ;;

    start)
        bind_mode=loopback
        port=8787
        reset_flag=""
        while (($# > 0)); do
            case "$1" in
                --tailnet) bind_mode=tailnet; shift ;;
                --port) port="$2"; shift 2 ;;
                --reset-on-switch) reset_flag="--reset-on-switch"; shift ;;
                *) echo "unknown start option: $1" >&2; exit 2 ;;
            esac
        done
        [[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] || { echo "invalid port: $port" >&2; exit 2; }
        # shellcheck disable=SC2016
        ssh_pi "bind_mode=$bind_mode; port=$port; reset_flag='$reset_flag';" '
            set -eu
            if docker ps -q -f name=^/coral-worker$ | grep -q .; then
                echo "coral-worker is already running" >&2
                exit 1
            fi
            docker rm -f coral-worker >/dev/null 2>&1 || true
            if [ "$bind_mode" = tailnet ]; then
                bind_ip=$(tailscale ip -4 | head -n 1)
                test -n "$bind_ip"
            else
                bind_ip=127.0.0.1
            fi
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
            touch "$HOME/.coral-usb-oxidized.lock"
            docker run -d --name coral-worker \
                -p "$bind_ip:$port:8787" \
                --read-only --cap-drop ALL --security-opt no-new-privileges \
                --cpus 1 \
                --user "$(id -u):$(stat -c %g "$path/$node")" \
                --mount "type=bind,src=$HOME/.local/share/coral-usb-oxidized,dst=/coral,readonly" \
                --mount "type=bind,src=$HOME/.coral-usb-oxidized.lock,dst=/lock" \
                --tmpfs /tmp:size=128m --mount "type=bind,src=$path,dst=$path" \
                --device-cgroup-rule "c 189:* rw" -w /coral \
                debian:trixie-slim ./entrypoint.sh --listen 0.0.0.0:8787 \
                --firmware /coral/firmware.bin --models-dir /coral/models $reset_flag >/dev/null
            sleep 1
            docker logs coral-worker 2>&1 | tail -n 5
            echo "Listening on $bind_ip:$port"
        '
        exit ;;

    stop)
        # shellcheck disable=SC2016
        ssh_pi '
            set -eu
            if docker ps -aq -f name=^/coral-worker$ | grep -q .; then
                docker stop -t 10 coral-worker >/dev/null 2>&1 || true
                docker rm -f coral-worker >/dev/null 2>&1 || true
                echo "coral-worker stopped"
            else
                echo "coral-worker not running"
            fi
        '
        exit ;;

    logs)
        tail_n=50
        if [[ "${1:-}" == "--tail" ]]; then
            tail_n="${2:-50}"
        fi
        [[ "$tail_n" =~ ^[1-9][0-9]*$ ]] || { echo "invalid --tail: $tail_n" >&2; exit 2; }
        ssh_pi "docker logs --tail $tail_n coral-worker"
        exit ;;

    probe|bench)
        [[ $# == 0 ]] || { usage; exit 2; }
        exec </dev/null
        arg1="" ;;

    frames|dense|project)
        [[ $# == 1 && $1 =~ ^[1-9][0-9]{0,2}$ ]] || { usage; exit 2; }
        arg1="$1" ;;

    *)
        usage
        exit 2 ;;
esac

# One-shot path: mount the dedicated bus directory so libusb can rediscover
# the runtime device without exposing other buses.
# Only the validated mode and row count expand locally.
# shellcheck disable=SC2016
ssh_pi "set -- $mode $arg1;" '
    set -eu
    exec 9>"$HOME/.coral-usb-oxidized.lock"
    flock -n 9 || {
        if docker ps -q -f name=^/coral-worker$ | grep -q .; then
            echo "coral-worker daemon is running; stop it first or connect to it directly" >&2
        else
            echo "Coral bridge busy" >&2
        fi
        exit 1
    }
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
