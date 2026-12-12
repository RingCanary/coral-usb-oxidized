#!/usr/bin/env bash
# Runs inside the disposable Pi container. Only batch output goes to stdout.
set -euo pipefail

replay=(./rusb_serialized_exec_replay --firmware firmware.bin
    --bootstrap-known-good-order --reset-before-claim --post-reset-sleep-ms 1200)

case "$1" in
    probe)
        ./rusb_control_plane_probe --claim-interface --verbose-configs | tee /tmp/log
        grep -q '^Claimed interface 0' /tmp/log
        ;;
    bench)
        for dim in 2048 2304 2688; do
            case "$dim" in
                2048) hash=0x3ce2a859ce7ed025 ;;
                2304) hash=0x84600c709be258c4 ;;
                2688) hash=0xfbbb82020e13d160 ;;
            esac
            "${replay[@]}" --model "dense_${dim}x${dim}_quant_edgetpu.tflite" \
                --input-bytes "$dim" --output-bytes "$dim" --runs 10 | tee /tmp/log
            if [[ $(grep -Fc "Output: bytes=$dim fnv1a64=$hash " /tmp/log) != 10 ]]; then
                echo "Mismatch: expected 10 outputs of $dim bytes with hash $hash" >&2
                exit 1
            fi
            echo "Verified ${dim}x${dim}: $hash"
        done
        ;;
    frames|dense|project)
        if [[ "$1" == frames ]]; then
            # MobileNet's 1,001 scores are padded to a 16-byte boundary.
            replay+=(--model mobilenet.tflite --input-bytes 150528 --output-bytes 1008)
        else
            replay+=(--family-profile dense_2688x2688_family_profile.json)
            if [[ "$1" == project ]]; then
                dd of=/tmp/weights bs=2688 count=2688 iflag=fullblock status=none
                replay+=(--weights-row-major-u8-file /tmp/weights)
            fi
        fi
        cat > /tmp/in
        "${replay[@]}" --runs "$2" --input-batch-file /tmp/in --output-batch-file /tmp/out >&2
        if [[ "$1" == frames ]]; then
            for ((i=0; i<$2; i++)); do
                dd if=/tmp/out bs=1001 count=1 iflag=skip_bytes skip=$((i * 1008)) status=none
            done
        else
            cat /tmp/out
        fi
        ;;
    *) exit 2 ;;
esac
