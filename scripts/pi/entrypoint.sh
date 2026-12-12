#!/usr/bin/env bash
set -euo pipefail
exec 9>/lock
flock -n 9 || {
    echo "Coral bridge busy (another worker or job holds the USB lock)" >&2
    exit 1
}
exec ./coral_worker "$@"
