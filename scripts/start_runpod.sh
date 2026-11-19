#!/usr/bin/env bash
# RunPod container entrypoint. Keep the image's SSH startup behavior.
set -euo pipefail
mountpoint -q /workspace
mkdir -p /workspace/bootstrap/logs
printf 'running\n' > /workspace/bootstrap/setup.exit
log="/workspace/bootstrap/logs/setup-$(date -u +%Y%m%dT%H%M%SZ).log"
(
  set +e
  python3 /workspace/bootstrap/setup_runpod.py
  result=$?
  printf '%s\n' "$result" > /workspace/bootstrap/setup.exit
  exit "$result"
) > "$log" 2>&1 &
exec /start.sh
