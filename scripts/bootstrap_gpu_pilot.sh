#!/usr/bin/env bash
# Install/check packages on local disk. Never downloads weights or starts training.
set -euo pipefail
cd "$(dirname "$0")/.."
venv="${1:-/opt/ropot/venv}"
state="${ROPOT_BOOT_STATE:-/workspace/bootstrap}"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
mountpoint -q /workspace
mkdir -p "$(dirname "$venv")" "$state"
case "$(findmnt -n -o FSTYPE -T "$(dirname "$venv")")" in
  fuse*|nfs*|cifs) echo 'The venv must be on local container disk.' >&2; exit 2 ;;
esac
python3.12 -c 'import sys; assert sys.version_info[:2] == (3, 12)'
exec 9>"$venv.lock"
flock 9
if [[ ! -f "$venv/.ropot-ready" ]]; then
  python3.12 -m venv "$venv"
  constraints=()
  [[ ! -f "$state/environment.txt" ]] || constraints=(-c "$state/environment.txt")
  "$venv/bin/python" -m pip install --no-cache-dir --only-binary=:all: "${constraints[@]}" --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
  "$venv/bin/python" -m pip install --no-cache-dir --only-binary=:all: "${constraints[@]}" -r requirements-gpu-pilot.txt
fi
source "$venv/bin/activate"
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys, torch
assert sys.version_info[:2] == (3, 12)
for line in Path('requirements-gpu-pilot.txt').read_text().splitlines():
    if line and not line.startswith('#'):
        name, wanted = line.split('==')
        assert version(name).split('+')[0] == wanted, (name, version(name), wanted)
assert torch.version.cuda == '13.2', torch.version.cuda
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
python -m pip check
record=$(mktemp)
trap 'rm -f "$record"' EXIT
python -m pip freeze | LC_ALL=C sort > "$record"
if [[ -f "$state/environment.txt" ]]; then
  diff -u <(LC_ALL=C sort "$state/environment.txt") "$record"
else
  cp "$record" "$state/environment.txt"
fi
touch "$venv/.ropot-ready"
echo "Environment ready: source $venv/bin/activate"
