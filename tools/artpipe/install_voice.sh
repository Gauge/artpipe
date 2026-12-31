#!/usr/bin/env bash
# Optional Qwen CustomVoice add-on, isolated from the ComfyUI installation.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
py="$PWD/comfyui/.venv/bin/python"
if [[ ! -x "$py" ]] || [[ "$("$py" -B -S tools/artpipe/paths.py)" != "$PWD" ]]; then
    echo "Install voice packages from the runtime checkout with ComfyUI installed." >&2
    exit 1
fi
export HOME="$PWD/data/artpipe/qwen" XDG_CACHE_HOME="$PWD/data/artpipe/cache"
export TMPDIR="$PWD/data/artpipe/tmp" UV_CACHE_DIR="$PWD/data/artpipe/cache/uv"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$HOME" "$TMPDIR" "$UV_CACHE_DIR" packages/voice
uv pip install --python "$py" --target "$PWD/packages/voice" --no-deps -r workflows/artpipe/voice-requirements.txt
"$py" -B - <<'PY'
import sys
sys.path.insert(0, "tools/artpipe")
from fetch import download
from model_records import lock_rows
for item in lock_rows("workflows/artpipe/voice.lock.json"):
    download(item)
PY

