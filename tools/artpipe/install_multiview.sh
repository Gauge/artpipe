#!/usr/bin/env bash
# Optional offline MV-Adapter runtime for Linux x86-64, CPython 3.12 and CUDA 12.8.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
py="${ARTPIPE_PYTHON:-$PWD/comfyui/.venv/bin/python}"
[[ "$("$py" -B tools/artpipe/paths.py)" == "$PWD" ]] || {
    echo "Run this installer from the runtime checkout" >&2
    exit 1
}
df -h .
export XDG_CACHE_HOME="$PWD/data/artpipe/cache" TMPDIR="$PWD/data/artpipe/tmp"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" UV_LINK_MODE=hardlink UV_PYTHON_DOWNLOADS=never
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
dir="$PWD/packages/mvadapter"
mkdir -p "$dir" "$TMPDIR" "$UV_CACHE_DIR"
rev=4277e0018232bac82bb2c103caf0893cedb711be
archive="$dir/mv-adapter.tar.gz"
if [[ ! -f "$archive" ]]; then
    curl -fsSL --retry 3 "https://codeload.github.com/huanngzh/MV-Adapter/tar.gz/$rev" -o "$archive.part"
    mv "$archive.part" "$archive"
fi
echo "0a128de0438b26f0841e3376621718b6810d66872f4ca9ea4a339d213f81a3f9  $archive" | sha256sum --check
mkdir -p "$dir/source"
tar -xzf "$archive" --strip-components=1 -C "$dir/source" "MV-Adapter-$rev/mvadapter" "MV-Adapter-$rev/LICENSE"
if [[ ! -d "$dir/.venv" ]]; then
    uv venv "$dir/.venv" --python "$py"
fi
wheel="$dir/torch-2.11.0+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"
if [[ ! -f "$wheel" ]]; then
    curl -fsSL --retry 3 -C - -o "$wheel.part" \
        https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl
    mv "$wheel.part" "$wheel"
fi
echo "d252cf975fb18c94a85336323ad425f473df56dab35a44b00399bd70c7a3b997  $wheel" | sha256sum --check
uv pip install --python "$dir/.venv/bin/python" --only-binary=:all: \
    "$wheel" \
    diffusers==0.35.2 transformers==4.57.3 accelerate==1.12.0 huggingface-hub==0.36.0 \
    einops==0.8.1 safetensors==0.7.0 pillow==12.1.0 numpy==2.2.6
PYTHONPATH=tools/artpipe "$py" -B -c '
from fetch import download
from multiview import weights
for row in weights():
    download(row)
'
