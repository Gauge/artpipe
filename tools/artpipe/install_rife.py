"""Opt-in Practical-RIFE CPU installation. Never changes the runner or ComfyUI."""

import hashlib
import os
import shutil
import subprocess
from urllib.request import urlopen

from interpolate import LOCK, python_path
from paths import runtime_home, runtime_path


def install(row):
    dest = runtime_path(row["path"])
    if dest.exists():
        data = dest.read_bytes()
    else:
        with urlopen(row["url"], timeout=120) as response:
            data = response.read(row["bytes"] + 1)
    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"RIFE digest mismatch for {dest}. Existing files preserved.")
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("xb") as f:
            f.write(data)
    return dest


def weights():
    """Fetch the pinned file the worker loads. An existing verified one is kept."""
    from model_records import recipe
    for row in recipe("rife")["files"]:
        install(row)


def main():
    if shutil.disk_usage(runtime_home).free < 1024**3:
        raise OSError("Allow at least 1 GiB of free space for RIFE and CPU PyTorch")
    root = runtime_path("packages/rife")
    cache = runtime_path("data/artpipe/cache/uv")
    temp = runtime_path("data/artpipe/tmp")
    temp.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(temp), UV_CACHE_DIR=str(cache), UV_LINK_MODE="hardlink",
                      UV_PYTHON_DOWNLOADS="never")
    weights()
    if not python_path().exists():
        subprocess.run(["uv", "venv", "--python", "3.12", root / ".venv"], check=True)
    subprocess.run(["uv", "pip", "install", "--python", python_path(), "--index",
                    "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match",
                    "-r", LOCK.with_name("rife-requirements.txt")], check=True)


if __name__ == "__main__":
    main()
