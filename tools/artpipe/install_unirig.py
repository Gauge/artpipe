"""Install the pinned CPU skeleton predictor on Linux x86_64. Requires uv and Python 3.12."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

import rigging
from paths import runtime_home
from runs import sha

ARCHIVE = "ebdda5907b520b6ccfa0524f5050c7141475d203289052e9c39024fae039c1a1"


def download(url, path, expected):
    if path.exists():
        if sha(path) != expected:
            raise ValueError(f"Unexpected digest for {path}. Move it aside before installing.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        with urllib.request.urlopen(url, timeout=180) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if sha(tmp) != expected:
            raise ValueError(f"Unexpected digest from {url}")
        tmp.replace(path)


def prepare(src):
    # The upstream registry imports Pointcept eagerly. Drop just the four
    # entries for this unused CUDA skin encoder in the private installation.
    registry = src / "src/model/parse_encoder.py"
    lines = registry.read_text().splitlines(keepends=True)
    used = [line for line in lines if "ptv3" not in line.lower()]
    if len(lines) - len(used) == 4:
        registry.write_text("".join(used))
    elif used != lines:
        raise ValueError("Unexpected encoder registry in UniRig source")


def main():
    home = runtime_home
    python, src, weights = rigging.runtime()
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise RuntimeError("The pinned torch-cluster wheel needs Linux x86_64")
    if shutil.disk_usage(home).free < 4 * 1024**3:
        raise OSError("Reserve at least 4 GiB for UniRig and the uv tool environment")
    package = src.parent
    archive = package / "unirig.tar.gz"
    download("https://codeload.github.com/VAST-AI-Research/UniRig/tar.gz/" + rigging.SOURCE_REV,
             archive, ARCHIVE)
    if not src.exists():
        with tempfile.TemporaryDirectory(dir=package) as tmp:
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            (Path(tmp) / ("UniRig-" + rigging.SOURCE_REV)).rename(src)
    prepare(src)
    download(rigging.MODEL, weights, rigging.WEIGHTS)
    env = {**os.environ, "UV_CACHE_DIR": str(home / "data/artpipe/cache/uv"),
           "UV_PYTHON_DOWNLOADS": "never", "TMPDIR": str(package)}
    if not python.exists():
        interpreter = sys.executable if sys.version_info[:2] == (3, 12) else "3.12"
        subprocess.run(["uv", "venv", "--python", interpreter, package / ".venv"], check=True, env=env)
    pins = rigging.ROOT / "workflows/artpipe/unirig-requirements.txt"
    subprocess.run(["uv", "pip", "install", "--python", python, "--link-mode", "hardlink",
                    "--extra-index-url", "https://download.pytorch.org/whl/cpu", "-r", pins],
                   check=True, env=env)


if __name__ == "__main__":
    main()
