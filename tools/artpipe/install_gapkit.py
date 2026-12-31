"""Install the pinned Linux CPU tools in the shared Artpipe runtime."""
import argparse
import json
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from paths import runtime_path


def fetch(folder, name, url, digest):
    path = folder / name
    with urlopen(url, timeout=120) as stream, path.open("wb") as out:
        shutil.copyfileobj(stream, out)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {url}")
    return path


def fontatlas(tmp, output):
    # Requires a C++ compiler, CMake, FreeType and libpng development files.
    source = tmp / "msdf-atlas-gen-1.3"
    atlas = fetch(tmp, "atlas.tar.gz", "https://codeload.github.com/Chlumsky/msdf-atlas-gen/tar.gz/refs/tags/v1.3",
                  "5d3d58e8bc92836baf23ce3a80ef79cc4c2d022fb86b7f160b11cc06cd62fe78")
    revision = "85e8b3d47b3d1a42e4a5ebda0a24fb1cc2e669e0"
    gen = fetch(tmp, "gen.tar.gz", "https://codeload.github.com/Chlumsky/msdfgen/tar.gz/" + revision,
                "a9f030c0a7dee46e1829f98a31efd142249177ad05dcb6dad7661de8d6b8ef04")
    for path, folder in ((atlas, source), (gen, source / "msdfgen")):
        folder.mkdir(exist_ok=True)
        subprocess.run(["tar", "-xf", path, "--strip-components=1", "-C", folder], check=True, stdout=sys.stderr)
    build = tmp / "build"
    env = dict(os.environ, TMPDIR=str(tmp))
    subprocess.run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    "-DMSDF_ATLAS_USE_VCPKG=OFF", "-DMSDF_ATLAS_USE_SKIA=OFF",
                    "-DMSDF_ATLAS_NO_ARTERY_FONT=ON", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"],
                   env=env, check=True, stdout=sys.stderr)
    subprocess.run(["cmake", "--build", build, "-j4"], env=env, check=True, stdout=sys.stderr)
    output.mkdir()
    shutil.copy(build / "bin/msdf-atlas-gen", output)
    shutil.copy(next(source.glob("LICENSE*")), output / "LICENSE-atlas.txt")
    shutil.copy(next((source / "msdfgen").glob("LICENSE*")), output / "LICENSE-msdfgen.txt")


def lipsync(tmp, output):
    archive = fetch(tmp, "rhubarb.zip",
                    "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v1.14.0/"
                    "Rhubarb-Lip-Sync-1.14.0-Linux.zip",
                    "a9a9074862cff47b2d59b8bf399a678a3b0b74f9452ad6ad94cb292913dd8667")
    with ZipFile(archive) as z:
        z.extractall(tmp)
    (tmp / "Rhubarb-Lip-Sync-1.14.0-Linux").rename(output)
    (output / "rhubarb").chmod(0o755)


def collision(tmp, output):
    wheel = fetch(tmp, "coacd.whl",
                  "https://files.pythonhosted.org/packages/88/7c/"
                  "ec7edfc77c48fe97434ae813eca7614103289105bb546952ed9a0a266ce8/"
                  "coacd-1.0.14-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
                  "6c135b717af096523bbebf1fd8d326e8950c024237fe9806ad46dedd8b4c31f0")
    with ZipFile(wheel) as z:
        z.extractall(output)
    (output / "coacd/lib_coacd.so").chmod(0o755)


TOOLS = {"fontatlas": (fontatlas, "msdf-atlas-gen-1.3"),
         "lipsync": (lipsync, "Rhubarb-Lip-Sync-1.14.0-Linux"),
         "collision": (collision, "coacd-1.0.14")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=TOOLS)
    build, name = TOOLS[parser.parse_args().kind]
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("These pins target Linux x86-64")
    base = runtime_path("packages/gapkit")
    base.mkdir(parents=True, exist_ok=True)
    print(f"{shutil.disk_usage(base).free // 2**20} MiB available under {base}", file=sys.stderr)
    target = base / name
    if target.exists():
        parser.error(f"Already present: {target}")
    with TemporaryDirectory(dir=base) as folder:
        tmp = Path(folder)
        build(tmp, tmp / "ready")
        (tmp / "ready").rename(target)
    print(json.dumps({"ok": True, "path": str(target)}, separators=(",", ":")))


if __name__ == "__main__":
    main()
