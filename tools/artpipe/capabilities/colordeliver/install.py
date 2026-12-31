"""Install the pinned OpenColorIO wheel under Artpipe's shared runtime."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from install_gapkit import fetch
from paths import runtime_path

URL = "https://files.pythonhosted.org/packages/a4/61/f2100d82bcc4ef7caf92e5cc8f7fc7e4a9a192b10ed9a39163c7b3654aba/opencolorio-2.5.0-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"
SHA256 = "9796b5e0e485bec1b599af4dfaf286586102891032e0ca2384547436409cd698"


def install():
    folder = runtime_path("packages/delivery")
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as work:
        wheel = folder / "ocio.whl"
        if not wheel.exists():
            fetch(Path(work), wheel.name, URL, SHA256).rename(wheel)
        if sha256(wheel.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Checksum mismatch for {wheel}")
        with ZipFile(wheel) as archive:
            for name in archive.namelist():
                if name.endswith((".so", "/LICENSE")) or name == "PyOpenColorIO/__init__.py":
                    archive.extract(name, folder)
    print(json.dumps({"ok": True, "wheel": wheel.relative_to(runtime_path(".")).as_posix()}, separators=(",", ":")))


if __name__ == "__main__":
    install()
