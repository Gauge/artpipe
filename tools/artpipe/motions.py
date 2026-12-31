"""Only reviewed, immutable CC0 releases may be added to this catalog."""
import hashlib
import shutil
from pathlib import Path
import tempfile


RELEASE = ("https://raw.githubusercontent.com/KayKit-Game-Assets/"
           "KayKit-Character-Pack-Adventures-1.0/672074b73ba276876a19e8816ecdc5241817ab47/")
SOURCE = RELEASE + "addons/kaykit_character_pack_adventures/Characters/gltf/Mage.glb"
PACK = "models/motions/kaykit-1.glb"
SIZE = 3589240
SHA256 = "cf898585da33fab50c724d31605fb931eb2912e6d2280092141e98ca81ad507d"
CLIPS = {"idle": "Idle", "walk": "Walking_A", "run": "Running_A", "cheer": "Cheer"}
HANG = {"walk", "idle"}     # the pack's figures are stout and hold their arms wide. In these clips the arms hang instead
STRIDE = {"walk": .35}      # the pack's walk is a march that lifts the thigh level. This share of it is an ordinary walk


def metadata(name):
    if name not in CLIPS:
        raise ValueError("Unknown motion. See ./art motions list")
    return {"id": name, "clip": CLIPS[name], "author": "Kay Lousberg",
            "license": "CC0-1.0", "terms": RELEASE + "LICENSE.txt",
            "source": SOURCE, "bytes": SIZE, "sha256": SHA256}


def file(home):
    path = home / PACK
    if not path.resolve().is_relative_to(home.resolve()):
        raise ValueError("Motion file must be under the runtime home")
    return path


def verify(path):
    if path.stat().st_size != SIZE or hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Unexpected motion size or SHA-256 for {path}")


def resolve(home, name):
    metadata(name)
    path = file(home)
    if not path.is_file():
        raise FileNotFoundError(f"Missing clip. Run ./art motions fetch {name}")
    verify(path)
    return path


def fetch(path):
    import urllib.request

    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < SIZE:
        raise OSError("Not enough free disk space for the motion pack")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        with urllib.request.urlopen(SOURCE, timeout=90) as stream:
            tmp.write_bytes(stream.read(SIZE + 1))
        verify(tmp)
        tmp.replace(path)


ACTIONS = ("list", "show", "fetch")


def command(home, action, name):
    if action is None:
        err = ValueError("Choose an action: list, show NAME, or fetch NAME (for example ./art motions list)")
        err.field, err.valid, err.fix_cmd = "action", list(ACTIONS), "./art motions list"
        raise err
    path = file(home)
    if action == "list":
        if name is not None:
            raise ValueError("Usage: ./art motions list")
        if path.exists():
            verify(path)
        return {"ok": True, "motions": CLIPS, "license": "CC0-1.0", "installed": path.is_file()}
    info = metadata(name)
    if action == "fetch":
        fetch(path)
    elif path.exists():
        verify(path)
    return {"ok": True, **info, "installed": path.is_file(), "path": str(path)}
