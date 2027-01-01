"""Stage a released peel without importing its generated drawings."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from owned_paths import component, destination, unlinked


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _input(name):
    parts = Path(name).parts
    if len(parts) == 1:
        return name == "character.json"
    if len(parts) == 2 and parts[0] == "1-sheet":
        return parts[1] == "camera.json" or parts[1].startswith("view_") and parts[1].endswith(".png")
    if len(parts) < 3 or parts[0] != "2-layers" or not parts[-1].endswith(".png"):
        return False
    dressed = parts[1:3] == ("_work", "00-dressed")
    tail = parts[3:] if dressed else parts[2:]
    if len(tail) == 3 and tail[0] == "labels":
        return True
    return len(tail) == 1 and (dressed or tail[0].split("_", 1)[0] in ("seen","removed","covered","changed","without"))


def stage(root, release):
    unlinked(root)
    release,root = release.resolve(),root.resolve()
    if root==release:
        return {"source":str(release),"staged":False}
    if root.is_relative_to(release) or release.is_relative_to(root):
        raise ValueError("Use separate release and staging folders")
    inventory = release/"character.json"
    if not inventory.is_file() or not (release/"2-layers").is_dir():
        raise ValueError(f"Released peel needs character.json and 2-layers at {release}")
    sources = [inventory,*((release/"1-sheet").glob("view_*.png"))]
    camera = release/"1-sheet/camera.json"
    if camera.is_file():
        sources.append(camera)
    layers = release/"2-layers"
    dressed = layers/"_work/00-dressed"
    sources.extend(dressed.glob("*.png"))
    sources.extend((dressed/"labels").glob("*/*.png"))
    spec = json.loads(inventory.read_text())
    for piece in spec["layers"]:
        key = component(piece["id"])
        folder = layers/key
        sources.extend(p for p in folder.glob("*.png")
                       if p.stem.split("_",1)[0] in ("seen","removed","covered","changed","without"))
        sources.extend((folder/"labels").glob("*/*.png"))
    root.mkdir(parents=True,exist_ok=True)
    record = destination(root, "2-layers/_work/released-input.json")
    previous = json.loads(record.read_text()) if record.is_file() else {}
    if record.is_file() and (previous.get("source") != str(release) or previous.get("staged") is not True):
        raise ValueError("This staging folder belongs to a different release")
    before = previous.get("files", {})
    for rel in before:
        destination(root, rel)
        if not _input(rel):
            raise ValueError(f"Unexpected released input {rel}")
    for path in sources:
        destination(root, path.relative_to(release))
        if path.resolve().is_relative_to(root):
            raise ValueError("Do not use a staging output as a release input")
    files = {}
    result = {"source":str(release),"staged":True,"files":files}
    with TemporaryDirectory(prefix=".layer-input-",dir=root) as tmp:
        pending = Path(tmp)
        for path in sorted(set(sources)):
            rel = path.relative_to(release)
            data = path.read_bytes()
            files[str(rel)] = hashlib.sha256(data).hexdigest()
            copy = pending/rel
            copy.parent.mkdir(parents=True,exist_ok=True)
            copy.write_bytes(data)
        for rel,previous in before.items():
            target = root/rel
            if target.is_file():
                have = digest(target)
                if have not in (previous,files.get(rel)):
                    raise ValueError(f"Staged input {rel} was edited locally. Stage into a separate working tree")
        for rel,value in files.items():
            target = root/rel
            if rel not in before and target.exists():
                raise ValueError(f"Unstaged input {rel} already exists. "
                                 "Stage into a separate working tree")
        # Check all conflicts before changing any local input.
        for rel in before.keys()-files.keys():
            stale = root/rel
            if stale.is_file() and digest(stale)==before[rel]:
                stale.unlink()
        for rel,value in files.items():
            dest = root/rel
            if dest.is_file() and digest(dest)==value:
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            os.replace(pending/rel,dest)
        manifest = pending/"released-input.json"
        manifest.write_text(json.dumps(result,indent=2)+"\n")
        record.parent.mkdir(parents=True,exist_ok=True)
        os.replace(manifest,record)
    return result
