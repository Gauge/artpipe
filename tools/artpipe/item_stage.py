"""Stage a released peel without importing its generated drawings."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(root, release):
    release,root = release.resolve(),root.resolve()
    if root==release:
        return {"source":str(release),"staged":False}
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
        key = piece["id"]
        if Path(key).name!=key or key in ("",".",".."):
            raise ValueError("Invalid layer id in released peel")
        folder = layers/key
        sources.extend(p for p in folder.glob("*.png")
                       if p.stem.split("_",1)[0] in ("seen","removed","covered","changed","without"))
        sources.extend((folder/"labels").glob("*/*.png"))
    root.mkdir(parents=True,exist_ok=True)
    record = root/"2-layers/_work/released-input.json"
    before = json.loads(record.read_text()).get("files",{}) if record.is_file() else {}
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
            if ".." not in Path(rel).parts and target.is_relative_to(root) and target.is_file():
                have = digest(target)
                if have not in (previous,files.get(rel)):
                    raise ValueError(f"Staged input {rel} was edited locally. Stage into a separate working tree")
        for rel,value in files.items():
            target = root/rel
            if rel not in before and target.is_file() and digest(target)!=value:
                raise ValueError(f"Unstaged input {rel} already exists with different content. "
                                 "Stage into a separate working tree")
        # Check all conflicts before changing any local input.
        for rel in before.keys()-files.keys():
            stale = root/rel
            if stale.is_relative_to(root) and ".." not in Path(rel).parts and stale.is_file() and digest(stale)==before[rel]:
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
