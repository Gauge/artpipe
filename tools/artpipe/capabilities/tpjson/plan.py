"""Planning hooks for TexturePacker JSON export (stdlib only)."""

import json
from pathlib import Path


def accept_file(role, path):
    # Claim animation records before the generic 25d package validator.
    if path.suffix.lower() != ".json" or path.name == "25d.json":
        return False
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict) or str(doc.get("schema")).startswith("artpipe.25d."):
        return False
    if "pages" in doc and doc.get("schema") != "artpipe.flipbook.v1":
        return False
    return (doc.get("schema") == "artpipe.flipbook.v1"
            or ("atlas" in doc and "frames" not in doc)
            or ("frames" in doc and ("meta" in doc or "clips" in doc)))


def validate(step):
    image = step.get("image")
    if image is not None:
        if "/" in image or "\\" in image or ".." in Path(image).parts or Path(image).is_absolute():
            raise ValueError("image must be a sibling filename without directory separators")


def _page_count(step):
    src = step.get("input")
    if not isinstance(src, str) or not src or src.startswith(("@", "$")):
        return 1
    path = Path(src)
    if not path.is_file() or path.suffix.lower() != ".json":
        return 1
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return 1
    if not isinstance(doc, dict):
        return 1
    if "atlas" in doc and "frames" not in doc and isinstance(doc.get("atlas"), str):
        atlas_path = (path.parent / doc["atlas"]).resolve()
        if atlas_path.is_relative_to(path.parent.resolve()) and atlas_path.is_file():
            try:
                doc = json.loads(atlas_path.read_text(encoding="utf-8-sig"))
            except Exception:
                return 1
    if isinstance(doc.get("pages"), list) and doc["pages"]:
        return len(doc["pages"])
    meta = doc.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("pages"), list) and meta["pages"]:
        return len(meta["pages"])
    return 1


def outputs(step):
    pages = _page_count(step)
    declared = {
        f"texturepacker-{i}.json": {"type": "texturepacker", "deliver": True}
        for i in range(1, pages)
    }
    if step.get("layout") == "both":
        declared["texturepacker-array.json"] = {"type": "texturepacker", "deliver": True}
        for i in range(1, pages):
            declared[f"texturepacker-array-{i}.json"] = {"type": "texturepacker", "deliver": True}
    return declared


def needs(step):
    src = str(step.get("input", ""))
    if src.endswith("dirsprite.json"):
        return {"cacheable": False}
    return {}
