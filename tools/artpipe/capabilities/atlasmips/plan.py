"""Recognize a local atlas descriptor alongside the raster input."""
import json
from pathlib import Path


def page_names(path):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    meta = doc.get("meta") if isinstance(doc, dict) else None
    if not isinstance(meta, dict) or not ("image" in meta or "pages" in meta):
        raise ValueError("Expected atlas metadata with an image or pages")
    pages = meta.get("pages", [meta])
    if not isinstance(pages, list) or not pages:
        raise ValueError("Empty atlas or invalid pages")
    for page in pages:
        name = page.get("image") if isinstance(page, dict) else None
        if not isinstance(name, str) or Path(name).name != name or not name.lower().endswith(".png") or "\\" in name:
            raise ValueError("Expected a sibling atlas PNG")
        yield name


def accept_file(role, path):
    if role != "input" or path.suffix.lower() != ".json":
        return False
    for name in page_names(path):
        page = path.parent / name
        if page.is_symlink() or not page.is_file():
            raise ValueError(f"Expected a local atlas PNG beside {path.name}: {name}")
    return True
