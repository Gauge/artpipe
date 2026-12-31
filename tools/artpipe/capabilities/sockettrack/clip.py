"""Single-sheet clip I/O shared by the drawn animation plugins."""
import json
import math

from PIL import Image

import flipbook


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def from_atlas(src):
    """Delegate layout, origins and timing to Artpipe's flipbook reader."""
    info = flipbook.convert(src)
    if len(info.get("pages", [])) > 1 or any(info.get("rotated", [])) or "source_offsets" in info:
        raise ValueError("Supply one untrimmed, unrotated sheet")
    w, h = info["atlas_size"]
    frames = []
    for i, (item, uv) in enumerate(zip(src["frames"], info["uvs"])):
        x, y, r, b = (round(v * dim) for v, dim in zip(uv, (w, h, w, h)))
        pivot = info["pivots"][i] if "pivots" in info else info["pivot"]
        frames.append(dict(filename=item["filename"], rect=[x, y, r-x, b-y], pivot=pivot,
                           source_size=[r-x, b-y], offset=[0, 0], rotated=False, trimmed=False))
    doc = {key: info[key] for key in ("image", "timeline", "padding", "alpha", "blend", "loop")}
    for key in ("frameTags", "directions", "sockets", "hitboxes", "root_motion", "events", "pixels_per_unit"):
        if key in src or key in src["meta"]:
            doc[key] = src.get(key, src["meta"].get(key))
    doc.update(schema="artpipe.animmeta.v1", name=src.get("name", "clip"), size=[w, h],
               origin="top-left", frames=frames)
    roots = doc.setdefault("root_motion", [None] * len(frames))
    events = doc.setdefault("events", [])
    for i, note in enumerate(info.get("annotations", [])):
        if roots[i] is None:
            roots[i] = note.get("root_motion")
        for event in note.get("events", []):
            event = event if isinstance(event, dict) else {"tag": event}
            if not any(e["frame"] == i and e["tag"] == event["tag"] for e in events):
                events.append({**event, "frame": i})
    return doc


def load(ref, resolve):
    path = resolve(ref)
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if "meta" in doc:
        doc = from_atlas(doc)
    if (doc.get("schema") != "artpipe.animmeta.v1" or doc.get("origin", "top-left") != "top-left"
            or doc.get("alpha", "straight") != "straight"):
        raise ValueError("Expected straight-alpha atlas or top-left animmeta")
    png = flipbook.resolve_image(path, doc["image"], resolve)
    flipbook.verify_png(png, tuple(doc["size"]))
    frames = doc["frames"]
    n = len(frames)
    times = doc["timeline"]["durations_ms"]
    if not n or len(times) != n or any(type(t) != int or t <= 0 for t in times):
        raise ValueError("Supply one positive integer duration per frame")
    doc.setdefault("frameTags", [])
    doc.setdefault("directions", [])
    doc.setdefault("hitboxes", {})
    doc.setdefault("events", [])
    doc.setdefault("root_motion", [None] * n)
    for series in doc.setdefault("sockets", {}).values():
        if len(series) != n:
            raise ValueError("Socket count must match frame count")
        for p in series:
            if p is not None and not all(math.isfinite(p[k]) for k in ("x", "y")):
                raise ValueError("Expected finite socket coordinates")
    cells = []
    with Image.open(png) as sheet:
        for frame in frames:
            x, y, w, h = frame["rect"]
            if (min(x, y) < 0 or min(w, h) <= 0 or x+w > sheet.width or y+h > sheet.height
                    or frame.get("rotated") or frame.get("source_size", [w, h]) != [w, h]
                    or frame.get("offset", [0, 0]) != [0, 0]):
                raise ValueError("Expected in-bounds untrimmed, unrotated frames")
            cells.append(sheet.crop((x, y, x+w, y+h)).convert("RGBA"))
    if any(c.size != cells[0].size for c in cells):
        raise ValueError("Use equal-sized cells within a clip")
    return doc, cells, png
