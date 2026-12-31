"""Straight-alpha mip chains with registered, alpha-weighted tangent normals."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from depth_map import eight_bit


def halve(data):
    """Integrate source pixel areas, including the last row/column of odd pages."""
    for axis in (0, 1):
        x = np.moveaxis(data, axis, 0)
        n = len(x)
        if n == 1:
            continue
        k = n // 2
        if n % 2:
            # Each output covers two full or partial samples plus a third fraction.
            f = (np.arange(k, dtype=np.float32) / k).reshape(k, 1, 1)
            y = (x[:-2:2] * (1 - f) + x[1::2] + x[2::2] * (f + 1 / k)) * (k / n)
        else:
            y = (x[::2] + x[1::2]) * .5
        data = np.moveaxis(y, 0, axis)
    return data


def correct(alpha, target, cutoff):
    """Try both sides of the desired order statistic, respecting tied samples."""
    raw = np.rint(alpha).clip(0, 255).astype(np.uint8)
    wanted = target * raw.size
    actual = np.count_nonzero(raw >= cutoff)
    if actual == round(wanted):
        return raw
    rank = int(np.clip(np.floor(wanted), 0, raw.size - 1))
    pivot = np.partition(alpha.ravel(), raw.size - 1 - rank)[raw.size - 1 - rank]
    if pivot <= 0:
        positive = alpha[alpha > 0]
        if not positive.size:
            return raw
        pivot = positive.min()
    best = abs(actual - wanted)
    for edge in (cutoff - .501, cutoff - .499):
        proposal = np.rint(alpha * (edge / pivot)).clip(0, 255).astype(np.uint8)
        error = abs(np.count_nonzero(proposal >= cutoff) - wanted)
        if error < best:
            raw, best = proposal, error
    return raw


def chain(rgba, normals, cutoff, limit):
    alpha = rgba[..., 3:4].astype(np.float32)
    coverage = np.mean(alpha >= cutoff)
    fields = [alpha, rgba[..., :3] * alpha]
    if normals is not None:
        fields.append((normals.astype(np.float32) / 127.5 - 1) * alpha)
    data = np.concatenate(fields, axis=-1)
    level = 0
    while max(data.shape[:2]) > 1 and (limit is None or level < limit):
        data = halve(data)
        level += 1
        alpha = data[..., :1]
        rgb = data[..., 1:4] / np.maximum(alpha, 1e-12)
        a = correct(alpha, coverage, cutoff)
        pixels = np.concatenate([np.rint(rgb).clip(0, 255).astype(np.uint8), a], axis=-1)
        normal = None
        if normals is not None:
            xyz = data[..., 4:]
            length = np.linalg.norm(xyz, axis=-1, keepdims=True)
            unit = xyz / np.maximum(length, 1e-12)
            unit[length[..., 0] < 1e-8] = (0, 0, 1)
            normal = np.rint((unit + 1) * 127.5).astype(np.uint8)
        yield pixels, normal


def pages(source, resolve):
    if source.suffix.lower() != ".json":
        return [source]
    from .plan import page_names
    return [resolve(source.parent / name) for name in page_names(source)]


def frame_layout(source):
    """Frame rectangles by page and the width of their own extruded pixels."""
    if source.suffix.lower() != ".json":
        return {}, 0
    document = json.loads(source.read_text(encoding="utf-8-sig"))
    rows = document.get("frames") or []
    meta = document.get("meta") if isinstance(document, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    # atlaspack/flipbook mark packed Artpipe documents with packer or pages.
    # TexturePacker JSON has neither and stores unrotated frame dimensions.
    packed_artpipe = "packer" in meta or isinstance(meta.get("pages"), list)
    extrusion = meta.get("extrude", 0)
    if not packed_artpipe and {"columns", "rows", "durationUnit"} <= meta.keys():
        extrusion = meta.get("padding", 0)  # Artpipe's grid atlas uses all of its padding for extrusion.
    if type(extrusion) is not int or extrusion < 0:
        extrusion = 0
    found = {}
    for row in rows.values() if isinstance(rows, dict) else rows:
        box = row.get("frame")
        if isinstance(box, dict) and {"x", "y", "w", "h"} <= set(box):
            w, h = (box["h"], box["w"]) if row.get("rotated") and not packed_artpipe else (box["w"], box["h"])
            found.setdefault(row.get("page", 0), set()).add((box["x"], box["y"], w, h))
    return found, extrusion


def mixed(alpha, boxes, size, extrusion=0):
    """Frames that have a pixel at this size which also covers paint of another frame."""
    h, w = alpha.shape
    count = 0
    for x, y, bw, bh in boxes:
        # Round outwards to whole pixels of the small page: what the frame samples there.
        left, right = math.floor(x * size[0] / w), math.ceil((x + bw) * size[0] / w)
        top, bottom = math.floor(y * size[1] / h), math.ceil((y + bh) * size[1] / h)
        x0, x1 = math.floor(left * w / size[0]), math.ceil(right * w / size[0])
        y0, y1 = math.floor(top * h / size[1]), math.ceil(bottom * h / size[1])
        outside = alpha[y0:y1, x0:x1] > 0
        outside[max(0, y - y0 - extrusion):y - y0 + bh + extrusion,
                max(0, x - x0 - extrusion):x - x0 + bw + extrusion] = False
        count += bool(outside.any())
    return count


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    sources = pages(source, resolve)
    boxes, extrusion = frame_layout(source)
    cutoff = step["cutoff"]
    normals = step.get("normal", [None] * len(sources))
    if len(normals) != len(sources):
        raise ValueError("Supply one normal map per page")
    (dest / "levels").mkdir()
    result = []
    for index, (path, ref) in enumerate(zip(sources, normals)):
        with Image.open(path) as image:
            rgba = np.asarray(eight_bit(image).convert("RGBA"))
        normal = None
        if ref:
            with Image.open(resolve(ref)) as image:
                normal = np.asarray(image.convert("RGB"))
            if rgba.shape[:2] != normal.shape[:2]:
                raise ValueError("Normal map size differs from atlas")
        levels = []
        for level, (pixels, vectors) in enumerate(chain(rgba, normal, cutoff, step.get("levels")), 1):
            entry = {"size": list(pixels.shape[1::-1]), "coverage": float(np.mean(pixels[..., 3] >= cutoff))}
            if index in boxes:
                entry["mixed_frames"] = mixed(rgba[..., 3], boxes[index], entry["size"], extrusion)
            for name, data in (("image", pixels), ("normal", vectors)):
                if data is not None:
                    entry[name] = f"levels/{index}-{level}-{name}.png"
                    Image.fromarray(data).save(dest / entry[name])
            levels.append(entry)
        result.append({"source": path.name, "coverage": float(np.mean(rgba[..., 3] >= cutoff)), "levels": levels})
    if not any(page["levels"] for page in result):
        raise ValueError("A 1x1 image has no smaller mip level")
    primary = dest / "mips.json"
    primary.write_text(json.dumps({"cutoff": cutoff, "pages": result}, indent=2))
    return primary


def warnings(step, dest):
    rows = [page["levels"] for page in json.loads((dest / "mips.json").read_text())["pages"]]
    bad = [next((i for i, level in enumerate(levels, 1) if level.get("mixed_frames")), None) for levels in rows]
    first = min((i for i in bad if i), default=None)
    if first is None:
        return []
    use = f"Use levels up to {first - 1}" if first > 1 else "Use none of them"
    return [f"From level {first} on a frame also shows pixels of its neighbours. {use}, or pack the atlas with more "
            f"padding: {2 ** first} px keep level {first} clean."]
