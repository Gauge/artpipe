"""First-pass machine inventory, editable by pivot ID. All distances here are pixels."""

from collections import Counter
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from checks.figure import foreground
from .measure import bolt_circles, centres, circles, frame_profiles, rim, wheel_evidence


def _metal(rgb, center, r):
    x, y = map(round, center)
    d = max(2, round(.6 * r))
    sample = rgb[max(0, y-d):y+d, max(0, x-d):x+d].reshape(-1, 3)
    red, green, blue = np.median(sample, axis=0)
    if blue > red * 1.4:
        return "blued"
    if red > green*1.4 and blue > green*1.15:
        return "ruby"
    if red > 1.2 * blue and green > blue * 1.1:
        return "brass"
    return "steel"


def _auto(c, rows, span):
    if not rows:
        return None
    # A single ring may be a screw near a wheel. Demand angular evidence or
    # independent concentric edges. Keep weak hypotheses as alternatives.
    outer = max(c["rings"])
    coaxial = outer > 1.4 * min(c["rings"])
    good = [r for r in rows if r["radius"] > max(outer, .025 * span)
            and r["score"] > (1.22 if coaxial else 3.5)]
    if not good:
        return None
    return max((r for r in good if r["score"] >= good[0]["score"] * .55), key=lambda r: r["radius"])


def _label(image, parts):
    """Only names are accepted from the vision endpoint, never quantities or geometry."""
    import vlm_client

    if not vlm_client.configured():
        raise ValueError("no configured vision role, configure it or remove names=true")
    prompt = ("Name the visible machine part at each marked pivot. Return one JSON object "
              "mapping each printed ID to a short noun. Do not give numbers or positions.")
    names = vlm_client.ask_json(prompt, [Image.fromarray(image)], max_tokens=750)
    if not isinstance(names, dict):
        raise ValueError("no name dictionary in vision response, retry without names=true")
    for part in parts:
        value = names.get(part["id"])
        if isinstance(value, str):
            part["name"] = value.strip()[:64]


def _mask(shape, part, masks):
    x, y = part["center"]
    radius = part["radius"]
    region = np.zeros(shape, np.uint8)
    cv2.circle(region, (round(x), round(y)), round(radius), 255, -1)
    part["mask_method"] = "circular extent"
    if masks:
        path = Path(masks) / (part["id"] + ".png")
        if path.is_file():
            with Image.open(path) as im:
                measured = np.asarray(im.convert("L"))
            if measured.shape != region.shape:
                raise ValueError(f"{part['id']}: segment mask must have source size")
            if np.any(measured > 127):
                region = np.where(measured > 127, 255, 0).astype(np.uint8)
                part["mask_method"] = "segment"
    return region


def inventory(source, dest, edits=None, masks=None, names=False):
    """Measure first, then apply reviewed corrections without losing the raw readings."""
    dest = Path(dest)
    (dest / "masks").mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        rgba = np.asarray(image.convert("RGBA"))
    rgb = rgba[:, :, :3].copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    mask, _ = foreground(rgba, fallback=True)
    frame = rim(mask)
    if frame:
        frame.update(frame_profiles(mask, frame, rgb))
    Image.fromarray(mask.astype("uint8") * 255).save(dest / "subject.png")
    detections = centres(circles(gray), .012 * min(w, h))
    # Decoders round luma differently near faint edges. A second pass can
    # recover partial hubs. Keep the first pass IDs stable for edits.
    extra = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    if extra is not None and extra.shape == gray.shape and not np.array_equal(gray, extra):
        for c in centres(circles(extra), .012 * min(w, h)):
            if all(np.linalg.norm(np.subtract(q["center"], c["center"])) >= .012*min(w, h) for q in detections):
                detections.append(c)
    for i, c in enumerate(detections):
        c["id"] = f"p{i:03d}"
    edits = dict(edits or {})
    for key in sorted(set(edits) - {c["id"] for c in detections}):
        if not re.fullmatch("[a-z][a-z0-9_]*", key) or not {"center", "radius"} <= edits[key].keys():
            raise ValueError(f"{key}: unknown pivot, add center [x,y] and radius to insert one")
        detections.append(dict(id=key, center=edits[key]["center"], rings=[edits[key]["radius"]], strength=0))
    parts, overlay = [], rgb.copy()
    for c in detections:
        key, center = c["id"], c["center"]
        rows = wheel_evidence(gray, c)
        guess = _auto(c, rows, min(w, h))
        hub = min(c["rings"])
        measured = dict(center=center, hub=hub, rings=c["rings"], alternatives=rows, selected=guess)
        if guess:
            part = dict(id=key, center=center, kind="gear", **guess)
        else:
            part = dict(id=key, center=center, kind="screw", radius=hub)
        change = dict(edits.get(key, {}))
        if change.pop("omit", False):
            continue
        if "peak" in change:
            index = change.pop("peak")
            if not isinstance(index, int) or not 0 <= index < len(rows):
                raise ValueError(f"{key}: choose peak 0 to {len(rows)-1}")
            part.update(rows[index], kind="gear")
        part.update(change)
        if part["radius"] <= 0 or not (0 <= part["center"][0] < w and 0 <= part["center"][1] < h):
            raise ValueError(f"{key}: use a positive radius and a centre inside the picture")
        part["measured"] = measured
        part["count"] = 1
        part.setdefault("cap_material", _metal(rgb, part["center"], hub*.65))
        part["material"] = part.get("material") or _metal(rgb, part["center"], part["radius"])
        region = _mask(gray.shape, part, masks)
        part["mask"] = f"masks/{key}.png"
        Image.fromarray(region).save(dest / part["mask"])
        x, y, dx, dy = cv2.boundingRect(region)
        part["box"] = [x, y, x+dx, y+dy]
        cx, cy = map(round, part["center"])
        color = (0, 245, 220) if part["kind"] == "gear" else (255, 96, 65)
        cv2.circle(overlay, (cx, cy), round(part["radius"]), color, 2)
        cv2.putText(overlay, key, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 0, 0), 3)
        cv2.putText(overlay, key, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1)
        parts.append(part)
    if names:
        _label(overlay, parts)
    for p in parts:
        p.setdefault("name", p["kind"])
        p["touches"] = [q["id"] for q in parts if q != p and
                        abs(np.linalg.norm(np.subtract(q["center"], p["center"])) -
                            p["radius"]-q["radius"]) < .09*(p["radius"]+q["radius"])]
        p["turns_with"] = []
    Image.fromarray(overlay).save(dest / "pivots.png")
    # A box prompt remains useful even when the first pass cannot recognise a part.
    prompts = {p["id"]: {"box": p["box"]} for p in parts}
    result = dict(size_px=[w, h], frame=frame, mask="subject.png", parts=parts, edits=edits,
                  counts=dict(Counter(p["kind"] for p in parts)), bolt_circles=bolt_circles(detections),
                  segment=dict(goal="segment", engine="sam2", sam2_variant="small", parts=prompts,
                               overlap="allow", seed=17))
    (dest / "parts.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
