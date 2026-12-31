"""Editable PNG cels. One palette and one unambiguous transparent index per set."""
import json
import re


def validate(step):
    if "indexed" not in step:
        return
    spec = step["indexed"]
    if not isinstance(spec, dict) or set(spec) - {"transparent", "reserved", "colors", "alpha_threshold"}:
        raise ValueError("indexed expects transparent, reserved, colors or alpha_threshold")
    slot = spec.get("transparent", 0)
    reserved = spec.get("reserved", {})
    if type(slot) is not int or not 0 <= slot <= 255 or not isinstance(reserved, dict):
        raise ValueError("indexed needs a transparent byte and reserved slot map")
    for key, value in reserved.items():
        if (not isinstance(key, str) or not re.fullmatch(r"0|[1-9][0-9]{0,2}", key) or
                int(key) > 255 or int(key) == slot or not isinstance(value, str)
                or not re.fullmatch("#[0-9a-fA-F]{6}", value)):
            raise ValueError("reserved expects nontransparent byte slots mapped to #RRGGBB")
    if "colors" in spec or "alpha_threshold" in spec:
        if step["kind"] in ("pixelize", "pixelanim"):
            raise ValueError("use top-level colors and alpha_threshold for pixelized cels")
        for key in ("colors", "alpha_threshold"):
            if type(spec.get(key)) is not int or not 1 <= spec[key] <= 255:
                raise ValueError("indexed quantization needs colors and alpha_threshold in 1..255")


def outputs(step):
    if "indexed" in step:
        return {"cels": dict(type="directory", deliver=True),
                "cels/timeline.json": dict(type="metadata", deliver=False)}
    return {}


def export(step, dest, images, entries, *, tags=(), palette=(), **metadata):
    import numpy as np
    from PIL import Image
    import recolour as rc

    spec = step["indexed"]
    transparent = spec.get("transparent", 0)
    colors = {int(k): (*bytes.fromhex(c[1:]), 255) for k, c in spec.get("reserved", {}).items()}
    colors[transparent] = (0, 0, 0, 0)
    arrays = [np.array(im.convert("RGBA")) for im in images]
    if "colors" in spec:
        for a in arrays:
            a[..., 3] = (a[..., 3] >= spec["alpha_threshold"]).astype("uint8")*255
        samples = np.concatenate([a[a[..., 3] > 0, :3] for a in arrays])
        if len(samples):
            fitted = rc.fit_palette(samples, spec["colors"], step["seed"])
            arrays = [rc.lock_palette(a, fitted, require_opaque_only=True) if a[..., 3].any() else a for a in arrays]
    slots = {c: k for k, c in colors.items()}
    free = iter(i for i in range(256) if i not in colors)

    def assign(color):
        if color not in slots:
            index = next(free, None)
            if index is None:
                raise ValueError("indexed palette exceeds 256 slots including reserved and transparent")
            colors[index] = color
            slots[color] = index
        return slots[color]

    for color in palette:
        assign((*bytes.fromhex(color[1:]), 255))
    planes = []
    for a in arrays:
        a[a[..., 3] == 0] = 0
        values, inverse = np.unique(a.reshape(-1, 4), axis=0, return_inverse=True)
        lut = np.array([assign(tuple(c)) for c in values.tolist()], dtype=np.uint8)
        planes.append(lut[inverse].reshape(a.shape[:2]))
    table = [colors.get(i, (0, 0, 0, 255)) for i in range(256)]
    rgb = bytes(v for color in table for v in color[:3])
    alpha = bytes(color[3] for color in table)
    folder = dest / "cels"
    folder.mkdir(exist_ok=True)
    cels = []
    for i, (plane, rgba, entry) in enumerate(zip(planes, arrays, entries, strict=True)):
        image = Image.fromarray(plane)
        image.putpalette(rgb)
        path = folder / f"{i:04d}.png"
        image.save(path, transparency=alpha)
        with Image.open(path) as saved:
            if (saved.mode != "P" or saved.getpalette() != list(rgb) or not np.array_equal(saved, plane)
                    or not np.array_equal(saved.convert("RGBA"), rgba)):
                raise ValueError(f"index round-trip failed on cel {i}")
        cels.append(dict(offset=[0, 0]) | entry | dict(file=path.name, size=list(image.size)))
    record = dict(transparent=transparent, palette={str(i): list(c) for i, c in colors.items()},
                  frames=cels, frameTags=list(tags), **metadata)
    timeline = folder / "timeline.json"
    timeline.write_text(json.dumps(record, indent=2, allow_nan=False))
    if json.loads(timeline.read_text()) != record:
        raise ValueError("cel timing or placement failed to round-trip")


def sheet(step, dest, data):
    from PIL import Image

    images, entries = [], []
    pages = {}
    for frame, duration in zip(data["frames"], data["timeline"]["durations_ms"], strict=True):
        index = frame.get("page", 0)
        if index not in pages:
            with Image.open(dest / (f"sheet-{index}.png" if index else "sheet.png")) as source:
                pages[index] = source.convert("RGBA")
        x, y, w, h = frame["rect"]
        image = pages[index].crop((x, y, x+w, y+h))
        if frame.get("rotated"):
            image = image.transpose(Image.Transpose.ROTATE_90)
        images.append(image)
        entries.append(dict(duration_ms=duration, offset=frame["offset"], source_size=frame["source_size"],
                            pivot=frame["pivot"]))
    export(step, dest, images, entries, tags=data["frameTags"])
