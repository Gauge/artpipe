"""Planning hooks for WebP/AVIF delivery (stdlib only)."""

import re

NESTED = {
    "derivatives": [{"name": "str", "size": "int[2]", "rect?": "int[4]", "protect?": ["int[4]"],
                     "fit?": "str", "format?": "str", "matte?": "str", "max_bytes?": "int"}],
    "animation": {"format": "str", "durations_ms": ["int"], "alpha": "str", "color": "str",
                  "loop?": "int", "matte?": "str"},
}


def matte(row, required):
    if ("matte" in row or required) and not re.fullmatch("#[a-fA-F0-9]{6}", row.get("matte", "")):
        raise ValueError("Supply matte #rrggbb")


FORMATS = ("webp", "avif")


def validate(step):
    if ("derivatives" in step or "animation" in step) and step.get("formats", ["webp"]) != ["webp"]:
        raise ValueError("Choose the format inside each derivative or animation")
    if "derivatives" in step:
        names = set()
        if "animation" in step or not step["derivatives"]:
            raise ValueError("Supply derivatives or animation")
        for row in step["derivatives"]:
            name = row["name"]
            if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]{0,62}", name) or name.lower() in names:
                raise ValueError("Use unique derivative names with letters, digits, - or _")
            names.add(name.lower())
            fmt = row.get("format", "png")
            if fmt not in ("png", "jpeg", "webp") or row.get("fit", "crop") not in ("crop", "pad"):
                raise ValueError("Use png, jpeg or webp and crop or pad")
            matte(row, fmt == "jpeg")
            if min(row["size"]) <= 0 or row.get("max_bytes", 1) < 1:
                raise ValueError("size and max_bytes must be positive")
            for x, y, w, h in row.get("protect", []) + ([row["rect"]] if "rect" in row else []):
                if min(x, y) < 0 or min(w, h) <= 0:
                    raise ValueError("Invalid source box")
    if "animation" in step:
        a = step["animation"]
        if a["format"] not in ("apng", "webp", "gif") or a["color"] != "srgb":
            raise ValueError("Use apng, webp or gif with srgb")
        if a["alpha"] not in ("opaque", "straight") or ("matte" in a and a["alpha"] == "straight"):
            raise ValueError("Use straight alpha or opaque with matte")
        matte(a, a["alpha"] == "opaque")
        unit = 10 if a["format"] == "gif" else 1
        if (not 0 <= a.get("loop", 0) <= 65535 or not a["durations_ms"] or
                any(not 1 <= v <= 65535 or v % unit for v in a["durations_ms"])):
            raise ValueError("Invalid loop or frame durations")
    fmts = step.get("formats", ["webp"])
    if (
        not isinstance(fmts, list)
        or not fmts
        or any(type(f) is not str or f not in FORMATS for f in fmts)
        or len(set(fmts)) != len(fmts)
    ):
        raise ValueError("formats must be a non-empty list of unique 'webp' or 'avif' entries")


def animation_name(fmt):
    return "animation." + ("png" if fmt == "apng" else fmt)


def outputs(step):
    if "derivatives" in step:
        return {f"derivatives/{v['name']}.{v.get('format', 'png')}": {"type": "image", "deliver": True}
                for v in step["derivatives"]}
    if "animation" in step:
        return {animation_name(step["animation"]["format"]): {"type": "image", "deliver": True}}
    return {f"image.{fmt}": {"type": "image", "deliver": True} for fmt in step.get("formats", ["webp"])}
