import re

from paths import runtime_path


FIELD_HINTS = {"pxrange": "num px (> 0); mode=msdf or mtsdf"}

def validate_file(role, path):
    if path.suffix.lower() not in (".ttf", ".otf"):
        raise ValueError(f"{role} expects a .ttf or .otf font")


def validate(step):
    if "artwork" in step:
        spec = step["artwork"]
        if step["mode"] != "bitmap" or set(spec) - {"direction", "features", "language", "color"}:
            raise ValueError("artwork requires bitmap with direction, features, language or color")
        if spec.get("direction", "ltr") not in ("ltr", "rtl", "ttb"):
            raise ValueError("expected ltr, rtl or ttb")
        for key, pattern in (("color", "#[0-9a-fA-F]{6}"), ("language", "[A-Za-z0-9-]+")):
            if key in spec and (not isinstance(spec[key], str) or not re.fullmatch(pattern, spec[key])):
                raise ValueError("invalid artwork " + key)
        features = spec.get("features", [])
        if not isinstance(features, list) or any(not isinstance(f, str) or not re.fullmatch(
                r"[A-Za-z0-9]{4}(?:=[0-9]{1,5})?", f) for f in features):
            raise ValueError("features must list OpenType tags such as liga=1")
        if any(ord(c) < 32 for c in step["charset"]) or len(step["charset"]) > 4096 or step["size"] > 4096:
            raise ValueError("use one line of up to 4096 characters and size <=4096")
    elif "fallback" in step:
        raise ValueError("fallback requires artwork")
    if "pxrange" in step and (step["mode"] == "bitmap" or step["pxrange"] <= 0):
        raise ValueError("pxrange must be positive and requires msdf or mtsdf")


def outputs(step):
    return {} if "artwork" in step else {"atlas.fnt": dict(type="bmfont", deliver=True)}


def needs(step):
    if "artwork" in step:
        return {"commands": ["hb-view", "hb-shape"], "packages": ["PIL", "regex"]}
    return {"commands": [str(runtime_path("packages/gapkit/msdf-atlas-gen-1.3/msdf-atlas-gen"))]}
