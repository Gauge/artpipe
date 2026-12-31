"""What a caller may write for `seam`, checked before anything is drawn."""
import math

WORDS = ("auto", "on", "true", "off", "none", "false", "hole", "connected")
FILES = (".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".tif", ".tiff")
SAY = "seam must be auto, off, a width in pixels, a box [x0, y0, x1, y1], a mask file, or {band: any of these}"


def _number(value):
    try:
        return float(value)
    except ValueError:
        return None


def is_file(value):
    return isinstance(value, str) and (value.startswith(("@", "$")) or "/" in value or value.lower().endswith(FILES))


def check(value):
    """Raise ValueError unless `value` is something `seam_cut` can use."""
    if isinstance(value, dict):
        named = [k for k in ("band", "mask", "box") if value.get(k) is not None]
        if len(value) != 1 or len(named) != 1 or isinstance(value[named[0]], dict):
            raise ValueError(SAY)
        value = value[named[0]]
    if isinstance(value, bool):
        raise ValueError(SAY)
    if isinstance(value, (list, tuple)):
        good = len(value) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in value) and value[2] > value[0] and value[3] > value[1]
    elif isinstance(value, str):
        width = _number(value)
        good = value.strip().lower() in WORDS or is_file(value) or width is not None and math.isfinite(width) and width >= 0
    else:
        good = type(value) in (int, float) and math.isfinite(value) and value >= 0
    if not good:
        raise ValueError(SAY)


def files(step):
    """(owner, key) of the mask file in a step's `seam`."""
    seam = step.get("seam")
    if is_file(seam):
        yield step, "seam"
    elif isinstance(seam, dict):
        for key in ("band", "mask", "box"):
            if is_file(seam.get(key)):
                yield seam, key


def resolved(step, resolve):
    """The step's `seam` with its mask file found, before a drawing is paid for."""
    seam = step.get("seam", "auto")
    if is_file(seam):
        return str(resolve(seam))
    if isinstance(seam, dict):
        return {k: str(resolve(v)) if is_file(v) else v for k, v in seam.items()}
    return seam
