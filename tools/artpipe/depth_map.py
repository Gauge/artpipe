"""The depth step: Depth Anything V2 Small unless the step needs Depth Anything 3, 8 or 16 bits, plain or inverse distance.

Engine da3 with 8 bits and plain distance is ComfyUI's own map (visual.py), byte for byte.
White is near in every map. The PNG text field `artpipe_depth` records engine, distance and bits of a map made here.
"""
import json

ENGINES = ("da2_small", "da3")
DEFAULT = "da2_small"
DISTANCES = ("plain", "inverse")
BITS = (8, 16)
DA3_ONLY = ("model", "variant", "resolution", "offload", "weight_dtype")
TAG = "artpipe_depth"
RAW = "SaveImageAdvanced"      # writes the unrounded distances of DA3 as a float EXR
NEAREST = 0.1                  # percent of pixels that share full white in inverse distance: one stray near pixel would darken the rest


def eight_bit(image):
    """A 16-bit grey picture as 8-bit grey. Pillow's own convert turns every value above 255 white."""
    if image.mode != "I" and not image.mode.startswith("I;16"):
        return image
    import numpy as np
    from PIL import Image

    values = np.asarray(image, np.float64)
    grey = Image.fromarray(np.rint(values.clip(0, 65535) / 257).astype(np.uint8))
    if type(clear := image.info.get("transparency")) is int:       # one level of the picture is see-through
        grey.putalpha(Image.fromarray(np.where(values == clear, 0, 255).astype(np.uint8)))
    return grey


def da3_reasons(step):
    """What a step asks for that only DA3 has."""
    return [*(field for field in DA3_ONLY if step.get(field) is not None),
            *(["distance plain"] if step.get("distance") == "plain" else ()),
            *(["sky_clip without a mask"] if step.get("sky_clip") and "mask" not in step else ())]


def engine(step):
    """The caller's engine. Without one the default, or DA3 when the step asks for something only DA3 has."""
    return step.get("engine") or ("da3" if da3_reasons(step) else DEFAULT)


def choose(step, steps=()):
    """Note why a step without an engine takes DA3, for the plan, or None. A relief reads the map as plain distance."""
    if step.get("engine"):
        return None
    why = " and ".join(da3_reasons(step))
    if not why and "distance" not in step and any(
            reader.get("kind") == "diorama" and reader.get("mode") == "relief"
            and str(reader.get("depth", "")).partition("/")[0] == "@" + step["id"] for reader in steps if isinstance(reader, dict)):
        why = "the plain distance that a relief reads"
    if not why:
        return None
    step["engine"] = "da3"
    return f"Depth Anything 3 instead of the default da2_small, which does not have {why}."


def small(step):
    return engine(step) == "da2_small"


def spacing(step):
    return step.get("distance", "inverse" if small(step) else "plain")


def chosen(step):
    """Whether the map is written here instead of by ComfyUI."""
    return small(step) or step.get("bits", 8) != 8 or spacing(step) != "plain"


def raw(step):
    """Whether the step reads DA3's float distances, which needs one more ComfyUI node and FFmpeg."""
    kind = step.get("kind", "depth")
    if kind == "litsprite":
        import litsprite
        return litsprite.engine(step) in ("da3", "da3_mono") and not step.get("multiview")
    if kind == "videodepth":
        return step.get("engine") == "da3" and not step.get("multiview")
    return kind == "depth" and chosen(step) and not small(step)


def validate(step):
    for field, options in (("engine", ENGINES), ("distance", DISTANCES), ("bits", BITS)):
        if field in step and (type(step[field]) is bool or step[field] not in options):
            raise ValueError(f"depth {field} must be one of {', '.join(map(str, options))}")
    if small(step):
        if extra := [field for field in DA3_ONLY if field in step]:
            raise ValueError(f"{', '.join(extra)} belongs to engine da3, not da2_small")
        if spacing(step) == "plain":
            raise ValueError("da2_small only knows inverse distance. Leave distance out or use engine da3")
        if step.get("sky_clip") and "mask" not in step:
            raise ValueError("da2_small finds no sky of its own. Leave sky_clip out or add a sky mask")


def near_white(z, distance):
    """Distances as 0..1 with the nearest point at 1."""
    import numpy as np

    z = np.asarray(z, np.float64)
    if not np.isfinite(z).all():
        raise ValueError("the depth model returned values that are not finite")
    if distance == "inverse":
        if z.max() <= 0:
            raise ValueError("the depth model returned no positive distance")
        z = -1 / np.maximum(z, max(float(np.percentile(z, NEAREST)), 1e-6))
    return spread(-z)


def spread(value):
    import numpy as np
    return (value - value.min()) / max(float(np.ptp(value)), 1e-12)


def write(value, path, step, sky=None):
    import numpy as np
    from PIL import Image, PngImagePlugin

    if sky is not None:
        value = value * (1 - np.asarray(sky, np.float64) / 255)
    bits = step.get("bits", 8)
    levels = np.rint(value * (2 ** bits - 1)).astype(np.uint16 if bits == 16 else np.uint8)
    info = PngImagePlugin.PngInfo()
    info.add_text(TAG, json.dumps({"engine": engine(step), "distance": spacing(step), "bits": bits, "white": "near"}))
    Image.fromarray(levels).save(path, pnginfo=info)
    return path


def unstep(depth, steps=255, rounds=40):
    """Undo the 8-bit steps of a rendered depth picture: smooth, but never move a value by more than half a step.

    Slow slopes otherwise become terraces, and their normals show contour lines."""
    import cv2
    import numpy as np

    smooth = depth
    for _ in range(rounds):
        smooth = np.clip(cv2.GaussianBlur(smooth, (0, 0), 3, borderType=cv2.BORDER_REPLICATE),
                         depth - .5 / steps, depth + .5 / steps)
    return smooth


def read_raw(path):
    from capabilities.colordeliver.precision import exr
    return exr(path)[..., 0]


def warnings(dest):
    """The EXR beside the map comes from the model and counts the other way round."""
    return [f"{file.name} beside depth.png holds the model's plain distances: a larger number is farther. In depth.png white is near."
            for file in sorted(dest.glob("*.exr"))]


def run(step, dest, picture, sky, render_raw):
    """`render_raw()` renders DA3's distances and returns the EXR file."""
    if small(step):
        import layer_depth
        value = spread(layer_depth.estimate([picture], clip=False)[0].astype("float64"))
    else:
        value = near_white(read_raw(render_raw()), spacing(step))
    return write(value, dest / "depth.png", step, sky)
