"""Periodic scalar layers sampled at texel centres. Planning needs only stdlib."""
import math
import re

from mask_distance import precise_distance

def unit(v):
    return type(v) in (int, float) and 0 <= v <= 1


def validate_field(spec, source):
    if not isinstance(spec, dict) or spec.keys() - {"layers", "stops"}:
        raise ValueError("field expects layers and optional stops")
    layers = spec.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= 64:
        raise ValueError("field needs 1..64 layers")
    for i, layer in enumerate(layers):
        if not isinstance(layer, dict) or layer.keys() - {"shape", "repeat", "offset", "op", "radius", "amount"}:
            raise ValueError("Invalid field layer")
        shape = layer.get("shape")
        if shape not in ("wave", "gradient", "noise", "disc", "alpha", "distance", "constant"):
            raise ValueError("Unknown field shape")
        if shape in ("distance", "alpha") and not source:
            raise ValueError("Alpha and distance require input")
        if "radius" in layer and shape not in ("distance", "disc"):
            raise ValueError("radius requires distance or disc")
        if not unit(layer.get("amount", 1)) or not unit(layer.get("radius", .25)) or layer.get("radius") == 0:
            raise ValueError("Use amount 0..1 and radius (0,1]")
        if "op" in layer and (not i or layer["op"] not in ("add", "subtract", "multiply", "min", "max")):
            raise ValueError("Use add/subtract/multiply/min/max after the first layer")
        for name in ("repeat", "offset"):
            if name not in layer:
                continue
            pair = layer[name]
            if not isinstance(pair, list) or len(pair) != 2 or not all(
                    type(v) is int and 1 <= v <= 1024 if name == "repeat" else
                    type(v) in (float, int) and math.isfinite(v) for v in pair):
                raise ValueError("Expected repeat [1..1024,1..1024] integers and finite offset pair")
    if "stops" in spec:
        stops = spec["stops"]
        if not isinstance(stops, list) or len(stops) < 2 or not all(
                isinstance(s, list) and len(s) == 2 and unit(s[0]) and
                isinstance(s[1], str) and re.fullmatch("#[a-fA-F0-9]{6}", s[1]) for s in stops
        ) or any(a[0] >= b[0] for a, b in zip(stops, stops[1:])):
            raise ValueError("Expected increasing field stops [[0..1, '#rrggbb'], ...]")


def generate(spec, size, seed, source=None):
    import numpy as np
    from PIL import Image

    w, h = size
    rng = np.random.default_rng(seed)
    ops = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply,
           "max": np.maximum, "min": np.minimum}
    field = None
    for layer in spec["layers"]:
        nx, ny = layer.get("repeat", [1, 1])
        dx, dy = layer.get("offset", [0, 0])
        x = ((np.arange(w) * nx % w + .5 * nx) / w + dx % 1) % 1
        y = ((np.arange(h)[:, None] * ny % h + .5 * ny) / h + dy % 1) % 1
        shape = layer["shape"]
        radius = layer.get("radius", .25)
        if shape == "wave":
            a = .5 - .5 * np.cos(2 * np.pi * x)
        elif shape == "gradient":
            a = x
        elif shape == "disc":
            a = np.hypot(x - .5, y - .5) <= radius
        elif shape == "noise":
            # Smooth periodic value noise on a wrapped lattice.
            grid = rng.random((ny, nx))
            u = ((np.arange(w) + .5) * nx / w + dx % 1) % nx
            v = ((np.arange(h)[:, None] + .5) * ny / h + dy % 1) % ny
            i, j = u.astype(int), v.astype(int)
            tx, ty = u - i, v - j
            tx, ty = tx*tx*(3-2*tx), ty*ty*(3-2*ty)
            a = sum(grid[(j+b) % ny, (i+c) % nx] * bx * by
                    for b, by in enumerate((1-ty, ty)) for c, bx in enumerate((1-tx, tx)))
        elif shape == "constant":
            a = 1.
        else:
            with Image.open(source) as im:
                alpha = np.asarray(im.convert("RGBA"))[..., 3]
            a = alpha[(y * alpha.shape[0]).astype(int), (x * alpha.shape[1]).astype(int)] / 255.
            if shape == "distance":
                dist = precise_distance(np.tile(a >= .5, (3, 3)))
                a = np.maximum(0, 1 - dist[h:2*h, w:2*w] / (radius * min(w, h)))
        a = np.broadcast_to(a, (h, w)) * layer.get("amount", 1)
        field = a if field is None else np.clip(ops[layer.get("op", "multiply")](field, a), 0, 1)
    pixels = np.rint(field * 255).astype("uint8")
    if "stops" in spec:
        knots, colors = zip(*spec["stops"])
        channels = zip(*(bytes.fromhex(c[1:]) for c in colors))
        pixels = np.rint(np.stack([np.interp(field, knots, c) for c in channels], -1)).astype("uint8")
    return field, pixels


def derivatives(field):
    import numpy as np
    result = {}
    for axis, key in enumerate(("y", "x")):
        delta = np.roll(field, -1, axis) - field
        result[key] = dict(mean_step=float(abs(delta).mean()),
                           wrap_step=float(abs(delta.take(-1, axis)).mean()),
                           wrap_slope_change=float(abs(delta.take(-1, axis) - delta.take(0, axis)).mean()))
    return result


def check_pack(step, names):
    if "pack" not in step:
        return
    pack = step["pack"]
    if not isinstance(pack, list) or len(pack) not in (3, 4):
        raise ValueError("pack needs three or four channels")
    for c in pack:
        if unit(c):
            continue
        if not isinstance(c, str) or not re.fullmatch(r"!?[a-z0-9_]+\.[rgba]", c) or c.lstrip("!").split(".")[0] not in names:
            raise ValueError("pack expects a supplied map.channel, !map.channel or 0..1")


def packed(pack, images):
    """Copy data bytes verbatim, leaving sRGB conversion to the caller."""
    from PIL import Image, ImageOps
    size = next(iter(images.values())).size
    result = []
    for channel in pack:
        if unit(channel):
            band = Image.new("L", size, round(channel * 255))
        else:
            src, key = channel.lstrip("!").split(".")
            image = images[src]
            if image.size != size or image.mode.startswith("I"):
                raise ValueError("pack requires registered 8-bit channels")
            band = image.convert("RGBA").getchannel(key.upper())
            if channel.startswith("!"):
                band = ImageOps.invert(band)
        result.append(band)
    return Image.merge("RGBA"[:len(result)], result)
