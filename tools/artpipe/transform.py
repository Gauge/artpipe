"""Transform block (CPU, exact): crop, pad, scale, rotate, flip, affine, fit to a canvas, pixel-grid
snap, seamless wrap and alpha-tail trim, as one ordered operation list on one image (plus an optional
mask that follows it). Every op records a 3x3 matrix so masks, keypoints and boxes can follow.

Conventions (also written to transform.json):
- Continuous pixel coordinates: pixel (i, j) covers [i, i+1) x [j, j+1); a pixel centre is (i+.5, j+.5).
  Each matrix maps input coordinates to output coordinates. `points` use the same convention.
- Lossless ops (integer crop and pad, flip, quarter turns, nearest scale, wrap shift) only copy input
  pixels or the fill; they create no new values. Integer upscales and quarter turns also invert exactly. Resampling ops blend in premultiplied alpha unless `alpha: "straight"`.
- 8-bit sRGB resampling uses Pillow's kernels on 8-bit data (Pillow premultiplies LA and RGBA itself).
  16-bit input, `space: "linear"` and `precision: "float"` resample in float32 with exact
  premultiplication. The output keeps the input's mode and bit depth; palette images stay indexed
  through ops that create no new colours and otherwise become RGBA, which is reported.
- Sizes round half to even (Python round). Leftover space when aligning goes right and down
  (offset = floor(free * align)). Axis placement rounds half to even.

Planning helpers (validate, describe) use only the standard library.
"""

import math
import re

OPS = ("crop", "pad", "scale", "rotate", "flip", "affine", "fit", "grid", "wrap", "trim_alpha")
SCALE_FILTERS = ("nearest", "box", "bilinear", "hamming", "bicubic", "lanczos")
WARP_FILTERS = ("nearest", "bilinear", "bicubic", "lanczos4")
FILLS = ("transparent", "edge", "reflect", "wrap", "border_median", "border_mode")
CONVENTION = ("continuous: pixel (i, j) covers [i, i+1) x [j, j+1); pixel centres are (i+0.5, j+0.5); "
              "matrices map input to output; sizes round half to even; align offsets floor")
_HEX = re.compile(r"^#([0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
KEYS = {
    "crop": {"box", "to", "threshold", "margin", "context", "square", "min_size", "clamp", "fill"},
    "pad": {"left", "top", "right", "bottom", "to", "align", "fill"},
    "scale": {"factor", "size", "width", "height", "filter", "space", "alpha", "precision"},
    "rotate": {"degrees", "expand", "center", "filter", "fill", "space", "alpha"},
    "flip": {"axis"},
    "affine": {"matrix", "size", "filter", "fill", "space", "alpha"},
    "fit": {"canvas", "content", "threshold", "region", "margin", "mode", "scale", "size", "height", "width",
            "max_size", "upscale", "cell", "align", "axis", "at_x", "ground", "clamp", "filter", "background",
            "composite", "space", "alpha", "precision"},
    "grid": {"cell", "offset", "size", "sampler", "alpha_threshold", "defringe", "upscale"},
    "wrap": {"mode", "shift", "when"},
    "trim_alpha": {"core", "reach"},
}


# ---------------------------------------------------------------- validation (stdlib)

def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def _pair(v, kind=_num):
    return isinstance(v, list) and len(v) == 2 and all(kind(x) for x in v)


def _int(v):
    return type(v) is int


def _fill_ok(v):
    if v in FILLS or v is None:
        return True
    if isinstance(v, str):
        return bool(_HEX.fullmatch(v))
    return isinstance(v, list) and len(v) in (1, 2, 3, 4) and all(_int(x) and 0 <= x <= 65535 for x in v)


def _box_ok(v):
    return isinstance(v, list) and len(v) == 4 and all(_int(x) for x in v) and v[2] > v[0] and v[3] > v[1]


def _margin_ok(v):
    return _num(v) or (isinstance(v, list) and len(v) == 4 and all(_num(x) for x in v))


def validate_ops(ops):
    """Raise ValueError with a fix for the first invalid op; returns the list."""
    if not isinstance(ops, list) or not ops:
        raise ValueError(f"ops is a nonempty list of operations, each with op in {list(OPS)}")
    for i, op in enumerate(ops):
        where = f"ops[{i}]"
        if not isinstance(op, dict) or op.get("op") not in OPS:
            raise ValueError(f"{where}: op is one of {list(OPS)}")
        name = op["op"]
        if "resample" in op and "filter" in KEYS[name]:     # what other steps call it
            if "filter" in op:
                raise ValueError(f"{where}: filter and resample are the same field; name one")
            op["filter"] = op.pop("resample")
        if unknown := set(op) - KEYS[name] - {"op"}:
            raise ValueError(f"{where}: {name} takes {sorted(KEYS[name])}, not {sorted(unknown)}")
        if "fill" in op and not _fill_ok(op["fill"]):
            raise ValueError(f"{where}: fill is one of {list(FILLS)}, #rrggbb, #rrggbbaa or a list of channel values")
        if "background" in op and not _fill_ok(op["background"]):
            raise ValueError(f"{where}: background is transparent, #rrggbb, #rrggbbaa or channel values")
        for k in ("space",):
            if k in op and op[k] not in ("srgb", "linear"):
                raise ValueError(f"{where}: space is srgb (resample encoded values) or linear (linear light)")
        if "alpha" in op and op["alpha"] not in ("premultiplied", "straight"):
            raise ValueError(f"{where}: alpha is premultiplied or straight")
        if "precision" in op and op["precision"] not in ("auto", "float"):
            raise ValueError(f"{where}: precision is auto (8-bit Pillow for 8-bit sRGB) or float")
        if name == "crop":
            if ("box" in op) == ("to" in op):
                raise ValueError(f"{where}: crop takes box [x0, y0, x1, y1] or to: content")
            if "box" in op and not _box_ok(op["box"]):
                raise ValueError(f"{where}: crop box is [x0, y0, x1, y1] integers; it may extend past the edges")
            if op.get("to", "content") not in ("content",):
                raise ValueError(f"{where}: crop to is content (alpha or mask bounds)")
            if "margin" in op and not _margin_ok(op["margin"]):
                raise ValueError(f"{where}: margin is pixels, or [left, top, right, bottom]")
            if "context" in op and not (_num(op["context"]) and 0 <= op["context"] <= 8):
                raise ValueError(f"{where}: context is a fraction of the larger content side, 0 to 8")
            if "min_size" in op and not (_int(op["min_size"]) and op["min_size"] >= 1):
                raise ValueError(f"{where}: min_size is pixels")
            for b in ("square", "clamp"):
                if type(op.get(b, False)) is not bool:
                    raise ValueError(f"{where}: {b} is boolean")
        elif name == "pad":
            if "to" in op:
                if not _pair(op["to"], _int) or min(op["to"]) < 1:
                    raise ValueError(f"{where}: pad to is [width, height]")
                if {"left", "top", "right", "bottom"} & set(op):
                    raise ValueError(f"{where}: pad takes to (with align) or left/top/right/bottom")
            elif not {"left", "top", "right", "bottom"} & set(op):
                raise ValueError(f"{where}: pad needs to or some of left, top, right, bottom")
            for k in ("left", "top", "right", "bottom"):
                if k in op and not (_int(op[k]) and op[k] >= 0):
                    raise ValueError(f"{where}: {k} is a nonnegative integer")
            if "align" in op and not (_pair(op["align"]) and all(0 <= v <= 1 for v in op["align"])):
                raise ValueError(f"{where}: align is [x, y] from 0 to 1 (0.5 centres)")
        elif name == "scale":
            given = [k for k in ("factor", "size", "width", "height") if k in op]
            if not given or (len(given) > 1 and set(given) != {"width", "height"}):
                raise ValueError(f"{where}: scale takes one of factor, size, width or height")
            if "factor" in op and not ((_num(op["factor"]) and op["factor"] > 0) or
                                       (_pair(op["factor"]) and min(op["factor"]) > 0)):
                raise ValueError(f"{where}: factor is a positive number or [x, y]")
            if "size" in op and not (_pair(op["size"], _int) and min(op["size"]) >= 1):
                raise ValueError(f"{where}: size is [width, height]")
            for k in ("width", "height"):
                if k in op and not (_int(op[k]) and op[k] >= 1):
                    raise ValueError(f"{where}: {k} is pixels")
            if op.get("filter", "lanczos") not in SCALE_FILTERS:
                raise ValueError(f"{where}: scale filter is one of {list(SCALE_FILTERS)}")
        elif name in ("rotate", "affine"):
            if name == "rotate" and not _num(op.get("degrees")):
                raise ValueError(f"{where}: rotate needs degrees (counterclockwise)")
            if name == "rotate" and "center" in op and not _pair(op["center"]):
                raise ValueError(f"{where}: center is [x, y] in continuous input coordinates")
            if name == "affine":
                m = op.get("matrix")
                if not (isinstance(m, list) and len(m) == 2
                        and all(isinstance(row, list) and len(row) == 3 and all(map(_num, row)) for row in m)):
                    raise ValueError(f"{where}: matrix is [[a, b, c], [d, e, f]] mapping input to output")
                if "size" in op and not (_pair(op["size"], _int) and min(op["size"]) >= 1):
                    raise ValueError(f"{where}: size is [width, height]")
            if op.get("filter", "bicubic") not in WARP_FILTERS:
                raise ValueError(f"{where}: {name} filter is one of {list(WARP_FILTERS)}")
            if type(op.get("expand", False)) is not bool:
                raise ValueError(f"{where}: expand is boolean")
        elif name == "flip":
            if op.get("axis") not in ("x", "y"):
                raise ValueError(f"{where}: flip axis is x (mirror left-right) or y (top-bottom)")
        elif name == "fit":
            if not (_pair(op.get("canvas"), _int) and min(op["canvas"]) >= 1):
                raise ValueError(f"{where}: fit needs canvas [width, height]")
            c = op.get("content", "alpha")
            if c not in ("alpha", "mask", "image") and not _box_ok(c):
                raise ValueError(f"{where}: content is alpha, mask, image or a box [x0, y0, x1, y1]")
            if op.get("mode", "contain") not in ("contain", "cover", "height", "width", "none"):
                raise ValueError(f"{where}: mode is contain, cover, height, width or none")
            for k in ("height", "width", "cell"):
                if k in op and not (_int(op[k]) and op[k] >= 1):
                    raise ValueError(f"{where}: {k} is a positive integer")
            if "scale" in op and not (_num(op["scale"]) and op["scale"] > 0):
                raise ValueError(f"{where}: scale is a positive number")
            if "size" in op and not (_pair(op["size"], _int) and min(op["size"]) >= 1):
                raise ValueError(f"{where}: size is [width, height] of the placed content")
            if "region" in op and not _box_ok(op["region"]):
                raise ValueError(f"{where}: region is [x0, y0, x1, y1] on the canvas")
            if "margin" in op and not _margin_ok(op["margin"]):
                raise ValueError(f"{where}: margin is pixels, or [left, top, right, bottom]")
            if "max_size" in op and not (isinstance(op["max_size"], list) and len(op["max_size"]) == 2 and
                                         all(v is None or (_num(v) and v >= 1) for v in op["max_size"])):
                raise ValueError(f"{where}: max_size is [width or null, height or null]")
            if "align" in op and not (_pair(op["align"]) and all(0 <= v <= 1 for v in op["align"])):
                raise ValueError(f"{where}: align is [x, y] from 0 to 1")
            if "axis" in op and not (_num(op["axis"]) or op["axis"] in ("center", "mass")):
                raise ValueError(f"{where}: axis is center, mass or an input x coordinate")
            for k in ("at_x", "ground"):
                if k in op and not _num(op[k]):
                    raise ValueError(f"{where}: {k} is a canvas coordinate")
            cl = op.get("clamp", 0)
            if not (cl is None or (_int(cl) and cl >= 0) or (isinstance(cl, list) and len(cl) == 2 and all(
                    v is None or (_int(v) and v >= 0) for v in cl))):
                raise ValueError(f"{where}: clamp is null, a margin in pixels that keeps content inside, or [x, y]")
            if op.get("composite", "over") not in ("over", "replace"):
                raise ValueError(f"{where}: composite is over or replace")
            if op.get("filter", "lanczos") not in SCALE_FILTERS:
                raise ValueError(f"{where}: fit filter is one of {list(SCALE_FILTERS)}")
            if type(op.get("upscale", True)) is not bool:
                raise ValueError(f"{where}: upscale is boolean")
        elif name == "grid":
            cell = op.get("cell", "detect")
            if not (cell == "detect" or (_num(cell) and cell >= 1) or (_pair(cell) and min(cell) >= 1)):
                raise ValueError(f"{where}: cell is detect, a cell size in pixels or [w, h]")
            if "size" in op and not (_int(op["size"]) and op["size"] >= 1 or _pair(op["size"], _int) and min(op["size"]) >= 1):
                raise ValueError(f"{where}: size is the cells of the longer side, or the grid [columns, rows]")
            if "offset" in op and not _pair(op["offset"], _int):
                raise ValueError(f"{where}: offset is [x, y] pixels of the first cell boundary")
            if op.get("sampler", "mode") not in ("mode", "median"):
                raise ValueError(f"{where}: sampler is mode or median")
            if not (_int(op.get("alpha_threshold", 128)) and 1 <= op.get("alpha_threshold", 128) <= 255):
                raise ValueError(f"{where}: alpha_threshold is 1 to 255")
            if type(op.get("defringe", True)) is not bool:
                raise ValueError(f"{where}: defringe is boolean")
            if "upscale" in op and not (_int(op["upscale"]) and 1 <= op["upscale"] <= 64):
                raise ValueError(f"{where}: upscale is an integer factor 1 to 64")
        elif name == "wrap":
            if op.get("mode", "periodic") not in ("periodic", "shift"):
                raise ValueError(f"{where}: wrap mode is periodic (make seamless) or shift (roll by shift)")
            if op.get("mode") == "shift" and not _pair(op.get("shift"), _int):
                raise ValueError(f"{where}: wrap shift needs shift [dx, dy]")
            if op.get("when", "seam") not in ("seam", "always"):
                raise ValueError(f"{where}: wrap when is seam (only fix a tile the seam rule flags) or always")
        elif name == "trim_alpha":
            if not (_int(op.get("core", 128)) and 1 <= op.get("core", 128) <= 255):
                raise ValueError(f"{where}: core is the alpha level of the solid figure, 1 to 255")
            if not (_int(op.get("reach", 1)) and 0 <= op.get("reach", 1) <= 16):
                raise ValueError(f"{where}: reach is the kept rim in pixels, 0 to 16")
    return ops


# ---------------------------------------------------------------- raster

class Raster:
    """Pixels (H, W, C) uint8 or uint16, with mode L, LA, RGB, RGBA or P (indices, C = 1)."""

    def __init__(self, px, mode, *, palette=None, transparency=None, info=None):
        self.px, self.mode, self.palette, self.transparency = px, mode, palette, transparency
        self.info = dict(info or {})

    @property
    def size(self):
        return self.px.shape[1], self.px.shape[0]

    @property
    def bits(self):
        return 16 if self.px.dtype.itemsize == 2 else 8

    @property
    def maxv(self):
        return 65535 if self.bits == 16 else 255

    @property
    def has_alpha(self):
        return self.mode in ("LA", "RGBA")

    def copy(self, px=None, mode=None):
        return Raster(self.px.copy() if px is None else px, mode or self.mode, palette=self.palette,
                      transparency=self.transparency, info=self.info)

    def facts(self):
        return {"size": list(self.size), "mode": self.mode, "bits": self.bits, "palette": self.mode == "P",
                "alpha": self.has_alpha or (self.mode == "P" and self.transparency is not None),
                **{k: v for k, v in self.info.items() if k in ("icc", "exif_orientation", "converted_from")}}


_CHANNELS = {"L": 1, "LA": 2, "RGB": 3, "RGBA": 4, "P": 1}


def _png_bit_depth(path):
    with open(path, "rb") as f:
        head = f.read(26)
    if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        return head[24], head[25]  # bit depth, colour type
    return None, None


def display_size(image):
    """Size after applying the orientation, without decoding pixels."""
    return image.size[::-1] if image.getexif().get(274) in (5, 6, 7, 8) else image.size


def from_pil(im, *, exif="apply"):
    """Raster from a Pillow image; non-native modes are converted and recorded."""
    import numpy as np
    from PIL import ImageOps

    info = {}
    if exif == "apply":
        orient = im.getexif().get(0x0112, 1) if hasattr(im, "getexif") else 1
        if orient not in (None, 1):
            info["exif_orientation"] = orient
            im = ImageOps.exif_transpose(im)
    if im.info.get("icc_profile"):
        info["icc"] = True
        info["icc_profile"] = im.info["icc_profile"]
    mode = im.mode
    if mode == "P":
        trans = im.info.get("transparency")
        if isinstance(trans, bytes):
            trans = list(trans)
        pal = im.getpalette() or []
        return Raster(np.asarray(im, np.uint8)[..., None].copy(), "P", palette=pal, transparency=trans, info=info)
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(im)
        if mode == "I" and (a.min() < 0 or a.max() > 65535):
            raise ValueError("32-bit integer images outside 0..65535 are not supported; convert to 16-bit first")
        if "transparency" in im.info:
            alpha = np.where(a == im.info["transparency"], 0, 65535)
            return Raster(np.stack((a, alpha), axis=-1).astype(np.uint16), "LA",
                          info={**info, "converted_from": mode})
        return Raster(a.astype(np.uint16)[..., None].copy(), "L", info={**info, "converted_from": mode} if mode == "I" else info)
    if mode in ("RGB", "L") and "transparency" in im.info:
        im, info["converted_from"] = im.convert(mode + "A"), mode
    elif mode == "1":
        im, info["converted_from"] = im.convert("L"), "1"
    elif mode == "PA":
        im, info["converted_from"] = im.convert("RGBA"), "PA"
    elif mode not in ("L", "LA", "RGB", "RGBA"):
        info["converted_from"] = mode
        im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
    px = np.asarray(im, np.uint8)
    if px.ndim == 2:
        px = px[..., None]
    return Raster(px.copy(), im.mode, info=info)


def load(path, *, exif="apply"):
    """Read a file keeping its mode, bit depth (8 or 16), palette and ICC profile."""
    import numpy as np
    from PIL import Image

    depth, ctype = _png_bit_depth(path)
    if depth == 16 and ctype in (2, 4, 6):
        # Pillow reads 16-bit colour PNGs as 8-bit; OpenCV keeps all 16 bits (BGR order).
        import cv2
        a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(f"cannot read {path}")
        if a.ndim == 2:
            a = a[..., None]
        if ctype == 4 and a.shape[2] == 4:  # grey + alpha comes back as BGRA
            a = np.stack([a[..., 0], a[..., 3]], -1)
            mode = "LA"
        else:
            a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
            mode = "RGBA" if a.shape[2] == 4 else "RGB"
        with Image.open(path) as im:
            icc = im.info.get("icc_profile")
        return Raster(np.ascontiguousarray(a), mode, info={"icc": True, "icc_profile": icc} if icc else {})
    with Image.open(path) as im:
        im.load()
        return from_pil(im, exif=exif)


def to_pil(r):
    import numpy as np
    from PIL import Image

    if r.mode == "P":
        im = Image.fromarray(r.px[..., 0], "P")
        im.putpalette(r.palette)
        if r.transparency is not None:
            im.info["transparency"] = bytes(r.transparency) if isinstance(r.transparency, list) else r.transparency
        return im
    if r.bits == 16:
        if r.mode != "L":
            raise ValueError("16-bit colour has no Pillow mode; use save()")
        return Image.fromarray(np.ascontiguousarray(r.px[..., 0], "<u2"))
    return Image.fromarray(r.px[..., 0] if r.mode == "L" else r.px, r.mode)


def save(r, path):
    """Write PNG keeping mode, bit depth, palette (and transparency) and ICC profile."""
    import numpy as np

    icc = r.info.get("icc_profile")
    if r.bits == 16 and r.mode != "L":
        import cv2
        a = r.px
        if r.mode == "LA":
            a = np.stack([a[..., 0], a[..., 0], a[..., 0], a[..., 1]], -1)
        a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
        if not cv2.imwrite(str(path), np.ascontiguousarray(a)):
            raise ValueError(f"cannot write {path}")
        return path
    im = to_pil(r)
    kw = {"icc_profile": icc} if icc else {}
    if r.mode == "P" and r.transparency is not None:
        kw["transparency"] = bytes(r.transparency) if isinstance(r.transparency, list) else r.transparency
    im.save(path, **kw)
    return path


# ---------------------------------------------------------------- colour and alpha helpers

def srgb_decode(x):
    """Unit sRGB to linear light (checks.colour), kept in the input's float type."""
    from checks import colour
    return colour.srgb_to_linear(x, scale="unit").astype(getattr(x, "dtype", "float64"), copy=False)


def srgb_encode(x):
    from checks import colour
    return colour.linear_to_srgb_unit(x).astype(getattr(x, "dtype", "float64"), copy=False)


def _expand_palette(r):
    """P -> RGBA (or RGB when no transparency), exact."""
    import numpy as np

    pal = np.array((r.palette + [0] * 768)[:768], np.uint8).reshape(256, 3)
    rgb = pal[r.px[..., 0]]
    if r.transparency is None:
        return Raster(rgb, "RGB", info={**r.info, "converted_from": "P"})
    alpha = np.full(256, 255, np.uint8)
    if isinstance(r.transparency, int):
        alpha[r.transparency] = 0
    else:
        alpha[:len(r.transparency)] = r.transparency
    return Raster(np.dstack([rgb, alpha[r.px[..., 0]]]), "RGBA", info={**r.info, "converted_from": "P"})


def _to_float(r, space, alpha_mode):
    """float32 (H, W, C) in 0..1: colour decoded to linear if asked, premultiplied if asked."""
    import numpy as np

    f = r.px.astype(np.float32) / r.maxv
    nc = f.shape[2] - (1 if r.has_alpha else 0)
    if space == "linear":
        f[..., :nc] = srgb_decode(f[..., :nc])
    if r.has_alpha and alpha_mode == "premultiplied":
        f[..., :nc] *= f[..., nc:]
    return f


def _from_float(f, r, space, alpha_mode):
    import numpy as np

    f = f.copy()
    nc = f.shape[2] - (1 if r.has_alpha else 0)
    if r.has_alpha:
        a = np.clip(f[..., nc:], 0, 1)
        f[..., nc:] = a
        if alpha_mode == "premultiplied":
            safe = np.where(a > 0, a, 1)
            f[..., :nc] = np.where(a > 0, f[..., :nc] / safe, 0)
    if space == "linear":
        f[..., :nc] = srgb_encode(f[..., :nc])
    out = np.clip(np.rint(np.clip(f, 0, 1) * r.maxv), 0, r.maxv).astype(r.px.dtype)
    if r.has_alpha:
        out[out[..., nc] == 0, :nc] = 0
    return out


def parse_fill(fill, r, source=None):
    """A fill as channel values for r's mode, or a border rule name kept as a string."""
    import numpy as np

    if fill in ("edge", "reflect", "wrap"):
        return fill
    src = source if source is not None else r
    if fill in ("border_median", "border_mode"):
        if src.mode == "P" and fill == "border_median":
            return None  # a median of palette indices is not a colour: expand first
        p = src.px
        edge = np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]], axis=0)
        if fill == "border_median":
            v = [int(round(float(x))) for x in np.median(edge, axis=0)]
        else:
            keys, counts = np.unique(edge, axis=0, return_counts=True)
            v = [int(x) for x in keys[int(np.argmax(counts))]]
        return v
    nc = r.px.shape[2]
    if fill in (None, "transparent"):
        if r.mode == "P":
            if isinstance(r.transparency, int):
                return [r.transparency]
            if isinstance(r.transparency, list) and 0 in r.transparency:
                return [r.transparency.index(0)]
            return None  # needs expansion to RGBA
        if not r.has_alpha:
            return None  # needs an alpha channel
        return [0] * nc
    if isinstance(fill, str):
        h = fill[1:]
        rgba = [int(h[i:i + 2], 16) for i in range(0, len(h), 2)]
        rgba = rgba + [255] * (4 - len(rgba))
        if r.bits == 16:
            rgba = [v * 257 for v in rgba]
        if r.mode == "P":
            return None
        if r.mode in ("L", "LA"):
            grey = int(round(0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]))
            return [grey, rgba[3]][:nc]
        return rgba[:nc]
    vals = list(fill)
    if r.mode == "P":
        return vals[:1]
    if len(vals) < nc:
        vals = vals + [r.maxv] * (nc - len(vals))
    return vals[:nc]


def _needs_alpha(r):
    """Add an opaque alpha channel (or expand a palette) so transparent fill is possible."""
    import numpy as np

    if r.mode == "P":
        r = _expand_palette(r)
    if r.has_alpha:
        return r
    a = np.full(r.px.shape[:2] + (1,), r.maxv, r.px.dtype)
    return Raster(np.concatenate([r.px, a], axis=2), {"L": "LA", "RGB": "RGBA"}[r.mode], info=r.info)


def _palette_index(r, fill):
    """Index of an exact palette colour for an opaque #rrggbb fill, else None."""
    if not (isinstance(fill, str) and fill.startswith("#") and len(fill) == 7):
        return None
    rgb = [int(fill[i:i + 2], 16) for i in (1, 3, 5)]
    pal = r.palette or []
    for i in range(min(256, len(pal) // 3)):
        if pal[3 * i:3 * i + 3] == rgb and not (isinstance(r.transparency, int) and r.transparency == i) and not (
                isinstance(r.transparency, list) and i < len(r.transparency) and r.transparency[i] < 255):
            return i
    return None


def _prepare_fill(r, fill, notes, source=None):
    """Return (raster, fill values or mode name), converting mode when the fill needs it."""
    if r.mode == "P" and (i := _palette_index(r, fill)) is not None:
        return r, [i]
    v = parse_fill(fill, r, source)
    if v is None and r.mode == "P" and fill not in (None, "transparent"):
        conv = _expand_palette(r)  # an opaque colour outside the palette: plain colour, no new alpha
        notes.append(f"palette expanded to {conv.mode}: fill {fill} is not in the palette")
        return conv, parse_fill(fill, conv, source)
    if v is None:
        conv = _needs_alpha(r) if (fill in (None, "transparent") or r.mode == "P") else r
        if r.mode == "P" and conv.mode != "P":
            notes.append(f"palette expanded to {conv.mode}: fill {fill or 'transparent'} is not in the palette")
        elif conv.mode != r.mode:
            notes.append(f"{r.mode} gained an alpha channel for the transparent fill")
        r = conv
        v = parse_fill(fill, r, source)
    return r, v


# ---------------------------------------------------------------- matrices

def _eye():
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _translate(dx, dy):
    return [[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]]


def _scale_m(sx, sy):
    return [[float(sx), 0.0, 0.0], [0.0, float(sy), 0.0], [0.0, 0.0, 1.0]]


def invert(m):
    a, b, c = m[0]
    d, e, f = m[1]
    det = a * e - b * d
    if abs(det) < 1e-15:
        raise ValueError("matrix is not invertible")
    ia, ib, id_, ie = e / det, -b / det, -d / det, a / det
    return [[ia, ib, -(ia * c + ib * f)], [id_, ie, -(id_ * c + ie * f)], [0.0, 0.0, 1.0]]


def apply_points(m, points, modulo=None):
    """Map [x, y] points (continuous coordinates) through a 3x3 matrix; wrap by modulo if given."""
    out = []
    for x, y in points:
        u = m[0][0] * x + m[0][1] * y + m[0][2]
        v = m[1][0] * x + m[1][1] * y + m[1][2]
        if modulo:
            u, v = u % modulo[0], v % modulo[1]
        out.append([u, v])
    return out


def apply_box(m, box):
    """Axis-aligned bounds of a mapped box [x0, y0, x1, y1]."""
    xs, ys = zip(*apply_points(m, [[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]]))
    return [min(xs), min(ys), max(xs), max(ys)]


# ---------------------------------------------------------------- resampling

_PIL = {"nearest": 0, "box": 4, "bilinear": 2, "hamming": 5, "bicubic": 3, "lanczos": 1}


def _nearest_index(n_in, n_out):
    import numpy as np
    return np.minimum(((np.arange(n_out) + 0.5) * n_in / n_out).astype(np.int64), n_in - 1)


def resize(r, size, *, filter="lanczos", space="srgb", alpha="premultiplied", precision="auto"):
    """Resize to size (w, h). Returns (raster, facts)."""
    import numpy as np
    from PIL import Image

    w, h = size
    sw, sh = r.size
    facts = {"filter": filter}
    if (w, h) == (sw, sh) and filter != "nearest":
        facts["resampler"] = "identity"
        return r.copy(), facts
    if filter == "nearest":
        if w % sw == 0 and h % sh == 0:
            out = np.repeat(np.repeat(r.px, h // sh, axis=0), w // sw, axis=1)
            facts.update(resampler="integer nearest", lossless=True)
        else:
            out = r.px[_nearest_index(sh, h)][:, _nearest_index(sw, w)]
            facts.update(resampler="nearest (pixel centres)", lossless=True)
        return r.copy(np.ascontiguousarray(out)), facts
    if r.mode == "P":
        r = _expand_palette(r)
        facts["palette_expanded"] = r.mode
    if r.bits == 8 and space == "srgb" and precision == "auto" and (alpha == "premultiplied" or not r.has_alpha):
        im = to_pil(r).resize((w, h), _PIL[filter])
        px = np.asarray(im, np.uint8)
        facts["resampler"] = "pillow 8-bit" + (" premultiplied" if r.has_alpha else "")
        return r.copy(px[..., None] if px.ndim == 2 else px.copy()), facts
    f = _to_float(r, space, alpha)
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(f[..., c]), "F").resize((w, h), _PIL[filter]))
             for c in range(f.shape[2])]
    out = _from_float(np.stack(chans, -1), r, space, alpha)
    facts["resampler"] = f"float32 {space} {alpha if r.has_alpha else ''}".strip()
    return r.copy(out), facts


def warp(r, m, size, *, filter="bicubic", fill="transparent", space="srgb", alpha="premultiplied", notes=None):
    """Affine warp with 3x3 m (input -> output, continuous coordinates) into size (w, h)."""
    import cv2
    import numpy as np

    notes = notes if notes is not None else []
    r, v = _prepare_fill(r, fill, notes)
    # OpenCV places pixel centres on integers: shift by half a pixel on both sides.
    mc = _mul(_translate(-0.5, -0.5), _mul(m, _translate(0.5, 0.5)))
    mat = np.array(mc[:2], np.float64)
    border = ({"edge": cv2.BORDER_REPLICATE, "reflect": cv2.BORDER_REFLECT, "wrap": cv2.BORDER_WRAP}[v]
              if isinstance(v, str) else cv2.BORDER_CONSTANT)
    inter = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC,
             "lanczos4": cv2.INTER_LANCZOS4}[filter]
    if filter == "nearest" or r.mode == "P":
        if r.mode == "P" and filter != "nearest":
            r = _expand_palette(r)
            notes.append(f"palette expanded to {r.mode} for {filter} resampling")
            r, v = _prepare_fill(r, fill, notes)
        else:
            val = tuple(float(x) for x in v) if isinstance(v, list) else 0
            chans = [cv2.warpAffine(np.ascontiguousarray(r.px[..., c]), mat, tuple(size), flags=cv2.INTER_NEAREST,
                                    borderMode=border, borderValue=val[c] if isinstance(val, tuple) else 0)
                     for c in range(r.px.shape[2])]
            return r.copy(np.stack(chans, -1)), {"resampler": "opencv nearest", "lossless": True}
    f = _to_float(r, space, alpha)
    if isinstance(v, list):
        fv = np.array(v, np.float32) / r.maxv
        nc = len(v) - (1 if r.has_alpha else 0)
        if space == "linear":
            fv[:nc] = srgb_decode(fv[:nc])
        if r.has_alpha and alpha == "premultiplied":
            fv[:nc] *= fv[nc]
    chans = []
    for c in range(f.shape[2]):
        chans.append(cv2.warpAffine(np.ascontiguousarray(f[..., c]), mat, tuple(size), flags=inter, borderMode=border,
                                    borderValue=float(fv[c]) if isinstance(v, list) else 0.0))
    out = _from_float(np.stack(chans, -1), r, space, alpha)
    return r.copy(out), {"resampler": f"opencv float32 {filter} {space}" + (f" {alpha}" if r.has_alpha else "")}


# ---------------------------------------------------------------- lossless canvas ops

def window(r, box, fill="transparent", notes=None, source=None):
    """Cut box [x0, y0, x1, y1] (may extend past the edges); outside pixels take the fill. Exact."""
    import numpy as np

    notes = notes if notes is not None else []
    x0, y0, x1, y1 = box
    w, h = r.size
    if 0 <= x0 and 0 <= y0 and x1 <= w and y1 <= h:
        return r.copy(np.ascontiguousarray(r.px[y0:y1, x0:x1]))
    r, v = _prepare_fill(r, fill, notes, source)
    if isinstance(v, str):
        mode = {"edge": "edge", "reflect": "symmetric", "wrap": "wrap"}[v]
        pl, pt, pr, pb = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
        inner = r.px[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
        if inner.size == 0:
            raise ValueError(f"{v} fill needs the box to overlap the image")
        return r.copy(np.pad(inner, ((pt, pb), (pl, pr), (0, 0)), mode=mode))
    out = np.empty((y1 - y0, x1 - x0, r.px.shape[2]), r.px.dtype)
    out[:] = np.array(v, r.px.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = r.px[sy0:sy1, sx0:sx1]
    return r.copy(out)


def content_box(r, mask=None, threshold=0):
    """Bounds [x0, y0, x1, y1] of mask > threshold, else alpha > threshold, else the whole image."""
    import numpy as np

    if mask is not None:
        sel = mask.px[..., 0] > threshold
    elif r.has_alpha:
        sel = r.px[..., -1] > threshold
    elif r.mode == "P" and r.transparency is not None:
        sel = _expand_palette(r).px[..., -1] > threshold
    else:
        return [0, 0, r.size[0], r.size[1]]
    ys, xs = np.nonzero(sel)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def context_box(bbox, size, context=0.0, minimum=0, margin=None, square=False, clamp=False, keep=None):
    """Grow bbox by margin ([l, t, r, b] pixels) or context (fraction of the larger side), grow evenly to
    minimum, optionally square it, and with clamp shift it inside the image (keeping `keep` framed)."""
    x0, y0, x1, y1 = bbox
    if margin is not None:
        ml, mt, mr, mb = (margin,) * 4 if not isinstance(margin, list) else margin
        x0, y0, x1, y1 = x0 - round(ml), y0 - round(mt), x1 + round(mr), y1 + round(mb)
    else:
        pad = round(max(x1 - x0, y1 - y0) * context)
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    w, h = size
    if minimum:
        b = [x0, y0, x1, y1]
        for lo, hi, limit in ((0, 2, w), (1, 3, h)):
            short = max(0, min(minimum, limit) - (b[hi] - b[lo]))
            b[lo] -= short // 2
            b[hi] += short - short // 2
        x0, y0, x1, y1 = b
    if square:
        cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
        x0, y0 = round(cx - side / 2), round(cy - side / 2)
        x1, y1 = x0 + side, y0 + side
    if clamp:
        return shift_inside([x0, y0, x1, y1], size, keep)
    return [x0, y0, x1, y1]


def shift_inside(box, size, keep=None):
    """Shift a window inside the image where it fits, never so far that `keep` touches the cut edge."""
    wx0, wy0, wx1, wy1 = box
    rw, rh = size
    if wx1 - wx0 <= rw:
        shift_x = max(0, -wx0) - max(0, wx1 - rw)
        if keep is not None:
            kx0, _, kx1, _ = keep
            shift_x = min(shift_x, kx0 - wx0) if shift_x > 0 else max(shift_x, kx1 - wx1)
        wx0, wx1 = wx0 + shift_x, wx1 + shift_x
    if wy1 - wy0 <= rh:
        shift_y = max(0, -wy0) - max(0, wy1 - rh)
        if keep is not None:
            _, ky0, _, ky1 = keep
            shift_y = min(shift_y, ky0 - wy0) if shift_y > 0 else max(shift_y, ky1 - wy1)
        wy0, wy1 = wy0 + shift_y, wy1 + shift_y
    return [int(wx0), int(wy0), int(wx1), int(wy1)]


# ---------------------------------------------------------------- placement

def layout(content, canvas, *, mode="contain", scale=None, size=None, height=None, width=None, region=None,
           margin=0, max_size=None, upscale=True, cell=None, align=(0.5, 0.5), axis=None, at_x=None,
           ground=None, clamp=0):
    """Placement arithmetic for fit: returns (placed size (w, h), offset (x, y), scale (sx, sy)).
    content is (x0, y0, x1, y1) in input pixels; axis is an input x coordinate or None. A derived scale k
    is target / extent (then capped by max_size); sizes are round(extent * k). The axis offset uses that
    k, or the actual size ratio when `size` is given. clamp is a margin, [x, y] margins, or None."""
    cw, ch = content[2] - content[0], content[3] - content[1]
    W, H = canvas
    rx0, ry0, rx1, ry1 = region or (0, 0, W, H)
    ml, mt, mr, mb = (margin,) * 4 if not isinstance(margin, (list, tuple)) else margin
    rx0, ry0, rx1, ry1 = rx0 + ml, ry0 + mt, rx1 - mr, ry1 - mb
    bw, bh = max(1, rx1 - rx0), max(1, (ground if ground is not None else ry1) - ry0)
    if size is not None:
        nw, nh = size
        s = None
    else:
        if scale is not None:
            k = scale
        elif mode == "height" or height is not None:
            k = (height or bh) / ch
        elif mode == "width" or width is not None:
            k = (width or bw) / cw
        elif mode == "cover":
            k = max(bw / cw, bh / ch)
        elif mode == "none":
            k = 1.0
        else:
            k = min(bw / cw, bh / ch)
        if max_size is not None:
            mw, mh = max_size
            if mw is not None and cw * k > mw:
                k = mw / cw
            if mh is not None and ch * k > mh:
                k = mh / ch
        if not upscale:
            k = min(k, 1.0)
        if cell:
            # Pixel art: whole-number factors only (or whole-number reductions), placed on the cell grid.
            k = float(max(1, math.floor(k + 1e-9))) if k >= 1 else 1.0 / math.ceil(1 / k - 1e-9)
        nw, nh = max(1, round(cw * k)), max(1, round(ch * k))
        s = (k, k)
    ax = align[0] if align is not None else 0.5
    ay = align[1] if align is not None else 0.5
    if axis is not None and at_x is not None:
        x = round(at_x - ((axis - content[0]) * nw / cw if s is None else (axis - content[0]) * s[0]))
    else:
        x = rx0 + math.floor((rx1 - rx0 - nw) * ax)
    if ground is not None:
        y = round(ground - nh)
    else:
        y = ry0 + math.floor((ry1 - ry0 - nh) * ay)
    if cell:
        x, y = cell * round(x / cell), cell * round(y / cell)
    cx, cy = clamp if isinstance(clamp, (list, tuple)) else (clamp, clamp)
    # Keep the content `clamp` pixels inside the canvas; centre it on an axis where it cannot fit.
    if cx is not None:
        x = max(cx, min(W - nw - cx, x)) if nw <= W - 2 * cx else (W - nw) // 2
    if cy is not None:
        y = max(cy, min(H - nh - cy, y)) if nh <= H - 2 * cy else (H - nh) // 2
    return (int(nw), int(nh)), (int(x), int(y)), s or (nw / cw, nh / ch)


def paste(canvas, layer, xy, composite="over"):
    """Place layer on canvas at integer xy (clipped). over = alpha composite, replace = copy pixels."""
    import numpy as np

    x, y = xy
    W, H = canvas.size
    w, h = layer.size
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    out = canvas.copy()
    if x1 <= x0 or y1 <= y0:
        return out
    src = layer.px[y0 - y:y1 - y, x0 - x:x1 - x]
    if composite == "replace" or not layer.has_alpha:
        out.px[y0:y1, x0:x1] = src
        return out
    if canvas.bits == 8 and canvas.mode == "RGBA" and layer.mode == "RGBA":
        from PIL import Image
        im = Image.fromarray(out.px, "RGBA")
        im.alpha_composite(Image.fromarray(np.ascontiguousarray(layer.px), "RGBA"), dest=(x0, y0),
                           source=(x0 - x, y0 - y, x1 - x, y1 - y))
        out.px = np.asarray(im).copy()
        return out
    m = canvas.maxv
    d = out.px[y0:y1, x0:x1].astype(np.float64) / m
    s_ = src.astype(np.float64) / m
    nc = d.shape[2] - 1
    sa, da = s_[..., nc:], d[..., nc:]
    oa = sa + da * (1 - sa)
    oc = np.where(oa > 0, (s_[..., :nc] * sa + d[..., :nc] * da * (1 - sa)) / np.where(oa > 0, oa, 1), 0)
    out.px[y0:y1, x0:x1] = np.rint(np.concatenate([oc, oa], -1) * m).astype(out.px.dtype)
    return out


def fit_rgba(rgba, canvas, **op):
    """fit for an 8-bit (H, W, 4) array: returns (array, op record). Keys as in the fit op."""
    import numpy as np

    out, _, rec = apply(Raster(np.ascontiguousarray(rgba, dtype=np.uint8), "RGBA"), [{"op": "fit", "canvas": list(canvas), **op}])
    return out.px, rec["ops"][0]


def canvas_of(r, size, fill, notes):
    import numpy as np

    r2, v = _prepare_fill(r, fill, notes)
    if isinstance(v, str):
        raise ValueError("fit background is transparent, a colour or channel values (not a border rule)")
    px = np.empty((size[1], size[0], r2.px.shape[2]), r2.px.dtype)
    px[:] = np.array(v, r2.px.dtype)
    return r2, r2.copy(px)


# ---------------------------------------------------------------- wrap (seamless tiles)

def wrap_edge_steps(pixels, *, peak_channel=False):
    """Mean opposite-edge delta per axis, optionally taking each pixel's largest channel."""
    import numpy as np

    def step(a, b):
        if np.issubdtype(a.dtype, np.integer):
            a = a.astype(np.int32)
        delta = np.abs(a - b)
        if peak_channel:
            delta = delta.max(axis=-1)
        return float(delta.mean())

    return step(pixels[:, 0], pixels[:, -1]), step(pixels[0, :], pixels[-1, :])


def seam_metrics(image, *, channels=3):
    """Mean wrap-edge step against interior steps, per axis (PIL image, Raster, or uint8 ndarray)."""
    import numpy as np

    if isinstance(image, Raster):
        rgb = image if image.mode in ("RGB", "RGBA") else _expand_palette(image) if image.mode == "P" else image
        if channels == "all":
            arr = rgb.px.astype(np.float32) / rgb.maxv
        else:
            arr = rgb.px[..., :3].astype(np.float32) / rgb.maxv if rgb.px.shape[2] >= 3 else \
                np.repeat(rgb.px[..., :1], 3, 2).astype(np.float32) / rgb.maxv
    elif isinstance(image, np.ndarray):
        raw = image[..., None] if image.ndim == 2 else image
        sl = slice(None) if channels == "all" else slice(None, 3)
        arr = raw[..., sl].astype(np.float32) / 255.0
    else:
        arr = np.asarray(image.convert("RGB") if channels != "all" else image, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[..., None]
    if min(arr.shape[:2]) < 2:
        raise ValueError("material too small")
    h_seam, v_seam = wrap_edge_steps(arr)
    h_steps = np.abs(arr[:, :-1] - arr[:, 1:]).mean(axis=(0, 2))
    v_steps = np.abs(arr[:-1, :] - arr[1:, :]).mean(axis=(1, 2))
    h_int, v_int = float(h_steps.mean()), float(v_steps.mean())
    return {
        "h_seam": h_seam,
        "v_seam": v_seam,
        "seam": max(h_seam, v_seam),
        "h_interior": h_int,
        "v_interior": v_int,
        "h_max_interior": float(h_steps.max()),
        "v_max_interior": float(v_steps.max()),
        "h_p95": float(np.percentile(h_steps, 95)),
        "v_p95": float(np.percentile(v_steps, 95)),
        "h_ratio": h_seam / max(h_int, 1e-4),
        "v_ratio": v_seam / max(v_int, 1e-4),
    }


def seam_band(r):
    """Seam band against the seam rule, per axis: the largest of the wrap step (last to first column or
    row) and the steps one pixel in from each edge, over the rule's allowance max(1.35 x mean interior
    step, 1.15 x 95th-percentile step, 2 levels). Periodic wrap makes the opposing edges equal, which
    moves a content mismatch across the seam into the band; a ratio above 1 shows as a seam and the
    input needs a repaint pass of the band (`needs_repaint`)."""
    import numpy as np

    base = _expand_palette(r) if r.mode == "P" else r
    nc = base.px.shape[2] - (1 if base.has_alpha else 0)
    f = base.px[..., :nc].astype(np.float64) / base.maxv
    out = {}
    for axis, name in ((1, "x"), (0, "y")):
        if f.shape[axis] < 4:
            out[name] = None
            continue
        g = np.moveaxis(f, axis, 0)
        lines = np.abs(np.diff(g, axis=0)).reshape(g.shape[0] - 1, -1).mean(1)  # mean step per boundary
        allow = max(1.35 * float(lines.mean()), 1.15 * float(np.percentile(lines, 95)), 2.0 / 255)
        band = max(float(np.abs(g[0] - g[-1]).mean()), float(lines[0]), float(lines[-1]))
        out[name] = round(band / allow, 4)
    vals = [v for v in out.values() if v is not None]
    return {**out, "limit": 1.0, "needs_repaint": bool(vals and max(vals) > 1.0)}


def has_seam(metrics):
    h_bad = metrics["h_seam"] > max(1.35 * metrics["h_interior"], 1.15 * metrics["h_p95"], 2.0 / 255)
    v_bad = metrics["v_seam"] > max(1.35 * metrics["v_interior"], 1.15 * metrics["v_p95"], 2.0 / 255)
    return h_bad or v_bad


def periodic_rgb(src):
    """Periodic plus smooth boundary correction in linear-light RGB, then lock opposing edge texels."""
    import numpy as np
    try:
        from scipy.fft import fft2, ifft2
    except ImportError:
        from numpy.fft import fft2, ifft2

    f = src**2.2
    h, w = f.shape[:2]
    if min(h, w) < 3:
        raise ValueError("material too small")
    diff = np.zeros_like(f)
    diff[0] = f[-1] - f[0]
    diff[-1] = -diff[0]
    diff[:, 0] += f[:, -1] - f[:, 0]
    diff[:, -1] += f[:, 0] - f[:, -1]
    denom = (
        2 * np.cos(np.arange(h) * 2 * np.pi / h)[:, None]
        + 2 * np.cos(np.arange(w) * 2 * np.pi / w)
        - 4
    )
    denom[0, 0] = 1
    smooth = fft2(diff, axes=(0, 1)) / denom[:, :, None]
    smooth[0, 0] = 0
    a = f - ifft2(smooth, axes=(0, 1)).real
    a[0] = a[-1] = (a[0] + a[-1]) / 2
    a[:, 0] = a[:, -1] = (a[:, 0] + a[:, -1]) / 2
    return (np.clip(a, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype("uint8")


def make_tileable(image):
    """8-bit RGB array made seamless (periodic) from a PIL image; alpha is not part of the fix."""
    import numpy as np

    return periodic_rgb(np.array(image.convert("RGB"), dtype=np.float32) / 255)


def _wrap_periodic(r):
    """Periodic fix on the colour channels at the raster's own precision; alpha and mode are kept."""
    import numpy as np

    base = _expand_palette(r) if r.mode == "P" else r
    nc = base.px.shape[2] - (1 if base.has_alpha else 0)
    col = base.px[..., :nc].astype(np.float32) / base.maxv
    if nc == 1:
        col = np.repeat(col, 3, 2)
    if base.bits == 8:
        fixed = periodic_rgb(col)
    else:  # 16-bit: same maths, quantised to 16 bits
        f = col ** 2.2
        h, w = f.shape[:2]
        from numpy.fft import fft2, ifft2
        diff = np.zeros_like(f)
        diff[0] = f[-1] - f[0]
        diff[-1] = -diff[0]
        diff[:, 0] += f[:, -1] - f[:, 0]
        diff[:, -1] += f[:, 0] - f[:, -1]
        denom = 2 * np.cos(np.arange(h) * 2 * np.pi / h)[:, None] + 2 * np.cos(np.arange(w) * 2 * np.pi / w) - 4
        denom[0, 0] = 1
        sm = fft2(diff, axes=(0, 1)) / denom[:, :, None]
        sm[0, 0] = 0
        a = f - ifft2(sm, axes=(0, 1)).real
        a[0] = a[-1] = (a[0] + a[-1]) / 2
        a[:, 0] = a[:, -1] = (a[:, 0] + a[:, -1]) / 2
        fixed = np.rint(np.clip(a, 0, 1) ** (1 / 2.2) * 65535).astype(np.uint16)
    if nc == 1:
        fixed = np.rint(fixed.astype(np.float64).mean(-1, keepdims=True)).astype(base.px.dtype)
    out = base.px.copy()
    out[..., :nc] = fixed
    return base.copy(out)


# ---------------------------------------------------------------- trim

def trim_alpha(alpha, core=128, reach=1):
    """Clear the faint matte tail: alpha below `core` (on the 0..255 scale; scaled by 257 on 16-bit inputs
    when core <= 255) more than `reach` px (4-neighbour) outside the solid figure. An anti-aliased edge is
    1 px wide; matting models leave a 2-3 px tail of 1-30 alpha that composites as a grey rim. Takes and
    returns a PIL image (L or I;16) or a 2D uint8/uint16 array -> array."""
    import numpy as np

    as_image = not isinstance(alpha, np.ndarray)
    if as_image:
        arr = np.asarray(alpha)
        a = np.clip(arr, 0, 65535).astype(np.uint16) if arr.dtype.itemsize >= 2 else arr.astype(np.uint8)
    else:
        a = alpha
    thresh = core * 257 if (a.dtype.itemsize == 2 and core <= 255) else core
    near = a >= thresh
    for _ in range(reach):
        core_ = near.copy()   # 4-neighbour (cross) growth by 1 px
        near[1:] |= core_[:-1]
        near[:-1] |= core_[1:]
        near[:, 1:] |= core_[:, :-1]
        near[:, :-1] |= core_[:, 1:]
    out = np.where(near, a, 0).astype(a.dtype)
    if as_image:
        from PIL import Image
        return (Image.fromarray(np.ascontiguousarray(out, "<u2")) if out.dtype == np.uint16
                else Image.fromarray(out.astype(np.uint8), "L"))
    return out


# ---------------------------------------------------------------- the op list

def _grid_axis(n, cells, offset, step):
    """(start, step) of grid cells on one axis, as transform_grid._cell_bounds lays them out."""
    import transform_grid as tg
    return tg.cell_start(n, cells, offset, step)


def _rot_size(w, h, m):
    xs, ys = zip(*apply_points(m, [[0, 0], [w, 0], [0, h], [w, h]]))
    return max(xs) - min(xs), max(ys) - min(ys), min(xs), min(ys)


def _quarter(deg):
    q = deg / 90.0
    return int(round(q)) % 4 if abs(q - round(q)) < 1e-9 else None


def run_op(r, op, mask=None):
    """Apply one op. Returns (raster, mask, record) where record has the matrix and facts."""
    import numpy as np

    name = op["op"]
    notes = []
    w, h = r.size
    rec = {"op": name, "size_in": [w, h]}
    m = _eye()
    lossless = False
    if name == "crop":
        if "box" in op:
            box = list(op["box"])
        else:
            bb = content_box(r, mask, op.get("threshold", 0))
            if bb is None:
                raise ValueError("crop to content: the image (or mask) has no content above the threshold")
            rec["content"] = bb
            box = context_box(bb, (w, h), op.get("context", 0.0), op.get("min_size", 0), op.get("margin"),
                              op.get("square", False))
        if op.get("clamp"):
            box = shift_inside(box, (w, h), rec.get("content"))
        rec["box"] = box
        r = window(r, box, op.get("fill", "transparent"), notes)
        if mask is not None:
            mask = window(mask, box, [0])
        m = _translate(-box[0], -box[1])
        lossless = True
    elif name == "pad":
        if "to" in op:
            tw, th = op["to"]
            ax, ay = op.get("align", [0.5, 0.5])
            if tw < w or th < h:
                raise ValueError(f"pad to {op['to']} is smaller than the image {[w, h]}; crop first")
            left, top = math.floor((tw - w) * ax), math.floor((th - h) * ay)
            right, bottom = tw - w - left, th - h - top
        else:
            left, top, right, bottom = (op.get(k, 0) for k in ("left", "top", "right", "bottom"))
        box = [-left, -top, w + right, h + bottom]
        rec["box"] = box
        r = window(r, box, op.get("fill", "transparent"), notes)
        if mask is not None:
            mask = window(mask, box, [0])
        m = _translate(left, top)
        lossless = True
    elif name == "scale":
        if "size" in op:
            nw, nh = op["size"]
        elif "factor" in op:
            fx, fy = op["factor"] if isinstance(op["factor"], list) else (op["factor"],) * 2
            nw, nh = max(1, round(w * fx)), max(1, round(h * fy))
        elif "width" in op and "height" in op:
            nw, nh = op["width"], op["height"]
        elif "width" in op:
            nw, nh = op["width"], max(1, round(h * op["width"] / w))
        else:
            nw, nh = max(1, round(w * op["height"] / h)), op["height"]
        r, facts = resize(r, (nw, nh), filter=op.get("filter", "lanczos"), space=op.get("space", "srgb"),
                          alpha=op.get("alpha", "premultiplied"), precision=op.get("precision", "auto"))
        rec.update(facts)
        lossless = facts.get("lossless", False)
        if mask is not None:
            mask, _ = resize(mask, (nw, nh), filter=op.get("filter", "lanczos"))
        m = _scale_m(nw / w, nh / h)
    elif name == "flip":
        if op["axis"] == "x":
            r = r.copy(np.ascontiguousarray(r.px[:, ::-1]))
            mask = mask.copy(np.ascontiguousarray(mask.px[:, ::-1])) if mask is not None else None
            m = [[-1.0, 0.0, float(w)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        else:
            r = r.copy(np.ascontiguousarray(r.px[::-1]))
            mask = mask.copy(np.ascontiguousarray(mask.px[::-1])) if mask is not None else None
            m = [[1.0, 0.0, 0.0], [0.0, -1.0, float(h)], [0.0, 0.0, 1.0]]
        lossless = True
    elif name in ("rotate", "affine"):
        if name == "rotate":
            deg = float(op["degrees"])
            q = _quarter(deg)
            cx, cy = op.get("center", [w / 2, h / 2])
            if q is not None and "center" not in op and (op.get("expand", False) or q % 2 == 0 or w == h):
                # Quarter turns are exact. Counterclockwise on screen (y down).
                r = r.copy(np.ascontiguousarray(np.rot90(r.px, q)))
                mask = mask.copy(np.ascontiguousarray(np.rot90(mask.px, q))) if mask is not None else None
                m = [_eye(), [[0.0, 1.0, 0.0], [-1.0, 0.0, float(w)], [0, 0, 1.0]],
                     [[-1.0, 0.0, float(w)], [0.0, -1.0, float(h)], [0, 0, 1.0]],
                     [[0.0, -1.0, float(h)], [1.0, 0.0, 0.0], [0, 0, 1.0]]][q]
                rec.update(degrees=deg, size_out=list(r.size), matrix=m, lossless=True, resampler="quarter turn")
                return r, mask, rec
            t = math.radians(deg)
            c, s = math.cos(t), math.sin(t)
            rot = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]  # counterclockwise with y down
            m = _mul(_translate(cx, cy), _mul(rot, _translate(-cx, -cy)))
            size = (w, h)
            if op.get("expand"):
                bw, bh, minx, miny = _rot_size(w, h, m)
                size = (max(1, math.ceil(bw - 1e-9)), max(1, math.ceil(bh - 1e-9)))
                # Centre the rotated bounds in the integer canvas.
                m = _mul(_translate(-minx + (size[0] - bw) / 2, -miny + (size[1] - bh) / 2), m)
            rec["degrees"] = deg
        else:
            m = [list(map(float, op["matrix"][0])), list(map(float, op["matrix"][1])), [0.0, 0.0, 1.0]]
            size = tuple(op.get("size", [w, h]))
        r, facts = warp(r, m, size, filter=op.get("filter", "bicubic"), fill=op.get("fill", "transparent"),
                        space=op.get("space", "srgb"), alpha=op.get("alpha", "premultiplied"), notes=notes)
        rec.update(facts)
        if mask is not None:
            mask, _ = warp(mask, m, size, filter=op.get("filter", "bicubic"), fill=[0])
    elif name == "fit":
        c = op.get("content", "alpha")
        if isinstance(c, list):
            bb = c
        elif c == "image":
            bb = [0, 0, w, h]
        else:
            if c == "mask" and mask is None:
                raise ValueError("fit content mask needs a mask input")
            bb = content_box(r, mask if c == "mask" else None, op.get("threshold", 0))
            if bb is None:
                raise ValueError(f"fit: no {c} content above the threshold")
        axis = op.get("axis")
        if axis == "center":
            axis = (bb[0] + bb[2]) / 2
        elif axis == "mass":
            sel = (mask.px[..., 0] if (c == "mask" and mask is not None) else
                   r.px[..., -1] if r.has_alpha else np.ones((h, w), np.uint8)).astype(np.float64)
            axis = float((sel.sum(0) * (np.arange(w) + 0.5)).sum() / max(sel.sum(), 1e-9))
        if axis is not None and "at_x" not in op:
            op = {**op, "at_x": op["canvas"][0] / 2}
        size, xy, s = layout(bb, op["canvas"], mode=op.get("mode", "contain"), scale=op.get("scale"),
                             size=op.get("size"), height=op.get("height"), width=op.get("width"),
                             region=op.get("region"), margin=op.get("margin", 0), max_size=op.get("max_size"),
                             upscale=op.get("upscale", True), cell=op.get("cell"), align=op.get("align", [0.5, 0.5]),
                             axis=axis, at_x=op.get("at_x"), ground=op.get("ground"),
                             clamp=op.get("clamp", 0))
        piece = window(r, bb)
        filt = "nearest" if op.get("cell") else op.get("filter", "lanczos")
        piece, facts = resize(piece, size, filter=filt, space=op.get("space", "srgb"),
                              alpha=op.get("alpha", "premultiplied"), precision=op.get("precision", "auto"))
        rec.update(facts, content=bb, placed=[xy[0], xy[1], xy[0] + size[0], xy[1] + size[1]], axis=axis,
                   scale=[round(v, 10) for v in s])
        bg = op.get("background", "transparent")
        piece, cv = canvas_of(piece, op["canvas"], bg, notes)
        if piece.mode != cv.mode:
            piece = _needs_alpha(piece)
        r = paste(cv, piece, xy, op.get("composite", "over"))
        if mask is not None:
            mp, _ = resize(window(mask, bb), size, filter=filt)
            mc = mask.copy(np.zeros((op["canvas"][1], op["canvas"][0], 1), mask.px.dtype))
            mask = paste(mc, mp, xy, "replace")
        m = _mul(_translate(*xy), _mul(_scale_m(size[0] / (bb[2] - bb[0]), size[1] / (bb[3] - bb[1])),
                                       _translate(-bb[0], -bb[1])))
        lossless = facts.get("lossless", False)
    elif name == "grid":
        import transform_grid as tg
        base = _expand_palette(r) if r.mode == "P" else r
        if base.bits != 8:  # pixel colours are 8-bit: snap on the rounded 8-bit values (noted)
            base = base.copy(np.rint(base.px / 257.0).astype(np.uint8))
            notes.append("16-bit input reduced to 8 bits for the grid snap")
        rgba = _needs_alpha(base).px if base.mode != "RGBA" else base.px
        if base.mode in ("L", "LA"):
            g = _needs_alpha(base).px
            rgba = np.dstack([g[..., 0], g[..., 0], g[..., 0], g[..., 1]])
        cell = op.get("cell", "detect")
        if cell == "detect" and "size" not in op:
            grid = tg.detect_grid(rgba)
            if grid["detected"]:
                notes.append(tg.reading_note(grid, "the result", "`size` in cells or `cell` in pixels"))
        elif "size" in op:
            grid = tg.resolve_target_grid(rgba, op["size"])
        else:
            cw_, ch_ = cell if isinstance(cell, list) else (cell, cell)
            ox, oy = op.get("offset", [0, 0])
            gw = max(1, math.floor((w - ox) / cw_ + 1e-9)) if ox else max(1, round(w / cw_))
            gh = max(1, math.floor((h - oy) / ch_ + 1e-9)) if oy else max(1, round(h / ch_))
            grid = {"w": gw, "h": gh, "offset_x": ox, "offset_y": oy, "cell_w": float(cw_), "cell_h": float(ch_),
                    "detected": False, "score": 0.0}
        snapped = tg.downscale_grid(rgba, grid, sampler=op.get("sampler", "mode"),
                                    alpha_threshold=op.get("alpha_threshold", 128), defringe=op.get("defringe", True))
        up = op.get("upscale", 1)
        if up > 1:
            snapped = tg.upscale_nearest(snapped, up)
        r = Raster(snapped, "RGBA", info=r.info)
        rec["grid"] = grid
        if mask is not None:
            mask = mask.copy(np.repeat(np.repeat(
                (tg.downscale_grid(np.dstack([mask.px[..., 0]] * 3 + [mask.px[..., 0]]), grid, sampler="median",
                                   alpha_threshold=128, defringe=False)[..., 3:]), up, 0), up, 1))
        # Output cell i covers input [start + i*step, start + (i+1)*step) on each axis.
        (x0, xs), (y0, ys) = (_grid_axis(w, grid["w"], grid["offset_x"], grid["cell_w"]),
                              _grid_axis(h, grid["h"], grid["offset_y"], grid["cell_h"]))
        rec["cell_origin"], rec["cell_step"] = [x0, y0], [xs, ys]
        m = _mul(_scale_m(up / xs, up / ys), _translate(-x0, -y0))
    elif name == "wrap":
        if op.get("mode", "periodic") == "shift":
            dx, dy = op["shift"]
            r = r.copy(np.ascontiguousarray(np.roll(r.px, (dy, dx), axis=(0, 1))))
            mask = mask.copy(np.ascontiguousarray(np.roll(mask.px, (dy, dx), axis=(0, 1)))) if mask is not None else None
            m = _translate(dx, dy)
            rec["modulo"] = [w, h]
            lossless = True
        else:
            rec["seam_before"] = seam_metrics(r)
            # An already seamless tile is left as it is (as the tile kind does): the decomposition would
            # treat its natural step across the wrap as a jump and spread a correction over the image.
            rec["already_seamless"] = not has_seam(rec["seam_before"])
            if op.get("when", "seam") == "always" or not rec["already_seamless"]:
                r = _wrap_periodic(r)
            rec["seam_after"] = seam_metrics(r)
            rec["seam_band"] = seam_band(r)
    elif name == "trim_alpha":
        if not r.has_alpha:
            notes.append("no alpha channel: trim_alpha left the image unchanged")
        else:
            px = r.px.copy()
            px[..., -1] = trim_alpha(px[..., -1], op.get("core", 128), op.get("reach", 1))
            px[px[..., -1] == 0, :-1] = 0
            rec["cleared"] = int(((r.px[..., -1] > 0) & (px[..., -1] == 0)).sum())
            r = r.copy(px)
    rec.update(size_out=list(r.size), matrix=[[round(v, 10) for v in row] for row in m], lossless=lossless)
    if notes:
        rec["notes"] = notes
    return r, mask, rec


def apply(r, ops, *, mask=None, points=None, boxes=None):
    """Run the op list. Returns (raster, mask, record) where record is the transform.json body."""
    validate_ops(ops)
    record = {"convention": CONVENTION, "input": r.facts(), "ops": []}
    if mask is not None and mask.size != r.size:
        raise ValueError(f"mask size {list(mask.size)} must match the input {list(r.size)}")
    total = _eye()
    modulo = None
    for op in ops:
        r, mask, rec = run_op(r, op, mask)
        record["ops"].append(rec)
        total = _mul(rec["matrix"], total)
        if "modulo" in rec:
            modulo = rec["modulo"]
    record["output"] = r.facts()
    record["matrix"] = [[round(v, 10) for v in row] for row in total]
    record["inverse"] = [[round(v, 10) for v in row] for row in invert(total)]
    record["lossless"] = all(o["lossless"] for o in record["ops"])
    if modulo:
        record["modulo"] = modulo
    if points:
        record["points"] = apply_points(total, points, modulo)
    if boxes:
        record["boxes"] = [apply_box(total, b) for b in boxes]
    if any(o["op"] == "wrap" for o in ops) and min(r.size) >= 3:
        record["seam"] = seam_metrics(r)
        if any(op["op"] == "wrap" and op.get("mode", "periodic") == "periodic" for op in ops):
            record["seam_band"] = seam_band(r)
    return r, mask, record
