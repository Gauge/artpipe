"""Shared colour-space conversions and perceptual difference metrics.

Provides exact vectorised conversions between 8-bit / unit sRGB, linear sRGB
(IEC 61966-2-1), CIE L*a*b* / LCh (D65, 2 degree), Oklab / Oklch (Ottosson
2020), CIEDE2000 / CIE76 colour differences, Rec. 709 relative luminance and
straight / premultiplied linear-light alpha helpers.
"""

from __future__ import annotations

import re

import numpy as np

try:
    from call_memory import SHARED_POOL, BoundedMemory, content_key, is_missing
except ImportError:
    from ..call_memory import SHARED_POOL, BoundedMemory, content_key, is_missing

_LAB_MEMORY = BoundedMemory(max_entries=12, pool=SHARED_POOL)

_HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
_REC709_Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)

_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_LAB_DELTA = 6.0 / 29.0
_LAB_DELTA3 = _LAB_DELTA ** 3
_LAB_FACTOR = 3.0 * (_LAB_DELTA ** 2)

_OKLAB_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_OKLAB_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)


# Colour maths works in float64 with several temporaries per pixel. Larger pictures go through in bands of rows.
BAND_PIXELS = 1 << 20


def by_rows(fn, *arrays):
    """`fn(*arrays)` for functions that treat every pixel on its own, computed in bands along the first axis.

    The result is the same as one call. Only the inputs and the result are ever held at full size.
    `fn` returns one array or a tuple of arrays, each with the inputs' leading axis."""
    rows = len(arrays[0])
    step = max(1, BAND_PIXELS * rows // max(1, int(np.prod(arrays[0].shape[:2 if arrays[0].ndim > 2 else 1]))))
    if step >= rows:
        return fn(*arrays)
    out = None
    for y in range(0, rows, step):
        part = fn(*(a[y : y + step] for a in arrays))
        parts = part if isinstance(part, tuple) else (part,)
        if out is None:
            out = tuple(np.empty((rows, *p.shape[1:]), p.dtype) for p in parts)
        for whole, p in zip(out, parts):
            whole[y : y + step] = p
    return out if isinstance(part, tuple) else out[0]


def by_colour(fn, rgb):
    """`fn(rgb)` for functions of a pixel's colour alone. A large 8-bit picture is measured once per distinct colour."""
    if rgb.dtype != np.uint8 or rgb.size <= 3 * BAND_PIXELS:
        return by_rows(fn, rgb)

    def packed(band):
        return (band[..., 0].astype(np.int32) << 16) | (band[..., 1].astype(np.int32) << 8) | band[..., 2]

    seen = np.zeros(1 << 24, bool)

    def note(band):
        seen[packed(band)] = True
        return np.empty((len(band), 0))

    by_rows(note, rgb)
    codes = np.flatnonzero(seen)
    colours = np.stack([codes >> 16, codes >> 8 & 255, codes & 255], axis=-1).astype(np.uint8)
    result = by_rows(fn, colours)
    tables = []
    for values in result if isinstance(result, tuple) else (result,):
        tables.append(np.zeros((1 << 24, *values.shape[1:]), values.dtype))
        tables[-1][codes] = values
    out = by_rows(lambda band: tuple(table[index] for index in (packed(band),) for table in tables), rgb)
    return out if isinstance(result, tuple) else out[0]


def parse_hex(value: str, label: str = "color", *, require_hash: bool = False, upper: bool = False) -> str:
    """Validate a 6-digit hex colour string and return canonical #rrggbb (or #RRGGBB)."""
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a #rrggbb hex string")
    s = value.strip()
    if require_hash and not s.startswith("#"):
        raise ValueError(f"{label} must be a #rrggbb hex string")
    if not _HEX_RE.fullmatch(s):
        raise ValueError(f"{label} must be a #rrggbb hex string")
    digits = s[1:] if s.startswith("#") else s
    return "#" + (digits.upper() if upper else digits.lower())


def hex_to_rgb(value: str, label: str = "color") -> tuple[int, int, int]:
    """Parse a #rrggbb hex string into an (R, G, B) int tuple in 0..255."""
    h = parse_hex(value, label)
    return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)


def rgb_to_hex(rgb, *, upper: bool = False) -> str:
    """Format an RGB triplet of bytes (0..255) as #rrggbb (or #RRGGBB)."""
    r, g, b = (int(v) for v in rgb[:3])
    fmt = f"#{r:02X}{g:02X}{b:02X}" if upper else f"#{r:02x}{g:02x}{b:02x}"
    return fmt


def hex_of(rgb) -> str:
    """Uppercase #RRGGBB formatting used by brief intake and check records."""
    return rgb_to_hex(rgb, upper=True)


def _to_unit_srgb(rgb, scale: str = "auto") -> np.ndarray:
    raw = np.asarray(rgb)
    c = raw.astype(np.float64, copy=False)
    if scale == "byte":
        c = c / 255.0
    elif scale == "unit":
        pass
    elif scale == "auto":
        if raw.dtype.kind != "f" or c.max(initial=0.0) > 1.0:
            c = c / 255.0
    else:
        raise ValueError(f"unknown sRGB scale {scale!r}; expected 'auto', 'byte' or 'unit'")
    return np.clip(c, 0.0, 1.0)


_BYTE_SRGB = np.arange(256, dtype=np.float64) / 255.0
_BYTE_LINEAR = np.where(_BYTE_SRGB <= 0.04045, _BYTE_SRGB / 12.92,
                        np.power((_BYTE_SRGB + 0.055) / 1.055, 2.4))


def srgb_to_linear(rgb, *, scale: str = "auto") -> np.ndarray:
    """IEC 61966-2-1 sRGB to linear-light sRGB float64 in [0, 1]."""
    raw = np.asarray(rgb)
    if raw.dtype == np.uint8 and scale in ("auto", "byte"):
        return _BYTE_LINEAR[raw]
    c = _to_unit_srgb(raw, scale=scale)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb_unit(linear) -> np.ndarray:
    """Linear-light sRGB to gamma-encoded unit sRGB float64 in [0, 1]."""
    lin = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def linear_to_srgb(linear) -> np.ndarray:
    """Linear-light sRGB to 8-bit sRGB uint8 [0..255]."""
    srgb = linear_to_srgb_unit(linear)
    return np.floor(np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def relative_luminance(rgb, *, scale: str = "auto") -> np.ndarray:
    """ITU-R BT.709 / sRGB relative luminance Y in [0, 1]."""
    return srgb_to_linear(rgb, scale=scale) @ _REC709_Y


def _fixed_scale(raw, scale: str) -> str:
    """Settle "auto" on the whole array, so that every band reads its values the same way."""
    if scale != "auto" or raw.dtype.kind != "f":
        return "byte" if scale == "auto" else scale
    return "byte" if raw.max(initial=0.0) > 1.0 else "unit"


def srgb_to_lab(rgb, *, scale: str = "auto", dtype=np.float64) -> np.ndarray:
    """CIE L*a*b* (D65, 2 degree) from sRGB uint8 or unit/byte floats, any leading shape."""
    raw = np.asarray(rgb)
    if raw.ndim < 2:
        return _srgb_to_lab(raw, scale).astype(dtype, copy=False)
    scale = _fixed_scale(raw, scale)
    if raw.size >= 4096:
        key = content_key(raw, scale, np.dtype(dtype).str)
        cached = _LAB_MEMORY.get(key)
        if not is_missing(cached):
            return cached
        out = by_rows(lambda band: _srgb_to_lab(band, scale).astype(dtype, copy=False), raw)
        _LAB_MEMORY.put(key, out)
        return out
    return by_rows(lambda band: _srgb_to_lab(band, scale).astype(dtype, copy=False), raw)


def _srgb_to_lab(rgb, scale):
    lin = srgb_to_linear(rgb, scale=scale)
    xyz = (lin @ _SRGB_TO_XYZ.T) / _D65_WHITE
    f = np.where(xyz > _LAB_DELTA3, np.cbrt(xyz), xyz / _LAB_FACTOR + 4.0 / 29.0)
    return np.stack(
        [
            116.0 * f[..., 1] - 16.0,
            500.0 * (f[..., 0] - f[..., 1]),
            200.0 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def lab_to_srgb_unit(lab) -> np.ndarray:
    """CIE L*a*b* (D65) to clipped unit sRGB float64 in [0, 1]."""
    arr = np.asarray(lab, dtype=np.float64)
    fy = (arr[..., 0] + 16.0) / 116.0
    fx = fy + arr[..., 1] / 500.0
    fz = fy - arr[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > _LAB_DELTA, f ** 3, _LAB_FACTOR * (f - 4.0 / 29.0)) * _D65_WHITE
    lin = np.clip(xyz @ _XYZ_TO_SRGB.T, 0.0, 1.0)
    return linear_to_srgb_unit(lin)


def lab_to_srgb(lab) -> np.ndarray:
    """CIE L*a*b* (D65) to 8-bit sRGB uint8, clipped to gamut."""
    c = lab_to_srgb_unit(lab)
    return np.clip(np.round(c * 255.0), 0, 255).astype(np.uint8)


def lab_to_lch(lab) -> np.ndarray:
    """Convert CIE Lab (..., 3) to cylindrical CIE LCh (L, C, hue_degrees in [0, 360))."""
    arr = np.asarray(lab, dtype=np.float64)
    l, a, b = arr[..., 0], arr[..., 1], arr[..., 2]
    c = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    return np.stack([l, c, h], axis=-1)


def lch_to_lab(lch) -> np.ndarray:
    """Convert cylindrical CIE LCh (L, C, hue_degrees) to CIE Lab (..., 3)."""
    arr = np.asarray(lch, dtype=np.float64)
    l, c, h_rad = arr[..., 0], np.maximum(arr[..., 1], 0.0), np.radians(arr[..., 2])
    return np.stack([l, c * np.cos(h_rad), c * np.sin(h_rad)], axis=-1)


def delta_e(lab1, lab2, *, kL: float = 1.0, kC: float = 1.0, kH: float = 1.0) -> np.ndarray:
    """CIEDE2000 colour difference (Sharma et al. 2005), broadcasting over leading axes."""
    one, two = np.asarray(lab1), np.asarray(lab2)
    if max(one.size, two.size) <= 3 * BAND_PIXELS:
        return _delta_e(one, two, kL, kC, kH)
    shape = np.broadcast_shapes(one.shape, two.shape)
    return by_rows(lambda a, b: _delta_e(a, b, kL, kC, kH), np.broadcast_to(one, shape), np.broadcast_to(two, shape))


def _delta_e(lab1, lab2, kL, kC, kH):
    l1, a1, b1 = np.moveaxis(np.asarray(lab1, dtype=np.float64), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(lab2, dtype=np.float64), -1, 0)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cm = (c1 + c2) * 0.5
    cm7 = cm ** 7
    g = 0.5 * (1.0 - np.sqrt(cm7 / (cm7 + 25.0 ** 7)))
    a1p, a2p = a1 * (1.0 + g), a2 * (1.0 + g)
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dlp, dcp = l2 - l1, c2p - c1p
    dh = h2p - h1p
    prod = c1p * c2p
    dh = np.where(prod == 0.0, 0.0, np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh)))
    dhp = 2.0 * np.sqrt(prod) * np.sin(np.radians(dh * 0.5))
    lpm, cpm = (l1 + l2) * 0.5, (c1p + c2p) * 0.5
    hs = h1p + h2p
    hpm = np.where(
        prod == 0.0,
        hs,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            hs * 0.5,
            np.where(hs < 360.0, (hs + 360.0) * 0.5, (hs - 360.0) * 0.5),
        ),
    )
    t = (
        1.0
        - 0.17 * np.cos(np.radians(hpm - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hpm))
        + 0.32 * np.cos(np.radians(3.0 * hpm + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hpm - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hpm - 275.0) / 25.0) ** 2))
    cpm7 = cpm ** 7
    rc = 2.0 * np.sqrt(cpm7 / (cpm7 + 25.0 ** 7))
    l50_2 = (lpm - 50.0) ** 2
    sl = 1.0 + 0.015 * l50_2 / np.sqrt(20.0 + l50_2)
    sc = 1.0 + 0.045 * cpm
    sh = 1.0 + 0.015 * cpm * t
    rt = -np.sin(np.radians(2.0 * dtheta)) * rc
    tl = dlp / (kL * sl)
    tc = dcp / (kC * sc)
    th = dhp / (kH * sh)
    return np.sqrt(np.maximum(0.0, tl * tl + tc * tc + th * th + rt * tc * th))


def delta_e_76(lab1, lab2) -> np.ndarray:
    """Euclidean (CIE76) distance in CIE L*a*b*."""
    diff = np.asarray(lab1, dtype=np.float64) - np.asarray(lab2, dtype=np.float64)
    return np.linalg.norm(diff, axis=-1)


def srgb_to_oklab(rgb, *, scale: str = "byte", dtype=np.float64) -> np.ndarray:
    """Convert sRGB (..., 3) to Oklab (..., 3). Defaults to byte scale [0, 255]."""
    raw = np.asarray(rgb)
    if raw.ndim < 2:
        return _srgb_to_oklab(raw, scale, dtype)
    scale = _fixed_scale(raw, scale)
    return by_rows(lambda band: _srgb_to_oklab(band, scale, dtype), raw)


def _srgb_to_oklab(rgb, scale, dtype):
    lin = srgb_to_linear(rgb, scale=scale)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(l)
    m_ = np.cbrt(m)
    s_ = np.cbrt(s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    out = np.stack((L, a, b_), axis=-1)
    return out.astype(dtype, copy=False)


def oklab_to_srgb_unit(lab) -> np.ndarray:
    """Convert Oklab (..., 3) to clipped unit sRGB float64 in [0, 1]."""
    arr = np.asarray(lab, dtype=np.float64)
    L, a, b_ = arr[..., 0], arr[..., 1], arr[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = np.clip(np.stack((r, g, b), axis=-1), 0.0, 1.0)
    return linear_to_srgb_unit(lin)


def oklab_to_srgb(lab) -> np.ndarray:
    """Convert Oklab (..., 3) to 8-bit sRGB uint8 (..., 3)."""
    srgb = oklab_to_srgb_unit(lab)
    return np.floor(np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def oklab_to_oklch(lab) -> np.ndarray:
    """Convert Oklab (..., 3) to cylindrical Oklch (L, C, hue_degrees in [0, 360))."""
    arr = np.asarray(lab, dtype=np.float64)
    l, a, b = arr[..., 0], arr[..., 1], arr[..., 2]
    c = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    return np.stack([l, c, h], axis=-1)


def oklch_to_oklab(lch) -> np.ndarray:
    """Convert cylindrical Oklch (L, C, hue_degrees) to Oklab (..., 3)."""
    arr = np.asarray(lch, dtype=np.float64)
    l, c, h_rad = arr[..., 0], np.maximum(arr[..., 1], 0.0), np.radians(arr[..., 2])
    return np.stack([l, c * np.cos(h_rad), c * np.sin(h_rad)], axis=-1)


def oklab_distance(lab1, lab2) -> np.ndarray:
    """Euclidean perceptual distance in Oklab."""
    diff = np.asarray(lab1, dtype=np.float64) - np.asarray(lab2, dtype=np.float64)
    return np.linalg.norm(diff, axis=-1)


def premultiply_linear(rgba) -> tuple[np.ndarray, np.ndarray]:
    """Convert straight 8-bit RGBA (..., 4) to (premultiplied_linear_rgb, alpha_unit)."""
    arr = np.asarray(rgba)
    lin = srgb_to_linear(arr[..., :3], scale="byte" if arr.dtype.kind != "f" else "auto")
    alpha = _to_unit_srgb(arr[..., 3], scale="byte" if arr.dtype.kind != "f" else "auto")
    return lin * alpha[..., None], alpha


def unpremultiply_linear(premult_rgb, alpha_unit) -> np.ndarray:
    """Unpremultiply linear RGB by unit alpha into straight 8-bit RGBA (..., 4), zeroing transparent pixels."""
    a = np.clip(np.asarray(alpha_unit, dtype=np.float64), 0.0, 1.0)
    safe_a = np.where(a > 1e-8, a, 1.0)
    lin = np.where(a[..., None] > 1e-8, np.asarray(premult_rgb, dtype=np.float64) / safe_a[..., None], 0.0)
    rgb_u8 = linear_to_srgb(np.clip(lin, 0.0, 1.0))
    a_u8 = np.floor(a * 255.0 + 0.5).astype(np.uint8)
    rgb_u8 = np.where(a_u8[..., None] > 0, rgb_u8, 0)
    return np.concatenate([rgb_u8, a_u8[..., None]], axis=-1)
