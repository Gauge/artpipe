"""Independent sheet regions and masked PBR layers. No asset generation outside a region."""
import zlib

import numpy as np
from PIL import Image, ImageColor

import normalmap
from paths import contained
import surface_fields
from .plan import CHANNELS


def _read(path, mode, size=None):
    with Image.open(path) as image:
        if image.mode not in ("1", "L", "P", "RGB", "RGBA", "LA"):
            raise ValueError(f"Expected 8-bit source: {path.name}")
        data = image.convert(mode)
        if size and data.size != size:
            data = data.resize(size, Image.Resampling.NEAREST)
        return np.array(data)


def _scalar(spec, sources, size, seed):
    if isinstance(spec, int):
        return _read(sources[spec], "L", size) / 255.
    return surface_fields.generate(spec, size, seed)[0]


def _coverage(row, sources, albedo, seed):
    h, w = albedo.shape[:2]
    mask = _scalar(row["mask"], sources, (w, h), seed) if "mask" in row else 1.
    black, white = row.get("levels", [0., 1.])
    alpha = albedo[..., 3] * np.clip((mask - black) / (white - black), 0, 1)
    u = (np.arange(w) + .5) / w
    v = (np.arange(h)[:, None] + .5) / h
    a, b, c, d = row.get("bounds", [0, 1, 0, 1])
    left = a + (c - a) * v
    right = b + (d - b) * v
    xfade, yfade = row.get("feather", [0., 0.])
    for distance, fade in ((np.minimum(u - left, right - u), xfade), (np.minimum(v, 1 - v), yfade)):
        if fade:
            t = np.clip(distance / fade, 0, 1)
            alpha *= t*t*(3 - 2*t)
        else:
            alpha *= distance >= 0
    albedo[..., 3] = np.rint(alpha)
    # Extrapolate only into zero coverage, without wrapping through the next part.
    opaque = albedo[..., 3] > 0
    if not opaque.any():
        raise ValueError(f"Empty coverage in {row['id']}")
    if not opaque.all():
        import cv2
        _, labels = cv2.distanceTransformWithLabels((~opaque).astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
        albedo[~opaque, :3] = albedo[opaque, :3][labels[~opaque] - 1]


def _piece(step, row, sources, trim):
    w, h = size = tuple(row["rect"][2:])
    mode = "RGB" if trim else "RGBA"
    if "reuse" in row:
        source = sources[row["reuse"]]
        maps = {}
        for key, fmt in zip(CHANNELS, (mode, "RGB", "L", "RGB")):
            path = contained(source, key + ".png")
            with Image.open(path) as image:
                if image.mode != fmt or image.size != size:
                    raise ValueError(f"reuse requires matching dimensions and mode for {key}")
                maps[key] = np.array(image)
        if "albedo" in row:
            color = row["albedo"]
            maps["albedo"][..., :3] = (_read(sources[color], "RGB", size) if isinstance(color, int)
                                        else ImageColor.getrgb(color))
        return maps

    seed = step["seed"] ^ zlib.crc32(row["id"].encode())
    color = row.get("albedo", step["base_color"])
    albedo = (_read(sources[color], mode, size) if isinstance(color, int)
              else np.array(Image.new(mode, size, color)))
    if not trim:
        _coverage(row, sources, albedo, seed)
    if "height" in row:
        height = _scalar(row["height"], sources, size, seed)
    elif "relief" in row:
        height = .5 + .5 * row["relief"] * (albedo[..., 3] / 255.)
    else:
        height = np.full((h, w), .5)
    if "normal" in row:
        normal = _read(sources[row["normal"]], "RGB", size)
    else:
        # A single repeated boundary row keeps V clamped even with U wrapping.
        normals = normalmap.height_to_normals(np.pad(height, ((1, 1), (0, 0)), mode="edge"),
                                              step["normal_strength"], step["normal_convention"], tileable=trim)
        normal = normalmap.encode_normals(normals[1:-1])
    if "orm" in row:
        orm = _read(sources[row["orm"]], "RGB", size)
    else:
        rough = row.get("roughness", sum(step["roughness_range"]) / 2)
        orm = np.empty((h, w, 3), dtype=np.uint8)
        orm[:] = (255, round(255 * rough), round(255 * step["metallic"]))
    return dict(albedo=albedo, normal=normal, height=np.rint(height * 255).astype(np.uint8), orm=orm)


def sheet(step, resolve, uv_rect):
    size = step["size"]
    trim = step["mode"] == "trim"
    pad = step["padding"]
    dx = 0 if trim else pad
    sources = [resolve(ref) for ref in step.get("sources", [])]
    buffers = dict(albedo=np.zeros((size, size, 3 if trim else 4), dtype=np.uint8),
                   normal=np.empty((size, size, 3), dtype=np.uint8),
                   height=np.full((size, size), 128, dtype=np.uint8),
                   orm=np.empty((size, size, 3), dtype=np.uint8))
    buffers["normal"][:] = (128, 128, 255)
    buffers["orm"][:] = (255, 255, 0)
    wrap = {"u": "repeat" if trim else "clamp", "v": "clamp"}
    regions = []
    for row in step["parts"]:
        x, y, w, h = row["rect"]
        for key, values in _piece(step, row, sources, trim).items():
            padding = [(pad, pad), (dx, dx)] + [(0, 0)] * (values.ndim - 2)
            padded = np.pad(values, padding, mode="edge")
            if not trim and key == "albedo":
                padded[..., 3] = np.pad(values[..., 3], pad)
            buffers[key][y-pad:y+h+pad, x-dx:x+w+dx] = padded
        regions.append(dict(id=row["id"], kind="trim_strip" if trim else "decal",
                            pixel_rect=row["rect"], padding_px=pad, wrap=wrap,
                            uv_rect=uv_rect(x, y, w, h, size, step["uv_origin"]),
                            maps="parts/" + row["id"]))
    return buffers, regions, wrap


def save_parts(dest, regions, maps):
    for region in regions:
        x, y, w, h = region["pixel_rect"]
        folder = dest / region["maps"]
        folder.mkdir(parents=True)
        for key in (*CHANNELS, "roughness"):
            array = maps[key][y:y+h, x:x+w]
            Image.fromarray(array).save(folder / (key + ".png"))
            if key == "albedo" and array.shape[-1] == 4:
                Image.fromarray(array[..., 3]).save(folder / "alpha.png")


def apply_palette(albedo, colors):
    import recolour as rc
    # Include bleed pixels and preserve all 256 alpha levels.
    opaque = np.full((*albedo.shape[:2], 4), 255, dtype=np.uint8)
    opaque[..., :3] = albedo[..., :3]
    result = rc.lock_palette(opaque, [ImageColor.getrgb(s) for s in colors], require_opaque_only=True)
    if albedo.shape[2] == 4:
        result[..., 3] = albedo[..., 3]
        return result
    return result[..., :3]
