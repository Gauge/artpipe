"""Compose tile maps under full-footprint weights, retaining independent sources."""
import numpy as np
from PIL import Image

import normalmap
from .plan import CHANNELS
from .parts import _read


def _linear(color):
    v = color.astype(np.float32) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def _srgb(linear):
    v = np.clip(linear, 0, 1)
    return np.rint(255 * np.where(v <= .0031308, v * 12.92, 1.055 * v**(1/2.4) - .055)).astype(np.uint8)


def _layer(row, sources, folder):
    folder.mkdir(parents=True)
    maps = {}
    for key in (*CHANNELS, "mask"):
        if key not in row:
            continue
        mode = {"albedo": "RGBA", "normal": "RGB", "orm": "RGB"}.get(key, "L")
        pixels = _read(sources[row[key]], mode)
        if key == "albedo":
            if pixels[..., 3].min() != 255:
                raise ValueError("Use opaque layer albedo and separate mask")
            pixels = pixels[..., :3]
        if key != "mask" and maps and pixels.shape[:2] != maps["albedo"].shape[:2]:
            raise ValueError(f"Register {row['id']} {key} at the albedo dimensions")
        maps[key] = pixels
        Image.fromarray(pixels).save(folder / (key + ".png"))
    return maps


def blend(step, dest, resolve):
    sources = [resolve(ref) for ref in step["sources"]]
    size = step["size"]
    axis = np.arange(size)
    total = np.zeros((size, size), dtype=np.float32)
    color = np.zeros((size, size, 3), dtype=np.float32)
    normal = np.zeros_like(color)
    orm = np.zeros_like(color)
    height = np.zeros_like(total)
    default_orm = np.array([255, round(255 * sum(step["roughness_range"]) / 2),
                            round(255 * step["metallic"])], dtype=np.float32)
    layers = []
    mask_size = None
    for row in step["layers"]:
        name = row["id"]
        folder = "layers/" + name
        maps = _layer(row, sources, dest / folder)
        mask = Image.fromarray(maps["mask"])
        if mask_size and mask.size != mask_size:
            raise ValueError("Layer masks must have matching dimensions")
        mask_size = mask.size
        weight = np.asarray(mask.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
        h, w = maps["albedo"].shape[:2]
        if step["tileable"] and (size % w or size % h):
            raise ValueError("Use whole repeats or tileable=false for cropped layer maps")
        index = np.ix_(axis % h, axis % w)
        total += weight
        height += weight * (maps["height"][index] if "height" in maps else 128)
        weight = weight[..., None]
        color += weight * _linear(maps["albedo"][index])
        if "normal" in maps:
            normal += weight * (maps["normal"][index].astype(np.float32) / 127.5 - 1)
        else:
            normal[..., 2] += weight[..., 0]
        orm += weight * (maps["orm"][index] if "orm" in maps else default_orm)
        layers.append(dict(id=name, size=[w, h], mask_size=list(mask_size), repeats=[size / w, size / h],
                           physical_size_m=[w / step["texels_per_meter"], h / step["texels_per_meter"]],
                           files={key: f"{folder}/{key}.png" for key in maps}))

    if np.any(total == 0):
        raise ValueError("Layer masks leave uncovered texels")
    length = np.linalg.norm(normal, axis=-1, keepdims=True)
    if np.any(length < 1e-6):
        raise ValueError("Layer normals cancel")
    return dict(albedo=_srgb(color / total[..., None]),
                normal=normalmap.encode_normals(normal / length),
                height=np.rint(height / total).astype(np.uint8),
                orm=np.rint(orm / total[..., None]).astype(np.uint8)), layers
