"""Trim bands against alpha and bake matching cylindrical billboard views."""
import io
import json
import math

import numpy as np
from PIL import Image, ImageOps

import depth_map
import asset25d
import glbcheck
import impostor
import shadowproxy
import spatial
from .lod import sample


def geometry(alpha, step):
    """Bounds at each ring cover both adjacent bands, including isolated tips."""
    h, w = alpha.shape
    segments = min(step["segments"], h)
    rows = np.linspace(0, h, segments+1, dtype=int)
    pos, normals, uv, faces, weights = [], [], [], [], []
    height, bend = step["height"], step["bend"]
    for plane in range(step["planes"]):
        theta = math.pi * plane / step["planes"]
        across = np.array([math.cos(theta), 0, math.sin(theta)])
        front = np.array([-across[2], 0, across[0]])
        for i, row in enumerate(rows):
            v = row/h
            band = alpha[rows[max(0, i-1)]:rows[min(segments, i+1)]]
            xs = np.flatnonzero(band.any(axis=0))
            left, right = (int(xs[0]), int(xs[-1])+1) if step["trim"] and xs.size else (0, w)
            first = len(pos)
            for x in (left, (left+right)/2, right):
                u = x/w
                pos.append(across * ((x-w/2)*height/h) + [0, (1-v)*height, 0])
                normal = front + bend * (across*(2*u-1) + [0, 1-v, 0])
                normals.append(normal / np.linalg.norm(normal))
                uv.append((u, v))
                weights.append((1-v)**step["wind_power"])
            if i:
                for a in (first, first+1):
                    faces.extend([(a, a+1, a-2), (a, a-2, a-3)])
    return pos, normals, uv, faces, weights


def _write(path, geometry, texture, cutoff):
    material = {"doubleSided": True, "alphaMode": "MASK", "alphaCutoff": cutoff,
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}}
    shadowproxy._pack_mesh_glb(path, *geometry, name=path.stem, material=material,
                               images_png=[("albedo", texture)])


def wind(path, weights):
    """Keep the glTF base colour multiplier neutral and carry wind on the second set."""
    doc, data, _ = glbcheck._parse_glb_container(path)
    binary = bytearray(data)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    for index, values in enumerate((np.ones(len(weights)), np.array(weights))):
        rgba = np.full((len(weights), 4), 255, dtype=np.uint8)
        rgba[:, :3] = np.rint(values[:, None]*255)
        attrs[f"COLOR_{index}"] = len(doc["accessors"])
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]), "componentType": 5121,
                                 "count": len(weights), "type": "VEC4", "normalized": True})
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": rgba.nbytes,
                                   "target": 34962})
        binary.extend(rgba.tobytes())
    shadowproxy._write_glb(path, doc, binary)


# The eight neighbours in a circle. Even places are the corners.
AROUND = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))


def _needed(kept):
    """Would a pixel's neighbours fall apart without it, or is it the end of a line?"""
    if sum(kept) <= 1:
        return any(kept)                                      # a faint pixel on its own is a loose dot
    # Count the runs around the circle. Two edge neighbours touch each other even when the corner between them is empty.
    parts = sum(kept[i] and not kept[i-1] for i in range(8))
    parts -= sum(kept[i-1] and kept[(i+1) % 8] and not kept[i] for i in range(0, 8, 2))
    return parts > 1


def keep_thin(alpha, cutoff):
    """Decide which pixels of a small view stay. A blade thinner than a pixel covers less than the cutoff everywhere,
    so a plain cut takes its tip or leaves loose dots. Take pixels away from the faintest up, but never one that
    connects two parts or ends a line. Straight alpha 0..255 in, the same out with a clear yes or no for the cutoff."""
    limit = max(1, math.ceil(cutoff*255))
    kept = np.pad(alpha > 0, 1)
    ys, xs = np.nonzero((alpha > 0) & (alpha < limit))
    for i in np.argsort(alpha[ys, xs], kind="stable"):
        y, x = ys[i]+1, xs[i]+1
        faint = alpha[y-1, x-1] < limit*.1                    # a tip may lose its last trace
        ring = [bool(kept[y+dy, x+dx]) for dy, dx in AROUND]
        if not _needed(ring) or faint and sum(ring) <= 1:
            kept[y, x] = False
    kept = kept[1:-1, 1:-1]
    return np.where(kept, np.maximum(alpha, limit), np.minimum(alpha, limit-1)).astype(np.uint8)


def distant(dest, step, source):
    size, views = step["size"], step["views"]
    args = dict(mode="cylindrical", grid=views, size=size, padding=1, passes=["albedo"],
                seed=step["seed"], samples=step["samples"])
    meta_path = impostor.bake(args, dest, source)
    meta = json.loads(meta_path.read_text())
    # Older impostor versions generate engine examples unconditionally. Keep only portable files.
    for name in getattr(impostor, "SHADERS", {}).values():
        (dest / name).unlink(missing_ok=True)
    meta.pop("shaders", None)
    spatial.write_json(meta_path, meta)
    with Image.open(dest / "albedo.png") as raw:
        atlas = np.array(raw.convert("RGBA"))
    for left in range(0, views*size, size):
        cell = atlas[:, left:left+size, 3]
        cell[:] = keep_thin(cell, step["cutoff"])
    Image.fromarray(atlas).save(dest / "albedo.png")
    center = meta["bounding_sphere"]["center"]
    x, y, z = center
    radius = meta["bounding_sphere"]["radius"]
    # The capture spans the sphere across the inner tile, with a one-pixel gutter.
    quad = [(x-radius, y-radius, z), (x+radius, y-radius, z),
            (x+radius, y+radius, z), (x-radius, y+radius, z)]
    a, b = 1/size, 1-1/size
    uv = [(a/views, b), (b/views, b), (b/views, a), (a/views, a)]
    _write(dest / "distant.glb", (quad, [(0, 0, 1)]*4, uv, [(0, 1, 2), (0, 2, 3)]),
           (dest / "albedo.png").read_bytes(), step["cutoff"])
    lod = dict(near="foliage.glb", far="distant.glb", atlas="impostor.json",
               center=center, views=views, transition=step["transition"],
               wind="COLOR_1.r normalized root to tip", billboard="yaw about center, +Y up",
               far_weight="clamp((distance(eye,center)-begin)/(end-begin),0,1)",
               uv_offset="round(yaw*views/(2*pi)) modulo views, divided by views")
    start, end = step["transition"]
    lod["samples"] = [dict(distance=d, **sample(lod, (x, y, z+d))) for d in (start, (start+end)/2, end)]
    spatial.write_json(dest / "lod.json", lod)


def run(step, dest, resolve, render):
    with Image.open(resolve(step["input"])) as raw:
        rgba = depth_map.eight_bit(ImageOps.exif_transpose(raw)).convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    mask = (alpha > 0) & (alpha >= step["cutoff"]*255)
    if not mask.any():
        raise ValueError("No visible foliage above cutoff")
    if step["trim"]:
        box = Image.fromarray(mask).getbbox()
        rgba = rgba.crop(box)
        mask = mask[box[1]:box[3], box[0]:box[2]]
    texture = io.BytesIO()
    rgba.save(texture, format="PNG")
    path = dest / "foliage.glb"
    *mesh, weights = geometry(mask, step)
    _write(path, mesh, texture.getvalue(), step["cutoff"])
    wind(path, weights)
    distant(dest, step, path)
    return path


def asset(step, path, provenance):
    meta = json.loads((path.parent / "impostor.json").read_text())
    size = step["size"]
    directions = [{"id": str(i), "vector": row["direction"]} for i, row in enumerate(meta["frames"])]
    frames = [{"page": 0, "rect": [i*size+1, 1, size-2, size-2]} for i in range(step["views"])]
    return {"schema": asset25d.VERSION, "pages": [{"image": "albedo.png", "size": meta["atlas_size"],
            "alpha": "straight", "role": "albedo", "maps": {}}], "billboard": "vertical",
            "frames": frames, "directions": directions, "clips": [], "pivot": None,
            "pixels_per_unit": (size-2)/(2*meta["bounding_sphere"]["radius"]),
            "attachments": {"near": path.name, "far": "distant.glb", "lod": "lod.json",
                            "impostor": "impostor.json"}, "provenance": provenance}
