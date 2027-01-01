"""Complete a plausibly turned object from one calibrated orthographic cutout."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
from scipy import ndimage
import trimesh


def turn_layers(mask, scale, pitch):
    """Intersect an upright rotational silhouette and return the first and last ray hits."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    centre = (xs.min() + xs.max() + 1) / 2
    extent = (max(np.ptp(ys), np.ptp(xs)) + 1) / scale
    sine, cosine = np.sin(np.deg2rad(pitch)), np.cos(np.deg2rad(pitch))
    centre_y = (h / 2 - (ys.min() + ys.max() + 1) / 2) / (scale * cosine)
    height, radius = np.meshgrid(centre_y + np.linspace(-.9, .9, 280) * extent,
                                 np.linspace(0, .72, 160) * extent, indexing="ij")
    solid = np.ones_like(radius, dtype=bool)
    silhouette = ndimage.binary_dilation(ndimage.binary_fill_holes(mask))
    for spin in np.linspace(0, 2 * np.pi, 48, endpoint=False):
        x = np.floor(centre + scale * radius * np.cos(spin)).astype(int)
        y = np.floor(h / 2 - scale * (cosine * height - sine * radius * np.sin(spin))).astype(int)
        solid &= (x >= 0) & (x < w) & (y >= 0) & (y < h) & silhouette[y.clip(0, h - 1), x.clip(0, w - 1)]
    profile = np.where(solid, radius, 0).max(axis=1)
    wx = (xs + .5 - centre) / scale
    wy = (h / 2 - ys - .5) / scale
    first = np.full(len(xs), -np.inf)
    last = np.full(len(xs), np.inf)
    for z in sine * centre_y + np.linspace(-.8, .8, 260) * extent:
        yr = cosine * wy + sine * z
        zr = cosine * z - sine * wy
        r = np.interp(yr, height[:, 0], profile, left=0., right=0.)
        inside = wx**2 + zr**2 <= r**2
        first[inside] = z
        last = np.where(inside, np.minimum(last, z), last)
    # Where the rotation and the measured outline disagree, keep the source
    # pixels on a thin support rather than erasing them or reporting a match.
    mid = np.broadcast_to(np.tan(np.deg2rad(pitch)) * (h / 2 - np.arange(h) - .5)[:, None] / scale, mask.shape)
    near, far = mid + .012 * extent, mid - .012 * extent
    supported = np.isfinite(first) & np.isfinite(last)
    near[ys[supported], xs[supported]] = first[supported] + .002 * extent
    far[ys[supported], xs[supported]] = last[supported] - .002 * extent
    return near, far, float(supported.mean())


def shell(mask, near, far, scale, pitch):
    """Make a triangle for each half of each input pixel and connect the two layers."""
    h, w = mask.shape
    row, col = np.nonzero(mask)
    tl = row * (w + 1) + col
    tr, bl = tl + 1, tl + w + 1
    br = bl + 1
    corners = np.stack([tl, tr, bl, br], axis=1).ravel()
    yy, xx = np.indices((h + 1, w + 1))
    n = yy.size
    count = np.bincount(corners, minlength=n)
    x, y = (xx.ravel() - w / 2) / scale, (h / 2 - yy.ravel()) / scale
    sine, cosine = np.sin(np.deg2rad(pitch)), np.cos(np.deg2rad(pitch))
    layers = []
    for depths in (near, far):
        total = np.bincount(corners, weights=np.repeat(depths[mask], 4), minlength=n)
        z = np.divide(total, count, out=np.zeros_like(total), where=count != 0)
        layers.append(np.column_stack([x, cosine * y + sine * z, cosine * z - sine * y]))
    cap = np.concatenate([np.column_stack([tl, bl, tr]), np.column_stack([tr, bl, br])])
    padded = np.pad(mask, 1)
    sides = []
    for dy, dx, a, b in [(-1, 0, tr, tl), (1, 0, bl, br), (0, -1, tl, bl), (0, 1, br, tr)]:
        edge = ~padded[row + 1 + dy, col + 1 + dx]
        a, b = a[edge], b[edge]
        sides.extend((np.column_stack([a, b, b + n]), np.column_stack([a, b + n, a + n])))
    faces = np.concatenate([cap, cap[:, ::-1] + n, *sides])
    labels = np.repeat([0, 1, 2], [len(cap), len(cap), len(faces) - 2 * len(cap)])
    used, inverse = np.unique(faces, return_inverse=True)
    uv = np.column_stack([xx.ravel() / w, 1 - yy.ravel() / h])[used % n]
    return np.vstack(layers)[used], inverse.reshape(faces.shape), labels, uv


def broad_tone(rgb, mask):
    """Carry the band's dominant colour around the object without copying singular marks."""
    nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    continued = rgb[tuple(nearest)]
    row_colour = np.full((len(mask), 3), np.median(rgb[mask], axis=0))
    for y in np.flatnonzero(mask.any(axis=1)):
        row_colour[y] = np.median(rgb[y, mask[y]], axis=0)
    tone = ndimage.gaussian_filter1d(row_colour, 3.5, axis=0)[:, None]
    return np.clip(tone + .35 * np.clip(continued - tone, -16, 16), 0, 255).astype(np.uint8)


def complete(picture, out, pitch, extent_mm=1000.):
    out = Path(out)
    if out.suffix.lower() != ".glb" or out.resolve() == Path(picture).resolve():
        raise ValueError("Give a separate GLB output path")
    if not np.isfinite([pitch, extent_mm]).all() or not 0 <= pitch <= 45 or extent_mm <= 0:
        raise ValueError("Give an orthographic pitch from 0 to 45 degrees and a positive extent in mm")
    with Image.open(picture) as image:
        rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[..., 3]
    if ((alpha != 0) & (alpha != 255)).any():
        raise ValueError("Give a cutout with binary alpha to preserve its outline exactly")
    mask = alpha == 255
    if not mask.any() or mask.all() or max(mask.shape) > 512 or min(mask.shape) < 16:
        raise ValueError("Give a cutout with foreground and background, between 16 and 512 pixels per side")
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise ValueError("The cutout reaches the image border; give the uncropped silhouette")
    span = np.ptp(np.argwhere(mask), axis=0).max() + 1
    scale = float(span / (extent_mm / 1000))
    near, far, coverage = turn_layers(mask, scale, pitch)
    _, xs = np.nonzero(mask)
    crop = mask[:, xs.min():xs.max() + 1]
    symmetry = np.count_nonzero(crop & crop[:, ::-1]) / np.count_nonzero(crop | crop[:, ::-1])
    vertices, faces, labels, uv = shell(mask, near, far, scale, pitch)
    scene = trimesh.Scene()
    for name, pick, rgb in [
        ("observed", labels == 0, rgba[..., :3]),
        ("inferred", labels != 0, broad_tone(rgba[..., :3], mask)),
    ]:
        used, indices = np.unique(faces[pick], return_inverse=True)
        material = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=Image.fromarray(rgb))
        visual = trimesh.visual.TextureVisuals(uv=uv[used], material=material)
        scene.add_geometry(trimesh.Trimesh(vertices=vertices[used], faces=indices.reshape(-1, 3),
                                          visual=visual, process=False), geom_name=name, node_name=name)

    def unlit(tree):
        tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
        for material in tree["materials"]:
            material.setdefault("extensions", {})["KHR_materials_unlit"] = {}

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as file:
        file.write(trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=unlit))
    return {"ok": True, "model": str(out), "camera": {"pitch_deg": pitch, "pixels_per_metre": scale,
                                                     "canvas": list(mask.shape[::-1])},
            "rotation_support_pct": round(100 * coverage, 2),
            "mirror_iou_pct": round(100 * symmetry, 2),
            "review": {
                "weak_turn_evidence": bool(min(coverage, symmetry) < .90),
                "limits": "The matching view preserves the input pixels. The back and depth are inferred.",
            }}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cutout", type=Path)
    parser.add_argument("--pitch", type=float, required=True, help="Known orthographic elevation in degrees")
    parser.add_argument("--extent-mm", type=float, default=1000., help="Longest projected extent in mm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(complete(args.cutout, args.out, args.pitch, args.extent_mm)))
    except (ValueError, OSError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
