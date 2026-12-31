"""Build 48 projected shadow keys from the original generated layer_real assets."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layerset
from visibility import ALPHA_SHARE, CONTRAST_LIMIT, MIN_VISIBLE, TEXTURE_FLOOR, keys

SIZE = (512, 512)
PLAN = (
    ("ground", "hard", "neutral", .64),
    ("wall", "soft", "tinted", .42),
    ("ground", "soft", "tinted", .11),
    ("wall", "hard", "neutral", .60),
    ("ground", "soft", "neutral", .40),
    ("wall", "soft", "tinted", .14),
)


def place(layer, target, base, width, height):
    alpha = layer.alpha >= 8
    ys, xs = np.nonzero(alpha)
    crop = layer.rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    scale = min(width / crop.shape[1], height / crop.shape[0])
    w, h = round(scale * crop.shape[1]), round(scale * crop.shape[0])
    resized = np.asarray(Image.fromarray(crop, "RGBA").resize((w, h), Image.Resampling.LANCZOS))
    canvas = np.zeros((SIZE[1], SIZE[0], 4), dtype=np.uint8)
    x = target - w // 2
    canvas[base - h + 1:base + 1, x:x + w] = resized
    return canvas


def wall_plate(background, variant):
    """A painted wall and floor using colour and fine texture from the original plate."""
    h, w = background.shape[:2]
    patches = [background[y:y + 96, x:x + 96, :3].astype(np.float32)
               for y in (32, 96, 156) for x in (24, 96, 168, 240, 312, 384)]
    crop = sorted(patches, key=lambda p: np.std(p.mean(axis=2)))[variant]
    detail = np.clip(crop - ndimage.gaussian_filter(crop, (2, 2, 0)), -5, 5)
    texture = np.pad(detail * .38, ((0, h - 96), (0, w - 96), (0, 0)), mode="reflect")
    tint = .38 * np.median(crop, axis=(0, 1)) + .62 * np.array([177, 167, 148])
    plate = np.empty_like(background)
    falloff = np.linspace(1.04, .93, h, dtype=np.float32)[:, None, None]
    rgb = (tint + texture) * falloff
    rgb[419:] *= np.array([.81, .83, .89])
    rgb[414:419] *= .79
    rgb[412:414] *= 1.08
    plate[..., :3] = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    plate[..., 3] = 255
    return plate


def project(rgba, base, direction, receiver, softness, depth):
    """Project the upright cutout down the same light axis used by both casters."""
    h, w = rgba.shape[:2]
    y, x = np.ogrid[:h, :w]
    alpha = rgba[..., 3].astype(np.float32) / 255
    if receiver == "ground":
        height = (base - y) / .25
        src_y = np.broadcast_to(base - height, (h, w))
        src_x = x - height * direction * .53
    else:
        src_y = np.broadcast_to(y - 12 * depth, (h, w))
        src_x = np.broadcast_to(x - 53 * depth * direction, (h, w))
    cast = ndimage.map_coordinates(alpha, [src_y, src_x], order=1, mode="constant", cval=0)
    if softness == "soft":
        penumbra = ndimage.gaussian_filter(cast, (2.5, 3.6))
        if receiver == "ground":
            spread = np.clip((base - y) / 62, .12, 1)
            cast = ndimage.gaussian_filter(cast, .85) * (1 - spread) + penumbra * spread
        else:
            cast = penumbra
    else:
        cast = ndimage.gaussian_filter(cast, .48)
    if receiver == "wall":
        cast[414:] = 0
    # Feet and the object's visible base seed the contact component. Horizontal
    # blur bridges only adjacent support runs, preserving separated feet.
    base_band = np.max(alpha[base - 5:base + 1], axis=0)
    footprint = ndimage.gaussian_filter1d(base_band, 4)
    contact = .72 * footprint * np.exp(-.5 * ((y - base) / 4.2) ** 2)
    return np.maximum(cast, contact)


def build(source_root, dest):
    manifest = json.loads((source_root / "manifest.json").read_text())
    groups = {}
    for row in manifest["cases"]:
        groups.setdefault(row["style"], []).append(row)
    if len(groups) != 8 or any(len(rows) != 2 for rows in groups.values()):
        raise ValueError("expected two original layer_real scenes for each of eight styles")
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for style_index, (style, sources) in enumerate(sorted(groups.items())):
        for variant in range(len(PLAN)):
            receiver, softness, tone, strength = PLAN[(variant + 3 * (style_index % 2)) % len(PLAN)]
            # Each partition has a separate original source within all eight styles.
            split = "development" if variant < 3 else "holdout"
            origin = sorted(sources, key=lambda row: row["id"])[variant // 3]
            original = layerset.load(source_root / origin["files"]["layerset"])
            bg = original.get("background").rgba.copy()
            figure = next(l for l in original.layers if l.role == "figure")
            prop = next(l for l in original.layers if l.role == "element")
            seed = 782200 + style_index * len(PLAN) + variant
            rng = np.random.default_rng(seed)
            direction = 1 if (variant + style_index) % 2 == 0 else -1
            if receiver == "wall":
                bg = wall_plate(bg, (variant + style_index) % 5)
            # Keep both projected silhouettes within the canvas as far as possible.
            wall = receiver == "wall"
            center = (162 if direction > 0 else 350) if wall else (185 if direction > 0 else 291)
            other = (354 if direction > 0 else 158) if wall else (294 if direction > 0 else 177)
            base = 428 + int(rng.integers(-6, 7))
            prop_base = (441 if wall else 454) + int(rng.integers(-6, 7))
            casters = ((figure, place(figure, center, base, 172, 282), base, 1.0),
                       (prop, place(prop, other, prop_base, 108, 142), prop_base, .78))
            tint = [91, 110, 160] if tone == "tinted" else [71] * 3
            new = layerset.LayerSet(*SIZE)
            new.add("background", bg, role="background")
            for caster, image, foot, depth in casters:
                alpha = project(image, foot, direction, receiver, softness, depth)
                rgba = np.empty_like(image)
                rgba[..., :3] = tint
                rgba[..., 3] = np.rint(alpha * strength * 255).astype(np.uint8)
                new.add(f"cast_{caster.name}", rgba, role="shadow", blend="multiply", source={
                    "caster": caster.name, "receiver": receiver, "contact": True, "tone": tone,
                })
            for caster, image, _, _ in casters:
                new.add(caster.name, image, role=caster.role, source=caster.source)
            cid = f"shadow_real_{style}_{variant + 1}"
            rel = Path("cases") / cid
            folder = dest / rel
            new.save(folder, composite=False, masks=False)
            source = new.composite()
            Image.fromarray(source, "RGBA").save(folder / "source.png")
            measurements, masks = keys(new, source)
            clear = new.copy()
            clear.layers = [l for l in clear.layers if l.role != "shadow"]
            Image.fromarray(clear.composite(), "RGBA").save(folder / "clean.png")
            Image.fromarray(np.logical_or.reduce(masks).astype(np.uint8) * 255).save(folder / "union.png")
            rows.append({
                "id": cid, "style": style, "partition": split, "seed": seed, "subject": "scene",
                "image": str(rel / "source.png"),
                "files": {"layerset": str(rel / "layerset.json"), "clean": str(rel / "clean.png"),
                          "union": str(rel / "union.png")},
                "source": {"kind": "composite", "case": origin["id"], "inputs": origin["source"]["inputs"],
                           "wall": "painted receiver from source colour and texture" if wall else "original scene"},
                "licence": origin["licence"], "shadows": measurements,
                "vars": {"receiver": receiver, "edge": softness, "tone": tone, "strength": strength,
                         "light_direction": [direction, -1 if receiver == "ground" else 1]},
            })
    path = dest / "manifest.json"
    path.write_text(json.dumps({"schema": "artpipe.block_cases/1", "set": "layer_shadow_real",
                                "blocks": ["layershadow"], "visibility": {
                                    "contrast_q75_min": CONTRAST_LIMIT, "minimum_pixels": MIN_VISIBLE,
                                    "luma_texture_floor": TEXTURE_FLOOR, "peak_alpha_share": ALPHA_SHARE,
                                }, "cases": rows}, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(build(args.source, args.destination))
