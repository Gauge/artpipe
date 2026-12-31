"""Materialize four deterministic, model-free video fill controls and their clean plates.

Run with the project's media Python. The default writes under the checkout's ignored
data/artpipe/tmp directory. No model, broker, or media service is used.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT / "data/artpipe/tmp/videofill-live"
WIDTH, HEIGHT = 832, 480
W, H = 1120, 660
N = 49
CASES = (
    ("leaf", "Continuous warm sandstone with the same subtle surface grain and soft overhead light.", True,
     ["object", "stem", "shadow"], 8),
    ("truck", "Continue the grey concrete, its fine speckles and its straight pavement joint through the given area.", True,
     ["object", "shadow"], 14),
    ("hoop", "Continue the pale brown ceramic tiles and their narrow grout lines across the masked area.", True,
     ["object", "shadow"], 12),
    ("pouch", "A small folded charcoal velvet pouch with a softly lit curved outline and a fabric shadow lies on the red cloth.", False,
     ["object", "shadow"], 16),
)
y, x = np.indices((H, W), dtype=np.float32)


def background(name, rng):
    coarse = cv2.resize(rng.uniform(-12, 12, (32, 54)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    noise = rng.normal(0, 1.2, (H, W)).astype(np.float32)
    light = 17 * np.exp(-((x - 420) / 640) ** 2 - ((y - 210) / 450) ** 2)
    if name == "leaf":
        base = np.array([190, 156, 122]) + (coarse + light + noise + 2 * np.sin(y / 11 + x / 74))[..., None]
    elif name == "truck":
        specks = np.zeros((H, W), np.float32)
        for _ in range(1700):
            cv2.circle(specks, (int(rng.integers(W)), int(rng.integers(H))), int(rng.integers(1, 3)),
                       float(rng.uniform(-25, 10)), -1)
        joint = 26 * np.exp(-((y - 490 + x / 5.6) / 1.8) ** 2)
        base = np.array([145, 146, 139]) + (coarse + light + noise + specks - joint)[..., None]
    elif name == "hoop":
        grout = (np.min([y % 118, 118 - y % 118], axis=0) < 2) | (np.min([x % 154, 154 - x % 154], axis=0) < 2)
        tile = ((x // 154 + y // 118) % 3 - 1) * 6
        base = np.array([184, 142, 103]) + (coarse + light + noise + tile - 38 * grout)[..., None]
    else:
        weave = 3 * np.cos(x * 2.8) * np.cos(y * 2.7)
        folds = 17 * np.cos((x + .48 * y) / 81) + 9 * np.cos((x - .65 * y) / 121)
        base = np.array([150, 63, 59]) + (weave + folds + coarse + light + noise)[..., None]
    return np.clip(base, 0, 255).astype(np.uint8)


def subject(name, t):
    image = Image.new("RGB", (W, H))
    matte = Image.new("L", (W, H))
    stem = Image.new("L", (W, H))
    paint, mask = ImageDraw.Draw(image), ImageDraw.Draw(matte)
    if name == "leaf":
        cx, cy = int(350 + 430 * t), int(340 + 8 * np.sin(2 * np.pi * t))
        shape = [(cx - 53, cy + 10), (cx - 42, cy - 13), (cx - 22, cy - 31), (cx + 8, cy - 30),
                 (cx + 37, cy - 24), (cx + 61, cy - 38), (cx + 49, cy - 3), (cx + 31, cy + 19),
                 (cx + 5, cy + 31), (cx - 23, cy + 27)]
        paint.polygon(shape, (67, 113, 43))
        mask.polygon(shape, 255)
        paint.line([(cx - 50, cy + 9), (cx - 10, cy + 4), (cx + 31, cy - 11), (cx + 56, cy - 34)],
                   fill=(168, 168, 84), width=3)
        for offset in (-26, -9, 8, 25):
            paint.line([(cx + offset, cy + 4), (cx + offset + 4, cy - 15)],
                       fill=(117, 146, 60), width=2)
        stemline = [(cx - 52, cy + 10), (cx - 83, cy + 21), (cx - 113, cy + 20)]
        paint.line(stemline, fill=(100, 105, 46), width=4)
        ImageDraw.Draw(stem).line(stemline, fill=255, width=4)
        shadow = (7, 11, 5.0, .37)
    elif name == "truck":
        cx, cy = int(440 + 262 * t), 325
        body = [(cx - 98, cy - 55), (cx + 22, cy - 55), (cx + 65, cy - 21), (cx + 90, cy - 18),
                (cx + 96, cy + 31), (cx - 99, cy + 34)]
        paint.polygon(body, (38, 92, 157))
        mask.polygon(body, 255)
        paint.rectangle((cx - 94, cy - 47, cx - 14, cy + 12), fill=(64, 131, 190))
        paint.polygon([(cx + 10, cy - 46), (cx + 25, cy - 45), (cx + 61, cy - 16), (cx + 10, cy - 16)],
                      fill=(151, 189, 210))
        for offset in (-62, 56):
            wheel = (cx + offset - 23, cy + 9, cx + offset + 23, cy + 55)
            paint.ellipse(wheel, fill=(27, 29, 32), outline=(7, 12, 15), width=2)
            mask.ellipse(wheel, fill=255)
            paint.ellipse((cx + offset - 9, cy + 23, cx + offset + 9, cy + 41), fill=(117, 124, 130))
        shadow = (48, 31, 2.0, .60)
    elif name == "hoop":
        cx, cy = int(555 + 20 * np.sin(2 * np.pi * t)), int(314 + 16 * t)
        outer = (cx - 105, cy - 66, cx + 105, cy + 66)
        inner = (cx - 76, cy - 44, cx + 76, cy + 44)
        mask.ellipse(outer, fill=255)
        mask.ellipse(inner, fill=0)
        paint.ellipse(outer, fill=(170, 91, 53), outline=(87, 43, 26), width=4)
        paint.arc((cx - 98, cy - 59, cx + 98, cy + 59), 190, 341, fill=(232, 159, 102), width=8)
        paint.ellipse(inner, fill=(72, 40, 31))
        shadow = (19, 23, 11.0, .46)
    else:
        cx, cy = int(556 + 38 * t), 327
        shape = [(cx - 88, cy + 32), (cx - 78, cy - 15), (cx - 56, cy - 31), (cx - 48, cy - 63),
                 (cx + 14, cy - 68), (cx + 30, cy - 38), (cx + 64, cy - 12), (cx + 89, cy + 40),
                 (cx + 44, cy + 57), (cx - 29, cy + 53)]
        mask.polygon(shape, 255)
        paint.polygon(shape, (221, 211, 195))
        for offset in (-36, -10, 12, 34):
            paint.line([(cx + offset // 2, cy - 39), (cx + offset, cy + 19)],
                       fill=(191, 183, 167), width=3)
        shadow = (13, 28, 12.0, .42)
    return np.array(image), np.array(matte), np.array(stem), shadow


def transform(name, t):
    angle = -3 + 6 * t if name == "pouch" else 0
    scale = .96 + .18 * t if name == "hoop" else 1
    matrix = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
    shift = -85 + 170 * t if name == "truck" else 22 * np.sin(np.pi * t) if name == "hoop" else 25 * t
    matrix[:, 2] -= ((W - WIDTH) / 2 + (0 if name == "leaf" else shift), (H - HEIGHT) / 2)
    return matrix


def make(root, name, prompt, reuse, parts, grow, seed):
    clip = root / name
    for sub in ("frames", "truth", "masks"):
        (clip / sub).mkdir(parents=True)
    ground = background(name, np.random.default_rng(seed))
    rows = []
    for i in range(N):
        t = i / (N - 1)
        object_rgb, body, stem, (dx, dy, blur, strength) = subject(name, t)
        object_mask = np.maximum(body, stem)
        offset = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        shadow = cv2.warpAffine(object_mask, offset, (W, H))
        shadow = cv2.GaussianBlur(shadow, (0, 0), blur)
        darkened = np.round(ground * (1 - shadow.astype(np.float32)[..., None] * (strength / 255))).astype(np.uint8)
        source = np.where(object_mask[..., None] > 0, object_rgb, darkened)
        matrix = transform(name, t)
        for sub, array in (("frames", source), ("truth", ground)):
            pixels = cv2.warpAffine(array, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
            Image.fromarray(pixels).convert("RGBA").save(clip / sub / f"{i:04}.png", compress_level=2)
        row = {}
        for key, alpha in (("object", body), ("stem", stem), ("shadow", (shadow > 3).astype(np.uint8) * 255)):
            if key not in parts:
                continue
            pixels = cv2.warpAffine(alpha, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST)
            rel = f"masks/{key}-{i:04}.png"
            Image.fromarray(pixels).save(clip / rel, compress_level=2)
            row[key] = {"mask": rel}
        rows.append(row)
    (clip / "frames.json").write_text(json.dumps({
        "schema":"artpipe.frames.v1", "count": N, "fps": 16, "size":[WIDTH, HEIGHT],
        "anchor":[WIDTH // 2, HEIGHT // 2], "anchor_mode":"fixed", "loop":False, "blend":"normal",
    }))
    (clip / "tracks.json").write_text(json.dumps({"size": [WIDTH, HEIGHT], "frames": rows}))
    folder = clip.relative_to(PROJECT).as_posix()
    (clip / "job.json").write_text(json.dumps({"steps": [{
        "id":"fill", "kind":"videofill", "input":f"{folder}/frames.json", "mask_input":f"{folder}/tracks.json",
        "parts":parts, "grow":grow, "prompt":prompt, "reuse_background":reuse, "work_side":832,
        "steps":20, "retries":1, "seed":seed,
    }]}, indent=2))
    print(name, "49 source frames and tracked parts", ", ".join(parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--case", choices=[case[0] for case in CASES], action="append")
    args = parser.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(PROJECT):
        parser.error("--output must be inside the Artpipe checkout so its jobs can refer to the fixture inputs.")
    cv2.setNumThreads(2)
    for seed, case in enumerate(CASES, 41):
        if args.case is None or case[0] in args.case:
            make(root, *case, seed)


if __name__ == "__main__":
    main()
