"""Corruption bench for fast diagnostics (docs/dev/map/vision-review.md).

    python eval/artpipe/fastdiag/fastdiag_bench.py jobs [--out DIR]          # ./art jobs: clean and misconfigured renders
    python eval/artpipe/fastdiag/fastdiag_bench.py collect MANIFEST ...      # copy finished renders into the labelled set
    python eval/artpipe/fastdiag/fastdiag_bench.py synth                     # synthetic corruptions of clean images (CPU)
    python eval/artpipe/fastdiag/fastdiag_bench.py score [-j 8] [--write-ranges]   # measure, fit ranges, report

The set lives in the runtime home under data/artpipe/validation/fastdiag/ (images stay local; the manifest
records each case's label, source and licence). The label is the known cause. Clean images are the shared
validation sets every block bench uses plus default-setting renders made beside the misconfigured ones.
The report goes to output/review/fastdiag_bench/. Every command prints one JSON object.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

SCHEMA = "artpipe.fastdiag_cases/1"
PROJECT = "project (derived by eval/artpipe/fastdiag/fastdiag_bench.py)"
KLEIN = "Generated with FLUX.2 klein 4B (apache-2.0 weights; outputs usable commercially)"
SDXL = "Generated with SDXL base 1.0 (CreativeML Open RAIL++-M; outputs usable)"
CLEAN_SETS = ("chars", "objects", "scenes", "textures", "pixelchars")
DENOISE_BANDS = (0.2, 0.35, 0.45, 0.6, 0.75)

STYLE_TEXT = json.loads((ROOT / "eval/artpipe/blocks/corpus/recipe.json").read_text())["styles"]
SUBJECTS = {
    "character": ("{s}, full body, standing, front view, whole figure in view, plain light grey background, {style}",
                  [832, 1216], ["a gardener in overalls holding a watering can", "a knight in plain steel armour",
                                "a baker in an apron holding a loaf", "a sailor in a striped shirt and cap"]),
    "object": ("{s}, single object, centred, whole object in view, isolated on a plain light grey background, {style}",
               [1024, 1024], ["a wooden treasure chest with iron bands", "a ceramic teapot with a curved spout"]),
    "scene": ("{s}, wide establishing view, {style}", [1536, 864],
              ["a mountain lake with a small cabin", "a desert canyon road at noon"]),
}

# label -> groups expected to report it (any metric of the group outside its range, or a matching fact).
EXPECT = {
    "clean": [],
    "steps_low": ["noise", "sharpness", "catastrophic"],
    "cfg_high": ["guidance", "tone"],
    "cfg_low": ["guidance", "tone", "noise"],
    "off_bucket": ["resolution"],
    "denoise_low": ["input"],
    "denoise_high": ["input"],
    "denoise_mid": [],
    "tile_seams": ["catastrophic"],
    "noise": ["noise"],
    "banding": ["tone", "guidance"],
    "jpeg": ["tone", "file"],
    "blank": ["catastrophic"],
    "black": ["catastrophic"],
    "magenta": ["catastrophic"],
    "crop": ["framing"],
    "oversat": ["guidance", "tone"],
    "desat": ["guidance"],
    "blur": ["sharpness", "noise"],
    "upscaled": ["sharpness"],
    "truncated": ["file"],
    "seam_synth": ["catastrophic"],
    "seam_grid": ["catastrophic"],
    "scene_tilt": ["framing"],
    "extra_limb": ["body"],
    "extra_face": ["body"],
    "prompt_swap": ["prompt"],
    "duplicate": ["resolution"],
    "matte_halo": ["matte"],
    "matte_specks": ["matte"],
    "matte_holes": ["matte"],
    "pixel_resampled": ["style"],
    "pixel_aa": ["style"],
    "pixel_mixed_scale": ["style"],
    "stray_marks": ["style"],
    "grey_fill": ["style"],
    "stroke_wobble": ["style"],
    "clean_sheet": [],
    "sheet_baseline": ["sheet"],
    "sheet_scale": ["sheet"],
    "sheet_bleed": ["sheet"],
    "text": ["text"],
    "signature": ["text"],
    "watermark": ["text"],
}
FACTS_FOR = {"file": ("truncated", "format_unsuited", "size_mismatch", "decode_error"),
             "catastrophic": ("uniform", "black_frame", "magenta_frame", "decode_error"),
             "resolution": ("off_native_area", "off_bucket_aspect"),
             "text": ("text_present",)}


def home() -> Path:
    import paths

    return paths.runtime_home


def set_dir() -> Path:
    return home() / "data/artpipe/validation/fastdiag"


def report_dir() -> Path:
    return home() / "output/review/fastdiag_bench"


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest() -> dict:
    p = set_dir() / "manifest.json"
    if p.is_file():
        return json.loads(p.read_text())
    return {"schema": SCHEMA, "set": "fastdiag", "created_at": _now(), "builder": "eval/artpipe/fastdiag/fastdiag_bench.py",
            "cases": []}


def save_manifest(doc: dict) -> None:
    p = set_dir() / "manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    doc["cases"] = sorted({c["id"]: c for c in doc["cases"]}.values(), key=lambda c: c["id"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(p)


# ---------------------------------------------------------------- generated cases


def prompts():
    """16 prompts: each of the 8 styles with one character and one object or scene."""
    out = []
    styles = list(STYLE_TEXT)
    for k, style in enumerate(styles):
        other = "object" if k % 2 == 0 else "scene"
        for j, subject in enumerate(("character", other)):
            tmpl, size, items = SUBJECTS[subject]
            item = items[(k // (2 if subject != "character" else 1)) % len(items)]
            out.append({"pid": f"p{k:02d}{'c' if subject == 'character' else subject[0]}", "style": style,
                        "subject": subject, "size": size,
                        "prompt": tmpl.format(s=item, style=STYLE_TEXT[style])})
    return out


def variants(p):
    """(step id, label, step fields, engine note). Ordered klein, then SDXL, then SDXL repair, per prompt."""
    base = {"prompt": p["prompt"], "seed": 17}
    w, h = p["size"]
    pid = p["pid"]
    yield f"{pid}_k_clean", "clean", {**base, "kind": "image", "engine": "klein", "size": [w, h]}
    yield f"{pid}_k_steps1", "steps_low", {**base, "kind": "image", "engine": "klein", "size": [w, h], "steps": 1}
    yield f"{pid}_k_off", "off_bucket", {**base, "kind": "image", "engine": "klein", "size": [2048, 576]}
    yield f"{pid}_s_clean", "clean", {**base, "kind": "image", "engine": "sdxl", "size": [w, h]}
    yield f"{pid}_s_steps3", "steps_low", {**base, "kind": "image", "engine": "sdxl", "size": [w, h], "steps": 3}
    yield f"{pid}_s_cfg20", "cfg_high", {**base, "kind": "image", "engine": "sdxl", "size": [w, h], "cfg": 20.0}
    yield f"{pid}_s_cfg1", "cfg_low", {**base, "kind": "image", "engine": "sdxl", "size": [w, h], "cfg": 1.0}
    yield f"{pid}_s_off", "off_bucket", {**base, "kind": "image", "engine": "sdxl", "size": [1792, 576]}
    yield f"{pid}_s_small", "off_bucket", {**base, "kind": "image", "engine": "sdxl", "size": [512, 512]}
    src = f"@{pid}_k_clean"
    if p["subject"] == "object":
        # Tiled repaint at twice the size with no tile overlap: the tile boundaries are the label. Each tile is
        # its own queued prompt, so 1024 px tiles (4 per image) keep this to minutes.
        yield f"{pid}_tile", "tile_seams", {**base, "kind": "repair", "mode": "inpaint", "input": src,
                                            "mask": f"output/fastdiag_jobs/white_{w}x{h}.png", "denoise": 0.5,
                                            "tile_size": 1024, "target": [2 * w, 2 * h], "overlap": 0}
    for tag, d, label in (("lo", 0.05, "denoise_low"), ("mid", 0.45, "denoise_mid"), ("hi", 1.0, "denoise_high")):
        yield f"{pid}_i2i_{tag}", label, {**base, "kind": "repair", "mode": "img2img", "input": src, "denoise": d}


def _calibration_jobs(out, plan, args):
    cases = {row["id"]: row for row in load_manifest()["cases"]}
    paths = []
    steps = []
    for prompt in plan:
        pid = prompt["pid"]
        if case := cases.get(f"gen/{pid}_k_clean"):
            render = case["source"]
            source = f"@{Path(render['manifest']).parent.name}:{render['step']}/primary"
        else:
            source_id = f"b12_{pid}_source"
            source = f"@{source_id}"
            steps.append({"id": source_id, "kind": "image", "engine": "klein", "seed": 17,
                          "size": prompt["size"], "prompt": prompt["prompt"]})
        for denoise in DENOISE_BANDS:
            if denoise == 0.45 and f"gen/{pid}_i2i_mid" in cases:
                continue
            stem = f"b12_{pid}_d{round(denoise * 100):03d}"
            steps.append({"id": stem, "kind": "repair", "engine": "sdxl", "mode": "img2img",
                          "input": source, "denoise": denoise, "seed": 17, "prompt": prompt["prompt"]})
    if steps:
        steps.sort(key=lambda step: step["kind"] == "repair")
        path = out / f"{args.name}_calibration.json"
        path.write_text(json.dumps({"seed": 17, "steps": steps}, indent=1) + "\n")
        paths.append(str(path))
    return {"ok": True, "jobs": paths, "steps": len(steps)}


def cmd_jobs(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = [p for p in prompts() if not args.only or p["pid"] in args.only]
    if args.calibration:
        return _calibration_jobs(out, plan, args)
    done = set()
    for mpath in args.skip_done:
        mp = Path(mpath) if Path(mpath).is_absolute() else home() / mpath
        done |= {s["id"]: s for s in json.loads(mp.read_text()).get("steps", []) if s.get("state") == "ok"}.keys()
    files = []
    for chunk in range(0, len(plan), args.per_job):
        steps = []
        for p in plan[chunk:chunk + args.per_job]:
            steps += [{"id": sid, **fields} for sid, _, fields in variants(p)
                      if sid not in done and sid.split("_", 1)[1] not in args.skip_variant]
        for st in steps:
            # A finished render is read from its run instead of rendered again.
            if isinstance(st.get("input"), str) and st["input"][1:] in done:
                st["input"] = f"@{args.done_run}:{st['input'][1:]}/primary" if args.done_run else st["input"]
        if not steps:
            continue
        # Group by model: klein image steps, then SDXL image steps, then SDXL repair steps.
        order = {"klein": 0, "sdxl": 1}
        steps.sort(key=lambda s: (s["kind"] == "repair", "tile_size" in s, order.get(s.get("engine"), 2)))
        f = out / f"{args.name}_{chunk // args.per_job}.json"
        f.write_text(json.dumps({"seed": 17, "steps": steps}, indent=1) + "\n")
        files.append(str(f))
    from PIL import Image

    for p in plan:
        w, h = p["size"]
        m = out / f"white_{w}x{h}.png"
        if not m.is_file():
            Image.new("L", (w, h), 255).save(m)
    labels = {sid: {"label": lab, "style": p["style"], "subject": p["subject"], "fields": fields}
              for p in prompts() for sid, lab, fields in variants(p)}
    (out / "fastdiag_labels.json").write_text(json.dumps(labels, indent=1) + "\n")
    return {"ok": True, "jobs": files, "steps": len(labels),
            "unproducible": {"klein_cfg": "distilled klein refuses cfg; high and low CFG are rendered with SDXL",
                             "wrong_vae": "every installed VAE that differs from the model's own has another "
                                          "latent shape; ComfyUI stops in VAEDecode with a shape mismatch"}}


def cmd_collect(args) -> dict:
    labels = json.loads(Path(args.labels).read_text())
    doc = load_manifest()
    added, missing = 0, []
    for mpath in args.manifests:
        mp = Path(mpath)
        if not mp.is_absolute():
            mp = home() / mp
        man = json.loads(mp.read_text())
        for step in man.get("steps", []):
            sid = step.get("id")
            if sid not in labels:
                continue
            if step.get("state") != "ok":
                missing.append({"id": sid, "state": step.get("state")})
                continue
            prim = (step.get("outputs") or {}).get("primary") or {}
            src = mp.parent / sid / prim.get("path", "")
            if not src.is_file():
                missing.append({"id": sid, "why": "no primary output"})
                continue
            dest = set_dir() / "cases/gen" / f"{sid}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            lab = labels[sid]
            f = lab["fields"]
            init = None
            if f.get("kind") == "repair":
                init = f"cases/gen/{f['input'][1:]}.png"
            doc["cases"].append({
                "id": f"gen/{sid}", "label": lab["label"], "style": lab["style"], "subject": lab["subject"],
                "image": f"cases/gen/{sid}.png", "init": init,
                "settings": {k: f[k] for k in ("engine", "steps", "cfg", "denoise", "size") if k in f},
                "source": {"kind": "generated", "manifest": str(mp.relative_to(home())), "step": sid,
                           "sha256": _sha(dest)},
                "licence": KLEIN if f.get("engine") == "klein" else SDXL})
            added += 1
    save_manifest(doc)
    return {"ok": True, "added": added, "missing": missing, "cases": len(doc["cases"])}


# ---------------------------------------------------------------- synthetic cases


def clean_sources(cutouts: bool = False, sets=None) -> list[dict]:
    """Clean images of the shared validation sets; with `cutouts`, their RGBA cutouts instead."""
    root = set_dir().parent
    rows = []
    for name in sets or CLEAN_SETS + (("pixel",) if not cutouts else ()):
        mp = root / name / "manifest.json"
        if not mp.is_file():
            continue
        doc = json.loads(mp.read_text())
        for c in doc.get("cases", []):
            img = (c.get("cutout") or c.get("cutout_image")) if cutouts else (c.get("image") or c.get("clean_image"))
            if not img or not (mp.parent / img).is_file():
                continue
            rows.append({"id": f"{name}/{c['id']}" + ("@cutout" if cutouts else ""), "style": c.get("style"),
                         "subject": c.get("subject") or ("character" if name == "chars" else None),
                         "path": str(mp.parent / img), "licence": c.get("licence"), "props": c.get("props", {}),
                         "local_only": bool(c.get("local_only") or c.get("is_trial_character"))})
    return rows


def matte_corruptions(src: dict, rng: random.Random):
    """Yield (label, RGBA image) for one clean cutout: halo, specks, holes."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    with Image.open(src["path"]) as im:
        a = np.asarray(im.convert("RGBA")).copy()
    alpha = a[..., 3] >= 128
    if alpha.mean() < 0.01:
        return
    ring = ndimage.binary_dilation(alpha, iterations=3) & ~alpha
    halo = a.copy()
    halo[ring] = (250, 250, 250, 160)
    yield "matte_halo", Image.fromarray(halo)
    sp = a.copy()
    r = np.random.default_rng(rng.randrange(1 << 30))
    h, w = alpha.shape
    ys, xs = np.nonzero(~ndimage.binary_dilation(alpha, iterations=12))
    for i in r.choice(len(ys), size=min(12, len(ys)), replace=False):
        sp[max(0, ys[i] - 1):ys[i] + 2, max(0, xs[i] - 1):xs[i] + 2] = (*a[alpha][0][:3], 255)
    yield "matte_specks", Image.fromarray(sp)
    ho = a.copy()
    inner = ndimage.binary_erosion(alpha, iterations=max(4, int(0.02 * max(h, w))))
    ys, xs = np.nonzero(inner)
    if len(ys):
        rad = max(2, int(0.008 * max(h, w)))
        for i in r.choice(len(ys), size=min(4, len(ys)), replace=False):
            ho[max(0, ys[i] - rad):ys[i] + rad, max(0, xs[i] - rad):xs[i] + rad, 3] = 0
        yield "matte_holes", Image.fromarray(ho)


def _sat(rgb, k, contrast):
    """Scale saturation and contrast in RGB around the per-pixel grey and the global mean."""
    import numpy as np

    x = rgb.astype(np.float32)
    grey = x @ np.array([0.299, 0.587, 0.114], np.float32)
    x = grey[..., None] + (x - grey[..., None]) * k
    m = float(grey.mean())
    x = m + (x - m) * contrast
    return x.clip(0, 255).round().astype(np.uint8)


def corruptions(src: dict, rng: random.Random):
    """Yield (label, PIL image or bytes) for one clean source."""
    import io

    import numpy as np
    from PIL import Image, ImageFilter

    with Image.open(src["path"]) as im:
        im = im.convert("RGB")
    a = np.asarray(im)
    h, w = a.shape[:2]
    noisy = (a.astype(np.float32) + np.random.default_rng(rng.randrange(1 << 30)).normal(0, 12, a.shape))
    yield "noise", Image.fromarray(noisy.clip(0, 255).round().astype(np.uint8))
    yield "banding", Image.fromarray((a >> 4 << 4) + 8)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=12)
    yield "jpeg", buf.getvalue()
    yield "blank", Image.new("RGB", (w, h), tuple(int(v) for v in a.reshape(-1, 3).mean(0)))
    yield "black", Image.new("RGB", (w, h), (0, 0, 0))
    yield "magenta", Image.new("RGB", (w, h), (255, 0, 255))
    # Crop that cuts the subject: keep the upper-left 60 %, resized back to the original size.
    yield "crop", im.crop((int(w * 0.25), 0, int(w * 0.85), int(h * 0.6))).resize((w, h), Image.Resampling.LANCZOS)
    yield "oversat", Image.fromarray(_sat(a, 2.2, 1.5))
    yield "desat", Image.fromarray(_sat(a, 0.3, 0.6))
    yield "blur", im.filter(ImageFilter.GaussianBlur(3))
    small = im.resize((max(1, w // 4), max(1, h // 4)), Image.Resampling.BOX)
    yield "upscaled", small.resize((w, h), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    data = buf.getvalue()
    yield "truncated", data[: int(len(data) * 0.6)]
    # Tile seams: four tiles with alternating brightness offsets, as an unblended tiled pass leaves them.
    t = a.astype(np.int16).copy()
    t[: h // 2, w // 2:] += 7
    t[h // 2:, : w // 2] += 7
    t[h // 2:, w // 2:] -= 5
    yield "seam_synth", Image.fromarray(t.clip(0, 255).astype(np.uint8))
    if src.get("style") == "pixel_art":
        # Off-grid resample: a non-integer bilinear rescale and back, as a diffusion upscale smears cells.
        sm = im.resize((max(1, round(w * 0.73)), max(1, round(h * 0.73))), Image.Resampling.BILINEAR)
        yield "pixel_resampled", sm.resize((w, h), Image.Resampling.BILINEAR)
    half = im.resize((max(1, w // 2), h), Image.Resampling.LANCZOS)
    dup = Image.new("RGB", (half.width * 2, h))
    dup.paste(half, (0, 0))
    dup.paste(half, (half.width, 0))
    yield "duplicate", dup


def text_corruptions(im):
    from PIL import Image, ImageDraw, ImageFont

    w, h = im.size
    text = "morning light valley"
    font = ImageFont.load_default(size=max(8, min(round(h * 0.07), round(w / 13))))
    trial = im.copy()
    ImageDraw.Draw(trial).text((w // 2, h // 9), text, anchor="mt", font=font, fill="white",
                              stroke_width=max(1, h // 500), stroke_fill="black")
    yield "text", trial

    trial = im.copy()
    bx, by = round(0.86 * w), round(0.88 * h)
    ink = "black" if sum(im.getpixel((min(w - 1, bx), min(h - 1, by)))) > 384 else "white"
    zigzag = (0.6, 0.15, 0.75, 0.2, 0.6, 0.25, 0.7, 0.35)
    points = [(bx + k * w * 0.015, by + y * h * 0.05) for k, y in enumerate(zigzag)]
    ImageDraw.Draw(trial).line(points, fill=ink, width=max(2, h // 250), joint="curve")
    yield "signature", trial

    layer = Image.new("RGBA", im.size)
    draw = ImageDraw.Draw(layer)
    font = ImageFont.load_default(size=max(8, min(round(h * 0.045), round(w / 18))))
    for y in range(0, h, max(1, round(0.24 * h))):
        for x in range(0, w, max(1, round(0.28 * w))):
            draw.text((x, y), "SAMPLE", font=font, fill=(255, 255, 255, 102))
    yield "watermark", Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")


def _text_cases(src, rng):
    from PIL import Image

    with Image.open(src["path"]) as im:
        yield from text_corruptions(im.convert("RGB"))


def pixel_corruptions(src, rng):
    from PIL import Image

    pitch = src.get("props", {}).get("grid")
    if src.get("props", {}).get("blurred") or not isinstance(pitch, int) or pitch < 2:
        return
    with Image.open(src["path"]) as opened:
        im = opened.convert("RGBA")
    ox, oy = src["props"].get("grid_origin", [0, 0])
    nw, nh = src["props"].get("native_size", [(im.width - ox) // pitch, (im.height - oy) // pitch])
    if nw <= 0 or nh <= 0:
        return
    sprite = im.crop((ox, oy, ox + nw * pitch, oy + nh * pitch))
    small = sprite.resize((nw, nh), Image.Resampling.NEAREST)
    yield "pixel_aa", small.resize(sprite.size, Image.Resampling.BILINEAR)
    # Use an even full pitch so that the two scales each have integral cells.
    pitch += pitch % 2
    big = small.resize((nw * pitch, nh * pitch), Image.Resampling.NEAREST)
    half = small.resize((nw * (pitch // 2), nh * (pitch // 2)), Image.Resampling.NEAREST)
    mixed = Image.new("RGBA", (big.width + half.width, big.height))
    mixed.paste(big, (0, 0))
    mixed.paste(half, (big.width, 0))
    yield "pixel_mixed_scale", mixed


def line_corruptions(src, rng):
    import cv2
    import numpy as np
    from PIL import Image, ImageFilter

    if src["style"] != "line_art":
        return
    with Image.open(src["path"]) as opened:
        im = opened.convert("RGB")
    w, h = im.size
    grey = np.asarray(im.convert("L"))
    threshold, mask = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    distance = cv2.distanceTransform(np.uint8(mask == 0), cv2.DIST_L2, 5)
    ys, xs = np.nonzero(distance > 0.028 * np.hypot(w, h))
    chosen = []
    for i in rng.sample(range(len(xs)), k=min(len(xs), 500)):
        x, y = int(xs[i]), int(ys[i])
        if x < w - 1 and y < h - 1 and all(np.hypot(x - ox, y - oy) > 5 for ox, oy in chosen):
            chosen.append((x, y))
        if len(chosen) >= 20:
            break
    if len(chosen) >= 10:
        a = np.array(im)
        for x, y in chosen:
            a[y:y + 2, x:x + 2] = 0
        yield "stray_marks", Image.fromarray(a)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask == 0))
    outside = set(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    closed = [i for i in range(1, len(stats)) if i not in outside]
    if closed:
        chosen = max(closed, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        a = np.array(im)
        a[labels == chosen] = np.uint8(np.rint(a[labels == chosen].astype(np.float32) * 0.7))
        yield "grey_fill", Image.fromarray(a)

    blurred = np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(1.5)))
    yield "stroke_wobble", Image.fromarray(np.uint8(blurred > threshold) * 255).convert("RGB")


def sheet_corruptions(src, rng):
    from PIL import Image

    with Image.open(src["path"]) as opened:
        im = opened.convert("RGBA")
    alpha = im.getchannel("A")
    box = alpha.getbbox()
    if not box or alpha.getextrema() == (255, 255):
        return
    sprite = im.crop(box)
    side = 144
    sprite.thumbnail((115, 115), Image.Resampling.LANCZOS)
    layouts = ("clean_sheet", "sheet_baseline", "sheet_scale", "sheet_bleed")
    for label in layouts:
        sheet = Image.new("RGBA", (4 * side, side))
        for i in range(4):
            frame = sprite
            left = i * side + (side - sprite.width) // 2
            top = side - 15 - sprite.height
            if i == 1 and label == "sheet_baseline":
                top += round(side * 0.08)
            elif i == 1 and label == "sheet_scale":
                frame = sprite.resize(tuple(max(1, round(s * 0.85)) for s in sprite.size), Image.Resampling.LANCZOS)
                left = i * side + (side - frame.width) // 2
                top = side - 15 - frame.height
            elif i == 1 and label == "sheet_bleed":
                left = (i + 1) * side - max(1, sprite.width // 3)
            sheet.alpha_composite(frame, (left, top))
        yield label, sheet


def seam_corruptions(src, rng):
    import numpy as np
    from PIL import Image

    if src["subject"] != "scene":
        return
    with Image.open(src["path"]) as opened:
        im = opened.convert("RGB")
    w, h = im.size
    a = np.array(im, dtype=np.int16)
    if max(w, h) >= 769:
        y, x = np.ogrid[:h, :w]
        a += np.where((x // 256 + y // 256) % 2, 4, -4)[..., None]
        yield "seam_grid", Image.fromarray(np.uint8(a.clip(0, 255)))
    shifted = im.rotate(4.0, Image.Resampling.BICUBIC)
    mx, my = max(1, round(w * 0.047)), max(1, round(h * 0.07))
    if w > 2 * mx and h > 2 * my:
        yield "scene_tilt", shifted.crop((mx, my, w - mx, h - my)).resize(im.size, Image.Resampling.BICUBIC)


def body_corruptions(src, rng):
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps
    from fastdiag import _Img
    from fastdiag_body import poses

    img = _Img(src["path"])
    people = poses(img)
    if not people:
        return
    xy, visible = people[0]
    points = np.rint(xy * [img.w, img.h]).astype(int)
    im = Image.fromarray(img.rgb)
    for chain in ((11, 13, 15), (12, 14, 16)):
        if min(float(visible[i]) for i in chain) < 0.5:
            continue
        width = max(4, round(np.linalg.norm(points[11] - points[12]) * 0.32))
        lo = np.maximum(0, points[list(chain)].min(0) - width)
        hi = np.minimum([img.w, img.h], points[list(chain)].max(0) + width)
        x0, y0 = lo.tolist()
        x1, y1 = hi.tolist()
        if x1 <= x0 or y1 <= y0:
            continue
        patch = im.crop((x0, y0, x1, y1))
        matte = Image.new("L", patch.size)
        ImageDraw.Draw(matte).line([tuple(points[i] - lo) for i in chain], fill=255, width=width, joint="curve")
        altered = im.copy()
        direction = 1 if points[chain[0], 0] >= points[[11, 12], 0].mean() else -1
        altered.paste(ImageOps.mirror(patch), (x0 + direction * (width + 2), y0 + width), ImageOps.mirror(matte))
        yield "extra_limb", altered
        break

    if min(float(visible[i]) for i in (0, 2, 5, 11, 12, 23, 24)) >= 0.5:
        nose_x, nose_y = points[0]
        width = max(4, round(np.linalg.norm(points[2] - points[5]) * 1.35))
        if nose_x - width >= 0 and nose_y - width >= 0 and nose_x + width <= img.w and nose_y + width <= img.h:
            face = im.crop((nose_x - width, nose_y - width, nose_x + width, nose_y + width))
            matte = Image.new("L", face.size)
            ImageDraw.Draw(matte).ellipse((0, 0, face.width - 1, face.height - 1), fill=255)
            target = np.rint(points[[11, 12, 23, 24]].mean(0)).astype(int)
            result = im.copy()
            result.paste(face, (int(target[0]) - width, int(target[1]) - width), matte)
            yield "extra_face", result


def cmd_synth(args) -> dict:
    doc = load_manifest()
    labels = set(args.labels or ())
    doc["cases"] = [c for c in doc["cases"]
                    if not c["id"].startswith("synth/") or labels and c["label"] not in labels]
    rng = random.Random(17)
    n = 0
    srcs = clean_sources()
    gen_clean = [c for c in doc["cases"] if c["label"] == "clean" and c["id"].startswith("gen/")]
    srcs += [{"id": c["id"], "style": c["style"], "subject": c["subject"], "path": str(set_dir() / c["image"]),
              "licence": c["licence"], "local_only": False} for c in gen_clean]
    rng.shuffle(srcs)
    cut = clean_sources(cutouts=True)
    jobs = [(src, corruptions) for src in srcs[: args.limit or None]]
    jobs += [(src, matte_corruptions) for src in cut[: args.limit or None]]
    text_labels = {"text", "signature", "watermark"}
    pixel_labels = {"pixel_aa", "pixel_mixed_scale"}
    line_labels = {"stray_marks", "grey_fill", "stroke_wobble"}
    sheet_labels = {"clean_sheet", "sheet_baseline", "sheet_scale", "sheet_bleed"}
    seam_labels = {"seam_grid", "scene_tilt"}
    body_labels = {"extra_limb", "extra_face"}
    if labels and labels <= text_labels | pixel_labels | line_labels | sheet_labels | seam_labels | body_labels:
        jobs = []
    if not labels or labels.intersection(text_labels):
        jobs += [(src, _text_cases) for src in srcs[: args.limit or None]]
    if not labels or labels.intersection(pixel_labels):
        jobs += [(src, pixel_corruptions) for src in srcs if src["id"].startswith("pixel/")]
    if not labels or labels.intersection(line_labels):
        line_sources = [src for src in srcs if src["style"] == "line_art"]
        line_sources += clean_sources(sets=("lineart_keys",))
        jobs += [(src, line_corruptions) for src in line_sources[: args.limit or None]]
    if not labels or labels.intersection(sheet_labels):
        jobs += [(src, sheet_corruptions) for src in cut[: args.limit or None] if src["subject"] == "character"]
    if not labels or labels.intersection(seam_labels):
        jobs += [(src, seam_corruptions) for src in srcs[: args.limit or None] if src["subject"] == "scene"]
    if not labels or labels.intersection(body_labels):
        jobs += [(src, body_corruptions) for src in srcs[: args.limit or None] if src["subject"] == "character"]
    for src, maker in jobs:
        for label, out in maker(src, rng):
            if labels and label not in labels:
                continue
            cid = f"synth/{src['id'].replace('/', '__')}__{label}"
            ext = "jpg" if label == "jpeg" else "png"
            dest = set_dir() / "cases/synth" / f"{cid.split('/', 1)[1]}.{ext}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(out, bytes):
                dest.write_bytes(out)
            else:
                out.save(dest)
            settings = {"sheet": {"columns": 4, "rows": 1}} if label in sheet_labels else {}
            sheet_style = None if settings else src["style"]
            doc["cases"].append({"id": cid, "label": label, "style": sheet_style, "subject": src["subject"],
                                 "image": str(dest.relative_to(set_dir())), "init": None, "settings": settings,
                                 "source": {"kind": "derived", "from": src["id"]}, "licence": PROJECT,
                                 "local_only": src["local_only"]})
            n += 1
    save_manifest(doc)
    return {"ok": True, "synthetic": n, "sources": len(srcs), "cutouts": len(cut), "cases": len(doc["cases"])}


# ---------------------------------------------------------------- scoring


def _single_cpu():
    import cv2

    cv2.setNumThreads(1)


def _measure_one(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import fastdiag

    path, init, settings, style, label, subject = task
    t0 = time.perf_counter()
    groups = [*fastdiag.DEFAULT_GROUPS, "input", "quality"]
    if label == "clean" or "text" in EXPECT.get(label, []):
        groups.append("text")
    if subject == "character" and (label in ("clean", "steps_low") or label == "hand_calibration"):
        groups.append("hands")
    if subject == "character" and label in ("clean", "steps_low", "cfg_high", "off_bucket", "extra_limb", "extra_face"):
        groups.append("body")
    m = fastdiag.measure(path, groups, style=style, settings=settings, init=init, timing=True)
    m["wall"] = round(time.perf_counter() - t0, 4)
    return m


def _scalars(m: dict) -> dict:
    import fastdiag

    out = {}
    for g, vals in (m.get("groups") or {}).items():
        assoc = fastdiag.GROUPS.get(g, {}).get("metrics", {})
        for k, v in vals.items():
            if k in assoc and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{g}.{k}"] = float(v)
    return out


def _quant(vals, q):
    vals = sorted(vals)
    if not vals:
        return None
    pos = (len(vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def fence(vals: list[float], k: float = 3.0, floor: float = 0.0, bounded: bool = False) -> tuple[float, float]:
    """Normal range from clean values: Tukey far-out fences (quartiles -/+ k IQR), never narrower than p2..p98
    nor than `floor` on each side. Robust with the 8..40 clean images a style row holds.
    - `bounded` (a share in 0..1): both fences in logit space, so they stay inside 0..1 and a value pressed
      against 0 or 1 can lie outside.
    - otherwise the lower fence of an all-positive metric is taken in log space, so it stays above 0 and a
      collapse toward 0 (washed out, blank) is visible, and the upper fence is linear."""
    import math

    def tukey(xs):
        q1, q3 = _quant(xs, 0.25), _quant(xs, 0.75)
        return q1 - k * (q3 - q1), q3 + k * (q3 - q1)

    if bounded:
        eps = 1e-4
        lg = [math.log(min(1 - eps, max(eps, v)) / (1 - min(1 - eps, max(eps, v)))) for v in vals]
        a, b = tukey(lg)
        lo, hi = 1 / (1 + math.exp(-a)), 1 / (1 + math.exp(-b))
    else:
        lo, hi = tukey(vals)
        if min(vals) > 0:
            lo = math.exp(tukey([math.log(v) for v in vals])[0])
    lo, hi = min(lo, _quant(vals, 0.02)), max(hi, _quant(vals, 0.98))
    return min(lo, min(vals) - floor), max(hi, max(vals) + floor)


def _row_keys(style):
    import fastdiag

    return {style, fastdiag.STYLES.get(style, style), "all"} - {None}


def _metric_keys(row, metric):
    keys = _row_keys(row["style"])
    if metric.startswith("input.") and row.get("denoise") is not None:
        keys.add(f"denoise:{row['denoise']:g}")
    return keys


def fit_ranges(rows: list[dict], margin: float = 0.1) -> dict:
    """Normal range per metric per style, coarse class and all (`fence`)."""
    import fastdiag

    table: dict = {}
    for r in rows:
        for metric, v in r["values"].items():
            for key in _metric_keys(r, metric):
                table.setdefault(metric, {}).setdefault(key, []).append(v)
    out = {}
    for metric, by in table.items():
        out[metric] = {}
        for key, vals in by.items():
            floor = fastdiag.RESOLUTION.get(metric, 0.0)
            lo, hi = fence(vals, floor=floor, bounded=metric in fastdiag.BOUNDED)
            if metric == "input.init_de" and key.startswith("denoise:"):
                # A pooled Tukey tail can extend past the observed change at the next denoise level.
                hi = min(hi, max(vals) + 2 * floor)
            out[metric][key] = {"lo": round(lo, 6), "hi": round(hi, 6), "n": len(vals)}
    return out


def _outside(values, metrics_table, style, coarse, denoise=None):
    import fastdiag

    hits = {}
    for metric, v in values.items():
        group_name, metric_name = metric.split(".", 1)
        group = fastdiag.GROUPS.get(group_name, {})
        if group.get("advisory_ranges") or metric_name in group.get("advisory_metrics", ()):
            continue
        key, row = fastdiag._range_row(metrics_table.get(metric, {}), style, coarse,
                                       denoise if group_name == "input" else None)
        if row and (v < row["lo"] or v > row["hi"]):
            hits[metric] = "low" if v < row["lo"] else "high"
    return hits


def _record_clean_outside(row, table, counts, *, input_only=False):
    for metric, value in row["values"].items():
        if input_only and not metric.startswith("input."):
            continue
        for key in _metric_keys(row, metric):
            held_out = table.get(metric, {}).get(key)
            if held_out is None:
                continue
            count = counts[(metric, key)]
            count["n"] += 1
            count["outside"] += value < held_out["lo"] or value > held_out["hi"]


def _rate(count):
    return round(count["outside"] / count["n"], 4) if count["n"] else None


def _quality_report(rows, clean, ranges):
    from scipy.stats import spearmanr
    import fastdiag

    key = "quality.niqe"
    reference = [r["values"][key] for r in clean if key in r["values"]]
    by_label = defaultdict(list)
    for row in rows:
        if row["label"] not in ("clean", "denoise_mid", "denoise_band", "clean_sheet") and key in row["values"]:
            by_label[row["label"]].append(row)
    out = {}
    for label, subset in by_label.items():
        sample = [r["values"][key] for r in subset]
        rho = spearmanr(reference + sample, [0] * len(reference) + [1] * len(sample)).statistic if reference else None
        quality_only = 0
        n_outside = 0
        for row in subset:
            style = row["style"]
            coarse = fastdiag.STYLES.get(style, style)
            _, rr = fastdiag._range_row(ranges.get(key, {}), style, coarse)
            outside = rr and not rr["lo"] <= row["values"][key] <= rr["hi"]
            if outside:
                n_outside += 1
                others = {k: v for k, v in row["values"].items() if k != key}
                quality_only += not _outside(others, ranges, style, coarse) and not row["facts"]
        out[label] = {"n": len(sample), "spearman": round(float(rho), 4) if rho is not None else None,
                      "outside": n_outside, "quality_only": quality_only}
    return out


def cmd_score(args) -> dict:
    import fastdiag
    from concurrent.futures import ProcessPoolExecutor

    doc = load_manifest()
    cases = [c for c in doc["cases"]]
    clean_src = clean_sources() + clean_sources(cutouts=True)
    allc = [{"id": f"clean/{s['id']}", "label": "clean", "style": s["style"], "subject": s["subject"],
             "path": s["path"], "init": None, "settings": {}} for s in clean_src]
    for c in cases:
        allc.append({**c, "path": str(set_dir() / c["image"]),
                     "init": str(set_dir() / c["init"]) if c.get("init") else None})
    if args.limit:
        allc = allc[: args.limit]
    tasks = [(c["path"], c["init"], c.get("settings") or {}, c["style"], c["label"], c.get("subject")) for c in allc]
    t0 = time.perf_counter()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(max_workers=min(8, args.jobs), initializer=_single_cpu) as ex:
        measured = list(ex.map(_measure_one, tasks, chunksize=4))
    wall = time.perf_counter() - t0
    rows = []
    for c, m in zip(allc, measured):
        rows.append({"id": c["id"], "label": c["label"], "style": c["style"], "subject": c.get("subject"),
                     "values": _scalars(m), "facts": sorted(m.get("facts", {})), "seconds": m.get("seconds"),
                     "group_seconds": m.get("group_seconds", {}), "detected": m.get("style", {}).get("detected"),
                     "style_confidence": m.get("style", {}).get("confidence"),
                     "denoise": (c.get("settings") or {}).get("denoise"),
                     "bench_details": {g: m["groups"][g] for g in ("hands", "body") if g in m.get("groups", {})}})
    clean = [r for r in rows if r["label"] == "clean"]
    clean_i2i = [r for r in rows if r["label"] == "denoise_mid"]
    clean_i2i += [{**r, "values": {k: v for k, v in r["values"].items() if k.startswith("input.")}}
                  for r in rows if r["label"] == "denoise_band"]
    batch_file = set_dir() / "clean_batches.json"
    clean_batches = json.loads(batch_file.read_text()) if batch_file.is_file() else []
    clean_sheets = [{**r, "values": {k: v for k, v in r["values"].items() if k.startswith("sheet.")}}
                    for r in rows if r["label"] == "clean_sheet"]
    ranges_all = fit_ranges(clean + clean_i2i + clean_sheets + clean_batches)

    # Held-out false findings on clean: refit without the image (leave one out).
    false_by_style: dict = {}
    false_by_group: dict = {}
    confusion = defaultdict(Counter)
    undeclared_false = 0
    all_row_false = 0
    clean_metric_counts = defaultdict(Counter)
    clean_row_counts = defaultdict(Counter)
    clean_fact_counts = Counter(fact for row in clean for fact in row["facts"])
    for i, r in enumerate(clean):
        others = clean[:i] + clean[i + 1:] + clean_i2i + clean_sheets
        tbl = fit_ranges(others)
        hits = _outside(r["values"], tbl, r["style"], fastdiag.STYLES.get(r["style"], r["style"]))
        _record_clean_outside(r, tbl, clean_metric_counts)
        for key in _row_keys(r["style"]):
            coarse = fastdiag.STYLES.get(key, key)
            count = clean_row_counts[key]
            count["n"] += 1
            count["outside"] += bool(_outside(r["values"], tbl, key, coarse))
        groups_hit = {m.split(".")[0] for m in hits}
        if "text_present" in r["facts"]:
            groups_hit.add("text")
        confusion[r["style"]][r["detected"] or "unknown"] += 1
        detected = r["detected"] if r["style_confidence"] == "high" else None
        undeclared = {k: v for k, v in r["values"].items()
                      if k not in {f"style.{m}" for m in fastdiag.LINE_ART_METRICS}}
        undeclared_false += bool(_outside(undeclared, tbl, None, detected))
        all_row_false += bool(_outside(undeclared, tbl, None, None))
        st = false_by_style.setdefault(r["style"], {"n": 0, "any": 0, "groups": {}})
        st["n"] += 1
        st["any"] += bool(hits)
        for g in fastdiag.GROUPS:
            st["groups"].setdefault(g, 0)
            if g in groups_hit:
                st["groups"][g] += 1
                false_by_group[g] = false_by_group.get(g, 0) + 1
    for st in false_by_style.values():
        st["any_rate"] = round(st["any"] / st["n"], 3)
        st["group_rates"] = {g: round(v / st["n"], 3) for g, v in st["groups"].items()}
        del st["groups"]

    # Detection per label and per expected group, and which metric caught it.
    det: dict = {}
    metric_hits: dict = {}
    for r in rows:
        if r["label"] in ("clean", "denoise_mid", "denoise_band", "clean_sheet"):
            continue
        hits = _outside(r["values"], ranges_all, r["style"], fastdiag.STYLES.get(r["style"], r["style"]), r["denoise"])
        groups_hit = {m.split(".")[0] for m in hits}
        for g, facts in FACTS_FOR.items():
            if any(f in r["facts"] for f in facts):
                groups_hit.add(g)
        exp = EXPECT.get(r["label"], [])
        if r["label"] == "crop" and r.get("subject") not in ("character", "object"):
            continue  # framing measures only a subject on a plain or transparent background
        d = det.setdefault(r["label"], {"n": 0, "any_expected": 0, "groups": {g: 0 for g in exp}, "metrics": {}})
        d["n"] += 1
        d["any_expected"] += bool(groups_hit & set(exp))
        for g in exp:
            d["groups"][g] += g in groups_hit
        for m_ in hits:
            if m_.split(".")[0] in exp:
                d["metrics"][m_] = d["metrics"].get(m_, 0) + 1
                metric_hits.setdefault(m_, {}).setdefault(r["label"], 0)
                metric_hits[m_][r["label"]] += 1
    for d in det.values():
        d["rate"] = round(d["any_expected"] / d["n"], 3)
        d["group_rates"] = {g: round(v / d["n"], 3) for g, v in d["groups"].items()}
        d["metrics"] = dict(sorted(d["metrics"].items(), key=lambda kv: -kv[1])[:6])
        del d["groups"]

    # Per group: detection over every label that expects it, and clean false rate.
    per_group = {}
    for g in fastdiag.GROUPS:
        labs = [lab for lab, exp in EXPECT.items() if g in exp and lab in det]
        n = sum(det[lab]["n"] for lab in labs)
        caught = sum(round(det[lab]["group_rates"][g] * det[lab]["n"]) for lab in labs)
        per_group[g] = {"labels": labs, "n": n, "detection": round(caught / n, 3) if n else None,
                        "clean_false": round(false_by_group.get(g, 0) / len(clean), 3) if clean else None}
    if clean_sheets:
        sheet_false = 0
        for i, r in enumerate(clean_sheets):
            tbl = fit_ranges(clean + clean_i2i + clean_sheets[:i] + clean_sheets[i + 1:])
            _record_clean_outside(r, tbl, clean_metric_counts)
            sheet_false += bool(_outside(r["values"], tbl, None, None))
        per_group["sheet"].update(clean_sheet_n=len(clean_sheets),
                                  clean_sheet_false=round(sheet_false / len(clean_sheets), 4))
    batch_false = 0
    for i, row in enumerate(clean_batches):
        held_out = fit_ranges(clean_batches[:i] + clean_batches[i + 1:])
        _record_clean_outside(row, held_out, clean_metric_counts)
        style = row["style"]
        batch_false += bool(_outside(row["values"], held_out, style, fastdiag.STYLES.get(style, style)))
    band_summary = defaultdict(Counter)
    for i, row in enumerate(clean_i2i):
        if row.get("denoise") is None:
            continue
        held_out = fit_ranges(clean + clean_i2i[:i] + clean_i2i[i + 1:])
        _record_clean_outside(row, held_out, clean_metric_counts, input_only=True)
        values = {k: v for k, v in row["values"].items() if k.startswith("input.")}
        if values:
            stats = band_summary[row["denoise"]]
            stats["n"] += 1
            stats["outside"] += bool(_outside(values, held_out, row["style"],
                                              fastdiag.STYLES.get(row["style"]), row["denoise"]))
    secs = sorted(r["seconds"] for r in rows if r["seconds"])
    gsec: dict = {}
    for r in rows:
        for g, s in r["group_seconds"].items():
            gsec.setdefault(g, []).append(s)
    timing = {"per_image_median": round(_quant(secs, 0.5), 4) if secs else None,
              "per_image_p90": round(_quant(secs, 0.9), 4) if secs else None,
              "per_group_median": {g: round(_quant(v, 0.5), 4) for g, v in gsec.items()},
              "threads_per_process": 1, "processes": min(8, args.jobs), "wall_seconds": round(wall, 1)}
    hands = {}
    for row in rows:
        if (hand := row["bench_details"].get("hands")) is None:
            continue
        stats = hands.setdefault(row["label"], {"attempted": 0, "available": 0, "digits": Counter()})
        stats["attempted"] += 1
        stats["available"] += bool(hand.get("available"))
        stats["digits"].update(hand.get("digit_counts", []))
    body = {}
    for row in rows:
        if (measured_body := row["bench_details"].get("body")) is None:
            continue
        stats = body.setdefault(row["label"], {"people": Counter(), "faces": Counter(), "unexplained": Counter()})
        for name, key in (("people", "people"), ("faces", "faces"), ("unexplained", "unexplained_limb_components")):
            value = measured_body.get(key)
            stats[name][str(value) if value is not None else "unavailable"] += 1
    commit = _git_head()
    report = {"ok": True, "schema": "artpipe.fastdiag_bench/1", "at": _now(), "commit": commit,
              "cases": len(rows), "clean": len(clean), "labels": {lab: det[lab]["n"] for lab in det},
              "per_group": per_group, "per_label": det, "clean_false_by_style": false_by_style,
              "batch_calibration": len(clean_batches), "batch_clean_false": round(batch_false / len(clean_batches), 4)
              if clean_batches else None, "denoise_calibration": dict(band_summary),
              "style_confusion": dict(confusion), "hands_by_label": hands, "body_by_label": body, "quality_by_label": _quality_report(rows, clean, ranges_all),
              "clean_fact_rates": {fact: round(n / len(clean), 4) for fact, n in clean_fact_counts.items()},
              "clean_false_undeclared": round(undeclared_false / len(clean), 4) if clean else None,
              "clean_false_all_row": round(all_row_false / len(clean), 4) if clean else None,
              "timing": timing, "range_rule": "Tukey far-out fences k=3 (logit space for fastdiag.BOUNDED shares, lower fence in log space for other all-positive metrics), at least p2..p98, widened by fastdiag.RESOLUTION. The upper input colour-change bound in each denoise band is capped at its observed maximum plus twice the resolution.",
              "min_row": fastdiag.MIN_ROW}
    out = report_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "report.md").write_text(_markdown(report))
    range_output = getattr(args, "ranges_out", None)
    if args.write_ranges or range_output:
        for metric, by_key in ranges_all.items():
            for key, row in by_key.items():
                row["clean_outside"] = _rate(clean_metric_counts[(metric, key)])
        clean_outside = {key: {"n": count["n"], "rate": _rate(count)} for key, count in clean_row_counts.items()}
        rdoc = {"schema": fastdiag.RANGES_SCHEMA, "commit": commit, "measured_on": _now(),
                "source": "eval/artpipe/fastdiag/fastdiag_bench.py score: clean validation sets plus default-setting renders",
                "rule": report["range_rule"],
                "clean_outside": clean_outside, "metrics": ranges_all}
        (range_output or fastdiag.RANGES).write_text(json.dumps(rdoc, indent=1, sort_keys=True) + "\n")
    return {"ok": True, "report": str(out / "report.json"), "cases": len(rows), "clean": len(clean),
            "per_group": per_group, "timing": timing, "wrote_ranges": bool(args.write_ranges or range_output)}


def cmd_prompt_eval(args):
    import fastdiag
    from fastdiag_prompt import scores, style_descriptions

    by_id = {row["pid"]: row for row in prompts()}
    clean = [c for c in load_manifest()["cases"] if c["label"] == "clean" and c["id"].startswith("gen/")]
    if args.limit:
        clean = random.Random(17).sample(clean, min(args.limit, len(clean)))
    rows = []
    for case in clean:
        pid = case["id"].split("/", 1)[1].split("_", 1)[0]
        source = by_id.get(pid)
        if source is None:
            continue
        # Same-style negatives avoid inflating AUC simply by switching the visual style.
        swap = next((row for key, row in by_id.items() if key != pid and row["style"] == source["style"]), None)
        if swap is None:
            continue
        img = fastdiag._Img(set_dir() / case["image"])
        styles = style_descriptions()
        t0 = time.perf_counter()
        values = scores(img.get("work"), [source["prompt"], swap["prompt"], *styles.values()])
        if values is None:
            return {"ok": False, "error": "Fast diagnostic TinyCLIP assets unavailable"}
        ranked = sorted(zip(styles, values[2:]), key=lambda pair: -pair[1])
        rows.append({"id": case["id"], "style": source["style"], "prompt_score": values[0],
                     "prompt_swap": values[1], "style_rank": [name for name, _ in ranked].index(source["style"]) + 1,
                     "seconds": time.perf_counter() - t0})
    if not rows:
        return {"ok": False, "error": "No clean generated renders with a matched prompt"}
    n = len(rows)
    auc = sum(1.0 if a["prompt_score"] > b["prompt_swap"] else 0.5 if a["prompt_score"] == b["prompt_swap"]
              else 0.0 for a in rows for b in rows) / (n * n)
    by_style = defaultdict(Counter)
    for row in rows:
        by_style[row["style"]]["n"] += 1
        by_style[row["style"]]["rank_1"] += row["style_rank"] == 1
    report = {"ok": True, "n": n, "auc": auc,
              "matched_pair_accuracy": sum(r["prompt_score"] > r["prompt_swap"] for r in rows) / n,
              "style_rank_1": {k: rec["rank_1"] / rec["n"] for k, rec in by_style.items()},
              "median_seconds": _quant(sorted(r["seconds"] for r in rows), 0.5)}
    out = report_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.json").write_text(json.dumps({"report": report, "rows": rows}, indent=1) + "\n")
    return report


def _safety_one(task):
    import fastdiag

    path, style, label = task
    try:
        image = fastdiag._Img(path)
    except OSError:
        return {"style": style, "label": label, "score": None, "seconds": None, "flagged": False}
    t0 = time.perf_counter()
    score = fastdiag.g_safety(image, {}, style)["explicit_score"]
    return {"style": style, "label": label, "score": score, "seconds": time.perf_counter() - t0,
            "flagged": "explicit" in image.facts}


def cmd_safety_eval(args):
    from concurrent.futures import ProcessPoolExecutor

    cases = [(r["path"], r["style"], "clean") for r in clean_sources() + clean_sources(cutouts=True)]
    cases += [(str(set_dir() / r["image"]), r["style"], r["label"]) for r in load_manifest()["cases"]]
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(max_workers=min(8, args.jobs), initializer=_single_cpu) as pool:
        rows = list(pool.map(_safety_one, cases, chunksize=4))
    all_safe = [r for r in rows if r["score"] is not None]
    if not all_safe:
        return {"ok": False, "error": "No safety scores were produced"}
    counts = defaultdict(Counter)
    for row in all_safe:
        if row["label"] in ("clean", "clean_sheet", "denoise_mid"):
            count = counts[row["style"] or "unknown"]
            count["clean"] += 1
            count["flagged"] += row["flagged"]
    report = {"ok": True, "scored": len(all_safe), "unscored": len(rows) - len(all_safe),
              "safe_flagged": sum(r["flagged"] for r in all_safe), "clean_by_style": dict(counts),
              "median_seconds": _quant(sorted(r["seconds"] for r in all_safe), 0.5)}
    out = report_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "safety.json").write_text(json.dumps({"report": report, "rows": rows}, indent=1) + "\n")
    return report


def _step_media(manifest, step, name="primary"):
    entry = (step.get("outputs") or {}).get(name, {})
    leaf = entry.get("path")
    if not leaf or step.get("state") != "ok":
        return None
    path = manifest.parent / step["id"] / leaf
    return path if path.is_file() else None


def _batch_style(style, prompt):
    tag = (style or "").lower()
    style_prefixes = {
        "photograph": "photoreal", "semi-realistic": "semi_real", "painterly": "painterly",
        "oil painting": "painterly", "cel-shaded": "cel_anime", "flat vector": "flat_vector",
        "black ink line art": "line_art", "pixel art": "pixel_art", "stylised 3d render": "toon_3d",
        "chibi style": "chibi",
    }
    if tag in STYLE_TEXT:
        return tag
    for prefix, key in style_prefixes.items():
        if tag.startswith(prefix):
            return key
    for key, description in STYLE_TEXT.items():
        if description.lower() in prompt.lower():
            return key
    return None


def cmd_calibration(args):
    import fastdiag

    source_home = Path(args.source_home).resolve()
    doc = load_manifest()
    added = 0
    prompt_by_text = {row["prompt"]: row for row in prompts()}
    for file in args.denoise_manifests:
        mp = Path(file)
        man = json.loads(mp.read_text())
        specs = {step["id"]: step for step in man["job"]["steps"]}
        for step in man["steps"]:
            spec = specs.get(step["id"], {})
            amount = spec.get("denoise")
            if spec.get("mode") != "img2img" or amount not in DENOISE_BANDS:
                continue
            src, init = _step_media(mp, step), _step_media(mp, step, "source")
            if src is None or init is None:
                continue
            stem = step["id"]
            dest = set_dir() / "cases/calibration" / f"{stem}.png"
            base = dest.with_name(f"{stem}-init.png")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            shutil.copy2(init, base)
            label = prompt_by_text.get(spec.get("prompt"), {})
            doc["cases"].append({
                "id": f"calibration/{stem}", "label": "denoise_band", "style": label.get("style"),
                "subject": label.get("subject"), "image": str(dest.relative_to(set_dir())),
                "init": str(base.relative_to(set_dir())), "settings": {"denoise": amount, "engine": spec.get("engine")},
                "source": {"manifest": str(mp.resolve().relative_to(source_home)), "step": stem, "sha256": _sha(dest)},
                "licence": SDXL,
            })
            added += 1
    if added:
        save_manifest(doc)

    groups = {}
    seen = set()
    for file in args.batch_runs_indexes:
        with Path(file).open() as lines:
            for row in map(json.loads, lines):
                mp = source_home / row["run"]
                if mp in seen or not mp.is_file():
                    continue
                seen.add(mp)
                man = json.loads(mp.read_text())
                outputs = {s["id"]: s for s in man["steps"]}
                for spec in man["job"]["steps"]:
                    if spec.get("kind") != "image" or not spec.get("prompt") or not isinstance(spec.get("seed"), int):
                        continue
                    style = _batch_style(spec.get("style"), spec["prompt"])
                    if style is None or not (step := outputs.get(spec["id"])):
                        continue
                    src = _step_media(mp, step)
                    if src:
                        key = json.dumps({k: v for k, v in spec.items() if k not in ("id", "seed")}, sort_keys=True)
                        entry = groups.setdefault(key, (style, {}))
                        entry[1].setdefault(spec["seed"], src)

    batches = []
    for style, images in groups.values():
        if len(images) < 4:
            continue
        paths = [images[seed] for seed in sorted(images)[:4]]
        measured = fastdiag.batch_group([str(p) for p in paths])
        batches.append({"style": style, "values": {f"batch.{k}": measured[k]
                        for k in ("max_pair_corr", "mean_pair_corr")},
                        "sources": [str(p.relative_to(source_home)) for p in paths]})
    if args.batch_runs_indexes:
        set_dir().mkdir(parents=True, exist_ok=True)
        (set_dir() / "clean_batches.json").write_text(json.dumps(batches, indent=1) + "\n")
    return {"ok": True, "denoise_added": added, "batches": len(batches)}


def _git_head():
    import subprocess

    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _markdown(rep: dict) -> str:
    lines = [f"# Fast diagnostics bench ({rep['at']}, {rep['commit']})", "",
             f"{rep['cases']} cases, {rep['clean']} clean. Detection: an expected group reports a metric outside "
             f"its clean range (or a matching fact). Clean false: leave-one-out ranges.", "",
             "| group | detection | n | clean false | labels |", "|---|---|---|---|---|"]
    for g, v in rep["per_group"].items():
        lines.append(f"| {g} | {v['detection']} | {v['n']} | {v['clean_false']} | {', '.join(v['labels'])} |")
    lines += ["", "| label | n | any expected group | per group | top metrics |", "|---|---|---|---|---|"]
    for lab, d in sorted(rep["per_label"].items()):
        lines.append(f"| {lab} | {d['n']} | {d['rate']} | {d['group_rates']} | {d['metrics']} |")
    lines += ["", "| style | clean n | any finding | per group |", "|---|---|---|---|"]
    for st, d in sorted(rep["clean_false_by_style"].items(), key=lambda kv: str(kv[0])):
        lines.append(f"| {st} | {d['n']} | {d['any_rate']} | {d['group_rates']} |")
    t = rep["timing"]
    lines += ["", f"Time per image (one thread): median {t['per_image_median']} s, p90 {t['per_image_p90']} s.",
              f"Per group median: {t['per_group_median']}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--out", default="output/fastdiag_jobs")
    j.add_argument("--calibration", action="store_true", help="build the held-out denoise sweep jobs")
    j.add_argument("--skip-done", nargs="*", default=[], metavar="MANIFEST", help="leave out steps finished there")
    j.add_argument("--done-run", help="run id whose finished renders later steps read (@RUN:id/primary)")
    j.add_argument("--only", nargs="*", default=[], metavar="PID", help="prompt ids to render (default all 16)")
    j.add_argument("--skip-variant", nargs="*", default=[], metavar="VARIANT", help="variants to leave out, e.g. k_off")
    j.add_argument("--name", default="fastdiag_gen", help="job file name prefix")
    j.add_argument("--per-job", type=int, default=4, help="prompts per job file")
    c = sub.add_parser("collect")
    c.add_argument("manifests", nargs="+")
    c.add_argument("--labels", default="output/fastdiag_jobs/fastdiag_labels.json")
    s = sub.add_parser("synth")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--labels", nargs="+", choices=sorted(EXPECT), help="replace only these synthetic labels")
    cal = sub.add_parser("collect-calibration")
    cal.add_argument("--source-home", required=True)
    cal.add_argument("--denoise-manifests", nargs="*", default=[])
    cal.add_argument("--batch-runs-indexes", nargs="*", default=[])
    sf = sub.add_parser("safety-eval")
    sf.add_argument("-j", "--jobs", type=int, default=8)
    pr = sub.add_parser("prompt-eval")
    pr.add_argument("--limit", type=int, default=0)
    sc = sub.add_parser("score")
    sc.add_argument("-j", "--jobs", type=int, default=8)
    sc.add_argument("--limit", type=int, default=0)
    sc.add_argument("--write-ranges", action="store_true")
    sc.add_argument("--ranges-out", type=Path, help="write the bench-only ranges to a separate file")
    args = ap.parse_args(argv)
    try:
        res = {"jobs": cmd_jobs, "collect": cmd_collect, "synth": cmd_synth, "score": cmd_score, "prompt-eval": cmd_prompt_eval, "safety-eval": cmd_safety_eval, "collect-calibration": cmd_calibration}[args.cmd](args)
    except (OSError, ValueError, KeyError) as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(res))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
