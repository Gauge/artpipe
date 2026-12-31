"""Prove migrated compose callers give identical pixels to their pre-compose copies on main,
and measure the W3C precision improvement on semi-transparent raster_layers stacks.

    python eval/artpipe/blocks/compose/legacy.py [--ref main] [--out output/blocks/compose/legacy]
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
OLD_MODULES = ("sprites", "raster_layers", "design_views", "refset", "pixel_edits")


def _h(x) -> str:
    import numpy as np
    if isinstance(x, (bytes, bytearray)):
        return hashlib.sha256(x).hexdigest()[:16]
    if isinstance(x, np.ndarray):
        return hashlib.sha256(
            np.ascontiguousarray(x).tobytes() + str(x.shape).encode() + str(x.dtype).encode()
        ).hexdigest()[:16]
    if isinstance(x, (list, tuple)):
        return _h("|".join(_h(v) for v in x).encode())
    if isinstance(x, dict):
        return _h("|".join(f"{k}={_h(v)}" for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))).encode())
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def driver(cases_json: str, out_json: str):
    """Run all migrated callers in a child process (with old or new modules first on sys.path)."""
    import numpy as np
    from PIL import Image, ImageDraw

    import design_views
    import pixel_edits
    import raster_layers
    import refset
    import sprites

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import w3c_ref

    cases = json.loads(Path(cases_json).read_text(encoding="utf-8"))
    res = {"hashes": {}, "pixels": {}, "w3c_err": {}}

    # 1. pixel_edits.finish across cutouts & images with binary and soft masks
    for idx, p in enumerate(cases["cutouts"][:24]):
        with Image.open(p) as im:
            src = im.convert("RGBA")
        if max(src.size) > 384:
            src = src.crop((0, 0, min(384, src.width), min(384, src.height)))
        w, h = src.size
        arr = np.asarray(src).copy()
        fresh_arr = arr.copy()
        fresh_arr[..., 0] = 255 - fresh_arr[..., 0]
        fresh_arr[..., 2] = (fresh_arr[..., 2].astype(int) * 3 // 4).astype(np.uint8)
        fresh = Image.fromarray(fresh_arr, "RGBA")

        for mkind in ("binary", "soft"):
            mask = Image.new("L", (w, h), 0)
            d = ImageDraw.Draw(mask)
            if mkind == "binary":
                d.rectangle([w // 5, h // 5, (3 * w) // 4, (3 * h) // 4], fill=255)
            else:
                m_arr = np.zeros((h, w), dtype=np.uint8)
                yy, xx = np.ogrid[:h, :w]
                dist = np.hypot((xx - w * 0.5) / max(1, w * 0.25), (yy - h * 0.5) / max(1, h * 0.25))
                m_arr = np.clip((1.2 - dist) * 255.0, 0, 255).astype(np.uint8)
                mask = Image.fromarray(m_arr, "L")

            with tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                out_p = pixel_edits.finish(td, src, fresh, mask, "edited.png", ["coat"])
                with Image.open(out_p) as oim, Image.open(td / "changes.png") as cim, Image.open(td / "outside-diff.png") as dim:
                    payload = [
                        np.asarray(oim),
                        np.asarray(cim),
                        np.asarray(dim),
                        json.loads((td / "changes.json").read_text(encoding="utf-8")),
                    ]
                res["hashes"][f"pixel_edits_finish:{idx}:{mkind}"] = _h(payload)

    # 2. design_views.assemble_sheet (also used by portraitset and multiview) + portraitset sheet call
    cut_paths = [Path(p) for p in cases["cutouts"][:18]]
    for batch_idx in range(0, len(cut_paths), 3):
        group = cut_paths[batch_idx:batch_idx + 3]
        items = []
        for k, cp in enumerate(group):
            with Image.open(cp) as im:
                im_c = im.convert("RGBA")
                if max(im_c.size) > 256:
                    im_c.thumbnail((256, 256), Image.Resampling.NEAREST)
                items.append((f"view_{k}", im_c))
        for cols, gy, fh in ((None, None, None), (2, 180, 140), (3, 200, None)):
            with tempfile.TemporaryDirectory() as tmp:
                out_p = Path(tmp) / "sheet.png"
                design_views.assemble_sheet(items, out_p, columns=cols, ground_y_px=gy, figure_height_px=fh)
                with Image.open(out_p) as sim:
                    res["hashes"][f"assemble_sheet:{batch_idx}:{cols}:{gy}:{fh}"] = _h(np.asarray(sim))
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "portrait_sheet.png"
            design_views.assemble_sheet([("base", items[0][1]), ("smile", items[1][1]), ("blink", items[2][1])], out_p)
            with Image.open(out_p) as pim:
                res["hashes"][f"portraitset_sheet:{batch_idx}"] = _h(np.asarray(pim))

    # 3. refset.guide_sheet
    spec = {"defaults": {"figure_scale": 0.84, "ground_ratio": 0.93}}
    guides = {"head_top": 1.0, "eye": 0.92, "shoulder": 0.81, "hip": 0.52, "knee": 0.27}
    for batch_idx in range(0, min(18, len(cases["scenes"])), 3):
        group = cases["scenes"][batch_idx:batch_idx + 3]
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            items = []
            for k, sp in enumerate(group):
                with Image.open(sp) as im:
                    small = im.convert("RGB").resize((192, 256), Image.Resampling.NEAREST)
                vp = td / f"v{k}.png"
                small.save(vp)
                items.append((f"body_{k}", vp))
            out_p = td / "guide_sheet.png"
            refset.guide_sheet(items, guides, (192, 256), spec, out_p)
            with Image.open(out_p) as gim:
                res["hashes"][f"guide_sheet:{batch_idx}"] = _h(np.asarray(gim))

    # 4a. sprites._layers / raster_layers on opaque & binary-alpha normal stacks + indexed cels + ORA reopen
    for idx, p in enumerate(cases["pixel"][:16]):
        with Image.open(p) as im:
            fg = im.convert("RGBA")
        if max(fg.size) > 128:
            fg = fg.crop((0, 0, min(128, fg.width), min(128, fg.height)))
        a_bin = np.where(np.asarray(fg)[..., 3] >= 128, 255, 0).astype(np.uint8)
        fg_arr = np.asarray(fg).copy()
        fg_arr[..., 3] = a_bin
        fg_arr[a_bin == 0] = 0
        bg_arr = np.full_like(fg_arr, (40, 70, 110, 255))
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            Image.fromarray(bg_arr, "RGBA").save(td / "bg.png")
            Image.fromarray(fg_arr, "RGBA").save(td / "fg.png")
            job = {
                "kind": "layers",
                "layers": [
                    "bg.png",
                    {"input": "fg.png", "at": [4, -3], "groups": ["actors", "hero"]},
                ],
            }
            ora = sprites._layers(job, td, td.joinpath)
            split = td / "split"
            split.mkdir()
            sprites._layers({"kind": "layers", "input": ora}, split, Path)
            with Image.open(td / "composite.png") as c1, Image.open(split / "composite.png") as c2, \
                    Image.open(split / "layers/01.png") as l1, Image.open(split / "layers/02.png") as l2:
                res["hashes"][f"layers_binary:{idx}"] = _h([
                    np.asarray(c1), np.asarray(c2), np.asarray(l1), np.asarray(l2),
                    json.loads((split / "roundtrip.json").read_text(encoding="utf-8")),
                ])

    # 4b. sprites._layers / raster_layers on semi-transparent multiply/screen/opacity stacks:
    # Measure BOTH reopened layer identity (must be 0 diff!) AND composite accuracy vs W3C reference!
    for idx, (bg_p, fg_p) in enumerate(zip(cases["scenes"][:12], cases["cutouts"][:12])):
        with Image.open(bg_p) as bim, Image.open(fg_p) as fim:
            bg = bim.convert("RGBA").crop((0, 0, min(192, bim.width), min(192, bim.height)))
            if idx >= 6:
                # Translucent backdrop (alpha < 255) exposes Pillow 8-bit oa division & round(a*opacity) drift!
                bg_arr = np.asarray(bg).copy()
                bg_arr[..., 3] = np.linspace(12, 220, bg.width, dtype=np.uint8)[None, :]
                bg = Image.fromarray(bg_arr, "RGBA")
            fg = fim.convert("RGBA").resize(bg.size, Image.Resampling.BILINEAR)
        mode = ("normal", "multiply", "screen")[idx % 3]
        opacity = (1.0, 0.5, 0.65)[idx % 3]
        m_arr = np.tile(np.linspace(0, 255, bg.width, dtype=np.uint8)[None, :], (bg.height, 1))
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bg.save(td / "bg.png")
            fg.save(td / "fg.png")
            Image.fromarray(m_arr, "L").save(td / "mask.png")
            job = {
                "kind": "layers",
                "layers": [
                    "bg.png",
                    {"input": "fg.png", "at": [5, -4], "blend": mode, "opacity": opacity, "mask": "mask.png"},
                ],
            }
            ora = sprites._layers(job, td, td.joinpath)
            split = td / "split"
            split.mkdir()
            sprites._layers({"kind": "layers", "input": ora}, split, Path)
            with Image.open(td / "composite.png") as comp_im, \
                    Image.open(split / "layers/01.png") as l1, \
                    Image.open(split / "layers/02.png") as l2, \
                    Image.open(split / "layers/02-mask.png") as lm:
                comp_arr = np.asarray(comp_im)
                res["hashes"][f"layers_reopen_sources:{idx}"] = _h([np.asarray(l1), np.asarray(l2), np.asarray(lm)])

            ref_arr = w3c_ref.reference_composite(
                [
                    {"rgba": np.asarray(bg), "x": 0, "y": 0, "blend": "normal", "opacity": 1.0},
                    {
                        "rgba": np.asarray(fg),
                        "mask": m_arr.astype(np.float64) / 255.0,
                        "x": 5,
                        "y": -4,
                        "blend": mode,
                        "opacity": opacity,
                    },
                ],
                bg.size,
            )
            diff = np.abs(comp_arr.astype(int) - ref_arr.astype(int))
            res["w3c_err"][f"layers_semitrans:{idx}:{mode}:op{opacity}"] = {
                "max": int(diff.max()),
                "mae": round(float(diff.mean()), 5),
            }

    Path(out_json).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _collect_cases(vroot: Path) -> dict:
    import glob
    cutouts = (
        sorted(glob.glob(str(vroot / "chars/cases/*/cutout.png")))
        + sorted(glob.glob(str(vroot / "objects/cases/*/cutout.png")))
    )
    scenes = sorted(glob.glob(str(vroot / "scenes/cases/*/image.png"))) + sorted(
        glob.glob(str(vroot / "textures/cases/*/image.png"))
    )
    pixel = sorted(glob.glob(str(vroot / "pixel/cases/*/image.png"))) + sorted(
        glob.glob(str(vroot / "pixelgen/cases/*/image.png"))
    )[:16]
    return {"cutouts": cutouts, "scenes": scenes, "pixel": pixel}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="main")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=str(ROOT / "output/blocks/compose/legacy"))
    ap.add_argument("--driver", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.driver:
        return driver(*a.driver)

    sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
    import harness

    vroot = Path(a.data) if a.data else harness.validation_root()

    out = Path(a.out)
    old_dir = out / "old"
    old_dir.mkdir(parents=True, exist_ok=True)
    for mod in OLD_MODULES:
        blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{a.ref}:tools/artpipe/{mod}.py"])
        (old_dir / f"{mod}.py").write_bytes(blob)

    cases = _collect_cases(vroot)
    (out / "cases.json").write_text(json.dumps(cases, indent=1) + "\n", encoding="utf-8")

    runs = {}
    for side, prefix in (("old", [str(old_dir)]), ("new", [])):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(prefix + [str(ROOT / "tools/artpipe")])}
        subprocess.run(
            [sys.executable, __file__, "--driver", str(out / "cases.json"), str(out / f"{side}.json")],
            check=True,
            env=env,
            cwd=ROOT,
        )
        runs[side] = json.loads((out / f"{side}.json").read_text(encoding="utf-8"))

    keys = sorted(set(runs["old"]["hashes"]) | set(runs["new"]["hashes"]))
    diff_keys = [k for k in keys if runs["old"]["hashes"].get(k) != runs["new"]["hashes"].get(k)]
    by_group = {}
    for k in keys:
        g = k.split(":")[0]
        by_group.setdefault(g, [0, 0])
        by_group[g][0] += 1
        by_group[g][1] += int(k in diff_keys)

    old_w3c = list(runs["old"]["w3c_err"].values())
    new_w3c = list(runs["new"]["w3c_err"].values())
    summary = {
        "ref": a.ref,
        "calls": len(keys),
        "identical": len(keys) - len(diff_keys),
        "different": diff_keys,
        "by_group": {g: {"calls": n, "different": d} for g, (n, d) in sorted(by_group.items())},
        "semitransparent_w3c_error": {
            "cases": len(old_w3c),
            "old_max_level": max((r["max"] for r in old_w3c), default=0),
            "old_mean_mae": round(sum(r["mae"] for r in old_w3c) / max(1, len(old_w3c)), 5),
            "new_max_level": max((r["max"] for r in new_w3c), default=0),
            "new_mean_mae": round(sum(r["mae"] for r in new_w3c) / max(1, len(new_w3c)), 5),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
