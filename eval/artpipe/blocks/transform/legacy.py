"""Prove the migrated geometry callers give identical pixels to their pre-transform copies.

    python eval/artpipe/blocks/transform/legacy.py [--ref main] [--out output/blocks/transform/legacy]

The old modules are read from Git (`--ref`) into a private folder that shadows tools/artpipe in a child
process; the same driver then runs in a child with the current modules. Every call's output (arrays,
files, records) is hashed and the two hash lists are compared. element_transform is a measured
behaviour change (premultiplied alpha, continuous coordinates), reported separately with its measures.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OLD = ("visual", "refset", "design_views", "optical", "pose_edits", "element_crop", "element_transform", "pixelize")


def _h(x):
    import numpy as np
    if isinstance(x, (bytes, bytearray)):
        return hashlib.sha256(x).hexdigest()[:16]
    if isinstance(x, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes() + str(x.shape).encode() + str(x.dtype).encode()).hexdigest()[:16]
    if hasattr(x, "tobytes") and hasattr(x, "mode"):
        return hashlib.sha256(x.tobytes() + x.mode.encode() + str(x.size).encode()).hexdigest()[:16]
    if isinstance(x, (list, tuple)):
        return _h("|".join(_h(v) for v in x).encode())
    if isinstance(x, dict):
        return _h("|".join(f"{k}={_h(v)}" for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))).encode())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, (str, int, float, bool, type(None))):
        return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:16]
    raise TypeError(f"cannot hash {type(x).__name__} for identity")


def driver(cases_json, out_json):
    """Runs inside a child process with sys.path already set (old or new modules first)."""
    import numpy as np
    from PIL import Image

    cases = json.loads(Path(cases_json).read_text())
    res = {}

    def rec(key, fn):
        try:
            res[key] = _h(fn())
        except Exception as e:  # an exception must also match
            res[key] = f"error:{type(e).__name__}"  # the message text may differ

    import design_views
    import element_crop
    import optical
    import pixelize
    import pose_edits
    import refset
    import visual

    spec = {"defaults": {"figure_scale": 0.84, "ground_ratio": 0.95}}
    for c in cases["tiles"]:
        with Image.open(c) as im:
            im.load()
        rec(f"seam:{c}", lambda: visual.seam_metrics(im))
        rec(f"tileable:{c}", lambda: visual._make_tileable(im))
    for c in cases["alpha"]:
        with Image.open(c) as im:
            rgba = im.convert("RGBA")
        rec(f"trim:{c}", lambda: refset.trim_alpha(rgba.getchannel("A")))
        arr = np.asarray(rgba)
        for size, fig, gnd, ctr in (((832, 1216), 1020, 1155, 416), ((512, 512), 400, 490, 250), ((300, 180), 170, 175, 151)):
            for opaque in (False, True):
                rec(f"normalize:{c}:{size}:{opaque}", lambda: [
                    v if isinstance(v, np.ndarray) else v for v in design_views.normalize_figure(
                        arr, size, figure_height_px=fig, ground_y_px=gnd, center_x_px=ctr, cutout_opaque=opaque)])
        for scale in (None, 0.7, 2.5):
            rec(f"place:{c}:{scale}", lambda: list(refset.place_full_body(arr, (640, 960), spec, scale=scale)))
        with tempfile.TemporaryDirectory() as tmp:
            step = {"optical_sizes": [16, 48, {"size": 64, "inset": 4, "offset": [1, -2]}, {"size": 33, "inset": 2}]}
            def opt():
                optical.export(step, rgba, Path(tmp), lambda p: p)
                return [(f.name, f.read_bytes()) for f in sorted((Path(tmp) / "optical").iterdir())]
            rec(f"optical:{c}", opt)
    for c in cases["images"]:
        with Image.open(c) as im:
            src = im.convert("RGBA")
        w, h = src.size
        mask = Image.new("L", src.size, 0)
        mask.paste(255, (w // 3, h // 4, w // 3 + max(1, w // 5), h // 4 + max(1, h // 6)))
        with tempfile.TemporaryDirectory() as tmp:
            mp = Path(tmp) / "m.png"
            mask.save(mp)
            sp = Path(tmp) / "s.png"
            src.save(sp)
            for k, canvas in enumerate(({"box": [-20, -10, w // 2, h // 2 + 7]}, {"mask": str(mp), "context": 0.3},
                                        {"mask": str(mp), "context": 0.5, "square": True, "size": [96, 96]},
                                        {"box": [5, 5, w - 3, h + 40], "fill": "#203040"},
                                        {"box": [w // 4, -30, w, h], "square": True, "size": [128, 64]})):
                d = Path(tmp) / f"o{k}"
                d.mkdir()
                def run():
                    pose_edits.canvas({"kind": "edit", "input": str(sp), "canvas": canvas}, d, lambda p: p)
                    return [(d / "edited.png").read_bytes(), (d / "canvas.json").read_bytes()]
                rec(f"canvas:{c}:{k}", run)
        for ctx, minimum in ((0.0, 64), (0.4, 64), (1.5, 256), (0.2, 4000)):
            rec(f"box:{c}:{ctx}:{minimum}", lambda: element_crop.box(mask, ctx, minimum))
        rgb = src.convert("RGB")
        for win in ((-30, -20, w // 2, h // 2), (w - 50, h - 40, w + 30, h + 25), (10, 10, 60, 50),
                    (-5, -5, w + 5, h + 5), (w // 3, h // 3, w // 3 + 2 * w, h // 3 + 40)):
            for im_, nm in ((src, "rgba"), (rgb, "rgb")):
                rec(f"cropwin:{c}:{win}:{nm}", lambda: list(element_crop._crop_clamped_or_padded(im_, *win)) + [
                    list(element_crop._crop_clamped_or_padded(im_, *win, keep_box=(win[0] + 6, win[1] + 6,
                                                                                    win[0] + 20, win[1] + 20)))])
    for c in cases["pixel"]:
        with Image.open(c) as im:
            arr = np.asarray(im.convert("RGBA"))
        rec(f"pixelize:{c}", lambda: list(pixelize.pixelize_array(arr, colors=8)))
        rec(f"grid:{c}", lambda: pixelize.detect_grid(arr))
        truth = Path(c).with_name("truth.png")
        if truth.exists():  # known native sprite: pixels wrong after snapping (best placement, as the bench)
            t = np.asarray(Image.open(truth).convert("RGBA")).astype(int)
            got = pixelize.downscale_grid(arr, pixelize.detect_grid(arr)).astype(int)
            best = None
            if got.shape[0] >= t.shape[0] and got.shape[1] >= t.shape[1]:
                for oy in range(got.shape[0] - t.shape[0] + 1):
                    for ox in range(got.shape[1] - t.shape[1] + 1):
                        win = got[oy:oy + t.shape[0], ox:ox + t.shape[1]]
                        vis = (win[..., 3] > 0) | (t[..., 3] > 0)
                        n = int((np.abs(win - t).max(-1) > 0)[vis].sum())
                        best = n if best is None else min(best, n)
            res[f"_truth:{c}"] = best
    Path(out_json).write_text(json.dumps(res, indent=0, sort_keys=True))


def _cases(root):
    import glob
    v = Path(root)
    tiles = sorted(glob.glob(str(v / "tiles/cases/*.png"))) + sorted(glob.glob(str(v / "textures/cases/*/image.png"))) \
        + sorted(glob.glob(str(v / "scenes/cases/*/image.png")))[:8]
    alpha = sorted(glob.glob(str(v / "chars/cases/*/cutout.png"))) + sorted(glob.glob(str(v / "objects/cases/*/cutout.png"))) \
        + sorted(glob.glob(str(v / "pixelchars/cases/*/cutout.png"))) + sorted(glob.glob(str(v / "chars/cases/*/clean.png")))[:10]
    images = sorted(glob.glob(str(v / "chars/cases/*/clean.png")))[:12] + sorted(glob.glob(str(v / "objects/cases/*/image.png")))[:6] \
        + sorted(glob.glob(str(v / "synth/cases/*.png")))
    images = [p for p in images if "huge" not in p]
    pixel = sorted(glob.glob(str(v / "pixel/cases/*/image.png"))) + sorted(glob.glob(str(v / "pixelgen/cases/*/image.png")))
    return {"tiles": tiles, "alpha": alpha, "images": images, "pixel": pixel}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="main")
    ap.add_argument("--out", default=str(ROOT / "output/blocks/transform/legacy"))
    ap.add_argument("--driver", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.driver:
        return driver(*a.driver)
    sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
    import harness
    out = Path(a.out)
    old = out / "old"
    old.mkdir(parents=True, exist_ok=True)
    for m in OLD:
        src = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{a.ref}:tools/artpipe/{m}.py"])
        (old / f"{m}.py").write_bytes(src)
    cases = _cases(harness.validation_root())
    (out / "cases.json").write_text(json.dumps(cases, indent=1))
    results = {}
    for name, first in (("old", [str(old)]), ("new", [])):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(first + [str(ROOT / "tools/artpipe")])}
        subprocess.run([sys.executable, __file__, "--driver", str(out / "cases.json"), str(out / f"{name}.json")],
                       check=True, env=env, cwd=ROOT)
        results[name] = json.loads((out / f"{name}.json").read_text())
    truth = {side: {k: v for k, v in results[side].items() if k.startswith("_truth:")} for side in results}
    for side in results:
        results[side] = {k: v for k, v in results[side].items() if not k.startswith("_truth:")}
    keys = sorted(set(results["old"]) | set(results["new"]))
    diff = [k for k in keys if results["old"].get(k) != results["new"].get(k)]
    groups = {}
    for k in keys:
        g = k.split(":")[0]
        groups.setdefault(g, [0, 0])
        groups[g][0] += 1
        groups[g][1] += k in diff
    errors = sum(1 for k in keys if str(results["new"].get(k, "")).startswith("error"))
    summary = {"ref": a.ref, "calls": len(keys), "identical": len(keys) - len(diff), "different": diff,
               "by_group": {g: {"calls": n, "different": d} for g, (n, d) in groups.items()}, "errors_new": errors,
               "errors_old": sum(1 for k in keys if str(results["old"].get(k, "")).startswith("error")),
               "grid_truth": {side: {"cases": len(t), "exact": sum(1 for v in t.values() if v == 0),
                                     "wrong": {k.split("/")[-2]: v for k, v in t.items() if v != 0}}
                              for side, t in truth.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "different"} | {"different": diff[:20]}))


if __name__ == "__main__":
    main()
