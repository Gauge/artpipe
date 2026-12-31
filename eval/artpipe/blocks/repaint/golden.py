"""Migration proof for the repaint block: run the callers that moved into tools/artpipe/repaint.py on two
source trees (main and this branch) with a stub ComfyUI renderer, and compare every submitted graph
(normalised JSON hash) and every output file (bytes). The stub returns a deterministic image derived from
the graph's first loaded image, so CPU pre- and post-processing (crop, scale, paste, finish) is compared
end to end. Inline code that moved into repaint functions (maskparts paste, portraitset paste, refset hand
pass and arms edit) is compared against main's original snippet on the same inputs.

    python -I eval/artpipe/blocks/repaint/golden.py --tree MAIN_ROOT --out main.json
    python -I eval/artpipe/blocks/repaint/golden.py --tree . --out branch.json
    python -I eval/artpipe/blocks/repaint/golden.py --compare main.json branch.json
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path


def _norm(obj, roots):
    if isinstance(obj, dict):
        return {k: _norm(v, roots) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_norm(v, roots) for v in obj]
    if isinstance(obj, str):
        for r, tag in roots:
            obj = obj.replace(r, tag)
        return obj
    return obj


def _digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _images(np, Image, tmp: Path):
    rng = np.random.default_rng(7)
    h, w = 192, 160
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack([(90 + 60 * np.sin(xx / 9)) % 256, (120 + 50 * np.cos(yy / 7)) % 256,
                    (40 + xx + yy) % 256], -1).astype(np.uint8)
    rgb = np.clip(rgb.astype(int) + rng.integers(-6, 7, rgb.shape), 0, 255).astype(np.uint8)
    alpha = np.full((h, w), 255, np.uint8)
    alpha[:, :18] = 0
    alpha[:, 18:30] = np.linspace(0, 255, 12).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(tmp / "src.png")
    Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(tmp / "src_rgba.png")
    m = np.zeros((h, w), np.uint8)
    m[60:130, 50:120] = 255
    Image.fromarray(m, "L").save(tmp / "mask.png")
    return rgb, alpha, m


def _stub(np, Image, out: Path, log: list):
    def render(graph):
        log.append(graph)
        loads = [n["inputs"]["image"] for n in graph.values()
                 if n["class_type"] == "LoadImage" and "mask" not in str(n["inputs"]["image"]).lower()]
        w = h = None
        for n in graph.values():
            if n["class_type"] in ("EmptyFlux2LatentImage", "EmptySD3LatentImage", "EmptyLatentImage"):
                w, h = int(n["inputs"]["width"]), int(n["inputs"]["height"])
        src = next((p for p in loads if Path(p).is_file()), None)
        if src:
            with Image.open(src) as im:
                im = im.convert("RGB")
                arr = np.asarray(im.resize((w, h), Image.Resampling.BILINEAR) if w else im, np.int16)
        else:
            arr = np.full((h or 128, w or 128, 3), 120, np.int16)
        arr = np.clip(arr + np.array([14, -9, 11]), 0, 255).astype(np.uint8)
        p = out / f"render-{len(log):02d}.png"
        Image.fromarray(arr, "RGB").save(p)
        return p
    return render


def scenarios(tree: Path) -> dict:
    sys.path.insert(0, str(tree / "tools/artpipe"))
    import numpy as np
    from PIL import Image
    import visual

    results = {"_module": str(Path(visual.__file__).resolve().relative_to(tree))}
    with tempfile.TemporaryDirectory(prefix="rp-golden-") as td:
        tmp = Path(td)
        _images(np, Image, tmp)
        resolve = lambda p: Path(p) if Path(p).is_absolute() else tmp / p
        jobs = {
            "repair_inpaint_sdxl": {"kind": "inpaint", "engine": "sdxl", "input": "src.png", "mask": "mask.png",
                                    "prompt": "p", "seed": 5},
            "repair_inpaint_rgba": {"kind": "inpaint", "engine": "sdxl", "input": "src_rgba.png", "mask": "mask.png",
                                    "prompt": "p", "seed": 5},
            "repair_outpaint_sdxl": {"kind": "outpaint", "engine": "sdxl", "input": "src.png", "pad": [48, 0, 32, 16],
                                     "feather": 12, "overlap": 4, "prompt": "p", "seed": 5},
            "repair_img2img_mask": {"kind": "img2img", "engine": "sdxl", "input": "src.png", "mask": "mask.png",
                                    "denoise": 0.5, "prompt": "p", "seed": 5},
            "repair_inpaint_zimage": {"kind": "inpaint", "engine": "zimage", "input": "src.png", "mask": "mask.png",
                                      "prompt": "p", "seed": 5},
            "edit_mask_klein": {"kind": "edit", "engine": "klein", "input": "src_rgba.png", "mask": "mask.png",
                                "feather": 4, "prompt": "p", "seed": 5},
            "crop_inpaint_sdxl": {"kind": "inpaint", "engine": "sdxl", "input": "src.png", "mask": "mask.png",
                                  "crop_context": 0.5, "feather": 6, "prompt": "p", "seed": 5},
            "crop_edit_klein": {"kind": "edit", "engine": "klein", "input": "src_rgba.png", "mask": "mask.png",
                                "crop_context": 0.4, "feather": 6, "keep_backdrop": 10, "match_edge": 6,
                                "prompt": "p", "seed": 5},
            "crop_inpaint_ramp_sdxl": {"kind": "inpaint", "engine": "sdxl", "input": "src_rgba.png", "mask": "mask.png",
                                       "crop_context": 0.6, "ramp": 10, "keep_backdrop": 8, "prompt": "p", "seed": 5},
        }
        for name, job in jobs.items():
            dest = tmp / name
            dest.mkdir()
            log = []
            try:
                out = visual.visual(dict(job, id=name), dest, resolve, _stub(np, Image, dest, log))
                results[name] = _record(name, dest, tmp, log, out)
            except Exception as exc:  # recorded, so the comparison shows it
                results[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        results.update(_refset_scenarios(tree, tmp, np, Image))
    return results


def _record(name, dest, tmp, log, out):
    files = {p.relative_to(dest).as_posix(): _digest(p.read_bytes())
             for p in sorted(dest.rglob("*")) if p.is_file() and p.suffix == ".png" and not p.name.startswith("render-")}
    roots = [(str(dest), "<dest>"), (str(tmp), "<tmp>")]
    return {"graphs": [_digest(json.dumps(_norm(g, roots), sort_keys=True).encode()) for g in log],
            "output": _digest(Path(out).read_bytes()), "files": files}


def _refset_scenarios(tree, tmp, np, Image):
    """refset hand pass (capability `_hand_pass`, hand boxes fixed) and the arms edit (main: inline visual job;
    branch: `repaint.run_arms_repaint`)."""
    import importlib
    import refset
    import visual

    mod = importlib.import_module("capabilities.refset.run")
    assert Path(mod.__file__).resolve().is_relative_to(tree.resolve())
    big = np.asarray(Image.open(tmp / "src.png").convert("RGB").resize((400, 480)))
    Image.fromarray(big).save(tmp / "figure.png")
    hm = np.zeros((1024, 1024), bool)
    hm[300:760, 280:720] = True
    patches = {"l": ((40, 200, 160, 320), hm), "r": ((240, 210, 352, 322), hm[::-1])}
    refset.hand_patches = lambda record, height_px, side_px=1024: patches
    out = {}
    for name in ("refset_hand_pass", "refset_arms_edit"):
        dest = tmp / name
        dest.mkdir()
        log = []
        render = _stub(np, Image, dest, log)
        resolve = lambda p: Path(p)
        try:
            if name == "refset_hand_pass":
                res = mod._hand_pass(tmp / "figure.png", {}, 400.0, 9, dest, resolve, render, engine="klein")
            else:
                arms = {"input": str(tmp / "src_rgba.png"), "skeleton": str(tmp / "src.png"), "mask": str(tmp / "mask.png")}
                work = dest / "w"
                try:
                    import repaint
                    run_arms = getattr(repaint, "run_arms_repaint", None)
                except ImportError:
                    run_arms = None
                if run_arms:
                    res = run_arms(arms, (160, 192), 9, mod.ARMS_PROMPT, work, resolve, render, engine="klein", feather=4)
                else:
                    job = {"kind": "edit", "engine": "klein", "seed": 9, "input": arms["input"],
                           "references": [arms["skeleton"]], "mask": arms["mask"], "size": [160, 192], "feather": 4,
                           "prompt": mod.ARMS_PROMPT}
                    work.mkdir(exist_ok=True)
                    res = visual.visual(job, work, resolve, render)
            out[name] = _record(name, dest, tmp, log, res)
        except Exception as exc:
            out[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    return out


def cpu_equivalence(tree: Path) -> dict:
    """Main's inline snippets (copied verbatim from 843470a) against the repaint functions that replaced them."""
    sys.path.insert(0, str(tree / "tools/artpipe"))
    import numpy as np
    from PIL import Image, ImageFilter
    import repaint

    rng = np.random.default_rng(11)
    out = {}
    worst = {}
    for t in range(8):
        h, w = 90 + 7 * t, 120 + 5 * t
        layer = Image.fromarray(rng.integers(0, 256, (h, w, 4), dtype=np.uint8), "RGBA")
        # maskparts paints with an RGB inpaint result converted to RGBA (opaque) and a binary ring
        painted = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB").convert("RGBA")
        ring = Image.fromarray(((rng.random((h, w)) < 0.4) * 255).astype(np.uint8), "L")
        # maskparts: layer.paste(painted, mask=ring) (binary ring) -> repaint.paste_layer(preserve_alpha=False)
        old = layer.copy()
        old.paste(painted, mask=ring)
        new = repaint.paste_layer(layer, painted, ring, preserve_alpha=False)
        # maskparts then sets layer alpha to the visible mask; compare RGB where the ring is set, and RGBA.
        worst["maskparts_paste_rgba"] = max(worst.get("maskparts_paste_rgba", 0),
                                            int(np.abs(np.asarray(old, int) - np.asarray(new, int)).max()))
        # portraitset: fresh = resize(raw); fresh.putalpha(alpha); final = Image.composite(fresh, source, mask)
        source = Image.fromarray(rng.integers(0, 256, (h, w, 4), dtype=np.uint8), "RGBA")
        alpha = source.getchannel("A")
        mask = Image.fromarray(rng.integers(0, 256, (h, w), dtype=np.uint8), "L")
        outside = np.asarray(mask) == 0
        raw = Image.fromarray(rng.integers(0, 256, (h + 9, w + 13, 3), dtype=np.uint8), "RGB")
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "raw.png"
            raw.save(rp)
            fresh = raw.convert("RGBA").resize(source.size, Image.Resampling.LANCZOS)
            fresh.putalpha(alpha)
            old_final = Image.composite(fresh, source, mask)
            old_blink = fresh.copy()
            old_blink.putalpha(mask)
            drift = lambda a, b, o: {"changed": int((np.asarray(a) != np.asarray(b)).any(-1)[o].sum())}
            final, _, _ = repaint.portraitset_paste(source, rp, mask, alpha=alpha, outside=outside,
                                                    dest_file=Path(td) / "f.png", blink_dest=Path(td) / "b.png",
                                                    drift_fn=drift)
            with Image.open(Path(td) / "b.png") as nb:
                new_blink = nb.convert("RGBA")
        worst["portraitset_final"] = max(worst.get("portraitset_final", 0),
                                         int(np.abs(np.asarray(old_final, int) - np.asarray(final.convert("RGBA"), int)).max()))
        worst["portraitset_blink"] = max(worst.get("portraitset_blink", 0),
                                         int(np.abs(np.asarray(old_blink, int) - np.asarray(new_blink, int)).max()))
        # refset.paste_patch (main): LANCZOS resize of patch and mask, GaussianBlur(feather), paste with mask
        img = Image.fromarray(rng.integers(0, 256, (300, 260, 3), dtype=np.uint8), "RGB")
        patch = Image.fromarray(rng.integers(0, 256, (1024, 1024, 3), dtype=np.uint8), "RGB")
        box = (40 + t, 60, 40 + t + 96 + 4 * t, 60 + 96 + 4 * t)
        hmask = rng.random((1024, 1024)) < 0.5
        size = (box[2] - box[0], box[3] - box[1])
        small = patch.convert(img.mode).resize(size, Image.Resampling.LANCZOS)
        m = Image.fromarray((hmask * 255).astype("uint8")).resize(size, Image.Resampling.LANCZOS)
        m = m.filter(ImageFilter.GaussianBlur(6))
        old_p = img.copy()
        old_p.paste(small, box[:2], m)
        new_p = repaint.paste_patch(img, patch, box, hmask, feather=6)
        worst["refset_paste_patch"] = max(worst.get("refset_paste_patch", 0),
                                          int(np.abs(np.asarray(old_p, int) - np.asarray(new_p, int)).max()))
    out["max_abs_level_difference"] = worst
    return out


def compare(a: dict, b: dict) -> dict:
    rows, same = {}, 0
    for name in sorted(set(a["scenarios"]) | set(b["scenarios"])):
        x, y = a["scenarios"].get(name), b["scenarios"].get(name)
        ok = x is not None and y is not None and "error" not in x and x.get("graphs") == y.get("graphs") \
            and x.get("output") == y.get("output")
        diff_files = sorted(k for k in set((x or {}).get("files", {})) & set((y or {}).get("files", {}))
                            if x["files"][k] != y["files"][k]) if x and y and "files" in x and "files" in y else []
        rows[name] = {"identical_graphs_and_output": ok, "graphs": len((x or {}).get("graphs", [])),
                      "differing_files": diff_files, "errors": [v.get("error") for v in (x, y) if v and "error" in v]}
        same += ok
    cpu = b.get("cpu", {}).get("max_abs_level_difference", {})
    return {"scenarios_identical": f"{same}/{len(rows)}", "scenarios": rows, "cpu_max_abs_level_difference": cpu}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree")
    ap.add_argument("--out")
    ap.add_argument("--cpu", action="store_true", help="also run the inline-snippet equivalence (branch tree)")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        print(json.dumps(compare(*(json.loads(Path(p).read_text()) for p in a.compare)), indent=1))
    else:
        tree = Path(a.tree).resolve()
        sc = scenarios(tree)
        doc = {"tree": str(tree), "module": sc.pop("_module"), "scenarios": sc}
        if a.cpu:
            doc["cpu"] = cpu_equivalence(tree)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps({k: ("error" in v) for k, v in doc["scenarios"].items()}))
