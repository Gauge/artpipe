"""Prove migrated segment callers give the same masks as their pre-segment copies on main.

The model is replaced by one deterministic stub predictor built from the known-answer composites,
so the comparison isolates the code that moved into `segment.py` (phrase lists, instance selection,
over/under separation, carving, label images, phrase maps, item picking and unnamed regions).
The stub returns, per phrase, the matching truth masks at high scores plus a dilated duplicate
scored 0.48 (between the 0.45 and 0.50 thresholds in use), a split copy and a low-score speck, so
threshold, instance and carving differences all show up as hash differences.

    python eval/artpipe/blocks/segment/legacy.py [--ref main] [--limit N] [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
OLD_MODULES = ("element_masks", "refbrief_intake", "refbrief_steps", "refbrief_check")


def _h(x) -> str:
    import numpy as np

    if isinstance(x, (bytes, bytearray)):
        return hashlib.sha256(x).hexdigest()[:16]
    if isinstance(x, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes() + str(x.shape).encode() + str(x.dtype).encode()).hexdigest()[:16]
    if isinstance(x, (list, tuple)):
        return _h("|".join(_h(v) for v in x).encode())
    if isinstance(x, dict):
        return _h("|".join(f"{k}={_h(v)}" for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))).encode())
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _stub_predictor(truth_by_image: dict):
    """predictor(pil_rgb, phrases) -> [(scores, masks)] from known part masks (same contract as SAM 3)."""
    import numpy as np
    from scipy import ndimage

    def predict(pil_img, phrases):
        key = (pil_img.size, hashlib.sha256(pil_img.tobytes()).hexdigest()[:16])
        parts = truth_by_image[key]
        out = []
        for ph in phrases:
            words = set(ph.lower().replace("_", " ").split())
            hits = [p for p in parts if ph.lower() in p["phrases"] or words & set(p["id"].replace("_", " ").split())]
            scores, masks = [], []
            for k, p in enumerate(hits):
                m = p["mask"]
                scores.append(0.93 - 0.05 * k)
                masks.append(m)
                scores.append(0.48)
                masks.append(ndimage.binary_dilation(m, iterations=3))
                ys, xs = np.nonzero(m)
                if xs.size:
                    left = m.copy()
                    left[:, int(np.median(xs)):] = False
                    scores.append(0.61)
                    masks.append(left)
            speck = np.zeros(pil_img.size[::-1], bool)
            speck[2:6, 2:6] = True
            scores.append(0.2)
            masks.append(speck)
            order = np.argsort(-np.asarray(scores), kind="stable")
            out.append(([float(scores[i]) for i in order], [masks[i] for i in order]))
        return out

    return predict


def driver(cases_json: str, out_json: str, work: str):
    """Run every migrated caller once (old or new modules come first on sys.path)."""
    import numpy as np
    from PIL import Image

    cases = json.loads(Path(cases_json).read_text())
    truth_by_image = {}
    for c in cases:
        with Image.open(c["image"]) as im:
            rgba = np.asarray(im.convert("RGBA"))
        a = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = (rgba[..., :3] * a + 255.0 * (1 - a)).round().astype(np.uint8) if int(rgba[..., 3].min()) < 250 else rgba[..., :3]
        pil = Image.fromarray(np.ascontiguousarray(rgb), "RGB")
        parts = []
        for p in c["parts"]:
            with Image.open(p["mask"]) as mi:
                parts.append({"id": p["id"], "phrases": [s.lower() for s in p["phrases"]], "mask": np.asarray(mi.convert("L")) >= 128})
        truth_by_image[(pil.size, hashlib.sha256(pil.tobytes()).hexdigest()[:16])] = parts
    predictor = _stub_predictor(truth_by_image)
    work = Path(work)
    res = {}

    import element_masks

    for carve in (False, True):
        batch = []
        for i, c in enumerate(cases):
            els = [{"id": p["id"], "desc": p["phrases"][0], "side": "center"} for p in c["parts"]]
            els += [{"id": "two_" + p["id"], "desc": "two " + p["phrases"][-1], "side": "center"} for p in c["parts"][:1]]
            batch.append({"image": c["image"], "view": "front", "yaw": 0, "out": str(work / f"em{int(carve)}" / str(i)),
                          "stem": "v", "elements": els})
        docs = element_masks.run_sam3_batch(batch, predictor=predictor, carve_overlaps=carve)
        for i, (entry, doc) in enumerate(zip(batch, docs)):
            masks = {e["name"]: np.asarray(Image.open(Path(entry["out"]) / e["mask"])) for e in doc["elements"]}
            labels = np.asarray(Image.open(Path(entry["out"]) / "v_labels.png"))
            meta = [{k: e.get(k) for k in ("name", "type", "side", "phrase", "scores", "id", "mask", "overlapped")}
                    for e in doc["elements"]]
            res[f"element_masks/carve={carve}/{cases[i]['id']}"] = {"masks": _h(masks), "labels": _h(labels), "meta": meta,
                                                                   "n": len(doc["elements"])}

    import refbrief_check
    import refbrief_steps

    jobs = {(c["id"], "front"): (c["image"], {p["id"]: p["phrases"][:2] for p in c["parts"]}) for c in cases}
    sc_steps: dict = {}
    steps_fn = getattr(refbrief_steps, "run_masks", None) or getattr(refbrief_steps, "sam3_masks", None)
    import inspect

    sig = inspect.signature(steps_fn)
    if "scores" in sig.parameters:
        maps = steps_fn(jobs, work / "steps", predictor=predictor, scores=sc_steps)
    else:
        maps = steps_fn(jobs, work / "steps", predictor=predictor)
    for k, v in maps.items():
        res[f"refbrief_steps/{k[0]}"] = {"masks": _h(v), "scores": _h(sc_steps.get(k, {}))}
    cmaps = refbrief_check.sam3_masks({c["id"]: (c["image"], {p["id"]: p["phrases"][:2] for p in c["parts"]}) for c in cases},
                                      work / "check", predictor=predictor)
    for k, v in cmaps.items():
        res[f"refbrief_check/{k}"] = {"masks": _h(v)}

    import refbrief_intake as ri

    words = list(ri.OUTFIT_WORDS + ri.ACCESSORY_WORDS + ri.PROP_WORDS)
    for i, c in enumerate(cases):
        with Image.open(c["image"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        found, scores = {}, {}
        masks = [p for p in truth_by_image.values()][i]
        fg = np.zeros(rgb.shape[:2], bool)
        for j, p in enumerate(masks):
            fg |= p["mask"]
            w = words[(i * 3 + j) % len(words)]
            found[w] = p["mask"] | found.get(w, np.zeros_like(fg))
            scores[w] = 0.35 + 0.6 * ((i + 2 * j) % 7) / 6
        # A near-duplicate under another word, to exercise the same-item and same-colour rules.
        if masks:
            w2 = words[(i * 3 + 7) % len(words)]
            found[w2] = masks[0]["mask"]
            scores[w2] = 0.5
        picked = ri.pick_items(found, scores, int(fg.sum()), rgb=rgb, height=rgb.shape[0])
        res[f"refbrief_intake.pick_items/{c['id']}"] = {k: _h(v) for k, v in picked.items()}
        claimed = [p["mask"] for p in masks[: max(1, len(masks) // 2)]]
        regions = ri.unnamed_regions(fg, claimed, rgb=rgb,
                                     hand_points=[(rgb.shape[1] // 2, rgb.shape[0] // 2)],
                                     candidates={p["id"]: p["mask"] for p in masks}, background=[255, 255, 255])
        res[f"refbrief_intake.unnamed_regions/{c['id']}"] = _h(regions)
    Path(out_json).write_text(json.dumps(res, indent=1, sort_keys=True))


def _collect(limit: int | None) -> list[dict]:
    sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
    import harness

    cases = []
    for c in harness.load_cases(sets={"segment_composites"}):
        truth_path = c.get("files", {}).get("truth_meta")
        if not truth_path:
            continue
        truth = json.loads(Path(truth_path).read_text())
        cases.append({"id": c["id"], "image": c["image"],
                      "parts": [{"id": p["id"], "phrases": p["phrases"], "mask": c["masks"][p["id"]]} for p in truth["parts"]]})
    return cases[:limit] if limit else cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="main")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(ROOT / "output/blocks/segment/legacy"))
    ap.add_argument("--driver", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.driver:
        return driver(*a.driver)
    cases = _collect(a.limit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory(prefix="seg_legacy_") as tmp:
        tmp = Path(tmp)
        (tmp / "cases.json").write_text(json.dumps(cases))
        old_dir = tmp / "old"
        old_dir.mkdir()
        for mod in OLD_MODULES:
            blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{a.ref}:tools/artpipe/{mod}.py"])
            (old_dir / f"{mod}.py").write_bytes(blob)
        for side, first in (("old", old_dir), ("new", None)):
            path = [str(p) for p in (first, ROOT / "tools/artpipe") if p]
            code = (f"import sys; sys.path[:0] = {path!r}; sys.argv = ['legacy.py']; "
                    f"import runpy; m = runpy.run_path({str(Path(__file__))!r}); "
                    f"m['driver']({str(tmp / 'cases.json')!r}, {str(tmp / (side + '.json'))!r}, {str(tmp / side)!r})")
            subprocess.run([sys.executable, "-I", "-c", code], check=True)
            results[side] = json.loads((tmp / f"{side}.json").read_text())
    keys = sorted(set(results["old"]) | set(results["new"]))
    diff = [k for k in keys if results["old"].get(k) != results["new"].get(k)]
    by_caller: dict = {}
    for k in keys:
        caller = k.split("/")[0] + ("/" + k.split("/")[1] if k.startswith("element_masks") else "")
        row = by_caller.setdefault(caller, {"n": 0, "identical": 0})
        row["n"] += 1
        row["identical"] += int(k not in diff)
    doc = {"ref": a.ref, "cases": len(cases), "compared": len(keys), "identical": len(keys) - len(diff),
           "by_caller": by_caller, "differences": [{"key": k, "old": results["old"].get(k), "new": results["new"].get(k)} for k in diff]}
    (out / "parity.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in ("ref", "cases", "compared", "identical", "by_caller")}, indent=1))
    print("differences:", [d["key"] for d in doc["differences"]][:20])
    return 0 if not diff else 1


if __name__ == "__main__":
    raise SystemExit(main())
