"""Calibrate the intake item sweep (refbrief_intake.pick_items) against hand labels.

    python eval/artpipe/intake/item_sweep.py LABELS.json --out DIR [--reuse]

LABELS.json: {"views": {"NAME": {"image": "cut-out view PNG", "items": {"true item": ["accepted name", ...]},
                                  "optional": ["true item", ...]}}}
One SAM 3 batch runs every vocabulary phrase on every view (skipped with --reuse when DIR has the
masks). Then for each score threshold it reports recall (true items found under an accepted name),
precision (kept names that match a true item; a second name for the same item counts as an error)
and the misses. Writes DIR/results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import refbrief_intake as RI  # noqa: E402
import refbrief_steps as rs  # noqa: E402


def evaluate(picked: list[str], items: dict, optional=()) -> dict:
    hit, extra, used = [], [], set()
    for name in picked:
        true = next((t for t, ok in items.items() if name in ok and t not in used), None)
        if true:
            used.add(true)
            hit.append(name)
        elif any(name in ok for ok in items.values()):
            extra.append(name + " (second name)")
        else:
            extra.append(name)
    need = [t for t in items if t not in optional]
    return {"recall": round(sum(t in used for t in need) / max(1, len(need)), 3),
            "precision": round(len(hit) / max(1, len(picked)), 3), "missed": [t for t in need if t not in used],
            "wrong": extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--words", default="", help="extra phrases to score (comma-separated; reported, never picked)")
    a = ap.parse_args()
    lab = json.loads(Path(a.labels).read_text())["views"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    words = RI.OUTFIT_WORDS + RI.ACCESSORY_WORDS + RI.PROP_WORDS + RI.HINT_WORDS + tuple(
        w for w in a.words.split(",") if w)
    jobs = {(name, "v"): (Path(v["image"]), {w: [w] for w in words}) for name, v in lab.items()}
    cache = out / "scores.json"
    if a.reuse and cache.is_file():
        scores = {tuple(k.split("|")): v for k, v in json.loads(cache.read_text()).items()}
        masks = {}
        for (name, _v) in jobs:
            d = out / "extract" / name / "v" / "sam3"
            inv = json.loads((d / "el_inventory.json").read_text())
            found = {}
            for e in inv["elements"]:
                n = e["name"].rsplit("~", 1)[0]
                m = np.asarray(Image.open(d / e["mask"])) > 0
                found[n] = found.get(n, np.zeros_like(m)) | m
            masks[(name, "v")] = found
    else:
        scores = {}
        masks = rs.run_masks(jobs, out, scores=scores)
        cache.write_text(json.dumps({"|".join(k): v for k, v in scores.items()}, indent=1))
    res = {"thresholds": {}, "raw": {}}
    for name, v in lab.items():
        fg = np.asarray(Image.open(v["image"]).convert("RGBA"))[..., 3] >= 128
        res["raw"][name] = {w: round(s, 3) for w, s in sorted(scores.get((name, "v"), {}).items(), key=lambda x: -x[1])}
    for th in (0.3, 0.4, 0.5, 0.6, 0.7):
        RI.MIN_SCORE = th
        per = {}
        for name, v in lab.items():
            rgba = np.asarray(Image.open(v["image"]).convert("RGBA"))
            fg = rgba[..., 3] >= 128
            ys = np.nonzero(fg)[0]
            got = RI.pick_items({k: m & fg for k, m in masks.get((name, "v"), {}).items()}, scores.get((name, "v"), {}),
                                int(fg.sum()), rgb=rgba[..., :3], height=int(ys.max() - ys.min() + 1))
            ev = evaluate(got["outfit"] + got["accessories"], v["items"], v.get("optional", []))
            per[name] = dict(ev, picked=got["outfit"] + got["accessories"], merged=got["merged"],
                             dropped={k: d for k, d in got["dropped"].items() if not d.startswith("score")})
        res["thresholds"][str(th)] = {"recall": round(float(np.mean([p["recall"] for p in per.values()])), 3),
                                      "precision": round(float(np.mean([p["precision"] for p in per.values()])), 3),
                                      "views": per}
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: {"recall": v["recall"], "precision": v["precision"]} for k, v in res["thresholds"].items()}))


if __name__ == "__main__":
    main()
