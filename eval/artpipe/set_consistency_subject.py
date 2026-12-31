"""Subject-set consistency bench: same subject in several poses against a batch with one foreign member.

Inputs come from a Klein job that renders each reference character in 4 prompts (`references` conditioning),
so each reference gives one subject batch whose members share the subject and differ in pose.
Batches of 3: clean = 3 renders of one subject. Planted = 2 of one subject + 1 render of another subject.
The planted foreign member is split into another style (easy) and the same style (hard).
Measure: weakest member (lowest mean cosine to the other members) of DINOv3 CLS (identity) features.
Threshold = the value that fails 10% of clean batches. Rule: catch >= 90%.

Usage: python -I eval/artpipe/set_consistency_subject.py --home RUNTIME_HOME --run RUN_DIR --meta meta.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import model_tuner  # noqa: E402
import set_consistency as sc  # noqa: E402
import style_encoders as se  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--run", required=True, help="run directory holding <step>/pass-01.png")
    ap.add_argument("--meta", required=True)
    args = ap.parse_args()
    home = Path(args.home).resolve()
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    run = Path(args.run)
    meta = [m for m in meta if (run / m["step"] / "pass-01.png").is_file()]
    paths = [run / m["step"] / "pass-01.png" for m in meta]
    feats = model_tuner._extract_features_subprocess(paths, home)
    cls = np.stack([f["cls"] for f in feats]).astype(np.float64)
    subj = sorted({m["subject"] for m in meta})
    idx = {s: [i for i, m in enumerate(meta) if m["subject"] == s] for s in subj}
    style_of = {m["subject"]: m["style"] for m in meta}
    clean = [list(c) for s in subj for c in itertools.combinations(idx[s], 3)]
    planted = {"other_style": [], "same_style": []}
    for a in subj:
        for b in subj:
            if a == b:
                continue
            kind = "same_style" if style_of[a] == style_of[b] else "other_style"
            for pair in itertools.combinations(idx[a], 2):
                for j in idx[b]:
                    planted[kind].append([*pair, j])
    c = np.array([sc.weakest_member(cls[i]) for i in clean])
    thr = float(np.sort(c)[int(0.10 * len(c))])  # at most 10% of clean batches fall strictly below
    out = {"schema": "artpipe.set_consistency_subject/1", "subjects": len(subj), "renders": len(meta),
           "clean_sets": len(clean), "threshold": round(thr, 5), "clean_false_fail": round(float(np.mean(c < thr)), 4),
           "clean_mean": round(float(c.mean()), 4), "rule": "catch >= 0.90 at clean false-fail <= 0.10"}
    for k, sets in planted.items():
        p = np.array([sc.weakest_member(cls[i]) for i in sets])
        out[k] = {"sets": len(sets), "catch": round(float(np.mean(p < thr)), 4), "planted_mean": round(float(p.mean()), 4)}
    dst = home / "output/tuning/r5/set_consistency_subject.json"
    dst.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
