"""Set consistency bench: does a measure tell a consistent batch from one with a planted odd member?

A batch is consistent when every member agrees with the others (same subject, or same style). The measure
is the weakest member: the lowest mean cosine of one member to the other members. A batch fails when that
falls below a threshold. The threshold is the value that fails 10% of clean batches; the bench then reports
the share of planted batches (one member swapped for an image of a different class) that fail.
Rule: catch >= 90% at <= 10% clean false-fail.

Style batches: 4 images of one style, subjects mixed (chars, objects, scenes), against 3 + 1 of another style.
Sources: the held-out validation probes (`data/artpipe/validation/{objects,scenes,chars}`, style known by
construction) and the Civitai style exemplars (labels from tags, noisier). Features come from the style-encoder
cache written by `style_encoders.py` and `style_encoders_r5.py`.

Usage: python -I eval/artpipe/set_consistency.py --home RUNTIME_HOME
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_encoders as se  # noqa: E402


def weakest_member(x: np.ndarray) -> float:
    """Lowest mean cosine of one member to the others (x: members x dims)."""
    x = se._unit(x)
    sim = x @ x.T
    n = len(x)
    return float(((sim.sum(1) - 1.0) / (n - 1)).min())


def make_sets(labels: list[str], size: int, n: int, seed: int) -> tuple[list[list[int]], list[list[int]]]:
    rng = np.random.default_rng(seed)
    lab = np.array(labels)
    names = sorted(set(labels))
    pools = {s: np.where(lab == s)[0] for s in names}
    ok = [s for s in names if len(pools[s]) >= size]
    clean, planted = [], []
    for _ in range(n):
        s = ok[rng.integers(len(ok))]
        clean.append(list(rng.choice(pools[s], size, replace=False)))
        s2 = ok[rng.integers(len(ok))]
        o = [t for t in names if t != s2 and len(pools[t])]
        t = o[rng.integers(len(o))]
        planted.append(list(rng.choice(pools[s2], size - 1, replace=False)) + [int(rng.choice(pools[t]))])
    return clean, planted


def decide(x: np.ndarray, clean: list[list[int]], planted: list[list[int]], ff: float = 0.10) -> dict:
    c = np.array([weakest_member(x[i]) for i in clean])
    p = np.array([weakest_member(x[i]) for i in planted])
    thr = float(np.quantile(c, ff))
    return {"threshold": round(thr, 5), "clean_false_fail": round(float(np.mean(c < thr)), 4),
            "catch": round(float(np.mean(p < thr)), 4), "clean_mean": round(float(c.mean()), 4),
            "planted_mean": round(float(p.mean()), 4), "sets": len(clean)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--size", type=int, default=4)
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    home = Path(args.home).resolve()
    rows, _ = se._images(home / "data/artpipe/civitai/style_exemplars/manifest.json")
    h_rows, _ = se._held_out(home, ["objects", "scenes", "chars"], {r["style"] for r in rows})
    n_ex = len(rows)
    ex_styles = [r["style"] for r in rows]
    h_styles = [r["style"] for r in h_rows]
    feats = {}
    for f in sorted((home / "output/tuning/style_encoder_cache").glob("*_186.npz")):
        with np.load(f) as z:
            for k in z.files:
                if k.startswith("f_"):
                    feats[k[2:]] = z[k]
    out = {"schema": "artpipe.set_consistency_bench/1", "size": args.size, "rule": "catch >= 0.90 at clean false-fail <= 0.10",
           "style_sets": {}}
    for set_name, labels, sl in (("held_out_validation", h_styles, slice(n_ex, None)), ("civitai_exemplars", ex_styles, slice(0, n_ex))):
        clean, planted = make_sets(labels, args.size, args.n, seed=17)
        out["style_sets"][set_name] = {name: decide(x[sl], clean, planted) for name, x in feats.items()}
    p = home / "output/tuning/r5/set_consistency_style.json"
    p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for sn, d in out["style_sets"].items():
        print(sn)
        for k, v in sorted(d.items(), key=lambda kv: -kv[1]["catch"]):
            print(f"  {k:22s} catch {v['catch']:.3f} false-fail {v['clean_false_fail']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
