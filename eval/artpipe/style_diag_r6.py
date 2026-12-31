"""Round 6 diagnosis: which styles and pairs fail the pairwise "same style?" rule, per encoder.

Reads the style-encoder cache (`style_encoders.py`, `style_encoders_r5.py`). For each encoder it picks the
similarity threshold that rejects 10% of same-style pairs, then lists, per style pair, the share of
different-style pairs that are wrongly accepted, and per style the share of same-style pairs that fall below.
Also measures the effect of subject: same-style-different-subject similarity against different-style-same-subject.

Usage: python -I eval/artpipe/style_diag_r6.py --home RUNTIME_HOME
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe")); sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_encoders as se  # noqa: E402


def load(home):
    rows, _ = se._images(home / "data/artpipe/civitai/style_exemplars/manifest.json")
    h_rows, _ = se._held_out(home, ["objects", "scenes", "chars"], {r["style"] for r in rows})
    feats = {}
    for f in sorted((home / "output/tuning/style_encoder_cache").glob("*_186.npz")):
        with np.load(f) as z:
            feats.update({k[2:]: z[k] for k in z.files if k.startswith("f_")})
    return rows, h_rows, feats


def diag(x, styles, subjects, ff=0.10):
    x = se._unit(x); sim = x @ x.T
    iu = np.triu_indices(len(x), 1); s = sim[iu]
    st = np.array(styles); sb = np.array(subjects)
    a, b = st[iu[0]], st[iu[1]]
    same = a == b
    thr = float(np.quantile(s[same], ff))
    names = sorted(set(styles))
    per_style_ff = {n: round(float(np.mean(s[same & (a == n)] < thr)), 3) for n in names}
    pair_accept = {}
    for i, n in enumerate(names):
        for m in names[i + 1:]:
            mk = ((a == n) & (b == m)) | ((a == m) & (b == n))
            pair_accept[f"{n}|{m}"] = round(float(np.mean(s[mk] >= thr)), 3)
    sub_same = sb[iu[0]] == sb[iu[1]]
    return {"thr": round(thr, 4), "per_style_false_fail": per_style_ff,
            "pair_false_match_worst": dict(sorted(pair_accept.items(), key=lambda kv: -kv[1])[:8]),
            "pair_false_match_mean": round(float(np.mean(list(pair_accept.values()))), 3),
            "mean_sim": {"same_style_same_subject": round(float(s[same & sub_same].mean()), 3) if (same & sub_same).any() else None,
                         "same_style_diff_subject": round(float(s[same & ~sub_same].mean()), 3),
                         "diff_style_same_subject": round(float(s[~same & sub_same].mean()), 3) if (~same & sub_same).any() else None,
                         "diff_style_diff_subject": round(float(s[~same & ~sub_same].mean()), 3)}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True)
    home = Path(ap.parse_args().home)
    rows, h_rows, feats = load(home)
    n = len(rows)
    out = {}
    for name, x in feats.items():
        if name in ("gram_vgg19",):
            x = x  # large, still fine
        out[name] = {"exemplars": diag(x[:n], [r["style"] for r in rows], [r["subject"] for r in rows]),
                     "held_out": diag(x[n:], [r["style"] for r in h_rows], [r["subject"] for r in h_rows])}
    p = home / "output/tuning/r6/diagnosis.json"; p.write_text(json.dumps(out, indent=1))
    for name in ("csd_style", "siglip_so400m"):
        for k in ("exemplars", "held_out"):
            d = out[name][k]; print(name, k, "thr", d["thr"], "meanFM", d["pair_false_match_mean"]); print("  FF per style", d["per_style_false_fail"]); print("  worst", d["pair_false_match_worst"]); print("  sims", d["mean_sim"])
main()
