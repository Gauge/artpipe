"""Round 6: write the SigLIP match constants (`workflows/artpipe/tuning/siglip_match.json`).

Centre = mean raw SigLIP so400m image embedding of the 192 controlled Klein style-set images (24 generic subjects x 8 styles;
ours, no caller or third-party image). Thresholds = the `q` quantile, over the 8 render conditions (4 plain poses + close-up,
forest, back view, running), of (a) the cosine of a render to its own reference and (b) the weakest-member score of batches
of 3 renders of one subject from 3 different conditions. Usage: python -I eval/artpipe/siglip_constants_r6.py --home HOME [--q 0.05]
"""
from __future__ import annotations

import argparse, itertools, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import confirm_eval_r6 as Cx  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--q", type=float, default=0.05)
    a = ap.parse_args(); home = Path(a.home)
    k = "siglip_so400m"
    mu = Cx.cache(home, "style")[k].mean(0)
    meta1 = json.loads((home / "output/tuning/r5/consistency/meta.json").read_text()); meta2 = json.loads((home / "output/tuning/r6/meta_confirm.json").read_text())
    refs = sorted(p.stem for p in (home / "output/tuning/r5/consistency/inputs").glob("*.png"))
    R = np.concatenate([Cx.prep(Cx.cache(home, "ident")[k], mu), Cx.prep(Cx.cache(home, "confirm")[k], mu)]); RF = Cx.prep(Cx.cache(home, "refs")[k], mu)
    subj = [m["subject"] for m in meta1 + meta2]; cond = [m["prompt"] for m in meta1 + meta2]
    own = np.array([refs.index(s) for s in subj]); o = (R @ RF.T)[np.arange(len(R)), own]
    S = R @ R.T; vals = []
    for s in sorted(set(subj)):
        ids = [i for i, x in enumerate(subj) if x == s]
        for c in itertools.combinations(ids, 3):
            if len({cond[i] for i in c}) == 3:
                m = S[np.ix_(c, c)]; vals.append(float(((m.sum(1) - np.diag(m)) / 2).min()))
    doc = {"schema": "artpipe.siglip_match/1", "model": "google/siglip-so400m-patch14-384", "model_dir": "models/siglip-so400m-patch14-384-9fdffc5",
           "centre_source": "mean raw image embedding of 192 Klein-generated generic style-set images", "quantile": a.q,
           "match_min_cosine": round(float(np.quantile(o, a.q)), 4), "set_min_member_cosine": round(float(np.quantile(vals, a.q)), 4),
           "n_own_pairs": int(len(o)), "n_clean_batches": len(vals), "centre": [round(float(v), 5) for v in mu]}
    out = ROOT / "workflows/artpipe/tuning/siglip_match.json"; out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print({k: v for k, v in doc.items() if k != "centre"})


if __name__ == "__main__":
    main()
