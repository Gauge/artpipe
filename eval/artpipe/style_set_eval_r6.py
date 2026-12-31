"""Round 6 style set-consistency on a controlled set: 24 subjects (8 objects, 8 scenes, 8 characters) x 8 styles.

Every image is one subject in one style (style fixed by the prompt phrase, same phrases as the validation probes).
Subjects 0-3 of each class are the fit domain (thresholds, learned projections); subjects 4-7 are the test domain
(no subject is shared). Batches of 4: clean = one style, 4 different subjects; planted = 3 of one style and 1 of
another style (a different subject). Rule: catch >= 0.90 at clean false-fail <= 0.10 on the test domain.
`--mix within` forms batches inside one subject class, `--mix any` across classes.
Usage: python -I eval/artpipe/style_set_eval_r6.py --home HOME --cache NAME [--supervised]  (sklearn for --supervised)
"""
from __future__ import annotations

import argparse, re, itertools, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_lib_r6 as L  # noqa: E402


def load(home, name="style"):
    meta = json.loads((Path(home) / "output/tuning/r6/meta_style.json").read_text())
    feats = {}
    for f in sorted((Path(home) / "output/tuning/r6/cache").glob(f"{name}_*.npz")):
        with np.load(f) as z:
            feats.update({k[2:]: z[k] for k in z.files})
    return meta, feats


def make_batches(meta, idx, mix, n, seed, size=4, only=None):
    rng = np.random.default_rng(seed)
    idx = np.array(idx); sty = np.array([meta[i]["style"] for i in idx]); cls = np.array([meta[i]["cls"] for i in idx])
    sub = np.array([meta[i]["subject"] for i in idx]); styles = sorted(set(sty))
    clean, planted = [], []
    for _ in range(n):
        c = rng.choice(sorted(set(cls))) if mix == "within" else None
        pool = np.ones(len(idx), bool) if c is None else cls == c
        s = rng.choice(only if only else styles)
        cand = np.where(pool & (sty == s))[0]; subs = list(dict.fromkeys(sub[cand]))
        if len(subs) < size:
            continue
        pick = rng.choice(len(subs), size, replace=False)
        clean.append(([int(idx[cand[sub[cand] == subs[p]][0]]) for p in pick], s))
        t = rng.choice([x for x in styles if x != s])
        sub_in = [subs[p] for p in pick[: size - 1]]
        cand_t = np.where(pool & (sty == t) & ~np.isin(sub, sub_in))[0]
        planted.append(([int(idx[cand[sub[cand] == subs[p]][0]]) for p in pick[: size - 1]] + [int(idx[rng.choice(cand_t)])], (s, t)))
    return clean, planted


def run(sim, meta, mix, n=1000, ff=0.10):
    fit = [i for i, m in enumerate(meta) if int(re.search(r"(\d+)$", m["subject"]).group(1)) < 4]; test = [i for i, m in enumerate(meta) if int(re.search(r"(\d+)$", m["subject"]).group(1)) >= 4]

    def w(ids):
        s = sim[np.ix_(ids, ids)]; k = len(ids)
        return float(((s.sum(1) - np.diag(s)) / (k - 1)).min())

    cf, _ = make_batches(meta, fit, mix, n, 1)
    thr = float(np.quantile([w(b) for b, _ in cf], ff))
    ct, pt = make_batches(meta, test, mix, n, 2)
    c = np.array([w(b) for b, _ in ct]); p = np.array([w(b) for b, _ in pt])
    thr_o = float(np.quantile(c, ff))
    pair = {}
    for (b, (s, t)), v in zip(pt, p):
        pair.setdefault(f"{s}>{t}", []).append(v < thr)
    return {"thr": round(thr, 4), "clean_ff": round(float(np.mean(c < thr)), 3), "catch": round(float(np.mean(p < thr)), 3), "n_clean": len(c), "n_plant": len(p), "oracle_catch": round(float(np.mean(p < thr_o)), 3),
            "worst_planted_styles": dict(sorted(((k, round(float(np.mean(v)), 2)) for k, v in pair.items() if len(v) >= 5), key=lambda kv: kv[1])[:4])}


def sim_of(x, mu=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x.mean(1)
    x = x - (x.mean(0) if mu is None else mu)
    x = L.unit(x)
    return x @ x.T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--cache", default="style"); ap.add_argument("--out", default="style_set_eval.json")
    a = ap.parse_args()
    meta, feats = load(a.home, a.cache)
    res = {}
    for mix in ("within", "any"):
        for k, x in feats.items():
            res[f"{mix}:{k}"] = run(sim_of(x), meta, mix)
        sims = {k: sim_of(x) for k, x in feats.items()}
        for r in (2, 3):
            for combo in itertools.combinations(sims, r):
                res[f"{mix}:" + "+".join(combo)] = run(sum(sims[c] for c in combo) / r, meta, mix)
    (Path(a.home) / f"output/tuning/r6/{a.out}").write_text(json.dumps(res, indent=1))
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["catch"] + 3 * max(0, kv[1]["clean_ff"] - 0.1))[:25]:
        print(f"{k:60s} ff {v['clean_ff']:.2f} catch {v['catch']:.2f}  worst {v['worst_planted_styles']}")


if __name__ == "__main__":
    main()
