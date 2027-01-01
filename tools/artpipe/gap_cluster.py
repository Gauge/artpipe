"""Cluster, name and compare the gap corpus against our own images (numpy only; embeddings from gap_embed.py).

    python gap_cluster.py map [--root DIR] [-k 48]     # clusters.json: members, labels, names, coverage by our images

Per cluster: size, popularity weight share, lexicon labels (style, subject, genre), zero-shot SigLIP names (style and subject
phrases against the centroid), distinctive prompt words, base-model mix, example ids (nearest to the centroid and heaviest),
and coverage by our own images (bench renders, validation sets, Civitai-derived tuning references): nearest-neighbour
similarity of each member to those images, against the same statistic for a random draw of corpus images of the same size.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import gap_embed

STYLE_PHRASES = [
    "a photograph", "a cinematic film still", "a dark moody dramatic scene", "an anime illustration", "a manga page in black and white",
    "a chibi character", "pixel art", "a watercolor painting", "an oil painting", "a traditional ink wash painting",
    "a pencil sketch", "black and white line art", "a flat vector illustration", "a 3d render", "a stylized cartoon 3d render",
    "an isometric low poly render", "stained glass art", "a clay or papercraft miniature", "a retro synthwave poster",
    "a surreal abstract artwork", "a digital concept art painting", "a poster with typography", "a pop art graphic",
    "a sticker design", "a comic book panel", "a children's storybook illustration", "a macro photograph", "a product photograph",
    "a fashion editorial photograph", "a 3d character render", "a tattoo flash design", "a logo design", "an icon set",
    "a seamless pattern", "a fantasy book cover painting", "a studio portrait photograph", "a vintage photograph",
    "a gothic dark fantasy painting", "a cyberpunk neon city scene", "a cute kawaii illustration", "a realistic anime style painting",
    "a semi-realistic digital painting", "an impressionist painting", "an art nouveau illustration", "a ukiyo-e print",
    "a low-poly game asset", "a game ui screenshot", "a sprite sheet", "a mecha robot illustration", "an architectural visualization",
]
SUBJECT_PHRASES = [
    "a portrait of a woman", "a portrait of a man", "a full body character", "a group of people", "a couple", "a fantasy warrior",
    "an elf or fairy", "a witch or wizard", "a demon or angel", "a robot or cyborg", "a cat", "a dog", "a bird", "a horse",
    "a wolf or fox", "a dragon", "a monster", "an alien", "a ghost or skeleton", "a car", "a spaceship", "a motorcycle",
    "a giant mecha", "a castle", "a city street at night", "a village", "an interior room", "a cozy cafe", "a forest",
    "a mountain landscape", "an ocean or beach", "a desert", "a snowy winter scene", "a space nebula", "a flower bouquet",
    "a garden", "a mushroom", "a food dish", "a dessert or cake", "a drink or cocktail", "a sword or weapon", "jewelry",
    "a potion or magic item", "furniture", "a perfume bottle or product", "a toy or figurine", "a poster with text",
    "a book cover", "a logo or emblem", "a pattern or texture", "an abstract shape composition", "a mandala", "a map",
    "a user interface screen", "a game character sprite", "a tile or terrain", "a school classroom", "a sports scene",
    "a musician or dancer", "a warrior on horseback", "a mermaid or underwater scene", "a steampunk machine", "a tarot card",
]
STOP = set("the a an and of in on with to at for by from is are as it its this that his her their very high quality best masterpiece "
           "detailed intricate highly 8k 4k hd uhd absurdres newest score_9 score_8_up score_7_up score_6_up score_5_up source_anime "
           "amazing lighting background beautiful solo looking viewer lora up up_up".split())


def words(prompt: str) -> set[str]:
    t = re.sub(r"<[^>]*>", " ", prompt.lower())
    t = re.sub(r"[^a-z0-9' _-]+", " ", t).replace("_", " ")
    return {w for w in re.findall(r"[a-z][a-z0-9'-]{2,}", t) if w not in STOP}


def load(root: Path):
    rows = [json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("file")]
    ids = json.loads((root / "embeddings/ids.json").read_text())
    by = {r["id"]: r for r in rows}
    rows = [by[i] for i in ids]
    e = np.load(root / "embeddings/siglip.npy").astype(np.float32)
    return rows, e


def nn_sim(a: np.ndarray, b: np.ndarray, exclude_self: bool = False) -> np.ndarray:
    s = a @ b.T
    if exclude_self:
        np.fill_diagonal(s, -1)
    return s.max(1)


def cmd_map(root: Path, k: int, init: Path | None) -> None:
    rows, e = load(root)
    n = len(rows)
    start = None
    if init is not None:
        # Warm start from an earlier map's centroids so cluster numbers (and the names given to them) stay aligned.
        old = json.loads(init.read_text())
        start = np.array([c["centroid"] for c in old["clusters"]], dtype=np.float32)
        k = len(start)
    lab, cen = gap_embed.kmeans(e, k, init=start)
    w = np.array([r["weight"] for r in rows], dtype=np.float64)
    # Popularity share: log(1 + reaction weight). Raw counts would let a few 20k-reaction images from the oldest families
    # outweigh hundreds of 300-reaction images of recent ones; the log keeps rank and damps that.
    pw = np.log1p(w)
    pw /= pw.sum()
    # Our images.
    b_idx = json.loads((root / "bench/index.json").read_text())
    be = np.load(root / "bench/siglip.npy").astype(np.float32)
    bgroups = np.array(b_idx["groups"])
    rng = np.random.default_rng(5)
    # Reference: the same statistic from a random draw of corpus images the size of our bench set (a bench that sampled the
    # corpus' own distribution would look like this).
    draw = rng.choice(n, size=min(len(be), n // 2), replace=False)
    mask = np.ones(n, bool)
    mask[draw] = False
    nn_ours = nn_sim(e, be)
    nn_ref = np.full(n, np.nan)
    nn_ref[mask] = nn_sim(e[mask], e[draw])
    # Text names.
    ts = gap_embed.embed_texts(STYLE_PHRASES, threads=8)
    tj = gap_embed.embed_texts(SUBJECT_PHRASES, threads=8)
    df: Counter = Counter()
    wsets = [words(r["prompt"]) for r in rows]
    for ws in wsets:
        df.update(ws)
    clusters = []
    for j in range(k):
        mem = np.where(lab == j)[0]
        if not len(mem):
            continue
        c = cen[j]
        sims_c = e[mem] @ c
        near = mem[np.argsort(-sims_c)[:8]]
        heavy = mem[np.argsort(-pw[mem])[:8]]
        zs = ts @ c
        zj = tj @ c
        cw = Counter()
        for i in mem:
            cw.update(wsets[i])
        dist = sorted(((cw[t] / len(mem)) / (df[t] / n) * math.log(1 + cw[t]), t) for t in cw if cw[t] >= max(3, 0.06 * len(mem)))
        top_words = [t for _, t in dist[::-1][:10]]
        fam = Counter(rows[i]["family"] for i in mem)
        sty = Counter(rows[i]["style"] for i in mem)
        sub = Counter(rows[i]["subject"] for i in mem)
        gen = Counter(rows[i]["genre"] for i in mem)
        # Coverage by group of our images.
        cov = {}
        for g in sorted(set(bgroups)):
            cov[g] = float(np.median(nn_sim(e[mem], be[bgroups == g])))
        ref = nn_ref[mem][~np.isnan(nn_ref[mem])]
        clusters.append({
            "cluster": j, "n": int(len(mem)), "centroid": [round(float(v), 5) for v in c], "weight_share": float(pw[mem].sum()),
            "style_zero_shot": [STYLE_PHRASES[i] for i in np.argsort(-zs)[:3]],
            "subject_zero_shot": [SUBJECT_PHRASES[i] for i in np.argsort(-zj)[:3]],
            "style_lex": sty.most_common(3), "subject_lex": sub.most_common(3), "genre_lex": gen.most_common(2),
            "families": fam.most_common(4), "words": top_words,
            "cohesion": float(sims_c.mean()),
            "ours_nn_median": float(np.median(nn_ours[mem])), "ref_nn_median": float(np.median(ref)) if len(ref) else None,
            "ours_nn_p20": float(np.percentile(nn_ours[mem], 20)),
            "cov_by_group": cov,
            "near_ids": [rows[i]["id"] for i in near], "heavy_ids": [rows[i]["id"] for i in heavy],
            "members": [rows[i]["id"] for i in mem],
        })
    clusters.sort(key=lambda c: -c["weight_share"])
    out = {"k": k, "n": n, "bench_images": int(len(be)), "bench_groups": dict(Counter(bgroups.tolist())),
           "overall_ours_nn_median": float(np.median(nn_ours)), "overall_ref_nn_median": float(np.nanmedian(nn_ref)),
           "clusters": clusters}
    (root / "clusters.json").write_text(json.dumps(out, indent=1))
    (root / "assign.json").write_text(json.dumps({"ids": [r["id"] for r in rows], "label": lab.tolist(),
                                                  "ours_nn": nn_ours.tolist(), "pw": pw.tolist()}))
    print(f"k={k} n={n} ours_nn_median={out['overall_ours_nn_median']:.3f} ref={out['overall_ref_nn_median']:.3f}")
    for c in clusters:
        print(f"{c['cluster']:>2} n={c['n']:>3} w={c['weight_share']:.3f} ours={c['ours_nn_median']:.3f} ref={c['ref_nn_median'] or 0:.3f} "
              f"{c['style_zero_shot'][0]} | {c['subject_zero_shot'][0]} | {c['families'][0][0]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["map"])
    ap.add_argument("--root", default=gap_embed.DEFAULT_ROOT)
    ap.add_argument("-k", type=int, default=48)
    ap.add_argument("--init", help="clusters.json of an earlier map: warm-start from its centroids")
    a = ap.parse_args()
    cmd_map(Path(a.root), a.k, Path(a.init) if a.init else None)


if __name__ == "__main__":
    main()
