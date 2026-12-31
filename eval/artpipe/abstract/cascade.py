"""Experiment 3: the cascade estimate. Fast diagnostics first, then a vision model only on the top-ranked tiles at full resolution.

Inputs: the r12 labels, coverage rows from coverage.py and `./art inspect --diag` output per style.
Coverage of a finding by a tile selection: a local finding (box <= 25% of the image) needs at least half of its box inside the
selected tiles; a global finding (whole-image softness, washes) is visible in any part of it, so it counts as covered when the
selection holds at least 20% of its box. Fast diagnostics are reported as a stage of their own and get no coverage credit.
Cost model (stated, not measured): image tokens = pixels / 28^2 (14 px patches merged 2x2, the Qwen-VL family; 32^2 for 16 px
patches gives the same ratios). Full review = the whole image at native resolution, one call. Cascade = a 384 px overview plus the
selected tiles at native resolution, one call. The ratio is what matters; enlarging crops scales both sides alike.

Usage: python -I cascade.py --labels LABELS.jsonl --cov COV_DIR --diag DIAG_DIR --out OUT.md
"""
from __future__ import annotations

import argparse, glob, json
from collections import defaultdict
from pathlib import Path

import numpy as np

TOK = 28 * 28
OVERVIEW = 384
TARGETS = [0.8, 0.9, 0.95]
ORDERS = ["learned", "mean(subject,edges)", "subject>edges", "edges", "subject", "depth", "sal_sr", "centre", "random"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--cov", required=True); ap.add_argument("--diag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {}
    for l in open(a.labels):
        r = json.loads(l); rows[r["path"]] = r
    by_id = {r["id"]: r for r in rows.values()}
    # ---- stage A: fast diagnostics
    flagged, nfind = {}, {}
    for f in glob.glob(str(Path(a.diag) / "diag_*.json")):
        d = json.loads(Path(f).read_text())
        for res in d["results"]:
            r = rows.get(res["image"])
            if r is None:
                continue
            fs = [x for x in res["findings"] if x.get("kind") in ("fact", "outside_range")]
            flagged[r["id"]] = bool(fs); nfind[r["id"]] = [x.get("metric") or x.get("fact") or x.get("name") for x in fs]
    lines = ["## Stage A: fast diagnostics on the labelled images", ""]
    def ext(f):
        return (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])
    cats = {"clean": [], "flawed, local only": [], "with a global finding": [], "with a major global finding": []}
    for i, r in by_id.items():
        if i not in flagged:
            continue
        if r["clean"]:
            cats["clean"].append(i)
        elif any(ext(f) > 0.25 for f in r["findings"]):
            cats["with a global finding"].append(i)
            if any(ext(f) > 0.25 and f["severity"] == "major" for f in r["findings"]):
                cats["with a major global finding"].append(i)
        else:
            cats["flawed, local only"].append(i)
    lines += ["| images | n | reported by fast diagnostics |", "|---|---|---|"]
    for k, ids in cats.items():
        lines.append(f"| {k} | {len(ids)} | {sum(flagged[i] for i in ids)} ({100*np.mean([flagged[i] for i in ids]) if ids else 0:.0f}%) |")
    per_style = defaultdict(lambda: [0, 0, 0, 0])
    for i, r in by_id.items():
        if i in flagged:
            s = per_style[r["style"]]
            if r["clean"]:
                s[0] += 1; s[1] += flagged[i]
            else:
                s[2] += 1; s[3] += flagged[i]
    lines += ["", "| style | clean reported | flawed reported |", "|---|---|---|"]
    for st, (c, cf, b, bf) in sorted(per_style.items()):
        lines.append(f"| {st} | {cf}/{c} | {bf}/{b} |")
    metric_counts = defaultdict(lambda: [0, 0])
    for i, ms in nfind.items():
        for m in set(ms):
            metric_counts[m][0 if by_id[i]["clean"] else 1] += 1
    lines += ["", "Metrics reported (clean images / flawed images): " + ", ".join(f"{m} {c}/{b}" for m, (c, b) in sorted(metric_counts.items(), key=lambda kv: -sum(kv[1])))]
    # ---- stage C: tile budget needed per coverage target
    recs = defaultdict(dict)     # (order) -> {(id, finding index, budget): frac}
    fidx = defaultdict(int)
    seen = {}
    for l in open(Path(a.cov) / "coverage_rows.jsonl"):
        x = json.loads(l)
        if x["sel"] != "tile" or x["order"] not in ORDERS:
            continue
        key = (x["id"], x["order"], x["budget"])
        k = seen.get(key, 0); seen[key] = k + 1
        recs[x["order"]][(x["id"], k, x["budget"])] = (x["frac"], x["severity"], x["extent"])
    budgets = sorted({b for (_, _, b) in next(iter(recs.values()))})
    def cov_at(order, b, subset, use_diag):
        hits = []
        for (i, k, bb), (frac, sev, ex) in recs[order].items():
            if bb != b or not subset(sev, ex):
                continue
            if ex == "global":
                hits.append(frac >= 0.2 or (use_diag and flagged.get(i, False)))
            else:
                hits.append(frac >= 0.5)
        return float(np.mean(hits)) if hits else None
    subsets = {"all findings": lambda s, e: True, "major findings": lambda s, e: s == "major", "local findings": lambda s, e: e == "local",
               "local major": lambda s, e: e == "local" and s == "major"}
    lines += ["", "## Stage C: share of image area the vision model must see, per coverage target (8x8 tiles, family-held-out orderings)", "",
              "Global findings count as covered when the tiles hold 20% of their box.", ""]
    lines.append("| findings | ordering | " + " | ".join(f"area for {int(t*100)}%" for t in TARGETS) + " | covered at 25% / 50% area |")
    lines.append("|---|---|" + "---|" * (len(TARGETS) + 1))
    best = {}
    for sname, sf in subsets.items():
        for order in ORDERS:
            curve = [(b, cov_at(order, b, sf, False)) for b in budgets]
            need = []
            for t in TARGETS:
                bb = next((b for b, c in curve if c is not None and c >= t), 1.0)
                need.append(bb)
            best.setdefault(sname, {})[order] = need
            c25 = dict(curve).get(0.25); c50 = dict(curve).get(0.5)
            lines.append(f"| {sname} | {order} | " + " | ".join(f"{n*100:.0f}%" for n in need) + f" | {c25*100:.0f}% / {c50*100:.0f}% |")
    # ---- savings
    sizes = [tuple(r["size"]) for r in by_id.values()]
    px = np.mean([w * h for w, h in sizes])
    ov = np.mean([(OVERVIEW * OVERVIEW * min(w, h) / max(w, h)) for w, h in sizes])
    lines += ["", "## Expected vision-model savings at equal flaw coverage", "",
              f"Mean image {px/1e6:.2f} MP = {px/TOK:.0f} image tokens at native resolution; a {OVERVIEW} px overview adds {ov/TOK:.0f} tokens.", "",
              "| target | findings | ordering | area sent | pixels saved | tokens per image (full -> cascade) | tokens saved |", "|---|---|---|---|---|---|---|"]
    for sname in subsets:
        for t_i, t in enumerate(TARGETS):
            order = min(ORDERS[:-1], key=lambda o: best[sname][o][t_i])
            b = best[sname][order][t_i]
            full = px / TOK; casc = (ov + b * px) / TOK
            lines.append(f"| {int(t*100)}% | {sname} | {order} | {b*100:.0f}% | {100*(1-b):.0f}% | {full:.0f} -> {casc:.0f} | {100*(1-casc/full):.0f}% |")
    txt = "\n".join(lines)
    Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
