"""Round 13 phases D and E: agreement voting over views, prompts and models, and operating points.

Every run row is one "unit" look at one image: (model, variant, prompt). Findings (boxes already in 0-1 of the original)
from all units of an image are clustered by place; a cluster's support is the number of distinct units in it, its
confidence support / units that looked. A flaw counts as caught at threshold t when a cluster with support >= t holds a
finding that confirms it (vision_r13.finding_hits, evidence checked). On clean controls every cluster at or above t is a
false finding.

Usage:
  python -I vision_r13_agree.py --set set.json --run MODEL=FILE[,FILE] ... [--units variant,prompt,model]
      [--variants v1,v2] [--prompts p1,p2] [--items split.json:test] [--min-sev 1] [--out summary.json]
      [--search orig,small,contrast,... --items split.json:dev --max-clean 0.15,0.3]   pick views on dev, report test
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402

from vision_findings import cluster  # noqa: E402

ORACLE_VARIANTS = ("zoom",)
ORACLE_PROMPTS = ("fx_crop", "fx_region", "fx_typehint")


def family(variant: str) -> str:
    return variant if variant.startswith("g_") or variant == "orig" else variant.split("_")[0]


def load(runs: dict[str, list[str]]) -> list[dict]:
    """rows {model, item, variant, prompt, findings}; the last non-error row per (model, rid) wins."""
    out = {}
    for model, paths in runs.items():
        for p in paths:
            for line in Path(p).read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("error"):
                    continue
                item = r.get("item") or r.get("id")
                var = r.get("variant") if "item" in r else "orig"
                pid = r.get("prompt_id") or "neutral"
                rid = r.get("rid") or f"{item}:{var}:{pid}"
                out[(model, rid)] = {"model": model, "item": item, "variant": var or "orig", "prompt": pid, "secs": r.get("secs"),
                                     "findings": [f for f in r.get("findings") or [] if f.get("box")]}
    return list(out.values())


def evaluate(rows: list[dict], looks: list[dict], unit_of, thresholds=(1, 2, 3, 4, 5), min_sev: int = 1,
             classes: dict[str, float] | None = None, items: set[str] | None = None) -> dict:
    """catch and false rates per support threshold. classes: weight per flaw class (0 drops the class, a lenient user)."""
    by_item = defaultdict(list)
    for lk in looks:
        by_item[lk["item"]].append(lk)
    res = {}
    clusters = {}
    nunits = {}
    for e in rows:
        if items and e["id"] not in items:
            continue
        ls = by_item.get(e["id"], [])
        if not ls:
            continue
        clusters[e["id"]] = cluster(ls, unit_of)
        nunits[e["id"]] = len({unit_of(lk) for lk in ls})
    for t in thresholds:
        caught = total = 0.0
        per_class = defaultdict(lambda: [0, 0])
        false_n = clean_flagged = clean_n = 0
        for e in rows:
            if e["id"] not in clusters:
                continue
            cl = [c for c in clusters[e["id"]] if c["support"] >= t and c["severity"] >= min_sev]
            if e["role"] == "clean":
                clean_n += 1
                false_n += len(cl)
                clean_flagged += bool(cl)
                continue
            for fl in e["flaws"]:
                w = (classes or {}).get(fl.get("class"), 1.0)
                if not w:
                    continue
                hit = any(V.finding_hits(f, fl) for c in cl for _, f in c["members"])
                caught += w * hit; total += w
                per_class[fl.get("class")][0] += hit; per_class[fl.get("class")][1] += 1
        res[str(t)] = {"caught": round(caught, 2), "flaws": round(total, 2), "catch": round(caught / total, 3) if total else None,
                       "by_class": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_class.items())},
                       "clean_flagged": f"{clean_flagged}/{clean_n}", "false_per_clean": round(false_n / clean_n, 2) if clean_n else None}
    units = sorted(set(nunits.values()))
    secs = defaultdict(float)
    for lk in looks:
        if lk["item"] in clusters and lk.get("secs"):
            secs[lk["item"]] += lk["secs"]
    per_img = sorted(secs.values())
    return {"units_per_image": units, "model_seconds_per_image_median": round(per_img[len(per_img) // 2], 1) if per_img else None,
            "by_threshold": res}


def select(looks: list[dict], variants=None, prompts=None, models=None, blind_only=False) -> list[dict]:
    out = []
    for lk in looks:
        if variants and family(lk["variant"]) not in variants and lk["variant"] not in variants:
            continue
        if prompts and lk["prompt"] not in prompts:
            continue
        if models and lk["model"] not in models:
            continue
        if blind_only and (family(lk["variant"]) in ORACLE_VARIANTS or lk["prompt"] in ORACLE_PROMPTS):
            continue
        out.append(lk)
    return out


def search(rows: list[dict], looks: list[dict], views: list[str], dev: set[str], test: set[str],
           max_clean: float = 0.15, min_size: int = 1, sevs=(1,)) -> dict:
    """pick a view subset and support threshold on the dev split (most flaws caught with at most max_clean of the clean
    images flagged, ties to fewer views), then report the pick on the held-out test split and on all images. sevs: minimum
    cluster severities to try as part of the pick."""
    from itertools import combinations
    best = None
    for n in range(min_size, len(views) + 1):
        for sub in combinations(views, n):
            ls = [lk for lk in looks if family(lk["variant"]) in sub]
            for sev in sevs:
                r = evaluate(rows, ls, unit_fn("model,variant,prompt"), thresholds=tuple(range(1, n + 1)), items=dev, min_sev=sev)
                for t, v in r["by_threshold"].items():
                    k, m = (int(x) for x in v["clean_flagged"].split("/"))
                    if not m or k / m > max_clean:  # a subset that never looked at the clean images cannot be judged
                        continue
                    key = (v["caught"], -v["false_per_clean"], -n, -sev)
                    if best is None or key > best[0]:
                        best = (key, sub, int(t), v, sev)
    if best is None:
        return {"pick": None}
    _, sub, t, v, sev = best
    ls = [lk for lk in looks if family(lk["variant"]) in sub]
    out = {"pick": {"views": list(sub), "threshold": t, "min_sev": sev, "max_clean": max_clean}, "dev": v}
    for name, it in (("test", test), ("all", None)):
        r = evaluate(rows, ls, unit_fn("model,variant,prompt"), thresholds=(t,), items=it, min_sev=sev)
        out[name] = r["by_threshold"][str(t)]
        out[name]["model_seconds_per_image_median"] = r["model_seconds_per_image_median"]
    return out


def confirm_score(rows: list[dict], requests: list[dict], answers: list[dict]) -> dict:
    """cross-model confirmation: each request carries one proposed finding (model A); the answer (model B, zoomed crop) keeps
    it when it returns any finding. Per proposal prompt: flaws caught before and after, proposals on labelled flaws kept,
    false proposals (clean images; flawed images away from every labelled flaw) removed, clean images flagged before/after."""
    ent = {e["id"]: e for e in rows}
    ans = {a["rid"]: a for a in answers if not a.get("error")}
    res = {}
    for q in requests:
        a = ans.get(q["rid"])
        e = ent.get(q["item"])
        if a is None or e is None:
            continue
        p = q["proposal"]
        r = res.setdefault(p["prompt"], {"asked": 0, "true_kept": 0, "true": 0, "false_removed": 0, "false": 0,
                                        "caught_before": set(), "caught_after": set(), "clean_before": set(), "clean_after": set(), "secs": 0.0})
        keep = bool(a.get("findings"))
        r["asked"] += 1; r["secs"] += a.get("secs") or 0.0
        hits = [k for k, fl in enumerate(e["flaws"]) if V.finding_hits(p["finding"], fl)]
        if hits:
            r["true"] += 1; r["true_kept"] += keep
            for k in hits:
                r["caught_before"].add((e["id"], k))
                if keep:
                    r["caught_after"].add((e["id"], k))
        else:
            r["false"] += 1; r["false_removed"] += not keep
            if e["role"] == "clean":
                r["clean_before"].add(e["id"])
                if keep:
                    r["clean_after"].add(e["id"])
    nclean = sum(e["role"] == "clean" for e in rows)
    out = {}
    for k, r in res.items():
        out[k] = {"asked": r["asked"], "flaws_caught_before": len(r["caught_before"]), "flaws_caught_after": len(r["caught_after"]),
                  "true_proposals_kept": f"{r['true_kept']}/{r['true']}", "false_proposals_removed": f"{r['false_removed']}/{r['false']}",
                  "clean_flagged_before": f"{len(r['clean_before'])}/{nclean}", "clean_flagged_after": f"{len(r['clean_after'])}/{nclean}",
                  "confirm_seconds_per_proposal": round(r["secs"] / r["asked"], 1) if r["asked"] else None}
    return out


def unit_fn(spec: str):
    keys = [k for k in spec.split(",") if k]
    return lambda lk: tuple(lk[k] for k in keys)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--units", default="model,variant,prompt")
    ap.add_argument("--variants", default="")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--models", default="")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--items", default="", help="split.json:dev or split.json:test")
    ap.add_argument("--min-sev", type=int, default=1)
    ap.add_argument("--drop-class", default="", help="lenient user: classes to ignore, e.g. design")
    ap.add_argument("--search", default="", help="views to search over (pick on --items dev split, report on test)")
    ap.add_argument("--max-clean", default="0.15", help="search: comma list of clean-flag limits on dev")
    ap.add_argument("--search-sev", default="1", help="search: minimum severities to try, e.g. 1,2,3")
    ap.add_argument("--confirm", default="", help="REQUESTS.json,ANSWERS.jsonl: score a cross-model confirmation run")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.confirm:
        rq, an = a.confirm.split(",")
        res = confirm_score(V.load_set(a.set), json.loads(Path(rq).read_text()),
                            [json.loads(x) for x in Path(an).read_text().splitlines() if x.strip()])
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    runs = {}
    for spec in a.run:
        m, paths = spec.split("=", 1)
        runs.setdefault(m, []).extend(paths.split(","))
    rows = V.load_set(a.set)
    looks = select(load(runs), [x for x in a.variants.split(",") if x] or None, [x for x in a.prompts.split(",") if x] or None,
                   [x for x in a.models.split(",") if x] or None, a.blind)
    items = None
    if a.items:
        f, _, part = a.items.partition(":")
        items = set(json.loads(Path(f).read_text())[part])
    classes = {c: 0.0 for c in a.drop_class.split(",") if c} or None
    if a.search:
        f, _, part = a.items.partition(":")
        sp = json.loads(Path(f).read_text())
        sevs = tuple(int(x) for x in a.search_sev.split(","))
        res = {mc: search(rows, looks, a.search.split(","), set(sp["dev"]), set(sp["test"]), float(mc), sevs=sevs)
               for mc in a.max_clean.split(",")}
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    res = evaluate(rows, looks, unit_fn(a.units), min_sev=a.min_sev, classes=classes, items=items)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
