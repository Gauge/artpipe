"""Round 13 phase C2: run-to-run variance of one model viewing the same image many times.

Input: run files whose rows carry rid "ITEM:orig:repK" (vision_r13_ask with per-request seed and sampling).
Per image: per labelled flaw the mention rate (share of runs with a finding that confirms it, evidence checked) with a
Wilson 95% interval; per clean image the share of runs that flag anything. Findings across runs are clustered by place
(vision_r13_agree.cluster, one unit per run) so false findings get a mention rate too.
Spread: within-image variance of the per-run finding count against the between-image variance of its mean.
Votes: for n runs and a vote share tau, how often an n-run vote reaches the same decision as all runs (bootstrap).

  python -I vision_r13_repeat.py --set set.json --run FILE[,FILE] [--out summary.json] [--stage2 requests.json --runs 30]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402
import vision_r13_agree as G  # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def runs_by_item(paths: list[str]) -> dict[str, dict[str, list]]:
    """{item: {rep: findings}}; the last non-error row per rid wins"""
    out = defaultdict(dict)
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error"):
                continue
            rep = r["rid"].rsplit(":", 1)[1]
            out[r["item"]][rep] = [f for f in r.get("findings") or [] if f.get("box")]
    return out


def per_image(e: dict, reps: dict[str, list]) -> dict:
    n = len(reps)
    res = {"item": e["id"], "role": e["role"], "runs": n, "flaws": [], "false_clusters": []}
    counts = [len(fs) for fs in reps.values()]
    res["mean_findings"] = sum(counts) / n if n else 0
    res["var_findings"] = sum((c - res["mean_findings"]) ** 2 for c in counts) / (n - 1) if n > 1 else 0
    flagged = sum(1 for c in counts if c)
    res["flag_rate"] = flagged / n if n else 0
    res["flag_ci"] = wilson(flagged, n)
    for j, fl in enumerate(e["flaws"]):
        k = sum(1 for fs in reps.values() if any(V.finding_hits(f, fl) for f in fs))
        res["flaws"].append({"flaw": j, "class": fl.get("class"), "type": fl["type"], "rate": k / n if n else 0, "ci": wilson(k, n), "k": k})
    looks = [{"rep": r, "findings": fs} for r, fs in reps.items()]
    for c in G.cluster(looks, lambda lk: lk["rep"]):
        matches = any(V.finding_hits(f, fl) or G.same_place(f["box"], fl["region"]) for _, f in c["members"] for fl in e["flaws"])
        if not matches:
            res["false_clusters"].append({"box": [round(x, 3) for x in c["box"]], "rate": c["support"] / n, "units": sorted(c["units"]),
                                          "evidence": c["members"][0][1].get("evidence", "")[:120]})
    return res


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def vote_stability(per: list[dict], ns=(1, 3, 5, 9, 15), taus=(0.2, 0.34, 0.5), boots: int = 400, seed: int = 13) -> dict:
    """share of (flaw or false cluster) decisions where an n-run vote at share tau agrees with the all-runs decision;
    plus expected catch and false clusters per clean image at that vote."""
    rnd = random.Random(seed)
    out = {}
    for tau in taus:
        for n in ns:
            agree = tot = 0
            catch = []
            false_clean = []
            for im in per:
                N = im["runs"]
                if N < n:
                    continue
                units = []      # (truth_rate, kind) where kind = flaw or false
                for f in im["flaws"]:
                    units.append((f["rate"], "flaw"))
                for c in im["false_clusters"]:
                    units.append((c["rate"], "false"))
                for rate, kind in units:
                    full = rate >= tau
                    k_tot = round(rate * N)
                    hits = 0
                    for _ in range(boots):
                        # draw n runs without replacement from N with k_tot positives
                        sample = rnd.sample(range(N), n)
                        k = sum(1 for s in sample if s < k_tot)
                        v = k / n >= tau
                        agree += (v == full); tot += 1
                        hits += v
                    if kind == "flaw":
                        catch.append(hits / boots)
                    elif im["role"] == "clean":
                        false_clean.append(hits / boots)
            nclean = sum(1 for im in per if im["role"] == "clean" and im["runs"] >= n)
            out[f"tau{tau}_n{n}"] = {"agree_with_all_runs": round(agree / tot, 3) if tot else None,
                                     "expected_catch": round(sum(catch) / len(catch), 3) if catch else None,
                                     "expected_false_per_clean": round(sum(false_clean) / nclean, 2) if nclean else None}
    return out


def summarise(rows: list[dict], reps: dict[str, dict[str, list]]) -> dict:
    per = [per_image(e, reps[e["id"]]) for e in rows if e["id"] in reps]
    means = [p["mean_findings"] for p in per]
    gm = sum(means) / len(means) if means else 0
    between = sum((m - gm) ** 2 for m in means) / (len(means) - 1) if len(means) > 1 else 0
    within = sum(p["var_findings"] for p in per) / len(per) if per else 0
    flaw_rates = defaultdict(list)
    for p in per:
        for f in p["flaws"]:
            flaw_rates[f["class"]].append(f["rate"])
    false_clean = [c["rate"] for p in per if p["role"] == "clean" for c in p["false_clusters"]]
    sep = {cls: {"n": len(v), "median_rate": sorted(v)[len(v) // 2] if v else None,
                 "auroc_vs_clean_false": round(auroc(v, false_clean), 3) if v and false_clean else None} for cls, v in flaw_rates.items()}
    return {"images": len(per), "within_image_var": round(within, 3), "between_image_var": round(between, 3),
            "icc": round(between / (between + within), 3) if between + within else None,
            "clean_false_clusters": len(false_clean),
            "clean_false_rate_median": sorted(false_clean)[len(false_clean) // 2] if false_clean else None,
            "separation": sep, "votes": vote_stability(per), "per_image": per}


def stage2(per: list[dict], lo: float = 0.05, hi: float = 0.4) -> list[str]:
    """images with a flaw mention rate or clean flag rate strictly between lo and hi"""
    pick = []
    for p in per:
        rates = [f["rate"] for f in p["flaws"]] if p["role"] == "flawed" else [p["flag_rate"]]
        if any(lo <= r <= hi for r in rates):
            pick.append(p["item"])
    return pick


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out")
    ap.add_argument("--stage2", help="write follow-up requests for mid-rate images here")
    ap.add_argument("--orig-requests", help="set_orig_requests.json, the base requests to repeat")
    ap.add_argument("--first", type=int, default=20, help="first rep index of the follow-up stage")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--items", default="", help="explicit item list for a follow-up stage (comma separated)")
    a = ap.parse_args(argv)
    rows = V.load_set(a.set)
    reps = runs_by_item(a.run.split(","))
    s = summarise(rows, reps)
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "per_image"}, indent=1))
    if a.stage2:
        items = [x for x in a.items.split(",") if x] or stage2(s["per_image"])
        base = {q["item"]: q for q in json.loads(Path(a.orig_requests).read_text())}
        reqs = [{**base[i], "rid": f"{i}:orig:rep{k}", "prompt_id": "neutral", "variant": "orig", "rep": k, "seed": 1000 + k,
                 "temperature": 0.7, "top_p": 0.8, "top_k": 20} for k in range(a.first, a.first + a.runs) for i in items]
        Path(a.stage2).write_text(json.dumps(reqs))
        print(json.dumps({"stage2_items": len(items), "requests": len(reqs)}))


if __name__ == "__main__":
    main()
