"""Re-run `./art tune --validate-tuner` (planted-bad configs) on the shippable set and compare with a dev run.

    python eval/artpipe/shipset/tune_proof.py run --tuner-root CHECKOUT --out DIR [--per-cell 1] [--exclude-dev DEV_DIR]
    python eval/artpipe/shipset/tune_proof.py dev --tuner-root CHECKOUT --out DIR --cache DEV_DIR/bench/cell_cache.jsonl
    python eval/artpipe/shipset/tune_proof.py compare DEV_DIR SHIP_DIR

`CHECKOUT` holds the tuner (`tools/artpipe/model_tuner.py`); it is imported unchanged and only its case loader
is swapped for `shipset.tune_cases`, so the candidates, renders, metrics and decision rule are the tuner's own.
`--exclude-dev` drops the cases the dev run used, so the shipset evidence is independent of it. `dev` recomputes
the dev summary from its cached renders (no GPU) with the same checkout, so both sides use one code version.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shipset  # noqa: E402


def _tuner(root):
    sys.path.insert(0, str(Path(root) / "tools/artpipe"))
    import model_tuner
    return model_tuner


def _used_cases(run_dir):
    cache = Path(run_dir) / "bench/cell_cache.jsonl"
    return {json.loads(line)["case"] for line in cache.read_text().splitlines() if line.strip()} if cache.is_file() else set()


def run_ship(tuner_root, out, per_cell=1, exclude_dev=None, ship_root=None, batch_cases=8):
    mt = _tuner(tuner_root)
    root = Path(ship_root or shipset.harness.ship_root())
    exclude = _used_cases(exclude_dev) if exclude_dev else set()
    cases = shipset.tune_cases(root, per_cell=per_cell, exclude=exclude)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")
    step = batch_cases if (batch_cases and batch_cases > 0) else max(1, len(cases))
    res = None
    for end in range(step, len(cases) + step, step):
        subset = cases[:min(end, len(cases))]
        mt.load_8style_cases = lambda vroot=None, per_style=1, _s=subset: _s
        res = mt.validate_tuner(out_dir=out, priority=1)
        if end >= len(cases):
            break
    return res


def run_dev(tuner_root, out, cache):
    """Dev summary from cached renders: copy the cache, then the tuner finds every cell already rendered."""
    mt = _tuner(tuner_root)
    (Path(out) / "bench").mkdir(parents=True, exist_ok=True)
    dest = Path(out) / "bench/cell_cache.jsonl"
    have = {json.loads(x)["cache_key"] for x in dest.read_text().splitlines() if x.strip()} if dest.is_file() else set()
    with open(dest, "a") as f:     # merge: never drop rows a resumed run already added
        for line in Path(cache).read_text().splitlines():
            if line.strip() and json.loads(line)["cache_key"] not in have:
                f.write(line + "\n")
    return mt.validate_tuner(out_dir=out, priority=1)


def _kendall(a, b):
    pairs = list(itertools.combinations(sorted(set(a) & set(b)), 2))
    if not pairs:
        return None
    s = sum(1 if (a[x] - a[y]) * (b[x] - b[y]) > 0 else (-1 if (a[x] - a[y]) * (b[x] - b[y]) < 0 else 0) for x, y in pairs)
    return round(s / len(pairs), 3)


def compare(dev_dir, ship_dir, margin=0.20):
    dev = json.loads((Path(dev_dir) / "summary.json").read_text())
    ship = json.loads((Path(ship_dir) / "summary.json").read_text())
    d = {r["planted_id"]: r for r in dev["results"]}
    s = {r["planted_id"]: r for r in ship["results"]}
    rows, groups = [], {}
    for pid in sorted(d):
        a, b = d[pid], s.get(pid)
        if b is None:
            rows.append({"planted": pid, "missing_in_ship": True})
            continue
        rows.append({"planted": pid, "group": a["group"], "caught_dev": a["caught"], "caught_ship": b["caught"],
                     "good_pass_dev": a["good_pass_rate"], "good_pass_ship": b["good_pass_rate"],
                     "bad_pass_dev": a["bad_pass_rate"], "bad_pass_ship": b["bad_pass_rate"],
                     "gap_dev": round(a["good_quality"] - a["bad_quality"], 4),
                     "gap_ship": round(b["good_quality"] - b["bad_quality"], 4)})
        g = groups.setdefault(a["group"], {"dev": {"good": a["good_quality"]}, "ship": {"good": b["good_quality"]}})
        g["dev"][pid] = a["bad_quality"]
        g["ship"][pid] = b["bad_quality"]
    ranks = {k: _kendall(v["dev"], v["ship"]) for k, v in groups.items()}
    same_catch = all(r.get("caught_dev") == r.get("caught_ship") for r in rows)
    within = all(abs(r["good_pass_dev"] - r["good_pass_ship"]) <= margin and abs(r["bad_pass_dev"] - r["bad_pass_ship"]) <= margin
                 for r in rows if "good_pass_dev" in r)
    return {"ok": same_catch and dev["ok"] == ship["ok"] and all(v is None or v >= 0.6 for v in ranks.values()),
            "same_catch_verdicts": same_catch, "pass_rates_within_margin": within, "margin": margin,
            "dev": {k: dev[k] for k in ("ok", "planted_total", "caught", "catch_rate", "any_planted_promoted", "gpu_seconds")},
            "ship": {k: ship[k] for k in ("ok", "planted_total", "caught", "catch_rate", "any_planted_promoted", "gpu_seconds")},
            "rank_agreement_kendall_tau": ranks, "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tune_proof")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--tuner-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-cell", type=int, default=1)
    p.add_argument("--batch-cases", type=int, default=8,
                   help="run in slices of N cases so each model-group GPU lease stays <= 60 jobs")
    p.add_argument("--exclude-dev")
    p.add_argument("--ship-root")
    p = sub.add_parser("dev")
    p.add_argument("--tuner-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", required=True)
    p = sub.add_parser("compare")
    p.add_argument("dev_dir")
    p.add_argument("ship_dir")
    p.add_argument("--margin", type=float, default=0.20)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run_ship(a.tuner_root, a.out, a.per_cell, a.exclude_dev, a.ship_root, a.batch_cases)
    if a.cmd == "dev":
        return run_dev(a.tuner_root, a.out, a.cache)
    return compare(a.dev_dir, a.ship_dir, a.margin)


if __name__ == "__main__":
    r = main()
    print(json.dumps(r, indent=1, default=str))
    sys.exit(0 if r.get("ok") else 1)
