"""Round 15: compare picture checkers on the same pictures with the shipped gate rules.

A run is an answer file of `vision_r15.py ask`. The first answer to a look counts. A cut or unreadable answer rejects, as in the gate;
a failed request is no answer and leaves the look out. Ranges are 95%, resampled by picture.
  rates --set LABELS --run NAME=FILE [--run ...] [--ids FILE] [--looks 1]    each checker on its own
  pair  --set LABELS --run OLD=FILE --run NEW=FILE [--ids FILE] [--looks 1]  the same looks of two checkers
  pick  --set LABELS --run NAME=FILE ... [--looks 1]                         the selection rule, fixed before the answers existed
--looks N uses samples 1..N: rates and differences are averaged over single looks. --any-look rejects when any of them does,
--reject-at K when at least K of them do. `beside` in rates is the number of other requests on the engine, where the run recorded it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "tools/artpipe")]
from picture_gate import text_or_hands  # noqa: E402
from vision_r15 import rows_of, select  # noqa: E402

RULES = {"strict": lambda f: True, "text_hands": text_or_hands}
BOOTS = 2000
KEYS = ("accepted", "good_kept", "major_let_through", "major_among_accepted")


def first_answers(path) -> dict:
    """{(item, sample): row} of the first real answer to each look"""
    out = {}
    for r in rows_of(path):
        if r.get("error") in (None, "cut", "unparsed"):
            out.setdefault((r["item"], r["sample"]), r)
    return out


def rejects(row: dict, rule: str) -> bool:
    return bool(row.get("error")) or any(RULES[rule]({"type": f["type"], "note": f.get("note") or ""}) for f in row["findings"])


def group(e: dict) -> str:
    return "major" if any(f.get("severity") == "major" for f in e["flaws"]) else "minor" if e["flaws"] else "good"


def table(rows: list[dict], runs: list[dict], rule: str, looks: int, reject_at: int = 0) -> list[tuple]:
    """[(group, share of looks accepted in run 1, run 2, ...)] for the pictures with every look in every run"""
    out = []
    for e in rows:
        want = [(e["id"], s) for s in range(1, looks + 1)]
        if all(k in r for r in runs for k in want):
            ok = [[not rejects(r[k], rule) for k in want] for r in runs]
            out.append((group(e), *(float(len(v) - sum(v) < reject_at) if reject_at else sum(v) / looks for v in ok)))
    return out


def stats(t: list[tuple], col: int = 1) -> dict:
    acc = sum(x[col] for x in t)
    share = lambda g: (sum(x[col] for x in t if x[0] == g) / n) if (n := sum(x[0] == g for x in t)) else None  # noqa: E731
    return {"accepted": acc / len(t) if t else None, "good_kept": share("good"), "major_let_through": share("major"),
            "major_among_accepted": sum(x[col] for x in t if x[0] == "major") / acc if acc else None}


def spread(t: list[tuple], fn, seed: int = 15) -> dict:
    """{key: [value, low, high]} of fn over pictures drawn again within each group, so every draw holds good and flawed ones"""
    rng, base, by = random.Random(seed), fn(t), {}
    for x in t:
        by.setdefault(x[0], []).append(x)
    draws = [fn([rng.choice(g) for g in by.values() for _ in g]) for _ in range(BOOTS)]
    out = {}
    for k, v in base.items():
        xs = sorted(d[k] for d in draws if d[k] is not None)
        out[k] = None if v is None else [round(v, 3), round(xs[int(.025 * len(xs))], 3), round(xs[int(.975 * len(xs))], 3)]
    return out


def difference(t: list[tuple]) -> dict:
    """run 2 minus run 1, and the balance the selection rule uses: good kept minus major let through"""
    a, b = stats(t, 1), stats(t, 2)
    d = {k: b[k] - a[k] if None not in (a[k], b[k]) else None for k in KEYS}
    return d | {"balance": d["good_kept"] - d["major_let_through"] if None not in (d["good_kept"], d["major_let_through"]) else None}


def speed(run: dict, looks: int) -> dict:
    rs = [r for (_, s), r in run.items() if s <= looks]
    secs = sorted(r["secs"] for r in rs)
    beside = [r["others"] for r in rs if r.get("others") is not None]
    return {"answers": len(rs), "beside": round(statistics.mean(beside), 2) if beside else None, "unusable": sum(bool(r.get("error")) for r in rs), "median_secs": statistics.median(secs),
            "p95_secs": secs[min(len(secs) - 1, int(.95 * len(secs)))], "mean_tokens": round(statistics.mean(r.get("tokens") or 0 for r in rs))} if rs else {"answers": 0}


def pick(rows: list[dict], runs: dict, rule: str, looks: int) -> dict:
    """Best balance (good kept minus major let through) on the common pictures. A checker whose balance is not clearly worse than the
    best one (95% range of the paired difference reaches 0) stays in, and among those the lowest median seconds wins."""
    t = table(rows, list(runs.values()), rule, looks)
    if not t:
        raise SystemExit("no picture has an answer from every checker")
    bal = {}
    for c, name in enumerate(runs, 1):
        s = stats(t, c); bal[name] = (s["good_kept"] or 0) - (s["major_let_through"] or 0)
    best = max(bal, key=bal.get)
    col = {n: c for c, n in enumerate(runs, 1)}
    behind = {n: spread([(x[0], x[col[best]], x[col[n]]) for x in t], difference)["balance"] for n in runs if n != best}
    level = [best] + [n for n, d in behind.items() if d is None or d[2] >= 0]
    secs = {n: speed(runs[n], looks)["median_secs"] for n in level}
    return {"pictures": len(t), "rule": rule, "balance": {n: round(v, 3) for n, v in bal.items()}, "behind_best": behind,
            "level": level, "median_secs": secs, "winner": min(level, key=lambda n: secs[n])}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("rates", "pair", "pick"))
    ap.add_argument("--set", required=True); ap.add_argument("--ids"); ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--rule", choices=RULES, default="text_hands"); ap.add_argument("--looks", type=int, default=1)
    ap.add_argument("--any-look", dest="reject_at", action="store_const", const=1, default=0); ap.add_argument("--reject-at", type=int, default=0)
    a = ap.parse_args(argv)
    if not 0 <= a.reject_at <= a.looks:
        ap.error("--reject-at needs a number up to --looks")
    rows = select(a.set, a.ids)
    runs = {}
    for spec in a.run:
        name, _, file = spec.partition("=")
        if not Path(file).is_file():
            ap.error(f"{file} does not exist")
        runs[name] = first_answers(file)
    if a.cmd == "pair" and len(runs) != 2:
        ap.error("pair needs two --run")
    if a.cmd == "pick":
        return print(json.dumps(pick(rows, runs, a.rule, a.looks), indent=1))
    if a.cmd == "pair":
        t = table(rows, list(runs.values()), a.rule, a.looks, a.reject_at)
        turned = {g: {"only_old_accepts": sum(x[1] > x[2] for x in t if x[0] == g), "only_new_accepts": sum(x[2] > x[1] for x in t if x[0] == g)}
                  for g in ("good", "minor", "major")}
        return print(json.dumps({"pictures": len(t), "rule": a.rule, "looks": a.looks, "old, new": list(runs),
                                 "new_minus_old": spread(t, difference) if t else None, "changed": turned}, indent=1))
    for name, run in runs.items():
        t = table(rows, [run], a.rule, a.looks, a.reject_at)
        print(json.dumps({"checker": name, "rule": a.rule, "looks": a.looks, "reject_at": a.reject_at, "pictures": len(t),
                          **(spread(t, stats) if t else {}), **speed(run, a.looks)}))


if __name__ == "__main__":
    main()
