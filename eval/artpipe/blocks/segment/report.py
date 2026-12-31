"""Facts for the segment REPORT.md from one or more bench result folders (no model runs).

    python eval/artpipe/blocks/segment/report.py BENCH_DIR [ALT_DIR ...] [--json OUT]

Adds what the generic harness summary does not show:
- per engine family and per variant: single-try pass rate, pass within 4 tries when any try passes
  (needs the answer key to pick), and pass when the block picks the try itself by its own mean
  confidence (no answer key);
- corpus-level layer order (correct overlapping pairs over all pairs, the design's 90% rule);
- mean IoU of parts covering at least 1% per style (design: worst style at least 0.65);
- confidence calibration bins (block confidence against measured IoU);
- inference seconds per item, model load seconds, peak VRAM and RSS per engine.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[4]


def _rows(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines() if line.strip()]


def _truth_pairs() -> dict:
    sys.path.insert(0, str(ROOT / "eval/artpipe/blocks"))
    import harness

    out = {}
    for c in harness.load_cases(sets={"segment_composites"}):
        t = c.get("files", {}).get("truth_meta")
        if t:
            out[c["id"]] = [tuple(p) for p in json.loads(Path(t).read_text()).get("layer_pairs") or []]
    return out


def _rate(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


def facts(rows: list[dict], pairs: dict) -> dict:
    clean = [r for r in rows if r["expect"] == "pass" and not r.get("error")]
    by_base = defaultdict(list)
    for r in clean:
        by_base[(r["case"], r["variant"].split("@seed")[0], r["engine"])].append(r)
    fam_of = lambda r: r.get("vars", {}).get("engine_family", r["engine"])  # noqa: E731

    def tries(groups):
        single, oracle, picked = [], [], []
        for runs in groups:
            runs = sorted(runs, key=lambda r: r.get("seed") or 0)
            single.append(runs[0]["pass"])
            oracle.append(any(r["pass"] for r in runs))
            best = max(runs, key=lambda r: (r.get("mean_confidence", 0.0), -(r.get("seed") or 0)))
            picked.append(best["pass"])
        return {"inputs": len(groups), "single": _rate(single), "within4_any": _rate(oracle), "within4_self_pick": _rate(picked)}

    fam_groups, var_groups, style_groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for key, runs in by_base.items():
        fam_groups[fam_of(runs[0])].append(runs)
        var_groups[key[1]].append(runs)
        style_groups[(fam_of(runs[0]), runs[0]["style"])].append(runs)
    out = {"by_engine_family": {k: tries(v) for k, v in sorted(fam_groups.items())},
           "by_variant": {k: tries(v) for k, v in sorted(var_groups.items())},
           "by_family_style": {f"{k[0]}/{k[1]}": tries(v) for k, v in sorted(style_groups.items())}}

    # Corpus layer order and per-style IoU, first try only.
    lo = defaultdict(lambda: [0, 0])
    iou = defaultdict(list)
    cal = defaultdict(lambda: [0, 0.0, 0.0])
    for r in clean:
        if (r.get("seed") or 1) != 1 or not r.get("parts"):
            continue
        fam = fam_of(r)
        layers = {p["part"]: p.get("layer") for p in r["parts"] if not p.get("absent") and p.get("layer") is not None}
        for under, over in pairs.get(r["case"], []):
            if under in layers and over in layers:
                lo[fam][1] += 1
                lo[fam][0] += int(layers[under] < layers[over])
                lo[f"{fam}/{r['style']}"][1] += 1
                lo[f"{fam}/{r['style']}"][0] += int(layers[under] < layers[over])
        for p in r["parts"]:
            if p.get("absent"):
                continue
            if p.get("share", 0) >= 0.01:
                iou[(fam, r["style"])].append(p["iou"])
            b = min(4, int(float(p.get("conf") or 0.0) * 5))
            cal[(fam, b)][0] += 1
            cal[(fam, b)][1] += float(p.get("conf") or 0.0)
            cal[(fam, b)][2] += float(p["iou"])
    out["layer_order_pairs"] = {k: {"correct": a, "pairs": n, "rate": round(a / n, 4)} for k, (a, n) in sorted(lo.items()) if n}
    out["mean_iou_ge_1pct"] = {f"{f}/{s}": round(statistics.fmean(v), 4) for (f, s), v in sorted(iou.items())}
    out["calibration"] = {f"{f}/{b / 5:.1f}-{(b + 1) / 5:.1f}": {"n": n, "mean_conf": round(c / n, 3), "mean_iou": round(i / n, 3)}
                          for (f, b), (n, c, i) in sorted(cal.items()) if n}

    # Speed and memory per engine (inference seconds are per item inside the worker).
    eng = defaultdict(list)
    for r in clean:
        eng[r["engine"]].append(r)
    out["speed"] = {}
    for e, rs in sorted(eng.items()):
        secs = [float(r.get("seconds") or 0.0) for r in rs]
        out["speed"][e] = {"items": len(rs), "median_s": round(statistics.median(secs), 3), "p90_s": round(sorted(secs)[int(0.9 * (len(secs) - 1))], 3),
                           "load_s": max(float(r.get("load_seconds") or 0.0) for r in rs),
                           "vram_peak_mib": max(float(r.get("vram_peak_mib") or 0.0) for r in rs),
                           "rss_peak_mib": max(float(r.get("rss_peak_mib") or 0.0) for r in rs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    pairs = _truth_pairs()
    doc = {}
    for f in a.folders:
        doc[f] = facts(_rows(Path(f)), pairs)
    text = json.dumps(doc, indent=1)
    if a.json:
        Path(a.json).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
