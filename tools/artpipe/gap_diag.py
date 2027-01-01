"""Run `./art inspect --diag` over the gap corpus and tally which normal ranges flag highly liked images.

    python gap_diag.py run   [--root DIR] [--workers 6] [--batch 20]   # diag_results.jsonl (resumable)
    python gap_diag.py tally [--root DIR]                              # diag_summary.json: flags per metric and style
    python gap_diag.py renders [--root DIR]                            # diag_renders.json: our reproductions vs the originals

Each image is inspected twice when its style label maps to a fastdiag style (declared) and once without a style (undeclared:
ranges from all clean images). Only compact facts are kept: detected class, findings, and the values of flagged metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import gap_embed

ART = Path(__file__).resolve().parents[2] / "art"
# corpus style label -> fastdiag declared style (workflows/artpipe/tuning/fastdiag_ranges.json rows)
DECLARE = {
    "photoreal": "photoreal", "cel_anime": "cel_anime", "chibi_cute": "chibi", "pixel_art": "pixel_art", "line_art": "line_art",
    "flat_vector": "flat_vector", "toon_3d": "toon_3d", "concept_painterly": "painterly", "oil_painting": "painterly",
    "watercolor": "painterly",
}


def run_batch(files: list[str], style: str | None) -> list[dict]:
    cmd = [str(ART), "inspect", *files, "--diag"]
    if style:
        cmd += ["--style", style]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    try:
        doc = json.loads(p.stdout)
    except ValueError:
        return []
    if not doc.get("ok"):
        return []
    return [summarize(r, style) for r in doc.get("results", [])]


def summarize(r: dict, style: str | None) -> dict:
    """The compact facts kept from one `inspect --diag` result row."""
    return {
        "file": r.get("image"), "declared": style, "detected": (r.get("style") or {}).get("detected"),
        "measures": (r.get("style") or {}).get("measures"),
        "seconds": r.get("seconds"),
        "findings": [{k: f.get(k) for k in ("kind", "metric", "value", "outside", "range", "distance", "fact")}
                     for f in r.get("findings", [])],
        "range_of": {f"{gn}.{m}": v.get("range_of") for gn, g in r.get("groups", {}).items() if isinstance(g, dict)
                     for m, v in g.items() if isinstance(v, dict) and "range_of" in v},
        "values": {f"{gn}.{m}": v.get("value") for gn, g in r.get("groups", {}).items() if isinstance(g, dict)
                   for m, v in g.items() if isinstance(v, dict) and "range_of" in v},
        "size": r.get("size"),
    }


def cmd_run(root: Path, workers: int, batch: int, only_file: str | None) -> None:
    rows = [json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("file")]
    from owned_paths import unlinked
    done_path = root / "diag_results.jsonl"  # v2 rows carry every metric value
    done: set[tuple[str, str]] = set()
    unlinked(done_path)
    if done_path.is_file():
        for line in done_path.read_text().splitlines():
            d = json.loads(line)
            done.add((Path(d["file"]).name, d["declared"] or ""))
    jobs: list[tuple[str | None, list[str]]] = []
    by_style: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        name = Path(r["file"]).name
        full = str(root / r["file"])
        if ("", ) and (name, "") not in done:
            by_style[""].append(full)
        st = DECLARE.get(r["style"])
        if st and (name, st) not in done:
            by_style[st].append(full)
    for st, files in by_style.items():
        for i in range(0, len(files), batch):
            jobs.append((st or None, files[i:i + batch]))
    print(len(jobs), "batches", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex, done_path.open("a") as fh:
        for n, res in enumerate(ex.map(lambda j: run_batch(j[1], j[0]), jobs), 1):
            for d in res:
                fh.write(json.dumps(d) + "\n")
            fh.flush()
            if n % 5 == 0:
                print(f"{n}/{len(jobs)}", flush=True)


def cmd_renders(root: Path, batch: int) -> None:
    """Run the undeclared diagnostics on our reproductions and compare finding rates with the originals of the same ids."""
    scores = json.loads((root / "repro_scores.json").read_text())["rows"]
    rows = {json.loads(line)["id"]: json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()}
    ours: dict[int, dict] = {}
    files = [(s["id"], s["render"]) for s in scores if s.get("render")]
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        for (cid, _), d in zip(chunk, run_batch([f for _, f in chunk], None)):
            ours[cid] = d
    orig: dict[str, dict] = {}
    for line in (root / "diag_results.jsonl").read_text().splitlines():
        d = json.loads(line)
        if not d["declared"]:
            orig[Path(d["file"]).name] = d

    def outside(d: dict) -> list[str]:
        return sorted({f["metric"] for f in d["findings"] if f.get("kind") == "outside_range"})

    pairs = []
    for cid, d in ours.items():
        o = orig.get(Path(rows[cid]["file"]).name)
        if o:
            pairs.append({"id": cid, "ours": outside(d), "original": outside(o)})
    n = len(pairs)
    count = lambda key: Counter(m for p in pairs for m in p[key])
    doc = {
        "n": n,
        "ours_flagged": sum(1 for p in pairs if p["ours"]) / max(n, 1),
        "original_flagged": sum(1 for p in pairs if p["original"]) / max(n, 1),
        "ours_by_metric": count("ours").most_common(12),
        "original_by_metric": count("original").most_common(12),
        "both_flagged_same_metric": sum(1 for p in pairs if set(p["ours"]) & set(p["original"])),
        "pairs": pairs,
    }
    from owned_paths import atomic_text
    atomic_text(root / "diag_renders.json", json.dumps(doc, indent=1))
    print({k: v for k, v in doc.items() if k != "pairs"})


def cmd_tally(root: Path) -> None:
    rows = {Path(r["file"]).name: r for r in (json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()) if r.get("file") and r.get("tier", "liked") == "liked"}
    res = [json.loads(line) for line in (root / "diag_results.jsonl").read_text().splitlines()]
    out: dict = {}
    for mode in ("undeclared", "declared"):
        sel = [d for d in res if bool(d["declared"]) == (mode == "declared") and Path(d["file"]).name in rows]
        n = len(sel)
        flagged = [d for d in sel if any(f["kind"] == "outside_range" for f in d["findings"])]
        facts = Counter(f["metric"] if f.get("metric") else json.dumps(f.get("fact"))[:40]
                        for d in sel for f in d["findings"] if f["kind"] == "fact")
        by_metric = Counter(f["metric"] for d in sel for f in d["findings"] if f["kind"] == "outside_range")
        by_metric_dir = Counter((f["metric"], f["outside"]) for d in sel for f in d["findings"] if f["kind"] == "outside_range")
        by_style = defaultdict(lambda: [0, 0])
        by_family = defaultdict(lambda: [0, 0])
        for d in sel:
            r = rows[Path(d["file"]).name]
            hit = any(f["kind"] == "outside_range" for f in d["findings"])
            for key, tab in ((r["style"], by_style), (r["family"], by_family)):
                tab[key][0] += 1
                tab[key][1] += int(hit)
        out[mode] = {
            "n": n, "images_with_any_outside": len(flagged), "share": round(len(flagged) / max(n, 1), 3),
            "findings_per_image": round(sum(1 for d in sel for f in d["findings"] if f["kind"] == "outside_range") / max(n, 1), 3),
            "by_metric": by_metric.most_common(), "by_metric_direction": [[list(k), v] for k, v in by_metric_dir.most_common(40)],
            "facts": facts.most_common(12),
            "by_style": {k: v for k, v in sorted(by_style.items(), key=lambda kv: -kv[1][1] / max(kv[1][0], 1))},
            "by_family": {k: v for k, v in sorted(by_family.items(), key=lambda kv: -kv[1][1] / max(kv[1][0], 1))},
        }
    from owned_paths import atomic_text
    atomic_text(root / "diag_summary.json", json.dumps(out, indent=1))
    for mode, v in out.items():
        print(mode, v["n"], "flagged", v["images_with_any_outside"], v["share"], v["by_metric"][:10])


def _fences(vals: list[float]) -> dict:
    """Quantiles and a Tukey far-out fence (k=3) of liked-image values, for the fastdiag range work."""
    import numpy as np
    a = np.array(vals, dtype=float)
    q = np.percentile(a, [2, 10, 25, 50, 75, 90, 98])
    iqr = q[4] - q[2]
    return {"n": int(len(a)), "p2": round(float(q[0]), 4), "p10": round(float(q[1]), 4), "p25": round(float(q[2]), 4),
            "p50": round(float(q[3]), 4), "p75": round(float(q[4]), 4), "p90": round(float(q[5]), 4),
            "p98": round(float(q[6]), 4), "fence_lo": round(float(q[2] - 3 * iqr), 4), "fence_hi": round(float(q[4] + 3 * iqr), 4)}


def cmd_rows(root: Path) -> None:
    """Per metric: liked-image quantiles (all, and per style label with 12+ images) beside the shipped range and the flag share."""
    rows = {Path(r["file"]).name: r for r in (json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()) if r.get("file") and r.get("tier", "liked") == "liked"}
    res = [json.loads(line) for line in (root / "diag_results.jsonl").read_text().splitlines()]
    res = [d for d in res if not d["declared"] and d.get("values") and Path(d["file"]).name in rows]
    ranges = json.loads((Path(__file__).resolve().parents[2] / "workflows/artpipe/tuning/fastdiag_ranges.json").read_text())["metrics"]
    out: dict = {"n_images": len(res), "metrics": {}}
    by_metric: dict[str, list] = defaultdict(list)
    by_metric_style: dict[tuple[str, str], list] = defaultdict(list)
    for d in res:
        st = rows[Path(d["file"]).name]["style"]
        for m, v in d["values"].items():
            if isinstance(v, (int, float)):
                by_metric[m].append(v)
                by_metric_style[(m, st)].append(v)
    for m, vals in sorted(by_metric.items()):
        rng = (ranges.get(m) or {}).get("all") or {}
        lo, hi = rng.get("lo"), rng.get("hi")
        import numpy as np
        a = np.array(vals)
        ent = {"liked": _fences(vals), "shipped_all": {"lo": lo, "hi": hi, "n": rng.get("n")},
               "share_below_lo": round(float((a < lo).mean()), 3) if lo is not None else None,
               "share_above_hi": round(float((a > hi).mean()), 3) if hi is not None else None, "by_style": {}}
        for (mm, st), v in by_metric_style.items():
            if mm == m and len(v) >= 12:
                ent["by_style"][st] = _fences(v)
        out["metrics"][m] = ent
    fmt = Counter(Path(r["file"]).suffix.lower() for r in rows.values())
    out["formats"] = dict(fmt)
    from owned_paths import atomic_text
    atomic_text(root / "diag_rows.json", json.dumps(out, indent=1))
    worst = sorted(((e["share_below_lo"] or 0) + (e["share_above_hi"] or 0), m) for m, e in out["metrics"].items())[::-1][:14]
    for sh, m in worst:
        e = out["metrics"][m]
        print(f"{m:32s} below={e['share_below_lo']} above={e['share_above_hi']} liked p2/p50/p98={e['liked']['p2']}/{e['liked']['p50']}/{e['liked']['p98']} "
              f"shipped={e['shipped_all']['lo']}..{e['shipped_all']['hi']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "tally", "rows", "renders"])
    ap.add_argument("--root", default=gap_embed.DEFAULT_ROOT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch", type=int, default=20)
    a = ap.parse_args()
    root = Path(a.root)
    if a.cmd == "run":
        cmd_run(root, a.workers, a.batch, None)
    elif a.cmd == "renders":
        cmd_renders(root, a.batch)
    elif a.cmd == "tally":
        cmd_tally(root)
    else:
        cmd_rows(root)


if __name__ == "__main__":
    main()
