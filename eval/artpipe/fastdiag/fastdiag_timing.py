"""Time every fast-diagnostic group per image on this machine's CPU.

  python eval/artpipe/fastdiag/fastdiag_timing.py [--home DIR] [--n 60] [--seed 17] [--sets chars objects ...] [--out FILE] [--md]

Run it once per thread setting; the launcher below pins the cores and the BLAS/OpenMP pools:
  taskset -c 0 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python ... --out one.json
  python ... --out all.json                        # no pinning: every core and every library pool
  python ... --procs 16 --out procs.json           # 16 single-thread worker processes; ms per image is wall time / images

The sample is a seeded pick of image.png and cutout.png files from the validation sets under HOME/data/artpipe/validation
(the clean sets the normal ranges are fitted on), the same pick for every run of the same seed. Each image is measured
once as a warm-up (page cache, imports) and then WARM times; the per-group time is the median over those runs.
Output: per group the median, p90 and max of the per-image times in milliseconds, in total and by size class, plus the
shared part (decode and style detection) that every call pays once. No file is written next to the images.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

SETS = ("chars", "objects", "scenes", "textures", "pixelchars")
WARM = 3


def pick(home: Path, sets, n: int, seed: int) -> list[Path]:
    base = home / "data/artpipe/validation"
    files = sorted(p for s in sets for name in ("image.png", "cutout.png") for p in (base / s).rglob(name))
    random.Random(seed).shuffle(files)
    return files[:n]


def size_class(w: int, h: int) -> str:
    mp = w * h / 1e6
    return "under 0.5 MP" if mp < 0.5 else ("0.5 to 1.5 MP" if mp < 1.5 else "over 1.5 MP")


def one(path: str) -> dict:
    import fastdiag
    best: dict = {}
    for k in range(WARM + 1):
        r = fastdiag.measure(path, timing=True)
        if k == 0:
            continue   # warm-up
        for g, s in r["group_seconds"].items():
            best.setdefault(g, []).append(s)
        best.setdefault("_total", []).append(r["seconds"])
    out = {g: statistics.median(v) * 1000 for g, v in best.items()}
    out["_shared"] = out["_total"] - sum(v for g, v in out.items() if not g.startswith("_"))
    return {"path": path, "size": r["size"], "ms": out}


def extras(paths: list[str]) -> dict:
    """The two groups the default call leaves out: `input` (against an init image; the image itself stands in) and `batch`
    (pairwise thumbnails over 8 images, reported per image)."""
    import fastdiag
    inp = []
    for p in paths:
        fastdiag.measure(p, ["input"], init=p, timing=True)
        inp.append(statistics.median(fastdiag.measure(p, ["input"], init=p, timing=True)["group_seconds"]["input"] for _ in range(WARM)) * 1000)
    bat = []
    for k in range(0, len(paths) - 7, 8):
        chunk = paths[k:k + 8]
        fastdiag.batch_group(chunk)
        t = []
        for _ in range(WARM):
            t0 = time.perf_counter(); fastdiag.batch_group(chunk); t.append((time.perf_counter() - t0) * 1000 / len(chunk))
        bat.append(statistics.median(t))
    return {"input": {"median_ms": round(statistics.median(inp), 2), "max_ms": round(max(inp), 2)},
            "batch_per_image_of_8": {"median_ms": round(statistics.median(bat), 2), "max_ms": round(max(bat), 2)}}


def summarise(rows: list[dict]) -> dict:
    groups = sorted({g for r in rows for g in r["ms"] if not g.startswith("_")}) + ["_shared", "_total"]
    classes = {}
    for r in rows:
        classes.setdefault(size_class(*r["size"]), []).append(r)
    table = {}
    for g in groups:
        v = sorted(r["ms"][g] for r in rows)
        table[g] = {"median_ms": round(statistics.median(v), 2), "p90_ms": round(v[min(len(v) - 1, int(0.9 * len(v)))], 2),
                    "max_ms": round(v[-1], 2),
                    "by_size_median_ms": {c: round(statistics.median(r["ms"][g] for r in rs), 2) for c, rs in sorted(classes.items())}}
    return {"images": len(rows), "size_classes": {c: len(rs) for c, rs in sorted(classes.items())}, "groups": table}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--home", default=str(ROOT)); ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--sets", nargs="+", default=list(SETS)); ap.add_argument("--out"); ap.add_argument("--md", action="store_true")
    ap.add_argument("--procs", type=int, default=0, help="measure with this many single-thread worker processes and report wall time per image")
    a = ap.parse_args()
    files = pick(Path(a.home), a.sets, a.n, a.seed)
    if not files:
        sys.exit("no images found under HOME/data/artpipe/validation")
    meta = {"threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "affinity": len(os.sched_getaffinity(0)), "cpu_count": os.cpu_count(), "python": platform.python_version(), "n": len(files), "seed": a.seed}
    if a.procs:
        from concurrent.futures import ProcessPoolExecutor
        import fastdiag
        for p in files[:1]:
            fastdiag.measure(str(p))
        t0 = time.perf_counter()
        with ProcessPoolExecutor(a.procs) as ex:
            rows = list(ex.map(one, [str(p) for p in files]))
        # one() repeats each image WARM + 1 times: wall per image counts only the timed runs' share of the pool's work
        wall = time.perf_counter() - t0
        res = {"meta": {**meta, "procs": a.procs}, "wall_ms_per_image_incl_warmup_repeats": round(wall * 1000 / len(files) / (WARM + 1), 2), **summarise(rows)}
    else:
        rows = [one(str(p)) for p in files]
        res = {"meta": meta, **summarise(rows)}
    if not a.procs:
        res["extras"] = extras([str(p) for p in files])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    if a.md:
        print("| group | median ms | p90 ms | max ms | " + " | ".join(res["size_classes"]) + " |\n|---|---:|---:|---:|" + "---:|" * len(res["size_classes"]))
        for g, t in res["groups"].items():
            print(f"| {g} | {t['median_ms']} | {t['p90_ms']} | {t['max_ms']} | " + " | ".join(str(t["by_size_median_ms"].get(c, "")) for c in res["size_classes"]) + " |")
        print("\nextras:", json.dumps(res.get("extras")))
    else:
        print(json.dumps(res)[:400])


if __name__ == "__main__":
    main()
