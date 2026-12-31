"""Round 14: crop sources at a fixed budget (1, 2, 3 crops per image) for the crops-with-thinking comparison.

  busy    r13 busy-area map: 8x8 tiles of mean(percentile rank of the subject mask, percentile rank of edge density); k windows
          of 4x4 tiles chosen greedily (vision_r14.busy_windows). Subject masks: BiRefNet-lite cache (.npy, as r13) or, without
          a cache, edge density alone. Timed per image.
  figure  SAM 3 detections (vision_r14_figs.py) -> vision_r14.figure_budget.

Output: {"busy": {id: [crop...]}, "figure": {id: [crop...]}, "seconds": {"busy": per-image mean}} with crop = {kind, label, box, part?}.
Usage: python -I vision_r14_crops.py --set SET --figs figs.json --subject-cache DIR --k 3 --out crops_budget.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r14 as V  # noqa: E402
from vision_r13_variants import GRID, edge_density, pct_rank  # noqa: E402


def busy_grid(path: str, subject: np.ndarray | None) -> list[list[float]]:
    with Image.open(path) as im:
        g = im.convert("L")
        g.thumbnail((384, 384))
        grey = np.asarray(g, np.float32)
    h, w = grey.shape
    yy, xx = np.mgrid[0:h, 0:w]
    centre = np.exp(-(((xx - w / 2) / (0.35 * w)) ** 2 + ((yy - h / 2) / (0.35 * h)) ** 2) / 2)
    e = pct_rank(edge_density(grey) + 1e-6 * centre)
    if subject is not None:
        s = np.asarray(Image.fromarray((subject * 255).astype(np.uint8)).resize((w, h)), np.float32) / 255
        prio = (pct_rank(s + 1e-6 * centre) + e) / 2
    else:
        prio = e
    ys = np.linspace(0, h, GRID + 1).astype(int); xs = np.linspace(0, w, GRID + 1).astype(int)
    return [[float(prio[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()) for j in range(GRID)] for i in range(GRID)]


def fill_subjects(rows: list[dict], cache: Path, weights: str, threads: int) -> None:
    """r13 subject masks (BiRefNet-lite on CPU), stored at 384 px as .npy"""
    from vision_r13_variants import subjects
    cache.mkdir(parents=True, exist_ok=True)
    need = [r for r in rows if not (cache / f"{r['id']}.npy").is_file()]
    for k in range(0, len(need), 20):
        part = need[k:k + 20]
        got = subjects([r["path"] for r in part], weights, threads)
        for r in part:
            m = got[r["path"]]
            s = 384 / max(m.shape)
            small = Image.fromarray((m * 255).astype(np.uint8)).resize((max(1, round(m.shape[1] * s)), max(1, round(m.shape[0] * s))))
            np.save(cache / f"{r['id']}.npy", np.asarray(small, np.float32) / 255)
        print(json.dumps({"subjects": k + len(part), "of": len(need)}), flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--figs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--subject-cache"); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--birefnet", help="BiRefNet-lite weights: fill missing subject masks first (CPU, run with the ML interpreter)")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    rows = json.loads(Path(a.set).read_text())
    if a.birefnet and a.subject_cache:
        fill_subjects(rows, Path(a.subject_cache), a.birefnet, a.threads)
    figs = json.loads(Path(a.figs).read_text())
    out = {"busy": {}, "figure": {}, "seconds": {}}
    t_busy = []
    for r in rows:
        t0 = time.time()
        f = Path(a.subject_cache) / f"{r['id']}.npy" if a.subject_cache else None
        subj = np.load(f) if f and f.is_file() else None
        out["busy"][r["id"]] = [{"kind": "busy", "label": "busy area", "box": b} for b in V.busy_windows(busy_grid(r["path"], subj), a.k)]
        t_busy.append(time.time() - t0)
        out["figure"][r["id"]] = [dict(c, kind="figure") for c in V.figure_budget(figs.get(r["id"], []), a.k)]
    out["seconds"]["busy_map_and_windows"] = round(float(np.mean(t_busy)), 3)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"images": len(rows), "busy_s": out["seconds"]["busy_map_and_windows"],
                      "figure_images": sum(1 for v in out["figure"].values() if v)}))


if __name__ == "__main__":
    main()
