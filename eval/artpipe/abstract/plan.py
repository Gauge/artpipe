"""Crop plan for the vision-model stage of the cascade: per image, the top tiles of the label-free ordering mean(subject, edges)
at given area budgets, merged into rectangles (connected selected tiles -> bounding boxes) in original pixel coordinates.

Usage: python -I plan.py --index INDEX.json --maps MAPS_DIR --budgets 0.3,0.5 --out PLAN.json
The plan also states its cost: pixels and image tokens (pixels / 28^2) per image, rectangles per image, against the whole image.
"""
from __future__ import annotations

import argparse, json, math
from pathlib import Path

import numpy as np

from coverage import GRID, pct_rank, tile_score

TOK = 28 * 28


def rects(sel):
    """Connected components of selected tiles (4-neighbour) -> tile-index bounding boxes."""
    seen = np.zeros_like(sel); out = []
    for i, j in zip(*np.nonzero(sel)):
        if seen[i, j]:
            continue
        stack = [(i, j)]; seen[i, j] = True; box = [i, j, i, j]
        while stack:
            y, x = stack.pop()
            box = [min(box[0], y), min(box[1], x), max(box[2], y), max(box[3], x)]
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < GRID and 0 <= xx < GRID and sel[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True; stack.append((yy, xx))
        out.append(box)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--maps", required=True)
    ap.add_argument("--budgets", default="0.3,0.5"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    budgets = [float(b) for b in a.budgets.split(",")]
    plan, stats = [], {b: {"px": [], "rects": [], "rect_px": []} for b in budgets}
    for it in json.loads(Path(a.index).read_text()):
        z = np.load(Path(a.maps) / f"{it['id']}.npz")
        tie = 1e-3 * z["centre"]
        prio = (pct_rank(z["subject"] + tie) + pct_rank(z["edges"] + tie)) / 2
        t, ys, xs = tile_score(prio)
        w0, h0 = [int(v) for v in z["orig"]]; h, w = prio.shape
        order = np.argsort(-t.ravel(), kind="stable")
        entry = {"id": it["id"], "path": it["path"], "size": [w0, h0], "ordering": "mean(subject,edges)", "crops": {}}
        for b in budgets:
            k = max(1, int(math.ceil(b * GRID * GRID - 1e-9)))
            sel = np.zeros(GRID * GRID, bool); sel[order[:k]] = True; sel = sel.reshape(GRID, GRID)
            boxes = []
            for (i0, j0, i1, j1) in rects(sel):
                boxes.append([round(xs[j0] * w0 / w), round(ys[i0] * h0 / h), round(xs[j1 + 1] * w0 / w), round(ys[i1 + 1] * h0 / h)])
            entry["crops"][str(b)] = {"tiles": sel.astype(int).tolist(), "rects": boxes}
            stats[b]["px"].append(sel.mean() * w0 * h0)
            stats[b]["rects"].append(len(boxes))
            stats[b]["rect_px"].append(sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes))
        plan.append(entry)
    full = np.mean([e["size"][0] * e["size"][1] for e in plan])
    summary = {str(b): {"area": b, "tiles_px_mean": float(np.mean(s["px"])), "tokens_mean": float(np.mean(s["px"]) / TOK),
                        "rects_mean": float(np.mean(s["rects"])), "rects_max": int(np.max(s["rects"])), "rect_tokens_mean": float(np.mean(s["rect_px"]) / TOK), "full_tokens_mean": float(full / TOK)}
               for b, s in stats.items()}
    Path(a.out).write_text(json.dumps({"summary": summary, "images": plan}))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
