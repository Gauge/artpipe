"""Round 15: up to K native-resolution crops per picture, around people first, then the busiest areas.

  ask    request file that has the review model box every person, animal and creature (short look, thinking off)
  build  crops from those boxes plus the r14 busy-area windows (edge density, CPU): {id: [[x0, y0, x1, y1], ...]}

A picture whose people cover most of it gets halves of the figure (vision_r14.figure_budget). Busy windows that mostly repeat a figure crop are skipped.
Usage: python -I vision_r15_crops.py ask --set SET --out Q.json
       python -I vision_r15_crops.py build --set SET --people RUN.jsonl --out crops.json [--k 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r14 as V  # noqa: E402
import vision_r15 as A  # noqa: E402

PEOPLE = ('Box every person, animal and creature in this picture, largest first, at most 8.\nReply with JSON only: {"flaws": [{"type": "person", '
          '"box": [x1, y1, x2, y2]}]}. Box values run from 0 to 1000 across the picture. If there are none, reply {"flaws": []}.')


def shared(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix / max(1e-6, min(V.box_area(a), V.box_area(b)))


def pick(people: list[list[float]], busy: list[list[float]], k: int = 3) -> list[list[float]]:
    """figures take up to k - 1 places, so at least one busy area is always looked at when it shows something new"""
    dets = [{"label": "figure", "box": b, "score": V.box_area(b)} for b in people if b]
    figs = V.figure_crops(dets, max_crops=k - 1, whole_area=1.01)
    out = []
    for f in figs:
        out += V.split_box(f["box"]) if V.box_area(f["box"]) > 0.45 else [f["box"]]
    out = out[: k - 1]
    for b in busy:
        if len(out) >= k:
            break
        if all(shared(b, o) < 0.6 for o in out):
            out.append(b)
    return [[round(v, 4) for v in b] for b in out]


def windows(path: str) -> list[list[float]]:
    from vision_r14_crops import busy_grid
    return V.busy_windows(busy_grid(path, None), 5, max_iou=0.25)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ask", "build"]); ap.add_argument("--set", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--people"); ap.add_argument("--k", type=int, default=3); ap.add_argument("--model", default="qwen4")
    a = ap.parse_args(argv)
    rows = A.select(a.set)
    if a.cmd == "ask":
        q = [r | {"prompt": PEOPLE, "look": "people"} for r in A.build(rows, a.model)]
        Path(a.out).write_text(json.dumps(q))
        return print(len(q), "requests")
    seen = {r["item"]: [f["box"] for f in r["findings"] if f["box"]] for r in A.rows_of(a.people) if not r.get("error")}
    miss = [r["id"] for r in rows if r["id"] not in seen]
    if miss:
        print(f"no people answer, busy areas only: {miss}", file=sys.stderr)
    with ProcessPoolExecutor(8) as ex:
        busy = list(ex.map(windows, [r["path"] for r in rows], chunksize=8))
    crops = {r["id"]: pick(seen.get(r["id"], []), b, a.k) for r, b in zip(rows, busy)}
    Path(a.out).write_text(json.dumps(crops))
    print(json.dumps({"pictures": len(crops), "crops": sum(map(len, crops.values())), "with_people": sum(bool(v) for v in seen.values())}))


if __name__ == "__main__":
    main()
