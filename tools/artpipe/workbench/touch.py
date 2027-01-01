"""Does every part of a model rest on another? Names the parts that hang free and the gaps no picture shows.

    python touch.py MODEL.glb [--root PART] [--gap MM]

A part counts as held if a chain of touching parts leads from it to the root, by default the part with the largest surface.
Parts touch if they overlap or lie at most `gap` apart, by default a thousandth of the longest side.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")        # on a full machine large pages cost more than the work itself

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

from workbench.posed import Model
from workbench.sight import from_glb


class Skin:
    """Even samples on the surface of a part with the way it looks there."""

    def __init__(self, points, faces, step, rng):
        from scipy.spatial import cKDTree
        a, b, c = (points[faces[:, i]] for i in range(3))
        way = np.cross(b - a, c - a)
        double = np.linalg.norm(way, axis=1)
        self.area = double.sum() / 2
        count = int(np.clip(self.area / step ** 2, 400, 60000))
        pick = rng.choice(len(faces), count, p=double / double.sum())
        u = rng.random((count, 2))
        u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
        self.points = a[pick] + u[:, :1] * (b - a)[pick] + u[:, 1:] * (c - a)[pick]
        self.way = way[pick] / np.maximum(double[pick], 1e-300)[:, None]
        self.probes = np.concatenate([self.points, points[np.unique(faces)]])       # corners reach furthest
        self.step, self.low, self.high, self.tree = np.sqrt(self.area / count), points.min(0), points.max(0), cKDTree(self.points)


def apart(one, other, reach):
    """Smallest height of a sample of either part over the surface of the other: negative if they overlap."""
    least = np.inf
    for a, b in ((one, other), (other, one)):
        inside = ((a.probes >= b.low - reach) & (a.probes <= b.high + reach)).all(1)
        if not inside.any():
            continue
        points = a.probes[inside]
        far, near = b.tree.query(points)
        gap = points - b.points[near]
        height = (gap * b.way[near]).sum(1)
        beside = np.linalg.norm(gap - height[:, None] * b.way[near], axis=1)
        ok = beside < 1.5 * b.step                      # the nearest sample is really below or above the point
        least = min(least, height[ok].min() if ok.any() else np.inf, far.min())
    return float(least)


def touch(path, root=None, gap=None):
    parts = {n: (from_glb(p), f) for n, (p, f) in Model(path).parts.items() if len(f)}
    if root and root not in parts:
        raise ValueError(f"{path} has no part {root}. It has: {', '.join(parts)}")
    every = np.concatenate([p[np.unique(f)] for p, f in parts.values()])
    long = float(np.ptp(every, axis=0).max())
    gap, rng = long / 1000 if gap is None else gap, np.random.default_rng(17)
    skins = {n: Skin(p, f, long / 250, rng) for n, (p, f) in parts.items()}
    root = root or max(skins, key=lambda n: skins[n].area)
    names, held, nearest = list(skins), {n: set() for n in skins}, {n: (np.inf, None) for n in skins}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            box = np.maximum(skins[a].low - skins[b].high, skins[b].low - skins[a].high).max()
            if box > max(gap, long / 20):
                continue
            d = apart(skins[a], skins[b], max(gap, long / 20))
            if d <= gap:
                held[a].add(b)
                held[b].add(a)
            for n, o in ((a, b), (b, a)):
                nearest[n] = min(nearest[n], (d, o), key=lambda t: t[0])
    seen, todo = {root}, [root]
    while todo:
        new = held[todo.pop()] - seen
        seen |= new
        todo += new
    free = [{"part": n, "nearest": nearest[n][1], "gap_mm": round(nearest[n][0], 3) if nearest[n][1] else None} for n in names if n not in seen]
    return {"ok": not free, "root": root, "parts": len(names), "gap_mm": round(gap, 4), "free": free, "touches": {n: sorted(held[n]) for n in names}}


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--root")
    parser.add_argument("--gap", type=float)
    args = parser.parse_args(argv)
    print(json.dumps(touch(args.model, args.root, args.gap)))


def main(argv=None):
    try:
        run(argv)
        return 0
    except KeyError as e:
        what = f"{e} is missing"
    except (ValueError, OSError) as e:
        what = str(e)
    print(json.dumps({"ok": False, "error": what}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
