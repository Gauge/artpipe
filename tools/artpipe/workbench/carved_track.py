"""Propose same-mark observations for carved.py from orthographic sheet views."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from depth_map import eight_bit
from workbench import carved, carved_evidence as evidence


def features(view, grid, low, step, plane, axes):
    xy, _ = view.camera.project(grid)
    x, y = (xy - .5).astype("f4").transpose(2, 0, 1)
    with Image.open(view.path) as source:
        image = np.asarray(eight_bit(source).convert("RGBA"))
    image = cv2.remap(image, x, y, cv2.INTER_LINEAR)
    grey = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    valid = image[..., 3] > 240
    if view.mask is not None:
        valid &= cv2.remap(view.mask, x, y, cv2.INTER_NEAREST) == 255
    valid = cv2.erode(valid.astype("u1"), np.ones((13, 13), "u1")) * 255
    detector = cv2.SIFT_create(nfeatures=3500, contrastThreshold=.014)
    keys, descriptor = detector.detectAndCompute(grey, valid)
    if not keys:
        return np.empty((0, 3)), np.empty((0, 2)), np.empty((0, 128), "f4")
    uv = np.array([key.pt for key in keys]) * step + low
    xyz = np.column_stack((uv, np.full(len(uv), plane))) @ axes
    return xyz, view.camera.project(xyz)[0], descriptor


def pairs(a, b, first, second, axes, low, high, step):
    xyz, px, da = first
    other, py, db = second
    if len(da) < 2 or len(db) < 2:
        return []
    # The rectified epipolar segment is the transfer of the near and far
    # endpoints of a reference ray into the second image and back onto the plane.
    center = float((low[2] + high[2]) / 2)
    near, far = [a.camera.on_plane(px, d * axes[2], axes[2]) for d in (low[2], high[2])]
    lo, hi = [b.camera.on_plane(b.camera.project(p)[0], center * axes[2], axes[2]) @ axes[:2].T
              for p in (near, far)]
    travel = hi - lo
    reach = np.linalg.norm(travel, axis=1)
    along = travel / np.maximum(reach[:, None], 1e-8)
    delta = (other @ axes[:2].T)[None] - lo[:, None]
    t = np.einsum("ijk,ik->ij", delta, along)
    err = np.einsum("ijk,ik->ij", delta, along[:, ::-1] * [-1, 1])
    allow = (abs(err) <= 4 * step) & (t >= -step) & (t <= reach[:, None] + step)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    allowed = allow.astype("u1")
    forward = matcher.knnMatch(da, db, k=2, mask=allowed)
    reverse = matcher.match(db, da, mask=np.ascontiguousarray(allowed.T))
    paired = {p.queryIdx: p.trainIdx for p in reverse}
    matches = []
    for candidates in forward:
        if not candidates:
            continue
        best = candidates[0]
        competitor = candidates[1].distance if len(candidates) == 2 else 275.
        i, j = best.queryIdx, best.trainIdx
        if best.distance > 235 or best.distance >= .79 * competitor or paired.get(j) != i:
            continue
        starts, directions = zip(a.camera.rays(px[i]), b.camera.rays(py[j]))
        at = evidence.intersect(np.array(starts), np.array(directions))
        if not ((low - step <= at @ axes.T) & (at @ axes.T <= high + step)).all():
            continue
        pixels = {a.name: px[i].tolist(), b.name: py[j].tolist()}
        if any(np.linalg.norm(view.camera.project(at)[0] - pixels[view.name]) > 3
               for view in (a, b)):
            continue
        matches.append((best.distance / competitor, at, pixels))
    return matches


def propose(sheet, config_path, names, outward, spacing):
    config = json.loads(config_path.read_text()) if config_path else {}
    doc, views = evidence.read_sheet(sheet, config, config_path.parent if config_path else sheet.parent)
    cameras = [views[name] for name in names]
    axes = evidence.basis(outward)
    if len(set(names)) != len(names) or len(cameras) < 2:
        raise ValueError("give at least two different view names")
    if any(v.camera.distance or v.camera.back @ axes[2] < .25 for v in cameras):
        raise ValueError("tracking needs orthographic cameras looking at the same side of the patch")
    world_low, world_high = carved.bound(doc, config)
    corners = np.array(list(itertools.product(*zip(world_low, world_high)))) @ axes.T
    low, high = corners.min(0), corners.max(0)
    extent = np.ptp(corners[:, :2], axis=0)
    step = float(extent.max()) / 790
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing_mm must be positive")
    uv = np.meshgrid(*(np.arange(a - 8 * step, b + 8 * step, step)
                       for a, b in zip(low[:2], high[:2])))
    plane = float((low[2] + high[2]) / 2)
    grid = np.stack((*uv, np.full(uv[0].shape, plane)), -1) @ axes
    images = [features(view, grid, low[:2] - 8 * step, step, plane, axes) for view in cameras]
    first, *other = cameras
    matches = []
    for view, image in zip(other, images[1:]):
        if first.camera.back @ view.camera.back > np.cos(np.radians(8.)):
            continue
        matches.extend(pairs(first, view, images[0], image, axes, low, high, step))
    if not matches:
        return []
    xyz = np.array([at for _, at, _ in matches]) @ axes.T
    neighbours = cKDTree(xyz[:, :2])
    ranked = np.argsort([rank for rank, _, _ in matches])
    selected = []
    for i in ranked:
        at = xyz[i]
        near = neighbours.query_ball_point(at[:2], max(spacing * 2.6, 10 * step))
        drift = np.linalg.norm(xyz[near, :2] - at[:2], axis=1)
        agree = abs(xyz[near, 2] - at[2]) < .18 * drift + max(8 * step, 2.)
        if agree.sum() < max(4, .62 * len(near)):
            continue
        if selected and (np.linalg.norm(xyz[selected, :2] - at[:2], axis=1) < spacing).any():
            continue
        selected.append(i)
    return [{"name": f"track_{i + 1:04d}", "pixels": matches[idx][2]}
            for i, idx in enumerate(selected)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sheet", type=Path)
    p.add_argument("--evidence", type=Path, help="use the part's masks and bounds, when supplied")
    p.add_argument("--views", nargs="+", required=True, help="first view is the common witness")
    p.add_argument("--outward", nargs=3, type=float, default=(0, 0, 1))
    p.add_argument("--spacing-mm", type=float, default=5.)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        marks = propose(args.sheet, args.evidence, args.views, args.outward, args.spacing_mm)
        with args.out.open("x") as target:
            json.dump({"marks": marks}, target, indent=2)
    except (OSError, ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({"ok": True, "proposals": len(marks)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
