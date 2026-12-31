"""Measure depth on a registered proxy. The proxy never supplies a front contour."""

from itertools import permutations, product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .sheet import _fragments


def _fit(xyz, low, high):
    scales = (high-low)/np.ptp(xyz[:, :2], 0)
    moved = (xyz - (xyz.max(0) + xyz.min(0))/2)*np.r_[scales, np.sqrt(scales.prod())]
    moved[:, :2] += (high+low)/2
    return moved


def register(mesh, mask):
    """Fit image extents under proper cardinal rotations. Scale depth by geometric mean."""
    import trimesh
    obj = trimesh.load(mesh, force="mesh", process=False)
    if not len(obj.faces) or not mask.any():
        raise ValueError("empty generated solid or subject mask")
    if len(obj.faces) > 150000:
        raise ValueError("proxy exceeds 150000 faces, run mesh with faces=16000")
    pts = np.argwhere(mask)[:, ::-1]
    low, high = pts.min(0), pts.max(0)
    ratio = min(1., 360/max(mask.shape))
    small = cv2.resize(mask.astype("uint8"), None, fx=ratio, fy=ratio, interpolation=cv2.INTER_NEAREST)
    best = -1
    aligned = best_mask = None
    for axes in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            basis = np.eye(3)[:, axes]*signs
            if np.linalg.det(basis) < 0:
                continue
            rotated = obj.vertices @ basis
            # Reject implausible aspect changes even if they fill the silhouette.
            scale = (high-low) / np.maximum(1e-9, np.ptp(rotated[:, :2], 0))
            if max(scale) > 1.45*min(scale):
                continue
            v = _fit(rotated, low, high)
            pixels = np.rint(v[:, :2]*ratio).astype("int32")
            trial = np.zeros_like(small)
            for triangle in pixels[obj.faces]:
                cv2.fillConvexPoly(trial, triangle, 1)
            score = np.sum(trial & small) / np.sum(trial | small)
            if score > best:
                best, aligned, best_mask = score, v, trial
    if aligned is None or best_mask is None:
        raise ValueError("no proxy orientation matches the picture aspect, supply another front")
    # Refine only the camera shift, leaving local disagreements measurable.
    try:
        _, affine = cv2.findTransformECC(small, best_mask, np.eye(2, 3, dtype="f"),
                                         cv2.MOTION_TRANSLATION,
                                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .0001))
        aligned[:, :2] -= affine[:, 2] / ratio
    except cv2.error:
        pass
    # Fit a single camera to the whole proxy. No separate part is moved.
    aligned = _camera(aligned, obj.faces, mask)
    h, w = mask.shape
    size = max(h, w)
    lower = np.full(size*size, np.inf)
    upper = np.full(size*size, -np.inf)
    tri = aligned[obj.faces]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    for pixel, z, _ in _fragments(tri[abs(normal[:, 2]) > 1e-8], size):
        np.minimum.at(lower, pixel, z)
        np.maximum.at(upper, pixel, z)
    return (lower.reshape(size, size)[:h, :w], upper.reshape(size, size)[:h, :w])


def _camera(xyz, faces, mask):
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    proxy = np.zeros(mask.shape, "uint8")
    for triangle in np.rint(xyz[faces, :2]).astype("int32"):
        cv2.fillConvexPoly(proxy, triangle, 1)
    center = np.mean(xyz[:, :2], 0)
    span = max(mask.shape)
    target, guess = _edges(mask), _edges(proxy > 0)
    dt, dg = _distance(target), _distance(guess)
    x, y = [np.argwhere(e)[::3, ::-1]-center for e in (guess, target)]

    def pose(params):
        angle, tx, ty, sx, sy = params
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, s], [-s, c]])*[sx, sy], np.array([tx, ty])*span

    def residual(params):
        matrix, shift = pose(params)
        a = x @ matrix + shift + center
        b = (y-shift) @ np.linalg.inv(matrix) + center
        return np.r_[map_coordinates(dt, a.T[::-1], order=1, mode="nearest", output=float),
                     map_coordinates(dg, b.T[::-1], order=1, mode="nearest", output=float)]

    fit = least_squares(residual, [0, 0, 0, 1, 1], loss="linear",
                        max_nfev=24, bounds=([-.08, -.05, -.05, .92, .92], [.08, .05, .05, 1.08, 1.08]))
    matrix, shift = pose(fit.x)
    return np.column_stack(((xyz[:, :2]-center) @ matrix + shift + center,
                            xyz[:, 2]*np.sqrt(np.linalg.det(matrix))))


def _sections(mask, front, rear, line=None, count=7):
    points = np.argwhere(mask)[:, ::-1].astype(float)
    if len(points) < 9:
        return []
    if line:
        a, b = np.array(line)
        axis = (b-a)/np.linalg.norm(b-a)
    else:
        axis = np.linalg.eigh(np.cov(points.T))[1][:, 1]
    normal = np.array([-axis[1], axis[0]])
    u, v = points @ axis, points @ normal
    thickness = (rear[mask]-front[mask])
    sections = []
    low, high = np.percentile(u, [7, 93])
    for t in np.linspace(low, high, count):
        select = abs(u-t) <= max(1.5, .018*(high-low))
        if select.sum() < 4:
            continue
        across = v[select]
        mid = (across.min()+across.max())/2
        width = np.ptp(across)+1
        depth = np.percentile(thickness[select], 95)
        if depth <= 0:
            continue
        # Compare the observed chord thickness to ellipse and rounded-box profiles.
        x = np.clip(abs(across-mid)*2/width, 0, 1)
        y = thickness[select]/depth
        errors = {}
        for n in [2, 4, 20]:
            errors[n] = np.mean(abs(y - np.maximum(0, 1-x**n)**(1/n)))
        kind = {2: "round" if .83 < depth/width < 1.2 else "oval", 4: "rounded", 20: "flat"}
        sections.append(dict(at=(axis*t+normal*mid).round(2).tolist(), width=round(float(width), 2),
                             depth=round(float(depth), 2), kind=kind[min(errors, key=errors.get)]))
    return sections


def _edges(mask):
    return mask & ~cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)


def _distance(edges):
    return cv2.distanceTransform((~edges).astype("uint8"), cv2.DIST_L2, 5)


def measure(reading, folder, mesh, surfaces=None):
    """Measure the proxy inside the actual part masks. Prefer rules on thin or hidden parts."""
    folder = Path(folder)
    def mask(path):
        with Image.open(folder/path) as image:
            return np.array(image.convert("L")) > 127

    source = mask(reading["pictures"]["front"]["mask"])
    front, rear = register(mesh, source) if surfaces is None else surfaces
    found = rear > front
    if not found.any():
        raise ValueError("empty proxy projection, use a closed uncompressed GLB")
    agreement = np.sum(source & found)/np.sum(source | found)
    expected, predicted = _edges(source), _edges(found)
    distance = _distance(predicted)
    errors = np.r_[distance[expected], _distance(expected)[predicted]]
    height = np.ptp(np.nonzero(source)[0])+1
    valid = source & found
    if not valid.any():
        raise ValueError("proxy misses the source, check the supplied subject mask")
    baseline = np.percentile(front[valid], 5)
    front, rear = front-baseline, rear-baseline
    report = dict(overlap=round(float(agreement), 4), median_px=round(float(np.median(errors)), 2),
                  worst_px=round(float(errors.max()), 2), parts={})
    for p in reading["parts"]:
        if "mask" not in p:
            continue
        area = mask(p["mask"])
        if area.shape != source.shape or not area.any():
            raise ValueError(f"{p['id']} needs a nonempty source-size mask")
        visible = area & valid
        coverage = visible.sum()/area.sum()
        ext = area & expected
        error = float(np.percentile(distance[ext], 95))/height if ext.any() else 1
        # An enclosed detail has no corresponding silhouette on the proxy.
        # A sparse or thin projection can be swallowed by the bulk behind it.
        thin = cv2.distanceTransform(area.astype("uint8"), cv2.DIST_L2, 5).max() < .026*height
        weak = thin or p["kind"] in ("gear", "pinion", "rod", "spring") or "spokes" in p
        trust = min(coverage, .3 if weak or error > .02 or coverage < .94 else 1.)
        sections = _sections(visible, front, rear, p.get("line"))
        if len(sections) < 5:
            trust = min(trust, .3)
        item = dict(source="generated solid", trust=round(float(trust), 3), sections=sections)
        if visible.any():
            item.update(front=round(float(np.percentile(front[visible], 2)), 2),
                        rear=round(float(np.percentile(rear[visible], 98)), 2))
        p["depth"] = item
        report["parts"][p["id"]] = dict(trust=item["trust"], coverage=round(float(coverage), 3),
                                         outline_error=round(float(error), 4) if ext.any() else None)
    vis = np.zeros((*source.shape, 3), "uint8")
    vis[found] = [190, 85, 55]
    vis[source] = [49, 120, 201]
    vis[valid] = [80, 168, 122]
    Image.fromarray(vis).save(folder/"registration.png")
    return report
