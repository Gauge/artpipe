"""Measure directions and narrow edges in registered form photographs."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def photo_evidence(sheet, shots):
    """Attach the measured pixels of a photosheet when it carries source maps."""
    sheet = Path(sheet)
    for item in json.loads(sheet.read_text())["views"]:
        shot = shots.get(item.get("name"))
        if shot is None:
            continue
        path = (sheet.parent / item["image"]).with_suffix(".from.png")
        if not path.is_file():
            continue
        with Image.open(path) as image:
            ink = np.asarray(image.convert("RGB"))
        if ink.shape[:2] != shot.solid.shape:
            raise ValueError(f"{path.name} and its registered picture differ in size")
        shot.measured = (ink == (70, 170, 90)).all(2) | (ink == (235, 190, 50)).all(2)


def image_axis(shot, mask):
    """A projected centreline from the middle of an elongated silhouette."""
    y, x = np.nonzero(mask)
    if len(x) < 40:
        return None
    if hasattr(shot, "measured") and shot.measured[y, x].mean() < .8:
        return None
    points = np.column_stack((x + .5, y + .5))
    centre = np.mean(points, axis=0)
    variance, directions = np.linalg.eigh(np.cov((points - centre).T))
    if variance[-1] < 5 * max(variance[0], .25):
        return None
    along, across = directions[:, 1], directions[:, 0]
    t, u = (points - centre) @ along, (points - centre) @ across
    start, end = np.quantile(t, (.12, .88))
    centres, marks, widths = [], [], []
    for a, b in zip(np.linspace(start, end, 12)[:-1], np.linspace(start, end, 12)[1:]):
        here = u[(t >= a) & (t < b)]
        if len(here) >= 4:
            low, high = np.quantile(here, (.03, .97))
            centres.append((low + high) / 2)
            widths.append(high - low)
            marks.append((a + b) / 2)
    if len(centres) < 7 or min(widths) < .55 * max(widths):
        return None
    slope, offset = np.polyfit(marks, centres, 1)
    if np.std(np.asarray(centres) - (slope * np.asarray(marks) + offset)) > max(.65, .07 * np.median(widths)):
        return None
    direction = along + slope * across
    world = direction[0] * shot.cam.right - direction[1] * shot.cam.up
    plane = np.cross(shot.cam.back, world)
    plane /= np.linalg.norm(plane)
    point = shot.cam.rays(centre + offset * across)[0]
    return plane, float(point @ plane)


def axis_from_views(shots, masks, initial):
    """Intersect projected axis planes, with independent angles and repeat evidence."""
    evidence = [(name, line) for name, mask in masks.items()
                if shots[name].whole and shots[name].cam.distance is None
                and (line := image_axis(shots[name], mask)) is not None]
    if len(evidence) < 2:
        return None
    planes = np.stack([line[0] for _, line in evidence])
    offsets = np.array([line[1] for _, line in evidence])
    _, singular, frame = np.linalg.svd(planes, full_matrices=True)
    if singular[1] < .25:
        return None
    axis = frame[-1]
    if axis @ initial < 0:
        axis = -axis
    residual = abs(planes @ axis)
    if np.max(residual) > .07:
        return None
    centre = np.linalg.lstsq(np.vstack([planes, axis]), np.r_[offsets, 0.], rcond=None)[0]
    mismatch = np.max(abs(planes @ centre - offsets))
    return axis, centre, {"views": [n for n, _ in evidence],
                           "repeat_degrees": round(float(np.degrees(np.arcsin(residual.max()))), 2),
                           "centre_residual_mm": round(float(mismatch), 3)}


def edge_width(shot, mask, normal, centre, thickness):
    """Width from subpixel alpha integrals across a narrow silhouette edge."""
    if shot.cam.distance is not None or abs(shot.cam.back @ normal) > .004:
        return None
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    d = np.array([shot.cam.right @ normal, -shot.cam.up @ normal])
    d /= np.linalg.norm(d)
    t = np.array([-d[1], d[0]])
    xy = np.column_stack((x + .5, y + .5))
    span = np.quantile(xy @ t, [.17, .83])
    if span[1] - span[0] < 8:
        return None
    middle = shot.cam.project(centre)[0] @ d
    half = max(4, 1.6 * thickness * shot.cam.scale)
    offsets = np.arange(-half, half + .125, .125)
    lines = np.linspace(*span, 19)[:, None, None] * t + (middle + offsets)[None, :, None] * d

    def sample(field, order):
        return ndimage.map_coordinates(field, [lines[..., 1] - .5, lines[..., 0] - .5], order=order, mode="constant", cval=0)

    alpha, owned = sample(shot.alpha, 1), sample(mask, 0)
    measured = sample(shot.measured, 0) if hasattr(shot, "measured") else np.ones(owned.shape, bool)
    widths = []
    for coverage, label, evidence in zip(alpha, owned, measured):
        # A continuous strip needs sky on both sides and belongs to this part.
        active = np.flatnonzero(coverage > .03)
        if len(active) < 3 or active[0] < 2 or active[-1] >= len(offsets) - 2:
            continue
        if np.diff(active).max() > 2 or label.sum() < .40 * (coverage > .5).sum() or not label.any():
            continue
        if not evidence[coverage > .5].size or evidence[coverage > .5].mean() < .75:
            continue
        widths.append(float(coverage.sum() * .125 / shot.cam.scale))
    if len(widths) < 7:
        return None
    return float(np.median(widths)), float(np.ptp(np.quantile(widths, [.15, .85]))), len(widths)


def width_from_views(shots, masks, normal, centre, expected):
    """Independent and repeated edge observations, with a sampling and spread bound."""
    rows = []
    for name, mask in masks.items():
        shot = shots[name]
        if not shot.whole or not (found := edge_width(shot, mask, normal, centre, expected)):
            continue
        value, spread, count = found
        if .35 * expected <= value <= 2 * expected:
            rows.append({"view": name, "width_mm": value, "spread_mm": spread,
                         "samples": count, "pixel_mm": 1 / shot.cam.scale})
    if len(rows) < 2:
        return None
    values = np.array([row["width_mm"] for row in rows])
    estimate = float(np.median(values))
    uncertainty = max(max(abs(values - estimate)),
                      max(.5 * row["spread_mm"] + .25 * row["pixel_mm"] for row in rows))
    if uncertainty > .25 * estimate:
        return None
    return estimate, {"uncertainty_mm": round(float(uncertainty), 3),
                      "repeat_spread_mm": round(float(np.ptp(values)), 3),
                      "views": [{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in rows]}
