"""Check whether one view's visible outline can lie inside another view."""
from itertools import combinations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from capabilities.garmentextract.projection import project
from .wrap_module.plate_panels import camera_rays


def drawing_disagreements(vertices, camera, masks, edges, hidden, limit_mm):
    """Find incompatible outline rays within the fitted piece's depth range.

    Unknown or covered pixels can contain the piece. The depth range allows
    one tolerance beyond either end of the fitted piece. Report lower bounds
    on the disagreement, without assigning blame to either view.
    """
    rows = {}
    for angle, edge in edges.items():
        if angle not in camera["views"] or angle not in masks or len(edge) < 8:
            continue
        view = camera["views"][angle]
        view = dict(view, middle_row=view.get("middle_row", camera.get("middle_row")))
        possible = masks[angle].copy()
        if angle in hidden:
            possible |= hidden[angle]
        if not possible.any():
            continue
        clearance = distance_transform_edt(~possible)
        _, inv = project(vertices, camera, view)
        start = max(.002, 1 / inv.max() - limit_mm / 1000)
        end = 1 / inv.min() + limit_mm / 1000
        depth = np.linspace(start, end, 129)
        sampled = edge[np.linspace(0, len(edge) - 1, min(len(edge), 192), dtype=int)]
        eye, rays = camera_rays(sampled, camera, view)
        points = eye + rays[:, None] * depth[None, :, None]
        rows[angle] = view, clearance, sampled, points

    def conflicts(source, target):
        _, _, edge, points = rows[source]
        view, clearance, _, _ = rows[target]
        xy, inv = project(points.reshape(-1, 3), camera, view)
        distance = map_coordinates(
            clearance, [xy[:, 1] - .5, xy[:, 0] - .5],
            order=1, mode="constant", cval=0,
        )
        # Allow raster quantisation before comparing at the fitted depth.
        metric = np.maximum(0, distance - 1) * 1000 / (view["focal_pixels"] * inv)
        error = metric.reshape(points.shape[:2]).min(axis=1)
        indices = np.flatnonzero(error > limit_mm)
        if len(indices) < 3:
            return None
        worst = indices[np.argmax(error[indices])]
        return {
            "views": sorted((source, target)),
            "place": f"{source} outline at x={edge[worst, 0]:.1f}, y={edge[worst, 1]:.1f} px",
            "difference": round(float(error[worst]), 2),
            "unit": "mm",
            "limit": float(limit_mm),
            "what": "Visible outline lies outside the other drawing across the fitted depth range.",
        }

    report = []
    for a, b in combinations(sorted(rows), 2):
        mismatches = [hit for hit in (conflicts(a, b), conflicts(b, a)) if hit is not None]
        if mismatches:
            report.append(max(mismatches, key=lambda check: check["difference"]))
    return report


def outline_limit(angle, limit_mm, conflicts):
    """A midpoint fit can miss either drawing by half their separation."""
    difference = max((row["difference"] for row in conflicts
                      if angle in row["views"] and row["unit"] == "mm"), default=0)
    return limit_mm + difference / 2
