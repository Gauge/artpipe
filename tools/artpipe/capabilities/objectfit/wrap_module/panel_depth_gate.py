"""Measure and fit the two edges of a shell's side silhouette."""

import numpy as np

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill


def row_edges(mask):
    """Return occupied pixel-centre rows and the two outside pixel edges."""
    chosen = mask.any(axis=1)
    rows = np.flatnonzero(chosen)
    return (
        rows + 0.5,
        np.argmax(mask[rows], axis=1),
        mask.shape[1] - np.argmax(mask[rows, ::-1], axis=1),
    )


def profile_gate(mesh, camera, profiles, *, hidden=None, interval=0.02, tolerance=0.01):
    """Compare the front and back profile separately at every height station.

    The interval is a fraction of the card's occupied height. Tolerance is a
    fraction of the registered figure's height. A missing model row fails.
    """
    result = {}
    for key, mask in profiles.items():
        if not mask.any():
            continue
        view = camera["views"][key]
        pixels, inv = project(mesh.vertices, camera, view)
        front_left = np.sin(np.deg2rad(view["turn"])) > 0
        projected, _, _, _ = fill(
            pixels[mesh.faces], mask.shape[::-1], -inv[mesh.faces]
        )
        rows, lo, hi = row_edges(mask)
        heights = np.arange(interval, 1.0, interval)
        stations = rows[0] + heights * (rows[-1] - rows[0])
        closest = np.rint(stations - 0.5).astype(int)
        occupied = projected[closest] >= 0
        left = np.argmax(occupied, axis=1)
        right = mask.shape[1] - np.argmax(occupied[:, ::-1], axis=1)
        goal = np.column_stack(
            [np.interp(stations, rows, lo), np.interp(stations, rows, hi)]
        )
        actual = np.c_[left, right]
        covered = (hidden or {}).get(key)
        if covered is not None:
            from scipy.ndimage import binary_dilation

            near = binary_dilation(covered, iterations=2)
            edges = np.c_[np.rint(goal[:, 0]), np.rint(goal[:, 1]) - 1].astype(int)
            drawn = ~near[closest[:, None], edges].any(axis=1)
            if not drawn.any():
                result[key] = {"pass": None, "status": "covered", "sections": []}
                continue
            stations, goal, actual, occupied, heights = (
                data[drawn] for data in (stations, goal, actual, occupied, heights)
            )
        if not front_left:
            goal, actual = goal[:, ::-1], actual[:, ::-1]
        factor = camera["distance_m"] / view["focal_pixels"] * 1000.0
        limit_px = tolerance * view.get(
            "figure_height_px",
            camera.get(
                "figure_height_px",
                view.get("ground_row", mask.shape[0]) - view.get("crown_row", 0.0),
            ),
        )
        error = (actual - goal) * factor
        valid = occupied.any(axis=1)
        if valid.any():
            where, edge = np.unravel_index(np.argmax(np.where(valid[:, None], abs(error), -1.)), error.shape)
            peak = {"row_px": round(float(stations[where]), 3),
                    "edge": ("front", "back")[edge],
                    "difference_mm": round(float(error[where, edge]), 3)}
        else:
            peak = None
        result[key] = {
            "worst_location": peak,
            "first_missing_row_px": round(float(stations[~valid][0]), 3) if (~valid).any() else None,
            "pass": bool(valid.all() and np.all(abs(actual - goal) <= limit_px)),
            "limit_mm": float(limit_px * factor),
            "worst_mm": float(abs(error[valid]).max()) if valid.any() else None,
            "missing_rows": int(np.count_nonzero(~valid)),
            "sections": [
                {
                    "height_percent": round(float(h * 100), 2),
                    "row_px": round(float(row), 3),
                    "card_front_back_px": target.tolist(),
                    "shell_front_back_px": measured.tolist() if has_row else None,
                    "error_front_back_mm": np.round(diff, 3).tolist()
                    if has_row
                    else None,
                    "card_depth_mm": float(abs(target[1] - target[0]) * factor),
                    "shell_depth_mm": float(abs(measured[1] - measured[0]) * factor)
                    if has_row
                    else None,
                }
                for h, row, target, measured, diff, has_row in zip(
                    heights, stations, goal, actual, error, valid
                )
            ],
        }
    return result
