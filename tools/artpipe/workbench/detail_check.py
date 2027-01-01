"""Check marked strokes, cuts, slots and vents for shape in the exported mesh."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy.ndimage import binary_fill_holes

from capabilities.retexture import raster
from workbench.check_surface import Surface, picture, registered_details
from workbench.finish_check import lab
from workbench.sight import Sight, named_views


def pixels(row, name, size):
    points = np.asarray(row[name], float)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points) or
        not np.isfinite(points).all() or (points < 0).any() or (points >= size).any()):
        raise ValueError(f"{name} needs in-picture [x, y] marks")
    return points


def plane(points, camera):
    centre = points.mean(0)
    _, spread, axes = np.linalg.svd(points - centre, full_matrices=False)
    if len(spread) < 3 or spread[1] < 1e-4:
        raise ValueError("need at least three noncollinear rim marks")
    normal = axes[-1]
    if normal @ camera.back < 0:
        normal = -normal
    return centre, normal, float(np.max(abs((points - centre) @ normal)))


def check_one(surface, folder, entry, row):
    cam, target = picture(folder, entry)
    on = pixels(row, "feature_px", cam.size)
    rim = pixels(row, "rim_px", cam.size)
    minimum = float(row.get("depth_mm", .2))
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError("depth_mm must be positive")
    name = row["part"]
    select = np.array([surface.parts[i].name == name for i in surface.owner])
    rim_name = row.get("rim_part", name)
    low = np.floor(np.vstack((on, rim)).min(0)).astype(int)
    high = np.floor(np.vstack((on, rim)).max(0)).astype(int) + 2
    boost = max(1, min(4, 1024 // max(high - low)))
    cropped = Sight(cam.yaw, cam.pitch, cam.roll, cam.scale * boost, cam.at,
                    (cam.pixel - low) * boost, cam.distance, tuple((high - low) * boost))
    face, weights, _ = surface.rasterize(cropped, cropped.size, select)
    picks, witness = (np.floor((p - low + .5) * boost).astype(int) for p in (on, rim))
    f, wf = face[picks[:, 1], picks[:, 0]], weights[picks[:, 1], picks[:, 0]]
    if rim_name != name:
        around = np.array([surface.parts[i].name == rim_name for i in surface.owner])
        face, weights, _ = surface.rasterize(cropped, cropped.size, around)
    a, wa = face[witness[:, 1], witness[:, 0]], weights[witness[:, 1], witness[:, 0]]
    if (a < 0).any():
        raise ValueError(f"a rim mark misses {rim_name}")
    points = (surface.position[a] * wa[..., None]).sum(1)
    centre, normal, noise = plane(points, cam)
    if normal @ cam.back < .25:
        raise ValueError("the marked surface is too edge-on for a depth check")
    kind = row["kind"]
    recess = kind in ("cut", "slot", "engraving", "recess", "opening", "vent")
    if not recess and kind not in ("letter", "raised", "thread"):
        raise ValueError("choose cut, slot, engraving, recess, opening, vent, letter, raised or thread")
    opening = kind in ("opening", "vent")
    visible = f >= 0
    width_tol = max(minimum, noise * 2)
    expected = cam.on_plane(low + (picks[visible] + .5) / boost, centre, normal)
    found = (surface.position[f[visible]] * wf[visible, ..., None]).sum(1)
    offset = (found - expected) @ normal
    offsets = -offset if recess else offset
    geometric = np.zeros(len(on), dtype=bool)
    geometric[visible] = offsets >= width_tol
    # A through mark with another face behind it is checked to the declared wall depth.
    if opening:
        through = row.get("through_mm")
        geometric[visible] = False if through is None else offsets >= max(float(through), width_tol)
        if not visible.all():
            # The witness crop cannot tell exterior background from a hole.
            projected, _ = cam.project(surface.position[select])
            silhouette = raster.silhouette(projected, cam.size)
            enclosed = binary_fill_holes(silhouette) & ~silhouette
            x, y = np.floor(on[~visible]).astype(int).T
            geometric[~visible] = enclosed[y, x]
    out = {"at_px": on.tolist(), "kind": kind, "shape_mark_count": int(geometric.sum()),
           "marks": len(on), "depth_mm": np.round(offsets, 3).tolist(),
           "rim_plane_error_mm": round(noise, 3)}
    required = float(row.get("shape_share", .75))
    if not 0 < required <= 1:
        raise ValueError("shape_share must be greater than zero and at most one")
    if "max_depth_mm" in row:
        maximum = float(row["max_depth_mm"])
        if not np.isfinite(maximum) or maximum < minimum or opening:
            raise ValueError("max_depth_mm applies to raised or recessed details and must reach depth_mm")
        if (offsets > maximum + noise).any():
            return out | {"status": "fail", "representation": "shape exceeds marked relief depth",
                          "max_depth_mm": maximum}
    if geometric.mean() >= required:
        return out | {"status": "pass", "representation": "shape"}
    if not visible.any():
        return out | {"status": "not checked", "representation": "marks miss the named part"}
    if noise >= minimum and not geometric.any():
        return out | {"status": "not checked", "representation": "rim curvature exceeds requested depth; place closer rim marks"}
    base, _, normals, _, has_colour, has_normal = surface.samples(f[visible], wf[visible])
    baseline, _, rim_normals, _, _, _ = surface.samples(a, wa)
    base_change = float(np.median(np.linalg.norm(lab(base) - np.median(lab(baseline), axis=0), axis=1)))
    direction = np.median(rim_normals, axis=0)
    normal_change = float(np.median(np.linalg.norm(normals - direction, axis=1)))
    reference_rim, reference_on = (np.floor(p).astype(int) for p in (rim, on))
    photo_base = lab(target[reference_rim[:, 1], reference_rim[:, 0], :3] / 255)
    photo_on = lab(target[reference_on[:, 1], reference_on[:, 0], :3] / 255)
    reference_change = float(np.median(np.linalg.norm(photo_on - np.median(photo_base, axis=0), axis=1)))
    matches = []
    if has_colour.any() and base_change >= 5:
        matches.append("colour")
    if has_normal.any() and normal_change >= .14:
        matches.append("normal map")
    representation = "partial shape" if geometric.any() else "no shape or map contrast detected"
    if matches:
        representation = ("partial shape and " if geometric.any() else "contrast in ") + " and ".join(matches)
    return out | {"status": "fail", "representation": representation,
                  "colour_contrast": round(base_change, 2), "normal_contrast": round(normal_change, 3),
                  "sheet_contrast": round(reference_change, 2)}


def check(path, sheet, marks):
    sheet = Path(sheet)
    doc = json.loads(sheet.read_text())
    entries = [row for row in doc["views"] if row.get("reference", True)]
    entries.extend(entry for pair in registered_details(doc) for entry in pair)
    entries = named_views(entries)
    surface = Surface(path)
    rows = []
    available = {part.name for part in surface.parts}
    for row in marks["features"]:
        label = {key: row.get(key) for key in ("name", "part", "view")}
        try:
            if row["part"] not in available:
                result = {"status": "fail", "representation": "named part missing"}
            elif row["view"] not in entries:
                result = {"status": "not checked", "representation": "registered reference view missing"}
            else:
                result = check_one(surface, sheet.parent, entries[row["view"]], row)
        except (OSError, ValueError, KeyError) as error:
            result = {"status": "not checked", "representation": str(error)}
        rows.append(label | result)
    return {"status": "fail" if any(r["status"] == "fail" for r in rows) else
            ("not checked" if not rows or any(r["status"] == "not checked" for r in rows) else "pass"),
            "features": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("sheet")
    parser.add_argument("marks")
    args = parser.parse_args()
    try:
        result = check(args.model, args.sheet, json.loads(Path(args.marks).read_text()))
    except (OSError, ValueError, KeyError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result))
    return {"pass": 0, "fail": 1, "not checked": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
