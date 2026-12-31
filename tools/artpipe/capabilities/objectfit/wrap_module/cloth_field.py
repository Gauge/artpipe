"""Measure the visible, registered boundaries of a garment before painting."""

from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from capabilities.garmentextract.projection import project
from capabilities.retexture.raster import fill
from mask_distance import precise_distance


def observations(camera, pictures, center, registered=None):
    result = []
    for a in ("000", "090", "180", "270"):
        with Image.open(pictures[a]) as image:
            seen = np.asarray(image.convert("RGBA"))[:, :, 3] > 127
        view = dict(camera["views"].get(a) or camera["views"][str(int(a))])
        view.setdefault("tilt_down_degrees", 0.0)
        if "middle_row" not in view and "middle_row" not in camera:
            view["middle_row"] = (
                view["ground_row"]
                - camera["height_m"] * view["pixels_per_metre_at_ground"]
            )
        own = seen & ~cv2.erode(
            seen.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        ).astype(bool)
        folder = Path(pictures[a]).parent
        label = (
            folder.parent
            / "_work"
            / "00-dressed"
            / "labels"
            / a
            / (folder.name + ".png")
        )
        visible = seen
        if registered is not None or label.is_file():
            if registered is not None:
                visible = registered[a]
            else:
                with Image.open(label) as mask:
                    visible = np.array(mask.convert("L")) > 127
            if visible.shape != seen.shape:
                raise ValueError(
                    "Register the garment label at sheet resolution and rerun."
                )
            visible = cv2.dilate(
                visible.astype("uint8"), np.ones((5, 5), np.uint8)
            ).astype(bool)
        result.append(
            dict(
                camera=camera,
                view=view,
                angle=int(a),
                axes=np.eye(3),
                pos=center.copy(),
                side=0,
                limit=0.004 * view["focal_pixels"] / camera["distance_m"],
                edges=SimpleNamespace(
                    seen=seen, own=own & visible, contour=own, visible=visible
                ),
            )
        )
    return result


def longest(flags):
    if flags.all():
        return 1.0
    v = np.roll(flags, -np.argmin(flags))
    lengths = np.diff(np.flatnonzero(np.diff(np.r_[0, v, 0])).reshape(-1, 2), axis=1)
    return float(lengths.max(initial=0) / len(flags))


def inspect(points, faces, observations):
    results = {}
    for o in observations:
        view = o["view"]
        xy, inv = project(points, o["camera"], view)
        seen = o["edges"].seen
        ids = fill(xy[faces], seen.shape[::-1], -inv[faces])[0]
        mask = ids >= 0
        if not mask.any() or not seen.any():
            raise ValueError(
                "An outline is empty. Check the registered masks and camera and rerun."
            )
        mm = 1000 / (view["focal_pixels"] * np.median(inv))
        distances = []
        run = 0.0
        edges = o["edges"]
        coords = np.argwhere(edges.contour)
        tree = cKDTree(coords)
        for a, b in ((mask, seen), (seen, mask)):
            border = b & ~cv2.erode(
                b.astype("uint8"), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            ).astype(bool)
            distance = precise_distance(border)
            for contour in cv2.findContours(
                a.astype("uint8"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
            )[0]:
                x, y = contour[:, 0].T
                d = distance[y, x] * mm
                near = coords[tree.query(np.column_stack((y, x)))[1]]
                active = edges.own[tuple(near.T)]
                distances.extend(d[active])
                run = max(
                    run, longest((d > 15) & active) * len(d) / max(1, edges.own.sum())
                )
        p95 = float(np.percentile(distances, 95)) if distances else 0.0
        hem = float(abs(np.nonzero(mask)[0].max() - np.nonzero(seen)[0].max()) * mm)
        hem_seen = edges.own[np.nonzero(seen)[0].max() - 1 :].any()
        results[f"{o['angle']:03d}"] = dict(
            visible_edge_px=int(edges.own.sum()),
            hem_seen=bool(hem_seen),
            p95_mm=p95,
            over_15_fraction=run,
            hem_mm=hem,
            passes=p95 <= 8 and run <= 0.03 and (not hem_seen or hem <= 8),
        )
    return results


def require_outline(name, results, folder):
    import json
    from pathlib import Path

    path = Path(folder) / f"{name}-outline.json"
    path.write_text(json.dumps(results, indent=2))
    failed = [a for a, item in results.items() if not item["passes"]]
    if failed:
        raise ValueError(
            f"{name}: outline failed before paint in {', '.join(failed)}. "
            f"Check the registered cutouts against {path.name} and rerun the same command."
        )


def fit_sections(
    mesh, parts, camera, pictures, name, destination, *, shoes=None, registered=None
):
    """Fit an indexed two-wall wrap, keeping the UV, rig and rim correspondence.

    This call is deliberately gated. Diagnostics from the trial volume
    alone are not authorisation to paint or publish the shell.
    """
    import trimesh
    from .smooth_sections import volume

    points = np.array(mesh.vertices)
    count = len(mesh.metadata["proof_exterior"])
    if count == 0 or len(points) < 2 * count:
        raise ValueError(
            f"{name}: supply the exterior with its matching lining and rerun."
        )
    faces = mesh.faces[(mesh.faces < count).all(1)]
    exterior = trimesh.Trimesh(points[:count], faces, process=False)
    obs = observations(camera, pictures, exterior.centroid * 1000, registered)
    masks = {f"{o['angle']:03}": o["edges"].seen for o in obs}
    fit = volume(
        exterior, masks, camera, parts.joints, parts.mesh.vertices, parts.labels, shoes
    )
    result = inspect(fit, faces, obs)
    require_outline(name, result, destination)
    # The two walls are in the same order. Nearest neighbours across
    # the fork could otherwise attach the lining to the opposite leg.
    motion = fit - points[:count]
    donor = cKDTree(points[:count])
    new = points.copy()
    new[:count] = fit
    new[count : 2 * count] += motion
    if len(new) > 2 * count:
        new[2 * count :] += motion[donor.query(points[2 * count :])[1]]
    for key in ("proof_openings", "neck_rim"):
        if key in mesh.metadata:
            old = mesh.metadata[key]
            mesh.metadata[key] = old + motion[donor.query(old)[1]]
    mesh.vertices = new
    mesh.metadata["proof_exterior"] = new[:count]
    return result
