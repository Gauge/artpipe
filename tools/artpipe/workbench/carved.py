"""Build a quad mesh from a registered sheet, optional part masks and geometric witnesses."""
import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from capabilities.retexture.raster import nearest_faces
from workbench import carved_evidence as evidence, carved_mesh as mesh
from workbench.sight import from_glb


def bound(doc, config):
    if "bounds_mm" in config:
        low, high = [evidence.point(v) for v in config["bounds_mm"]]
    elif "low" in doc and "high" in doc:
        corners = from_glb(list(itertools.product(*zip(doc["low"], doc["high"]))))
        low, high = corners.min(0), corners.max(0)
    else:
        raise ValueError("give bounds_mm or include the object's low/high bounds in the sheet")
    if not np.isfinite([low, high]).all() or (high <= low).any():
        raise ValueError("invalid reconstruction bounds")
    return low, high


def grid_slabs(shape, low, step):
    yz = np.indices(shape[1:], dtype=np.float32).reshape(2, -1).T
    count = max(1, 180000 // len(yz))
    for i in range(0, shape[0], count):
        end = min(i + count, shape[0])
        x = np.repeat(np.arange(i, end), len(yz))
        points = low + step * np.column_stack((x, np.tile(yz, (end - i, 1))))
        yield slice(i, end), points


def guard_probes(view, step):
    """Sample real foreground just inside the silhouette, clear of unknown pixels."""
    mask = (view.mask == 255).astype("u1")
    inset = cv2.erode(mask, np.ones((3, 3), "u1"))
    lines, _ = cv2.findContours(inset, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    stride = max(1, int(step * view.camera.scale))
    packed = [line[::stride, 0] for line in lines if len(line) > 3 * stride]
    if not packed:
        return np.empty((0, 2))
    xy = np.concatenate(packed)
    near = view.distance[xy[:, 1], xy[:, 0]] > -3.
    return xy[near] + .5


def guard_outlines(field, low, step, cut, views):
    """Retain one feasible hull point per outline ray where the proposed cut loses it."""
    high = low + step * (np.asarray(field.shape) - 1)
    corners = np.array(list(itertools.product(*zip(low, high))))
    span = int(np.ceil(2 * np.linalg.norm(high - low) / step))
    grid = np.linspace(0., 1., span)
    raised = np.zeros_like(cut.cap)
    points = np.array([mark.xyz for mark in cut.marks if mark.kind != "assumed"]).reshape(-1, 3)
    witnesses = cKDTree(points @ cut.axes[:2].T) if len(points) else None
    views_by_lift = Counter()
    for view in views:
        px = guard_probes(view, step)
        for start in range(0, len(px), max(1, 100000 // span)):
            origins, directions = view.camera.rays(px[start:start + max(1, 100000 // span)])
            t = corners @ directions.T - (origins * directions).sum(1)
            depth = t.min(0)[:, None] + (np.ptp(t, axis=0)[:, None] * grid)
            xyz = (origins[:, None, :] + depth[..., None] * directions[:, None, :]).reshape(-1, 3)
            hull = mesh.sample(field, (xyz - low) / step).reshape(-1, span)
            cut_d = cut.measure(xyz).reshape(hull.shape)
            vals = evidence.smooth_max(hull, cut_d, cut.rounding)
            needs = (vals.min(1) > -.12 * step) & (hull.min(1) < -.25 * step)
            if not needs.any():
                continue
            choice = cut_d[needs] + 2 * np.maximum(0, hull[needs] + .65 * step)
            candidate_xyz = xyz.reshape(*hull.shape, 3)[needs]
            allowed = hull[needs] <= -.25 * step
            if cut.guard_band:
                band_view, width = cut.guard_band
                in_band = band_view.measure(candidate_xyz.reshape(-1, 3)).reshape(allowed.shape)
                allowed &= in_band >= -width
                choice -= .18 * in_band
            if witnesses is not None:
                distance, idx = witnesses.query(candidate_xyz @ cut.axes[:2].T)
                dx = (candidate_xyz - points[idx]) @ cut.axes[2]
                choice += .32 * distance + np.maximum(0, dx - step) * np.exp(-.5 * (distance / (2 * step)) ** 2)
            choice[~allowed] = np.inf
            row = np.flatnonzero(allowed.any(1))
            if not len(row):
                continue
            which = choice.argmin(1)
            which = which[row]
            uv = (candidate_xyz[row, which] @ cut.axes[:2].T - cut.origin) / cut.step
            index = np.rint(uv).astype(int)
            lift = np.maximum(0, cut_d[needs][row, which] + max(.4 * step, .4 * cut.rounding))
            np.maximum.at(raised, tuple(index.T), lift)
            views_by_lift[view.name] += len(lift)
    radius = max(1, int(cut.guard / cut.step))
    positive = raised[raised > 0]
    if len(positive):
        axis = np.arange(-2 * radius, 2 * radius + 1) / radius
        radial = axis[:, None] ** 2 + axis[None, :] ** 2
        penalty = max(step, float(np.percentile(positive, 85)))
        broad = ndimage.grey_dilation(raised, footprint=radial <= 4., structure=-penalty * radial)
        tapered = ndimage.gaussian_filter(broad, max(1., radius * .34), mode="constant")
        cut.cap += 1.1 * tapered
    return dict(views_by_lift)


def volume(low, shape, step, masks, charts, contacts, smooth, slack):
    field = np.empty(shape, np.float32)
    for slab, xyz in grid_slabs(shape, low, step):
        hull = np.maximum.reduce([view.measure(xyz, slack) for view in masks])
        field[slab] = np.clip(hull, -30 * step, 30 * step).reshape(field[slab].shape)
    if smooth:
        ndimage.gaussian_filter(field, smooth / step, output=field, mode="nearest")

    for seam in contacts:
        if seam.trim:
            for slab, xyz in grid_slabs(shape, low, step):
                values = field[slab].ravel()
                values[:] = np.maximum(values, seam.measure(xyz))

    guards = []
    for cut in charts:
        if cut.guard:
            passes = [guard_outlines(field, low, step, cut, masks) for _ in range(2)]
            guards.append({"chart": cut.name, "outline_rays_adjusted": passes})
        for slab, xyz in grid_slabs(shape, low, step):
            values = field[slab].ravel()
            values[:] = evidence.smooth_max(values, cut.measure(xyz), cut.rounding)
    for axis in range(3):
        if np.take(field, [0, -1], axis=axis).min() <= 0:
            raise ValueError("the solid touches the search bounds; add views or widen bounds_mm")
    return field, guards


def evidence_map(points, faces, views, charts, contacts, slack, step, extra_marks=()):
    center = points[faces].mean(1)
    labels = [[] for _ in faces]
    sources = []
    sharp = np.zeros(len(faces), bool)

    def tag(near, method, views, **details):
        if not near.any():
            return
        source = len(sources)
        sources.append({"method": method, "views": list(views), **details})
        for i in np.flatnonzero(near):
            labels[i].append(source)

    for view in views:
        # An outline constrains an envelope, and never proves depth along its ray.
        xy, _ = view.camera.project(center)
        h, w = view.mask.shape
        x = xy[:, 0].astype(int).clip(0, w - 1)
        y = xy[:, 1].astype(int).clip(0, h - 1)
        known = (xy >= 0).all(1) & (xy < [w, h]).all(1) & (view.mask[y, x] != 127)
        tag(known & (np.abs(view.measure(center, slack)) < 1.25 * step), "outline bound", [view.name])
    for seam in contacts:
        near = seam.near(center, step)
        tag(near, "supplied contact", seam.views, contact=seam.name)
        if seam.sharp:
            sharp |= near
    tree = cKDTree(center)
    for cut in charts:
        side, floor = cut.distances(center)
        if cut.opening:
            near = (np.abs(side) <= 1.25 * step) & (floor >= -step)
            level = center @ cut.axes[2] - cut.opening["level_mm"]
            at_lip = near & (np.abs(level) <= max(cut.rounding, 2 * step))
            tag(at_lip, "traced opening on supplied plane", [cut.opening["view"]], chart=cut.name)
            if cut.sharp:
                sharp |= at_lip
    marked = {mark.name: mark for cut in charts for mark in cut.marks}
    marked.update((mark.name, mark) for mark in extra_marks)
    for mark in marked.values():
        if mark.kind == "assumed":
            continue
        near = np.zeros(len(center), bool)
        near[tree.query_ball_point(mark.xyz, 2 * step)] = True
        tag(near, mark.kind, mark.views, mark=mark.name)

    lookup = {(): 0}
    classes = [{"status": "assumed", "sources": []}]
    classes_by_face = []
    for entries in map(tuple, labels):
        if entries not in lookup:
            methods = {sources[i]["method"] for i in entries}
            if methods & {"triangulated", "cast shadow"}:
                status = "measured depth"
            elif methods - {"outline bound"}:
                status = "supplied geometry"
            else:
                status = "outline constrained"
            lookup[entries] = len(classes)
            classes.append({"status": status, "sources": entries})
        classes_by_face.append(lookup[entries])
    counts = Counter(classes[i]["status"] for i in classes_by_face)
    return {"sources": sources, "classes": classes, "face_class": classes_by_face,
            "face_counts": dict(counts)}, sharp


def regions(mask, distance, count=5):
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels[mask], minlength=n + 1)
    rows = []
    cuts = ndimage.find_objects(labels)
    for i in sorted(range(1, n + 1), key=lambda i: (-sizes[i], i))[:count]:
        cut = cuts[i - 1]
        extent = [cut[1].start, cut[0].start, cut[1].stop, cut[0].stop]
        peak = distance[cut][labels[cut] == i].max()
        rows.append({"box_px": extent, "area_px": int(sizes[i]), "max_shift_px": float(peak)})
    return rows


def compare(points, triangles, views, observed, height):
    reports, samples = [], {}
    for view in views:
        xyz = [mark for mark in observed.values() if view.name in mark.record["pixels"]]
        if view.mask is None and not xyz:
            continue
        cam = view.camera
        xy, z = cam.project(points)
        ids = nearest_faces(xy, triangles, z, cam.size)
        hit = ids >= 0
        if view.mask is not None:
            want, known = view.mask == 255, view.mask != 127
            missing, excess = want & ~hit, hit & (view.mask == 0)
            away = ndimage.distance_transform_edt(~hit) if hit.any() else np.full(hit.shape, max(hit.shape))
            out = ndimage.distance_transform_edt(view.mask == 0)
            worst = float(max(away[missing].max(initial=0), out[excess].max(initial=0)))
            row = {"view": view.name, "union_error_pct": float(100 * (missing | excess).sum() / max(1, ((want | hit) & known).sum())),
                   "max_shift_px": worst, "unknown_px": int((~known).sum()),
                   "missing": regions(missing, away), "excess": regions(excess, out)}
            if cam.distance is None:
                row.update(max_shift_mm=worst / cam.scale, max_shift_pct_of_height=100 * worst / (cam.scale * height))
            reports.append(row)
        if xyz:
            pixels = [mark.record["pixels"][view.name] for mark in xyz]
            bounds = None
            for mark, px in zip(xyz, pixels):
                ix, iy = np.asarray(px, int)
                # A literal subpixel witness can lie across an edge from its pixel centre.
                region = ids[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]
                nearby = np.unique(region[region >= 0])
                at = cam.on_faces([px], points, triangles[nearby])[0]
                if not np.isfinite(at).all() and len(nearby):
                    if bounds is None:
                        flat = xy[triangles]
                        bounds = flat.min(1), flat.max(1)
                    lo, hi = bounds
                    candidate = ((lo <= px) & (hi >= px)).all(1)
                    at = cam.on_faces([px], points, triangles[candidate])[0]
                _, ray = cam.rays(px)
                error = float((at - mark.xyz) @ ray)
                samples.setdefault(mark.name, {})[view.name] = error if np.isfinite(error) else None
    return reports, samples


def run(sheet, config_path, output):
    config = json.loads(config_path.read_text()) if config_path else {}
    doc, views = evidence.read_sheet(sheet, config, config_path.parent if config_path else sheet.parent)
    low, high = bound(doc, config)
    span = float(np.max(high - low))
    step = float(config.get("step_mm", span / 170))
    smooth = float(config.get("smooth_mm", .85 * step))
    slack = float(config.get("silhouette_slack_px", .5))
    if not np.isfinite([step, smooth, slack]).all() or not (step > 0 and smooth >= 0 and 0 <= slack <= 12):
        raise ValueError("invalid step_mm, smooth_mm or silhouette_slack_px")
    pad = max(4 * step, 4 * smooth, .025 * span)
    ratios = (high - low + 2 * pad) / step
    if (ratios > 36_000_000).any() or np.prod(ratios + 2) > 36_000_000:
        raise ValueError("search grid too large; crop the bounds or increase step_mm")
    shape = tuple(np.ceil(ratios).astype(int) + 1)
    low -= pad
    corners = np.array(list(itertools.product(*zip(low, low + step * (np.asarray(shape) - 1)))))
    observed = evidence.marks(config, views, doc.get("lighting"))
    contacts = tuple(evidence.contacts(config, views))
    charts = tuple(evidence.chart(row, observed, views, corners, step) for row in config.get("charts", ()))
    masks = [view for view in views.values() if view.mask is not None]
    field, guards = volume(low, shape, step, masks, charts, contacts, smooth, slack)
    points, quads, triangles, edges, neighbours, stats = mesh.extract(field, low, step)
    mapping, sharp = evidence_map(points, quads, masks, charts, contacts, slack, step)
    normal, indices, creases = mesh.corner_normals(points, quads, triangles, edges, neighbours, sharp)
    reports, residuals = compare(points, triangles, views.values(), observed, float(np.ptp(points[:, 2])))
    mapping.update(schema="artpipe.carved.evidence/1", face_order="mesh.obj quads, zero-based",
                   marks=[{**mark.record, "first_surface_depth_error_mm": residuals.get(mark.name, {})}
                          for mark in observed.values()], sharp_edges=creases.tolist())
    result = {"schema": "artpipe.carved/1", "mesh": stats, "grid": [int(n) for n in shape], "step_mm": step, "smooth_mm": smooth,
              "silhouette_slack_px": slack, "outline": reports,
              "worst_outline": max(reports, key=lambda row: row["union_error_pct"])["view"],
              "evidence_faces": mapping["face_counts"], "sharp_edges": len(creases), "outline_guards": guards}
    name = str(config.get("name", "part"))
    if not name.strip() or any(c in name for c in "\r\n"):
        raise ValueError("invalid part name")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".carved-") as temp:
        ready = Path(temp) / "result"
        ready.mkdir()
        mesh.write_mesh(ready, name, points, quads, triangles, normal, indices)
        for filename, data in [("evidence.json", mapping), ("report.json", result)]:
            (ready / filename).write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
        ready.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--evidence", type=Path, help="registered masks, geometric witnesses and cut charts")
    parser.add_argument("--out", required=True, type=Path, help="new folder for the mesh and evidence")
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise ValueError("output folder already exists")
        result = run(args.sheet, args.evidence, args.out)
    except (OSError, ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({"ok": True, "out": str(args.out), "mesh": result["mesh"],
                      "worst_outline": result["worst_outline"], "evidence_faces": result["evidence_faces"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
