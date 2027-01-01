"""Mesh and calibrated silhouette inputs shared by one-shot tools."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import trimesh

from capabilities.retexture import raster
from workbench.sight import Sight, from_glb, to_glb


def load_mesh(path, *, keep_parts=False):
    scene = trimesh.load_scene(path, process=False)
    if not keep_parts:
        mesh = scene.to_mesh()
        if not len(mesh.faces):
            raise ValueError(f"{path} has no triangles")
        mesh.remove_unreferenced_vertices()
        if not np.isfinite(mesh.vertices).all():
            raise ValueError(f"{path} has non-finite vertices")
        return mesh
    parts = [m for m in scene.dump() if isinstance(m, trimesh.Trimesh) and len(m.faces)]
    if not parts:
        raise ValueError(f"{path} has no triangles")
    for part in parts:
        part.remove_unreferenced_vertices()
    faces = np.concatenate([part.faces + offset for part, offset in
                            zip(parts, np.cumsum([0] + [len(p.vertices) for p in parts[:-1]]))])
    vertices = np.concatenate([part.vertices for part in parts])
    if not np.isfinite(vertices).all():
        raise ValueError(f"{path} has non-finite vertices")
    mesh, mapping = weld(vertices, faces)
    return mesh, parts, mapping


def normalized(vertices):
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    span = high - low
    extent = float(span.max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("mesh needs a positive finite extent")
    centre = low + span * 0.5
    return (vertices - centre) / extent, centre, extent


def weld(vertices, faces):
    """Join coincident UV/material seams without consuming thin walls."""
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    return trimesh.Trimesh(vertices=unique, faces=inverse[faces], process=False), inverse


def sizes_in_metres(sizes_mm):
    if sizes_mm is None:
        return None
    sizes = np.asarray(sizes_mm, dtype=float) / 1000
    if sizes.shape != (3,) or not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("sizes in mm need three positive finite numbers in X,Y,Z order")
    return sizes


def alpha_mask(image, label):
    mask = np.asarray(image.convert("RGBA").getchannel("A")) > 127
    if not mask.any() or mask.all():
        raise ValueError(f"{label}: alpha must separate foreground from background")
    return mask


def load_sheet(path):
    path = Path(path)
    doc = json.loads(path.read_text())
    views = {}
    for entry in doc["views"]:
        if not entry.get("reference", True):
            continue
        name = entry["name"]
        if name in views:
            raise ValueError(f"duplicate reference view {name!r} in {path}")
        with Image.open(path.parent / entry["image"]) as image:
            mask = alpha_mask(image, f"view {name!r}")
        size = mask.shape[::-1]
        if min(size) < 8:
            raise ValueError(f"view {name!r} must be at least 8 pixels along both axes")
        if entry.get("distance") is not None and float(entry["distance"]) <= 0:
            raise ValueError(f"view {name!r} has invalid camera distance")
        camera = Sight.read(entry, size)
        values = [camera.yaw, camera.pitch, camera.roll, camera.scale, *camera.at, *camera.pixel]
        if (not np.isfinite(values).all() or camera.scale <= 0 or
            (camera.distance is not None and (not np.isfinite(camera.distance) or camera.distance <= 0))):
            raise ValueError(f"view {name!r} has invalid camera calibration")
        views[name] = {"name": name, "entry": entry, "mask": mask, "sight": camera, "size": size}
    if not views:
        raise ValueError(f"no reference views in {path}")
    directions = np.array([view["sight"].back for view in views.values()])
    if np.abs(directions @ directions[0]).min() > np.cos(np.radians(10)):
        raise ValueError("a sheet needs at least two non-parallel reference views")
    if ("low" in doc) != ("high" in doc):
        raise ValueError("sheet bounds need both low and high")
    if "low" in doc:
        low, high = (np.asarray(doc[key], dtype=float) for key in ("low", "high"))
        if (low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all()
            or (high < low).any() or not (high > low).any()):
            raise ValueError("sheet bounds must be finite XYZ coordinates with a positive extent")
    if "height" in doc and (not np.isfinite(doc["height"]) or doc["height"] < 0):
        raise ValueError("sheet height must be finite and nonnegative")
    return doc, views


def working_view(view, work_size):
    w, h = view["size"]
    scale = min(1.0, work_size / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    mask = view["mask"]
    if size != (w, h):
        mask = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
        if not mask.any():
            image = Image.fromarray(view["mask"].astype(np.uint8) * 255)
            mask = np.asarray(image.resize(size, Image.Resampling.BOX)) > 0
    if not mask.any():
        raise ValueError(f"view {view['name']!r} has no foreground at the working resolution")
    return scale, size, mask


def sheet_frame(views, low=None, high=None):
    if low is not None and high is not None:
        low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        return low + (high - low) * 0.5, float((high - low).max())
    starts, dirs, spans = [], [], []
    for view in views:
        y, x = np.nonzero(view["mask"])
        camera = view["sight"]
        pixel = np.array([[(x.min() + x.max() + 1) / 2, (y.min() + y.max() + 1) / 2]])
        start, direction = camera.rays(pixel)
        starts.append(start[0])
        dirs.append(direction[0])
        spans.append(max(np.ptp(x) + 1, np.ptp(y) + 1) / camera.scale / 1000)
    directions = np.asarray(dirs)
    projection = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    centre = np.linalg.lstsq(projection.sum(axis=0), np.einsum("nij,nj->i", projection, starts), rcond=None)[0]
    return to_glb(centre), float(max(spans))


def iou_error(a, b):
    return float(100.0 * np.count_nonzero(a ^ b) / max(np.count_nonzero(a | b), 1))


def render_masks(vertices, faces, views, work_size=384):
    points = from_glb(vertices)
    masks = []
    for view in views:
        scale, size, _ = working_view(view, work_size)
        xy, _ = view["sight"].project(points)
        masks.append(raster.silhouette(xy[faces] * scale, size))
    return masks


def opening_error(target, rendered):
    holes_target = ndimage.binary_fill_holes(target) & ~target
    holes_rendered = ndimage.binary_fill_holes(rendered) & ~rendered
    return np.count_nonzero(holes_target ^ holes_rendered)


def worsened_views(targets, before, after, *, outline_slack=0.35):
    return [i for i, (want, old, new) in enumerate(zip(targets, before, after))
            if iou_error(want, new) > iou_error(want, old) + outline_slack
            or opening_error(want, new) > opening_error(want, old) + 3]
