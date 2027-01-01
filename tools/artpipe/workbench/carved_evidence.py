"""Registered masks, measured constraints, and interpolated cuts for carved.py."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import interpolate, ndimage

from depth_map import eight_bit
from workbench.check_surface import registered_details
from workbench.sheet_render import sun_for
from workbench.sight import Sight, intersect_rays as intersect

cv2.setNumThreads(1)


@dataclass
class View:
    name: str
    camera: Sight
    path: Path
    role: str
    mask: np.ndarray | None = None
    distance: np.ndarray | None = None

    def measure(self, xyz, slack=0.):
        cam = self.camera
        xy, z = cam.project(xyz)
        # Crops provide no information beyond their own frame.
        d = ndimage.map_coordinates(self.distance, (xy - .5).T[::-1], order=1,
                                    mode="grid-constant", cval=-1e6, prefilter=False)
        scale = cam.scale if cam.distance is None else cam.scale * -z
        if cam.distance and ((xyz - cam.at) @ cam.back >= cam.distance).any():
            raise ValueError(f"{self.name}: reconstruction bounds cross the perspective eye")
        return (d - slack) / scale


def read_sheet(path, config, mask_folder, *, minimum_masks=3):
    doc = json.loads(path.read_text())
    masks, skip = config.get("masks"), set(config.get("ignore_views", ()))
    entries = [(entry, True) for entry in doc["views"]] + [
        (entry, False) for detail, pair in zip(doc.get("details", ()), registered_details(doc))
        if detail.get("reference", True) for entry in pair]
    views = {}
    for entry, whole in entries:
        name = entry["name"]
        if not entry.get("reference", True):
            continue
        image = (path.parent / entry["image"]).resolve()
        if not image.is_relative_to(path.parent.resolve()) or name in views:
            raise ValueError(f"unsafe path or repeated view name: {name}")
        with Image.open(image) as source:
            cam = Sight.read(entry, source.size)
            if cam.scale <= 0 or cam.distance is not None and cam.distance <= 0:
                raise ValueError(f"{name}: invalid camera calibration")
            view = views[name] = View(name, cam, image, entry.get("lighting_role", "views"))
            if name in skip:
                continue
            if masks is not None and name in masks:
                with Image.open((mask_folder / masks[name]).resolve()) as mask:
                    if mask.size != cam.size:
                        raise ValueError(f"{name}: part mask has the wrong size")
                    gray = np.asarray(eight_bit(mask).convert("L"))
                view.mask = np.select([gray < 64, gray >= 192],
                                      [0, 255], default=127).astype(np.uint8)
            elif whole and masks is None:
                if "A" not in source.getbands() and "transparency" not in source.info:
                    raise ValueError(f"{name}: provide a transparent image or a registered mask")
                view.mask = np.where(np.asarray(eight_bit(source).convert("RGBA"))[..., 3] >= 128, 255, 0).astype(np.uint8)
        if view.mask is not None:
            sky = view.mask == 0
            if not sky.any() or sky.all():
                raise ValueError(f"{name}: mask needs foreground and background")
            distance = ndimage.distance_transform_edt(sky) - ndimage.distance_transform_edt(~sky)
            view.distance = (distance - .5 * np.sign(distance)).astype(np.float32)
    if (set(masks or {}) | skip) - set(views):
        raise ValueError("masks or ignore_views name a view missing from the reference sheet")
    if sum(v.mask is not None for v in views.values()) < minimum_masks:
        raise ValueError(f"need masks in at least {minimum_masks} registered directions")
    return doc, views


def unit(value):
    v = np.asarray(value, float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-9:
        raise ValueError("expected a nonzero, finite 3D direction")
    return v / np.linalg.norm(v)


def basis(normal):
    n = unit(normal)
    right = np.eye(3)[np.abs(n).argmin()]
    right = unit(right - n * (right @ n))
    return np.stack((right, np.cross(n, right), n))


def point(row):
    p = np.asarray(row, float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("expected a finite [x,y,z] in millimetres")
    return p


def pixel(view, row):
    p = np.asarray(row, float)
    if p.shape != (2,) or not np.isfinite(p).all() or (p < 0).any() or (p >= view.camera.size).any():
        raise ValueError(f"{view.name}: witness outside the picture")
    return p


@dataclass
class Mark:
    name: str
    xyz: np.ndarray
    views: tuple
    kind: str
    record: dict


def marks(config, views, lighting):
    seen = {}
    for row in config.get("marks", ()):
        name = row["name"]
        if name in seen:
            raise ValueError(f"repeated mark {name}")
        pixels = {key: pixel(views[key], xy) for key, xy in row.get("pixels", {}).items()}
        names = tuple(pixels)
        limit = float(row.get("tolerance_px", config.get("tolerance_px", 4.)))
        if not np.isfinite(limit) or not 0 < limit <= 20:
            raise ValueError(f"{name}: pixel tolerance must be in (0, 20]")
        details = {}
        if "point_mm" in row:
            if pixels:
                raise ValueError(f"{name}: a supplied point is an assumption; use rays or a plane for evidence")
            xyz, method = point(row["point_mm"]), "assumed"
        elif "shadow" in row:
            if pixels:
                raise ValueError(f"{name}: give the receiver pixel inside shadow")
            shadow = row["shadow"]
            view, caster = views[shadow["view"]], seen[shadow["caster"]]
            if caster.kind == "assumed":
                raise ValueError(f"{name}: the shadow caster needs a measured position")
            xy = pixel(view, shadow["pixel"])
            cam = view.camera
            start, ray = cam.rays(xy)
            sun = np.array(sun_for(lighting or {}, view.role)) @ np.stack((cam.right, cam.up, cam.back))
            xyz = intersect(np.stack((start, caster.xyz)), np.stack((ray, sun)))
            error = np.linalg.norm(cam.project(xyz)[0] - xy)
            gap = np.linalg.norm(np.cross(xyz - caster.xyz, sun))
            if (xyz - caster.xyz) @ sun >= 0 or error > limit or gap * cam.scale > limit:
                raise ValueError(f"{name}: receiver does not lie on the measured cast-shadow ray")
            pixels[view.name] = xy
            names = tuple(sorted({view.name, *caster.views}))
            details = {"caster": caster.name, "ray_gap_mm": float(gap)}
            method = "cast shadow"
        elif "line" in row:
            line = row["line"]
            if len(pixels) != 1:
                raise ValueError(f"{name}: a line witness needs one registered pixel")
            parent = seen[line["from"]]
            view = views[names[0]]
            start, ray = view.camera.rays(pixels[view.name])
            way = unit(line["direction"])
            xyz = intersect(np.stack((start, parent.xyz)), np.stack((ray, way)))
            if np.linalg.norm(np.cross(xyz - parent.xyz, way)) * view.camera.scale > limit:
                raise ValueError(f"{name}: pixel does not meet the supplied line")
            names = tuple(sorted({view.name, *parent.views}))
            method = "on supplied line"
        elif "plane" in row:
            if not pixels:
                raise ValueError(f"{name}: a plane witness needs a registered pixel")
            plane = row["plane"]
            lifts = [views[key].camera.on_plane(xy, point(plane["at_mm"]), unit(plane["normal"]))
                     for key, xy in pixels.items()]
            xyz, method = np.mean(lifts, axis=0), "on supplied plane"
        else:
            if len(pixels) < 2:
                raise ValueError(f"{name}: need at least two distinct cameras")
            starts, directions = zip(*(views[key].camera.rays(xy) for key, xy in pixels.items()))
            xyz, method = intersect(np.array(starts), np.array(directions)), "triangulated"
        errors = {}
        for key, xy in pixels.items():
            cam = views[key].camera
            errors[key] = float(np.linalg.norm(cam.project(xyz)[0] - xy))
            if cam.distance and (xyz - cam.at) @ cam.back >= cam.distance:
                raise ValueError(f"{name}: witness triangulates behind {key}")
        if not np.isfinite(xyz).all() or any(error > limit for error in errors.values()):
            raise ValueError(f"{name}: inconsistent witness ({errors})")
        record = {"name": name, "method": method, "feature": row.get("kind", "surface"),
                  "point_mm": xyz.tolist(), "views": names, "pixels": {k: xy.tolist() for k, xy in pixels.items()},
                  "reprojection_px": errors, **details}
        if "plane" in row:
            record["plane"] = row["plane"]
        if "line" in row:
            record["line"] = row["line"]
        seen[name] = Mark(name, xyz, names, method, record)
    return seen


def polygon(value, uv):
    """Signed distance, positive in a simple polygon (including concave openings)."""
    corners = np.asarray(value, float)
    if (corners.ndim != 2 or corners.shape[1] != 2 or len(corners) < 3
            or not np.isfinite(corners).all()):
        raise ValueError("an opening or contact footprint needs an ordered polygon")
    inside, distance = np.zeros(len(uv), bool), np.full(len(uv), np.inf)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        q, side = uv - a, b - a
        length = side @ side
        if length <= 1e-10:
            continue
        end = q - np.clip(q @ side / length, 0, 1)[:, None] * side
        distance = np.minimum(distance, np.einsum("ij,ij->i", end, end))
        if a[1] != b[1]:
            inside ^= ((a[1] > uv[:, 1]) != (b[1] > uv[:, 1])) & (q[:, 0] < q[:, 1] * side[0] / side[1])
    if not np.isfinite(distance).all():
        raise ValueError("degenerate polygon")
    return np.where(inside, 1, -1) * np.sqrt(distance)


def smooth_max(a, b, width):
    if not width:
        return np.maximum(a, b)
    near = np.maximum(0, width - np.abs(a - b)) / width
    return np.maximum(a, b) + (.25 * width) * near ** 2


@dataclass
class Contact:
    name: str
    at: np.ndarray
    axes: np.ndarray
    views: tuple
    trim: bool
    sharp: bool
    footprint: np.ndarray | None

    def measure(self, xyz):
        return (xyz - self.at) @ self.axes[2]

    def near(self, xyz, distance):
        local = (xyz - self.at) @ self.axes.T
        near = np.abs(local[:, 2]) <= distance
        if self.footprint is not None and near.any():
            near[near] = polygon(self.footprint, local[near, :2]) >= -distance
        return near


def contacts(config, views):
    for row in config.get("contacts", ()):
        sources = tuple(row.get("views", ()))
        if set(sources) - set(views):
            raise ValueError("contact names an unknown view")
        sharp = bool(row.get("sharp", False))
        if sharp and not sources:
            raise ValueError("a sharp contact needs at least one view of its edge")
        yield Contact(row["name"], point(row["at_mm"]), basis(row["normal"]), sources,
                      bool(row.get("trim", True)), sharp, row.get("footprint_uv_mm"))


@dataclass
class Chart:
    name: str
    axes: np.ndarray
    origin: np.ndarray
    step: float
    cap: np.ndarray | None
    aperture: np.ndarray | None
    rounding: float
    marks: tuple
    opening: dict | None
    sharp: bool
    guard: float
    guard_band: tuple | None

    def distances(self, xyz):
        local = xyz @ self.axes.T
        uv = (local[:, :2] - self.origin) / self.step

        def read(field):
            return ndimage.map_coordinates(field, uv.T, order=1, mode="nearest", prefilter=False)

        sides = read(self.aperture) if self.aperture is not None else np.full(len(xyz), np.inf)
        floor = local[:, 2] - read(self.cap) if self.cap is not None else np.full(len(xyz), np.inf)
        return sides, floor

    def measure(self, xyz):
        sides, floor = self.distances(xyz)
        return -smooth_max(-sides, -floor, self.rounding)


def chart(row, observed, views, corners, step):
    axes = basis(row["outward"])
    corner = corners @ axes.T
    floor_marks = tuple(observed[key] for key in row.get("marks", ()))
    through, opening = bool(row.get("through", False)), row.get("opening")
    prior = row.get("level_mm")
    geom = np.array([mark.xyz for mark in floor_marks]).reshape(-1, 3) @ axes.T
    r = float(row.get("round_mm", 1.5 * step))
    sharp = bool(row.get("sharp", False))
    if not np.isfinite(r) or r < 0 or (r == 0 and not sharp):
        raise ValueError("a cut needs positive rounding or an observed sharp edge")
    if sharp and (opening is None or not opening.get("view")):
        raise ValueError("a sharp cut needs a traced opening in a registered view")
    if through and (opening is None or prior is not None or len(geom)):
        raise ValueError("a through cut needs a traced opening and no floor")
    if not through and not len(geom) and prior is None:
        raise ValueError("a cut needs depth marks or an explicit assumed level")
    if prior is not None and not np.isfinite(prior):
        raise ValueError("level_mm must be finite")

    # A separately sampled 2D chart is continuous across the whole patch and cheap to sample in 3D.
    res = step / 2
    lo, hi = corner[:, :2].min(0) - res, corner[:, :2].max(0) + res
    shape = np.ceil((hi - lo) / res).astype(int) + 1
    if int(np.prod(shape, dtype=np.int64)) > 8_000_000:
        raise ValueError("chart grid too large; crop the bounds or increase the step")
    grid = np.indices(shape, dtype=np.float32).reshape(2, -1).T * res + lo
    aperture, cap = None, None
    if opening is not None:
        view = views[opening["view"]]
        xy = np.array([pixel(view, xy) for xy in opening["pixels"]])
        if len(xy) < 3:
            raise ValueError("an opening needs at least three perimeter pixels")
        lifted = view.camera.on_plane(xy, float(opening["level_mm"]) * axes[2], axes[2])
        if not np.isfinite(lifted).all():
            raise ValueError("opening plane is edge-on to its witness")
        aperture = polygon((lifted @ axes.T)[:, :2], grid).reshape(shape).astype(np.float32)

    if not through:
        depth = float(prior) if prior is not None else float(np.mean(geom[:, 2]))
        level = np.full(len(grid), depth)
        if len(geom) >= 3 and np.linalg.matrix_rank(geom[:, :2] - geom[:, :2].mean(0)) == 2:
            smooth = float(row.get("smoothing_mm", 2 * step))
            if not np.isfinite(smooth) or smooth <= 0:
                raise ValueError("smoothing_mm must be positive")
            # The centred/scaled system varies little with the choice of scene units.
            center = geom[:, :2].mean(0)
            size = max(float(np.ptp(geom[:, :2], axis=0).max()), step)
            fit = interpolate.RBFInterpolator((geom[:, :2] - center) / size, geom[:, 2] - depth,
                                              kernel="thin_plate_spline", smoothing=(smooth / size) ** 2)
            for i in range(0, len(grid), 32768):
                patch = slice(i, i + 32768)
                level[patch] += fit((grid[patch] - center) / size)
        elif len(geom) and prior is None:
            level.fill(np.mean(geom[:, 2]))

        if aperture is None and not row.get("full_chart", False):
            if len(geom) < 3:
                raise ValueError("a tapered patch needs three noncollinear depth marks")
            hull = cv2.convexHull(geom[:, :2].astype(np.float32))[:, 0]
            if len(hull) < 3:
                raise ValueError("a tapered patch needs noncollinear depth marks")
            width = float(row.get("blend_mm", .12 * np.ptp(corner, axis=0).max()))
            if not np.isfinite(width) or width < 2 * step:
                raise ValueError("blend_mm must span at least two grid steps")
            f = np.clip(-polygon(hull, grid) / width, 0, 1)
            f = f * f * (3 - 2 * f)
            level = (1 - f) * level + f * (corner[:, 2].max() + 4 * step)
        cap = level.reshape(shape).astype(np.float32)
    guard = float(row.get("guard_mm", 0.))
    if not np.isfinite(guard) or guard < 0 or (guard and (aperture is not None or guard < 2 * step)):
        raise ValueError("guard_mm needs an open chart and must span at least two grid steps")
    band = None
    if "guard_band" in row:
        definition = row["guard_band"]
        view = views[definition["view"]]
        width = float(definition["width_mm"])
        if not guard or view.distance is None or not np.isfinite(width) or width < 2 * step:
            raise ValueError("guard_band needs guard_mm, a masked view, and at least two grid steps")
        band = view, width
    return Chart(row["name"], axes, lo, res, cap, aperture, r, floor_marks, opening, sharp, guard, band)
