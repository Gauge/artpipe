"""Perspective and relighting evidence for a delivered GLB."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.retexture.raster import Camera
from workbench import finish_jumps
from workbench.check_surface import Surface
from workbench.finish_check import capture, lab
from workbench.photograph import ROUND
from workbench.posed import scene_clips
from workbench.sight import Sight, from_glb, to_glb

DIRECTIONS = ROUND + [("above-front", 35, 35), ("above-back", 215, 35)]
LIGHTING = {
    "render": {"samples": 12, "seed": 17, "denoise": True, "max_bounces": 4,
               "diffuse_bounces": 2, "glossy_bounces": 2, "transmission_bounces": 2},
    "environment": {"linear_rgb": [.8, .85, .9], "strength": .65},
    "sun": {"strength_watts_per_square_metre": 2.2, "angular_diameter_radians": .16},
    "exposure_stops": 0, "look": "None", "gamma": 1, "display": "sRGB", "transparent_background": True,
}


def add_review(parser):
    parser.add_argument("--distances", required=True, type=float, nargs="+", metavar="M")
    parser.add_argument("--view-size", type=int, default=384, metavar="PIXELS")
    parser.add_argument("--close-size", type=int, metavar="PIXELS")
    parser.add_argument("--render-samples", type=int, default=12)
    parser.add_argument("--close-samples", type=int)
    parser.add_argument("--fov", type=float, default=45, metavar="DEGREES")
    parser.add_argument("--difference", type=float, default=6, metavar="DELTA_E")
    parser.add_argument("--edge-error", type=float, default=2, metavar="PIXELS")
    parser.add_argument("--focus", type=Path, metavar="JSON")
    parser.add_argument("--light-steps", type=int, default=5)
    parser.add_argument("--require-closeups", action="store_true", help="require the close-up and colour-jump checks for switching")
    parser.add_argument("--apart", type=Path, metavar="JSON", help="workbench disassembly and clearance plan")


def blender_axis(v):
    return [float(v[0]), float(-v[2]), float(v[1])]


def camera(points, name, yaw, pitch, at, distance, size, *, focal=None, span=None, light=(.35, .55, .76), envelope=None):
    view = Camera(yaw, pitch, points, size)
    extent = np.ptp(points, axis=0).max()
    eye = at + distance * view.back
    row = dict(name=name, eye=blender_axis(eye),
                basis=[blender_axis(v) for v in (view.right, view.up, view.back)],
                target_m=at.tolist(), distance_m=distance, yaw=yaw, pitch=pitch,
                size=[size, size], camera_type="PERSP" if focal is not None else "ORTHO",
                clip_start=max(1e-6, extent * .0001), clip_end=float(distance + 8 * extent),
                focal_px=focal, shift=[0, 0], ortho_scale=span, sun_direction_camera=list(light))
    if focal is not None and envelope is not None:
        local = envelope - eye
        forward = -(local @ view.back)
        if np.all(forward > row["clip_start"]):
            uv = .5 + (local @ np.column_stack((view.right, view.up))) * (focal / size / forward[:, None])
            # The render remains full resolution and fully registered. Only
            # skip tracing the transparent area outside an expanded bounds box.
            border = np.clip(np.stack((uv.min(0) - 12 / size, uv.max(0) + 12 / size)), 0, 1)
            if (border[1] > border[0]).all():
                row["border"] = border.ravel().tolist()
    return row


def plan(model, args, bounds=None):
    points = np.concatenate([p for p, _ in model.parts.values()])
    low, high = points.min(0), points.max(0)
    extent, center = float((high - low).max()), (high + low) / 2
    if extent <= 0:
        raise ValueError("The master has no extent")
    if (not all(math.isfinite(x) and x > 0 for x in args.distances)
            or any(a >= b for a, b in zip(args.distances, args.distances[1:]))):
        raise ValueError("Distances must be positive and increasing metres from the bounds centre")
    if min(args.distances) <= np.linalg.norm((high - low)/2):
        raise ValueError("The nearest distance must put the camera outside the master's bounding sphere")
    if (not 5 <= args.fov <= 150 or not 64 <= args.view_size <= 4096
            or min(args.render_samples, args.light_steps, args.edge_error, args.difference) <= 0
            or args.light_steps < 2 or not np.isfinite([args.edge_error, args.difference]).all()):
        raise ValueError("Check the picture size, FOV, sample and light counts, and difference limits")
    close_size = args.view_size if args.close_size is None else args.close_size
    if not 64 <= close_size <= 4096:
        raise ValueError("Use a close-up picture size in [64, 4096]")
    close_samples = args.render_samples if args.close_samples is None else args.close_samples
    if close_samples < 1:
        raise ValueError("Use a positive close-up sample count")
    focal = args.view_size / (2 * math.tan(math.radians(args.fov) / 2))
    a, b = (low, high) if bounds is None else bounds
    envelope = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
    whole = [[camera(points, f"d{i:02}-{n}", yaw, pitch, center, dist, args.view_size, focal=focal, envelope=envelope)
              for n, yaw, pitch in DIRECTIONS] for i, dist in enumerate(args.distances)]
    focus = json.loads(args.focus.read_text()) if args.focus else [
        {"at": center.tolist(), "yaw": 35, "pitch": 12, "span_m": extent * .48},
        {"at": [center[0], float(high[1] - .08 * extent), center[2]], "yaw": 215, "pitch": 52, "span_m": extent * .46},
    ]
    if not isinstance(focus, list) or not focus:
        raise ValueError("Focus JSON needs a list of one or more close-ups")
    closeups = []
    for i, row in enumerate(focus):
        try:
            at, yaw, pitch, span = np.asarray(row["at"], float), float(row["yaw"]), float(row["pitch"]), float(row["span_m"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Close-up needs at, yaw, pitch and span_m") from error
        if at.shape != (3,) or not np.isfinite([*at, yaw, pitch, span]).all() or span <= 0 or not -90 <= pitch <= 90:
            raise ValueError("Use finite focus coordinates, a valid pitch and positive span")
        away = 3 * extent + float(np.linalg.norm(at - center))
        for j, sweep in enumerate(np.linspace(-1, 1, args.light_steps)):
            direction = [sweep * .86, .16 + .38 * (1 - abs(sweep)), .38 + .4 * (1 - abs(sweep))]
            closeups.append({**camera(points, f"close{i:02}-light{j:02}", yaw, pitch, at, away,
                                      close_size, span=span, light=direction),
                             "samples": close_samples})
    return whole, closeups


def metrics(reference_path, current_path):
    def read(path):
        with Image.open(path) as image:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255
        opacity = rgba[:, :, 3:]
        rgb = rgba[:, :, :3] * opacity + .22 * (1 - opacity)
        return lab(rgb).reshape(rgb.shape), opacity[:, :, 0] >= .5

    old, there = read(reference_path)
    new, now = read(current_path)
    on = there | now
    clipped = bool(there[[0, -1]].any() or there[:, [0, -1]].any()
                   or now[[0, -1]].any() or now[:, [0, -1]].any())
    if not on.any():
        return dict(visible=False, clipped=clipped)
    difference = np.linalg.norm(old - new, axis=-1)
    patch = ndimage.uniform_filter(difference, size=5, mode="constant")
    y, x = np.unravel_index(patch.argmax(), patch.shape)
    contour = np.zeros(there.shape, dtype=float)
    silhouette, edge_xy = None, None
    if there.any() and now.any():
        for a, b in ((there, now), (now, there)):
            missing = b & ~a
            contour[missing] = ndimage.distance_transform_edt(~a)[missing]
        silhouette = float(contour.max())
        if silhouette:
            ey, ex = np.unravel_index(contour.argmax(), contour.shape)
            edge_xy = [int(ex), int(ey)]
    return dict(visible=True, clipped=clipped, silhouette_px=silhouette,
                silhouette_xy=edge_xy,
                silhouette_iou=float((there & now).sum() / on.sum()),
                largest_patch_delta_e=float(patch[y, x]), largest_patch_xy=[int(x), int(y)],
                foreground_p95_delta_e=float(np.percentile(difference[on], 95)))


def score(all_views, args, *, close=False):
    valid = [v for v in all_views if v["visible"]]
    if not valid:
        return dict(status="not checked", passes=False, reason="no visible surface", views=all_views)
    colour = max(valid, key=lambda v: v["largest_patch_delta_e"])
    contour = max(valid, key=lambda v: math.inf if v["silhouette_px"] is None else v["silhouette_px"])
    delta, edge = colour["largest_patch_delta_e"], contour["silhouette_px"]
    framed = len(valid) == len(all_views) and (close or not any(v["clipped"] for v in valid))
    shape_passes = framed and edge is not None and edge <= args.edge_error
    colour_passes = framed and delta <= args.difference
    status = "not checked" if len(valid) != len(all_views) else "pass" if shape_passes and colour_passes else "fail"
    return dict(status=status, passes=shape_passes and colour_passes, shape_passes=shape_passes, colour_passes=colour_passes,
                largest_patch_delta_e=delta, largest_patch=colour["largest_patch_xy"], colour_view=colour["view"],
                largest_silhouette_error_px=edge, silhouette_view=contour["view"],
                silhouette_xy=contour["silhouette_xy"], views=all_views)


def switches(levels, args):
    """Choose the lightest verified level against the detailed shape and the supplied finish."""
    for level in levels:
        overview = level.get("closeups", {})
        finish_close = level.get("appearance_closeups", overview)
        jumps = level.get("colour_jumps", {}).get("status", "not checked")
        colour = finish_close.get("colour_passes")
        shape = overview.get("shape_passes")
        unchecked = any(row.get("status") == "not checked" for row in (overview, finish_close))
        level["closeup_qualification"] = (
            "fail" if jumps == "fail" else "not checked" if unchecked else
            "fail" if shape is False or colour is False else
            "pass" if shape is True and colour is True and jumps == "pass" else "not checked")
        for row in level["distances"]:
            shape = score(row["views"], args)
            finish = score(row["appearance"]["views"], args) if "appearance" in row else shape
            row["switch_passes"] = shape.get("shape_passes", False) and finish.get("colour_passes", False)
        level["nearest_measured_pass_m"] = None
        for row in reversed(level["distances"]):
            if not row["switch_passes"]:
                break
            level["nearest_measured_pass_m"] = row["distance_m"]
    ready = [(i, row) for i, row in enumerate(levels)
             if row["part_order_matches_master"] and not row["glbcheck"]["errors"]
             and (row["khronos"]["status"] == "pass" or row["khronos"].get("reason") == "validator unavailable")
             and (not row.get("animation", {}).get("required") or row["animation"]["status"] == "pass")
             and (not getattr(args, "require_closeups", False) or row["closeup_qualification"] == "pass")
             and (not row.get("movement", {}).get("required", "movement" in row)
                  or row["movement"]["status"] == "pass")]
    return [
        {"distance_m": dist, "level": min(
            (i for i, row in ready if row["nearest_measured_pass_m"] is not None and dist >= row["nearest_measured_pass_m"]),
            default=None, key=lambda i: levels[i]["triangles"])}
        for dist in args.distances
    ]


def feature_clearance(plan_file, motion_report):
    plan_file = plan_file or {}
    expected = {(row["part"], row["name"]) for key in ("bores", "cavities") for row in plan_file.get(key, [])}
    if not expected:
        return {"status": "not checked", "why": "No bore or cavity probes were supplied"}
    issues = [row for row in motion_report["issues"] if (row.get("part"), row.get("feature")) in expected]
    seen = {(row.get("part"), row.get("feature")) for row in motion_report["checked"]}
    return {"status": "fail" if issues else "pass" if expected <= seen else "not checked", "issues": issues,
            "checked": len(expected & seen), "expected": len(expected)}


def hierarchy_bindings(model):
    bindings = {}

    def visit(ids, parent=()):
        for sid, node in enumerate(ids):
            row = model.nodes[node]
            binding = (*parent, (sid, row.get("name")))
            if node in bindings:
                raise ValueError("The scene does not have unique parentage")
            bindings[node] = binding
            visit(row.get("children", []), binding)

    visit(model.doc["scenes"][model.doc.get("scene", 0)]["nodes"])
    return bindings


def channels(model, bindings, clip, active_channels):
    tracks = {}
    for row in active_channels:
        target = row["target"]
        if target["path"] not in ("translation", "rotation", "scale"):
            raise ValueError("The clip has a channel outside the rigid transform paths")
        bind = bindings[target["node"]], target["path"]
        if bind in tracks:
            raise ValueError("A clip drives the same transform twice")
        sampler = clip["samplers"][row["sampler"]]
        tracks[bind] = (sampler.get("interpolation", "LINEAR"), model.read(sampler["input"]), model.read(sampler["output"]))
    return tracks


def animation_integrity(master, level):
    """Exact rigid channel checks also cover interpolation between keyframes."""
    expected, actual = (list(scene_clips(model.doc, model.active)) for model in (master, level))
    if not expected and not actual:
        return {"status": "not checked", "required": False, "why": "Both models are static"}
    issues, checked = [], 0
    if len(expected) != len(actual):
        issues.append({"what": "Clip count differs", "master": len(expected), "level": len(actual)})
    try:
        before, after = hierarchy_bindings(master), hierarchy_bindings(level)
        matching = {binding: i for i, binding in after.items()}
        for i, binding in before.items():
            j = matching.get(binding)
            if j is None or not np.allclose(master.rest[i], level.rest[j], atol=2e-6, rtol=1e-6):
                issues.append({"what": "Node binding or rest frame differs", "path": binding})
        for i, ((original, original_channels), (candidate, candidate_channels)) in enumerate(zip(expected, actual)):
            a = channels(master, before, original, original_channels)
            b = channels(level, after, candidate, candidate_channels)
            label = original.get("name", i)
            if original.get("name") != candidate.get("name") or a.keys() != b.keys():
                issues.append({"what": "Clip name or channel binding differs", "clip": label})
                continue
            for binding, (mode, times, keys) in a.items():
                other_mode, other_times, other_keys = b[binding]
                if mode != other_mode or not np.array_equal(times, other_times) or not np.array_equal(keys, other_keys):
                    issues.append({"what": "Interpolation, key times or key values differ", "clip": label, "binding": binding})
                checked += 1
    except (KeyError, IndexError, TypeError, ValueError, RecursionError) as error:
        return {"status": "fail" if issues else "not checked", "required": True, "issues": issues, "why": str(error)}
    return {"status": "fail" if issues else "pass" if checked else "not checked",
            "required": True, "channels_checked": checked, "issues": issues}


def on_model(parts, view, xy):
    """Find the registered model feature at a reported image pixel."""
    if xy is None:
        return None
    width, height = view["size"]
    perspective = view["camera_type"] == "PERSP"
    distance = view["distance_m"] * 1000 if perspective else None
    scale = view["focal_px"] / distance if perspective else width / (1000 * view["ortho_scale"])
    camera = Sight(view["yaw"], view["pitch"], 0, scale, from_glb(view["target_m"]),
                   (width / 2, height / 2), distance)
    pixels = np.asarray(xy) + np.array([[.5, .5], [-1., .5], [2., .5], [.5, -1.], [.5, 2.]])
    best = {}
    for name, (points, faces) in parts.items():
        hits = camera.on_faces(pixels, points, faces)
        for i in np.flatnonzero(np.isfinite(hits[:, 0])):
            depth = hits[i] @ camera.back
            if i not in best or depth > best[i][0]:
                best[i] = depth, name, hits[i]
    if not best:
        return None
    _, name, hit = best[min(best)]
    return {"part": name, "point_m": to_glb(hit).tolist()}


def locate(result, cams, parts, level):
    if "colour_view" in result:
        colour, edge = cams[result["colour_view"]], cams[result["silhouette_view"]]
        point, outline = result["largest_patch"], result["silhouette_xy"]
        result["colour_at"] = on_model(parts, colour, point) or on_model(level, colour, point)
        result["silhouette_at"] = on_model(parts, edge, outline) or on_model(level, edge, outline)


def seams(path, specs, reference, delivered):
    """Check straight colour jumps against registered views and the light sweep."""
    surface = Surface(path)
    views, missing = [], []
    for spec in specs:
        size = spec["size"][0]
        perspective = spec["camera_type"] == "PERSP"
        scale = spec["focal_px"] / spec["distance_m"] if perspective else size / spec["ortho_scale"]
        filename = spec["name"] + ".png"
        entry = dict(name=spec["name"], image=filename, yaw=spec["yaw"], pitch=spec["pitch"], scale=scale,
                     at=spec["target_m"], pixel=[size / 2, size / 2], distance=spec["distance_m"] if perspective else None)
        with Image.open(delivered / filename) as picture:
            pixels = np.asarray(picture.convert("RGBA"))
        view = capture(surface, entry, reference, size, matched=pixels)
        if view is None:
            missing.append(spec["name"])
        else:
            views.append(view)
    result = finish_jumps.find(views, finish_jumps.atlas_probes(surface, max(v["size"][0] for v in specs)))
    return {**result, "views": [v["name"] for v in views], "without_coverage": missing}


def motion(check, path, model, plan_file, threads):
    from workbench.apart_check import Removal, turn_point

    report = check(path, plan_file, threads=threads)
    pivots = {node["name"]: from_glb(model.rest[i][:3, 3])
              for i, node in enumerate(model.nodes) if i in model.active and "mesh" in node}
    axes, issues, missing = [], [], []
    tolerance = report["tolerance_mm"]
    for step, removal in enumerate(plan_file.get("remove", []), 1):
        names = removal.get("parts", [removal.get("part")])
        legs = Removal.legs(removal)
        pose = np.eye(4)
        for move, leg in enumerate(legs, 1):
            if leg.axis is not None:
                location = {"step": step, "move": move} if len(legs) > 1 else {"step": step}
                for name in names:
                    if name not in pivots:
                        missing.append({**location, "part": name, "why": "screw pivot is unavailable"})
                        continue
                    delta = turn_point(pivots[name], pose) - leg.at
                    offset = float(np.linalg.norm(np.cross(delta, leg.axis)))
                    row = {**location, "part": name, "axis_offset_mm": offset,
                           "pivot_offset_mm": float(np.linalg.norm(delta))}
                    axes.append(row)
                    if offset > tolerance:
                        issues.append({"what": "authored pivot is off the screw axis", **row})
            pose = leg.transform(1.) @ pose
    report["screw_pivots"] = axes
    report["screw_axis_alignment"] = {
        "status": "fail" if issues else "not checked" if missing or not axes else "pass",
        "tolerance_mm": tolerance,
    }
    report["issues"].extend(issues)
    report["not_checked"].extend(missing)
    if issues:
        report["status"] = "fail"
    elif missing and report["status"] == "pass":
        report["status"] = "not checked"
    return report
