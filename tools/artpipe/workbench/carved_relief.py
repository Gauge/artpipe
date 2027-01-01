"""Fit local relief from reciprocal matches in registered orthographic photographs."""

import argparse
import json
import locale
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy.spatial import cKDTree

from capabilities.retexture import mesh as glb, raster
from workbench import carved_evidence as evidence, carved_mesh as mesh
from workbench import carved_refine_geometry as geometry, carved_refine_photo as photo
from workbench import carved_relief_match as stereo
from workbench.sight import Sight, from_glb, to_glb


def read_model(path):
    if path.suffix.lower() == ".obj":
        points, quads = geometry.read_quad_obj(path)
        faces = mesh.triangulate(points, quads)
        with path.open("rb") as f:
            object_name = next((line[2:].strip() for line in f if line.startswith(b"o ")), None)
        if object_name is None:
            name = path.stem
        else:
            try:
                name = object_name.decode("utf-8")
            except UnicodeDecodeError:
                name = object_name.decode(locale.getpreferredencoding(False), errors="replace")
        return points, faces, [(name, slice(0, len(points)))], quads, None
    if path.suffix.lower() != ".glb":
        raise ValueError("give a workbench quad OBJ or a static GLB")
    model = glb.load(path, instances=True)
    doc = model.doc
    if (
        doc.get("animations")
        or doc.get("skins")
        or len({(p.mesh, p.index) for p in model.parts}) != len(model.parts)
        or any(prim.get("targets") for m in doc["meshes"] for prim in m["primitives"])
    ):
        raise ValueError(
            "relief needs a static GLB with distinct, uninstanced primitives"
        )
    starts = np.cumsum([0] + [len(p.pos) for p in model.parts])
    points = from_glb(np.concatenate([p.pos for p in model.parts]))
    faces = np.concatenate([p.tris + start for p, start in zip(model.parts, starts)])
    parts = [
        (p.name, slice(start, end))
        for p, start, end in zip(model.parts, starts, starts[1:])
    ]
    return points, faces, parts, None, model


def write_model(input_path, output, data, points):
    before, triangles, parts, quads, model = data
    if model is None:
        edges, neighbours = mesh.edge_topology(quads, len(points))
        tri = mesh.triangulate(points, quads)
        normals, indices, _ = mesh.corner_normals(
            points, quads, tri, edges, neighbours, np.zeros(len(quads), bool)
        )
        mesh.write_mesh(output, parts[0][0], points, quads, tri, normals, indices)
        return
    change = {}
    for i, (_, span) in enumerate(parts):
        moved = (points[span] != before[span]).any(1)
        if not moved.any():
            continue
        part = model.parts[i]
        posed = to_glb(points[span])
        involved = np.unique(part.tris[moved[part.tris].any(1)])
        normal = part.normal.copy()
        normal[involved] = glb.vertex_normals(posed, part.tris)[involved]
        change[i] = posed, normal
    target = output / "mesh.glb"
    if change:
        from workbench.fitviews import save_shape

        if save_shape(model, change, target) is None:
            raise ValueError("relief would turn or collapse a triangle during export")
    else:
        shutil.copyfile(input_path, target)


def depth_errors(points, faces, camera, samples):
    # Locate the intersected faces at each subpixel witness, rather than measuring
    # along a nearby raster pixel on a steep or thin surface.
    flat, z = camera.project(points)
    ids = raster.fill(flat[faces], camera.size, z[faces])[0]
    errs = []
    for xyz, px in samples:
        x, y = np.asarray(px, int)
        possible = np.unique(ids[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2])
        hit = camera.on_faces([px], points, faces[possible[possible >= 0]])[0]
        errs.append(float((hit - xyz) @ -camera.back))
    return np.array(errs)


def error_summary(errors):
    value = abs(errors[np.isfinite(errors)])
    return (
        {
            "count": len(value),
            "mae_mm": float(value.mean()),
            "p90_mm": float(np.percentile(value, 90)),
        }
        if len(value)
        else {"count": 0, "mae_mm": None, "p90_mm": None}
    )


def improved_depth(before, after):
    measured = np.isfinite(before)
    if not measured.any() or not np.array_equal(measured, np.isfinite(after)):
        return False
    return float(np.mean(abs(after[measured]))) < float(np.mean(abs(before[measured]))) - 0.035


def clear_motion(before, delta, masks, limits):
    active = np.flatnonzero(np.linalg.norm(delta, axis=1) > 1e-7)
    result = before.copy()
    factor = np.ones(len(active))
    for _ in range(12):
        candidate = before[active] + factor[:, None] * delta[active]
        invalid = np.logical_or.reduce(
            [v.measure(candidate) > bound[active] for v, bound in zip(masks, limits)]
        )
        result[active[~invalid]] = candidate[~invalid]
        if not invalid.any():
            break
        factor[invalid] *= 0.47
    return result


def displace(points, faces, use, source, train, masks, radius, limit, wall):
    camera = source.camera
    uv, depth = camera.project(points)
    target_uv, target_depth = camera.project(train)
    constraint = cKDTree(target_uv)
    near, ids = constraint.query(uv, k=min(12, len(train)))
    distance = near / camera.scale
    weight = np.exp(-0.5 * (distance / (radius * 0.39)) ** 2) * (distance < radius)
    total = weight.sum(1)
    fade = np.minimum(1.0, 2 * np.clip(1.0 - distance[:, 0] / radius, 0.0, 1.0))
    fade = fade**2 * (3 - 2 * fade)
    # Bound a local inward move by the existing opposite surface. Reflecting the
    # camera, rather than assuming a Z-up patch, also works for vertical walls.
    opposite = Sight(
        camera.yaw + 180,
        -camera.pitch,
        camera.roll,
        camera.scale,
        camera.at,
        camera.pixel,
        None,
        camera.size,
    )
    opp_uv, _ = opposite.project(points)
    proxy = evidence.View("opposite", opposite, source.path, source.role)
    reverse = stereo.depth_image(points, faces, proxy)
    box = [0, 0, *camera.size]
    far = -stereo.look(reverse, box, opp_uv)
    bounds = [
        np.maximum(v.measure(points) + 0.12, max(0.32, 1.8 / v.camera.scale))
        if not v.camera.distance
        else np.maximum(v.measure(points) + 0.12, 0.72)
        for v in masks
    ]
    moved = points.copy()
    for _ in range(min(12, int(np.ceil(limit / 2.25)))):
        _, z = camera.project(moved)
        front = stereo.depth_image(moved, faces, source)
        model_at_target = stereo.look(front, box, target_uv)
        residual = np.nan_to_num(
            target_depth - model_at_target, nan=0.0, posinf=0.0, neginf=0.0
        )
        adjustment = (weight * residual[ids]).sum(1) / np.maximum(total, 1e-9)
        current = stereo.look(front, box, uv)
        normal = geometry.vertex_normals(moved, faces)
        layer = np.where(
            np.isfinite(current), np.clip((1.75 - abs(z - current)) / 0.95, 0, 1), 0.0
        )
        layer *= np.clip((normal @ camera.back - 0.10) / 0.32, 0, 1)
        change = adjustment * fade * layer * use
        change = np.minimum(
            change, np.where(np.isfinite(far), np.maximum(far - z - wall, 0.0), limit)
        )
        change = np.clip(
            change,
            np.maximum(-2.25, depth - z - limit),
            np.minimum(2.25, depth - z + limit),
        )
        proposed = clear_motion(moved, -change[:, None] * camera.back, masks, bounds)
        moved, _ = geometry.safe_motion(moved, proposed, faces)
    return moved


def run(sheet_path, input_path, patch_path, output, evidence_path=None):
    if output.exists():
        raise ValueError("output folder already exists")
    cfg = json.loads(evidence_path.read_text()) if evidence_path else {}
    _, views = evidence.read_sheet(
        sheet_path,
        cfg,
        evidence_path.parent if evidence_path else sheet_path.parent,
        minimum_masks=2,
    )
    masks = [v for v in views.values() if v.mask is not None]
    data = read_model(input_path)
    seed, faces, parts, _, model = data
    points = seed.copy()
    patches = json.loads(patch_path.read_text())["patches"]
    if not patches:
        raise ValueError("give at least one patch")
    guard = photo.outline_gate(masks, margin=0.0018)
    report = []
    for patch in patches:
        names = patch["views"]
        if len(set(names)) != len(names) or not 2 <= len(names) <= 3:
            raise ValueError("each patch needs two or three distinct view names")
        selected = [views[n] for n in names]
        part = patch.get("part")
        use = np.zeros(len(points), bool)
        matching = [span for name, span in parts if part is None or name == part]
        if not matching:
            raise ValueError(f"part {part!r} is absent from the mesh")
        for span in matching:
            use[span] = True
        # A patch without a named part follows the same first surface in both
        # images and can be fitted on several primitives of that surface.
        limit = float(patch.get("max_move_mm", 18.0))
        if not np.isfinite(limit) or not 0.1 <= limit <= 50:
            raise ValueError("max_move_mm must be between 0.1 and 50")
        matched, reason = stereo.measure(points, faces, selected, patch)
        camera = selected[0].camera
        xyz = np.array([row["point_mm"] for row in matched], float).reshape(-1, 3)
        pixels = np.array(
            [row["pixels"][selected[0].name] for row in matched], float
        ).reshape(-1, 2)
        if len(xyz):
            view_faces = stereo.depth_image(points, faces, selected[0])
            _, z = camera.project(xyz)
            current = stereo.look(view_faces, [0, 0, *camera.size], pixels)
            keep = np.where(np.isfinite(current) & (abs(current - z) <= limit))[0]
            faceuv, fz = camera.project(points)
            field = raster.fill(faceuv[faces], camera.size, fz[faces])[0]
            ii = stereo.look(field, [0, 0, *camera.size], pixels[keep], -1).astype(int)
            keep = keep[(ii >= 0) & use[faces[ii.clip(0), 0]]]
            if part is not None:
                for peer in selected[1:]:
                    xy, depth = peer.camera.project(points)
                    field = raster.fill(xy[faces], peer.camera.size, depth[faces])[0]
                    projected = np.asarray(
                        [matched[i]["pixels"][peer.name] for i in keep]
                    ).reshape(-1, 2)
                    ii = stereo.look(
                        field, [0, 0, *peer.camera.size], projected, -1
                    ).astype(int)
                    keep = keep[(ii >= 0) & use[faces[ii.clip(0), 0]]]
            matched = [matched[i] for i in keep]
            xyz, pixels = xyz[keep], pixels[keep]
        row = {
            "name": patch["name"],
            "views": names,
            "status": "not checked",
            "matches": len(xyz),
        }
        if len(xyz) < 20:
            row["reason"] = (
                reason or "fewer than 20 depth matches in the supported patch"
            )
            report.append(row)
            continue
        withheld = np.arange(len(xyz)) % 5 == 1
        hold = list(zip(xyz[withheld], pixels[withheld]))
        before_errors = depth_errors(points, faces, camera, hold)
        before = error_summary(before_errors)
        row["withheld_before"] = before
        row["withheld_after"] = before
        radius = float(patch.get("support_mm", 10.0))
        wall = float(
            patch.get("min_wall_mm", min(3.2, 0.02 * np.ptp(points, axis=0).max()))
        )
        if not np.isfinite([radius, wall]).all() or not radius > 0 or wall < 0:
            raise ValueError(
                "support radius must be positive and wall clearance nonnegative"
            )
        proposal = displace(
            points, faces, use, selected[0], xyz[~withheld], masks, radius, limit, wall
        )
        for scale in (1.0, 0.7, 0.45, 0.25):
            attempt = points + scale * (proposal - points)
            if model:
                # The static GLB writer validates against the original primitive
                # normals, including any work committed by earlier patches.
                attempt, _ = geometry.safe_motion(
                    seed, attempt, faces, minimum_alignment=0.26
                )
            # Each flow step was orientation checked. At full scale a formerly
            # shallow wall can validly turn; check the outlines without testing
            # its final tangent against the starting normal.
            if not guard(points, attempt, faces, check_motion=False):
                continue
            after_errors = depth_errors(attempt, faces, camera, hold)
            if not improved_depth(before_errors, after_errors):
                continue
            row.update(
                status="applied",
                withheld_after=error_summary(after_errors),
                scale=scale,
                moved_vertices=int(np.count_nonzero((attempt != points).any(1))),
            )
            points = attempt
            break
        if row["status"] == "not checked":
            row["reason"] = (
                "proposal did not improve depth on the same withheld witnesses while preserving the outlines"
            )
        row["observations"] = [
            {**mark, "withheld": bool(flag)} for mark, flag in zip(matched, withheld)
        ]
        report.append(row)
    changed = (points != seed).any(1)
    result = {
        "patches": report,
        "vertices_moved": int(changed.sum()),
        "unmeasured_surface": {
            "status": "not checked",
            "vertices_unchanged": int((~changed).sum()),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".relief-", dir=output.parent) as scratch:
        ready = Path(scratch) / "output"
        ready.mkdir()
        write_model(input_path, ready, data, points)
        (ready / "relief.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        ready.rename(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("patches", type=Path)
    parser.add_argument("--evidence", type=Path, help="optional registered part masks")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        result = run(args.sheet, args.mesh, args.patches, args.out, args.evidence)
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "out": str(args.out),
                "vertices_moved": result["vertices_moved"],
                "patches": [
                    {k: v for k, v in row.items() if k != "observations"}
                    for row in result["patches"]
                ],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
