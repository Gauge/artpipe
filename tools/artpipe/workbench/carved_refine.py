"""Fair an existing carved quad mesh using registered photos and unseen-view checks."""

import argparse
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
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy.spatial import cKDTree

from capabilities.retexture import raster
from workbench import carved, carved_evidence as evidence, carved_mesh as mesh
from workbench import (
    carved_refine_geometry as geometry,
    carved_refine_outline as outline_support,
    carved_refine_patches as patches,
)
from workbench import carved_refine_photo as photo, carved_refine_views as cameras


def holdout_views(views, requested):
    """Reserve appearance before proposing witnesses or running the colour fit."""
    if requested:
        reserve = set(requested)
    else:
        names = [
            v.name
            for v in views.values()
            if v.mask is not None and 15 <= v.camera.pitch <= 65
        ]
        if not names:
            raise ValueError(
                "give --holdout for a registered view of the region being refined"
            )
        reserve = {names[-1]}
    if reserve - views.keys() or any(name.endswith(" (low side)") for name in reserve):
        raise ValueError("holdout must name an existing whole or standard detail view")
    return reserve | {f"{name} (low side)" for name in reserve}


def validate_witnesses(seed, trial, observed, step):
    xyz = np.array(
        [m.xyz for m in observed.values() if m.kind in {"triangulated", "cast shadow"}]
    ).reshape(-1, 3)
    if not len(xyz):
        return True
    start = cKDTree(seed).query(xyz)[0]
    end = cKDTree(trial).query(xyz)[0]
    return float(np.percentile(end - start, 75)) <= 0.65 * step


def detail_candidates(points, triangles, view, definition, step):
    """Draft a cut along a traced mouth, visible only on the first surface of that crop."""
    trace = np.array([evidence.pixel(view, xy) for xy in definition["pixels"]])
    width, limit = float(definition["width_px"]), float(definition["max_depth_mm"])
    if (
        len(trace) < 2
        or not np.isfinite([width, limit]).all()
        or min(width, limit) <= 0
    ):
        raise ValueError(
            "a detail trace needs a polyline, positive width_px and max_depth_mm"
        )
    cam = view.camera
    if cam.distance:
        return [], None, "detail traces currently need an orthographic camera"
    if width / cam.scale < 1.4 * step:
        return [], None, "mouth spans fewer than 1.4 mesh steps"
    xy, z = cam.project(points)
    reach = np.full(len(points), np.inf)
    for a, b in zip(trace[:-1], trace[1:]):
        side = b - a
        if side @ side < 1e-8:
            continue
        relative = xy - a
        foot = relative - np.clip(relative @ side / (side @ side), 0, 1)[:, None] * side
        reach = np.minimum(reach, np.linalg.norm(foot, axis=1))
    scale = min(1.0, 900 / max(cam.size))
    size = tuple(np.ceil(np.array(cam.size) * scale).astype(int))
    _, _, _, visible_depth = raster.fill((xy * scale)[triangles], size, z[triangles])
    x, y = (xy * scale).astype(int).T
    good = (x >= 0) & (y >= 0) & (x < size[0]) & (y < size[1]) & (reach < width / 2)
    good[good] = abs(z[good] - visible_depth[y[good], x[good]]) < 1.1 * step
    if good.sum() < 6:
        return [], None, "too few visible mesh samples at the trace"
    weight = np.maximum(0.0, 1 - (2 * reach[good] / width) ** 2) ** 2
    center = points[good].mean(0)
    radius = max(
        4 * step, np.linalg.norm(points[good] - center, axis=1).max() + 3 * step
    )
    results = []
    for depth in (limit / 3, 2 * limit / 3, limit):
        candidate = points.copy()
        candidate[good] -= (depth * weight)[:, None] * cam.back
        moved, _ = geometry.safe_motion(points, candidate, triangles)
        results.append((f"{depth:.3g} mm", moved))
    return results, (center, radius), None


def recommend(seed, points, triangles, views, marks):
    if np.allclose(seed, points):
        # The conservative alternative exposes where the prior permits depth to vary,
        # even when appearance evidence was insufficient to select a fitted surface.
        normal = geometry.vertex_normals(seed, triangles)
        half = np.ptp(seed, axis=0).max() * 0.008
        seed = points - half * normal
    return cameras.rank(points, triangles, seed, triangles, views, marks)


def run(sheet, config_path, seed_path, output, requested=(), *, restore_outline=False):
    if output.exists():
        raise ValueError("output folder already exists")
    config = json.loads(config_path.read_text()) if config_path else {}
    doc, views = evidence.read_sheet(
        sheet, config, config_path.parent if config_path else sheet.parent
    )
    recipe = doc.get("lighting")
    if not photo.fitviews.read_light(recipe, []):
        raise ValueError("refinement needs the calibrated sun and environment recipe")
    reserve = holdout_views(views, requested)
    sources = list(views.values())
    masks = [v for v in sources if v.mask is not None]
    train = [v for v in sources if v.name not in reserve]
    contacts = tuple(evidence.contacts(config, views))
    original_marks = evidence.marks(config, views, recipe)
    train_marks = {
        name: mark
        for name, mark in original_marks.items()
        if not set(mark.views) & reserve
    }
    seed, quads = geometry.read_quad_obj(seed_path)
    triangles = mesh.triangulate(seed, quads)
    length = float(np.ptp(seed, axis=0).max())
    step = float(config.get("step_mm", length / 170))
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step_mm must be positive")
    bounds = np.stack((seed.min(0) - 4 * step, seed.max(0) + 4 * step))
    corners = np.array(list(itertools.product(*bounds.T)))
    charts = tuple(
        evidence.chart(row, original_marks, views, corners, step)
        for row in config.get("charts", ())
    )
    fixed = np.zeros(len(seed), bool)
    for cut in charts:
        if cut.sharp and cut.opening:
            sides, floor = cut.distances(seed)
            level = seed @ cut.axes[2] - cut.opening["level_mm"]
            fixed |= (abs(sides) <= step) & (abs(level) <= step) & (floor >= -step)
    proposed = patches.propose(seed, quads, train, recipe, 0.065 * length)
    for row in proposed:
        while row["name"] in original_marks:
            row["name"] = "auto_" + row["name"]
    added = evidence.marks({"marks": proposed}, views, recipe)
    shifted, proposal_notes = geometry.reposition(seed, quads, views, added, contacts)
    faired, fair_notes = geometry.fair(shifted, quads, masks, train_marks, contacts)

    def shape_check(before, after, faces):
        return (
            np.linalg.norm(after[fixed] - seed[fixed], axis=1).max(initial=0.0)
            <= 0.3 * step
            and contour_check(before, after, faces)
            and validate_witnesses(before, after, original_marks, step)
        )

    contour_check = photo.outline_gate(masks, margin=0.008)
    pulled = []
    gentle = shifted + 0.28 * (faired - shifted)
    for name, candidate in (
        ("matched surface and fair contours", faired),
        ("matched surface and gentle contour fairing", gentle),
        ("moderate displacement and contour fairing", 0.6 * gentle + 0.4 * seed),
    ):
        candidate[fixed] = seed[fixed]
        safe, _ = geometry.safe_motion(seed, candidate, triangles)
        pulled.append((name, safe))
    points, stage = photo.choose(
        seed, triangles, pulled, sources, recipe, reserve, shape_check
    )
    accepted_matches = added if any(row["accepted"] for row in stage) else {}
    witnesses = {**original_marks, **accepted_matches}
    contour_check = photo.outline_gate(masks)
    points, colour = photo.fit(
        points,
        quads,
        sources,
        recipe,
        {**train_marks, **accepted_matches},
        contacts,
        reserve,
        check_shape=shape_check,
    )
    details = []
    for row in config.get("detail_traces", ()):
        view = views[row["view"]]
        if view.name in reserve:
            raise ValueError("a detail trace cannot come from a held-out camera")
        before = points
        options, region, reason = detail_candidates(points, triangles, view, row, step)
        if options:
            points, record = photo.choose(
                points,
                triangles,
                options,
                sources,
                recipe,
                reserve,
                shape_check,
                region=region,
            )
        else:
            record = []
        moved = np.linalg.norm(points - before, axis=1) > 1e-7
        details.append(
            {
                "name": row["name"],
                "view": view.name,
                "pixels": row["pixels"],
                "width_px": row["width_px"],
                "max_depth_mm": row["max_depth_mm"],
                "affected_obj_faces": np.flatnonzero(moved[quads].any(1)).tolist(),
                "depth_is_conditional": True,
                "proposals": record,
                "reason": reason,
            }
        )

    support_report = None
    if restore_outline:
        triangles = mesh.triangulate(points, quads)
        points, support_report = outline_support.restore(
            points, triangles, masks, step, fixed, shape_check
        )

    edges, neighbours = mesh.edge_topology(quads, len(points))
    triangles = mesh.triangulate(points, quads)
    stats = mesh.mesh_stats(points, quads, triangles, edges, step)
    mapping, sharp = carved.evidence_map(
        points,
        quads,
        masks,
        charts,
        contacts,
        float(config.get("silhouette_slack_px", 0.5)),
        step,
        witnesses.values(),
    )
    normal, indices, creases = mesh.corner_normals(
        points, quads, triangles, edges, neighbours, sharp
    )
    reports, residuals = carved.compare(
        points, triangles, sources, witnesses, float(np.ptp(points[:, 2]))
    )
    mapping.update(
        schema="artpipe.carved.evidence/1",
        face_order="mesh.obj quads, zero-based",
        marks=[
            {
                **mark.record,
                "first_surface_depth_error_mm": residuals.get(mark.name, {}),
            }
            for mark in witnesses.values()
        ],
        sharp_edges=creases.tolist(),
        detail_traces=details,
    )
    # Compare plausible surfaces without consulting a future reference or its actual outline.
    requests = recommend(
        seed,
        points if not np.allclose(points, seed) else faired,
        triangles,
        sources,
        witnesses,
    )
    result = {
        "schema": "artpipe.carved.refined/1",
        "mesh": stats,
        "outline": reports,
        "holdout_colour_views": sorted(reserve & views.keys()),
        "step_mm": step,
        "patch_proposals": len(proposed),
        "accepted_patch_matches": len(accepted_matches),
        "proposal": proposal_notes,
        "contour_fairing": fair_notes,
        "fairing_gate": stage,
        "photometric_fit": colour,
        "detail_traces": details,
        "evidence_faces": mapping["face_counts"],
        "sharp_edges": len(creases),
        "requests": requests,
    }
    if support_report is not None:
        result["outline_support"] = support_report
    name = str(config.get("name", "part"))
    if not name.strip() or any(c in name for c in "\r\n"):
        raise ValueError("invalid part name")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".refine-", dir=output.parent) as work:
        ready = Path(work) / "result"
        ready.mkdir()
        mesh.write_mesh(ready, name, points, quads, triangles, normal, indices)
        for file, data in [
            ("report.json", result),
            ("evidence.json", mapping),
            ("requests.json", {"requests": requests}),
        ]:
            (ready / file).write_text(
                json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
            )
        ready.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument(
        "--seed", type=Path, required=True, help="quad OBJ from carved.py"
    )
    parser.add_argument(
        "--holdout",
        action="append",
        help="registered view reserved for colour validation",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--restore-outline", action="store_true",
                        help="restore supported contour gaps in opposed masks")
    args = parser.parse_args()
    try:
        report = run(args.sheet, args.evidence, args.seed, args.out, args.holdout or (),
                     restore_outline=args.restore_outline)
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        np.linalg.LinAlgError,
    ) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "out": str(args.out),
                "mesh": report["mesh"],
                "requests": report["requests"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
