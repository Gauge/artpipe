"""Artpipe worker for one pair of calibrated take-off stages."""
import json

import numpy as np
import trimesh

from garment_cut import cut_surface
from .finish import finish, paint
from .fit import anchor_regions, belt, buckle, press_under, register
from .marks import file_marks, load_mesh, missing_shell, review, surface_mark, view_faces


def add(scene, name, mesh):
    scene.add_geometry(mesh, node_name=name, geom_name=name)


def run(step, dest, resolve, render):
    marks = file_marks(resolve(step["marks"]))
    camera = marks["camera"]
    dressed = load_mesh(resolve(step["dressed"]))
    under = load_mesh(resolve(step["under"]))
    body = load_mesh(resolve(step["body"]), dummy=True)
    body, body_matrix, body_distances = register(body, dressed)
    under, matrix, distances = register(under, dressed, marks.get("align"))
    geometry = {"dressed": dressed, "under": under}
    colors = dict(geometry)
    for side, source in geometry.items():
        supplied = step.get(side + "_paint")
        if supplied:
            painted = load_mesh(resolve(supplied))
            colors[side], _, _ = register(painted, source)
    if marks.get("under_is_dummy"):
        comparison = body
    else:
        comparison = under
    scans = {side: view_faces(geometry[side], camera, 640)
             for side in {"dressed", *(p.get("source", "dressed") for p in marks["pieces"].values())}}
    parts = {}
    coverage = np.zeros(len(dressed.faces), bool)
    report = {"under_to_dressed": matrix.tolist(), "under_alignment_mm": distances,
              "body_to_dressed": body_matrix.tolist(), "body_alignment_mm": body_distances,
              "under_is_dummy": bool(marks.get("under_is_dummy")), "pieces": {}}
    for name, piece in marks["pieces"].items():
        side = piece.get("source", "dressed")
        source = geometry[side]
        score, guessed, selected = surface_mark(source, scans[side], piece)
        if side == "dressed":
            coverage |= selected
        layer = piece.get("layer", 1 if side == "dressed" else 0)
        stats = {}
        try:
            if not selected.any():
                raise ValueError("No garment surface reached the marked pixels")
            if "band" in piece:
                spec = piece["band"]
                mesh = belt(source, spec["height_m"], spec["width_mm"])
                if spec.get("buckle"):
                    label = name + " buckle"
                    if label in marks["pieces"] or label in parts:
                        raise ValueError(f"Name the automatic buckle differently from {label}")
                    parts[label] = (layer, buckle(mesh))
            else:
                result = cut_surface(source.vertices, source.faces, score,
                                     thickness=step.get("thickness", 5) * .001)
                mesh, stats = finish(result, piece.get("seams", []),
                                     fill_mm=piece.get("fill_mm", 40),
                                     thickness=step.get("thickness", 5) * .001,
                                     terrace_mm=step.get("terrace", 1.5))
            if not mesh.is_watertight or not mesh.is_winding_consistent:
                raise ValueError("The cut did not make a closed piece with consistent winding")
            paint(mesh, colors[side])
            parts[name] = (layer, mesh)
            stats.update({"status": "closed", "mesh_faces": len(mesh.faces)})
        except ValueError as failure:
            stats.update({"status": "needs_review", "reason": str(failure)})
        report["pieces"][name] = {"source": side, "layer": layer,
                                   "guessed_surface_fraction": round(guessed, 4), **stats}
    report["unlabelled_shell"] = missing_shell(dressed, comparison, scans["dressed"], coverage)
    report["complete"] = all(row["status"] == "closed" for row in report["pieces"].values())
    if not parts:
        (dest / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
        raise ValueError("The marked regions did not produce a closed garment. See fit.json.")
    keep = np.logical_or.reduce(list(anchor_regions(body.vertices).values()))
    if marks.get("under_is_dummy"):
        report["body_pressure"] = {"moved": 0, "max_mm": 0.}
    else:
        body, report["body_pressure"] = press_under(body, comparison, keep=keep)
    body.visual = trimesh.visual.ColorVisuals(mesh=body, vertex_colors=[151, 147, 140, 255])
    # Press the garment underneath the outermost shell where it would show
    # through. Keep pieces at the same layer independent.
    for name, (layer, mesh) in sorted(parts.items(), key=lambda item: -item[1][0]):
        above = [p for higher, p in parts.values() if higher > layer]
        if above:
            final, effect = press_under(mesh, trimesh.util.concatenate(above), cap=.032)
            parts[name] = (layer, final)
            if name in report["pieces"]:
                report["pieces"][name]["pressure"] = effect
    out = trimesh.Scene()
    for name, (_, mesh) in parts.items():
        add(out, name, mesh)
    reserved = "Dummy" if "Dummy" not in parts else "Review mannequin"
    add(out, reserved, body)
    out.export(dest / "pieces.glb")
    (dest / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    review(dest / "review.png", parts, body, camera)
    return dest / "pieces.glb"
