"""Build one named module and extend a kit without reading sibling geometry."""
import json

from . import kit
from .plan import section


def layout(step):
    w, h, d = (step[k] for k in ("width", "height", "depth"))
    n, part = step["bays"], step["part"]
    t, inset, gap = section(step)
    report = dict(units="m", up="+Y", size=[w, h, d], boxes=[], anchors={
        "left": [0, 0, d/2], "right": [w, 0, d/2], "left_back": [0, 0, d],
        "right_front": [w, 0, 0], "bottom": [w/2, 0, 0], "top": [w/2, h, d]})

    def box(name, low, high):
        report["boxes"].append(dict(node=name, min=low, max=high))

    if part == "blocks":
        for row in step["profile"]["blocks"]:
            box(*row)
    elif part in ("hull", "sheet", "roof", "gable"):
        if part in ("roof", "gable"):
            report["anchors"].update(ridge_front=[w/2, h, 0], ridge_back=[w/2, h, d])
        if part == "sheet":
            for anchor in report["anchors"].values():
                anchor[1] = h
    elif part in ("floor", "trim"):
        pitch = (w+gap)/n
        for i in range(n):
            box(f"{part}{i}", [i*pitch, 0, 0], [(i+1)*pitch-gap, h, d])
    elif part in ("bridge", "fence"):
        # X is the run. Posts and rails stop on the same end planes as the deck.
        pitch = (w-t)/n
        if part == "bridge":
            for i in range(n):
                box(f"deck{i}", [i*w/n, 0, 0], [(i+1)*w/n, t, d])
        for j, z in enumerate([0, d-t] if part == "bridge" else [0]):
            end = z+t if part == "bridge" else d
            for i in range(n+1):
                x = pitch*i
                box(f"post{i}_{j}", [x, t if part == "bridge" else 0, z], [x+t, h, end])
                if i < n:
                    for k, y in enumerate((h*.5, h-t)):
                        box(f"rail{i}_{j}_{k}", [x+t, y, z], [(i+1)*pitch, y+t, end])
    elif part == "window":
        box("sill", [0, 0, 0], [w, t, d])
        box("header", [0, h-t, 0], [w, h, d])
        pitch = (w-t)/n
        for i in range(n+1):
            x = i*pitch
            box(f"post{i}", [x, t, 0], [x+t, h-t, d])
            if inset and i < n:
                box(f"pane{i}", [x+t, t, inset], [(i+1)*pitch, h-t, d-inset])
        report["opening"] = [pitch-t, h-2*t]
    elif part == "door":
        box("left", [0, 0, 0], [t, h-t, d])
        box("right", [w-t, 0, 0], [w, h-t, d])
        box("header", [0, h-t, 0], [w, h, d])
        report.update(clearance=[w-2*t, h-t], gap=gap)
        pitch = (w-2*t-gap)/n
        for i in range(n):
            x = t + gap + i*pitch
            box(f"leaf{i}", [x, gap, inset], [x+pitch-gap, h-t-gap, d-inset])
            report["anchors"][f"hinge{i}"] = [x if i%2 == 0 else x+pitch-gap, gap, inset]
    elif part == "stairs":
        for i in range(n):
            y, z, end = (i+1)*h/n, i*d/n, (i+1)*d/n
            box(f"riser{i}", [0, 0, z+inset], [w, y-t, end])
            box(f"tread{i}", [0, y-t, z], [w, y, end])
    else:
        pitch = (w-t)/n
        if part == "table":
            box("top", [0, h-t, 0], [w, h, d])
        for i in range(n+1):
            x = pitch*i
            if part == "wall":
                box(f"post{i}", [x, 0, 0], [x+t, h, d])
                if i < n:
                    box(f"panel{i}", [x+t, 0, inset], [(i+1)*pitch, h, d-inset])
            else:
                for j, z in enumerate((0, d-t)):
                    box(f"leg{i}_{j}", [x, 0, z], [x+t, h-t, z+t])
    return report


def chamfer(low, high, widths):
    """Convex box with every edge cut back by per-axis widths. Bounds stay exact."""
    import itertools
    import numpy as np
    import trimesh as tm

    low, high = np.asarray(low, float), np.asarray(high, float)
    # Keep at least a fifth of each extent flat so thin boards stay valid.
    cut = np.minimum(widths, (high-low)*.4)
    if not cut.any():
        return tm.creation.box(bounds=[low, high])
    points = []
    for axis in range(3):
        inset = cut.copy()
        inset[axis] = 0
        lo, hi = low+inset, high-inset
        points += [[(lo, hi)[c][i] for i, c in enumerate(corner)]
                   for corner in itertools.product((0, 1), repeat=3)]
    return tm.convex.convex_hull(np.array(points))


def meshes(step, report):
    import numpy as np
    import trimesh as tm

    w, h, d = size = report["size"]
    n, profile = step["bays"], step["profile"]
    bevel, wear = profile.get("bevel", 0), profile.get("wear", 0)
    rng = np.random.default_rng(step["seed"])

    def widths():
        # Seeded per-box variation. Independent axes give uneven chamfers.
        return bevel * (1 - wear*rng.random(3)) if bevel else np.zeros(3)

    for box in report["boxes"]:
        name = box["node"]
        role = name if step["part"] == "blocks" else name.rstrip("0123456789_")
        yield name, role, chamfer(box["min"], box["max"], widths())
    if step["part"] == "roof":
        t = section(step)[0]
        for i in range(n):
            for j in (0, 1):
                bounds = [[j*w/2, 0, i*d/n], [(j+1)*w/2, t, (i+1)*d/n]]
                if bevel:
                    # A linear shear keeps chamfer facets planar on the slope. Only
                    # the rake edges along X are cut, so the eave keeps its corner.
                    mesh = chamfer(*bounds, widths() * [0, 1, 1])
                    x = mesh.vertices[:, 0]
                    mesh.vertices[:, 1] += (x/(w/2) if j == 0 else (w-x)/(w/2)) * (h-t)
                else:
                    mesh = tm.creation.box(bounds=bounds)
                    mesh.vertices[:, 1] += np.isclose(mesh.vertices[:, 0], w/2, atol=0) * (h-t)
                yield f"slope{i}_{j}", "slope", mesh
    elif step["part"] == "gable":
        # Triangular infill under a roof ridge, extruded along Z.
        corners = [[0, 0], [w, 0], [w/2, h]]
        yield "gable", "gable", tm.convex.convex_hull([[x, y, z] for x, y in corners for z in (0, d)])
    elif step["part"] == "hull":
        mesh = tm.creation.icosphere(subdivisions=profile.get("subdivisions", 2))
        v = mesh.vertices
        # Interpolate sphere and box radii along each ray. Low-frequency
        # displacement survives subdivision changes without flipping faces.
        rounding = profile.get("roundness", 1)
        radius = rounding + (1-rounding)/np.max(abs(v), axis=1)
        directions = rng.normal(size=(3, 8)) * np.linspace(1, 6, 8)
        noise = np.sin(v @ directions + rng.uniform(0, np.pi*2, 8)).mean(axis=1)
        v *= (radius * (1 + profile.get("variation", 0) * noise))[:, None]
        v -= v.min(axis=0)
        v *= size / np.ptp(v, axis=0)
        yield "hull", "hull", mesh
    elif step["part"] == "sheet":
        rows = profile.get("rows", n)
        x, z = np.meshgrid(np.linspace(0, w, n+1), np.linspace(0, d, rows+1))
        pos = np.stack((x, np.full_like(x, h), z), axis=-1).reshape(-1, 3)
        a = np.arange(len(pos)).reshape(x.shape)[:-1, :-1].ravel()
        b = a+n+1
        faces = np.column_stack([a, b, a+1, a+1, b, b+1]).reshape(-1, 3)
        yield "sheet", "sheet", tm.Trimesh(vertices=pos, faces=faces, process=False)


def run(step, dest, resolve, render):
    from .surface import export

    report = layout(step)
    kit.settings(step, resolve, report)
    path = dest / "module.glb"
    export(path, step, resolve, meshes(step, report), report)
    kit.record(path, report)
    return path


def measure(step, path):
    import numpy as np
    import trimesh as tm

    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    scene = tm.load_scene(path, process=False)
    boxes = report["boxes"]
    # GLB stores float32 positions. Require each contact plane to round identically.
    low = [0, report["size"][1] if report["part"] == "sheet" else 0, 0]
    valid = (set(report["material_ids"]) == set(scene.graph.nodes_geometry)
             and np.array_equal(scene.bounds, np.float32([low, report["size"]])))
    for node, ident in report["material_ids"].items():
        mesh = scene.geometry[scene.graph[node][1]]
        valid &= (mesh.visual.material.name == ident and mesh.visual.uv is not None
                  and np.isfinite(mesh.visual.uv).all() and (mesh.area_faces > 0).all())
    for box in boxes:
        mesh = scene.geometry[scene.graph[box["node"]][1]]
        bounds = np.float32([box["min"], box["max"]])
        valid &= np.array_equal(mesh.bounds, bounds) and np.all(mesh.extents > 0)
    if report.get("gap", 0) > 0:
        ends = [boxes[0], *boxes[3:], boxes[1]]
        valid &= all(np.float32(a["max"][0]) < np.float32(b["min"][0])
                     for a, b in zip(ends, ends[1:]))
        valid &= np.float32(ends[1]["max"][1]) < np.float32(boxes[2]["min"][1])
    return {"fit": bool(valid)}
