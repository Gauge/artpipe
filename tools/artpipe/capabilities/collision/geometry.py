"""World-space collision proxies and sampled fit diagnostics."""
from functools import lru_cache
import importlib.util
from pathlib import Path

import numpy as np
import trimesh as tm

import glbcheck
from .plan import needs


@lru_cache(maxsize=1)
def coacd():
    folder = Path(needs({"mode": "convex"})["commands"][0]).parent
    spec = importlib.util.spec_from_file_location("coacd", folder / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.set_log_level("error")
    return module


def parts(path, surfaces=False):
    """The connected parts of a model in the world. Open ones are refused unless surfaces is set."""
    doc, _, _ = glbcheck._parse_glb_container(path)
    for group in ("buffers", "images"):
        if any("uri" in row and not row["uri"].startswith("data:") for row in doc.get(group, [])):
            raise ValueError("Provide a self-contained GLB")
    scene = tm.load_scene(path, skip_materials=True, allow_remote=False)
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry]
        if not isinstance(mesh, tm.Trimesh):
            raise ValueError(f"{node} needs a triangle mesh")
        mesh = tm.Trimesh(mesh.vertices, mesh.faces, process=True, validate=True)
        mesh.apply_transform(transform)
        for part in mesh.split(only_watertight=False, repair=False):
            if not surfaces and not part.is_volume:
                raise ValueError(f"{node} needs closed, consistently wound solids. meshfix closes holes, with solid: true any model")
            yield node, part


THIN = .01  # share of its size a flat sheet gets as thickness
OPEN_HULLS = 16  # the most hulls of one open part when the caller sets none
OPENING = .2  # a hull may span an opening this much further than it may stand off the surface


def hull(part):
    """The convex hull of a part. A flat sheet gets a little thickness."""
    points = part.vertices - part.vertices.mean(axis=0)
    _, spread, axes = np.linalg.svd(points, full_matrices=False)
    size = float(np.linalg.norm(part.extents))
    across = axes[-1] * size * THIN / 2
    if np.ptp(points @ axes[-1]) < size * THIN:
        points = np.vstack((points - across, points + across))
    # Points almost on one plane can leave cracks. A fine grid closes most, qhull's own jitter the rest.
    grid = size * 1e-5
    points = np.unique(np.rint(points / grid), axis=0) * grid + part.vertices.mean(axis=0)
    shape = tm.convex.convex_hull(points)
    return shape if shape.is_volume and shape.is_convex else tm.convex.convex_hull(points, qhull_options="QJ Pp")


def halves(part):
    """The part cut in two where the hulls of both sides are smallest together. Cuts stay open."""
    best = None
    for axis in np.linalg.svd(part.vertices - part.vertices.mean(axis=0), full_matrices=False)[2]:
        along = part.vertices @ axis
        for share in np.linspace(.125, .875, 7):
            origin = axis * (along.min() + share * np.ptp(along))
            cuts = [tm.intersections.slice_faces_plane(part.vertices, part.faces, normal, origin)[:2]
                    for normal in (axis, -axis)]
            if all(len(faces) for _, faces in cuts):
                sides = [tm.Trimesh(*cut) for cut in cuts]
                volume = sum(hull(side).volume for side in sides)
                if best is None or volume < best[0]:
                    best = volume, sides
    return best and best[1]


def open_hulls(part, step):
    """Hulls of an open part, which CoACD cannot cut: the piece farthest inside its hull is halved until all lie near.

    A sheet or a table leg without caps stays one. A room or a crate is mostly opening, so its walls come apart."""
    near = step.get("threshold", 0.05) * float(part.extents.max()) / 2

    def row(piece):
        shape = hull(piece)
        rng = np.random.default_rng(step["seed"])
        return max(deviation(piece, shape, 256, rng), deviation(shape, piece, 256, rng) * OPENING), piece, shape

    rows = [row(part)]
    while len(rows) < step.get("max_hulls", OPEN_HULLS):
        worst = max(range(len(rows)), key=lambda i: rows[i][0])
        if rows[worst][0] <= near or not (sides := halves(rows[worst][1])):
            break
        rows[worst:worst + 1] = map(row, sides)
    return [shape for _, _, shape in rows]


def fit(part, step):
    mode = step["mode"]
    if mode == "convex" and not part.is_volume:
        for shape in open_hulls(part, step):
            yield shape, {}
    elif mode == "convex":
        engine = coacd()
        result = engine.run_coacd(engine.Mesh(part.vertices, part.faces),
                                  threshold=step.get("threshold", 0.05),
                                  max_convex_hull=step.get("max_hulls", -1),
                                  seed=step["seed"] % 2**32)
        for vertices, faces in result:
            yield tm.Trimesh(vertices, faces).convex_hull, {}
    elif mode == "box":
        center = part.bounds.mean(axis=0)
        size = np.maximum(part.extents, np.linalg.norm(part.extents) * THIN)
        yield tm.creation.box(size).apply_translation(center), {
            "center": center.tolist(), "size": size.tolist()}
    elif mode == "sphere":
        center, radius = tm.nsphere.minimum_nsphere(part.vertices)
        yield tm.creation.icosphere(subdivisions=3, radius=radius).apply_translation(center), {
            "center": center.tolist(), "radius": float(radius)}
    else:
        # Fit a segment along the principal axis. Enclose both ends and the barrel.
        center = part.bounds.mean(axis=0)
        axis = (part if part.is_volume else hull(part)).principal_inertia_vectors[0]
        delta = part.vertices - center
        axial = delta @ axis
        radial = np.linalg.norm(delta - axial[:, None] * axis, axis=1)
        half = max(0.0, float(abs(axial).max() - radial.max()))
        radius = float(np.hypot(radial, np.maximum(abs(axial) - half, 0)).max())
        matrix = tm.geometry.align_vectors([0, 0, 1], axis)
        matrix[:3, 3] = center
        if half:
            shape = tm.creation.capsule(radius=radius, height=2*half, count=[16, 32], transform=matrix)
        else:
            shape = tm.creation.icosphere(subdivisions=3, radius=radius).apply_translation(center)
        yield shape, {"center": center.tolist(), "axis": axis.tolist(),
                      "height_between_centers": 2*half, "radius": radius}


def deviation(source, target, count, rng):
    samples, _ = tm.sample.sample_surface(source, count, seed=rng)
    # Include vertices so sharp extrema are represented even on small faces.
    points = np.vstack((source.vertices, samples))
    return max(float(target.nearest.on_surface(points[i:i+256])[1].max())
               for i in range(0, len(points), 256))


def metrics(part, shapes, count, rng):
    if not part.is_volume:  # an open part has no inside, so count its surface
        points = tm.sample.sample_surface(part, count, seed=rng)[0]
        covered = np.zeros(count, dtype=bool)
        near = float(np.linalg.norm(part.extents)) * THIN
        for shape in shapes:
            covered |= tm.proximity.signed_distance(shape, points) >= -near
        proxy = tm.util.concatenate(shapes)
        return float(covered.mean()), max(deviation(part, proxy, count, rng), deviation(proxy, part, count, rng))
    # Draw uniformly in the part's oriented box and reject exterior points.
    box = part.bounding_box_oriented.primitive
    points = []
    remaining = count
    while remaining:
        # As many tries for the last few: a thin part fills only a hundredth of its box.
        local = rng.uniform(-0.5, 0.5, (max(64, count * 2), 3)) * box.extents
        batch = tm.transform_points(local, box.transform)
        inside = batch[part.contains(batch)][:remaining]
        points.append(inside)
        remaining -= len(inside)
        if len(points) >= 128 and remaining:
            raise ValueError("Too few interior samples to estimate coverage")
    points = np.vstack(points)
    covered = np.zeros(count, dtype=bool)
    for shape in shapes:
        covered |= shape.contains(points)
    proxy = tm.util.concatenate(shapes)
    return float(covered.mean()), max(deviation(part, proxy, count, rng), deviation(proxy, part, count, rng))
