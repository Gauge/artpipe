"""Fit already placed rigid pieces and hollow accessories to a neutral body."""

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from capabilities.fracture.run import manifold
from capabilities.garmentextract.finish import paint
from capabilities.garmentextract.fit import signed_surface
from garment_cut import cut_surface


KINDS = frozenset(("hair", "beard", "foot", "hand", "forearm", "ring", "rigid"))
PAIRS = {"foot", "hand", "forearm"}


def _physical_mesh(mesh):
    # A GLB may duplicate a position at a UV seam. Keep the source appearance
    # for paint and weld only the copy used for the solid operations.
    p = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    if not len(faces) or not np.all(np.isfinite(p)):
        raise ValueError("Supply finite, nonempty triangle geometry")
    _, first, labels = np.unique(np.rint(p / 1.e-7), axis=0, return_index=True, return_inverse=True)
    welded = trimesh.Trimesh(p[first], labels[faces], process=False)
    welded.update_faces(welded.nondegenerate_faces(height=1.e-8) & welded.unique_faces())
    welded.remove_unreferenced_vertices()
    if not len(welded.faces) or not welded.is_winding_consistent:
        raise ValueError("The source surface has no usable, consistently wound triangles")
    return welded


def _solid(engine, mesh, label):
    if not mesh.is_volume:
        raise ValueError(f"{label} must enclose a volume with outward winding")
    result = engine.Manifold(engine.Mesh64(np.asarray(mesh.vertices, dtype=np.float64),
                                             np.asarray(mesh.faces, dtype=np.uint64)))
    if result.is_empty() or result.status() != engine.Error.NoError:
        raise ValueError(f"{label} cannot form a manifold solid ({result.status()})")
    return result.as_original()


def _from_solid(solid):
    raw = solid.to_mesh64()
    fitted = trimesh.Trimesh(raw.vert_properties[:, :3].copy(), raw.tri_verts.copy(), process=False)
    if not fitted.is_volume:
        raise ValueError("The fitted mesh did not close with outward winding")
    return fitted


def _body_at_object(engine, body, original):
    # Clip the *support* to the local area. Artificial cut faces are beyond
    # the accessory, so they cannot change the cavity or the fit.
    bounds = np.asarray(body.bounding_box()).reshape(2,3)
    window = original.bounds + np.array([[-.015],[.015]])
    if np.any(bounds[1] <= window[0]) or np.any(bounds[0] >= window[1]):
        return engine.Manifold()
    support = body
    for axis, (low, high) in enumerate(original.bounds.T):
        normal = np.eye(3)[axis]
        support = support.trim_by_plane(normal, float(low - .015))
        if support.is_empty():
            return engine.Manifold()
        support = support.trim_by_plane(-normal, float(-high - .015))
        if support.is_empty():
            return engine.Manifold()
    return support


def _components(solid):
    # Retain cavities as negative shells. Splitting by mesh graph and
    # independently flipping every shell would fill the boot or cap again.
    joined = solid.decompose()
    if any(item.volume() <= 0 for item in joined):
        # Manifold can emit an enclosed cavity as a negative component.
        # In that case let intersection by a plane preserve both shells.
        return [solid]
    return joined


def _named_solids(engine, solid, kind, center_x):
    if kind in PAIRS:
        components = _components(solid)
        major = max(s.volume() for s in components)
        groups = {"left": [], "right": []}
        for island in components:
            bounds = island.bounding_box()
            low, high = bounds[0], bounds[3]
            # A paired scan may touch at the soles or at the fingertips.
            # A real attachment spanning both sides needs a new donor.
            if low < center_x-.018 and high > center_x+.018 and island.volume() >= .03*major:
                raise ValueError(f"Separate the fused pair at capture before fitting {kind}")
            groups["left" if (low+high)/2 >= center_x else "right"].append(island)
        return {f"{side} {kind}": engine.Manifold.batch_boolean(parts, engine.OpType.Add)
                for side, parts in groups.items() if parts}
    if kind == "ring":
        # An independent front metal component can keep its own node. A
        # fused buckle remains in the source band and keeps its silhouette.
        components = sorted(_components(solid),key=lambda s:s.volume(),reverse=True)
        if len(components)>1:
            main = components[0]
            low_x, low_y, low_z, high_x, high_y, high_z = main.bounding_box()
            height = high_y-low_y
            belt, buckle = [main], []
            for part in components[1:]:
                ax, ay, az, bx, by, bz = part.bounding_box()
                front = ((az+bz)/2 > (low_z+high_z)/2) and bz > high_z-.018
                centre = abs((ax+bx-low_x-high_x)/2) < (high_x-low_x)*.25
                buckle_like = front and centre and by-ay >= height*.16 and bx-ax <= (high_x-low_x)*.62
                (buckle if buckle_like else belt).append(part)
            if buckle:
                add = engine.OpType.Add
                return {"band":engine.Manifold.batch_boolean(belt,add),
                        "buckle":engine.Manifold.batch_boolean(buckle,add)}
    return {kind:solid}


def _has_contact(mesh, body, limit):
    take = np.linspace(0, len(mesh.vertices)-1, min(len(mesh.vertices), 1600),dtype=int)
    points = mesh.vertices[take]
    nearest = cKDTree(body.vertices).query(points)[0]
    if nearest.min() <= limit:
        return True
    # Large faces can touch even when none of their corners are close.
    signed, _ = signed_surface(body, points, candidates=12)
    return bool(np.min(np.abs(signed)) <= limit)


def fit_accessory(mesh, base, *, kind, thickness=.005, supports=()):
    """Return a mapping of node suffixes to meshes and a pass/retry/stop check.

    Inputs have already been registered in metre XYZ with +Y up and +Z
    forward. The fit cuts the underneath surface out of the donor. It
    preserves the exposed source triangles and never modifies the support.
    The caller owns placement, final skin weights and pose checks. Supply any
    closed underlying clothing through supports, with the neutral skin first
    as base so that left and right keep the body's coordinate convention.
    """
    if kind not in KINDS:
        raise ValueError(f"Unknown accessory kind {kind!r}. Choose {', '.join(sorted(KINDS))}")
    if not .0005 <= thickness <= .030:
        raise ValueError("Accessory thickness must be between 0.5 and 30 millimetres")
    source = _physical_mesh(mesh)
    lined = not source.is_watertight
    if lined:
        shell = cut_surface(source.vertices,source.faces,np.ones(len(source.vertices)),
                            thickness=thickness,smooth_steps=2,largest=False)
        source = trimesh.Trimesh(shell.closed_vertices,shell.closed_triangles,process=False)
    engine = manifold()
    donor = _solid(engine,source,"Accessory source")
    clearance = min(.003, max(.0008, .35*thickness))
    # A remote layer cannot touch the accessory, including its clearance.
    # Keep it out of the solid operations and topology checks.
    lower, upper = source.bounds + np.array([[-.015], [.015]])
    adjacent = [part for part in supports if np.all(part.bounds[1] >= lower)
                and np.all(part.bounds[0] <= upper)]
    underneath = [_physical_mesh(part) for part in (base, *adjacent)]
    bodies = []
    expanded = []
    for part in underneath:
        bodies.append(_body_at_object(engine,_solid(engine,part,"Body or underneath layer"),source))
        grown = part.copy()
        grown.vertices = part.vertices+part.vertex_normals*clearance
        expanded.append(_body_at_object(engine,_solid(engine,grown,"Expanded underneath surface"),source))
    collision = engine.Manifold.batch_boolean(bodies,engine.OpType.Add)
    support = engine.Manifold.batch_boolean(expanded,engine.OpType.Add)
    overlap = max(0.,(donor ^ collision).volume())
    misses = overlap < 1.e-9 and not any(_has_contact(source,p,max(.013,3*thickness)) for p in underneath)
    if support.is_empty() or misses:
        return {},{"status":"retry","reason":"Placed object misses the underneath surface",
                   "requested_clearance_mm":clearance*1000}
    fitted = donor-support
    remaining = fitted.volume()/max(donor.volume(),1.e-14)
    if fitted.is_empty() or remaining < .035:
        return {},{"status":"retry","reason":"The accessory is buried in the underneath surface",
                   "remaining_volume_fraction":round(max(remaining,0.),4)}
    intersect = max(0.,(fitted ^ collision).volume())
    if intersect > max(1.e-9,donor.volume()*.0006):
        return {},{"status":"retry","reason":"The fitted surface still intersects the underneath solid",
                   "intersection_cm3":round(intersect*1.e6,4)}
    center_x = np.median(underneath[0].vertices[:,0])
    if kind not in PAIRS and kind != "ring" and not lined and remaining > .999999 and mesh.is_volume:
        result = {kind:mesh.copy()}
    else:
        try:
            named = _named_solids(engine,fitted,kind,center_x)
            result = {name:paint(_from_solid(piece),mesh) for name,piece in named.items()}
        except ValueError as error:
            return {},{"status":"retry","reason":str(error)}
    return result,{
        "status":"pass","source_closed":not lined,"piece_names":list(result),
        "requested_clearance_mm":round(clearance*1000,3),
        "remaining_volume_fraction":round(remaining,5),
        "source_intersection_cm3":round(overlap*1.e6,5),
        "intersection_cm3":round(intersect*1.e6,5),
    }
