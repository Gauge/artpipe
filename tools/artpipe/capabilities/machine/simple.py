"""Simple closed solids from the general list shape.solids, in the part's own frame, mm."""
import numpy as np

from .model import frame


def kernel():
    from capabilities.fracture.run import manifold
    return manifold()


def body(vertices, triangles):
    """A closed solid of the kernel from plain arrays."""
    mf = kernel()
    # As it came from the kernel first: merging corners that only touch would break it.
    solid = mf.Manifold(mf.Mesh64(np.ascontiguousarray(vertices, float), np.ascontiguousarray(np.asarray(triangles, np.uint64))))
    if not solid.is_empty():
        return solid
    vertices, back = np.unique(np.round(np.asarray(vertices, float), 5), axis=0, return_inverse=True)
    triangles = back.reshape(-1)[np.asarray(triangles, int)]
    triangles = triangles[(triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2]) & (triangles[:, 0] != triangles[:, 2])]
    solid = mf.Manifold(mf.Mesh64(np.ascontiguousarray(vertices), np.ascontiguousarray(triangles.astype(np.uint64))))
    if solid.is_empty():
        raise ValueError(f"mesh is not a closed solid ({solid.status()})")
    return solid


def arrays(solid):
    raw = solid.to_mesh64()
    return np.array(raw.vert_properties)[:, :3], np.array(raw.tri_verts, int)


def rounds(radius):
    """Sides of a circle whose flats lie at most 0.02 mm inside it."""
    return int(np.clip(np.ceil(np.pi / np.arccos(max(1 - .02 / radius, 0))), 24, 128)) // 4 * 4


def thread(radius, pitch, starts, length, depth):
    """A right hand screw (left hand for a negative pitch): its cross-section turned as it rises. Lead is pitch times starts. Angle 0 lies at z = 0."""
    mf, n = kernel(), max(48, 16 * starts)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    saw = np.abs((t * starts / (2 * np.pi)) % 1 - .5) * 2
    r = radius - depth * np.clip(1.5 * saw - .25, 0, 1)
    turns = length / (pitch * starts)
    return mf.Manifold.extrude(mf.CrossSection([np.stack([r * np.cos(t), r * np.sin(t)], 1)]), length, int(np.ceil(abs(turns) * 48)), 360 * turns).simplify(.01)


def rounded(rings, low, high, radius, keep=False):
    """A flat shape with round edges: a ball rolled along the shrunken shape. With keep, sharp corners of the outline stay sharp in the middle of the height."""
    mf = kernel()
    shape = mf.CrossSection([np.array(r, float) for r in rings], mf.FillRule.EvenOdd)
    radius = min(radius, .45 * (high - low))
    core = shape.offset(-radius, mf.JoinType.Round, circular_segments=24).simplify(.02 * radius)
    while core.is_empty() and radius > .05:
        radius /= 2
        core = shape.offset(-radius, mf.JoinType.Round, circular_segments=24).simplify(.02 * radius)
    if core.is_empty():
        return mf.Manifold.extrude(shape, high - low).translate([0, 0, low])
    if not keep:
        shape = core.offset(radius, mf.JoinType.Round, circular_segments=24)
    # The straight sides stand only where the ball reaches them, so that no step shows.
    solids = [mf.Manifold.extrude(core, high - low).translate([0, 0, low]), mf.Manifold.extrude(shape, high - low - 2 * radius).translate([0, 0, low + radius])]
    ball = arrays(mf.Manifold.sphere(radius, 24))[0]
    for ring in core.to_polygons():
        ring = np.c_[np.array(ring), np.zeros(len(ring))]
        for z in (low + radius, high - radius):
            solids += [mf.Manifold.hull_points(np.concatenate([ball + a, ball + b]) + [0, 0, z]) for a, b in zip(ring, np.roll(ring, -1, 0))]
    return mf.Manifold.batch_boolean(solids, mf.OpType.Add).simplify(.004)


def one(spec):
    mf, kind = kernel(), spec["type"]
    low, high = spec.get("z", [0, 1])
    if kind == "extrude":
        if spec.get("round"):
            return _place(rounded([spec["outline"], *spec.get("holes", [])], low, high, spec["round"], spec.get("keep", False)), spec)
        if spec.get("bevel"):
            from .solids import loft
            return _place(loft([spec["outline"], *spec.get("holes", [])], [low, high], spec["bevel"]), spec)
        rings = [np.array(spec["outline"], float)] + [np.array(h, float) for h in spec.get("holes", [])]
        solid = mf.Manifold.extrude(mf.CrossSection(rings, mf.FillRule.EvenOdd), high - low).translate([0, 0, low])
    elif kind == "cylinder":
        solid = mf.Manifold.cylinder(high - low, spec["radius"], spec.get("radius_top", spec["radius"]), rounds(spec["radius"])).translate([0, 0, low])
    elif kind == "hex":
        solid = mf.Manifold.cylinder(high - low, spec["across"] / 3 ** .5, -1, 6).translate([0, 0, low])
    elif kind == "lathe":
        ring = np.array(spec["profile"], float)
        solid = mf.Manifold.revolve(mf.CrossSection([ring], mf.FillRule.NonZero), rounds(ring[:, 0].max()))
        if solid.is_empty():
            solid = mf.Manifold.revolve(mf.CrossSection([ring[::-1]], mf.FillRule.NonZero), rounds(ring[:, 0].max()))
    elif kind == "ball":
        solid = mf.Manifold.sphere(spec["radius"], rounds(spec["radius"]))
    elif kind == "ring":
        n = rounds(spec["wire"])
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([spec["radius"] + spec["wire"] * np.cos(t), spec["wire"] * np.sin(t)], 1)
        solid = mf.Manifold.revolve(mf.CrossSection([ring]), rounds(spec["radius"])).translate([0, 0, low if "z" in spec else 0])
    elif kind == "wire":
        from .solids import sweep
        solid = sweep(np.array(spec["path"], float), spec["radius"], closed=spec.get("closed", True))
    elif kind == "sections":
        from .solids import sections
        return _place(sections(spec["sections"], spec.get("outline")), spec)
    elif kind == "thread":
        solid = thread(spec["radius"], spec["pitch"], spec.get("starts", 1), high - low, spec.get("depth", .5 * abs(spec["pitch"]))).translate([0, 0, low])
        solid = solid.rotate([0, 0, 360 * low / (spec["pitch"] * spec.get("starts", 1))])
    else:
        raise ValueError(f"solids: {kind!r} is unknown; use extrude, cylinder, hex, lathe, ball, ring, sections, wire or thread")
    return _place(solid, spec)


def _place(solid, spec):
    """Move a solid to its place, then copy it: `repeat` times about own z, or to every point of `places`."""
    mf = kernel()
    if "at" in spec or "axis" in spec:
        at = [*spec.get("at", [0, 0]), 0][:3]
        place = frame(dict(at=at, axis=spec.get("axis", [0, 0, 1]), **{k: spec[k] for k in ("x", "turn") if k in spec}))
        solid = solid.transform(place[:3])
    copies = [solid.rotate([0, 0, 360 * i / spec["repeat"]]) for i in range(spec["repeat"])] if spec.get("repeat", 1) > 1 else [solid]
    if spec.get("places"):
        copies = [c.translate([*p, 0][:3]) for c in copies for p in spec["places"]]
    return mf.Manifold.batch_boolean(copies, mf.OpType.Add) if len(copies) > 1 else copies[0]


def build(part):
    """Add and cut in the order of the list."""
    out = kernel().Manifold()
    for spec in part["shape"]["solids"]:
        out = out - one(spec) if spec.get("cut") else out + one(spec)
    if out.is_empty():
        raise ValueError(f"part {part['id']}: its solids leave nothing")
    return arrays(out)
