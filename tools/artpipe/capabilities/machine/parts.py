"""Build separate solids in a part's local frame, before assembly or motion."""

from copy import deepcopy
from math import pi
from pathlib import Path
import re

import numpy as np

from .solids import combine, cylinder, height, helix, loft, manifold, plate, ring, section, sections, solid, sweep, threaded
from .wheels import drill, pallet, wheel


# sRGB approximations of metal reflectance, intended for glTF's metallic workflow.
MATERIALS = {
    "brass": ("#F3D58A", 1, .32), "bronze": ("#CF955A", 1, .38),
    "steel": ("#C5C8CB", 1, .30), "iron": ("#A3A6A9", 1, .47),
    "copper": ("#F6B798", 1, .29), "gold": ("#FFE19A", 1, .23),
    "blued": ("#275792", .87, .28), "ruby": ("#AC1741", .05, .17),
    "enamel": ("#354044", 0, .36), "rubber": ("#232323", 0, .69),
}


def materials():
    return {k: dict(color=c, metallic=m, roughness=r) for k, (c, m, r) in MATERIALS.items()}


def _spring(s):
    wire, turns, radius = s["wire"], s["turns"], s["radius"]
    inner = s.get("inner")
    if not turns or radius <= wire:
        raise ValueError("spring radius must exceed wire radius and turns must be nonzero")
    if inner is None:
        lo, hi = height(s)
        z = [lo + wire, hi - wire]
        space = hi - lo - 2 * wire
    else:
        space = radius - inner
        z = [0, 0]
    if space <= 2 * wire * abs(turns):
        raise ValueError("spring coils touch")
    # Return in sweep order, even as length changes. A CSG kernel reorders
    # equivalent triangles, which would break animation shape keys.
    return sweep(helix(radius, turns, z, inner), wire, raw=True)


def _rod(s):
    length, width = s["length"], s["width"]
    profile = section([[0, -width/2], [length, -width/2], [length, width/2], [0, width/2]])
    ends = s.get("ends", [{}, {}])
    for x, end in zip([0, length], ends, strict=True):
        profile += section(ring(end.get("radius", .7*width), 48, [x, 0]))
        if end.get("hole"):
            profile -= section(ring(end["hole"], 32, [x, 0]))
    return profile


def _fastener(kind, s):
    r = s["radius"]
    z = height(s)[1]
    body = threaded(s) if "pitch" in s else cylinder(s)
    if kind == "shaft":
        return body
    h, head = s.get("head_height", .9 * r), s.get("head_radius", 1.65 * r)
    if kind == "rivet":
        cap = manifold().Manifold.sphere(1, 32).scale([head, head, h])
        cap = cap.trim_by_plane([0, 0, 1], 0).translate([0, 0, z])
    else:
        cap = cylinder(dict(radius=head, z=[z, z+h], sides=6 if kind == "bolt" else 48,
                            bevel=s.get("bevel", min(.2*h, .22))))
        if kind == "screw":
            slot = manifold().Manifold.cube([head*2.1, .32*r, .8*h], center=True)
            cap -= slot.translate([0, 0, z+h])
    return body + cap


def chain_parts(name, count, length, width, wire):
    """A straight chain of separate alternating links, with local +X along the chain."""
    if not 4*wire < width < length or count < 1:
        raise ValueError("links need length > width > four wire radii")
    return [dict(id=f"{name}_{i:03d}", kind="chain", group=name, material="steel",
                 at=[i*(length - 2.1*wire), 0, 0], axis=[0, 1, 0] if i % 2 else [0, 0, 1],
                 shape=dict(length=length, width=width, wire=wire)) for i in range(count)]


def _form(kind, s):
    bevel = s.get("bevel", .12)
    if kind in ("shaft", "bolt", "screw", "rivet"):
        return _fastener(kind, s)
    if kind in ("gear", "pinion", "ratchet", "wheel", "escape_wheel", "flange"):
        return wheel(kind, s)
    if kind in ("bearing", "nut"):
        return cylinder(dict(s, sides=s.get("sides", 6 if kind == "nut" else 64)))
    if kind == "pipe":
        if "path" not in s:
            return cylinder(s)
        path = s["path"]
        tube = sweep(path, s["radius"], sides=32)
        if s.get("bore"):
            tube -= sweep(path, s["bore"], sides=32)
        return tube
    if kind in ("chain", "belt"):
        w = s["width"]
        d = .5 * (s["length"] - w)
        arc = np.linspace(-pi/2, pi/2, 24)
        half = np.column_stack((d + .5*w*np.cos(arc), .5*w*np.sin(arc), np.zeros_like(arc)))
        return sweep(np.vstack((half, -half)), s["wire"], closed=True)
    if "sections" in s:
        return sections(s["sections"], s.get("outline"))
    if kind == "free":
        return _cast(s)
    if kind == "pallet":
        profile = pallet(s)
    elif kind == "rod":
        profile = _rod(s)
    else:
        if "top" in s:
            return loft([s["outline"], *drill(s), *s.get("windows", [])], height(s), bevel, s["top"])
        profile = section(s["outline"])
    for path in drill(s) + s.get("windows", []):
        profile -= section(path)
    return plate(profile, height(s), bevel)


def _cast(s):
    """Fit a cleaned generated shell to stated local bounds, then machine its interfaces."""
    import trimesh

    mesh = trimesh.load(str(s["source"]), force="mesh", process=True)
    if str(s["source"]).lower().endswith((".glb", ".gltf")):
        mesh.vertices = mesh.vertices[:, [0, 2, 1]] * [1, -1, 1]
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh = max(mesh.split(only_watertight=False), key=lambda item: item.area)
    mesh.fill_holes()
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError("run meshfix on the generated body before cutting")
    lo, hi = np.asarray(s["bounds"])
    if not np.all(hi > lo):
        raise ValueError("invalid casting bounds")
    pos = (mesh.vertices - mesh.bounds[0]) / mesh.extents * (hi-lo) + lo
    body = solid(pos, mesh.faces)
    if "outline" in s:
        body ^= loft([s["outline"]], [lo[2], hi[2]], s.get("bevel", .15))
    for path in drill(s):
        body -= loft([path], [lo[2]-1, hi[2]+1], 0)
    return body


def build(part):
    """Return local-mm vertices and outward triangles. The caller applies at/axis/turn."""
    s = part["shape"]
    kind = part["kind"]
    if "solids" in s:
        from . import simple
        return simple.build(part)
    if kind == "spring":
        return _spring(s)
    body = _form(kind, s)
    for spec in ([s["shaft"]] if "shaft" in s else []) + s.get("pins", []):
        body += cylinder(spec)
    body = combine(s.get("tools", []), body)
    if body is None or body.is_empty() or body.volume() <= 0:
        raise ValueError(f"invalid or empty part {part.get('id', kind)}")
    data = body.to_mesh64()
    return np.asarray(data.vert_properties)[:, :3].copy(), np.asarray(data.tri_verts, dtype=int)


def prepare(machine, folder):
    """Write local meshes under folder/parts. Existing shape.mesh inputs win."""
    from .surface import export

    folder = Path(folder)
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    result = deepcopy(machine)
    seen = set()
    moving = {link["part"] for link in result.get("links", []) if link["type"] == "spring"}
    for part in result["parts"]:
        name, shape = part["id"], part["shape"]
        if name in seen or not re.fullmatch("[a-z0-9_]+", name):
            raise ValueError(f"invalid or repeated part id {name!r}")
        seen.add(name)
        # Preserve unsplit vertex order for the moving spring shape keys.
        if "mesh" in shape or name in moving:
            continue
        local = deepcopy(part)
        if "source" in shape:
            source = (folder / shape["source"]).resolve()
            if not source.is_relative_to(folder.resolve()):
                raise ValueError("casting source must be beside machine.json")
            local["shape"]["source"] = source
        vertices, faces = build(local)
        shape["mesh"] = f"parts/{name}.glb"
        export(folder / shape["mesh"], name, vertices, faces, result["materials"][part["material"]],
               shape.get("wear", 0))
    return result
