"""Closed solids for the kinds of shape in a form. Millimetres, Z up. `form_build.py` calls `Shop.part`.

Each kind is a function of the shape's fields. What a field takes from a view comes through `form_views.Regions`.
"""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capabilities.fracture.run import manifold
from workbench import carved, carved_evidence, carved_mesh, form_views
from workbench.form import axis_of
from workbench.inside.quads import frame

CHORD = .02             # mm between a curve and its straight pieces
FINE = .002             # mm that thinning may move a surface: small relief tilts the faces beside it with more


class ShapeError(ValueError):
    def __init__(self, field, what, allowed=None):
        self.field, self.what, self.allowed = field, what, allowed
        super().__init__(what)


def solid(points, faces, what="shape"):
    mf = manifold()
    out = mf.Manifold(mf.Mesh64(np.ascontiguousarray(points, float), np.ascontiguousarray(faces, np.uint64)))
    if out.status() != mf.Error.NoError or out.is_empty():
        raise ShapeError("kind", f"the {what} does not close into a solid ({out.status().name})")
    return out if out.volume() > 0 else solid(points, np.asarray(faces)[:, ::-1], what)


def done(body):
    """The body worked out now. Left alone, Manifold gathers several steps and its joint union of them can crash."""
    body.num_tri()
    return body


def union(bodies):
    """All bodies as one, joined in pairs."""
    bodies = list(bodies)
    while len(bodies) > 1:
        bodies = [done(a + b) for a, b in zip(bodies[::2], bodies[1::2])] + bodies[len(bodies) // 2 * 2:]
    return bodies[0]

def around(radius):
    """Straight pieces around a circle."""
    return int(np.clip(4 * math.ceil(math.pi / math.acos(max(-1, 1 - CHORD / max(radius, .05))) / 4), 24, 256))


def section(polygons):
    """A 2D area from closed outlines, holes wound the other way."""
    mf = manifold()
    return mf.CrossSection([np.asarray(p, float) for p in polygons], mf.FillRule.EvenOdd)


def set_out(body, axes, at=(0, 0, 0)):
    """A body from local coordinates, `axes` holding the three local directions as columns."""
    return body.transform(np.column_stack((axes, np.asarray(at, float))))


def shaded(body, sharp=35.):
    """The solid with normals at its corners, smooth across every edge that bends by less than `sharp` degrees. A large flat face
    counts more than the narrow strips beside it and so stays flat. Manifold's own step turns the walls of earlier cuts inside out
    and takes gigabytes for a knurl."""
    m = body.to_mesh64()
    points, faces = np.array(m.vert_properties[:, :3], float), np.array(m.tri_verts, int)
    same = np.arange(len(points))
    same[np.asarray(m.merge_from_vert, int)] = np.asarray(m.merge_to_vert, int)
    used, faces = np.unique(same[faces], return_inverse=True)
    points, faces = points[used], faces.reshape(-1, 3)
    p = points[faces]
    way = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(way, axis=1)
    way /= np.maximum(area, 1e-300)[:, None]
    # Each edge from a to b meets its twin from b to a; the corners at both ends are one where the edge is smooth.
    corner = np.arange(3 * len(faces))
    start, end = faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1)
    after = 3 * (corner // 3) + (corner + 1) % 3
    there, back = np.lexsort((end, start)), np.lexsort((start, end))
    bend = (way[there // 3] * way[back // 3]).sum(1)
    joined = lambda ends, size: connected_components(sparse.coo_matrix((np.ones(len(ends[0]), bool), ends), (size, size)), directed=False)
    level = bend > 1 - 1e-8
    sheets, sheet = joined((there[level] // 3, back[level] // 3), len(faces))
    area = np.bincount(sheet, area, sheets)[sheet]
    smooth = bend > math.cos(math.radians(sharp))
    one, two = there[smooth], back[smooth]
    links = np.concatenate((one, after[one])), np.concatenate((after[two], two))
    count, group = joined(links, len(corner))
    a, b = np.roll(p, -1, axis=1) - p, np.roll(p, 1, axis=1) - p
    wide = np.arctan2(np.linalg.norm(np.cross(a, b), axis=2), (a * b).sum(2)).reshape(-1) * area[corner // 3]
    normal = np.stack([np.bincount(group, wide * way[corner // 3, k], count) for k in range(3)], 1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    own = np.zeros(count, int)
    own[group] = start
    first = np.zeros(len(points), int)
    first[own[::-1]] = np.arange(count)[::-1]
    extra = np.flatnonzero(first[own] != np.arange(count))
    mf = manifold()
    made = done(mf.Manifold(mf.Mesh64(np.hstack((points[own], normal)), group.reshape(-1, 3).astype(np.uint64), extra.astype(np.uint64), first[own[extra]].astype(np.uint64))))
    return made if made.status() == mf.Error.NoError else done(body.calculate_normals(0, sharp))


def both_ends(value, room):
    """The rounding at the low and the high end, made smaller together where the height has no room for both."""
    low, high = value if isinstance(value, (list, tuple)) else (value, value)
    less = min(1., room / max(low + high, 1e-9))
    return low * less, high * less


def layered(area, low, high, radius):
    """A plate over a 2D area whose outer edges are rounded, for any outline: bands between outlines moved inwards.
    `radius` is one number or [at the low face, at the high face]."""
    mf = manifold()
    first, last = both_ends(radius, .98 * (high - low))
    if first != last:                                   # two halves, each from a plate of even rounding twice as high
        middle = low + first + (high - low - first - last) / 2
        lower, upper = layered(area, low, 2 * middle - low, first), layered(area, 2 * middle - high, high, last)
        return done(lower.trim_by_plane((0, 0, -1), -middle) + upper.trim_by_plane((0, 0, 1), middle))
    radius = first
    if radius <= 0:
        return area.extrude(high - low).translate((0, 0, low))
    steps = min(max(5, math.ceil(math.pi / 4 / math.acos(1 - min(.02 / radius, .5)))), 24)     # chords within 0.02 mm of the arc
    # Pairs of (inwards, down from the face): from the side (0, radius) to the face (radius, 0).
    drops = [(radius - x, y) for x, y in [(radius * math.sin(a), radius * (1 - math.cos(a))) for a in np.linspace(math.pi / 2, 0, steps + 1)]]
    areas = [area.simplify(1e-4)]
    levels = [drops[0][1]]
    for inward, down in drops[1:]:
        next_ = area.offset(-inward, mf.JoinType.Round, 2., 24).simplify(1e-3)
        if next_.is_empty():
            break
        areas.append(next_)
        levels.append(down)
    points, faces, index = [], [], {}

    def vertex(xy, z):
        key = (round(float(xy[0]), 7), round(float(xy[1]), 7), round(float(z), 7))
        if key not in index:
            index[key] = len(points)
            points.append(key)
        return index[key]

    def flat(polygons, heights, up):
        flatlist = [p for p in polygons if len(p) >= 3]
        spots = [(xy, z) for p, z in zip(polygons, heights) if len(p) >= 3 for xy in p]
        for t in mf.triangulate(flatlist, 1e-9, False):
            ids = [vertex(*spots[k]) for k in t]
            if len(set(ids)) == 3:
                faces.append(ids if up else ids[::-1])

    rings = [[np.asarray(p) for p in a.to_polygons()] for a in areas]
    for sign, face in ((1, high), (-1, low)):
        height = [face - sign * d for d in levels]
        for (outer, z0), (inner, z1) in zip(zip(rings, height), zip(rings[1:], height[1:])):
            flat([*outer, *[p[::-1] for p in inner]], [*[z0] * len(outer), *[z1] * len(inner)], sign > 0)
        flat(rings[-1], [height[-1]] * len(rings[-1]), sign > 0)
    top, bottom = high - levels[0], low + levels[0]
    for ring in rings[0]:
        for p, q in zip(ring, np.roll(ring, -1, axis=0)):
            a, b, c, d = vertex(p, bottom), vertex(q, bottom), vertex(q, top), vertex(p, top)
            faces += [[a, b, c], [a, c, d]]
    try:
        return solid(np.array(points), np.array(faces), "plate")
    except ShapeError:                                  # two bands met in a point: keep the plate with plain edges
        return area.extrude(high - low).translate((0, 0, low))


def loft(rings, what="body"):
    """Rings of equal count joined to a closed body."""
    mf = manifold()
    rings = np.asarray(rings, float)
    m, n = rings.shape[:2]
    i, k = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    a, b = i * n + k, i * n + (k + 1) % n
    faces = [np.stack([a, b, b + n], -1).reshape(-1, 3), np.stack([a, b + n, a + n], -1).reshape(-1, 3)]
    for row, flip in ((0, True), (m - 1, False)):
        ring = rings[row]
        x = ring[1:] - ring[0]
        normal = np.cross(x[:-1], x[1:]).sum(0)
        axes = frame(normal)
        cap = np.array(mf.triangulate([ring @ axes[:, :2]], 1e-9, False)).reshape(-1, 3)
        faces.append((cap[:, ::-1] if flip else cap) + row * n)          # the ring runs the same way round in the cap as in the sides
    return solid(rings.reshape(-1, 3), np.concatenate(faces), what)


def smooth_path(points, chord=.15):
    """Points along a soft curve through the given ones."""
    p = np.asarray(points, float)
    if len(p) < 3:
        return p, np.linspace(0, 1, len(p))
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    if (np.diff(way) <= 0).any():
        raise ShapeError("path", "two points of the path are the same", "points that move on")
    from scipy.interpolate import CubicSpline
    t = np.linspace(0, way[-1], int(np.clip(way[-1] / max(chord * 8, way[-1] / 400), 12 * len(p), 500)))
    t = np.unique(np.concatenate([t, way]))
    return CubicSpline(way, p, bc_type="natural")(t), t / way[-1]


def superoval(a, b, n, turn, count, c=None, d=None):
    """A closed oval. `a` and `b` are its half sizes, `c` and `d` those on the far sides where they differ: an egg."""
    t = 2 * np.pi * np.arange(count) / count
    x, y = np.cos(t), np.sin(t)
    x = np.where(x >= 0, a, c or a) * np.sign(x) * np.abs(x) ** (2 / n)
    y = np.where(y >= 0, b, d or b) * np.sign(y) * np.abs(y) ** (2 / n)
    return np.stack([x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn)], 1)


def reach_of(a, b, n, turn, direction, c=None, d=None):
    """How far such an oval reaches from its middle in a direction."""
    x, y = np.cos(direction - turn), np.sin(direction - turn)
    q = n / (n - 1)
    return (np.abs(np.where(x >= 0, a, c or a) * x) ** q + np.abs(np.where(y >= 0, b, d or b) * y) ** q) ** (1 / q)


def smooth_ring(points):
    """A soft closed curve through points along an outline."""
    from scipy.interpolate import CubicSpline
    q = np.concatenate([points, points[:1]])
    way = np.concatenate([[0], np.cumsum(np.sqrt(np.linalg.norm(np.diff(q, axis=0), axis=1)))])
    return CubicSpline(way, q, bc_type="periodic")(np.linspace(0, way[-1], 12 * len(points), endpoint=False))


def oval_through(points, circle=False):
    """The oval, or circle, that runs nearest to some points along its edge."""
    p = np.asarray(points, float)
    low, high = p.min(0), p.max(0)
    half = np.maximum((high - low) / 2, 1e-3)
    if circle:
        x, y, r = least_squares(lambda q: np.hypot(*(p - q[:2]).T) - q[2], [*(low + high) / 2, half.mean()]).x
        return np.array([x, y]) + superoval(r, r, 2., 0., around(r))

    def off(q):
        d = (p - q[:2]) @ np.array([[np.cos(q[5]), -np.sin(q[5])], [np.sin(q[5]), np.cos(q[5])]])
        far = (np.abs(d / q[2:4]) ** q[4]).sum(1) ** (1 / q[4])             # 1 on the oval
        return np.append((1 - 1 / np.maximum(far, 1e-6)) * np.hypot(*d.T), .05 * half.mean() * (q[4] - 2))
    at = least_squares(off, [*(low + high) / 2, *half, 2., 0.], bounds=([-np.inf, -np.inf, *half * .3, 1.6, -.8], [np.inf, np.inf, *half * 3, 8, .8])).x
    return at[:2] + superoval(*at[2:6], 96)


def filled(at, values, good, slope=0.):
    """Values at all places: soft through the good ones, going on straight past the ends."""
    if good.sum() < 2:
        raise ShapeError("stations", "the part shows its edge in too few places in one of the views", "views in which its sides stand free")
    x, y = at[good], values[good]
    out = PchipInterpolator(x, y, extrapolate=False)(at)
    k = max(2, min(len(x) // 6, 12))
    for ends, where in (((x[:k], y[:k]), at < x[0]), ((x[-k:], y[-k:]), at > x[-1])):
        if where.any():
            tilt = np.polyfit(*ends, 1)[0]
            anchor = (x[0], y[0]) if where[0] else (x[-1], y[-1])
            far = at[where] - anchor[0]
            out[where] = anchor[1] + tilt * far
    return out


class Shop:
    """Makes the parts of one form."""

    def __init__(self, form, folder, regions, python=None):
        self.form, self.folder, self.regions = form, Path(folder), regions
        self.rows = {p["name"]: p for p in form["parts"]}
        self.made, self.busy, self.notes, self.insides = {}, [], [], []
        self.python = python or sys.executable

    def part(self, name):
        if name in self.made:
            return self.made[name]
        if name in self.busy:
            raise ShapeError("cut", f"{' cuts '.join([*self.busy, name])}: the parts cut each other in a circle", "one direction of cutting")
        self.busy.append(name)
        row, hollow = self.rows[name], len(self.insides)
        body = self.shape(row, name, "")
        for i, more in enumerate(row.get("add", ())):
            body = done(body + self.shape(more, name, f"add[{i}]."))
        for i, more in enumerate(row.get("keep", ())):
            body = done(body ^ self.shape(more, name, f"keep[{i}]."))
            if body.is_empty():
                raise ShapeError(f"keep[{i}]", "this shape and the part do not share any volume", "an overlapping shape")
        if row.get("trim"):
            body = self.trimmed(body, row["trim"], name)
        while len(self.insides) > hollow:               # a pipe is hollowed after its outside has its shape
            body = done(body - self.insides.pop())
        for i, less in enumerate(row.get("cut", ())):
            if "part" in less:
                body = done(body - self.room(name, less, body))
            else:
                body = done(body - self.shape(less, name, f"cut[{i}]."))
            if body.is_empty():
                raise ShapeError(f"cut[{i}]", "this cut takes the whole part away", "a smaller cut or another place")
        if body.is_empty() or body.volume() <= 0:
            raise ShapeError("kind", "the part has no solid volume", "a shape with positive volume")
        body = body.simplify(FINE / 2)
        self.busy.pop()
        self.made[name] = body
        return body

    def shape(self, row, part, where):
        """The solid of one row. The same row from the same pictures is made once."""
        memo, key = self.regions.memo, None if '"copy"' in (text := json.dumps(row, sort_keys=True)) or '"script"' in text else (part, bool(where), text)
        if key in memo:
            body, insides, notes = memo[key]
            self.insides += insides
            self.notes += notes
            return body
        inner, said = len(self.insides), len(self.notes)
        body = self.shaped(row, part, where)
        if body.is_empty():
            raise ShapeError(where + "kind", "the shape is empty after construction", "a shape with positive volume")
        if row["kind"] != "copy":                         # a smooth wall keeps its shading where it is cut later
            body = shaded(body)
        if key:
            if len(memo) > 600:
                del memo[next(iter(memo))]
            memo[key] = body, self.insides[inner:], self.notes[said:]
        return body

    def shaped(self, row, part, where):
        try:
            body = getattr(self, row["kind"])(row, part).simplify(.005)     # measured faces come as a fine grid
        except ShapeError as e:
            if not e.field.startswith(where):
                e.field = where + e.field
            raise
        if row["kind"] == "copy" and row.get("mirror"):
            row = {**row, "mirror": {**row["mirror"], "only": True}}
        if where:                                       # a cut or an addition may be shaped by further ones before it is repeated
            for i, more in enumerate(row.get("keep", ())):
                body = done(body ^ self.shape(more, part, f"{where}keep[{i}]."))
            for i, more in enumerate(row.get("cut", ())):
                body = done(body - self.shape(more, part, f"{where}cut[{i}]."))
        return copies(body, row)

    def room(self, name, less, own_body):
        """The space another part takes, wider by the clearance, with its way out along the joint."""
        other = self.part(less["part"])
        gap = less.get("clearance", 0)
        body = widened(other, gap) if gap else other
        for more, row in self.rows.items():             # what sits in the other part belongs to its space
            tie = row.get("joint") or {}
            if tie.get("with") == less["part"] and tie.get("how") in ("fits in", "slides in", "screwed") and more not in (*self.busy, name):
                body = done(body + (widened(self.part(more), gap) if gap else self.part(more)))
        joint = self.rows[name].get("joint") or {}
        own = joint.get("with") == less["part"] and joint.get("how") in ("fits around", "fits in", "slides in") and "remove" in joint
        way = less.get("along") or ([-c for c in joint["remove"]] if own else None)
        tie = self.rows[less["part"]].get("joint") or {}
        if not way and tie.get("with") == name and tie.get("how") in ("fits in", "slides in") and "remove" in tie:
            way = tie["remove"]
        if way and any(way):
            low, high = np.reshape(other.bounding_box(), (2, 3))
            long = min(np.linalg.norm(way), np.linalg.norm(high - low))
            unit = np.asarray(way, float) / np.linalg.norm(way)
            # Only what lies around the part itself, or gets there on the way, can touch it.
            a, b = np.reshape(own_body.bounding_box(), (2, 3))
            a, b = np.minimum(a, a - unit * long) - 1, np.maximum(b, b - unit * long) + 1
            body = done(body ^ manifold().Manifold.cube(tuple(b - a)).translate(tuple(a)))
            coarse = body.simplify(max(.02, .3 * gap)) if gap else body
            steps = int(np.clip(long / 1.5, 4, 40))
            body = union([body, *(coarse.translate(tuple(unit * long * (k / steps) ** 1.3)) for k in range(1, steps + 1))])
        return body

    # Outlines

    def shot(self, view):
        return self.regions.shots[view]

    def area(self, value, part, axes, level=0., opening=0.):
        """A 2D area in the plane of the local directions `axes[:, :2]` at height `level` along `axes[:, 2]`."""
        mf = manifold()
        if "points" in value:
            out = section([value["points"]])
        elif "circle" in value:
            out = mf.CrossSection.circle(value["circle"], around(value["circle"]))
        elif "corners" in value:
            t = np.radians(value.get("turn", 0)) + 2 * np.pi * np.arange(int(value["corners"])) / int(value["corners"])
            out = section([value["radius"] * np.stack([np.cos(t), np.sin(t)], 1)])
        elif "rect" in value:
            w, h = value["rect"]
            r = value.get("round", 0)
            out = mf.CrossSection.square((w - 2 * r, h - 2 * r), True)
            out = out.offset(r, mf.JoinType.Round, 2., around(r)) if r else out
            if value.get("turn"):
                out = out.rotate(value["turn"])
        else:
            return self.traced(value, part, axes, level, opening)
        if out.is_empty():
            raise ShapeError("outline", "the outline encloses nothing", "points in order along the edge")
        return out

    def traced(self, value, part, axes, level, opening):
        """An outline from a picture, laid on the plane at `level`. `opening` is how thick the plate is that it pierces."""
        mf = manifold()
        shot = self.shot(value["view"])
        slope = abs(shot.cam.back @ axes[:, 2])
        if slope < .35:
            raise ShapeError("outline.view", f"{shot.name} looks along the plate, not onto it", "a view that faces the outline")
        try:
            if "points_px" in value:
                lines = [np.asarray(value["points_px"], float)]
            elif "within_px" in value:
                # The outer edge comes from the picture, the borders to other parts from the polygon.
                area = np.asarray(value["within_px"], float)
                whole = section([p for _, p in form_views.contours(self.regions.field(None, shot.name))])
                own = whole ^ section([area if polygon_area(area) > 0 else area[::-1]])
                lines = [np.asarray(p, float) for p in own.to_polygons()]
                if not lines:
                    raise ShapeError("outline.within_px", f"the polygon holds nothing of the object in {shot.name}", "a polygon around the part")
            else:
                hole = "hole_px" in value
                if hole or "at_px" in value:
                    at = value.get("hole_px", value.get("at_px"))
                    ats = at if isinstance(at[0], (list, tuple)) else [at]
                    fields = [form_views.patch_at(shot, p, hole) for p in ats]
                    if any(edge for _, edge in fields):
                        self.notes.append((part, f"the opening in {shot.name} runs to the border of the picture"))
                    field = np.maximum.reduce([f for f, _ in fields])
                else:
                    field = self.regions.field(part, shot.name)
                if not (field > .5).any():
                    raise ShapeError("outline.view", f"{part} does not show in {shot.name}", f'name pixels of it: "seen": {{"{shot.name}": [[x, y]]}}')
                lines = [p for _, p in form_views.contours(field, least=8 if shot.whole else 60)]
        except ShapeError:
            raise
        except ValueError as e:
            raise ShapeError("outline", str(e), "another pixel, or points_px along the edge") from e
        laid = [shot.cam.on_plane(p, axes[:, 2] * level, axes[:, 2]) @ axes[:, :2] for p in lines]
        if value.get("fit") == "smooth":
            laid = [smooth_ring(p) for p in laid]
        elif value.get("fit"):
            laid = [oval_through(laid[0], value["fit"] == "circle")]
        out = section(laid)
        way = -shot.cam.back
        shift = (way - axes[:, 2] * (way @ axes[:, 2])) / (way @ axes[:, 2]) @ axes[:, :2] * opening / 2
        if "hole_px" in value and np.linalg.norm(shift) > .02:      # seen aslant the far rim hides part of the opening
            out = mf.CrossSection.batch_boolean([out.translate(tuple(shift * t)) for t in np.linspace(-1, 1, 5)], mf.OpType.Add)
        return out

    def plate_axes(self, row, field="outline"):
        """Local directions of a plate. Its height runs along the positive model axis or the given one."""
        value = row.get(field, {})
        if "view" in value and "axis" not in row:
            back = self.shot(value["view"]).cam.back
            axis = np.zeros(3)
            axis[np.abs(back).argmax()] = 1
        else:
            axis = np.array(axis_of(row.get("axis")))
        axes = frame(axis)
        if abs(axis[1]) > .99999:
            axes = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).T if axis[1] < 0 else np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]).T
        elif abs(axis[0]) > .99999:
            axes = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]]).T if axis[0] > 0 else np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).T
        return axes.astype(float)

    # Kinds

    def plate(self, row, part):
        axes = self.plate_axes(row)
        seen = "view" in row["outline"]
        at = np.asarray(row.get("at", (0, 0, 0)), float)
        if "faces" in row:
            return self.faced(row, part, axes)
        low, high = row["span"]
        area = self.area(row["outline"], part, axes, (low + high) / 2, high - low)
        body = layered(area, low, high, row.get("round", 0))
        return set_out(body, axes, (0, 0, 0) if seen else at)

    def faced(self, row, part, axes):
        """A plate whose two faces follow its outlines in the views along it."""
        ranges = [self.both_faces(part, v, axes[:, 2]) for v in row["faces"]["views"]]
        anywhere = any(r["free"].any() for r in ranges)
        for r in ranges:
            r["bound"] = [np.where(r["free"], r[k], r[k + "_all"]) if anywhere else r[k] for k in ("low", "high")]
            r["bound"] = [np.where(r["shows"], b, np.nan) for b in r["bound"]]
        low, high = max(np.nanmin(r["bound"][0]) for r in ranges), min(np.nanmax(r["bound"][1]) for r in ranges)
        if "span" in row:
            low, high = max(low, row["span"][0]), min(high, row["span"][1])
        if not low < high:
            raise ShapeError("faces.views", "the views do not agree on a thickness", "views that show the plate from its edge, or a span")
        middle, half = (low + high) / 2, (high - low) / 2 + 1.
        radius = [min(r, .45 * half) for r in both_ends(row.get("round", 0), 2 * half)]
        flat = layered(self.area(row["outline"], part, axes, middle, high - low), middle - half, middle + half, radius)
        flat = flat.refine_to_length(max(.75 / self.shot(row["faces"]["views"][0]).cam.scale, half / 25, .4))
        lines = [(r["along"], *(corner_line(r["at"][r["shows"]], b[r["shows"]], r["pixel"]) for b in r["bound"])) for r in ranges]

        def follow(points):
            world = points @ axes.T
            tops, floors = np.full(len(points), high), np.full(len(points), low)
            for along, lo, hi in lines:
                t = world @ along
                floors, tops = np.maximum(floors, np.interp(t, *lo)), np.minimum(tops, np.interp(t, *hi))
            short = tops < floors + .04
            tops, floors = np.where(short, (tops + floors) / 2 + .02, tops), np.where(short, (tops + floors) / 2 - .02, floors)
            mid, own = (tops + floors) / 2, (tops - floors) / 2
            z = points[:, 2] - middle
            down = half - np.abs(z)                     # below the face of the flat plate
            edge = np.where(z < 0, *radius)
            r = np.minimum(edge, .8 * own)
            lost = down * np.where(edge > 0, r / np.maximum(edge, 1e-9), 1)
            side = np.where(down <= edge + 1e-9, own - lost, (own - r) * np.abs(z) / np.maximum(half - edge, 1e-9))
            return np.column_stack((points[:, :2], mid + np.sign(z) * side))

        return set_out(flat.warp_batch(follow), axes)

    def both_faces(self, part, view, axis):
        """The faces from one view, and from the opposite one where another part hides them in the first."""
        memo, key = self.regions.memo, (part, view, tuple(axis))
        if key not in memo:
            memo[key] = self._both_faces(part, view, axis)
        return dict(memo[key])

    def _both_faces(self, part, view, axis):
        twin = form_views.opposite(self.shot(view), self.regions.shots)
        shows = lambda name: bool((self.regions.label[name] == self.regions.names.index(part)).any())
        if twin is not None and shows(twin.name) and not shows(view):
            return self.faces_seen(part, twin.name, axis)
        one = self.faces_seen(part, view, axis)
        if twin is None or not shows(twin.name):
            return one
        two = self.faces_seen(part, twin.name, axis)
        near = np.abs(one["at"][:, None] - two["at"] * np.sign(one["along"] @ two["along"])).argmin(1)
        better = ~one["free"] & (two["free"] | two["shows"] & ~one["shows"])[near]
        for k in ("low", "high"):
            one[k] = np.where(better, two[k][near], one[k])
        one["free"], one["shows"] = one["free"] | better & two["free"][near], one["shows"] | better
        return one

    def faces_seen(self, part, view, axis):
        """How far a part reaches along `axis` in one view, for each step across: its own border where that stands free,
        and the outline of the whole object, which no part leaves."""
        shot = self.shot(view)
        cam = shot.cam
        if abs(cam.back @ axis) > .05:
            raise ShapeError("faces.views", f"{view} does not look along the plate", "views at right angles to the plate's axis")
        field = self.regions.field(part, view)
        if not (field > .5).any():
            raise ShapeError("faces.views", f"{part} does not show in {view}", f'name pixels of it: "seen": {{"{view}": [[x, y]]}}')
        upright = abs(cam.up @ axis) > .95
        if not upright and abs(cam.right @ axis) < .95:
            raise ShapeError("faces.views", f"{view} shows the plate aslant", "a straight view")
        label = self.regions.label[view]
        sky = label == form_views.SKY
        turned = lambda m: m.T if upright else m        # one row for each step across, running along the axis
        first, last = crossings(turned(field))
        out = crossings(turned(shot.alpha))
        good = np.isfinite(first)
        steps = np.arange(len(good)) + .5
        n = turned(sky).shape[1]
        across = shot.flat(np.stack([steps, steps], 1))[:, 0 if upright else 1]
        ahead = self.in_front(part, shot, cam.right if upright else cam.up, across)
        free = good.copy()
        for e, way in ((first, -1), (last, 1)):
            beside = np.clip((np.where(good, e, 0) + way * 2.2).astype(int), 0, n - 1)
            free &= turned(sky)[np.arange(len(good)), beside] | ahead

        def place(e):
            e = np.where(np.isfinite(e), e, 0)
            uv = shot.flat(np.stack([steps, e] if upright else [e, steps], 1))
            return uv[:, 1] * np.sign(cam.up @ axis) if upright else uv[:, 0] * np.sign(cam.right @ axis)

        own, whole = [place(e) for e in (first, last)], [place(e) for e in out]
        keep = np.isfinite(out[0])
        rows = np.flatnonzero(good)
        shows = (np.arange(len(good)) >= rows[0]) & (np.arange(len(good)) <= rows[-1])
        order = np.flatnonzero(keep)[np.argsort(across[keep])]
        return {"along": cam.right if upright else cam.up, "at": across[order], "free": free[order], "shows": shows[order], "pixel": 1 / cam.scale,
                "low": np.where(good, np.minimum(*own), np.minimum(*whole))[order], "high": np.where(good, np.maximum(*own), np.maximum(*whole))[order],
                "low_all": np.minimum(*whole)[order], "high_all": np.maximum(*whole)[order]}

    def in_front(self, part, shot, along, at):
        """Places along a direction where nothing reaches further towards the camera of `shot` than the part, seen from another side.
        There its border is its own, whatever lies behind it."""
        i = self.regions.names.index(part)
        for other in self.regions.shots.values():
            cam = other.cam
            if other.whole and abs(cam.back @ shot.cam.back) < .02 and abs(cam.back @ along) < .02:
                label = self.regions.label[other.name]
                if (label == i).any():
                    own = reaching(label, other, i, along, shot.cam.back, at)
                    rest = reaching((label >= 0) & (label != i), other, None, along, shot.cam.back, at)
                    return np.isfinite(own) & (own > rest + 2 / cam.scale)
        return np.zeros(len(at), bool)

    def turned(self, row, part):
        axis = np.array(axis_of(row.get("axis")))
        at = np.asarray(row.get("at", (0, 0, 0)), float)
        profile = row["profile"]
        if isinstance(profile, dict):
            profile, at = self.profile_seen(part, profile, axis, at if "at" in row else None)
        p = np.asarray(profile, float)
        mf = manifold()
        if row.get("round"):
            from workbench.inside.quads import eased
            p = np.array(eased(p, row["round"], 6, closed=bool(row.get("ring"))))
        if not row.get("ring"):                         # close the profile along the axis
            p = np.concatenate([[[0, p[0, 1]]] if p[0, 0] > 0 else np.empty((0, 2)), p, [[0, p[-1, 1]]] if p[-1, 0] > 0 else np.empty((0, 2))])
        area = section([p])
        if area.is_empty():
            raise ShapeError("profile", "the profile encloses nothing", "points from one end to the other")
        if row.get("wall"):
            area = area - self.hollow(area, row)
        # CrossSection.revolve turns around its own second direction, which becomes the height.
        return set_out(area.revolve(around(p[:, 0].max())), frame(axis), at)

    @staticmethod
    def hollow(area, row):
        """The inside of a turned vessel: its outline moved in by the wall, with a floor at closed ends and carried out of open ones."""
        mf = manifold()
        wall, half = row["wall"], mf.CrossSection.square((1e4, 2e4)).translate((0, -1e4))
        inner = (area + area.mirror((1, 0))).offset(-wall, mf.JoinType.Miter, 4., 0) ^ half
        if inner.is_empty():
            raise ShapeError("wall", f"{wall} mm leaves no space inside", "a thinner wall")
        _, low, _, high = area.bounds()
        opened = {"high": (1,), "low": (-1,), "both": (1, -1), "no": ()}[row.get("open", "high")]
        floor = row.get("floor", wall)
        for side, edge in ((1, high), (-1, low)):
            if side in opened:
                near = edge - side * wall * 1.05
                mouth = inner ^ mf.CrossSection.square((1e4, .2 * wall)).translate((0, near - .1 * wall))
                if not mouth.is_empty():
                    inner = inner + mf.CrossSection.square((mouth.bounds()[2], abs(edge + side - near))).translate((0, min(near, edge + side)))
            else:
                inner = inner - mf.CrossSection.square((1e4, 1e4)).translate((0, edge - floor if side > 0 else edge + floor - 1e4))
        return inner

    def profile_seen(self, part, value, axis, at):
        """[radius, height] rows and the middle of a round part from its outline. With a `span` the outline of the whole object counts
        between these heights, and `side` names the one that belongs to the part."""
        view, side = value["view"], value.get("side", "both")
        heights, lo, hi, across = self.sides_seen(part, view, axis, whole="span" in value, about=at)
        good = np.isfinite(lo)
        if "span" in value:
            good &= (heights >= value["span"][0]) & (heights <= value["span"][1])
        if good.sum() < 3:
            raise ShapeError("profile.view", f"{part} does not show in {view}", f'name pixels of it: "seen": {{"{view}": [[x, y]]}}')
        middle = float(np.median((lo + hi)[good] / 2)) if at is None else float(at @ across)
        half = {"both": (hi - lo) / 2, "high": hi - middle, "low": middle - lo}[side]
        good &= half > 0
        rows = np.column_stack((half[good], heights[good]))
        if "span" in value:                             # up to the given ends, not to the middle of the last pixel
            rows = np.concatenate([[[rows[0, 0], value["span"][0]]], rows, [[rows[-1, 0], value["span"][1]]]])
        thin = corner_line(rows[:, 1], rows[:, 0], 1 / self.shot(view).cam.scale)[::-1]
        base = across * middle if at is None else np.asarray(at, float)
        return np.column_stack(thin) - [0, base @ axis], base

    def sides_seen(self, part, view, axis, strict=False, whole=False, about=None):
        """(height, lower side, upper side, direction across) along an axis that lies in the picture. With `strict` a side
        counts only where it stands against the sky, with `whole` the sides are those of the whole object, as far as it hangs
        together with the axis through `about`."""
        shot = self.shot(view)
        cam = shot.cam
        if abs(cam.back @ axis) > .05:
            raise ShapeError("views", f"{view} looks along the axis of {part}", "views at right angles to the axis")
        field = self.regions.field(None if whole else part, view)
        ij = np.array([cam.right @ axis, -(cam.up @ axis)])         # the axis in pixels, x to the right and y down
        aside = np.array([-ij[1], ij[0]])
        if abs(ij).max() < .9999:                       # turn the picture so that the axis stands upright
            h, w = field.shape
            size = int(np.hypot(h, w))
            grid = np.stack(np.meshgrid(np.arange(size) - size / 2, np.arange(size) - size / 2), -1)
            place = np.array([w, h]) / 2 + grid[..., :1] * aside - grid[..., 1:] * ij
            take = lambda m, how: cv2.remap(m.astype(np.float32), place[..., 0].astype(np.float32), place[..., 1].astype(np.float32), how, borderValue=0)
            field = take(field, cv2.INTER_LINEAR)
            sky = take((self.regions.label[view] == form_views.SKY).astype(np.float32), cv2.INTER_NEAREST) > .5
            sky |= take(np.ones((h, w), np.float32), cv2.INTER_NEAREST) < .5
            where = lambda x, y: np.array([w, h]) / 2 + (np.asarray(x) - size / 2)[..., None] * aside - (np.asarray(y) - size / 2)[..., None] * ij + .5
            solid = take(shot.solid.astype(np.float32), cv2.INTER_LINEAR)
            rows = size
        else:
            upright = abs(ij[1]) > .5
            field = field if upright else field.T
            sky = self.regions.label[view] == form_views.SKY
            sky = sky if upright else sky.T
            solid = shot.alpha if upright else shot.alpha.T
            where = (lambda x, y: np.stack([np.asarray(x), np.broadcast_to(y, np.shape(x)) + .5], -1)) if upright else (
                lambda x, y: np.stack([np.broadcast_to(y, np.shape(x)) + .5, np.asarray(x)], -1))
            rows = len(field)
        steps = np.arange(rows, dtype=float)
        straight = abs(ij).max() >= .9999
        if whole and about is not None:
            side = cam.right * aside[0] - cam.up * aside[1]
            zero, one = (shot.flat(where(np.full(1, x), steps[:1]))[0] @ np.stack([cam.right, cam.up]) @ side for x in (0., 1.))
            field = run_at(field, int(np.clip((about @ side - zero) / (one - zero), 0, field.shape[1] - 1)))
        first, last = crossings(field)
        ends = [shot.flat(where(e - (0 if straight else .5), steps)) for e in (first, last)]
        plane = np.stack([cam.right, cam.up], 1)
        world = [e @ plane.T for e in ends]
        across = cam.right * aside[0] - cam.up * aside[1]
        k = int(np.abs(across).argmax())
        across = across * np.sign(across[k])
        height, sides = world[0] @ axis, [w @ across for w in world]
        if strict:
            n = field.shape[1]
            for side, e, way in ((sides[0], first, -1), (sides[1], last, 1)):
                x = np.where(np.isfinite(e), e, 0)
                beside = np.clip((x + way * 2.2).astype(int), 0, n - 1)
                free = np.isfinite(e) & sky[np.arange(rows), beside]
                free &= ~borrowed(free, x, solid, way)
                side[~free] = np.nan
        known = [s[np.isfinite(s)] for s in sides]
        lo, hi = sides if not len(known[0]) or not len(known[1]) or known[0].mean() <= known[1].mean() else sides[::-1]
        order = np.argsort(height)
        good = np.isfinite(height[order])
        return height[order][good], lo[order][good], hi[order][good], across

    def sections(self, row, part):
        axis = np.array(axis_of(row.get("axis")))
        axes = frame(axis)
        cut = None
        if isinstance(row["stations"], dict):
            rows, cut = self.stations_seen(part, row, axis, axes)
        else:
            rows = np.array([[*r, *(2., 0., r[3], r[4])[len(r) - 5:]] for r in row["stations"]], float)
            if (np.diff(rows[:, 0]) <= 0).any():
                raise ShapeError("stations", "the heights do not rise", "stations from low to high along the axis")
            if len(rows) > 2:
                fine = np.unique(np.concatenate([rows[:, 0], np.linspace(rows[0, 0], rows[-1, 0], 80)]))
                rows = np.column_stack((fine, PchipInterpolator(rows[:, 0], rows[:, 1:], axis=0)(fine)))
        if (rows[:, [3, 4, 7, 8]] <= 0).any():
            raise ShapeError("stations", "a cross section has no width", "half sizes above 0")
        if row.get("round"):
            rows = domed(rows, row["round"], cut)
        count = 96
        if "outline" in row:
            ring = max(self.area(row["outline"], part, axes).to_polygons(), key=lambda p: abs(manifold().CrossSection([p]).area()))
            ring = evenly(np.asarray(ring), count)
            box = ring.min(0), ring.max(0)
            ring = (ring - (box[0] + box[1]) / 2) / ((box[1] - box[0]) / 2)
            shapes = [ring * r[3:5] for r in rows]
        else:
            shapes = [superoval(*r[3:7], count, *r[7:9]) for r in rows]
        rings = [np.column_stack((s + r[1:3], np.full(count, r[0]))) @ axes.T for s, r in zip(shapes, rows)]
        body = loft(rings, "sections")
        if cut is not None:
            for piece in cut:
                body = done(body ^ piece)
        return body

    def stations_seen(self, part, row, axis, axes):
        """Cross sections from the sides of the part in several views, and the outlines that cut its ends."""
        want = row["stations"]
        views = list(dict.fromkeys(want["views"]))
        found = []
        for v in views:
            heights, lo, hi, across = self.sides_seen(part, v, axis, strict=True)
            both = np.isfinite(lo) | np.isfinite(hi)
            if both.sum() < 4:
                self.notes.append((part, f"its sides do not stand free in {v}"))
                continue
            found.append((v, heights, lo, hi, float(np.arctan2(across @ axes[:, 1], across @ axes[:, 0]))))
        if len(found) < 1:
            raise ShapeError("stations.views", f"no view shows free sides of {part}", 'name pixels of it in "seen", or give the stations as numbers')
        spans = [self.span_seen(part, v, axis) for v, *_ in found]
        low, high = min(s[0] for s in spans), max(s[1] for s in spans)
        if "reach" in row:
            low, high = row["reach"]
        else:
            for name, shot in self.regions.shots.items():       # views from the ends may know better, the others agree
                if abs(shot.cam.back @ axis) < .05 and shot.whole and name not in views:
                    s = self.span_seen(part, name, axis)
                    if s is not None and abs(shot.cam.back @ axis) < .05:
                        low, high = min(low, s[0]), max(high, s[1])
        count = int(want.get("count", 60))
        at = np.linspace(low, high, max(count, 4))
        step = (high - low) / (len(at) - 1)
        seen = np.zeros(len(at), int)
        rims = self.rims_seen(part, axis, axes) if "reach" not in row else {}
        edges, cuts = [], []
        for v, heights, lo, hi, turn in found:
            pair = []
            for side, values in ((-1, lo), (1, hi)):
                good = np.isfinite(values)
                good &= ~end_cut(heights, values, good, side)
                sigma = max(1., .45 * step * self.shot(v).cam.scale)
                soft = local_mean(values, good, sigma)
                known, there = np.interp(at, heights, np.where(good, soft, 0)), near_good(at, heights, good)
                for end, size in rims.items():          # an end that no side view shows takes its size from the view onto it
                    k = 0 if end < 0 else len(at) - 1
                    if not there[max(0, k - len(at) // 12):k + len(at) // 12 + 1].any():
                        known[k], there[k] = size(turn, side), True
                seen += there
                pair += [filled(at, known, there), there]
            edges.append((turn, *pair))
            cuts.append(v)
        rows = self.ovals(part, at, edges, seen, float(want.get("squareness", 2.)))
        pad = .02 * (high - low)
        rows[0, 0], rows[-1, 0] = low, high
        ends = [self.end_pieces(part, v, axis, low - pad, high + pad) for v in cuts if self.shot(v).whole]
        return rows, [e for e in ends if e is not None]

    def ovals(self, part, at, edges, seen, square):
        """The oval at each station that reaches as far as every view shows it. Its corners and its egg shape change slowly along the part."""
        turns = np.array([e[0] for e in edges])
        near, far = np.array([e[1] for e in edges]).T, np.array([e[3] for e in edges]).T          # station, view
        trust = np.where(np.concatenate([[e[4] for e in edges], [e[2] for e in edges]]).T, 1., .5)      # a side that no view shows is only a guess
        mid, half = (near + far) / 2, np.maximum((far - near) / 2, .05)
        base = np.stack([np.cos(turns), np.sin(turns)], 1)
        if np.linalg.matrix_rank(base, tol=.05) < 2:
            self.notes.append((part, "the unmeasured width of each cross section uses its visible width; add a side view at another angle"))
            own = half.mean(1)
            return np.column_stack((at, mid.mean(1)[:, None] * base[0], own, own, np.full(len(at), square), np.zeros(len(at)), own, own))
        x, y = np.abs(base).argmax(0)
        centre = np.linalg.lstsq(base[[x, y]], mid[:, [x, y]].T, rcond=None)[0].T
        rows = np.column_stack((at, centre, half[:, x], half[:, y], np.full(len(at), square), np.zeros(len(at)), half[:, x], half[:, y]))
        sure = seen >= len(edges) + 2                   # else too few sides are seen to know the shape between them
        if len(edges) < 3 or not sure.any():
            return rows
        ways = np.concatenate([turns, turns + np.pi])

        def reach(p, form):                             # p: middle x, y and mean half sizes; form: squareness, turn and the two egg shares
            n, turn, e, g = form
            return p[0] * np.cos(ways) + p[1] * np.sin(ways) + reach_of(p[2] * (1 + e), p[3] * (1 + g), n, turn, ways, p[2] * (1 - e), p[3] * (1 - g))
        forms = np.tile([square, 0., 0., 0.], (len(at), 1))
        for i in np.flatnonzero(sure):
            size, goal = half[i].mean(), np.concatenate([far[i], -near[i]])
            pull = lambda f: [.01 * (f[0] - square), .03 * f[1], .02 * f[2], .02 * f[3]]
            got = least_squares(lambda p: np.concatenate([(reach(p[:4], p[4:]) - goal) * trust[i] / size, pull(p[4:])]), [*rows[i, 1:5], square, 0, 0, 0],
                                bounds=([-np.inf, -np.inf, .02 * size, .02 * size, 1.6, -.5, -.6, -.6], [np.inf, np.inf, 9 * size, 9 * size, 12, .5, .6, .6])).x
            forms[i] = got[4:]
        for k in range(4):
            line = np.interp(at, at[sure], forms[sure, k])
            forms[:, k] = ndimage.gaussian_filter1d(ndimage.median_filter(line, 5, mode="nearest"), 2, mode="nearest") if len(at) > 8 else line
        for i in range(len(at)):
            goal = np.concatenate([far[i], -near[i]])
            p = least_squares(lambda p: (reach(p, forms[i]) - goal) * trust[i], rows[i, 1:5], bounds=([-np.inf, -np.inf, .01, .01], np.inf)).x
            n, turn, e, g = forms[i]
            rows[i, 1:] = [*p[:2], p[2] * (1 + e), p[3] * (1 + g), n, turn, p[2] * (1 - e), p[3] * (1 - g)]
        return rows

    def rims_seen(self, part, axis, axes):
        """{-1 or 1: how far the outline of that end reaches in a direction} from the views onto the ends."""
        out = {}
        for shot in self.regions.shots.values():
            if shot.whole and abs(shot.cam.back @ axis) > .99:
                found = [p for a, p in form_views.contours(self.regions.field(part, shot.name)) if a > 0]
                if found:
                    p = np.concatenate([shot.cam.on_plane(q, np.zeros(3), axis) for q in found]) @ axes[:, :2]
                    out[int(np.sign(shot.cam.back @ axis))] = lambda turn, side, p=p: side * (side * p @ (np.cos(turn), np.sin(turn))).max()
        return out

    def span_seen(self, part, view, axis):
        """Lowest and highest place of the part along an axis in one view."""
        shot = self.shot(view)
        found = form_views.contours(self.regions.field(part, view))
        if not found:
            return None
        uv = np.concatenate([shot.flat(p) for a, p in found])
        t = uv @ np.array([shot.cam.right @ axis, shot.cam.up @ axis])
        return float(t.min()), float(t.max())

    def end_pieces(self, part, view, axis, low, high):
        """What the outline in one view leaves of the two ends of a long part, as a body to keep. Between the ends it takes nothing."""
        mf = manifold()
        shot = self.shot(view)
        heights, lo, hi, _ = self.sides_seen(part, view, axis, strict=True)
        up = np.array([shot.cam.right @ axis, shot.cam.up @ axis])
        ends = []
        for side, values in ((-1, lo), (1, hi)):
            good = np.isfinite(values)
            cut = end_cut(heights, values, good, side)
            for where in (heights < heights.mean(), heights > heights.mean()):
                if (cut & where).any():
                    ends.append((heights[cut & where].min(), heights[cut & where].max()))
        field = self.open_field(part, view)
        seen = section([shot.flat(p) for _, p in form_views.contours(field)])
        aside = np.array([-up[1], up[0]])
        far = 4 * (high - low) + 1e3
        # Free everywhere except in the end zones, where only the outline may stay.
        zones = []
        t = np.concatenate([shot.flat(p) for _, p in form_views.contours(self.regions.field(part, view))]) @ up
        floor, top = t.min(), t.max()
        reach = [floor + max(.4 / shot.cam.scale, max((b for a, b in ends if a < heights.mean()), default=floor) - floor),
                 top - max(.4 / shot.cam.scale, top - min((a for a, b in ends if b > heights.mean()), default=top))]
        hidden = self.hidden_ends(part, view, up, floor, top)
        for low_, high_, skip in ((floor - far, reach[0], hidden[0]), (reach[1], top + far, hidden[1])):
            if not skip:
                zones.append(np.array([up * low_ - aside * far, up * high_ - aside * far, up * high_ + aside * far, up * low_ + aside * far]))
        if not zones:
            return None
        everywhere = section([np.array([(-far, -far), (far, -far), (far, far), (-far, far)])])
        area = everywhere - mf.CrossSection.batch_boolean([section([z]) if polygon_area(z) > 0 else section([z[::-1]]) for z in zones], mf.OpType.Add) + seen
        axes = np.stack([shot.cam.right, shot.cam.up, shot.cam.back], 1)
        return set_out(area.extrude(2 * far).translate((0, 0, -far)), axes)

    def open_field(self, part, view):
        """Where the part can be in a view: where it shows or where another part may hide it."""
        hidden = cv2.dilate((self.regions.mask(part, view) == 127).astype("u1"), np.ones((3, 3), "u1")).astype(np.float32)
        return np.maximum(self.regions.field(part, view), hidden)

    def hidden_ends(self, part, view, up, floor, top):
        """Does another part cover the low or the high end of this one in the view?"""
        mask = self.regions.mask(part, view)
        own = mask == 255
        shot = self.shot(view)
        ys, xs = np.nonzero(own)
        t = shot.flat(np.stack([xs + .5, ys + .5], 1)) @ up
        out = []
        for end, way in ((floor, -1), (top, 1)):
            rim = np.abs(t - end) < 1.6 / shot.cam.scale
            step = shot.paper(shot.flat(np.stack([xs[rim] + .5, ys[rim] + .5], 1)) + up * way * 2.5 / shot.cam.scale).astype(int)
            h, w = own.shape
            step = np.clip(step, 0, [w - 1, h - 1])
            out.append(bool(rim.any()) and (mask[step[:, 1], step[:, 0]] == 127).mean() > .5)
        return out

    def box(self, row, part):
        mf = manifold()
        w, d, h = row["size"]
        ends = [min(r, .499 * min(w, d)) for r in both_ends(row.get("round", 0), .998 * h)]
        if any(ends):
            corners = []
            for z, r in zip((-1, 1), ends):
                turns = 4 * math.ceil(math.pi / math.acos(1 - min(.02 / r, .1)) / 4) if r else 0       # chords within 0.02 mm of the arc
                ball = mf.Manifold.sphere(r, min(max(turns, 24), 128)).trim_by_plane((0, 0, z), 0) if r else mf.Manifold.cube((1e-4,) * 3, True)
                corners += [ball.translate((x * (w / 2 - r), y * (d / 2 - r), z * (h / 2 - r))) for x in (-1, 1) for y in (-1, 1)]
            body = mf.Manifold.batch_hull(corners)
            body = body.scale(tuple(s / (b - a) for s, a, b in zip((w, d, h), body.bounding_box()[:3], body.bounding_box()[3:])))
        else:
            body = mf.Manifold.cube((w, d, h), True)
        return set_out(body.rotate((0, 0, row.get("turn", 0))), frame(axis_of(row.get("axis"))), row["at"])

    def tube(self, row, part):
        path, radius = row["path"], row.get("radius")
        across = None
        if isinstance(path, dict) and "edges_px" in path:
            shot = self.shot(path["view"])
            edges = self.onto_outline(np.asarray(path["edges_px"], float), shot)
            a, b = (shot.cam.on_plane(edges[:, k], path["plane"], shot.cam.back) for k in (0, 1))
            line, across = (a + b) / 2, (a - b) / 2
            radius = np.linalg.norm(across, axis=1)
            if radius.min() <= 0:
                raise ShapeError("path.edges_px", "two edge points across from each other are the same", "two points that lie apart")
        elif radius is None:
            raise ShapeError("radius", "a tube needs it", "one radius, one for each point of the path, or path.edges_px")
        elif isinstance(path, dict):
            shot = self.shot(path["view"])
            if "points_px" in path:
                px = np.asarray(path["points_px"], float)
            else:
                px, wide = middle_line(self.regions.field(part, path["view"]))
                if px is None:
                    raise ShapeError("path.view", f"{part} does not show in {shot.name}", f'name pixels of it: "seen": {{"{shot.name}": [[x, y]]}}')
            line = shot.cam.on_plane(px, path["plane"], shot.cam.back)
        else:
            line = np.asarray(path, float)
        if isinstance(radius, dict):
            shot = self.shot(radius["view"])
            field = self.regions.field(part, radius["view"])
            deep = ndimage.distance_transform_edt(field > .5)
            xy = shot.cam.project(line)[0].astype(int)
            h, w = deep.shape
            reach = 4
            radii = np.array([deep[max(0, y - reach):min(h, y + reach + 1), max(0, x - reach):min(w, x + reach + 1)].max(initial=0) for x, y in xy]) / shot.cam.scale
            radii = ndimage.median_filter(radii, 3, mode="nearest")
            if radii.max() <= 0:
                raise ShapeError("radius.view", f"the path does not run through {part} in {shot.name}", "a path along its middle")
            radii = np.maximum(radii, .25 * np.median(radii))
        else:
            radii = np.broadcast_to(np.asarray(radius, float), len(line)) if np.isscalar(radius) or len(radius) == len(line) else None
            if radii is None:
                raise ShapeError("radius", f"{len(radius)} radii for {len(line)} points", "one radius or one for each point of the path")
        flat = row.get("flat")
        if flat is not None and not np.isscalar(flat) and len(flat) != len(line):
            raise ShapeError("flat", f"{len(flat)} half sizes for {len(line)} points", "one half size or one for each point of the path")
        fine, t = smooth_path(line)
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        along = lambda v: PchipInterpolator(way / way[-1], v)(t) if len(line) > 2 else np.interp(t, way / way[-1], v)
        r = along(radii)
        flat = None if flat is None else along(np.broadcast_to(np.asarray(flat, float), len(line)))
        square = row.get("squareness", 2.)
        if across is not None:
            # The way across is led along like the path, so that a mouth may stand at any slant.
            across = np.stack([along(c) for c in across.T], 1)
            across /= np.linalg.norm(across, axis=1)[:, None]
        body = pipe(fine, r, flat, square, across)
        if row.get("wall"):
            if row["wall"] >= r.min():
                raise ShapeError("wall", f"{row['wall']} mm leaves no opening in a radius of {r.min():.2f} mm", f"below {r.min():.2f}")
            long = fine.copy()
            long[0] += (fine[0] - fine[1]) / np.linalg.norm(fine[0] - fine[1]) * .5
            long[-1] += (fine[-1] - fine[-2]) / np.linalg.norm(fine[-1] - fine[-2]) * .5
            self.insides.append(pipe(long, r - row["wall"], None if flat is None else flat - row["wall"], square, across))
        return body

    def onto_outline(self, points, shot, most=3.):
        """Pixels read by eye beside the outline of the object, laid onto it."""
        lines = [form_views.dense(p) for _, p in form_views.contours(self.regions.field(None, shot.name))]
        if not lines:
            return points
        line, flat = np.concatenate(lines), points.reshape(-1, 2)
        far, k = cKDTree(line).query(flat)
        return np.where(far[:, None] <= most, line[k], flat).reshape(points.shape)

    def thread(self, row, part):
        """A core with a ridge that winds around it. As a cut it makes the matching nut. `crest` and `root` are the flat widths
        on top of the ridge and between two ridges."""
        r, pitch, deep = row["radius"], row["pitch"], row["depth"]
        low, high = row["span"]
        starts, sign = row.get("starts", 1), -1 if row.get("left") else 1
        crest, root = row.get("crest", .125 * pitch) / pitch, row.get("root", 0) / pitch
        if crest + root >= .98:
            raise ShapeError("root" if "root" in row else "crest", "no room is left for the flanks", "crest and root together below the pitch")
        n = max(48, around(r) // 2, 6 * starts)           # many steep starts are a knurl
        z = np.linspace(low, high, int(np.clip((high - low) / pitch * (16 * starts if starts < 9 else 10), 8, 1600)) + 1)
        angle = 2 * np.pi * np.arange(n) / n
        phase = (z[:, None] / (pitch * starts) - sign * angle / (2 * np.pi) + row.get("phase", 0) / 360) * starts
        off = np.abs((phase + .5) % 1 - .5)
        share = np.clip((.5 - root / 2 - off) / (.5 - root / 2 - crest / 2), 0, 1)
        run = np.clip(np.minimum(z - low, high - z)[:, None] / (.6 * deep), 0, 1)
        rad = r - deep + deep * np.minimum(share, run)
        rings = np.stack([rad * np.cos(angle), rad * np.sin(angle), np.broadcast_to(z[:, None], rad.shape)], -1)
        return set_out(loft(rings, "thread"), frame(axis_of(row.get("axis"))), row.get("at", (0, 0, 0)))

    def carved(self, row, part):
        """The space inside the part's outlines in many views, softened, with measured cuts from an evidence file."""
        config = json.loads((self.folder / row["evidence"]).read_text()) if row.get("evidence") else {}
        chosen = row.get("views") or [n for n, s in self.regions.shots.items() if s.whole]
        views = {}
        for name, shot in self.regions.shots.items():
            view = carved_evidence.View(name, shot.cam, None, "views")
            if name in chosen:
                view.mask = self.regions.mask(part, name)
                if not (view.mask == 255).any():
                    continue
                sky = view.mask == 0
                d = ndimage.distance_transform_edt(sky) - ndimage.distance_transform_edt(~sky)
                view.distance = (d - .5 * np.sign(d)).astype(np.float32)
            views[name] = view
        masks = [v for v in views.values() if v.mask is not None]
        if len(masks) < 2:
            raise ShapeError("views", f"{part} shows in fewer than two views", "more views, or pixels in seen")
        low, high = self.box_seen(part, masks)
        step = row.get("step", float((high - low).max() / 170))
        smooth = row.get("smooth", .85 * step)
        masks.append(Box(low, high))
        low, high = low - 4 * max(step, smooth), high + 4 * max(step, smooth)
        shape = tuple(np.ceil((high - low) / step).astype(int) + 1)
        if np.prod(shape) > 36_000_000:
            raise ShapeError("step", f"{step} mm needs a grid of {np.prod(shape) / 1e6:.0f} million points", "a larger step")
        corners = np.array([[a, b, c] for a in (low[0], high[0]) for b in (low[1], high[1]) for c in (low[2], high[2])])
        marks = carved_evidence.marks(config, views, self.regions.doc.get("lighting"))
        charts = tuple(carved_evidence.chart(r, marks, views, corners, step) for r in config.get("charts", ()))
        contacts = tuple(carved_evidence.contacts(config, views))
        try:
            field, _ = carved.volume(low, shape, step, masks, charts, contacts, smooth, .5)
            points, _, triangles, *_ = carved_mesh.extract(field, low, step)
        except ValueError as e:
            raise ShapeError("step", str(e), "a smaller step or more smoothing") from e
        return solid(points, triangles, "carved part")

    def box_seen(self, part, masks):
        seen = [[], [], []]
        for v in masks:
            shot = self.regions.shots[v.name]
            for k, axis in enumerate(np.eye(3)):
                if abs(shot.cam.back @ axis) < .02 and (s := self.span_seen(part, v.name, axis)):
                    seen[k].append(s)
        low, high = np.full(3, -np.inf), np.full(3, np.inf)
        for k, spans in enumerate(seen):
            if spans:
                a, b = np.transpose(spans)
                low[k], high[k] = a.max(), b.min()
                if high[k] <= low[k]:                  # the views show different pieces of it
                    low[k], high[k] = a.min(), b.max()
        for k in np.flatnonzero(~np.isfinite(low)):
            spans = []                                 # the whole object bounds it where only slanted views show the part
            for shot in self.regions.shots.values():
                sides = np.stack((shot.cam.right, shot.cam.up), 1)[k]
                if shot.whole and np.abs(sides).max() > .999:
                    i = int(np.abs(sides).argmax())
                    used = np.flatnonzero(shot.solid.any(i)) + np.array([[0], [1]])
                    place = shot.flat(np.stack([used.ravel()[[0, -1]]] * 2, 1).astype(float))[:, i] * np.sign(sides[i])
                    spans.append((place.min(), place.max()))
            if not spans:
                raise ShapeError("views", f"the size of {part} is open in one direction", "a straight view more, such as top or left")
            low[k], high[k] = np.min(spans, 0)[0], np.max(spans, 0)[1]
            self.notes.append((part, f"no straight view shows how far it reaches along {'xyz'[k]}: slanted views alone bound it there"))
        return low, high

    def copy(self, row, part):
        if row["of"] not in self.rows:
            raise ShapeError("of", f"there is no part {row['of']!r}", ", ".join(self.rows))
        body = self.part(row["of"])
        if row.get("spin"):
            turn = row["spin"]
            axes, t = frame(axis_of(turn["around"])), math.radians(turn["degrees"])
            around_ = axes @ np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]]) @ axes.T
            at = np.asarray(turn.get("at", (0, 0, 0)), float)
            body = body.transform(np.column_stack((around_, at - around_ @ at)))
        return body.translate(tuple(row.get("move", (0, 0, 0))))

    def script(self, row, part):
        """The part from a script of its own. It is called with --out FILE.glb --sizes JSON and writes one closed solid there."""
        from workbench import closed
        from workbench.inside.assemble import arrays
        file = self.folder / row["file"]
        if not file.is_file():
            raise ShapeError("file", f"there is no {row['file']}", "a script below the form's folder")
        with tempfile.TemporaryDirectory(prefix="part-") as job:
            sizes = json.dumps(row.get("sizes", {}))
            if row.get("engine", "python") == "python":
                run = subprocess.run([self.python, str(file.resolve()), "--out", str(Path(job) / "part.glb"), "--sizes", sizes], capture_output=True, text=True,
                                     timeout=600, cwd=self.folder)
                if run.returncode:
                    raise ShapeError("file", f"{row['file']} stops: {(run.stderr or run.stdout).strip().splitlines()[-1:]}", "a script that writes --out")
            else:
                (Path(job) / "sizes.json").write_text(sizes)
                done = closed.run(row["engine"], file.resolve(), Path(job), None, threads=1)
                if not done["ok"]:
                    raise ShapeError("file", f"{row['file']} stops: {done['error']['what'] or done['error']['text'][-300:]}", "a script that writes part.glb in its folder")
            out = Path(job) / "part.glb"
            if not out.is_file():
                raise ShapeError("file", f"{row['file']} wrote no part.glb", "python scripts write --out, others part.glb in their folder")
            points, faces = arrays(out)
        keys, first, same = np.unique(np.round(points, 5), axis=0, return_index=True, return_inverse=True)
        faces = same.reshape(-1)[faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        return solid(points[first], faces, "script's mesh")

    def trimmed(self, body, views, part):
        """Cut to the part's outlines in some views. Where another part hides it nothing is cut."""
        names = [n for n, s in self.regions.shots.items() if s.whole] if views == "all" else views
        for name in names:
            mask = self.regions.mask(part, name)
            if not (mask == 255).any():
                if views == "all":
                    continue
                raise ShapeError("trim", f"{part} does not show in {name}", f'name pixels of it: "seen": {{"{name}": [[x, y]]}}')
            shot = self.shot(name)
            area = section([shot.flat(p) for _, p in form_views.contours(self.open_field(part, name))])
            area = area.offset(.35 / shot.cam.scale, manifold().JoinType.Miter, 2., 0)          # no nibbling at what the pixels cannot show
            axes = np.stack([shot.cam.right, shot.cam.up, shot.cam.back], 1)
            low, high = np.reshape(body.bounding_box(), (2, 3))
            far = 2 * np.linalg.norm(high - low) + 2 * np.abs([low, high]).max()
            body = (body ^ set_out(area.extrude(2 * far).translate((0, 0, -far)), axes)).simplify(.005)
        return body


class Box:
    """The room a part takes in its own outlines. Where another part hides it in every picture nothing else ends it."""

    def __init__(self, low, high):
        self.low, self.high = low, high

    def measure(self, xyz, slack):
        return np.maximum(self.low - xyz, xyz - self.high).max(-1) - slack / 2


def reaching(label, shot, own, along, way, at):
    """How far the pixels of one mask reach towards `way` at each place `at` along a direction, both lying in the picture."""
    ys, xs = np.nonzero(label if own is None else label == own)
    uv = shot.flat(np.stack([xs + .5, ys + .5], 1))
    axes = np.stack([shot.cam.right, shot.cam.up], 1)
    t, far = uv @ (along @ axes), uv @ (way @ axes)
    step = 1 / shot.cam.scale
    bins = np.rint((t - at.min()) / step).astype(int)
    ok = (bins >= 0) & (bins <= int((at.max() - at.min()) / step) + 1)
    out = np.full(int((at.max() - at.min()) / step) + 2, -np.inf)
    np.maximum.at(out, bins[ok], far[ok])
    return out[np.clip(np.rint((at - at.min()) / step).astype(int), 0, len(out) - 1)]


def corner_line(at, values, pixel):
    """A measured curve as straight runs with its corners kept: (places, values)."""
    soft = ndimage.median_filter(values, 5, mode="nearest")
    line = np.column_stack((at, soft)) / pixel
    cuts = np.flatnonzero(np.abs(np.diff(line[:, 1])) > 4) + 1         # a step stays a step
    runs = [cv2.approxPolyDP(r.astype(np.float32)[:, None], .25, False)[:, 0].astype(float) if len(r) > 2 else r for r in np.split(line, cuts)]
    line = np.concatenate(runs) * pixel
    return line[:, 0], line[:, 1]


def polygon_area(p):
    return .5 * float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())


def crossings(lines):
    """First and last place in every row where a smooth mask passes .5, in pixels from the left border. Not a number in empty rows."""
    inside = lines > .5
    any_ = inside.any(1)
    n = lines.shape[1]
    rows = np.arange(len(lines))
    first, last = inside.argmax(1), n - 1 - inside[:, ::-1].argmax(1)
    before, after = np.maximum(first - 1, 0), np.minimum(last + 1, n - 1)
    v0, v1 = lines[rows, before], lines[rows, first]
    a = first - 1 + np.clip((.5 - v0) / np.maximum(v1 - v0, 1e-6), 0, 1)
    w1, w0 = lines[rows, after], lines[rows, last]
    b = last + np.clip((w0 - .5) / np.maximum(w0 - w1, 1e-6), 0, 1)
    return np.where(any_, a + .5, np.nan), np.where(any_, b + .5, np.nan)


def run_at(lines, column):
    """In every row only the piece of the mask that covers one column."""
    gap = lines <= .5
    n = lines.shape[1]
    at = np.arange(n)
    left = np.where(gap[:, :column + 1], at[:column + 1], -1).max(1)
    right = np.where(gap[:, column:], at[column:], n).min(1)
    return np.where((at >= left[:, None]) & (at <= right[:, None]) & (left < column)[:, None], lines, 0)


def borrowed(free, edge, solid, way):
    """Rows whose border only goes on from the border of a neighbour above and below, without a step: the border is the neighbour's."""
    first, last = crossings(solid)
    whole = np.where(np.isfinite(first), last if way > 0 else first, np.nan)
    out = np.zeros(len(free), bool)
    labels, n = ndimage.label(free)
    for at in ndimage.find_objects(labels):
        a, b = at[0].start, at[0].stop - 1
        if a < 4 or b > len(free) - 5 or not np.isfinite(whole[[a - 3, b + 3]]).all():
            continue
        if abs(whole[a - 3] - edge[a + 1]) < 1.6 and abs(whole[b + 3] - edge[b - 1]) < 1.6 and np.abs(edge[a:b + 1] - np.linspace(edge[a], edge[b], b - a + 1)).max() < 1.6:
            out[a:b + 1] = True
    return out


def end_cut(heights, values, good, side):
    """Rows next to an end whose border runs across the part rather than along it: there the end is cut, the side is not narrower."""
    out = np.zeros(len(values), bool)
    idx = np.flatnonzero(good)
    if len(idx) < 8:
        return out
    step = np.median(np.diff(heights))
    slope = np.gradient(ndimage.gaussian_filter1d(values[idx], 1.2, mode="nearest"), heights[idx])
    # Narrowing towards an end at more than about 50 degrees from the axis.
    limit = 1.2
    for ids, way in ((range(len(idx)), 1), (range(len(idx) - 1, -1, -1), -1)):
        steep = 0
        last = None
        for n, i in enumerate(ids):
            if side * way * slope[i] < -limit or side * way * slope[i] > limit:
                last, steep = n, steep + 1
            elif n - (last if last is not None else 0) > 3:
                break
            if n + 1 < len(idx) and abs(idx[ids[n + 1]] - idx[i]) > 3:      # the side is hidden from here on
                break
        if last is not None and steep >= 2:
            pick = [idx[ids[n]] for n in range(last + 2 if last + 2 <= len(idx) else len(idx))]
            out[pick] = True
    if out.sum() * step > .4 * np.ptp(heights):         # a cone is no cut end
        out[:] = False
    return out


def local_mean(values, good, sigma):
    v, w = np.where(good, values, 0), good.astype(float)
    at = np.arange(len(v), dtype=float)
    # A straight line through the neighbours, so that a slope is not flattened at the ends.
    m0, m1, m2 = (ndimage.gaussian_filter1d(w * at ** k, sigma, mode="constant") for k in range(3))
    s0, s1 = (ndimage.gaussian_filter1d(v * at ** k, sigma, mode="constant") for k in range(2))
    det = m0 * m2 - m1 ** 2
    ok = det > 1e-6 * np.maximum(m0, 1e-9) ** 2
    slope = np.where(ok, (m0 * s1 - m1 * s0) / np.where(ok, det, 1), 0)
    return np.where(m0 > 1e-6, (s0 - slope * m1) / np.maximum(m0, 1e-6) + slope * at, 0)


def near_good(at, heights, good):
    """Stations with a measured row on both sides close by."""
    idx = np.clip(np.searchsorted(heights, at), 1, len(heights) - 1)
    return good[idx] & good[idx - 1]


def domed(rows, r, cut):
    """Rounded rims at both ends of a body from sections."""
    low, high = rows[0, 0], rows[-1, 0]
    r = min(r, .45 * (high - low), .9 * rows[:, [3, 4, 7, 8]].min())
    a = np.linspace(0, np.pi / 2, 6)
    at = np.unique(np.concatenate([low + r * (1 - np.sin(a)), high - r * (1 - np.sin(a)), rows[(rows[:, 0] > low + r) & (rows[:, 0] < high - r), 0]]))
    out = np.column_stack((at, PchipInterpolator(rows[:, 0], rows[:, 1:], axis=0)(at)))
    deep = np.minimum(at - low, high - at)
    less = np.where(deep < r, r - np.sqrt(np.maximum(r ** 2 - (r - deep) ** 2, 0)), 0)
    out[:, [3, 4, 7, 8]] -= less[:, None]
    return out


def evenly(ring, count):
    """A closed outline with `count` points, starting on its right."""
    p = ring if polygon_area(ring) > 0 else ring[::-1]
    p = np.roll(p, -int(p[:, 0].argmax()), axis=0)
    q = np.concatenate([p, p[:1]])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    t = np.linspace(0, way[-1], count, endpoint=False)
    return np.stack([np.interp(t, way, q[:, k]) for k in range(2)], 1)


def pipe(path, radius, flat=None, square=2., across=None):
    """A closed round body along a path, without twist. `flat` are its half sizes at right angles to the plane of the path.
    `across` gives the direction of `radius` at each point where the sections do not stand at right angles to the path."""
    p = np.asarray(path, float)
    along = np.gradient(p, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-12)[:, None]
    bend = np.cross(p[1:] - p[:-1], np.roll(p[1:] - p[:-1], -1, 0))[:-1].sum(0) if len(p) > 2 else np.zeros(3)
    x = bend / np.linalg.norm(bend) if np.linalg.norm(bend) > 1e-9 else frame(along[0])[:, 0]
    n = around(float(max(np.max(radius), 0 if flat is None else np.max(flat))))
    u, v = superoval(1, 1, square, 0, n).T[:, :, None]
    rings = []
    for at, way, r, wide in zip(p, along, radius, radius if flat is None else flat):
        x = x - way * (x @ way)
        x /= np.linalg.norm(x)
        up = np.cross(way, x)
        if across is not None:
            up = across[len(rings)]
            x = np.cross(up, way)
            x /= np.linalg.norm(x)
        rings.append(at + wide * u * x + r * v * up)
    return lofted(np.array(rings), p, along)


def lofted(rings, path, along):
    """One body along the path. Where it bends tighter than it is thick, or meets itself as in an 8, it is joined from
    pieces that do not: a skin that crosses itself has no inside. The pieces overlap by one section, as touching ones may stay apart."""
    ring = rings - path[:, None]
    face = np.cross(ring, np.roll(ring, -1, 1)).sum(1)                   # a mouth may stand aslant to the path
    along = face / np.linalg.norm(face, axis=1)[:, None] * np.sign((face * along).sum(1))[:, None]
    ahead = np.einsum("ikc,ic->ik", rings[1:] - path[:-1, None], along[:-1]).min(1) <= 0
    behind = np.einsum("ikc,ic->ik", rings[:-1] - path[1:, None], along[1:]).max(1) >= 0
    tight = ahead | behind
    reach = np.linalg.norm(ring, axis=2).max(1)
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    both = reach[:, None] + reach
    near = (np.linalg.norm(path[:, None] - path, axis=2) < both) & (np.abs(way[:, None] - way) > math.pi / 2 * both)
    if not tight.any() and not near.any():
        return loft(rings, "tube")
    bodies, start = [], 0
    for j in range(1, len(rings)):
        if tight[j - 1]:
            if j - 1 > start:
                bodies.append(loft(rings[start:j], "tube"))
            bodies.append(done(manifold().Manifold.hull_points(rings[max(j - 2, 0):j + 2].reshape(-1, 3))))
            start = j
        elif near[start:j, j].any():
            bodies.append(loft(rings[start:j], "tube"))
            start = max(j - 2, start + 1) if j - 2 > start and not tight[j - 2] else j - 1
    if start < len(rings) - 1:
        bodies.append(loft(rings[start:], "tube"))
    return union(bodies)


def middle_line(field, count=24):
    """Points along the middle of a long patch, from one end to the other, with its half width in pixels."""
    from skimage.morphology import skeletonize
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    own = field > .5
    if not own.any():
        return None, None
    labels, n = ndimage.label(own)
    own = labels == np.bincount(labels[own]).argmax() if n > 1 else own
    deep = ndimage.distance_transform_edt(own)
    yx = np.argwhere(skeletonize(own))
    if len(yx) < 4:
        return None, None
    index = -np.ones(own.shape, int)
    index[tuple(yx.T)] = np.arange(len(yx))
    rows, cols, cost = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = yx + (dy, dx)
        ok = (q >= 0).all(1) & (q < own.shape).all(1)
        there = np.where(ok, index[np.clip(q[:, 0], 0, own.shape[0] - 1), np.clip(q[:, 1], 0, own.shape[1] - 1)], -1)
        rows += np.flatnonzero(there >= 0).tolist()
        cols += there[there >= 0].tolist()
        cost += [math.hypot(dy, dx)] * int((there >= 0).sum())
    graph = sparse.coo_matrix((cost, (rows, cols)), shape=(len(yx),) * 2).tocsr()
    far = dijkstra(graph, directed=False, indices=0)
    a = int(np.where(np.isfinite(far), far, -1).argmax())
    far, back = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
    b = int(np.where(np.isfinite(far), far, -1).argmax())
    line = [b]
    while line[-1] != a:
        line.append(int(back[line[-1]]))
    xy = yx[line][:, ::-1] + .5
    soft = ndimage.gaussian_filter1d(xy, max(1., len(xy) / 60), axis=0, mode="nearest")
    # The middle line stops short of both ends by the half width there: go on straight to the rim.
    ends = []
    for tip, inner in ((soft[0], soft[min(len(soft) - 1, 8)]), (soft[-1], soft[max(0, len(soft) - 9)])):
        way = (tip - inner) / max(np.linalg.norm(tip - inner), 1e-9)
        at = tip.copy()
        while 0 <= at[0] < own.shape[1] and 0 <= at[1] < own.shape[0] and own[int(at[1]), int(at[0])]:
            at = at + way * .5
        ends.append(at)
    soft = np.concatenate([ends[:1], soft, ends[1:]])
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(soft, axis=0), axis=1))])
    t = np.linspace(0, way[-1], count)
    out = np.stack([np.interp(t, way, soft[:, k]) for k in range(2)], 1)
    return out, deep[np.clip(out[:, 1].astype(int), 0, own.shape[0] - 1), np.clip(out[:, 0].astype(int), 0, own.shape[1] - 1)]


def widened(body, gap):
    """The body with its skin moved out by a small gap."""
    fine = body.simplify(max(.005, gap / 20))
    m = fine.to_mesh64()
    p, f = m.vert_properties[:, :3].copy(), m.tri_verts.astype(int)
    keys, same = np.unique(np.round(p, 6), axis=0, return_inverse=True)
    same = same.reshape(-1)
    way = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    unit = way / np.maximum(np.linalg.norm(way, axis=1), 1e-15)[:, None]
    angle = np.empty((len(f), 3))
    for k in range(3):
        a, b = p[f[:, (k + 1) % 3]] - p[f[:, k]], p[f[:, (k + 2) % 3]] - p[f[:, k]]
        angle[:, k] = np.arccos(np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-15), -1, 1))
    total = np.zeros((len(keys), 3))
    for k in range(3):
        np.add.at(total, same[f[:, k]], unit * angle[:, k:k + 1])
    total /= np.maximum(np.linalg.norm(total, axis=1), 1e-12)[:, None]
    least = np.ones(len(keys))
    for k in range(3):
        np.minimum.at(least, same[f[:, k]], (total[same[f[:, k]]] * unit).sum(1))
    move = total / np.clip(least, .5, 1)[:, None] * gap
    try:
        out = solid(p + move[same], f, "clearance")
        return out + body
    except ShapeError:
        return body


def copies(body, row):
    """Mirrored and repeated bodies of one shape."""
    mir, rep = row.get("mirror"), row.get("repeat")
    if mir:
        k = "xyz".index(mir["across"])
        normal, shift = np.eye(3)[k], 2 * mir.get("at", 0) * np.eye(3)[k]
        other = body.mirror(tuple(normal)).translate(tuple(shift))
        body = other if mir.get("only") else done(body + other)
    if rep:
        bodies = [body]
        for i in range(1, rep["count"]):
            if "step" in rep:
                bodies.append(body.translate(tuple(i * np.asarray(rep["step"], float))))
            else:
                sweep = rep.get("sweep", 360)
                share = i / rep["count"] if abs(sweep) >= 360 else i / (rep["count"] - 1)
                axes, t = frame(axis_of(rep["around"])), math.radians(sweep * share)
                turn = axes @ np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]]) @ axes.T
                at = np.asarray(rep.get("at", (0, 0, 0)), float)
                bodies.append(body.transform(np.column_stack((turn, at - turn @ at))))
        body = union(bodies)
    return body


def folds(points, faces, least=.01):
    """Area in mm² and middle of each place where the skin lies folded back on itself, largest first."""
    _, same = np.unique(np.round(points, 4), axis=0, return_inverse=True)
    f = same.reshape(-1)[faces]
    way = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    area = np.linalg.norm(way, axis=1) / 2
    way /= np.maximum(2 * area, 1e-12)[:, None]
    ends, owner = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), np.tile(np.arange(len(f)), 3)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    ends, owner = ends[order], owner[order]
    k = np.flatnonzero((ends[1:] == ends[:-1]).all(1))
    a, b = owner[k], owner[k + 1]
    size = np.minimum(area[a], area[b])
    bad = np.flatnonzero(((way[a] * way[b]).sum(1) < -.9999) & (size > least))
    return sorted(((float(size[i]), points[faces[a[i]]].mean(0)) for i in bad), key=lambda r: -r[0])


def mesh_of(body, simplify=0., nudge=.004):
    """(points, faces, normals of the face corners) of a solid, thinned where that moves no surface by more than `simplify` mm. Where the skin touches itself, or
    a triangle has no area, single points move inwards by a few thousandths of a mm, so that every edge has two faces in the file too."""
    def mesh(fine):
        m = (body.simplify(fine) if fine else body).to_mesh64(*((0,) if body.num_prop() >= 3 else ()))
        return m, np.array(m.vert_properties[:, :3], float), np.asarray(m.tri_verts, int)
    m, points, faces = mesh(simplify)
    for fine in (simplify / 4, 0.) if simplify else ():        # thinning may fold a flat face with many small borders
        if not folds(points, faces):
            break
        m, points, faces = mesh(fine)
    normals = np.asarray(m.vert_properties, float)[faces][..., 3:6] if m.vert_properties.shape[1] >= 6 else None
    source, target = np.asarray(m.merge_from_vert, int), np.asarray(m.merge_to_vert, int)
    if len(source):                                     # the solid's own points once each
        same = np.arange(len(points))
        same[source] = target
        faces = same[faces]
        used, back = np.unique(faces, return_inverse=True)
        points, faces = points[used], back.reshape(-1, 3)
    for step in range(12):
        points = (points / 1000).astype(np.float32).astype(float) * 1000        # as a GLB keeps them
        _, group, count = np.unique(np.round(points, 4), axis=0, return_inverse=True, return_counts=True)
        move = count[group.reshape(-1)] > 1
        a, b, c = (points[faces[:, k]] for k in range(3))
        way = np.cross(b - a, c - a)
        flat = np.linalg.norm(way, axis=1) < 1e-7
        if flat.any():                                  # the middle point of a triangle that is only a line
            sides = np.stack([np.linalg.norm(p - q, axis=1) for p, q in ((b, c), (c, a), (a, b))], 1)[flat]
            move[faces[flat, sides.argmax(1)]] = True
        if not move.any():
            break
        normal = np.zeros_like(points)
        for k in range(3):
            np.add.at(normal, faces[:, k], way)
        far = np.linalg.norm(normal, axis=1, keepdims=True)
        spread = np.random.default_rng(step).normal(size=(move.sum(), 3))
        points[move] -= nudge * (np.where(far > 1e-12, normal / np.maximum(far, 1e-12), 0)[move] + .3 * spread)
    return points, faces, normals
