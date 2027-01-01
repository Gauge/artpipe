"""The camera of a picture from marks you read off it, and picture points put back into space through that camera.

    python sight.py zoom PICTURE LEFT,TOP,RIGHT,BOTTOM --out PIECE.png [--times 4]   an enlarged piece with a ruler in pixels of the whole
    python sight.py solve MARKS.json --out FOLDER                                   views.json, solved.json and marks.png
    python sight.py lift VIEWS.json --plane X,Y,Z NX,NY,NZ PX,PY PX,PY ...          points on a plane (a point of it, its normal)
    python sight.py lift VIEWS.json --model MODEL.glb [--part NAME] PX,PY ...       points on the surface of a model
    python sight.py trace VIEWS.json --plane X,Y,Z NX,NY,NZ PX,PY PX,PY ... [--closed] --out LOOK.png      the edge past these places, as an outline
                                                                    in mm. =PX,PY runs straight to that very place where the edge is covered
    python sight.py trace VIEWS.json LINES.json --out OUTLINES.json                 many at once, and OUTLINES.png to look at
    python sight.py profile VIEWS.json --axis X,Y,Z X,Y,Z [--step 3] [--oval .7]     how thick a turned or oval bar is along its axis
    python sight.py join VIEWS1.json VIEWS2.json ... --out VIEWS.json              combine solved cameras
    python sight.py meet VIEWS.json PX,PY PX,PY ...                                locate a shared mark (use - to skip a view)

Millimetres, Z up, the front looks towards -Y, +X is the object's own left. MARKS.json, with only what you have:
{"picture": "p.png", "lens": "free", "axis": [512, 900], "hint": {"yaw": 30, "pitch": 10}, "hold": {"yaw": 0},
 "rings":  {"rim": {"axis": [0, 0, 1], "at": [0, 0, null], "radius": 40, "seen": [[x, y], ...]}},     five or more places on it
 "points": {"tip": {"at": [0, 0, 120], "seen": [x, y]}},
 "pairs":  {"eyes": {"left": [x, y], "right": [x, y]}},          the same place on both sides of the plane x = 0
 "copies": {"foot": {"at": [null, null, 0], "seen": {"++": [x, y], "-+": [x, y], "--": [x, y]}}},      one place of alike legs or
                                                                 corners; the signs of x and y say which one, 0,0 is their middle
 "sizes":  {"spread": {"between": ["foot++", "foot-+"], "along": "x", "mm": 400}},       a known distance between two points, copies
                                                                 or sides of a pair ("eyes.left"); rings have their radius
                                                                 (0 with `along`: they lie level along that axis)
 "lines":  {"z": [[[x, y], [x, y]], ...]}}                       edges that run along x, y or z
LINES.json: {"grip": {"plane": [[0, 0, 0], [0, -1, 0]], "past": ["241,301", "172,352", "=280,316"], "closed": true}}
For a thick plate give its middle plane, "half" its thickness and "round", how far its rim is rounded, and "hole": true for an opening:
the outline then comes from the rim that the picture really shows, near or far.
null is a number the program shall find; `sure` speaks of the camera alone and `said` tells the result in plain words. At least one length
must be known: a radius, a size or two points. `lens` is "free",
"long" (no perspective) or the opening of the longer side in degrees. A ring with "snap": "line" or "edge" is moved onto the line or edge within 4 pixels of
your places. `axis` is the middle of the uncropped picture, in
pixels of this one: give it for a cropped picture. `hint` starts the search near a direction, `hold`
fixes yaw, pitch or roll: a thing alike all round has no yaw of its own. Yaw 0 sees the front, 90 the object's own left;
pitch 90 is from above, below 0 from underneath. `profile` gives half the width from the outline against the ground: `edges` tells
whether both edges of the bar show, one, or none, `beside_axis` how far its middle lies off your axis. `--oval` is thickness front
to back over width for a bar that is not round.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")        # on a full machine large pages cost more than the work itself

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

from depth_map import eight_bit
from workbench.output_paths import empty_folder, unused

WAYS = {"x": (1., 0., 0.), "y": (0., 1., 0.), "z": (0., 0., 1.)}
SHARP = 1.5             # pixels: no mark is read better than this
WIDE = 1.7              # longer side over focal length: 81 degrees at most


def named_views(entries):
    """Give each entry an unambiguous label for view selection and reporting."""
    named = {}
    for entry in entries:
        name = entry.get("name") or Path(entry["image"]).stem
        if not isinstance(name, str) or not name.strip():
            raise ValueError("each view needs a nonempty name")
        if name in named:
            raise ValueError(f"duplicate view name {name!r}; give each picture a different name")
        named[name] = {**entry, "name": name}
    return named


def to_glb(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1) / 1000


def from_glb(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * 1000


def intersect_rays(starts, directions, min_angle=8.):
    """Find the least-squares point nearest the given lines with unit directions."""
    projector = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    lhs = projector.sum(0)
    if np.linalg.eigvalsh(lhs)[0] < len(starts) * np.sin(np.radians(min_angle / 2)) ** 2:
        raise ValueError("witness rays are nearly parallel and do not meet at a useful angle")
    return np.linalg.solve(lhs, np.einsum("nij,nj->i", projector, starts))


def canvas_size(value, name):
    if type(value) in (int, float):
        value = (value, value)
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(
            type(v) not in (int, float) or not np.isfinite(v) or v < 1 or int(v) != v for v in value):
        raise ValueError(f'{name} needs positive whole pixel dimensions [width, height]')
    return tuple(map(int, value))


def picture_canvas(view, actual):
    """Return the calibration canvas, delivered canvas, crop origin and resize ratio."""
    name = view.get("name") or view.get("image", "view")
    actual = canvas_size(actual, name) if actual is not None else None
    changed = "crop" in view or "resize" in view
    original = view.get("size")
    if original is None:
        if changed:
            raise ValueError(f'{name}: add "size": [width, height] for the original camera canvas before crop or resize')
        if actual is None:
            raise ValueError(f'{name}: add "size": [width, height] for the original camera canvas')
        original = view["size"] = list(actual)
        print(f'{name}: legacy camera size read from the picture. Record "size": {original}.', file=sys.stderr)
    original = canvas_size(original, name)
    offset, cropped = (0, 0), original
    if "crop" in view:
        crop = view["crop"]
        if not isinstance(crop, (tuple, list)) or len(crop) != 4 or any(type(v) is not int for v in crop):
            raise ValueError(f'{name}: use "crop": [left, top, right, bottom] in original pixels')
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= original[0] and 0 <= y0 < y1 <= original[1]):
            raise ValueError(f'{name}: "crop" must be inside the original camera canvas')
        offset, cropped = (x0, y0), (x1 - x0, y1 - y0)
    expected = canvas_size(view["resize"], f'{name}: "resize"') if "resize" in view else cropped
    if actual is not None and actual != expected:
        raise ValueError(f'{name}: camera canvas is {expected[0]} x {expected[1]}, picture is {actual[0]} x {actual[1]}. '
                         f'For a proportional resize add "resize": {list(actual)}. '
                         'For a crop add "crop": [left, top, right, bottom] in original pixels.')
    axis = int(cropped[1] > cropped[0])
    ratio = expected[axis] / cropped[axis]
    if abs(expected[1 - axis] - cropped[1 - axis] * ratio) > .5 + 1e-9:
        raise ValueError(f'{name}: "resize" must preserve the crop aspect ratio')
    return original, expected, offset, ratio


class Sight:
    """A camera. `pixel` shows the point `at`, `scale` is pixels per mm there, `distance` from the eye to it, None for a long lens."""

    def __init__(self, yaw, pitch, roll, scale, at, pixel, distance=None, size=None):
        a, e, r = np.radians([yaw, pitch, roll])
        self.yaw, self.pitch, self.roll, self.scale, self.distance, self.size = float(yaw), float(pitch), float(roll), float(scale), distance, size
        self.at, self.pixel = np.asarray(at, float), np.asarray(pixel, float)
        self.back = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
        right = np.array([np.cos(a), np.sin(a), 0.])
        up = np.cross(self.back, right)
        self.right, self.up = np.cos(r) * right + np.sin(r) * up, np.cos(r) * up - np.sin(r) * right

    @classmethod
    def read(cls, view, size=None):
        """From one entry of a views.json, with `at` or with the `centre` of photograph.py."""
        original, size, offset, ratio = picture_canvas(view, size)
        scale = view["scale"] / 1000
        far = None
        if "at" in view:
            far = view.get("distance")
            at, pixel = from_glb(view["at"]), view["pixel"]
        else:
            x, y = view["centre"]
            at = (0, 0, 0)
            pixel = (original[0] / 2 - x * view["scale"], original[1] / 2 + y * view["scale"])
        return cls(view["yaw"], view["pitch"], view.get("roll", 0), scale * ratio, at,
                   (np.asarray(pixel, float) - offset) * ratio, far * 1000 if far else None, size)

    def told(self):
        out = {"yaw": self.yaw, "pitch": self.pitch, "roll": self.roll, "scale": self.scale * 1000, "at": to_glb(self.at).tolist(), "pixel": self.pixel.tolist()}
        if self.size is not None:
            out["size"] = list(self.size)
        return {**out, "distance": self.distance / 1000} if self.distance else out

    def project(self, points):
        """(pixels, depth). Depth is smaller where it is nearer and runs evenly over a flat face in the picture."""
        p = np.asarray(points, float) - self.at
        back = p @ self.back
        near = np.ones_like(back) if not self.distance else self.distance / np.maximum(self.distance - back, 1e-3 * self.distance)
        k = self.scale * near
        return np.stack([self.pixel[0] + k * (p @ self.right), self.pixel[1] - k * (p @ self.up)], -1), -back if not self.distance else -near

    def rays(self, pixels):
        """(a point, a direction away from the eye) for each pixel."""
        q = (np.asarray(pixels, float) - self.pixel) / self.scale
        start = self.at + q[..., :1] * self.right - q[..., 1:] * self.up
        way = np.broadcast_to(-self.back, start.shape) if not self.distance else start - (self.at + self.back * self.distance)
        return start, way / np.linalg.norm(way, axis=-1, keepdims=True)

    def towards(self, points):
        """The way from each point to the eye."""
        p = np.asarray(points, float)
        way = np.broadcast_to(self.back, p.shape) if not self.distance else self.at + self.back * self.distance - p
        return way / np.linalg.norm(way, axis=-1, keepdims=True)

    def on_plane(self, pixels, point, normal):
        start, way = self.rays(pixels)
        n = np.asarray(normal, float)
        slope = way @ n
        return start + way * (((np.asarray(point, float) - start) @ n) / np.where(np.abs(slope) < 1e-9, np.nan, slope))[..., None]

    def on_surface(self, pixels, outside, reach, steps=400):
        """First place where `outside(points)` turns from positive to negative along each ray, within `reach` mm of `at`. Not a
        number where the ray meets nothing. Write any surface you know as such a function."""
        start, way = self.rays(np.atleast_2d(np.asarray(pixels, float)))
        t = np.linspace(-reach, reach, steps)
        value = np.stack([outside(start + way * s) for s in t])
        hit = (value[:-1] > 0) & (value[1:] <= 0)
        first = hit.argmax(0)
        low, high = t[first], t[np.minimum(first + 1, steps - 1)]
        for _ in range(40):
            middle = (low + high) / 2
            out = outside(start + way * middle[:, None]) > 0
            low, high = np.where(out, middle, low), np.where(out, high, middle)
        return np.where(hit.any(0)[:, None], start + way * high[:, None], np.nan)

    def on_faces(self, pixels, points, faces):
        """First place where each ray meets a triangle."""
        start, way = self.rays(np.atleast_2d(np.asarray(pixels, float)))
        eye = self.at + self.back * self.distance if self.distance else None
        a, b, c = (np.asarray(points, float)[np.asarray(faces)[:, i]] for i in range(3))
        out = np.full(start.shape, np.nan)
        for i, (o, d) in enumerate(zip(start, way)):
            p = np.cross(d, c - a)
            det = ((b - a) * p).sum(1)
            safe = np.where(np.abs(det) < 1e-12, np.nan, det)
            s = o - a
            u, q = (s * p).sum(1) / safe, np.cross(s, b - a)
            v, t = (q @ d) / safe, ((c - a) * q).sum(1) / safe
            ok = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            if eye is not None:
                ok &= t > (eye - o) @ d
            if ok.any():
                out[i] = o + d * t[ok].min()
        return out


def oval(seen):
    """(middle, how far it spreads as a 2 x 2 matrix) of the ellipse through places that may cover only a piece of it."""
    middle = seen.mean(0)
    size = np.abs(seen - middle).max()
    x, y = ((seen - middle) / size).T
    a, b, c, d, e, f = np.linalg.svd(np.column_stack((x * x, x * y, y * y, x, y, np.ones_like(x))))[2][-1]
    form = np.array([[a, b / 2], [b / 2, c]])
    if np.linalg.det(form) <= 0:                                        # no ellipse: take the places as they lie
        return middle, 2 * np.cov((seen - middle).T)
    centre = np.linalg.solve(form, (-d / 2, -e / 2))
    return middle + size * centre, np.linalg.inv(form / (centre @ form @ centre - f)) * size ** 2


class Marks:
    """The marks as numbers to be found and errors in pixels."""

    def __init__(self, row, size):
        unknown = set(row) - {"picture", "lens", "axis", "hint", "hold", "roll", "rings", "points", "pairs", "copies", "sizes", "lines", "note"}
        if unknown:
            raise ValueError(f"MARKS.json knows no {', '.join(sorted(unknown))}")
        self.row, self.size, self.long = row, size, float(max(size))
        self.axis = np.asarray(row.get("axis") or (size[0] / 2, size[1] / 2), float)
        self.names, self.first, self.known = [], [], []
        lens = row.get("lens", "free")
        self.lens = None if lens == "free" else 0. if lens == "long" else 2 * np.tan(np.radians(float(lens)) / 2)
        self.rings, self.points, self.least = [], [], []
        span = []                       # (pixels, mm) of what is known, for the first scale
        for name, r in (row.get("rings") or {}).items():
            seen = np.asarray(r["seen"], float)
            if len(seen) < 5:
                raise ValueError(f"ring {name} needs five places or more, not {len(seen)}")
            if r.get("radius"):
                span.append((np.ptp(seen, axis=0).max() / 2, r["radius"]))
        fixed = [(p["seen"], p["at"]) for p in (row.get("points") or {}).values() if None not in p["at"]]
        if len(fixed) > 1:
            a, b = (np.asarray(v, float) for v in zip(*fixed))
            span.append((np.linalg.norm(np.ptp(a, axis=0)), np.linalg.norm(np.ptp(b, axis=0))))
        copies = {f"{name}{signs}": (name, signs, seen) for name, c in (row.get("copies") or {}).items() for signs, seen in c["seen"].items()}
        if wrong := [k for k, (_, signs, _) in copies.items() if len(signs) != 2 or set(signs) - {"+", "-"}]:
            raise ValueError(f"copies are named by the signs of x and y, such as +-, not {', '.join(wrong)}")
        places = {**{k: p["seen"] for k, p in (row.get("points") or {}).items()}, **{k: c[2] for k, c in copies.items()},
                  **{f"{k}.{side}": p[side] for k, p in (row.get("pairs") or {}).items() for side in ("left", "right")}}
        for name, z in (row.get("sizes") or {}).items():
            if lost := [k for k in z["between"] if k not in places]:
                raise ValueError(f"size {name} names {', '.join(lost)}, which is no point, no copy (foot+-) and no side of a pair (eyes.left)")
            if z["mm"]:                 # 0 says that two places lie at the same height or side by side: that tells no length
                span.append((np.linalg.norm(np.subtract(*(places[k] for k in z["between"]))), z["mm"]))
        told = [(np.mean(m["seen"] if n == "rings" else list(m["seen"].values()), 0), m["at"]) for n in ("rings", "copies") for m in (row.get(n) or {}).values()]
        told += [(np.asarray(p["seen"], float), p["at"]) for p in (row.get("points") or {}).values()]
        known = [[(px, at[i]) for px, at in told if at[i] is not None] for i in range(3)]
        gaps = [(np.linalg.norm(a - b), abs(u - v)) for some in known for k, (a, u) in enumerate(some) for b, v in some[:k] if u != v]
        if gaps and max(g[1] for g in gaps) > 3 * max([m for _, m in span] or [0]):        # known heights of different marks tell a length too
            span = [max(gaps, key=lambda g: g[1])]
        span = [s for s in span if s[1] > .3 * max(m for _, m in span)]                     # a short one is too rough to start from
        if not span:
            raise ValueError("No length is known: give one radius, one size, or `at` of two points")
        self.scale = float(np.median([p / max(m, 1e-9) for p, m in span]))
        every = [np.asarray(r["seen"], float).mean(0) for r in (row.get("rings") or {}).values()] + [np.asarray(p, float) for p in places.values()]
        self.middle = np.mean(every, 0)
        high = lambda y: (self.middle[1] - y) / self.scale
        for name, r in (row.get("rings") or {}).items():
            seen = np.asarray(r["seen"], float)
            at = [self.number(f"{name}.{w}", v, 0. if w != "z" else high(seen[:, 1].mean())) for w, v in zip("xyz", r["at"])]
            n = np.asarray(WAYS.get(r["axis"], r["axis"]) if isinstance(r["axis"], str) else r["axis"], float)
            self.rings.append((name, n / np.linalg.norm(n), at, self.number(f"{name}.radius", r.get("radius"), np.ptp(seen, axis=0).max() / 2 / self.scale, 0.), seen, *oval(seen)))
        for name, p in (row.get("points") or {}).items():
            self.points.append((name, [self.number(f"{name}.{w}", v, 0. if w != "z" else high(p["seen"][1])) for w, v in zip("xyz", p["at"])], np.asarray(p["seen"], float), (1, 1, 1), f"points.{name}"))
        for name, c in (row.get("copies") or {}).items():
            seen = {k: np.asarray(v, float) for k, v in c["seen"].items()}
            wide = max((np.linalg.norm(a - b) for a in seen.values() for b in seen.values()), default=0) / 3 / self.scale
            at = [self.number(f"{name}.{w}", v, wide if w != "z" else high(np.mean([q[1] for q in seen.values()])), 0. if w != "z" else -np.inf) for w, v in zip("xyz", c["at"])]
            self.points += [(name, at, q, tuple(1 if g == "+" else -1 for g in signs) + (1,), f"copies.{name}{signs}") for signs, q in seen.items()]
        for name, p in (row.get("pairs") or {}).items():
            left, right = np.asarray(p["left"], float), np.asarray(p["right"], float)
            at = [self.number(f"{name}.x", None, np.linalg.norm(left - right) / 2 / self.scale, 0.), self.number(f"{name}.y", None, 0.), self.number(f"{name}.z", None, high((left + right)[1] / 2))]
            self.points += [(name, at, left, (1, 1, 1), f"pairs.{name}.left"), (name, at, right, (-1, 1, 1), f"pairs.{name}.right")]
        at_of = {label.partition(".")[2]: (at, side) for _, at, _, side, label in self.points}
        self.sizes = [(name, *(at_of[k] for k in z["between"]), "xyz".index(z["along"]) if z.get("along") else None, float(z["mm"])) for name, z in (row.get("sizes") or {}).items()]
        self.lines = [(np.asarray(WAYS[w]), np.asarray(two, float)) for w, some in (row.get("lines") or {}).items() for two in some]
        self.roll = 0. if row.get("roll") == "free" else .5          # pixels of error a degree of roll costs

    def unanchored_axes(self):
        """Axes without a known span from point coordinates, ring centres or ring diameters."""
        known = [p["at"] for p in (self.row.get("points") or {}).values()]
        known.extend(r["at"] for r in (self.row.get("rings") or {}).values())
        for c in (self.row.get("copies") or {}).values():
            known.extend([None if v is None else float(g + "1") * v for v, g in zip(c["at"], signs + "+")] for signs in c["seen"])
        rings = self.row.get("rings") or {}
        spans = np.zeros(3, dtype=bool)
        for name, normal, *_ in self.rings:
            if rings[name].get("radius"):
                spans |= np.abs(normal) < 1 - 1e-8
        for name, z in (self.row.get("sizes") or {}).items():
            spans |= np.array([w == z["along"] for w in "xyz"]) if z.get("along") else np.zeros(3, bool)
        for i in range(3):
            axis = [p[i] for p in known if p[i] is not None]
            spans[i] |= bool(axis and max(axis) - min(axis) > 1e-8)
        return [name for name, spanned in zip("xyz", spans) if not spanned]

    def number(self, name, value, start, least=-np.inf):
        """A known number, or the place of an unknown one in the list of what is sought."""
        if value is not None:
            return float(value), None
        self.names.append(name)
        self.first.append(float(start))
        self.least.append(least)
        return None, 6 + (self.lens is None) + len(self.names) - 1

    def camera(self, v):
        """The object's zero point lies at v[4:6] from the axis, `scale` holds at its depth."""
        lens = v[6] if self.lens is None else self.lens
        scale, distance = np.exp(v[3]), None
        far = self.long / lens / scale if lens > 1e-3 else None
        flat = Sight(v[0], v[1], v[2], scale, (0, 0, 0), self.axis)
        at = -flat.right * v[4] / scale + flat.up * v[5] / scale
        return Sight(v[0], v[1], v[2], scale, at, self.axis, far or distance, self.size)

    def errors(self, v, rough=False, *, by_mark=False):
        """Pixels each mark is off. `rough` compares rings by middle and spread alone, which leads home from far away."""
        cam, get, out = self.camera(v), lambda n: v[n[1]] if n[0] is None else n[0], [[self.roll * v[2]]]
        marks = {}
        for name, normal, at, radius, seen, middle, spread in self.rings:
            centre, r = np.array([get(n) for n in at]), get(radius)
            if rough:
                f = np.cross(normal, (1, 0, 0) if abs(normal[0]) < .9 else (0, 1, 0))
                f = f / np.linalg.norm(f) * r
                (c, a, b), size = cam.project(np.stack([centre, centre + f, centre + np.cross(normal, f)]))[0], np.sqrt(np.trace(spread))
                now = np.outer(a - c, a - c) + np.outer(b - c, b - c)
                out.append(np.clip([*(c - middle), *((now - spread) / size)[[0, 0, 1], [0, 1, 1]]], -self.long, self.long))
                continue
            off = lambda px: np.linalg.norm(cam.on_plane(px, centre, normal) - centre, axis=-1) - r
            here, right, down = off(seen), off(seen + (.5, 0)), off(seen + (0, .5))
            slope = np.hypot(right - here, down - here) * 2             # mm for a pixel, so the error is one of pixels
            residual = np.clip(np.nan_to_num(here / np.maximum(slope, 1e-9), nan=self.long, posinf=self.long, neginf=-self.long), -self.long, self.long)
            if by_mark:
                marks[f"rings.{name}"] = np.abs(residual)
            out.append(residual / np.sqrt(len(seen) / 5))
        for name, at, seen, side, label in self.points:
            p = np.array([get(n) for n in at]) * side
            residual = np.clip(cam.project(p)[0] - seen, -self.long, self.long)
            if by_mark:
                marks[label] = [np.linalg.norm(residual)]
            out.append(residual)
        for name, *two, along, mm in self.sizes:
            gap = np.subtract(*(np.array([get(n) for n in at]) * side for at, side in two))
            residual = np.clip(((abs(gap[along]) if along is not None else np.linalg.norm(gap)) - mm) * cam.scale, -self.long, self.long)
            if by_mark:
                marks[f"sizes.{name}"] = [abs(residual)]
            out.append([residual])
        for i, (way, two) in enumerate(self.lines):
            start, _ = cam.rays(two.mean(0))
            here = cam.project(np.stack([start, start + way * self.long / cam.scale * .02]))[0]
            run = here[1] - here[0]
            size = np.linalg.norm(run)
            gap = two[1] - two[0]
            residual = (run[0] * gap[1] - run[1] * gap[0]) / size if size > 1e-6 else np.linalg.norm(gap)
            if by_mark:
                marks[f"lines.{i + 1}"] = [abs(residual)]
            out.append([residual])
        return {label: np.round(values, 2).tolist() for label, values in marks.items()} if by_mark else np.concatenate([np.atleast_1d(o) for o in out])


def snapped(row, image):
    """The marks with the places of rings that ask for it moved, by up to four pixels across the ring, onto the line or edge there."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    grey = gaussian_filter(np.asarray(eight_bit(image).convert("RGB"), float) @ (.3, .59, .11), .7)
    rings = {}
    for name, ring in (row.get("rings") or {}).items():
        kind, seen = ring.get("snap"), np.asarray(ring["seen"], float)
        if kind not in (None, "line", "edge"):
            raise ValueError(f"ring {name}: snap is line or edge, not {kind}")
        if kind:
            along = np.gradient(seen, axis=0)
            across = np.column_stack((-along[:, 1], along[:, 0])) / np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
            t = np.arange(-6, 6.01, .25)
            at = seen[:, None] + across[:, None] * t[:, None]
            value = map_coordinates(grey, [at[..., 1] - .5, at[..., 0] - .5], order=1, mode="nearest")
            change = np.abs(value[:, 10:-10] * 2 - value[:, 2:-18] - value[:, 18:-2]) if kind == "line" else np.abs(value[:, 14:-6] - value[:, 6:-14])
            middle = t[10:-10]
            best = (change - .5 * change.max(1, keepdims=True) * np.abs(middle) / 4).argmax(1)
            seen = seen + across * middle[best][:, None]
        rings[name] = {**{k: v for k, v in ring.items() if k != "snap"}, "seen": seen.tolist()}
    return {**row, "rings": rings} if rings else row


def solve(row, size):
    """(Sight, what was found and how sure it is)."""
    from scipy.optimize import least_squares

    m, hold = Marks(row, size), row.get("hold") or {}
    hint = {**(row.get("hint") or {}), **hold}
    yaws = [hint["yaw"]] if "yaw" in hint else range(-180, 180, 45)
    pitches = [hint["pitch"]] if "pitch" in hint else (-25, 15, 50)
    free, tries = m.lens is None, []
    low = np.array([-720, -90, -20, np.log(m.scale) - 4, -np.inf, -np.inf] + [0.] * free + m.least)
    far = 2 * m.long / m.scale          # nothing marked lies further from the zero point than twice the picture
    low[-len(m.names) or len(low):] = np.maximum(low[-len(m.names) or len(low):], -far)
    high = np.array([720, 90, 20, np.log(m.scale) + 4, np.inf, np.inf] + [WIDE] * free + [far] * len(m.names))
    for i, name in enumerate(("yaw", "pitch", "roll")):
        if name in hold:
            low[i], high[i] = hold[name] - 1e-5, hold[name] + 1e-5
    fit = lambda start, rough, most: least_squares(m.errors, np.clip(start, low + 2e-6, high - 2e-6), bounds=(low, high), x_scale="jac", loss="soft_l1", f_scale=3., max_nfev=most, args=(rough,))
    for yaw in yaws:
        for pitch in pitches:
            tries.append(fit([yaw, pitch, 0, np.log(m.scale), *(m.middle - m.axis)] + [.4] * free + m.first, True, 40))
    tries.sort(key=lambda t: t.cost)
    apart = []                          # the best of each direction, from there with every mark
    for t in tries:
        if all(abs((t.x[0] - o.x[0] + 180) % 360 - 180) > 8 or abs(t.x[1] - o.x[1]) > 8 for o in apart):
            apart.append(t)
    tries = [fit(fit(t.x, True, 100).x, False, 100) for t in apart[:6]]
    best = min(tries, key=lambda t: t.cost)
    error = m.errors(best.x)[1:]
    rough = float(np.sqrt(np.mean(np.minimum(error, 1e4) ** 2)))
    noise = max(SHARP, rough)
    left = len(best.fun) - len(best.x)
    span = np.linalg.pinv(best.jac / np.maximum(np.linalg.norm(best.jac, axis=0), 1e-12), rcond=1e-7)
    share = np.linalg.norm(best.jac, axis=0)
    wander = np.sqrt((span ** 2).sum(1)) / np.maximum(share, 1e-12) * noise
    _, values, turned = np.linalg.svd(best.jac / np.maximum(share, 1e-12), full_matrices=False)
    loose = (np.abs(turned[values < 1e-5 * values[0]]) > .02).any(0)
    loose |= share < np.array([.02] * 3 + [1e-6] * (3 + free) + [1e-3 * np.exp(best.x[3])] * len(m.names))         # pixels for a degree or a mm
    for i, name in enumerate(("yaw", "pitch", "roll")):
        if name in hold:
            loose[i], wander[i] = False, 0.
    names = ["yaw", "pitch", "roll", "scale", "right", "down"] + ["lens"] * free + m.names
    cam = m.camera(best.x)
    cam.yaw = (cam.yaw + 180) % 360 - 180
    near = lambda t: abs((t.x[0] - best.x[0] + 180) % 360 - 180) < 8 and abs(t.x[1] - best.x[1]) < 8
    others = []
    for t in tries:
        yaw = (t.x[0] + 180) % 360 - 180
        if not near(t) and t.cost < 2 * best.cost + SHARP ** 2 * len(error) / 4 and not any(abs((yaw - o["yaw"] + 180) % 360 - 180) < 8 and abs(t.x[1] - o["pitch"]) < 8 for o in others):
            others.append({"yaw": round(float(yaw), 1), "pitch": round(float(t.x[1]), 1)})
    lens = best.x[6] if free else m.lens
    found = {"yaw": round(cam.yaw, 2), "pitch": round(cam.pitch, 2), "roll": round(cam.roll, 2), "lens_degrees": round(float(np.degrees(2 * np.arctan(lens / 2))), 1) if lens > 1e-3 else "long",
             "marks_off_px": round(rough, 2), "worst_mark_px": round(float(np.abs(error).max()), 1), "more_marks_than_unknowns": left,
             "give_or_take": {"yaw": round(float(wander[0]), 1), "pitch": round(float(wander[1]), 1), **({"lens_degrees": round(float(np.degrees(wander[6]) / (1 + lens ** 2 / 4)), 1)} if free else {})},
             "found": {n: {"mm": round(float(best.x[i]), 2), "give_or_take": "not held" if loose[i] else round(float(wander[i]), 2)} for i, n in enumerate(names) if n in m.names},
             "not_held_by_the_marks": [n for i, n in enumerate(names) if loose[i] or left < 0], "also_possible": others,
             "held_angles": {name: float(hold[name]) for name in ("yaw", "pitch", "roll") if name in hold},
             "residuals_px": m.errors(best.x, by_mark=True), "unanchored_axes": m.unanchored_axes()}
    if left > 0 and not loose[:len(names) - len(m.names)].any():        # well-held places far apart along an axis span it too
        for axis in list(found["unanchored_axes"]):
            known = [(q["mm"], q["give_or_take"]) for n, q in found["found"].items() if n.endswith("." + axis) and q["give_or_take"] != "not held"]
            if len(known) > 1 and np.ptp([k for k, _ in known]) > 12 * max(g for _, g in known):
                found["unanchored_axes"].remove(axis)
    found["sure"] = bool(left > 0 and not loose[:len(names) - len(m.names)].any() and not others
                         and not found["unanchored_axes"] and max(wander[:2]) < 5 and rough < .01 * m.long)
    found["said"] = said(found, m)
    return cam, found, (m, best.x)


def said(found, m):
    """The result in plain words: the camera, what is left over, what is not held and which mark would help."""
    side = "left" if found["yaw"] >= 0 else "right"
    lens = found["lens_degrees"]
    lens = "a long lens without perspective" if lens == "long" else f"a lens of {lens}°"
    how = "found from the marks" if m.lens is None else "taken from you, not measured"
    out = [f"The camera stands {abs(found['yaw']):.0f}° to the object's {side} and {abs(found['pitch']):.0f}° {'above' if found['pitch'] >= 0 else 'below'} it, with {lens} ({how})."]
    off = {k: max(v) for k, v in found["residuals_px"].items()}
    worst = max(off, key=off.get)
    out.append(f"The marks are {found['marks_off_px']} px off on average; {worst} is worst with {off[worst]} px. {found['more_marks_than_unknowns']} more readings than unknowns.")
    take, why = found["give_or_take"], []
    loose = found["not_held_by_the_marks"]
    if found["more_marks_than_unknowns"] <= 0:
        why.append("there are no more readings than unknowns, so a wrong mark would not show: add marks")
    if loose:
        why.append(f"the marks do not hold {', '.join(loose)}: add a mark that lies deeper or higher, or fix the value")
    if found["unanchored_axes"]:
        why.append(f"no known length runs along {', '.join(found['unanchored_axes'])}: add one with `sizes`")
    if found["also_possible"]:
        why.append("other directions fit as well: " + "; ".join(f"yaw {o['yaw']}, pitch {o['pitch']}" for o in found["also_possible"]) + ". Say with `hint` which one is seen")
    if max(take["yaw"], take["pitch"]) >= 5:
        why.append(f"yaw may be {take['yaw']}° off and pitch {take['pitch']}°")
    if found["marks_off_px"] >= .01 * m.long:
        why.append(f"marks and camera do not agree: read {worst} again, or what it assumes is wrong")
    if take.get("lens_degrees", 0) > 4 and "lens" not in loose:
        out.append(f"The lens is weak: give or take {take['lens_degrees']}°. If another picture of the same source has a sure lens, give that one.")
    out.append("The camera is sure." if found["sure"] else "The camera is NOT sure, because " + "; and ".join(why or ["the marks are too few"]) + ".")
    return out


def ground_of(rgba, clear=None, near=None):
    """(true where the picture shows the ground, its colour or None). `clear` tells places that are ground for certain, `near` those
    where a model of the object shows ground close by."""
    share, colour = cover_of(rgba, clear, near)
    return share < .5, colour


def cover_of(rgba, clear=None, near=None):
    """(how much of each pixel the object covers, 0 to 1, the ground's colour or None). A pixel the outline cuts is a mixture: its
    edge lies where half of it is covered. Calling every touched pixel object makes each part most of a pixel too wide per side.
    Small places of the ground's colour are openings of the object only close to ground of its model, else they are its own white:
    `near` tells for each pixel how far that is, 1 being the farthest that counts."""
    rgba = np.asarray(rgba)
    if rgba.shape[-1] == 4 and (rgba[..., 3] < 128).mean() > .02:
        return rgba[..., 3] / 255., None
    from scipy import ndimage
    rgb, (h, w) = rgba[..., :3].astype(float), rgba.shape[:2]
    if clear is None:
        clear = np.ones((h, w), bool)
        rim = max(2, round(.02 * min(h, w)))
        clear[rim:-rim, rim:-rim] = False
    if clear.sum() < 200:
        raise ValueError("no ground is seen round the object: give the picture with transparency")
    colour = np.median(rgb[clear], axis=0)
    noise = np.percentile(np.abs(rgb[clear] - colour).max(1), (99, 90))
    noise = noise[0] if noise[0] <= 40 else noise[1]        # an object that reaches out of its model is no uneven ground
    if noise > 40:
        raise ValueError("the ground is not even: give the picture with transparency")
    ground = np.abs(rgb - colour).max(-1) < max(10., noise + 6)
    label, _ = ndimage.label(ground)
    size = np.bincount(label.reshape(-1))
    whole = size > .0002 * w * h
    if near is not None:                    # an opening is as even as the ground itself, a lamp in metal fades
        index = np.arange(len(size))
        away = ndimage.median(np.abs(rgb - colour).max(-1), label, index)
        whole |= (size > 8) & (away < max(3., .5 * noise)) & (ndimage.mean(near < 1, label, index) > .5)
    ground = whole[label] & ground
    if near is not None:                    # a gap two pixels wide is blurred through and through: only where the model has one too
        label, _ = ndimage.label(np.abs(rgb - colour).max(-1) < 45)
        gap = ndimage.mean(near < .4, label, np.arange(label.max() + 1)) > .5
        ground |= (gap & (np.bincount(label.reshape(-1)) <= .0002 * w * h))[label] & (label > 0)
    # The object's own colour close by tells how much of a pixel on the outline is object.
    far, inner = np.linalg.norm(rgb - colour, axis=-1), ndimage.binary_erosion(~ground, iterations=3)
    if not inner.any():
        return 1. - ground, colour
    full = ndimage.median_filter(far, 3)[tuple(ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True))]
    rim = ~inner & ndimage.binary_dilation(~ground, iterations=2)
    thin = ndimage.distance_transform_edt(~inner) > 5             # something thinner than the rim itself has no inside to compare with
    share = np.where(inner, 1., np.where(rim, np.clip(far / np.maximum(full, 2 * max(10., noise + 6)), 0, 1), 0.))
    return np.where(thin, 1. - ground, share), colour


def object_of(image, clear=None):
    """The picture as RGBA whose alpha is the object: its own alpha, else the object is taken from an even ground. `clear` tells
    places that are ground for certain, without it the rim of the picture is."""
    rgba = np.asarray(eight_bit(image).convert("RGBA")).copy()
    solid = rgba[..., 3] > 127
    if solid.any() and not solid.all():
        return rgba
    try:
        rgba[..., 3] = np.rint(255 * cover_of(rgba, clear)[0])
        solid = rgba[..., 3] > 127
        if solid.any() and not solid.all():
            return rgba
        why = "the picture shows no object apart from its ground"
    except ValueError as error:
        why = str(error).split(":")[0]
    raise ValueError(f"{why}: cut the object out (`./art route cutout`) and name its cutout.png, same size and place, as `image`")


def profile(cam, rgba, start, end, step=3., oval=1.):
    """How thick a bar is at places along its axis: the largest ring about the axis that stays inside the picture's outline, read
    on both sides by itself. It holds for a turned body seen from above as well. `oval` is thickness over width; the width of an
    oval bar runs along x."""
    from scipy.ndimage import map_coordinates
    solid = cover_of(rgba)[0]
    start, end = np.asarray(start, float), np.asarray(end, float)
    long = np.linalg.norm(end - start)
    axis, rows = (end - start) / long, []
    side = np.array([1., 0, 0]) if abs(axis[0]) < .9 else np.array([0., 1, 0])
    side -= axis * (axis @ side)
    side /= np.linalg.norm(side)
    turn = np.linspace(0, 2 * np.pi, 96, endpoint=False)[:, None]
    ring = np.cos(turn) * side + oval * np.sin(turn) * np.cross(axis, side)
    grow = np.arange(0, .7 * max(solid.shape) / cam.scale, max(.2 / cam.scale, .7 * max(solid.shape) / cam.scale / 3000))
    for t in np.arange(0, long + 1e-6, step):
        at = start + axis * t
        eye = cam.at + cam.back * cam.distance - at if cam.distance else cam.back
        across = np.cross(eye, axis)
        across *= np.sign(across[np.abs(across).argmax()])
        px = cam.project(at + grow[:, None, None] * ring)[0]
        inside = map_coordinates(solid, [px[..., 1] - .5, px[..., 0] - .5], order=1, mode="constant") >= .5
        edge = []
        for way in (ring @ across < 0, ring @ across > 0):
            out = np.flatnonzero(~inside[:, way].all(1))
            edge.append(grow[out[0]] if len(out) else np.nan)
        rows.append([round(float(t), 2), *edge])
    known = [np.nanmin(r[1:]) for r in rows if np.isfinite(r[1:]).any() and np.nanmin(r[1:]) > 0]       # past its end a bar is not 0 thick
    usual, out = np.median(known) if known else np.nan, []
    for t, *edge in rows:
        less, more = np.nanmin(edge) if np.isfinite(edge).any() else np.nan, np.nanmax(edge) if np.isfinite(edge).any() else np.nan
        both = more - less < .15 * less + 2 / cam.scale
        half = np.mean(edge) if both else less          # a part beside the bar hides one of its edges: the other one counts
        ok = bool(np.isfinite(half) and half > 0 and (both or less < 3 * usual))     # both sides alike: a wide part of the same bar
        out.append({"along": t, "half": round(float(half), 2) if ok else None, "edges": 2 if ok and both else 1 if ok else 0,
                    "beside_axis": round(float((edge[1] - edge[0]) / 2), 2) if ok and both else None})
    return out


def picture_of(image, cam, m, v):
    """The marks in yellow and where the camera puts them in blue."""
    from PIL import ImageDraw

    image = eight_bit(image).convert("RGB")
    draw, r = ImageDraw.Draw(image), max(3, round(max(image.size) / 250))
    get = lambda n: v[n[1]] if n[0] is None else n[0]
    dot = lambda p, c: draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], outline=c, width=max(1, r // 2))
    for _, n, at, radius, seen, *_ in m.rings:
        across = np.cross(n, (1, 0, 0) if abs(n[0]) < .9 else (0, 1, 0))
        across /= np.linalg.norm(across)
        t = np.linspace(0, 2 * np.pi, 121)[:, None]
        ring = np.array([get(k) for k in at]) + get(radius) * (np.cos(t) * across + np.sin(t) * np.cross(n, across))
        draw.line([tuple(p) for p in cam.project(ring)[0]], fill=(40, 140, 255), width=max(1, r // 2))
        for p in seen:
            dot(p, (255, 220, 0))
    for _, at, seen, side, _ in m.points:
        there = cam.project(np.array([get(k) for k in at]) * side)[0]
        draw.line([tuple(seen), tuple(there)], fill=(255, 60, 60), width=max(1, r // 2))
        dot(seen, (255, 220, 0))
        dot(there, (40, 140, 255))
    for way, two in m.lines:
        start, _ = cam.rays(two.mean(0))
        here = cam.project(np.stack([start, start + way * cam.size[0] / cam.scale * .02]))[0]
        run = (here[1] - here[0]) / max(np.linalg.norm(here[1] - here[0]), 1e-9) * np.linalg.norm(two[1] - two[0]) * .7
        draw.line([tuple(two.mean(0) - run), tuple(two.mean(0) + run)], fill=(40, 140, 255), width=max(1, r // 2))
        for p in two:
            dot(p, (255, 220, 0))
    return image


def zoom(picture, box, times, out):
    """A piece of the picture, larger and with the dark parts lifted, under lines every 20 pixels of the whole picture."""
    from PIL import Image, ImageDraw

    with Image.open(picture) as source:
        whole = eight_bit(source).convert("RGBA")
    flat = Image.new("RGB", whole.size, (128, 128, 128))
    flat.paste(whole, mask=whole.getchannel("A"))
    left, top, right, bottom = (int(v) for v in (max(0, box[0]), max(0, box[1]), min(whole.width, box[2]), min(whole.height, box[3])))
    piece = flat.crop((left, top, right, bottom)).resize((round((right - left) * times), round((bottom - top) * times)), Image.Resampling.BICUBIC)
    a = np.asarray(piece, float) / 255
    piece = Image.fromarray((255 * a ** min(1., .45 / max(.05, float(np.median(a)) ** .5))).astype("u1"))
    draw, step = ImageDraw.Draw(piece, "RGBA"), 20 if times >= 2 else 100
    for x in range(-(-left // step) * step, right, step):
        draw.line([((x - left) * times, 0), ((x - left) * times, piece.height)], fill=(255, 220, 0, 170 if x % 100 == 0 else 60))
        draw.text(((x - left) * times + 2, 1), str(x), fill=(255, 220, 0))
    for y in range(-(-top // step) * step, bottom, step):
        draw.line([(0, (y - top) * times), (piece.width, (y - top) * times)], fill=(0, 230, 255, 170 if y % 100 == 0 else 60))
        draw.text((1, (y - top) * times + 1), str(y), fill=(0, 230, 255))
    unused(out)
    piece.save(out)
    return {"ok": True, "file": str(out), "size": piece.size}


def trace(image, clicks, closed=False, bend=.35, reach=3., given=()):
    """The edge in a picture that runs past the clicked places, as a line of (x, y) with no more corners than it has: each place is moved
    onto the strongest edge within `reach` pixels, the way between two follows the edge, and the line leaves it by at most `bend` pixels. Places numbered in `given` stay where
    they are and the line runs straight to them, for an edge that is covered or too soft."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from skimage.graph import route_through_array

    a = np.asarray(image.convert("RGBA"), float)
    a = np.dstack([gaussian_filter(a[..., c], .7) for c in range(4)])
    rise = np.stack([np.gradient(a[..., c]) for c in range(4)], -1)             # (down or right, y, x, channel)
    strength = np.sqrt((rise ** 2).sum((0, -1)))
    h, w = strength.shape
    yy, xx = np.indices((h, w)) + .5
    places = []
    for k, (x, y) in enumerate(np.asarray(clicks, float)):
        if k in given:
            places.append((y - .5, x - .5))
            continue
        near = np.hypot(xx - x, yy - y)
        places.append(np.unravel_index((strength / (1 + (near / reach) ** 2) * (near <= reach)).argmax(), (h, w)))
    line, held, ends = [], [], places[1:] + places[:1] * closed
    for k, (p, q) in enumerate(zip(places, ends)):
        if (k + 1) % len(places) in given:
            n = max(2, round(float(np.hypot(p[0] - q[0], p[1] - q[1]))))
            line += [(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n) for i in range(n)]
            held += [i > 0 or k in given for i in range(n)]
            continue
        start, p = p, tuple(int(round(v)) for v in p)
        room = int(max(12, .3 * np.hypot(p[0] - q[0], p[1] - q[1])))
        y0, x0 = max(min(p[0], q[0]) - room, 0), max(min(p[1], q[1]) - room, 0)
        part = strength[y0:max(p[0], q[0]) + room + 1, x0:max(p[1], q[1]) + room + 1]
        usual = max(np.median([strength[p], strength[q]]), 1e-6)
        way, _ = route_through_array(1 / (.03 + np.minimum(part / usual, 1.5) ** 2), (p[0] - y0, p[1] - x0), (q[0] - y0, q[1] - x0), geometric=True)
        line += [start if k in given else (y0 + way[0][0], x0 + way[0][1])] + [(y0 + y, x0 + x) for y, x in way[1:-1]]
        held += [k in given and i == 0 for i in range(len(way) - 1)]
    if not closed:
        line.append(places[-1])
        held.append(len(places) - 1 in given)
    p = np.asarray(line, float) + .5
    wrap = "wrap" if closed else "nearest"
    soft = np.column_stack([gaussian_filter(p[:, k], 1.2, mode=wrap) for k in (0, 1)])
    along = np.roll(soft, -1, 0) - np.roll(soft, 1, 0) if closed else np.gradient(soft, axis=0)
    across = np.column_stack((-along[:, 1], along[:, 0])) / np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    t = np.arange(-1.5, 1.51, .125)
    at = soft[:, None] + across[:, None] * t[:, None]
    there = map_coordinates(strength, [at[..., 0] - .5, at[..., 1] - .5], order=1, mode="nearest") ** 2 * (1 - .3 * np.abs(t))
    off = (there * t).sum(1) / np.maximum(there.sum(1), 1e-9) if len(t) else 0
    p = np.where(np.array(held)[:, None], p, soft + across * gaussian_filter(off, 1., mode=wrap)[:, None])

    def simpler(p):
        if len(p) < 3:
            return p
        d = p[-1] - p[0]
        away = np.abs((p[:, 0] - p[0, 0]) * d[1] - (p[:, 1] - p[0, 1]) * d[0]) / np.linalg.norm(d) if np.any(d) else np.linalg.norm(p - p[0], axis=1)
        k = int(away.argmax())
        return p[[0, -1]] if away[k] < bend else np.vstack((simpler(p[:k + 1])[:-1], simpler(p[k:])))
    if closed:                              # begins at its sharpest place, so that no corner is made up
        turn = np.linalg.norm(np.roll(p, -4, 0) + np.roll(p, 4, 0) - 2 * p, axis=1)
        p = np.roll(p, -int(turn.argmax()), 0)
        p = simpler(np.vstack((p, p[:1])))[:-1]
    else:
        p = simpler(p)
    return p[:, ::-1]


def rim_outline(cam, line, plane, half, rounding, hole=False, held=()):
    """The widest outline of a plate of thickness 2 * `half` about `plane` whose closed outline in the picture is `line`. Where its narrow
    side shows, the picture ends at the far rim, elsewhere at the near one, and a rim rounded by `rounding` ends where it turns away.
    `rounding` is one number or [[picture x, mm], ...]. Points numbered in `held` lie on the plane itself."""
    point, normal = np.asarray(plane[0], float), np.asarray(plane[1], float) / np.linalg.norm(plane[1])
    line = np.asarray(line, float)
    r = np.interp(line[:, 0], *np.array(sorted(rounding), float).T) if np.ndim(rounding) else np.full(len(line), float(rounding))
    r = np.minimum(r, half)
    flat = cam.on_plane(line, point, normal)
    a = np.cross(normal, [0, 0, 1]) if abs(normal[2]) < .9 else np.array([1., 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    held = np.isin(np.arange(len(line)), list(held))
    out = flat
    for _ in range(3):
        q = np.column_stack((out @ a, out @ b))
        along = np.roll(q, -1, 0) - np.roll(q, 1, 0)
        turn = np.sign((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum()) * (-1 if hole else 1)
        side = np.column_stack((along[:, 1], -along[:, 0])) * turn
        side /= np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None]
        m = side[:, :1] * a + side[:, 1:] * b                   # away from the material, within the plate
        look = cam.towards(out)
        front = look @ normal
        tilt = np.arctan2(-np.sign(front) * (m * look).sum(1), np.abs(front))       # where the rounded rim turns out of sight
        deep = np.clip(tilt / .02, -1, 1) * (half - r) + r * np.sin(tilt)            # a side seen edge on lies in the middle
        new = np.stack([cam.on_plane(line[k:k + 1], point + normal * deep[k], normal)[0] for k in range(len(line))]) - normal * deep[:, None] + m * (r * (1 - np.cos(tilt)))[:, None]
        out = np.where(held[:, None], flat, new)
    return out


def traced_picture(shown, lines, rows):
    """The traced lines over the piece of the picture they lie in."""
    from PIL import Image, ImageDraw
    every = np.concatenate(list(lines.values()))
    low, high = np.maximum(every.min(0) - 12, 0).astype(int), (every.max(0) + 12).astype(int)
    shown = shown.crop((*low.tolist(), *high.tolist()))
    times = max(1, min(8, 1600 // max(shown.size)))
    shown = shown.resize((shown.width * times, shown.height * times), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(shown)
    for name, line in lines.items():
        at = [tuple((p - low) * times) for p in line]
        draw.line(at + at[:1] * bool(rows[name].get("closed")), fill=(255, 0, 90), width=1)
        for x, y in at:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline=(0, 140, 255))
    return shown


def camera_in(view, folder):
    """The camera of a view from a file in `folder`. One given by its `centre` counts from the middle of its picture."""
    size = None
    if "image" in view:
        from PIL import Image
        with Image.open(folder / view["image"]) as image:
            size = image.size
    return Sight.read(view, size)


def join_views(paths, out=None):
    """Combine solved view records, keeping each image at its original location."""
    paths = tuple(Path(path).resolve() for path in paths)
    views, used, lighting = [], set(), None
    for source in paths:
        data = json.loads(source.read_text())
        if (recipe := data.get("lighting")) is not None:
            if lighting is not None and lighting != recipe:
                raise ValueError("joined views have different lighting recipes")
            lighting = recipe
        for entry in data["views"]:
            item = dict(entry)
            if "image" in item:
                item["image"] = str((source.parent / item["image"]).resolve())
                if item.get("size") is None:
                    camera_in(item, source.parent)
            base = item.get("name") or Path(item.get("image", "view")).stem
            name, n = base, 2
            while name in used:
                name, n = f"{base}_{n}", n + 1
            item["name"] = name
            used.add(name)
            views.append(item)
    if not views:
        raise ValueError("join needs at least one view")
    merged = {"views": views, **({"lighting": lighting} if lighting is not None else {})}
    result = {"ok": True, "views": len(views), "names": [view["name"] for view in views], "merged": merged}
    if out is not None:
        out = Path(out)
        if out.resolve() in paths:
            raise ValueError("choose a joined output separate from the input view files")
        unused(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(merged, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        result["file"] = str(out)
    return result


def meet(cams, pixels):
    """Triangulate one shared mark and report its ray and pixel residuals."""
    if len(cams) != len(pixels):
        raise ValueError(f"meet expects one pixel (or -) per view: got {len(pixels)} for {len(cams)} views")
    witnesses = []
    for i, (cam, px) in enumerate(zip(cams, pixels)):
        if px is None:
            continue
        px = np.asarray(px, float)
        if px.shape != (2,) or not np.isfinite(px).all():
            raise ValueError(f"view {i + 1}: give a finite X,Y pixel")
        if not np.isfinite(cam.scale) or cam.scale <= 0 or (
            cam.distance is not None and (not np.isfinite(cam.distance) or cam.distance <= 0)
        ):
            raise ValueError(f"view {i + 1}: invalid camera calibration")
        start, direction = cam.rays(px)
        if not np.isfinite([start, direction]).all():
            raise ValueError(f"view {i + 1}: invalid calibrated ray")
        witnesses.append((i, cam, px, start, direction))
    if len(witnesses) < 2:
        raise ValueError("meet needs pixels in at least two views")
    starts = np.array([row[3] for row in witnesses])
    directions = np.array([row[4] for row in witnesses])
    point = intersect_rays(starts, directions, min_angle=0.8)
    off_px = {}
    for i, cam, px, _, _ in witnesses:
        if cam.distance and (point - cam.at) @ cam.back >= cam.distance:
            raise ValueError(f"the mark triangulates behind view {i + 1}")
        off_px[i] = round(float(np.linalg.norm(cam.project(point)[0] - px)), 2)
    miss = float(np.linalg.norm(np.cross(point - starts, directions), axis=1).max())
    return {"ok": True, "mm": point.round(2).tolist(), "miss_mm": round(miss, 2),
            "ray_gap_mm": round(2 * miss, 2), "off_px": off_px}


def numbers(text):
    return [float(v) for v in text.split(",")]


def anchored(view, what):
    if axes := view.get("unanchored_axes"):
        raise ValueError(f"{what} needs a known span along each axis; solve again with spans along {', '.join(axes)}")
    return view


def run(argv=None):
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("zoom", "solve", "lift", "trace", "profile", "join", "meet"))
    parser.add_argument("file")
    parser.add_argument("pixels", nargs="*", help="PX,PY, or for zoom LEFT,TOP,RIGHT,BOTTOM, or extra VIEWS.json for join")
    parser.add_argument("--out")
    parser.add_argument("--view", type=int, default=0, help="which picture of VIEWS.json")
    parser.add_argument("--plane", nargs=2, metavar=("POINT", "NORMAL"))
    parser.add_argument("--model")
    parser.add_argument("--part")
    parser.add_argument("--times", type=float, default=4)
    parser.add_argument("--axis", nargs=2, metavar=("FROM", "TO"))
    parser.add_argument("--step", type=float, default=3)
    parser.add_argument("--oval", type=float, default=1)
    parser.add_argument("--closed", action="store_true", help="the traced edge comes back to its first place")
    parser.add_argument("--bend", type=float, default=.35, help="how far the traced line may leave the edge, in pixels")
    argv = [" " + a if a[:1] == "-" and a[1:2].isdigit() else a for a in (sys.argv[1:] if argv is None else argv)]      # -3,0,0 is no option
    args = parser.parse_args(argv)
    file = Path(args.file)
    if args.what == "zoom":
        if not args.out or len(args.pixels) != 1 or len(numbers(args.pixels[0])) != 4:
            parser.error("zoom needs LEFT,TOP,RIGHT,BOTTOM and --out PIECE.png")
        print(json.dumps(zoom(file, numbers(args.pixels[0]), args.times, args.out)))
        return
    if args.what == "join":
        if not args.out or not args.pixels:
            parser.error("join needs at least two VIEWS.json files and --out VIEWS.json")
        result = join_views([file, *args.pixels], args.out)
        result.pop("merged")
        print(json.dumps(result))
        return
    row = json.loads(file.read_text())
    if args.what == "meet":
        views = row["views"]
        if len(args.pixels) != len(views):
            raise ValueError("meet needs one PX,PY or - per view, in file order")
        cams, pixels = [], []
        for view, value in zip(views, args.pixels):
            if value == "-":
                cams.append(None)
                pixels.append(None)
                continue
            if view.get("unanchored_axes"):
                raise ValueError("meet needs views anchored to the same measured coordinates")
            cams.append(camera_in(view, file.parent))
            pixels.append(numbers(value))
        result = meet(cams, pixels)
        result["off_px"] = {views[i].get("name", str(i)): err for i, err in result["off_px"].items()}
        print(json.dumps(result))
        return
    if args.what == "solve":
        if not args.out:
            parser.error("solve needs --out FOLDER")
        picture, out = (file.parent / row["picture"]).resolve(), Path(args.out)
        with Image.open(picture) as image:
            cam, found, held = solve(snapped(row, image), image.size)
            overlay, size = picture_of(image, cam, *held), list(image.size)
        empty_folder(out)
        (out / "views.json").write_text(json.dumps({"views": [{"name": picture.stem, "image": str(picture), "size": size, **cam.told(),
                                                              "unanchored_axes": found["unanchored_axes"]}]}, indent=1))
        (out / "solved.json").write_text(json.dumps(found, indent=1))
        overlay.save(out / "marks.png")
        print(json.dumps({"ok": True, **found, "files": [str(out / n) for n in ("views.json", "solved.json", "marks.png")]}))
        return
    if args.what == "profile":
        if not args.axis:
            parser.error("profile needs --axis FROM TO")
        view = row["views"][args.view]
        with Image.open(file.parent / view["image"]) as image:
            rows = profile(Sight.read(view, image.size), np.asarray(eight_bit(image).convert("RGBA")), *(numbers(p) for p in args.axis), args.step, args.oval)
        print(json.dumps({"ok": True, "rows": rows, "said": f"{sum(r['edges'] == 2 for r in rows)} of {len(rows)} places show both edges, {sum(r['edges'] == 1 for r in rows)} only one"}))
        return
    if args.what == "trace":
        listed = len(args.pixels) == 1 and args.pixels[0].endswith(".json")
        if not listed and not (args.plane and len(args.pixels) >= 2 + args.closed):
            parser.error("trace needs --plane and the places the edge runs past, or a LINES.json")
        if listed:
            rows = json.loads(Path(args.pixels[0]).read_text())
        else:
            rows = {"line": {"plane": [numbers(p) for p in args.plane], "past": args.pixels, "closed": args.closed}}
        view = anchored(row["views"][args.view], "trace")
        with Image.open(file.parent / view["image"]) as image:
            image = eight_bit(image)
            lines = {name: trace(image, [numbers(p.lstrip("=")) for p in r["past"]], r.get("closed", False), r.get("bend", args.bend),
                                 given=[k for k, p in enumerate(r["past"]) if p[0] == "="]) for name, r in rows.items()}
            shown = image.convert("RGB")
        cam = camera_in(view, file.parent)
        points = {}
        for name, line in lines.items():
            r = rows[name]
            if "half" in r:                 # places given by "=" lie on the plane
                fixed = np.array([numbers(p[1:]) for p in r["past"] if p[0] == "="]).reshape(-1, 2)
                held = [k for k, p in enumerate(line) if len(fixed) and np.linalg.norm(fixed - p, axis=1).min() < .3]
                points[name] = rim_outline(cam, line, r["plane"], r["half"], r.get("round", 0), r.get("hole", False), held)
            else:
                points[name] = cam.on_plane(line, *r["plane"])
            points[name] = points[name].round(3).tolist()
        look = Path(args.out).with_suffix(".png") if args.out else None
        if look:
            unused(look, args.out)
            traced_picture(shown, lines, rows).save(look)
            if listed:
                Path(args.out).write_text(json.dumps(points))
        if listed:
            print(json.dumps({"ok": True, "corners": {n: len(p) for n, p in points.items()}, "files": [args.out, str(look)] if look else []}))
        else:
            print(json.dumps({"ok": True, "corners": len(points["line"]), "mm": points["line"], "px": lines["line"].round(2).tolist(), **({"file": str(look)} if look else {})}))
        return
    if bool(args.plane) == bool(args.model) or not args.pixels:
        parser.error("lift needs pixels and either --plane or --model")
    view = anchored(row["views"][args.view], "lift")
    cam, pixels = camera_in(view, file.parent), np.array([numbers(p) for p in args.pixels])
    if args.plane:
        points = cam.on_plane(pixels, *(numbers(p) for p in args.plane))
    else:
        from workbench.posed import Model
        parts = Model(args.model).parts
        if args.part and args.part not in parts:
            parser.error(f"{args.model} has no part {args.part}. It has: {', '.join(parts)}")
        chosen = [parts[args.part]] if args.part else list(parts.values())
        start = np.cumsum([0, *(len(p) for p, _ in chosen)])
        points = cam.on_faces(pixels, from_glb(np.concatenate([p for p, _ in chosen])), np.concatenate([f + s for (_, f), s in zip(chosen, start)]))
    print(json.dumps({"ok": True, "mm": [None if np.isnan(p).any() else [round(float(v), 2) for v in p] for p in points]}))


def main(argv=None):
    try:
        run(argv)
        return 0
    except KeyError as e:
        what = f"{e} is missing"
    except (ValueError, OSError) as e:
        what = str(e)
    print(json.dumps({"ok": False, "error": what}))
    return 1


if __name__ == "__main__":
    sys.exit(main())
