"""Correct the sizes in a form so that the outlines and the visible borders between parts meet the pictures.

    python form_fit.py FORM.json --out FITTED.json
    python form_fit.py FORM.json --out FITTED.json --only handle --only head

Sizes marked `given` stay. Equal radii of one turned profile stay equal so a cylindrical wall stays straight.
Some views are held back to check the changes. The answer lists the stopping reason and significant differences that remain."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from scipy import ndimage

from workbench.output_paths import unused
from capabilities.retexture import raster
from workbench import fit_check, form_build, form_evidence, form_measure, form_shapes, form_views, outline_check, touch
from workbench.form import KINDS, FormError, axis_of, check, number, read, told, written


class Drawn:
    """Bodies as one scene of triangles, as `form_measure.owners` reads it."""

    def __init__(self, bodies):
        self.names, points, faces, owner, at = list(bodies), [], [], [], 0
        for i, body in enumerate(bodies.values()):
            mesh = body.to_mesh()
            p, f = np.asarray(mesh.vert_properties[:, :3], float), np.asarray(mesh.tri_verts, int)
            points.append(p)
            faces.append(f + at)
            owner.append(np.full(len(f), i))
            at += len(p)
        self.points, self.faces, self.owner = np.concatenate(points), np.concatenate(faces), np.concatenate(owner)


# The sizes of a form

def reach(form, path):
    for key in path:
        form = form[key]
    return form


def put(form, path, value):
    reach(form, path[:-1])[path[-1]] = value


def columns(rows, where, names):
    """Equal numbers in one column are one size: a straight wall stays straight."""
    out = {}
    for c, name in enumerate(names):
        for i, row in enumerate(rows):
            out.setdefault((name, row[c]), []).append(((*where, i, c), 1))
    return [(f"{name} {value:g}", value, spots) for (name, value), spots in out.items()]


LEAN = 200.                                             # mm along a slanted axis at which its tilt is counted in mm


def shape_sizes(row, where):
    """(label, value, [(path, sign)]) of every size in mm of one shape that a picture could correct. The tilt of a slanted axis counts
    as the way it makes over 200 mm."""
    out, kinds = [], {**KINDS[row["kind"]][1], **KINDS[row["kind"]][2]}
    for field, sort in kinds.items():
        value, at = row.get(field), (*where, field)
        source = row.get("from", {}).get(field, row.get("from", {}).get("*", ""))
        if value is None or source == "given" or source.startswith("part:"):
            continue
        if sort in ("size", "zero") and field not in ("pitch", "squareness", "step", "smooth", "floor") and value:
            out.append((field, value, [(at, 1)]))
        elif sort == "span":
            out += [(f"{field} {word}", value[i], [((*at, i), 1)]) for i, word in enumerate(("from", "to"))]
        elif sort == "edges" and number(value) and value:
            out.append((field, value, [(at, 1)]))
        elif sort == "edges" and value:
            out += [(f"{field} {word}", v, [((*at, i), 1)]) for i, (word, v) in enumerate(zip(("low", "high"), value)) if v]
        elif sort in ("point", "shift", "box"):
            out += [(f"{field} {'xyz'[i]}", v, [((*at, i), 1)]) for i, v in enumerate(value)]
        elif sort == "axis" and isinstance(value, list):
            long = max(range(3), key=lambda i: abs(value[i]))
            out += [(f"{field} {'xyz'[i]}", v / abs(value[long]) * LEAN, [((*at, i), abs(value[long]) / LEAN)]) for i, v in enumerate(value) if i != long]
        elif sort == "profile" and isinstance(value, list):
            out += [entry for entry in columns(value, at, ("radius", "height")) if entry[:2] != ("radius 0", 0)]
        elif sort == "radii" and not isinstance(value, dict):
            if isinstance(value, list):
                out += [(f"{field}{label}", v, [(path[:-1], sign) for path, sign in spots]) for label, v, spots in columns([[v] for v in value], at, ("",))]
            else:
                out.append((field, value, [(at, 1)]))
        elif sort == "outline":
            for name in ("circle", "radius"):
                if name in value:
                    out.append((f"{field} {name}", value[name], [((*at, name), 1)]))
            if "rect" in value:
                out += [(f"{field} {word}", value["rect"][i], [((*at, "rect", i), 1)]) for i, word in enumerate(("width", "height"))]
    return [(label, float(v), spots) for label, v, spots in out]


def sizes(form, only=None):
    """Every size that may change, as {"part", "field", "value", "spots"}."""
    out = []
    for i, part in enumerate(form["parts"]):
        if only and part["name"] not in only or part.get("flex") is False:
            continue
        shapes = [(part, ("parts", i), "")]
        for more in ("add", "keep", "cut"):
            shapes += [(row, ("parts", i, more, n), f"{more}[{n}].") for n, row in enumerate(part.get(more, ())) if "kind" in row]
        for row, where, front in shapes:
            for label, value, spots in shape_sizes(row, where):
                out.append({"part": part["name"], "field": front + label, "value": value, "spots": spots})
    return out


def changed(form, rows, steps):
    """A copy of the form with some sizes moved."""
    new = copy.deepcopy(form)
    for row, step in zip(rows, steps):
        for path, sign in row["spots"]:
            put(new, path, round(reach(form, path) + sign * float(step), 3 if abs(sign) == 1 else 6))
    return new


def leaning(form):
    """{part: every part whose shape depends on it}."""
    rows = {p["name"]: p for p in form["parts"]}
    tied = {n: [m for m, p in rows.items() if (p.get("joint") or {}).get("with") == n and p["joint"]["how"] in ("fits in", "slides in", "screwed")] for n in rows}
    def references(row):
        if row.get("kind") == "copy":
            yield row["of"]
        for key in ("add", "keep", "cut"):
            for subshape in row.get(key, ()):
                yield from references(subshape)

    needs = {n: set(references(p)) for n, p in rows.items()}
    for n, p in rows.items():
        for less in p.get("cut", ()):
            if "part" in less:
                needs[n] |= {less["part"], *(m for m in tied[less["part"]] if m != n)}
    out = {}
    for n in rows:
        found, last = {n}, 0
        while len(found) > last:
            last = len(found)
            found |= {m for m in rows if needs[m] & found}
        out[n] = found
    return out


# What the pictures say

def outline_marks(regions, view, step=3.):
    """Points along the outline of the object in a view."""
    out = []
    for _, line in form_views.contours(regions.field(None, view)):
        closed = np.vstack((line, line[:1]))
        way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
        t = np.arange(0, way[-1], step)
        out.append(np.stack([np.interp(t, way, closed[:, k]) for k in (0, 1)], 1))
    p = np.concatenate(out) if out else np.empty((0, 2))
    h, w = regions.shots[view].solid.shape
    return p[(p > 2).all(1) & (p[:, 0] < w - 2) & (p[:, 1] < h - 2)]


def borders(own, clear):
    """Points between two parts, away from the sky: {part: points}, each border once."""
    out = {}
    for dy, dx in ((0, 1), (1, 0)):
        a, b = own[:own.shape[0] - dy, :own.shape[1] - dx], own[dy:, dx:]
        ys, xs = np.nonzero((a != b) & (a >= 0) & (b >= 0) & clear[:a.shape[0], :a.shape[1]])
        for i in np.unique(np.minimum(a, b)[ys, xs]):
            here = np.minimum(a, b)[ys, xs] == i
            out.setdefault(int(i), []).append(np.stack([xs[here] + .5 + dx / 2, ys[here] + .5 + dy / 2], 1))
    return {i: np.concatenate(p)[::3] for i, p in out.items()}


def inner_marks(regions, view, own, far=6.):
    """[(part, points, weight)]: where the picture puts the borders between parts. Between two materials the division of the picture
    says it, between parts of one material the strongest line close to the border of the model."""
    shot, label = regions.shots[view], regions.label[view]
    looks = np.array([*(regions.looks[n] for n in regions.names), -1])
    deep = form_views.inside(shot.solid) > 4
    out = []
    apart = np.where(label >= 0, looks[label], -1)
    for i, p in borders(label, deep).items():
        x, y = (p - .5).astype(int).T
        near = [np.clip(v, 0, m - 1) for v, m in ((y, label.shape[0]), (x, label.shape[1]))]
        other = [apart[np.clip(near[0] + dy, 0, label.shape[0] - 1), np.clip(near[1] + dx, 0, label.shape[1] - 1)] != looks[i] for dy, dx in ((0, 0), (0, 1), (1, 0))]
        p = p[np.any(other, axis=0)]
        if len(p) >= 4 and i in regions.seeds[view]:
            out.append((i, p, .4))
    light = ndimage.gaussian_filter(np.asarray(shot.lab[..., 0], float), 1.)
    t = np.arange(-far, far + .1, .5)
    for i, p in borders(own, deep & (form_views.inside(own >= 0) > 4)).items():
        signed = form_views.inside(own == i) - form_views.inside(own != i)
        soft = ndimage.gaussian_filter(signed, 1.5)
        n = np.stack([ndimage.sobel(soft, 1), ndimage.sobel(soft, 0)], 1)
        x, y = np.clip(p.astype(int), 0, np.array(own.shape[::-1]) - 1).T
        n = np.stack([n[y, 0, x] if n.ndim == 3 and n.shape[1] == 2 else 0 * x, n[y, 1, x]], 1).astype(float)
        long = np.linalg.norm(n, axis=1)
        good = long > 1e-6
        p, n = p[good], n[good] / long[good, None]
        if len(p) < 6:
            continue
        line = p[:, None] + t[None, :, None] * n[:, None]
        value = ndimage.map_coordinates(light, [line[..., 1] - .5, line[..., 0] - .5], order=1, mode="nearest")
        steep = np.abs(np.gradient(value, axis=1))
        # Neighbours along a border agree: one place alone may be a scratch.
        steep = ndimage.uniform_filter1d(steep, 5, axis=0)
        k = steep.argmax(1)
        top = steep[np.arange(len(k)), k]
        sure = (top > 3 * (np.median(steep, axis=1) + .3)) & (k > 1) & (k < len(t) - 2)
        if sure.sum() >= 6:
            out.append((i, p[sure] + (t[k[sure], None] * n[sure]), .15))
    return out


class Layers:
    """Each body drawn alone once in each view and laid over the others, so that a changed part costs only itself."""

    def __init__(self, shots, most=8e8):
        self.shots, self.most, self.kept, self.size = shots, most, {}, 0

    def retain(self, bodies):
        """Keep accepted layers while discarding rejected trials."""
        live = {id(body) for body in bodies.values()}
        for key in [key for key in self.kept if key[0] not in live]:
            self.size -= self.kept.pop(key)[1][2].nbytes

    def alone(self, body, view):
        """(left, top, how far each pixel of its box is from the camera)."""
        key = id(body), view
        if key not in self.kept:
            shot, mesh = self.shots[view], body.to_mesh()
            xy, deep = shot.cam.project(np.asarray(mesh.vert_properties[:, :3], float))
            tri = np.asarray(mesh.tri_verts, int)
            h, w = shot.solid.shape
            low = np.clip(np.floor(xy.min(0)).astype(int) - 2, 0, (w, h))
            high = np.maximum(np.clip(np.ceil(xy.max(0)).astype(int) + 2, 0, (w, h)), low + 1)
            near = raster.fill((xy - low)[tri], tuple(int(c) for c in high - low), deep[tri])
            far = np.where(near[0] >= 0, near[-1], np.inf).astype(np.float32)
            self.kept[key] = body, (int(low[0]), int(low[1]), far)      # the body stays alive, so its id stays its own
            self.size += far.nbytes
            while self.size > self.most and len(self.kept) > 1:
                self.size -= self.kept.pop(next(iter(self.kept)))[1][2].nbytes
        return self.kept[key][1]

    def owners(self, bodies, names, views):
        """{view: the part of each pixel as an index into `names`, -1 beside the model}."""
        out = {}
        for view in views:
            shape = self.shots[view].solid.shape
            own, best = np.full(shape, -1), np.full(shape, np.inf, np.float32)
            for name, body in bodies.items():
                x, y, far = self.alone(body, view)
                at = slice(y, y + far.shape[0]), slice(x, x + far.shape[1])
                here = far[:shape[0] - y, :shape[1] - x]
                nearer = here < best[at]
                best[at] = np.where(nearer, here, best[at])
                own[at] = np.where(nearer, names.index(name), own[at])
            out[view] = own
        return out


def bends(layers, body, view):
    """Where a part stands before itself in a view, such as the rim of a channel: (points, the way from the near side to the far one)."""
    x, y, far = layers.alone(body, view)
    shot = layers.shots[view]
    deep = np.where(np.isfinite(far), shot.cam.distance * (-1 / np.where(np.isfinite(far), far, -1.)), np.inf) if shot.cam.distance else far.astype(float)
    at, kind, _, _, way = fit_check.borders(np.where(np.isfinite(far), 0, -1), deep, shot.cam.scale)
    return (at[kind == 2] + (x, y), way[kind == 2]) if len(at) else (np.empty((0, 2)), np.empty((0, 2)))


def bend_marks(layers, body, view, seen):
    """(points, ways): where the picture shows the line that belongs to each bend of a part. `seen` is where the part is visible."""
    at, way = bends(layers, body, view)
    shot = layers.shots[view]
    if len(at):
        x, y = np.clip(at.astype(int), 0, np.array(seen.shape[::-1]) - 1).T
        at, way = at[seen[y, x]], way[seen[y, x]]
    if len(at) < 12:
        return None
    rgb = np.asarray(shot.rgb, float) / 255
    off, out = fit_check.matched(rgb, shot.alpha, at, np.full(len(at), 2), np.zeros(len(at), int), way, 12)
    near = form_shapes.cKDTree(at).query(at, k=min(24, len(at)))[1]
    near = off[near]
    calm = np.nanmedian(np.where(np.isfinite(near).any(1, keepdims=True), near, 1e9), 1)
    good = np.isfinite(off) & (np.abs(off - calm) < 1.5)        # one place alone may be a scratch
    return (at[good] + calm[good, None] * out[good], out[good]) if good.sum() >= 12 else None


def depth_at(mask, points):
    """How deep points lie in a mask, in pixels; negative outside."""
    d = form_views.inside(mask) - form_views.inside(~mask)
    d = d - .5 * np.sign(d)
    return ndimage.map_coordinates(d, [points[:, 1] - .5, points[:, 0] - .5], order=1, mode="nearest")


def split_views(shots, hold):
    whole = {n: s for n, s in shots.items() if s.whole}
    paired = {n: form_views.opposite(s, whole) for n, s in whole.items()}
    held = list(dict.fromkeys(hold or ()))
    if set(held) - whole.keys():
        raise FormError("form", "--hold", "only registered whole views can be held back", ", ".join(whole))
    excluded = set(held) | {paired[n].name for n in held if paired[n] is not None}
    single = []
    for n in whole:
        twin = paired[n]
        if n not in excluded and (twin is None or twin.name not in single):
            single.append(n)
    if not held:
        slanted = [n for n in single if np.abs(whole[n].cam.back).max() < .99]
        if len(single) > 1:
            held = slanted[1::2] or slanted[-1:]
    used = [n for n in single if n not in held]
    if not used:
        raise FormError("form", "--hold", "no whole views remain to fit", "hold back fewer views")
    return used, held


class Fit:
    """Sizes against pictures for one form."""

    def __init__(self, form, folder, sheet, hold=None, cache=None):
        self.folder, self.notes = folder, []
        self.regions = form_views.Regions(form, sheet, cache)
        form_evidence.photo_evidence(sheet, self.regions.shots)
        self.layers = Layers(self.regions.shots)
        self.form, self.lean = form, leaning(form)
        self.made = form_build.make(form, folder, self.regions).made
        if len(form["parts"]) > 1:
            self.regions.improve(form_measure.owners(Drawn(self.made), self.regions))
            self.made = form_build.make(form, folder, self.regions).made
        self.used, self.held = split_views(self.regions.shots, hold)
        self.marks = {n: outline_marks(self.regions, n) for n in (*self.used, *self.held)}

    def bodies(self, form, parts):
        """The model with some parts changed; None where a shape cannot be made."""
        self.layers.retain(self.made)
        touched = set().union(*(self.lean[p] for p in parts))
        shop = form_shapes.Shop(form, self.folder, self.regions)
        shop.made = {n: b for n, b in self.made.items() if n not in touched}
        try:
            for part in form["parts"]:
                shop.part(part["name"])
        except (form_shapes.ShapeError, ValueError, ArithmeticError):
            return None
        return {p["name"]: shop.made[p["name"]] for p in form["parts"]}

    def owners(self, bodies, views=None):
        return self.layers.owners(bodies, self.regions.names, views or [*self.used, *self.held])

    def aims(self, own):
        """All marks as (view, part or -1 for the whole object, points, weight)."""
        rows = [(v, -1, p, 1.) for v, p in self.marks.items()]
        for v in own:
            rows += [(v, i, p, w) for i, p, w in inner_marks(self.regions, v, own[v])]
            deep = form_views.inside(own[v] >= 0) > 4
            for i, name in enumerate(self.regions.names):
                found = bend_marks(self.layers, self.made[name], v, deep & (own[v] == i))
                if found:
                    rows.append((v, (i, found[1]), found[0], .15))
        self.last = {}
        return rows

    def off(self, own, aims, bodies=None):
        """The distance in mm of the model's border at every mark: above 0 it reaches too far out."""
        rows = []
        for k, (v, i, p, _) in enumerate(aims):
            if isinstance(i, tuple):
                rows.append(self.bend_off(v, *i, p, bodies or self.made))
                continue
            mask = own[v] >= 0 if i < 0 else own[v] == i
            kept = self.last.get(k)
            if kept is None or not np.array_equal(kept[0], mask):       # most borders do not move with one size
                found = depth_at(mask, p) / self.regions.shots[v].cam.scale
                if kept is None:
                    self.last[k] = mask, found
            else:
                found = kept[1]
            rows.append(found)
        return np.concatenate(rows)

    def bend_off(self, view, i, way, points, bodies):
        body, shot, far = bodies[self.regions.names[i]], self.regions.shots[view], 12.
        kept = self.last.get((view, i))
        if kept and kept[0] is body:                    # this part did not change
            return kept[1]
        at, _ = bends(self.layers, body, view)
        out = np.zeros(len(points))
        if len(at):
            dist, k = form_shapes.cKDTree(at).query(points, distance_upper_bound=far)
            hit = np.isfinite(dist)
            out[hit] = ((at[k[hit]] - points[hit]) * way[hit]).sum(1) / shot.cam.scale
        if body is self.made[self.regions.names[i]]:
            self.last[view, i] = body, out
        return out

    def fit(self, views):
        """The share of the model's borders that lie on a line of the picture, in percent, by `fit_check.py`."""
        found = form_measure.lines(self.regions, Drawn(self.made), views)
        return 100 * float(np.mean([f / max(1 - n, .01) for _, f, n in found.values()]))

    def outline(self, own, views):
        return float(np.mean(list(form_measure.share(self.regions, own, views, rounded=False).values())))


def cost(off, weight, c):
    """Marks far off count less and less: they mean a wrong part, and must not bend the others."""
    return float((weight * off ** 2 / (off ** 2 + c ** 2)).sum()) * c ** 2


def adjustable(part, field):
    source = part.get("from", {}).get(field, part.get("from", {}).get("*", ""))
    return part.get("flex") is not False and source != "given" and not source.startswith("part:")


def axis_trial(part, shots, masks):
    if part["kind"] != "turned" or not adjustable(part, "axis"):
        return None
    profile = part.get("profile")
    if not isinstance(profile, list) or np.ptp(np.asarray(profile)[:, 1]) < 3 * max(p[0] for p in profile):
        return None
    original = np.array(axis_of(part.get("axis")))
    found = form_evidence.axis_from_views(shots, masks, original)
    if found is None:
        return None
    axis, centre, evidence = found
    if evidence["centre_residual_mm"] > .15 * max(p[0] for p in profile):
        return None
    row = {**part, "axis": np.round(axis, 7).tolist()}
    fields = {"axis"}
    if adjustable(part, "at"):
        at = np.asarray(part.get("at", [0., 0., 0.]))
        row["at"] = np.round(centre + (at @ axis) * axis, 4).tolist()
        row["from"] = {**part.get("from", {}), "at": evidence["views"][0]}
        fields.add("at")
    return row, fields, {"axis": row["axis"], "from_axis": original.tolist(), **evidence}


def thin_trial(part, shape, folder, regions, layers):
    name, shots = part["name"], regions.shots
    smallest = None
    if part["kind"] == "box" and adjustable(part, "size"):
        size = np.asarray(part["size"])
        smallest = int(size.argmin())
        thickness = float(size[smallest])
        if thickness > .18 * np.sort(size)[1]:
            return None
        angle = np.radians(part.get("turn", 0.))
        c, s = np.cos(angle), np.sin(angle)
        axes = form_shapes.frame(axis_of(part.get("axis"))) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        centre, normal = np.asarray(part["at"]), axes[:, smallest]
        field, which = "size", {"xyz"[smallest]}
    elif part["kind"] == "plate" and "span" in part and "faces" not in part and adjustable(part, "span"):
        low, high = np.asarray(shape.bounding_box()).reshape(2, 3)
        thickness = float(part["span"][1] - part["span"][0])
        axes = form_shapes.Shop({"parts": [part]}, folder, regions).plate_axes(part)
        if thickness > .18 * np.sort(abs(axes.T) @ (high - low))[1]:
            return None
        centre, normal = (low + high) / 2, axes[:, 2]
        field, which = "span", {"from", "to"}
    else:
        return None
    views = [n for n, shot in shots.items()
             if shot.whole and shot.cam.distance is None and abs(shot.cam.back @ normal) <= .004]
    masks = {v: owner >= 0 for v, owner in layers.owners({name: shape}, [name], views).items()}
    found = form_evidence.width_from_views(shots, masks, normal, centre, thickness)
    if found is None:
        return part, set(), {"status": "insufficient repeat evidence", "width_mm": round(thickness, 4)}
    width, evidence = found
    value = list(part[field])
    if smallest is not None:
        value[smallest] = round(width, 4)
    else:
        centre_of_span = sum(value) / 2
        value = [round(centre_of_span - width / 2, 4), round(centre_of_span + width / 2, 4)]
    return {**part, field: value}, {f"{field} {key}" for key in which}, {
        "status": "measured", "from_mm": round(thickness, 4), "width_mm": round(width, 4), **evidence}


def measured_geometry(fit, own, only):
    """Apply independent image measurements before the raster optimizer."""
    locked, axes, widths = set(), {}, {}
    for i, part in enumerate(fit.form["parts"]):
        name = part["name"]
        if only and name not in only:
            continue
        masks = {v: label == fit.regions.names.index(name) for v, label in fit.regions.label.items()}
        for trials, report in ((axis_trial(part, fit.regions.shots, masks), axes),
                               (thin_trial(part, fit.made[name], fit.folder, fit.regions, fit.layers), widths)):
            if trials is None:
                continue
            row, fields, details = trials
            if not fields:
                report[name] = details
                continue
            new = copy.deepcopy(fit.form)
            new["parts"][i] = row
            bodies = fit.bodies(new, [name]) if not check(new) else None
            if bodies is not None:
                views = [*fit.used, *fit.held]
                seen = fit.owners(bodies, views)
                if fit.outline(seen, views) <= fit.outline(own, views) + .15:
                    fit.form, fit.made, own = new, bodies, seen
                    locked.update((name, field) for field in fields)
                    report[name] = details
                    continue
            report[name] = {**details, "status": "measurement did not agree with the assembled outlines"}
    return own, locked, axes, widths


def fitted(form, folder, sheet, *, only=None, hold=None, rounds=4, cache=None, minutes=20.):
    """(form with corrected sizes, the answer). After `minutes` it ends with what it has."""
    end, late = time.monotonic() + 60 * minutes, False
    fit = Fit(form, folder, sheet, hold, cache)
    pixel = 1 / min(s.cam.scale for s in fit.regions.shots.values() if s.whole)
    if only and (unknown := set(only) - set(fit.regions.names)):
        raise FormError(", ".join(sorted(unknown)), "--only", "the form has no such part", ", ".join(fit.regions.names))
    own = fit.owners(fit.made)
    before = {"used": fit.outline(own, fit.used), "held": fit.outline(own, fit.held) if fit.held else None}
    lines = {k: fit.fit(views) for k, views in (("used", fit.used), ("held", fit.held)) if views}
    own, locked, axes, widths = measured_geometry(fit, own, only) if rounds else (own, set(), {}, {})
    start = fit.form
    rows = [r for r in sizes(start, only) if (r["part"], r["field"]) not in locked
            and (r["part"], r["field"].split(" ")[0]) not in locked]
    unseen, noise, moves, twice = set(), set(), {}, {}
    stop = "round limit" if rows else "no movable sizes"
    for turn in range(rounds):
        if not rows:
            break
        aims = fit.aims(own)
        weight = np.concatenate([np.full(len(p), w * (1. if v in fit.used else 0)) for v, _, p, w in aims])
        apart = np.concatenate([np.full(len(p), w * (0. if v in fit.used else 1)) for v, _, p, w in aims])
        off = fit.off(own, aims)
        reach_, live, ways = 2 * pixel, [], []
        for k, row in enumerate(rows):
            if twice.get(k, 0) > 1 or k in unseen:
                continue
            if time.monotonic() > end:                 # the sizes tried so far still count
                late = True
                break
            label = row["field"].split(".")[-1]
            step = reach_
            if label.startswith(("size ", "radius", "round", "wall", "crest", "depth")) and row["value"]:
                step = max(.001, min(step, .4 * abs(row["value"])))
            bodies = fit.bodies(changed(fit.form, [row], [step]), [row["part"]])
            if bodies is None:
                step = -step
                bodies = fit.bodies(changed(fit.form, [row], [step]), [row["part"]])
            if bodies is None:
                continue
            way = (fit.off(fit.owners(bodies), aims, bodies) - off) / step
            if (weight * np.minimum(way ** 2, 4)).sum() < 6 * .1:
                unseen.add(k)
                continue
            live.append(k)
            ways.append(way)
        if not live:
            stop = "no tested size moved a visible border"
            break
        ways = np.clip(np.stack(ways, 1), -4, 4)
        touched = (np.abs(ways) > .2).any(1)
        local = np.abs(off[touched & (weight > 0)])
        c = float(np.clip(3 * np.median(local), 2 * pixel, 8 * pixel)) if len(local) else 2 * pixel
        step = np.zeros(len(live))
        for _ in range(12):                             # weights again from what is left
            left = off + ways @ step
            w = weight * (c ** 2 / (left ** 2 + c ** 2)) ** 2
            square = ways.T @ (w[:, None] * ways)
            step = -np.linalg.solve(square + np.diag(.03 * np.diag(square) + 2.), ways.T @ (w * off))
        step = np.clip(step, -4 * pixel, 4 * pixel)
        noise = {k for k, n in twice.items() if n > 1}
        if fit.held:                                    # what does not help the views held back is noise, unless the next round says otherwise
            help_ = lambda s: cost(off, apart, c) - cost(off + ways @ s, apart, c)
            seen_there = (apart[:, None] * ways ** 2).sum(0) > .5
            for j in range(len(live)):
                without = step.copy()
                without[j] = 0
                if seen_there[j] and abs(step[j]) > .2 * pixel and help_(step) < help_(without) - .02 * c ** 2:
                    noise.add(live[j])
                    twice[live[j]] = twice.get(live[j], 0) + 1
                    step[j] = 0
        step[np.abs(step) < .05 * pixel] = 0
        moving = {rows[k]["part"] for k, size in zip(live, step) if size}
        if not moving:
            stop = "no step above the stopping threshold"
            break
        now, there, done, share = cost(off, weight, c), cost(off, apart, c), False, 1
        here = {v: fit.outline(own, views) for v, views in (("used", fit.used), ("held", fit.held)) if views}
        for share in (1, .5, .25):
            new = changed(fit.form, [rows[k] for k in live], share * step)
            if check(new):
                continue
            bodies = fit.bodies(new, moving)
            if bodies is None:
                continue
            seen = fit.owners(bodies)
            left = fit.off(seen, aims, bodies)
            if cost(left, weight, c) < now and cost(left, apart, c) <= there * 1.002 and all(
                    fit.outline(seen, views) <= here[v] + .01 for v, views in (("used", fit.used), ("held", fit.held)) if views):
                fit.form, fit.made, own, done = new, bodies, seen, True
                break
        gain = here["used"] - fit.outline(own, fit.used)
        moves[turn] = gain
        if not done:
            stop = "no tested step improved the fit without worsening the held views or outline"
            break
        if late or np.abs(share * step).max() < .15 * pixel or gain < .005 and turn:
            stop = "improvement below the stopping threshold"
            break
    result = settle(fit, start, rows, pixel)
    own = fit.owners(fit.made, list(fit.regions.shots))
    worst = max(form_measure.share(fit.regions, own).items(), key=lambda item: item[1])
    remaining = stuck(fit, own, rows)
    openings = opening_differences(fit.regions, own)
    singles = lambda form_, k: next(reach(form_, p) / s for p, s in rows[k]["spots"])
    result.update(
        changed=[{"part": rows[k]["part"], "field": rows[k]["field"], "from": round(singles(start, k), 3), "to": round(singles(fit.form, k), 3)}
                 for k in range(len(rows)) if abs(singles(start, k) - singles(fit.form, k)) > 5e-4],
        outline_pct={"fitted_views": [round(before["used"], 3), round(fit.outline(own, fit.used), 3)],
                     "views_held_back": [round(before["held"], 3), round(fit.outline(own, fit.held), 3)] if fit.held else None},
        borders_on_a_line_pct={"fitted_views": [round(lines["used"], 1), round(fit.fit(fit.used), 1)],
                               "views_held_back": [round(lines["held"], 1), round(fit.fit(fit.held), 1)] if fit.held else None},
        held_back=fit.held, rounds=len(moves),
        measured_axes=axes, thin_widths=widths,
        fit_status="needs review" if remaining or openings or worst[1] > 3 or result.get("free_before_too") or result.get("lost_contact") else "within outline and border checks",
        stop_reason="time limit" if late else stop, worst_outline={"view": worst[0], "error_pct": worst[1]},
        **({"stopped": f"after {minutes:g} minutes; run it again from the corrected form, or with --only PART"} if late else {}),
        no_view_shows=[f"{rows[k]['part']}.{rows[k]['field']}" for k in sorted(unseen)],
        left_as_noise=[f"{rows[k]['part']}.{rows[k]['field']}" for k in sorted(noise)],
        cannot_reach=remaining, openings=openings)
    return fit.form, result


def settle(fit, start, rows, pixel):
    """Parts that lost their hold through the correction get their old sizes back."""
    def loose(bodies, form):
        with tempfile.TemporaryDirectory() as spare:
            form_build.write(Path(spare) / "a.glb", bodies, form, .02)
            return {r["part"] for r in touch.touch(Path(spare) / "a.glb")["free"]}
    now = loose(fit.made, fit.form)
    if not now:
        return {"ok": True}
    old = form_build.make(start, fit.folder, fit.regions).made
    before = loose(old, start)
    lost = now - before
    if not lost:
        return {"ok": True, "free_before_too": sorted(now)}
    ties = {p["name"]: (p.get("joint") or {}).get("with") for p in start["parts"]}
    back = lost | {ties[n] for n in lost if ties[n]}
    new = copy.deepcopy(fit.form)
    for row in rows:
        if row["part"] in back:
            for path, _ in row["spots"]:
                put(new, path, reach(start, path))
    bodies = fit.bodies(new, back)
    if bodies is not None and not loose(bodies, new) - before:
        fit.form, fit.made = new, bodies
        return {"ok": True, "kept_to_hold": sorted(back)}
    fit.form, fit.made = start, old
    return {"ok": True, "kept_to_hold": sorted(back), "lost_contact": sorted(lost)}


def opening_differences(regions, own):
    """Visible enclosed openings can disagree even when the pixel area passes."""
    scene = SimpleNamespace(names=regions.names, owner=np.arange(len(regions.names)))
    out = []
    for view, labels in own.items():
        shot = regions.shots[view]
        if not shot.whole:
            continue
        light = outline_check.light_through(np.rint(shot.alpha * 255).astype("u1"), labels >= 0, labels, scene)
        for kind in ("blocked_light", "extra_light"):
            if kind in light:
                out.append({"view": view, "kind": kind, **light[kind]})
    return sorted(out, key=lambda row: -row["region_pixels"])[:4]


def stuck(fit, own, rows):
    """The places that stay off, and whether any size reaches them."""
    scene, out = Drawn(fit.made), []
    for row in form_measure.compare(fit.regions, scene, own):
        shot = fit.regions.shots[row["view"]]
        if row["mm"] < 3 / shot.cam.scale or not shot.whole:
            continue
        if row["kind"] == "beside" and not {row["part"], row["taken_by"]} <= {fit.regions.names[i] for i in fit.regions.seeds[row["view"]]}:
            continue
        if any(o["part"] == row["part"] and o["kind"] == row["kind"] for o in out):
            continue                                    # the same place from another side
        point = np.array([row["pixel"]], float) + .5
        i = fit.regions.names.index(row["part"]) if row["kind"] == "beside" else None
        mask = lambda labels: labels >= 0 if i is None else labels == i
        current = depth_at(mask(own[row["view"]]), point)
        moved = []
        for size in rows:
            if size["part"] != row["part"]:
                continue
            bodies = fit.bodies(changed(fit.form, [size], [2 / shot.cam.scale]), [size["part"]])
            if bodies is not None:
                seen = fit.owners(bodies, [row["view"]])[row["view"]]
                move = depth_at(mask(seen), point) - current
                if abs(move[0]) > .5:
                    moved.append(size["field"])
        offset = {"missing": "is missing", "extra": "too much", "beside": f"off at its border with {row.get('taken_by')}"}
        what = f"{row['mm']} mm {offset[row['kind']]} over {row['long_mm']} mm"
        why = (f"the fit left this difference even though these fields move the border: {', '.join(moved[:3])}" if moved else
               "no tested size of this part moved this border")
        out.append({"part": row["part"], "view": row["view"], "pixel": row["pixel"], "kind": row["kind"], "what": what, "why": why})
        if len(out) == 4:
            break
    return [{k: v for k, v in o.items() if k != "kind"} for o in out]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("form", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="the corrected form; beside the first one if that names files of its own")
    parser.add_argument("--sheet", type=Path, help="this sheet_views.json instead of the one named in the form")
    parser.add_argument("--only", action="append", help="correct this part alone; repeat for more")
    parser.add_argument("--hold", action="append", help="hold back this view; repeat for more")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--minutes", type=float, default=20., help="end with the best sizes found by then")
    args = parser.parse_args(argv)
    form_views.keep_memory()
    try:
        began = time.monotonic()
        unused(args.out)
        form, folder, sheet = read(args.form, args.sheet)
        if args.out.resolve().parent != args.form.resolve().parent and any(f'"{k}": ' in json.dumps(form["parts"]) for k in ("file", "evidence")):
            raise FormError("form", "--out", "the corrected form would lose the way to its scripts", f"a file in {args.form.parent}")
        new, result = fitted(form, folder, sheet, only=args.only, hold=args.hold, rounds=args.rounds, minutes=args.minutes)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(written({**new, "sheet": os.path.relpath(sheet, args.out.parent)}))
        result.update(form=str(args.out), seconds=round(time.monotonic() - began, 1))
    except FormError as e:
        print(json.dumps(told(e)))
        return 1
    except (OSError, ValueError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps(result, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
