"""Fill in a first form from a sheet of pictures: parts by material and outline, a kind for each, and short questions where in doubt.

    python form_propose.py SHEET/sheet_views.json --out FORM.json
    python form_propose.py SHEET/sheet_views.json --out FORM.json --answer 1=B --answer 2=no

Every question is answered by one look at its tile in questions.jpg. Answers count for the same --out file, and earlier ones are kept.
Each kind was built and held against the pictures before it was chosen. Parts that show no border of colour or outline stay one part.
A small patch that no solid follows can count as a mark on its neighbour. Larger mismatches appear under `several` for review."""
import argparse
import heapq
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from skimage.measure import find_contours

from workbench.output_paths import proposal_files, unused
from capabilities.retexture.raster import nearest_faces
from workbench import form_evidence, form_shapes, form_views
from workbench.form import SCHEMA, FormError, check, told, written
from workbench.inside import assemble

MOST, LOST = 12, 35.                                   # parts in a first form; percent off above which no solid follows a piece


def axial_views(shots, axis):
    """Whole orthographic views facing either end of the given axis."""
    return [n for n, shot in shots.items()
            if shot.whole and shot.cam.distance is None and abs(shot.cam.back[axis]) > .999]


def colour_features(colours):
    """Use linear RGB proportions for coloured surfaces and lightness for neutral ones."""
    lab = np.asarray(colours / form_views.LAB_WEIGHT, dtype=np.float32)
    rgb = cv2.cvtColor(lab[:, None, :], cv2.COLOR_Lab2LRGB)[:, 0]
    total = rgb.sum(1, keepdims=True)
    ratios = (rgb + 1e-4) / (total + 3e-4)
    saturation = np.ptp(ratios, axis=1)
    lightness = lab[:, 0] * (.10 + .40 * np.exp(-10 * saturation))
    return np.column_stack((lightness, 60 * ratios))


def materials(made, sizes, apart=9., most=7):
    """Colour centres over all patches of all pictures, in Lab. Alike ones are joined, rare ones dropped."""
    colour = np.concatenate([m[1] for m in made.values()])
    feature = colour_features(colour)
    weight = np.concatenate(sizes)
    rng = np.random.default_rng(0)
    first = int((weight * np.linalg.norm(feature - feature.mean(0), axis=1)).argmax())
    centre = feature[[first]]
    own = np.zeros(len(colour), int)
    while len(centre) < most:
        far = np.linalg.norm(feature[:, None] - centre, axis=2).min(1)
        chance = weight * far ** 2
        if chance.sum() <= 1e-12:
            break
        centre = np.vstack((centre, feature[rng.choice(len(colour), p=chance / chance.sum())]))
    for iteration in range(40):
        next_own = np.linalg.norm(feature[:, None] - centre, axis=2).argmin(1)
        if iteration and np.array_equal(own, next_own):
            break
        own = next_own
        centre = np.stack([np.average(feature[own == k], axis=0, weights=weight[own == k]) if (own == k).any() else centre[k] for k in range(len(centre))])
    share = np.bincount(own, weight, len(centre)) / weight.sum()
    keep = np.flatnonzero(share > 0)
    centre = np.stack([np.average(colour[own == k], axis=0, weights=weight[own == k]) for k in keep])
    share = share[keep]
    while len(centre) > 1:
        metric = colour_features(centre)
        gap = np.linalg.norm(metric[:, None] - metric, axis=2) + np.eye(len(centre)) * 1e9
        gap = np.where((np.minimum.outer(share, share) < .01), gap * .5, gap)
        i, j = np.unravel_index(gap.argmin(), gap.shape)
        if gap[i, j] >= apart:
            break
        centre[i] = np.average(centre[[i, j]], axis=0, weights=share[[i, j]] + 1e-9)
        share[i] += share[j]
        centre, share = np.delete(centre, j, 0), np.delete(share, j)
    return centre


def coloured(made, centre):
    """The material of every pixel in one picture."""
    patch, mean, pairs, shared = made
    far = np.linalg.norm(colour_features(mean)[:, None] - colour_features(centre), axis=2)
    cost = np.minimum(far / 8, 3.)
    label = form_views.cut_apart(cost, pairs, .55 * shared, cost.argmin(1)) if len(centre) > 1 else np.zeros(len(mean), int)
    return np.where(patch >= 0, label[patch], -1)


class Surface:
    """The space that fills all outlines, divided among parts."""

    def __init__(self, sheet):
        self.doc, self.shots = form_views.shots_of(sheet)
        self.points, self.faces = form_views.hull(self.doc, sheet)
        p = self.points[self.faces]
        way = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        self.area = np.linalg.norm(way, axis=1) / 2
        self.way, self.middle = way / np.maximum(2 * self.area, 1e-12)[:, None], p.mean(1)
        self.ids = {}
        for name, shot in self.shots.items():
            xy, depth = shot.cam.project(self.points)
            self.ids[name] = nearest_faces(xy, self.faces, depth, shot.cam.size)
        edge = np.sort(np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]]), 1)
        face = np.tile(np.arange(len(self.faces)), 3)
        order = np.lexsort(edge.T)
        same = (edge[order][1:] == edge[order][:-1]).all(1)
        self.pairs = np.stack([face[order][:-1][same], face[order][1:][same]], 1)
        self.size = float(np.ptp(self.points, axis=0).max())

    def spread(self, kinds, count):
        """The material of each face from all pictures, evened out over the surface."""
        votes = np.zeros((len(self.faces), count))
        for name, label in kinds.items():
            shot, face = self.shots[name], self.ids[name]
            hit = (face >= 0) & (label >= 0)
            np.add.at(votes, (face[hit], label[hit]), np.abs(self.way[face[hit]] @ shot.cam.back) ** 2 * (1. if shot.whole else .05))
        n = len(self.faces)
        i, j = self.pairs.T
        link = sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        votes /= np.maximum(votes.sum(1, keepdims=True), 1.)
        for _ in range(14):
            votes = (votes + .8 * (link @ votes)) / 2
        return votes.argmax(1)

    def pieces(self, kind, least=.004):
        """Connected areas of one material. Tiny ones go to the neighbour with the longest border, the smallest first."""
        i, j = self.pairs.T
        same = kind[i] == kind[j]
        _, first = connected_components(sparse.coo_matrix((np.ones(same.sum()), (i[same], j[same])), shape=(len(kind),) * 2), directed=False)
        whole, count = self.area.sum(), first.max() + 1
        size, tone = np.bincount(first, self.area) / whole, np.zeros(count, kind.dtype)
        tone[first] = kind
        middle = np.stack([np.bincount(first, self.area * c) for c in self.middle.T], 1) / np.maximum(size * whole, 1e-12)[:, None]
        borders = [{} for _ in range(count)]                # area: how many faces it shares with each neighbour
        for a, b in zip(first[i[~same]].tolist(), first[j[~same]].tolist()):
            borders[a][b] = borders[a].get(b, 0) + 1
            borders[b][a] = borders[b].get(a, 0) + 1
        into, left = np.arange(count), set(range(count))

        def join(a, b):
            """Area a becomes a part of b."""
            middle[b] = (middle[a] * size[a] + middle[b] * size[b]) / max(size[a] + size[b], 1e-12)
            size[b] += size[a]
            into[a] = b
            left.discard(a)
            for c, n in borders[a].items():
                borders[c].pop(a, None)
                if c != b:
                    borders[b][c] = borders[c][b] = borders[b].get(c, 0) + n
            borders[a] = {}
        waiting = [(size[k], k) for k in range(count) if size[k] < least]
        heapq.heapify(waiting)
        while waiting and len(left) > 1:
            was, k = heapq.heappop(waiting)
            if k not in left or was != size[k]:
                continue
            if borders[k]:
                to = max(borders[k], key=borders[k].get)
            else:                                           # a loose crumb of the filled space
                rest = np.array(sorted(left - {k}))
                to = int(rest[np.linalg.norm(middle[rest] - middle[k], axis=1).argmin()])
            join(k, to)
            for c in [c for c in borders[to] if tone[c] == tone[to]]:      # the crumb lay between two areas of one material
                join(c, to)
            if size[to] < least:
                heapq.heappush(waiting, (size[to], to))
        for k in range(count):
            while into[into[k]] != into[k]:
                into[k] = into[into[k]]
        own = np.unique(into[first], return_inverse=True)[1].reshape(-1)
        return own, tone[into[first]]

    def box(self, own, k):
        p = self.points[np.unique(self.faces[own == k])]
        return p.min(0), p.max(0)

    def steps(self, own, k):
        """Heights along z, x and y where a piece suddenly gets wider or narrower in every straight view that shows it."""
        low, high = self.box(own, k)
        out = []
        for axis in range(3):
            long = high[axis] - low[axis]
            views = [n for n, s in self.shots.items() if s.whole and np.abs(s.cam.back).max() > .999 and abs(s.cam.back[axis]) < .01]
            found = []
            for name in views[:4]:
                shot = self.shots[name]
                mask = np.isin(self.ids[name], np.flatnonzero(own == k)) & shot.solid
                up = abs(shot.cam.up[axis]) > .9
                width = (mask.sum(1) if up else mask.sum(0)) / shot.cam.scale
                place = shot.flat(np.stack([np.full(len(width), .5), np.arange(len(width)) + .5] if up else [np.arange(len(width)) + .5, np.full(len(width), .5)], 1))[:, 1 if up else 0]
                place = place * np.sign((shot.cam.up if up else shot.cam.right)[axis])
                order = np.argsort(place)
                place, width = place[order], ndimage.median_filter(width[order], 3)
                near = max(2, int(.012 * long * shot.cam.scale))
                jump = np.abs(width[2 * near:] - width[:-2 * near])
                at = place[near:-near]
                top = (jump == ndimage.maximum_filter1d(jump, 4 * near + 1)) & (jump > .1 * width.max()) & (at > low[axis] + .05 * long) & (at < high[axis] - .05 * long)
                found.append([(float(a), float(j / width.max())) for a, j in zip(at[top], jump[top])])
            if len(found) < 2:
                continue
            for a, j in found[0]:
                close = [min(((abs(a - b), b, q) for b, q in f), default=(9e9, 0, 0)) for f in found[1:]]
                if all(c[0] < .02 * long + 1 for c in close):
                    out.append((min([j, *(c[2] for c in close)]), axis, float(np.mean([a, *(c[1] for c in close)]))))
        return sorted(out, reverse=True)


def spots(mask, most=3):
    """Pixels deep inside a mask, far from each other."""
    deep, out = form_views.inside(mask), []
    deep[[0, -1]], deep[:, [0, -1]] = 0, 0
    first = deep.max()
    ys, xs = np.mgrid[:mask.shape[0], :mask.shape[1]]
    while len(out) < most and deep.max() > max(min(2.2, .5 * first), .45 * first):
        y, x = np.unravel_index(deep.argmax(), deep.shape)
        out.append([int(x), int(y)])
        deep = np.where(np.hypot(xs - x, ys - y) < 5 * deep[y, x], 0, deep)
    return out


def colour_name(lab):
    l, a, b = lab / form_views.LAB_WEIGHT
    strong = np.hypot(a, b)
    if strong < 9:
        return "dark" if l < 35 else "grey" if l < 75 else "light"
    angle = np.degrees(np.arctan2(b, a)) % 360
    return next(n for limit, n in ((40, "red"), (78, "brown" if l < 60 else "orange"), (110, "yellow"), (190, "green"), (290, "blue"), (361, "violet")) if angle < limit)


def hexed(lab):
    rgb = cv2.cvtColor(np.array([[lab / form_views.LAB_WEIGHT]], np.float32), cv2.COLOR_LAB2RGB)[0, 0]
    return "#%02x%02x%02x" % tuple(int(np.clip(c, 0, 1) * 255) for c in rgb)


def box_bounds(shots, masks):
    """Estimate a rectangular envelope from end and side views."""
    estimates = [[], [], []]
    for name, mask in masks.items():
        shot = shots[name]
        if not shot.whole or shot.cam.distance or abs(shot.cam.back).max() < .999:
            continue
        labels, n = ndimage.label(mask)
        if not n:
            continue
        sizes = np.bincount(labels.ravel())[1:]
        mask = ndimage.binary_fill_holes(labels == 1 + sizes.argmax())
        y, x = np.nonzero(mask)
        if min(np.ptp(x), np.ptp(y)) < 2 or len(x) < .75 * (np.ptp(x) + 1) * (np.ptp(y) + 1):
            continue
        uv = shot.flat(np.column_stack([x + .5, y + .5]))
        for values, direction in zip(uv.T, (shot.cam.right, shot.cam.up)):
            axis = int(abs(direction).argmax())
            if abs(direction[axis]) < .999:
                continue
            limits = np.quantile(values * direction[axis], [.005, .995]) + np.array([-.5, .5]) / shot.cam.scale
            estimates[axis].append((limits, name))
    if any(not e for e in estimates):
        return None
    limits = np.asarray([np.median([x for x, _ in e], axis=0) for e in estimates]).T
    return limits, estimates[0][0][1]


def opening_contours(shot, part, bounds, axis):
    """Sky enclosed by the object and bounded primarily by this part."""
    basis = form_shapes.frame(np.eye(3)[axis])
    corners = np.array(np.meshgrid(*bounds.T)).reshape(3, -1).T
    projected = shot.cam.project(corners)[0]
    low, high = projected.min(0), projected.max(0)
    holes, n = ndimage.label(ndimage.binary_fill_holes(shot.solid) & ~shot.solid)
    openings = []
    for i, section in enumerate(ndimage.find_objects(holes), 1):
        if section is None:
            continue
        if (np.array([section[1].start, section[0].start]) < low - 1).any() or (
                np.array([section[1].stop, section[0].stop]) > high + 1).any():
            continue
        inner = holes[section] == i
        if inner.sum() < 12:
            continue
        crop = (slice(max(0, section[0].start - 3), section[0].stop + 3),
                slice(max(0, section[1].start - 3), section[1].stop + 3))
        local = holes[crop] == i
        rim = ndimage.binary_dilation(local, iterations=3) & ~local & shot.solid[crop]
        if not rim.any() or part[crop][rim].mean() < .55:
            continue
        if hasattr(shot, "measured") and shot.measured[crop][rim].mean() < .75:
            continue
        # Recover the half-alpha edge from this particular opening.
        field = np.where(ndimage.binary_dilation(local), 1 - shot.alpha[crop], 0)
        lines = find_contours(np.pad(field, 1), .5)
        if not lines:
            continue
        line = max(lines, key=len)[:-1, ::-1] - .5 + [crop[1].start, crop[0].start]
        polygon = shot.cam.on_plane(line, np.zeros(3), basis[:, 2]) @ basis[:, :2]
        if len(polygon) >= 5:
            openings.append((polygon.mean(0), polygon))
    return openings


def opening_cuts(shots, masks, bounds):
    """Use opposite views to distinguish projected through-openings from material patches."""
    cuts = []
    for axis in range(3):
        views = axial_views(shots, axis)
        for first in views:
            other = form_views.opposite(shots[first], shots)
            if other is None or other.name not in views or first >= other.name:
                continue
            openings = opening_contours(shots[first], masks[first], bounds, axis)
            repeats = opening_contours(other, masks[other.name], bounds, axis)
            for centre, ring in openings:
                radius = float(np.median(np.linalg.norm(ring - centre, axis=1)))
                pixel = 1 / shots[first].cam.scale
                matches = [(np.linalg.norm(c - centre), copy) for c, copy in repeats]
                if not matches:
                    continue
                distance, repeat = min(matches, key=lambda item: item[0])
                radii = np.linalg.norm(repeat - repeat.mean(0), axis=1)
                if distance > max(1.5 * pixel, .15 * radius) or abs(np.median(radii) - radius) > 1.6 * pixel:
                    continue
                spread = np.ptp(np.quantile(np.linalg.norm(ring - centre, axis=1), [.1, .9]))
                basis = form_shapes.frame(np.eye(3)[axis])
                poly = cv2.approxPolyDP(ring.astype("f4")[:, None], .35 * pixel, True)[:, 0].astype(float)
                rect = cv2.boxPoints(cv2.minAreaRect(ring.astype("f4")))
                back_rect = cv2.boxPoints(cv2.minAreaRect(repeat.astype("f4")))
                if abs(form_shapes.polygon_area(ring)) > .94 * abs(form_shapes.polygon_area(rect)) and (
                        abs(form_shapes.polygon_area(repeat)) > .94 * abs(form_shapes.polygon_area(back_rect))):
                    poly = rect
                if form_shapes.polygon_area(poly) < 0:
                    poly = poly[::-1]
                outline = {"points": np.round(poly, 4).tolist()}
                row = {"kind": "plate", "axis": "xyz"[axis],
                       "span": (bounds[:, axis] + np.array([-1., 1.]) * max(.5, 2 * pixel)).round(4).tolist(),
                       "from": {"*": first}}
                if spread < max(.8 * pixel, .10 * radius) and np.ptp(np.quantile(radii, [.1, .9])) < max(.8 * pixel, .10 * radius):
                    outline = {"circle": round((radius + float(np.median(radii))) / 2, 4)}
                    row["at"] = ((centre + repeat.mean(0)) / 2 @ basis[:, :2].T).round(4).tolist()
                cuts.append({**row, "outline": outline})
            break
    return cuts


def tilted_candidate(shots, masks, initial):
    found = form_evidence.axis_from_views(shots, masks, initial)
    if found is None:
        return None
    axis, centre, info = found
    if abs(axis).max() > .999:
        return None
    ends, source = [], info["views"][0]
    for name in info["views"]:
        shot = shots[name]
        projection = np.array([axis @ shot.cam.right, axis @ shot.cam.up])
        length = np.linalg.norm(projection)
        if length < .65:
            continue
        u = projection / length
        v = np.array([-u[1], u[0]])
        y, x = np.nonzero(masks[name])
        world = shot.flat(np.column_stack([x + .5, y + .5]))
        centre2 = np.array([centre @ shot.cam.right, centre @ shot.cam.up])
        across = (world - centre2) @ v
        lo, hi = np.quantile((world - centre2) @ u, [.001, .999])
        radius = (np.ptp(np.quantile(across, [.004, .996])) + 1 / shot.cam.scale) / 2
        offset = radius * abs(axis @ shot.cam.back) - .5 / shot.cam.scale
        ends.append([radius, (lo + offset) / length, (hi - offset) / length])
    if len(ends) < 2:
        return None
    r, lo, hi = np.median(ends, axis=0)
    if hi - lo < 4 * r:
        return None
    return {"kind": "turned", "axis": axis.round(7).tolist(), "at": centre.round(4).tolist(),
            "profile": np.round([[r, lo], [r, hi]], 4).tolist(), "from": {"*": source}}


def choices(name, points, regions):
    """Every kind worth a try for a part with these points on its surface: (word for it, row)."""
    low, high = points.min(0), points.max(0)
    size, middle, out = high - low, (low + high) / 2, []

    def centre(a):
        """The middle of the part along an axis: that of most slices, so that a knob on one side does not move it."""
        slices = [points[(points[:, a] >= s) & (points[:, a] <= e)] for s, e in zip(np.linspace(low[a], high[a], 25)[:-1], np.linspace(low[a], high[a], 25)[1:])]
        return np.median([(s.min(0) + s.max(0)) / 2 for s in slices if len(s) > 2] or [middle], axis=0)
    shows = {n for n, s in regions.shots.items() if s.whole and (regions.label[n] == regions.names.index(name)).any()}
    straight = lambda axis: [v for v in axial_views(regions.shots, axis) if v in shows]
    word = "xyz"
    masks = {n: regions.label[n] == regions.names.index(name) for n in regions.shots}
    if tilted := tilted_candidate(regions.shots, masks, np.eye(3)[int(size.argmax())]):
        out.append(("round", tilted))
    if measured := box_bounds(regions.shots, masks):
        bounds, source = measured
        seen = {"kind": "box", "size": (bounds[1] - bounds[0]).round(4).tolist(),
                "at": bounds.mean(0).round(4).tolist(), "from": {"*": source}}
        if cuts := opening_cuts(regions.shots, masks, bounds):
            out.append(("bored", {**seen, "cut": cuts}))
        else:
            out.append(("block", seen))
    if (rough := getattr(regions, "rough", None)) is not None:
        vertices, radius = rough
        close = vertices[((vertices >= low - radius) & (vertices <= high + radius)).all(1)]
        if len(close) >= 8 and (np.ptp(close, axis=0) > 0).all():
            bounds = np.array([close.min(0), close.max(0)])
            if measured is not None:
                bounds = np.clip(measured[0], bounds - radius, bounds + radius)
            if (np.diff(bounds, axis=0) > 0).all():
                row = {"kind": "box", "size": (bounds[1] - bounds[0]).round(4).tolist(),
                       "at": bounds.mean(0).round(4).tolist(), "from": {"*": measured[1] if measured else "assumed"},
                       "note": "The registered rough mesh supplied the search bounds for these dimensions."}
                if cuts := opening_cuts(regions.shots, masks, bounds):
                    row["cut"] = cuts
                out.insert(0, ("bored" if cuts else "block", row))
    for a in np.argsort(-size):
        others = [b for b in range(3) if b != a]
        if min(size[others]) > .55 * max(size[others]):
            mid = centre(a)
            view = next((v for b in others for v in straight(b)), None)
            if view:
                at = [round(float(mid[b]), 2) if b != a else 0 for b in range(3)]
                out.append(("round", {"kind": "turned", "axis": word[a], "at": at, "profile": {"view": view}, "from": {"at": view}}))
    for a in np.argsort(size)[:2]:
        face, edges = straight(a), [straight(b)[0] for b in range(3) if b != a and straight(b)]
        if face and edges:
            out.append(("flat", {"kind": "plate", "outline": {"view": face[0]}, "faces": {"views": edges}}))
            if len(edges) > 1 and size[a] <= .45 * min(size[b] for b in range(3) if a != b):
                out.append(("flat", {"kind": "plate", "outline": {"view": face[0]},
                                     "span": [round(float(low[a]), 4), round(float(high[a]), 4)],
                                     "from": {"span": edges[0]}}))
    a = int(size.argmax())
    if size[a] > 1.8 * np.sort(size)[1]:
        along = [n for n in regions.shots if n in shows and abs(regions.shots[n].cam.back[a]) < .02]
        if len(along) >= 2:
            pick, ways = [], []
            for n in along:                             # one picture for each direction
                back = regions.shots[n].cam.back
                if all(abs(back @ w) < .98 for w in ways):
                    pick.append(n)
                    ways.append(back)
            if len(pick) >= 2:
                out.append(("long", {"kind": "sections", "axis": word[a], "stations": {"views": pick[:4], "count": 60}}))
    for a in np.argsort(size)[:1]:
        for view in straight(a)[:1]:
            line, wide = form_shapes.middle_line(regions.field(name, view))
            if line is not None and np.linalg.norm(np.diff(line, axis=0), axis=1).sum() > 6 * 2 * np.median(wide):
                out.append(("bent", {"kind": "tube", "path": {"view": view, "plane": [round(float(c), 2) for c in middle]}, "radius": {"view": view}}))
    if len(shows) >= 3:
        out.append(("irregular", {"kind": "carved"}))
    return out


EXTRA = {"round": 0., "block": 0., "bored": -.2, "flat": .4, "bent": .5, "long": .6, "irregular": 1.8}


def misfit(body, name, regions):
    """How far a part alone is from its own places in the pictures, in percent of them."""
    from workbench.form_fit import Drawn
    from workbench.form_measure import owners
    drawn = Drawn({name: body})
    own = owners(drawn, regions, [n for n, s in regions.shots.items() if s.whole])
    wrong = []
    for n, got in own.items():
        mask = regions.mask(name, n)
        area = (mask == 255).sum()
        if area >= 30:
            wrong.append(100 * float((((mask == 255) & (got < 0)) | ((mask == 0) & (got >= 0))).sum() / area))
    return float(np.mean(wrong)) if wrong else 100.


class Proposal:
    def __init__(self, sheet, out, answers=None, *, rough=None, clean=False):
        self.sheet, self.out, self.answers = Path(sheet), Path(out), answers or {}
        self.questions, self.bodies, self.surface = [], {}, Surface(sheet)
        self.rough, self.clean, self.ranked, self.rejected = rough, clean, {}, {}
        self.unconfirmed, self.worst_outline, self.dimensions = {}, None, {}

    def ask(self, key, text, allowed, usual, doubt, tiles):
        """A question with its usual answer. What is already answered is not asked again."""
        if key in self.answers:
            return self.answers[key]
        self.questions.append({"key": key, "text": text, "answers": allowed, "assumed": usual, "doubt": doubt, "tiles": tiles})
        return usual

    def parts(self):
        """Pieces of the surface that will be parts, with their material."""
        surf = self.surface
        made = {n: form_views.pieces(s) for n, s in surf.shots.items()}
        sizes = [np.bincount(m[0][m[0] >= 0], minlength=len(m[1])) / surf.shots[n].cam.scale ** 2 * (1. if surf.shots[n].whole else .05) for n, m in made.items()]
        self.centre = materials(made, sizes)
        kind, least = surf.spread({n: coloured(m, self.centre) for n, m in made.items()}, len(self.centre)), .004
        own, kind = surf.pieces(kind, least)
        while own.max() >= MOST:                        # dirt and worn paint: the smallest go to their neighbours
            least *= 1.4
            own, kind = surf.pieces(kind, least)
        # A step in the outline is a likely seam.
        for k in range(own.max() + 1):
            low, high = surf.box(own, k)
            for strength, axis, at in surf.steps(own, k)[:3]:
                here = own == k
                sides = here & (surf.middle[:, axis] > at)
                if min(surf.area[sides].sum(), surf.area[here & ~sides].sum()) < .03 * surf.area.sum():
                    continue
                side = axial_views(surf.shots, 1 if axis != 1 else 0)
                if not side:
                    continue
                view = side[0]
                if self.ask(f"seam:{'xyz'[axis]}:{at:.0f}", "Does a new part begin at the line?", ["yes", "no"], "no", surf.area[here].sum() / surf.area.sum() * (1 - abs(strength - .3)),
                            [(view, self.line(view, axis, at), None)]) == "yes":
                    own = np.where(sides, own.max() + 1, own)
        # A piece of the same material in line with a long one, on the other side of a third part, may be its other end.
        count = own.max() + 1
        for k in range(count):
            for m in range(count):
                if k == m or not (own == k).any() or not (own == m).any() or surf.area[own == k].sum() < surf.area[own == m].sum():
                    continue
                if kind[own == k][0] != kind[own == m][0]:
                    continue
                (a, b), (c, d) = surf.box(own, k), surf.box(own, m)
                axis = int((b - a).argmax())
                rest = [i for i in range(3) if i != axis]
                wide = (b - a)[rest] * .25
                outside = c[axis] > b[axis] - .02 * surf.size or d[axis] < a[axis] + .02 * surf.size
                if outside and (c[rest] > a[rest] - wide).all() and (d[rest] < b[rest] + wide).all() and (b - a)[axis] > 1.5 * (b - a)[rest].max():
                    view = next((n for n in surf.shots if (np.isin(surf.ids[n], np.flatnonzero(own == m))).sum() > 25), None)
                    if view is None:
                        continue
                    if self.ask(f"through:{k}:{m}", "Is the red piece the other end of the blue one, which runs through the part between them?", ["yes", "no"], "yes", surf.area[own == m].sum() / surf.area.sum() + .1,
                                [(view, self.rim(view, own == m), self.rim(view, own == k))]) == "yes":
                        own = np.where(own == m, k, own)
        ids = [k for k in np.unique(own) if (own == k).any()]
        ids.sort(key=lambda k: -surf.area[own == k].sum())
        return own, kind, ids

    def rim(self, view, faces):
        mask = np.isin(self.surface.ids[view], np.flatnonzero(faces))
        return [line for _, line in form_views.contours(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), .7))]

    def line(self, view, axis, at):
        shot = self.surface.shots[view]
        low, high = self.surface.points.min(0), self.surface.points.max(0)
        ends = np.stack([low, high])
        ends[:, axis] = at
        return [shot.cam.project(ends)[0]]

    def form(self):
        own, kind, ids = self.parts()
        found = self.filled(own, kind, ids, {})
        marks = [k for k, f in zip(ids, found[2]) if f and f["off_pct"] > LOST and self.surface.area[own == k].sum() < .06 * self.surface.area.sum()]
        if marks and len(marks) < len(ids):
            i, j = self.surface.pairs.T
            for k in sorted(marks, key=lambda k: self.surface.area[own == k].sum()):
                side = np.r_[own[j][(own[i] == k) & (own[j] != k)], own[i][(own[j] == k) & (own[i] != k)]]
                if len(side):
                    own = np.where(own == k, np.bincount(side).argmax(), own)
            kept = {k: f["tried"] for k, f in zip(ids, found[2]) if f and k not in marks and f["off_pct"] < 3}
            ids = [k for k in ids if (own == k).any()]
            self.questions = [q for q in self.questions if not q["key"].startswith("kind:")]
            self.bodies = {}
            self.unconfirmed = {}
            found = self.filled(own, kind, ids, kept)
        form, fits, _ = found
        return form, fits

    def filled(self, own, kind, ids, known):
        """(form, {part: what was found}, the same in the order of `ids`)."""
        surf = self.surface
        used = sorted({int(kind[own == k][0]) for k in ids})
        words, looks = {}, {}
        for m in used:
            word = colour_name(self.centre[m])
            words[m] = word if word not in words.values() else f"{word}_{sum(w.startswith(word) for w in words.values()) + 1}"
            looks[words[m]] = {"kind": "plastic", "color": hexed(self.centre[m]), "rough": .6}
        parts, count = [], {}
        for k in ids:
            word = words[int(kind[own == k][0])]
            count[word] = count.get(word, 0) + 1
            seen = {}
            for n, shot in surf.shots.items():
                mask = np.isin(surf.ids[n], np.flatnonzero(own == k)) & shot.solid
                if mask.any() and (at := spots(mask)):
                    seen[n] = at
            parts.append({"name": f"{word}_{count[word]}", "kind": "carved", "material": word, "seen": seen})
        names = [p["name"] for p in parts]
        # What holds a part: the neighbour with the longest border, towards the one with most neighbours.
        i, j = surf.pairs.T
        place = {k: n for n, k in enumerate(ids)}
        touching = np.zeros((len(ids),) * 2)
        for a, b in zip(own[i], own[j]):
            if a != b:
                touching[place[a], place[b]] += 1
                touching[place[b], place[a]] += 1
        size = np.array([surf.area[own == k].sum() for k in ids])
        root = int(((touching > 0).sum(1) + size / size.max()).argmax())
        done = {root}
        while len(done) < len(ids):
            rest = [n for n in range(len(ids)) if n not in done]
            n, m = max(((n, m) for n in rest for m in done), key=lambda q: touching[q])
            parts[n]["joint"] = {"with": names[m], "how": "fixed"}
            done.add(n)
        parts = [parts[root], *(p for n, p in enumerate(parts) if n != root)]
        form = {"schema": SCHEMA, "name": self.sheet.parent.name.replace("-", "_"), "sheet": os.path.relpath(self.sheet, self.out.parent), "materials": looks, "parts": parts}
        regions = form_views.Regions(form, self.sheet)
        form_evidence.photo_evidence(self.sheet, regions.shots)
        regions.rough = self.rough
        boxes = {names[n]: surf.box(own, k) for n, k in enumerate(ids)}
        fits, which = {}, dict(zip(names, ids))
        for part in parts:
            fits[part["name"]] = self.choose(part, surf.points[np.unique(surf.faces[own == which[part["name"]]])], form, regions, known.get(which[part["name"]]))
        self.validate(form, regions, fits)
        by_id = [dict(fits[n]) if fits[n] else None for n in names]
        self.twins(form, boxes, regions, fits)
        self.overlaps(form)
        return form, fits, by_id

    def choose(self, part, points, form, regions, known=None):
        """Builds the part in every likely kind, or in the `known` one alone, and keeps the simplest that meets the pictures."""
        tried = []
        for word, row in [c for c in choices(part["name"], points, regions) if known in (None, c[0])]:
            if getattr(self, "clean", False) and (word == "irregular" or "faces" in row):
                continue
            trial = {"name": part["name"], "material": part["material"], "seen": part["seen"], **row}
            wrong, body = self.built(trial, form, regions)
            if body is not None:
                tried.append((wrong + EXTRA[word], wrong, word, row, body))
        if not tried:
            part.update(kind="carved")
            return {"kind": "carved", "off_pct": 100., "tried": None}
        tried.sort(key=lambda t: t[0])
        if tried[0][1] > LOST:                          # nothing follows it: several parts, or a mark
            if hasattr(self, "unconfirmed"):
                self.unconfirmed[part["name"]] = tried[0][-1]
            part.update(kind="carved")
            return {"kind": "carved", "off_pct": round(tried[0][1], 2), "tried": None}
        best = tried[0]
        if best[2] == "flat":
            best = next((t for t in tried if t[2] == "bored" and t[1] <= best[1] + 1.5), best)
        second = next((t for t in tried if t[2] != best[2] and t[2] != "irregular"), None)
        if second and best[2] != "irregular" and second[0] - best[0] < 1.:
            words = {"round": "turned, round all the way", "block": "a rectangular block", "bored": "a rectangular block with cuts",
                     "flat": "cut from a flat piece with an even edge", "long": "long, with a cross section that changes", "bent": "a bent rod or strap of even width"}
            view = max(part["seen"], key=lambda v: (regions.shots[v].whole, (regions.label[v] == regions.names.index(part["name"])).sum()))
            mask = regions.label[view] == regions.names.index(part["name"])
            said = self.ask(f"kind:{part['name']}", f"The red part {part['name']}: is it (A) {words[best[2]]} or (B) {words[second[2]]}?", ["A", "B"], "A", .3,
                            [(view, [l for _, l in form_views.contours(cv2.GaussianBlur(mask.astype(np.float32), (0, 0), .7))], None)])
            if said == "B":
                best = second
        _, wrong, word, row, body = best
        part.update(row)
        if part["kind"] != "carved" and not getattr(self, "clean", False):
            less, cut = self.built({**part, "trim": "all"}, form, regions)
            if less < wrong - .25:
                part["trim"], wrong, body = "all", less, cut
        self.bodies[part["name"]] = body
        if hasattr(self, "ranked"):
            self.ranked[part["name"]] = [t for t in tried if t is not best and t[1] <= LOST]
        return {"kind": part["kind"], "off_pct": round(wrong, 2), "tried": word}

    def validate(self, form, regions, fits):
        """Try the next candidate when the first choice fails in the assembled views."""
        from workbench.form_fit import Drawn
        from workbench.form_measure import owners, share

        part_material = {part["name"]: part["material"] for part in form["parts"]}
        materials = np.asarray([*(part_material[n] for n in regions.names), ""])

        def measure(bodies):
            images = owners(Drawn(bodies), regions, views)
            losses = {}
            for i, n in enumerate(regions.names):
                errors = []
                typical = max((regions.label[v] == i).sum() for v in views)
                for v in views:
                    expected, actual = regions.label[v] == i, images[v] == i
                    sure = max(expected.sum(), actual.sum())
                    if sure >= max(40, typical * .18):
                        # The pixel identifies a visible material. It may not identify which of two matching parts covers it.
                        missed = expected & (materials[images[v]] != materials[i])
                        outside = actual & ~regions.shots[v].solid
                        errors.append(100. * (missed | outside).sum() / sure)
                losses[n] = float(np.mean(errors)) if errors else 100.
            return losses, share(regions, images)

        views = [n for n, shot in regions.shots.items() if shot.whole]
        sampled = {**getattr(self, "unconfirmed", {}), **self.bodies}
        if not sampled or not views:
            return
        losses, outline = measure(sampled)
        for part in form["parts"]:
            name = part["name"]
            worst = max(outline.values())
            if name not in self.bodies or losses[name] < 6 and worst <= 6:
                continue
            old = part["kind"]
            for _, off, word, row, body in self.ranked.get(name, ()):
                candidates = {**sampled, name: body}
                revised, other_outline = measure(candidates)
                helps_part = revised[name] + 1 < losses[name] and sum(revised.values()) < sum(losses.values())
                helps_worst = worst > 6 and max(other_outline.values()) < worst - .5 and revised[name] <= losses[name] + 1
                if helps_part or helps_worst:
                    for key in set(part) - {"name", "material", "seen", "joint"}:
                        del part[key]
                    part.update(row)
                    sampled, losses, outline = candidates, revised, other_outline
                    self.bodies[name] = body
                    fits[name] = {"kind": part["kind"], "off_pct": round(off, 2), "tried": word}
                    self.rejected[name] = {"kind": old, "replacement": part["kind"]}
                    break
        for name, loss in losses.items():
            fits[name]["assembled_off_pct"] = round(loss, 2)
        view = max(outline, key=outline.get)
        self.worst_outline = {"view": view, "error_pct": outline[view]}
        self.dimensions = {n: np.ptp(np.asarray(b.bounding_box()).reshape(2, 3), axis=0).round(4).tolist()
                           for n, b in sampled.items()}

    def built(self, trial, form, regions):
        """(misfit, body) of one part alone, or (100, None) where it cannot be made."""
        shop = form_shapes.Shop({**form, "parts": [{k: v for k, v in trial.items() if k != "joint"}]}, self.out.parent, regions)
        try:
            body = shop.part(trial["name"])
            return misfit(body, trial["name"], regions), body
        except (form_shapes.ShapeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            return 100., None

    def overlaps(self, form):
        """Where two parts take the same room, one gets a hole for the other: the flat or larger one for the rod or smaller one."""
        rod = ("turned", "sections", "tube")
        rows = [p for p in form["parts"] if self.bodies.get(p["name"]) is not None and p["kind"] != "copy"]
        for i, p in enumerate(rows):
            for q in rows[i + 1:]:
                a, b = self.bodies[p["name"]], self.bodies[q["name"]]
                if (a ^ b).volume() < .002 * min(a.volume(), b.volume()):
                    continue
                first = (p["kind"] in rod) - (q["kind"] in rod) or (a.volume() < b.volume()) - (a.volume() > b.volume())
                inner, outer = (p, q) if first > 0 else (q, p)
                outer.setdefault("cut", []).append({"part": inner["name"]})

    def twins(self, form, boxes, regions, fits):
        """Offer a mirrored copy when the solids and observed part agree."""
        taken = set()
        for i, p in enumerate(form["parts"]):
            for q in form["parts"][i + 1:]:
                names = p["name"], q["name"]
                if taken.intersection(names) or p["material"] != q["material"] or not all(self.bodies.get(n) is not None for n in names):
                    continue
                (a, b), (c, d) = (boxes[n] for n in names)
                for axis in (0, 1):
                    normal = np.eye(3)[axis]
                    flip = 1 - 2 * normal
                    e, f = np.minimum(a * flip, b * flip), np.maximum(a * flip, b * flip)
                    if np.abs(np.r_[e - c, f - d]).max() >= .05 * (b - a).max() + .01 * self.surface.size or a[axis] * b[axis] < 0:
                        continue
                    reflected = self.bodies[names[0]].mirror(tuple(normal))
                    other = self.bodies[names[1]]
                    overlap = (reflected ^ other).volume()
                    volume = reflected.volume() + other.volume()
                    if volume - 2 * overlap > .03 * (volume - overlap) or not q["seen"]:
                        continue
                    off = misfit(reflected, names[1], regions)
                    if off > fits[names[1]]["off_pct"] + 1:
                        continue
                    both = set(p["seen"]) & set(q["seen"])
                    if not both:
                        continue
                    view = max(sorted(both), key=lambda v: regions.shots[v].whole)
                    rims = [[line for _, line in form_views.contours(regions.field(n, view, False))] for n in names]
                    if not all(rims):
                        continue
                    word = "xyz"[axis]
                    if self.ask(f"mirror:{names[0]}:{names[1]}:{word}", f"Is the red part a mirror of the blue part across {word.upper()}?",
                                ["yes", "no"], "no", .3, [(view, rims[1], rims[0])]) != "yes":
                        continue
                    for key in set(q) - {"name", "material", "seen", "joint", "note", "flex", "sharp"}:
                        del q[key]
                    q.update(kind="copy", of=names[0], mirror={"across": word})
                    self.bodies[names[1]] = reflected
                    fits[names[1]] = {"kind": "copy", "of": names[0], "off_pct": round(off, 2)}
                    taken.update(names)
                    break

    def picture(self, questions, path, px=420):
        """One tile for each question: what it asks about in red, the other in blue."""
        tiles = []
        for n, q in enumerate(questions, 1):
            view, red, blue = q["tiles"][0]
            shot = self.surface.shots[view]
            tone = (shot.rgb * shot.alpha[..., None] + 236 * (1 - shot.alpha[..., None])).astype("u1")
            points = np.concatenate([*red, *(blue or [])])
            middle, half = (points.min(0) + points.max(0)) / 2, max(60, .62 * np.ptp(points, axis=0).max())
            box = tuple(int(v) for v in (middle[0] - half, middle[1] - half, middle[0] + half, middle[1] + half))
            tile = Image.new("RGB", (px, px + 18), (255,) * 3)
            tile.paste(Image.fromarray(tone).crop(box).resize((px, px), Image.Resampling.BICUBIC), (0, 18))
            draw = ImageDraw.Draw(tile)
            for lines, ink in ((blue or [], (20, 70, 255)), (red, (235, 0, 0))):
                for line in lines:
                    at = [((x - box[0]) * px / (2 * half), (y - box[1]) * px / (2 * half) + 18) for x, y in (line if len(line) == 2 else np.vstack((line, line[:1])))]
                    draw.line(at, fill=ink, width=2)
            draw.rectangle((0, 0, px, 17), fill=(255,) * 3)
            draw.text((3, 3), f"{n}. {view}", fill=(0, 0, 0))
            tiles.append(tile)
        if tiles:
            across = min(3, len(tiles))
            page = Image.new("RGB", (across * (px + 6), -(-len(tiles) // across) * (px + 24)), (255,) * 3)
            for i, t in enumerate(tiles):
                page.paste(t, (i % across * (px + 6), i // across * (px + 24)))
            page.save(path, quality=88)


def rough_input(path, uncertainty=None):
    """Read an optional registered rough mesh and its error allowance in mm."""
    path = Path(path)
    record = {}
    if path.suffix.lower() == ".json":
        record = json.loads(path.read_text())
        path = path.parent / (record.get("mesh") or record["shape"])
    uncertainty = record.get("uncertainty_mm") if uncertainty is None else uncertainty
    if uncertainty is None:
        raise ValueError("give --rough-uncertainty-mm or uncertainty_mm in the rough mesh record")
    error = np.broadcast_to(np.asarray(uncertainty, float), (3,))
    if not np.isfinite(error).all() or (error < 0).any():
        raise ValueError("rough uncertainty must be finite and nonnegative")
    vertices, _ = assemble.arrays(path)
    if "to_form_mm" in record:
        transform = np.asarray(record["to_form_mm"], float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all() or not np.allclose(transform[3], [0, 0, 0, 1]):
            raise ValueError("to_form_mm must be a finite affine 4 by 4 matrix")
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
    if len(vertices) < 8 or not np.isfinite(vertices).all():
        raise ValueError("the registered rough mesh has too few finite vertices")
    return vertices, error


def _inputs(sheet, rough):
    sheet = Path(sheet)
    yield sheet
    doc = json.loads(sheet.read_text())
    for view in doc["views"]:
        image = sheet.parent / view["image"]
        yield image
        yield image.with_suffix(".from.png")
    for detail in doc.get("details", ()):
        for role in ("standard", "low_side"):
            yield sheet.parent / detail[role]
    if rough is not None:
        rough = Path(rough)
        yield rough
        if rough.suffix.lower() == ".json":
            record = json.loads(rough.read_text())
            yield rough.parent / (record.get("mesh") or record["shape"])


def propose(sheet, out, answers=None, most=6, *, rough=None, uncertainty=None, clean=False):
    """Write a first form and its questions. `answers` maps a question's number in the last run to its answer."""
    began, out = time.monotonic(), Path(out)
    notes = out.with_name(out.stem + ".questions.json")
    picture = out.with_name(out.stem + ".questions.jpg")
    known = {}
    if answers:
        if notes.is_symlink() or (notes.exists() and notes.stat().st_nlink != 1):
            unused(notes)
        old = json.loads(notes.read_text()) if notes.is_file() else {"questions": [], "answered": {}}
        keys, known = {str(q["number"]): q for q in old["questions"]}, old["answered"]
        for number, said in answers.items():
            q = keys.get(str(number))
            if q is None or said not in q["answers"]:
                raise FormError("answer", str(number), f"cannot use {said!r}", ", ".join(q["answers"]) if q else f"a number from {notes.name}: {', '.join(keys) or 'none'}")
            known[q["key"]] = said
    with proposal_files(notes, out, picture, inputs=_inputs(sheet, rough), repeat=bool(answers)) as stage:
        prior = rough_input(rough, uncertainty) if rough is not None else None
        work = Proposal(sheet, out, known, rough=prior, clean=clean)
        if prior is not None:
            points, error = prior
            low, high = work.surface.points.min(0), work.surface.points.max(0)
            if not ((points >= low - error) & (points <= high + error)).all(1).any():
                raise ValueError("the rough mesh falls outside the registered sheet; check its frame, scale and uncertainty")
        form, fits = work.form()
        faults = check(form, list(work.surface.shots))
        unresolved = [n for n, f in fits.items()
                      if f.get("kind") == "carved" or f.get("assembled_off_pct", f.get("off_pct", 100)) > 10]
        worst = work.worst_outline if isinstance(work.worst_outline, dict) else None
        needs_authoring = bool(unresolved) or (worst is not None and worst["error_pct"] > 6)
        refused = clean and needs_authoring
        asked = sorted(work.questions, key=lambda q: -q["doubt"])[:most]
        if not refused and not faults:
            (stage / out.name).write_text(written(form))
        work.picture(asked, stage / picture.name)
        (stage / notes.name).write_text(json.dumps({"questions": [{"number": n, **{k: q[k] for k in ("key", "text", "answers", "assumed")}} for n, q in enumerate(asked, 1)], "answered": known}, indent=1))
    return {"ok": not faults and not refused, "form": str(out) if not refused and not faults else None,
            "proposal_status": "needs authoring" if needs_authoring else "ready for build checks",
            "unresolved": unresolved, "replaced": work.rejected if isinstance(work.rejected, dict) else {},
            "worst_outline": worst,
            **({"trial_dimensions_mm": work.dimensions} if refused and isinstance(work.dimensions, dict) else {}),
            **({"rough_seed": {"mesh": str(rough), "uncertainty_mm": prior[1].tolist(),
                               "accepted_by": "registered image checks"}} if prior is not None else {}),
            "parts": {n: {k: v for k, v in f.items() if k != "tried"} for n, f in fits.items()},
            **({"several": [f"{n}: the tried shapes fit poorly. First check its named pixels, outline and openings. Split it if the sheet shows several parts."
                            for n, f in fits.items() if f.get("off_pct", 0) > LOST]}
               if any(f.get("off_pct", 0) > LOST for f in fits.values()) else {}),
            **({"faults": [f.row for f in faults[:6]]} if faults else {}),
            "questions": [f"{n}. {q['text']} ({' or '.join(q['answers'])}; assumed {q['assumed']})" for n, q in enumerate(asked, 1)],
            **({"picture": str(picture)} if asked else {}),
            **({"close_ups": [n for n, s in work.surface.shots.items() if not s.whole]} if any(not s.whole for s in work.surface.shots.values()) else {}),
            "next": "answer with --answer NUMBER=ANSWER; rename the parts, give materials and joints; give what each close-up shows a part, cut or addition of its own; then form_build.py", "seconds": round(time.monotonic() - began, 1)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--answer", action="append", default=[], help="NUMBER=ANSWER for a question of the last run; earlier answers are kept")
    parser.add_argument("--rough", type=Path, help="registered GLB or STL, or JSON with mesh and uncertainty_mm")
    parser.add_argument("--rough-uncertainty-mm", type=float, help="position error of a rough mesh, in millimetres")
    parser.add_argument("--clean", action="store_true", help="decline the proposal if any part needs hand authoring")
    args = parser.parse_args(argv)
    form_views.keep_memory()
    try:
        result = propose(args.sheet, args.out, dict(a.split("=", 1) for a in args.answer if "=" in a),
                         rough=args.rough, uncertainty=args.rough_uncertainty_mm, clean=args.clean)
    except FormError as e:
        print(json.dumps(told(e)))
        return 1
    except (OSError, ValueError, KeyError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    print(json.dumps(result, default=float))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
