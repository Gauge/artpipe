"""Fill the surface that a removed or moved part, or a missing view, left open. Everything else keeps its stored numbers.

    python complete.py propose order.json
    python complete.py fill order.json

Order: {"model": "kettle_parts/parts.glb", "without": ["handle"], "out": "kettle_bare"}
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from paths import publish_new
from workbench import donor as donors
from workbench import gap_picture, membrane, parts3d, regrow, uncover, verify_edit
from workbench.part_edit_scene import Batch, EditScene, frame, unit
from workbench.output_paths import proposal_files, unused
from workbench.regroup import regroup
from workbench.separate import font, words

KEYS = {"version", "model", "without", "parts", "out", "holes", "cut_out", "widen_mm", "repaint", "colour", "words", "pictures", "seed", "flaps"}
WAYS = ("smooth", "flat", "bridge", "join", "copy", "piece", "open")
COLOURS = ("continue", "plain", "picture")
BAND = .06                # two rims on average this near to each other, as a share of their length, are edges of one band
LONG = 1500               # most points of a rim for which the sheet of least area is looked for
FLAP = .025               # how far from a cut a torn flap may reach, as a share of the model's size
OFF = .0012               # height over (or depth under) the part's own surface from which something there is a flap
FOLD = .87                # cosine of the bend (30 degrees) at which a flap is told from the surface that it hangs on
HOLLOW = .6               # surface before which less than this is open to the outside lies in a hollow
TORN = 60                 # most torn bits looked at beside the cuts of one part
LARGEST = 1024            # side of the picture for one filled hole
AROUND = .7               # surroundings shown beside a hole, as a share of its size


def read_order(path):
    path = Path(path).resolve()
    order = json.loads(path.read_text())
    if not isinstance(order, dict) or "model" not in order:
        raise ValueError('the order needs "model"')
    if set(order) - KEYS:
        raise ValueError(f"unknown fields {sorted(set(order) - KEYS)}. The order takes {sorted(KEYS)}")
    if order.get("colour", "continue") not in COLOURS:
        raise ValueError('"colour" is "continue" (tone and grain of the surface around), "plain" (tone only) or "picture" (drawn for the gap)')
    for key in ("without", "parts"):
        if key in order:
            order[key] = words(order[key], key)
    width = order.get("widen_mm", 0)
    if type(width) not in (int, float) or not np.isfinite(width) or width < 0:
        raise ValueError('"widen_mm" needs a nonnegative number in millimetres')
    if width and not order.get("without"):
        raise ValueError('"widen_mm" belongs to "without": it takes away a strip around the place of the removed part')
    if order.get("repaint", "uncovered") != "uncovered":
        raise ValueError('"repaint" is "uncovered": new colours where a part was hidden by what is taken off')
    if order.get("flaps", "remove") not in ("remove", "keep"):
        raise ValueError('"flaps" is "remove" (the default: torn bits that stand off beside a cut go away) or "keep"')
    numbered = {}
    for key in ("holes", "pictures"):
        entries = order.get(key, {})
        if not isinstance(entries, dict):
            raise ValueError(f'"{key}" needs an object keyed by the hole numbers in the proposal')
        numbered[key] = {}
        for label, value in entries.items():
            if not label.isascii() or not label.isdecimal() or int(label) < 1 or int(label) in numbered[key]:
                raise ValueError(f'"{key}" needs a distinct positive hole number, got {label!r}')
            numbered[key][int(label)] = value
    order["copies"], order["bridges"] = {}, {}
    for number, spec in numbered["holes"].items():
        way = spec.get("way") if isinstance(spec, dict) else spec
        if way == "holopart":
            raise ValueError(f"hole {number}: unsupported mode 'holopart' in this version")
        if not isinstance(spec, dict):
            continue
        if way == "bridge":
            partner = spec.get("with")
            if set(spec) != {"way", "with"} or type(partner) is not int or partner < 1 or number == partner:
                raise ValueError(f'hole {number}: a bridge needs "with" set to a different positive hole number')
            order["bridges"][number] = partner
        else:
            order["copies"][number] = donors.check(spec)
    holes = {k: v.get("way") if isinstance(v, dict) else v for k, v in numbered["holes"].items()}
    for k, v in holes.items():
        if v in ("copy", "piece") and k not in order["copies"]:
            donors.check({"way": v})
    if any(v not in WAYS for v in holes.values()):
        raise ValueError(f"a hole is filled one of these ways: {', '.join(WAYS)}")
    order["holes"], order["folder"], order["order_path"] = holes, str(path.parent), str(path)
    order["pictures"] = {}
    for number, value in numbered["pictures"].items():
        if not isinstance(value, str) or not value:
            raise ValueError(f"give a picture file for hole {number}")
        image = (path.parent / value).resolve()
        if not image.is_file():
            raise ValueError(f"the picture for hole {number} does not exist: {image}")
        order["pictures"][number] = str(image)
    order["model"] = str((path.parent / order["model"]).resolve())
    order["out"] = str((path.parent / order.get("out", Path(order["model"]).stem + "_complete")).resolve())
    return order


def family(name):
    return re.sub(r"\.\d+$", "", name)


class Hole:
    def __init__(self, number, node, loop, whole):
        self.number, self.node, self.loop = number, node, loop
        self.rim = whole.points[loop]
        self.edges = {tuple(sorted(e)) for e in zip(loop.tolist(), np.roll(loop, -1).tolist())}
        self.around = float(np.linalg.norm(np.roll(self.rim, -1, 0) - self.rim, axis=1).sum())
        self.middle = self.rim.mean(0)
        self.step = float(np.median(np.linalg.norm(np.roll(self.rim, -1, 0) - self.rim, axis=1)))
        self.beside, self.way, self.partner, self.why, self.twin = [], "open", None, "", None
        self.bit, self.mates, self.band = None, [], False
        self.ordered_bridge = False


def near_rim(faces, loops, rings=3):
    near = np.unique(np.concatenate(loops))
    for _ in range(rings):
        near = np.unique(faces[np.isin(faces, near).any(1)])
    return faces[np.isin(faces, near).all(1)]


def face_each_other(whole, faces, a, b, *, ordered=False):
    """True when the surface ends at two rims on both sides of a gap between them, as beside a band that something hid. Two skins
    of a hollow body end side by side instead, and each needs a surface of its own."""
    ways = []
    for h, other in ((a, b), (b, a)):
        ring = np.setdiff1d(near_rim(faces, [h.loop], 3), h.loop)
        if not len(ring):
            return False
        gap, near = cKDTree(whole.points[ring]).query(h.rim, k=min(6, len(ring)))
        direction = unit(h.rim - whole.points[ring][near].reshape(len(h.rim), -1, 3).mean(1))
        if ordered:
            near = cKDTree(other.rim).query(h.rim)[1]
            toward = unit(other.rim[near] - h.rim)
            if np.median((direction * toward).sum(1)) < .15:
                return False
        ways.append(direction)
    near = cKDTree(b.rim).query(a.rim)[1]
    return float((ways[0] * ways[1][near]).sum(1).mean()) < .3


def pair_ordered(whole, numbers, order):
    """Pair two existing rims only when explicitly requested and both continue into the same gap."""
    paired = {}
    for a, b in order.get("bridges", {}).items():
        for source, target in ((a, b), (b, a)):
            if (source not in numbers or not wanted_part(order, whole.names[numbers[source].node])
                    or order["holes"].get(source, "bridge") != "bridge"
                    or paired.get(source, target) != target):
                raise ValueError(f"holes {a} and {b} do not form a pair of kept rims with compatible choices")
            paired[source] = target
    for number, partner in paired.items():
        a, b = numbers[number], numbers[partner]
        if a.ordered_bridge:
            continue
        distance = np.linalg.norm(a.middle - b.middle)
        faces = whole.faces[whole.node == a.node]
        if (a.node != b.node or np.intersect1d(a.loop, b.loop).size or distance <= 1e-8 * whole.size
                or not face_each_other(whole, faces, a, b, ordered=True)):
            raise ValueError(f"holes {number} and {partner} must be distinct facing rims on the same part")
        for hole in (a, b):
            if hole.partner:
                old = hole.partner
                old.partner, old.way, old.band = None, "smooth", False
        a.partner, b.partner = b, a
        for hole in (a, b):
            for mate in hole.mates:
                if mate is not hole:
                    mate.mates = [m for m in mate.mates if m is not hole]
            hole.mates, hole.band, hole.ordered_bridge = [], False, True
            hole.way, hole.why = "bridge", f"paired with hole {hole.partner.number} as ordered"


def rim_keys(points, low, step):
    """Undirected perimeter edges in one source model's weld coordinates."""
    keys = np.rint((points - low) / step).astype(np.int64).tolist()
    return {tuple(sorted((tuple(a), tuple(b)))) for a, b in keys}


def find_holes(whole, fresh=None):
    """Every open rim of every part, with the way to treat it that its own measures suggest."""
    across = whole.opposed & (whole.node[whole.pairs[:, 0]] != whole.node[whole.pairs[:, 1]])
    neighbours = {tuple(edge): nodes for edge, nodes in
                  zip(whole.edges[whole.seam[across]].tolist(), whole.node[whole.pairs[across]].tolist())}
    holes = []
    for node in whole.names:
        for loop in membrane.rims(whole.faces[whole.node == node]):
            holes.append(Hole(0, node, loop, whole))
    # Keep hole numbers stable when recolouring reorders source primitives and hence welded vertices.
    holes.sort(key=lambda h: (-round(h.around, 9), whole.names[h.node],
                              tuple(np.min(h.rim, axis=0)), tuple(np.max(h.rim, axis=0))))
    for n, hole in enumerate(holes, 1):
        hole.number = n
        count = {}
        paired = set()
        for edge in hole.edges:
            sides = neighbours.get(edge)
            if sides is not None and hole.node in sides:
                other = sides[0] if sides[1] == hole.node else sides[1]
                count[other] = count.get(other, 0) + 1
                paired.add(edge)
        hole.beside = sorted(count, key=lambda node: (-count[node], node))
        shared = sum(count.values())
        cut = 0
        sealed = shared
        if fresh is not None:
            low, step, newly_open = fresh
            new_edges = np.stack((hole.rim, np.roll(hole.rim, -1, axis=0)), axis=1)
            keys = rim_keys(new_edges, low, step)
            cut = len(keys & newly_open)
            if cut:
                ends = np.asarray(sorted(paired), dtype=int).reshape(-1, 2)
                old_joint = rim_keys(whole.points[ends], low, step)
                sealed = len(keys & (newly_open | old_joint))
        if cut and sealed == len(hole.edges):
            hole.way, hole.why = "smooth", "cut out as ordered"
        elif cut:
            hole.why = "the cut meets an opening of the model itself"
        elif shared == len(hole.edges):
            hole.way, hole.why = "smooth", f"opened by taking off {family(whole.names[hole.beside[0]])}"
        elif shared:
            hole.why = "only part of the rim meets another part"
        else:
            hole.why = "an opening of the model itself"
    size = {n: whole.area[whole.node == n].sum() for n in whole.names}
    by_edges = {}
    for a in holes:
        if a.way == "smooth":
            by_edges.setdefault(frozenset(a.edges), []).append(a)
    for twins in by_edges.values():
        if len(twins) == 2:
            a, b = twins
            if b.node in a.beside and a.node in b.beside:
                a.twin, b.twin = b, a
                small = a if size[a.node] < size[b.node] else b
                small.why += ", closed with the surface of its other side"
    for node in whole.names:                          # the middle of a shaft was hidden by what it runs through
        mine = [h for h in holes if h.node == node and h.way == "smooth"]
        if len(mine) < 2:
            continue
        faces = whole.faces[whole.node == node]
        way = {}
        for h in mine:
            ring = np.unique(near_rim(faces, [h.loop], 4))
            way[h.number] = (h.middle - whole.points[ring].mean(0)) / (h.around / (2 * np.pi))
        for i, a in enumerate(mine):
            for b in mine[i + 1:]:
                line = b.middle - a.middle
                far = np.linalg.norm(line)
                if a.partner or b.partner or not set(a.beside) & set(b.beside) or far < 1e-9 or not .6 < a.around / b.around < 1.7:
                    continue
                if way[a.number] @ line / far > .25 and way[b.number] @ line / far < -.25 and membrane.joins(a.rim, b.rim, (a.step + b.step) / 2):
                    a.way = b.way = "bridge"
                    a.partner, b.partner = b, a
                    a.why = b.why = f"{family(whole.names[a.beside[0]])} hid the piece between holes {a.number} and {b.number}"
        for i, a in enumerate(mine):                  # two edges of one band, such as the contact all around a seat
            for b in mine[i + 1:]:
                if a.partner or b.partner or not set(a.beside) & set(b.beside) or len(a.rim) + len(b.rim) > LONG:
                    continue
                apart = max(cKDTree(b.rim).query(a.rim)[0].mean(), cKDTree(a.rim).query(b.rim)[0].mean())
                if apart < BAND * min(a.around, b.around) and face_each_other(whole, faces, a, b):
                    a.way = b.way = "bridge"
                    a.partner, b.partner, a.band, b.band = b, a, True, True
                    a.why = b.why = f"{family(whole.names[a.beside[0]])} hid the band between holes {a.number} and {b.number}"
        # Loose bits of one part, all ending at the same neighbour, were one piece inside it.
        pairs = whole.pairs[(whole.node[whole.pairs] == node).all(1)]
        bit = np.full(len(whole.points), -1)
        group = parts3d.groups(len(whole), pairs)
        bit[whole.faces[whole.node == node]] = group[whole.node == node][:, None]
        for h in mine:
            h.bit = int(bit[h.loop[0]])
        for other in {o for h in mine for o in h.beside[:1]}:
            same = [h for h in mine if h.beside[:1] == [other] and not h.partner]
            if len({h.bit for h in same}) < 2:
                continue
            core = core_for(same)
            if core is not None and membrane.within(core[0].mean(0) + .97 * (core[0][core[1]].mean(1) - core[0].mean(0)), np.ascontiguousarray(whole.tri)) > .85:
                for h in same:
                    h.way, h.mates = "join", same
                    h.why = f"{family(whole.names[other])} hid what joins the loose bits at holes {', '.join(str(x.number) for x in same)}"
    return holes


def core_for(holes):
    """(points, faces) of the tightest convex body through the rims, facing outwards."""
    from scipy.spatial import ConvexHull
    points = np.concatenate([h.rim for h in holes])
    try:
        hull = ConvexHull(points)
    except Exception:                                 # all rims in one plane
        return None
    faces = hull.simplices.copy()
    used, faces = np.unique(faces, return_inverse=True)
    points, faces = points[used], faces.reshape(-1, 3)
    corner = points[faces]
    turn = (np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]) * hull.equations[:, :3]).sum(1) < 0
    faces[turn] = faces[turn][:, ::-1]
    for _ in range(3):                                # finer, for an even picture
        ends = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
        edge, which = np.unique(ends, axis=0, return_inverse=True)
        m = which.reshape(-1, 3) + len(points)
        points = np.vstack((points, points[edge].mean(1)))
        a, b, c = faces.T
        faces = np.vstack((np.column_stack((a, m[:, 0], m[:, 2])), np.column_stack((m[:, 0], b, m[:, 1])),
                           np.column_stack((m[:, 2], m[:, 1], c)), m))
    return points, faces


def joined_already(whole, faces, rim):
    """Table of the rim points that an edge of these triangles joins."""
    number = np.full(len(whole.points), -1)
    number[rim] = np.arange(len(rim))
    ends = number[faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)]
    ends = ends[(ends >= 0).all(1)]
    out = np.zeros((len(rim), len(rim)), bool)
    out[ends[:, 0], ends[:, 1]] = out[ends[:, 1], ends[:, 0]] = True
    return out


def loft_tangents(whole, faces, holes, axis):
    """Allow each sampled rim tangent to move along the local skin, keeping its axial speed."""
    sideways = frame(axis)[:, :2]
    covariances, trees = [], []
    tri = whole.points[faces]
    normals = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    for hole in holes:
        index = np.full(len(whole.points), -1)
        index[hole.loop] = np.arange(len(hole.loop))
        incident = index[faces]
        row, corner = np.nonzero(incident >= 0)
        column = incident[row, corner]
        covariance = np.zeros((len(hole.rim), 3, 3))
        nearby = normals[row]
        np.add.at(covariance, column, nearby[:, :, None] * nearby[:, None, :])
        covariances.append(covariance / np.maximum(np.trace(covariance, axis1=1, axis2=2), 1)[:, None, None])
        trees.append(cKDTree(hole.rim))

    def tangent(side, points, chord):
        distances, near = trees[side].query(points, k=2)
        weights = distances[:, ::-1] / np.maximum(distances.sum(1, keepdims=True), 1e-12)
        tensor = (covariances[side][near] * weights[:, :, None, None]).sum(1)
        plane = sideways.T @ tensor @ sideways + .08 * np.eye(2)
        error = (sideways.T @ tensor @ chord[..., None]).squeeze(-1)
        move = np.linalg.solve(plane, error[..., None]).squeeze(-1) @ sideways.T
        limit = .75 * np.linalg.norm(chord, axis=1)
        return chord - move * np.minimum(1, limit / np.maximum(np.linalg.norm(move, axis=1), 1e-12))[:, None]

    return tangent


def sheet_for(whole, holes, flat, solid, bare=False, donor=None):
    """(points, faces, notes): the new surface over one hole, or between two. It never leaves the old outline."""
    node = holes[0].node
    faces = whole.faces[whole.node == node]
    loops = [h.loop for h in holes]
    step = float(np.mean([h.step for h in holes]))
    if holes[0].ordered_bridge:
        start, end = holes
        line = end.middle - start.middle
        axis = unit(line)
        tangent = loft_tangents(whole, near_rim(faces, loops), holes, axis)
        rows = int(np.clip(round(np.linalg.norm(line) / step), 4, 30))
        around = int(np.clip(round(max(h.around for h in holes) / step), 8, membrane.MOST // rows))
        points, new, turn = membrane.loft(start.rim, end.rim, axis, tangent, rows, around)
        rim = np.concatenate((start.loop, end.loop[turn]))
        # Rays around the sleeve use the original winding of the first rim.
        return points, new[:, ::-1], rim, ["curvature and corner paths continued from both rims"]
    if len(holes) == 2 and holes[0].band:
        rim = np.concatenate(loops)
        points, new = membrane.ribbon(holes[0].rim, holes[1].rim, step, joined_already(whole, faces, rim))
    elif len(holes) == 2:
        points, new = membrane.tube(holes[0].rim, holes[1].rim, step)
        second = holes[1].loop
        if not np.array_equal(points[len(loops[0])], holes[1].rim[0]):
            second = second[::-1]
        rim = np.concatenate((loops[0], second))
    else:
        points, new = membrane.sheet(holes[0].rim, step)
        rim = loops[0]
    joined = joined_already(whole, whole.faces, rim)            # by either part, since both may get this sheet
    points, new = membrane.part_ways(points, new, joined)
    ring = near_rim(faces, loops)
    number = np.full(len(whole.points), -1)
    number[rim] = np.arange(len(rim))
    others = np.setdiff1d(ring, rim)
    number[others] = len(rim) + np.arange(len(others))
    taut, full = membrane.shape(points, new, len(rim), whole.points[others], number[ring])
    size = lambda p, f: np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1).sum() / 2
    narrow = False
    if len(holes) == 1 and len(rim) <= LONG and holes[0].around ** 2 > 1.6 * 4 * np.pi * size(taut, new):
        other = membrane.strip(holes[0].rim, step, joined)
        other = membrane.part_ways(*other, joined)
        if size(*other) < .7 * size(taut, new):      # a long seam, not a round hole
            narrow, (points, new) = True, other
            taut, full = membrane.shape(points, new, len(rim), whole.points[others], number[ring])
    # The new faces run against the old ones along the rim, so both look outwards.
    old = {tuple(e) for e in ring[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).tolist()}
    mine = new[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, which, uses = np.unique(np.sort(mine, axis=1), axis=0, return_inverse=True, return_counts=True)
    mine = mine[(uses[which.reshape(-1)] == 1) & (mine < len(rim)).all(1)]
    same = sum(tuple(e) in old for e in rim[mine].tolist())
    if same * 2 > len(mine):
        new = new[:, ::-1]
    note = ["a long narrow seam, closed across its short way"] if narrow else []
    if donor is not None:
        shape, found = donors.follow(full, new, len(rim), max(h.around for h in holes), donor)
        note += [n for n in (donor.note, f"the donor covers {round(found * 100)} % of the hole" if found < .98 else None) if n]
        return shape, new, rim, note
    if flat:
        return taut, new, rim, [*note, "taut surface"]
    # Where the neighbour is gone, the sheet may rise a hair over the old outline. Under a part that stays it may not.
    slack = min(.002 * whole.size, .02 * max(h.around for h in holes) / np.pi) if bare else 0.
    share, shape = 0, taut
    for least in (1, .75, .5, .25):
        raised = taut + least * (full - taut)
        corner = raised[new]
        out = np.zeros_like(raised)
        for k in range(3):
            np.add.at(out, new[:, k], np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]))
        if membrane.within((raised - slack * unit(out))[len(rim):], solid) > .97:
            share, shape = least, raised
            break
    if share < 1:
        note.append(f"continued at {round(share * 100)} % only: more would leave the old outline")
    return shape, new, rim, note


# -- colour ---------------------------------------------------------------------------------------------------------------

def check_sheet(points, faces, loops):
    """Require a nondegenerate oriented sheet attached to exactly the ordered rim edges."""
    tri = points[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not len(faces) or not np.isfinite(area).all() or (area <= 0).any():
        raise ValueError("the generated surface contains a collapsed face")
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, index, count = np.unique(np.sort(sides, axis=1), axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(index.reshape(-1), np.where(sides[:, 0] < sides[:, 1], 1, -1))
    if (count > 2).any() or (winding[count == 2] != 0).any():
        raise ValueError("the generated surface has a folded or doubled edge")
    boundary = edges[count == 1].copy()
    boundary[winding[count == 1] < 0] = boundary[winding[count == 1] < 0, ::-1]
    want = {(int(b), int(a)) for loop in loops for a, b in zip(loop, np.roll(loop, -1))}
    if set(map(tuple, boundary)) != want:
        raise ValueError("the generated surface does not seal the requested rim with consistent winding")


def fits(whole, hole, points, faces, rim, closures):
    """Raise when a new surface does not close the rims it was made for, or repeats a face that is there."""
    rim_tree = cKDTree(points[:len(rim)])
    matches = [rim_tree.query(h.rim) for h in closures]
    if any((distance > 1e-8 * whole.size).any() for distance, _ in matches):
        raise ValueError("the generated surface misses the rim")
    check_sheet(points, faces, [index for _, index in matches])
    caps = faces[(faces < len(rim)).all(1)]
    if len(caps):
        old = whole.faces[whole.node == hole.node]
        old = old[np.isin(old, rim).all(1)]
        old_keys = set(map(tuple, np.sort(old, axis=1)))
        if any(tuple(face) in old_keys for face in np.sort(rim[caps], axis=1)):
            raise ValueError("the generated surface doubles a face that is already there")


class Chart:
    """A flat drawing surface for one hole: straight down on a sheet, or unrolled around a sleeve."""

    def __init__(self, tri, axis=None, middle=None):
        self.axis = axis
        if axis is None:
            out = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(0)
            self.axes = frame(out)
        else:
            self.axes = frame(axis)
        self.middle = tri.reshape(-1, 3).mean(0) if middle is None else middle
        self.radial_side = 1
        if axis is not None:
            local = (tri.reshape(-1, 3) - self.middle) @ self.axes
            self.radius = float(np.median(np.hypot(local[:, 0], local[:, 1])))
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            facing = (normal * self.radial(tri.mean(1))).sum()
            if facing < 0:
                self.radial_side = -1

    def radial(self, points):
        local = (points - self.middle) @ self.axes
        return self.radial_side * (unit(local * (1, 1, 0)) @ self.axes.T)

    def place(self, tri):
        """(position on the chart in mm, height towards the viewer) of corners. A triangle stays in one piece."""
        local = (tri - self.middle) @ self.axes
        if self.axis is None:
            return local[..., :2], local[..., 2]
        angle = np.arctan2(local[..., 1], local[..., 0])
        angle -= 2 * np.pi * np.round((angle - angle[:, :1]) / (2 * np.pi))
        return np.stack((angle * self.radius, local[..., 2]), -1), self.radial_side * np.hypot(local[..., 0], local[..., 1])


class Paint:
    """The stored colours of one part, read at points of its triangles."""

    def __init__(self, scene, batches):
        self.scene, self.batches, self.maps = scene, batches, {}
        self.start = np.cumsum([0, *(len(b.points) for b in batches)])

    def picture(self, info):
        index = info["index"]
        if index not in self.maps:
            self.maps[index] = np.asarray(self.scene.texture(index).convert("RGB"), np.float32) / 255
        return self.maps[index]

    def material(self, batch):
        return self.scene.doc["materials"][batch.material] if batch.material is not None else {}

    def density(self, rows):
        """Texels per mm of the base colour near the hole."""
        best = []
        for b, first in zip(self.batches, self.start):
            mine = rows[(rows >= first) & (rows < first + len(b.points))] - first
            info = self.material(b).get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if info and len(mine) and f"TEXCOORD_{info.get('texCoord', 0)}" in b.attrs:
                uv = b.attrs[f"TEXCOORD_{info.get('texCoord', 0)}"][mine] * self.picture(info).shape[1::-1]
                e, f = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
                flat = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum() / 2
                p = b.points[mine]
                best.append(np.sqrt(flat / max(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2, 1e-9)))
        return float(np.median(best)) if best else None

    def read(self, face, mix):
        """Base colour (as stored, factors baked in), roughness and metal for triangle numbers and corner shares."""
        from capabilities.retexture import mesh
        from workbench.check_surface import sample

        out = np.ones((len(face), 5))
        for b, first in zip(self.batches, self.start):
            here = (face >= first) & (face < first + len(b.points))
            if not here.any():
                continue
            f, w = face[here] - first, mix[here][..., None]
            pbr = self.material(b).get("pbrMetallicRoughness", {})
            value = np.ones((here.sum(), 5))
            for key, channels in (("baseColorTexture", slice(0, 3)), ("metallicRoughnessTexture", slice(3, 5))):
                if key in pbr:
                    info = pbr[key]
                    picture = self.picture(info)
                    coords = f"TEXCOORD_{info.get('texCoord', 0)}"
                    if coords not in b.attrs or "KHR_texture_transform" in info.get("extensions", {}):
                        raise ValueError(f"{key} on material {b.material} needs baked, available texture coordinates")
                    uv = (b.attrs[coords][f] * w).sum(1)
                    texture = self.scene.doc["textures"][info["index"]]
                    sampler = self.scene.doc["samplers"][texture["sampler"]] if "sampler" in texture else {}
                    wrapping = tuple(sampler.get(axis, 10497) for axis in ("wrapS", "wrapT"))
                    pixels = mesh.to_linear(picture) if key == "baseColorTexture" else picture
                    got = sample(pixels, uv, wrapping)
                    value[:, channels] = got if key == "baseColorTexture" else got[:, 1:3]
            linear = value[:, :3] * np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1]))[:3]
            if "COLOR_0" in b.attrs:
                linear = linear * (b.attrs["COLOR_0"][f][..., :3] * w).sum(1)
            value[:, :3] = mesh.to_srgb(np.clip(linear, 0, 1))
            value[:, 3] *= pbr.get("roughnessFactor", 1)
            value[:, 4] *= pbr.get("metallicFactor", 1)
            out[here] = value
        return out


def draw(xy, height, size):
    """(triangle or -1, corner shares) of the highest triangle at every pixel."""
    face, weights, near = np.full(size[::-1], -1), np.zeros((*size[::-1], 3)), np.full(size[::-1], np.inf)
    parts3d._paint(np.ascontiguousarray(xy), np.ascontiguousarray(-height), *size, face, weights, near)
    return face, weights


def colour_hole(scene, batches, tri, chart, seed, plain, donor=None, drawn=None):
    """(material number, uv of every corner, pictures for the report, note) for the new triangles of one hole."""
    paint = Paint(scene, batches)
    old = np.concatenate([b.points for b in batches])
    at, _ = chart.place(tri)
    low, high = at.min((0, 1)), at.max((0, 1))
    extent = float(max(high - low))
    wrap = chart.axis is not None
    margin = AROUND * extent if not wrap else AROUND * (high - low)[1]
    low, high = low - margin, high + margin
    if wrap:                                          # one full turn, so the picture joins with itself
        low[0], high[0] = -np.pi * chart.radius, np.pi * chart.radius
    spot, up = chart.place(old)
    near = (spot.max(1) > low).all(1) & (spot.min(1) < high).all(1)
    rows = np.flatnonzero(near)
    density = paint.density(rows) or 200 / extent
    density = float(np.clip(density, 64 / extent, LARGEST / max(high - low)))
    size = np.maximum(np.ceil((high - low) * density).astype(int), 8)
    size = tuple(int(s) for s in size)
    scale = np.array(size) / (high - low)
    pixel = lambda p: (p - low) * scale
    turns = (-size[0], 0, size[0]) if wrap else (0,)
    spread = lambda p: np.concatenate([pixel(p) + (t, 0) for t in turns])
    normal = np.cross(old[rows, 1] - old[rows, 0], old[rows, 2] - old[rows, 0])
    if wrap:
        facing = (unit(normal) * chart.radial(old[rows].mean(1))).sum(1)
    else:
        facing = unit(normal) @ chart.axes[:, 2]
    front = rows[facing > .25]
    face, mix = draw(spread(spot[front]), np.tile(up[front], (len(turns), 1)), size)
    known = face >= 0
    wanted, _ = draw(spread(at), np.zeros((len(at) * len(turns), 3)), size)
    wanted = wanted >= 0
    from scipy.ndimage import binary_dilation
    wanted = binary_dilation(wanted, iterations=2)
    known &= ~wanted
    picture = np.zeros((*size[::-1], 5))
    if known.any():
        picture[known] = paint.read(front[face[known] % len(front)], mix[known])
        ring = binary_dilation(wanted, iterations=6) & ~wanted
        cover = known[ring].mean() if ring.any() else 0
    else:
        cover = 0
    note = None
    if cover < .25:                                   # the part stands edge-on here: take its colours along the rim
        centre = old.mean(1)
        close = cKDTree(centre).query(tri.reshape(-1, 3).mean(0), k=min(64, len(centre)))[1]
        picture[wanted] = np.median(paint.read(np.atleast_1d(close), np.full((np.size(close), 3), 1 / 3)), axis=0)
        filled, note = picture, "one tone taken from the rim: the surface around the hole faces away"
    elif plain:
        filled, note = regrow.flow_in(picture, known, wanted, wrap), "tone only, as asked"
    else:
        filled, note = regrow.grow(picture, known, wanted, seed=seed, wrap=wrap)
    if donor is not None:                             # its own colours, with its tone led to that of the rim
        at_donor, height = chart.place(donor.tri)
        rows = np.flatnonzero((at_donor.max(1) > low).all(1) & (at_donor.min(1) < high).all(1) & (donor.normals() @ chart.axes[:, 2] > .1))
        face, mix = draw(pixel(at_donor[rows]), height[rows], size)
        here = face >= 0
        if here[wanted].mean() > .5:
            other = np.zeros_like(picture)
            other[here] = Paint(donor.scene, donor.batches).read(rows[face[here]], mix[here])
            ring = known & here
            off = regrow.flow_in(np.where(ring[..., None], picture - other, 0), ring, wanted & here) if ring.any() else 0 * other
            filled = np.where((wanted & here)[..., None], other + off, filled)
            note = "colours of the donor"
        else:
            note = "the donor shows too little here: the surface around gives the colours"
    if drawn is not None:
        if cover >= .25:
            filled, note = drawn(filled, known, wanted)
        elif drawn.number in drawn.order["pictures"]:
            raise ValueError(f"hole {drawn.number}: too little of the rim faces the picture to use it")
    shown = filled.copy()
    shown[~(known | wanted)] = .93
    filled = np.where((wanted | known)[..., None], filled, np.median(filled[wanted], axis=0))
    material, uv = store(scene, batches, filled, binary_dilation(wanted, iterations=3), pixel(at), wrap)
    return material, uv, shown[..., :3], note


def store(scene, batches, filled, keep, at, wrap=False):
    """(number of a new material with the kept part of a chart as its pictures, uv of the corners)."""
    size = filled.shape[1::-1]
    ys, xs = np.nonzero(keep)
    x0, x1, y0, y1 = (0, size[0], ys.min(), ys.max() + 1) if wrap else (xs.min(), xs.max() + 1, ys.min(), ys.max() + 1)
    crop = np.rint(np.clip(filled[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
    owner = max(batches, key=lambda b: len(b.points) if b.material is not None else -1)
    source = scene.doc["materials"][owner.material] if owner.material is not None else {}
    scene.doc["samplers"].append({"wrapS": 10497 if wrap else 33071, "wrapT": 33071, "magFilter": 9729, "minFilter": 9987})
    sampler = len(scene.doc["samplers"]) - 1
    look = np.stack((np.full(crop.shape[:2], 255, np.uint8), crop[..., 3], crop[..., 4]), -1)
    material = {"name": f"{source.get('name', 'material')} generated",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": scene.add_texture(Image.fromarray(crop[..., :3]), sampler)},
                                         "metallicRoughnessTexture": {"index": scene.add_texture(Image.fromarray(look), sampler)}},
                **({"doubleSided": True} if source.get("doubleSided") else {})}
    return scene.add_material(material), (at - (x0, y0)) / (x1 - x0, y1 - y0)


def corner_normals(whole, node, points, faces, rim):
    """Smooth normals of the new surface. Where it carries the old one on, the rim keeps the stored normals."""
    tri = points[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    total = np.zeros_like(points)
    for k in range(3):
        np.add.at(total, faces[:, k], cross)
    normal = unit(total)
    stored = np.zeros((len(whole.points), 3))
    for n, _, first, batch in whole.batches:
        if n == node and "NORMAL" in batch.attrs:
            index = whole.faces[first:first + len(batch.points)]
            np.add.at(stored, index.ravel(), batch.attrs["NORMAL"].reshape(-1, 3))
    old = unit(stored[rim])
    smooth = (old * normal[:len(rim)]).sum(1) > np.cos(np.radians(40))
    normal[:len(rim)][smooth] = old[smooth]
    return normal[faces]


def core(order, whole, scene, batches, mates, named):
    """([Batch], notes): the body behind loose bits, generated elsewhere or the plain one through their rims."""
    plain, seed, node = order.get("colour") == "plain", order.get("seed", 0), mates[0].node
    if named is None:
        points, faces = core_for(mates)
        ends = max(((a.middle, b.middle) for a in mates for b in mates), key=lambda e: np.linalg.norm(e[0] - e[1]))
        sides, notes = [(np.arange(len(faces)), Chart(points[faces], ends[1] - ends[0], (ends[0] + ends[1]) / 2))], []
        shows = np.ones(len(faces), bool)
    else:
        points, faces, shows, notes = donors.body(whole, node, named, order["folder"], np.concatenate([h.rim for h in mates]))
        cross = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        _, axes = np.linalg.eigh(cross[shows].T @ unit(cross[shows]))
        along = unit(cross) @ axes
        way = np.abs(along).argmax(1)
        way = way * 2 + (along[np.arange(len(faces)), way] > 0)
        sides = [(rows, Chart(points[faces[rows]])) for rows in (np.flatnonzero(shows & (way == k)) for k in range(6)) if len(rows)]
    normal, out = corner_normals(whole, node, points, faces, np.zeros(0, int)), []
    for k, (rows, chart) in enumerate(sides):
        material, uv, _, _ = colour_hole(scene, batches, points[faces[rows]], chart, seed + k, plain)
        out.append(Batch(points[faces[rows]], {"NORMAL": normal[rows], "TEXCOORD_0": uv}, material))
    if not shows.all():                                   # never in sight, so any one colour will do
        rows = np.flatnonzero(~shows)
        out.append(Batch(points[faces[rows]], {"NORMAL": normal[rows], "TEXCOORD_0": np.full((len(rows), 3, 2), .5)}, out[0].material))
    return out, notes


# -- the two commands -----------------------------------------------------------------------------------------------------

def load(order):
    whole = parts3d.Whole(order["model"])
    whole.check_opaque()
    names = {family(n) for n in whole.names.values()} | set(whole.names.values())
    for key in ("without", "parts"):
        unknown = set(order.get(key, [])) - names
        if unknown:
            raise ValueError(f'"{key}" names {sorted(unknown)}, but the model has {sorted(names)}')
    if all(not wanted_part({"without": order.get("without", [])}, name) for name in whole.names.values()):
        raise ValueError('"without" would remove every mesh')
    return whole


def wanted_part(order, name):
    """Is this part in the result, and may it be completed?"""
    listed = lambda key: name in order.get(key, []) or family(name) in order.get(key, [])
    return not listed("without") and ("parts" not in order or listed("parts"))


def cut_out(order, whole):
    """Triangles to take away first, because what they show was never seen."""
    gone = np.zeros(len(whole), bool)
    for row in order.get("cut_out", []):
        mine = np.array([row.get("part") in (whole.names[n], family(whole.names[n])) for n in whole.node])
        if set(row) not in ({"part", "box_mm"}, {"part", "triangles"}) or not mine.any():
            raise ValueError('"cut_out" takes {"part": name, "box_mm": [[x, y, z], [x, y, z]]} or, for the triangles of that part, '
                             '{"part": name, "triangles": [{"first": 0, "count": 12}]}')
        if "box_mm" in row:
            low, high = np.asarray(row["box_mm"], float)
            selected = mine & ((whole.tri >= low) & (whole.tri <= high)).all((1, 2))
            if not selected.any():
                raise ValueError(f"cut_out box for {row['part']!r} contains no whole triangles; widen it or use triangle ranges")
            gone |= selected
        else:
            index = np.flatnonzero(mine)
            if not row["triangles"]:
                raise ValueError(f"cut_out for {row['part']!r} needs at least one triangle range")
            for run in row["triangles"]:
                if run["first"] < 0 or run["count"] < 1 or run["first"] + run["count"] > len(index):
                    raise ValueError(f"{row['part']} has triangles 0 to {len(index) - 1}, not {run}")
                gone[index[run["first"]:run["first"] + run["count"]]] = True
    return gone


def strip_beside(order, whole):
    """Triangles of the staying parts within `widen_mm` of a removed one, measured along the surface. Dirt and creases of
    the old joint lie there."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    off = np.array([not wanted_part({"without": order["without"]}, whole.names[n]) for n in whole.node])
    a, b = whole.pairs.T
    rim = np.unique(whole.edges[whole.seam[whole.opposed & (off[a] != off[b])]])
    if not len(rim):
        return off & False
    ends = whole.faces[~off][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    length = np.linalg.norm(whole.points[ends[:, 0]] - whole.points[ends[:, 1]], axis=1)
    graph = coo_matrix((np.maximum(length, 1e-9), ends.T), shape=(len(whole.points),) * 2).tocsr()
    graph.data = np.minimum(graph.data, 1e9)
    far = dijkstra(graph, directed=False, indices=rim, min_only=True, limit=float(order["widen_mm"]))
    strip = ~off & np.isfinite(far[whole.faces]).all(1)
    return strip | cut_loose(whole, off, strip)


def cut_loose(whole, off, strip):
    """Small bits of the staying parts that hang on nothing any more once the strip is gone. They go along."""
    a, b = whole.pairs[(whole.node[whole.pairs[:, 0]] == whole.node[whole.pairs[:, 1]]) & ~off[whole.pairs[:, 0]]].T
    before = parts3d.groups(len(whole), np.column_stack((a, b)))
    after = parts3d.groups(len(whole), np.column_stack((a, b)), strip[a] == strip[b])
    was, now = np.bincount(before, whole.area), np.bincount(after, whole.area)
    return ~off & ~strip & (now[after] < .02 * was[before])


def openings_of(points, faces, least):
    """How many rims are at least this long."""
    return sum(np.linalg.norm(np.roll(points[r], -1, 0) - points[r], axis=1).sum() >= least for r in membrane.rims(faces))


def flaps(order, whole, strip):
    """Torn bits of the staying parts beside the removed one: they hang on the cut and stand off the surface that the part has
    a little further away. A bit that is the only thing between two openings stays, for without it they become one."""
    off = np.array([not wanted_part({"without": order["without"]}, whole.names[n]) for n in whole.node]) | strip
    torn = np.zeros(len(whole), bool)
    a, b = whole.pairs.T
    cut = np.unique(whole.edges[whole.seam[off[a] != off[b]]])
    for node in np.unique(whole.node[~off]):
        mine = np.flatnonzero((whole.node == node) & ~off)
        faces, high = whole.faces[mine], np.zeros(len(mine), int)
        loops = membrane.rims(faces)
        rim = np.zeros(len(whole.points), bool)
        for loop in loops:
            if np.isin(loop, cut).mean() < .5:
                continue
            edge = np.linalg.norm(np.roll(whole.points[loop], -1, 0) - whole.points[loop], axis=1)
            band = min(FLAP * whole.size, .25 * edge.sum() / np.pi)
            if band < 2 * np.median(edge):
                continue
            rim[loop] = True
            zone, height = membrane.lip(whole.points, faces, loop, band, float(np.median(edge)))
            near = cKDTree(whole.points[loop]).query(whole.points[faces[zone]].reshape(-1, 3))[0].reshape(-1, 3)
            off_it = (np.abs(height) > OFF * whole.size) & (near.max(1) < 1.2 * band)     # a wide flat triangle is none
            high[zone[off_it]] = np.sign(height[off_it])
        if not high.any():
            continue
        place = np.full(len(whole), -1)
        place[mine] = np.arange(len(mine))
        pairs = place[whole.pairs]
        pairs = pairs[(pairs >= 0).all(1)]
        i, j = pairs.T
        smooth = (whole.normal[mine][i] * whole.normal[mine][j]).sum(1) > FOLD
        group = parts3d.groups(len(mine), pairs, (high[i] != 0) & (high[i] == high[j]) & smooth)
        size = np.bincount(group, whole.area[mine])
        # Sound surface beside the cut can lie off the estimate as well. It runs on without a fold into what stays.
        length = np.linalg.norm(whole.centre[mine][i] - whole.centre[mine][j], axis=1)
        on = smooth & (group[i] != group[j]) & ((high[i] == 0) | (high[j] == 0))
        out = group[i] != group[j]
        runs_on, all_round = (sum(np.bincount(group[k][m], length[m], len(size)) for k in (i, j)) for m in (on, out))
        sound = runs_on > .5 * all_round
        bits = [g for g in np.unique(group[high != 0]) if size[g] > 1e-6 * whole.area.sum() and not sound[g]]
        bits = sorted(bits, key=lambda g: -size[g])
        gone, tries = np.zeros(len(mine), bool), 0
        around = [np.linalg.norm(np.roll(whole.points[r], -1, 0) - whole.points[r], axis=1).sum() for r in loops if rim[r].all()]
        least_rim = .25 * min(around)
        openings, every = openings_of(whole.points, faces, least_rim), len(loops)
        before = parts3d.groups(len(mine), pairs)
        least = .02 * np.bincount(before, whole.area[mine])[before]
        again = True
        while again and tries < TORN:                      # behind a bit that went, the next one may hang on the cut
            again = False
            for g in list(bits):
                if tries >= TORN or not rim[faces[group == g]].any():
                    continue
                bits.remove(g)
                tries += 1
                trial = gone | (group == g)
                bit = parts3d.groups(len(mine), pairs, ~trial[i] & ~trial[j])
                trial |= np.bincount(bit, whole.area[mine])[bit] < least       # what comes loose with it goes along
                if (openings_of(whole.points, faces[~trial], least_rim) == openings          # an outer and an inner skin must not
                        and len(membrane.rims(faces[~trial])) <= every):                     # become one rim, nor a rim two
                    gone, again = trial, True
                    rim[faces[gone]] = True
        torn[mine[gone]] = True
    return torn


def through(order, whole, strip):
    """Old surface beside one opening that would stand out through the new surface over another opening of the same part. A
    hollow body has two skins. Where a cut went through both, the edge of the one must not show through the other."""
    staying = np.array([wanted_part({"without": order["without"]}, whole.names[n]) for n in whole.node]) & ~strip
    off = np.zeros(len(whole), bool)
    for node in np.unique(whole.node[staying]):
        gone_before = np.unique(whole.faces[~staying])
        for _ in range(3):
            mine = np.flatnonzero((whole.node == node) & staying & ~off)
            faces = whole.faces[mine]
            loops = [r for r in membrane.rims(faces) if np.isin(r, gone_before).mean() >= .25 or off.any()]
            length = [np.linalg.norm(np.roll(whole.points[r], -1, 0) - whole.points[r], axis=1) for r in loops]
            large = [(r, e) for r, e in zip(loops, length) if e.sum() > 4 * np.pi * FLAP * whole.size]
            if len(large) < 2:
                break
            part = SimpleNamespace(points=whole.points, faces=faces, node=np.zeros(len(faces), int), size=whole.size)
            corner = whole.tri[mine]
            bad = np.zeros(len(mine), bool)
            for loop, edge in large:
                hole = SimpleNamespace(node=0, loop=loop, rim=whole.points[loop], step=float(np.median(edge)), around=edge.sum(), band=False)
                points, new, _, _ = sheet_for(part, [hole], True, None)
                cap = points[new]
                normal = np.cross(cap[:, 1] - cap[:, 0], cap[:, 2] - cap[:, 0])
                good = np.linalg.norm(normal, axis=1) > 0
                cap, normal = cap[good], unit(normal[good])
                if membrane.facing_away(cap.mean(1), normal, corner) < .5:       # it looks into a hollow, not outside
                    continue
                own = np.isin(faces, near_rim(faces, [loop], 2)).any(1)
                beside = cKDTree(np.concatenate([whole.points[r] for r, _ in large if r is not loop])).query(corner.mean(1))[0] < FLAP * whole.size
                rows = np.flatnonzero(beside & ~own)
                gap, near = cKDTree(cap.mean(1)).query(corner[rows].mean(1))
                height = np.einsum("ijk,ik->ij", corner[rows] - cap[near].mean(1)[:, None], normal[near]).max(1)
                out = rows[(gap < FLAP * whole.size) & (height > -OFF * whole.size)]
                out = out[~bad[out]]
                if len(out) and membrane.openness(corner[out], corner) < HOLLOW:      # the sides of a frame look outside and stay
                    bad[out] = True
            if not bad.any():
                break
            off[mine[bad]] = True
    return off


def runs(index):
    """Sorted numbers as [first, count] runs."""
    cut = np.flatnonzero(np.diff(index) != 1) + 1
    return [(int(r[0]), len(r)) for r in np.split(index, cut) if len(r)]


def picture_of_holes(whole, holes, path, side=640):
    eye = parts3d.Eye(whole)
    here = sorted({h.node for h in holes}, key=lambda n: -whole.area[whole.node == n].sum())[:6]
    rows = []
    for node in here:
        mine = np.flatnonzero((whole.node == node)[eye.order])
        row = []
        for cam in parts3d.cameras(whole.tri[whole.node == node], side, [(30, 25), (150, 25), (270, 25), (30, -30), (0, 85)]):
            image, _, _, far = eye.look(cam, mine)
            picture = Image.fromarray(parts3d.on_paper(image))
            pen = ImageDraw.Draw(picture)
            for h in holes:
                if h.node == node:
                    seen, _ = cam.project(h.rim)
                    colour = (20, 140, 40) if h.way != "open" else (200, 60, 20)
                    pen.line([tuple(p) for p in np.vstack((seen, seen[:1]))], fill=colour, width=3)
                    at = cam.project(h.middle[None])[0][0]
                    pen.text(tuple(at), str(h.number), fill="black", stroke_width=3, stroke_fill="white", anchor="mm", font=font(24))
            pen.text((8, 6), whole.names[node], fill="black", font=font(18))
            row.append(np.asarray(picture))
        rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(path)


def plan(order, whole):
    """(holes of the kept parts with the caller's choices, all holes)."""
    holes = find_holes(whole, getattr(whole, "fresh", None))
    numbers = {h.number: h for h in holes}
    pair_ordered(whole, numbers, order)
    for number, way in order["holes"].items():
        if number not in numbers or not wanted_part(order, whole.names[numbers[number].node]):
            listed = [h.number for h in holes if wanted_part(order, whole.names[h.node])]
            raise ValueError(f"there is no hole {number} to fill; the proposal lists {listed}")
        hole = numbers[number]
        if hole.ordered_bridge:
            continue
        if way == "bridge" and hole.partner is None:
            raise ValueError(f"hole {number} has no hole facing it to bridge to")
        if way != "bridge" and hole.partner is not None:
            hole.partner.partner, hole.partner.way, hole.partner = None, "smooth", None
        if way == "join" and not hole.mates:
            raise ValueError(f"hole {number} has no loose bit of the same part to join")
        if way == "piece" and hole.mates:                # one body serves all the loose bits
            for mate in hole.mates:
                mate.way, mate.why = way, f"with hole {number}"
            continue
        if way != "join":
            for mate in hole.mates:
                mate.mates = [m for m in mate.mates if m is not hole]
            hole.mates = [hole] if way == "piece" else []
        hole.way, hole.why = way, "as ordered"
    kept = [h for h in holes if wanted_part(order, whole.names[h.node])]
    for number in order["pictures"]:
        if not any(h.number == number and h.way != "open" for h in kept):
            raise ValueError(f"picture {number} needs a hole that will be filled")
    return kept, holes


def told(whole, hole):
    return {"hole": hole.number, "part": whole.names[hole.node], "way": hole.way, "why": hole.why,
            "size_mm": round(hole.around / np.pi, 1), "middle_mm": np.round(hole.middle, 1).tolist(),
            **({"bridges_to": hole.partner.number} if hole.partner else {})}


def flap_mode(order):
    return order.get("flaps", "remove") if order.get("without") else "keep"


def selection(order):
    """Inputs to numbered rims in a proposal diagram."""
    return {"model_sha256": parts3d.file_hash(order["model"]), "without": sorted(set(order.get("without", []))),
            "parts": sorted(set(order["parts"])) if "parts" in order else None,
            "cut_out": order.get("cut_out", []), "widen_mm": order.get("widen_mm", 0),
            "flaps": flap_mode(order)}


def propose(order):
    out = Path(order["out"])
    inputs = [order["model"], *order.get("pictures", {}).values()]
    if "order_path" in order:
        inputs.append(order["order_path"])
    inputs.extend(Path(order["folder"]) / row["file"] for row in order.get("copies", {}).values() if "file" in row)
    with proposal_files(out / "holes.json", out / "holes.png", out / "before_proposal.glb", inputs=inputs) as stage:
        return _propose(order, stage)


def _propose(order, out):
    whole, taken = prepared(order, out, preview=True)
    mine, _ = plan(order, whole)
    if mine:
        picture_of_holes(whole, mine, out / "holes.png")
    untraced = {}
    for node, name in whole.names.items():
        if wanted_part(order, name):
            open_edges = int((parts3d.groups_edges(whole, node) == 1).sum())
            missing = open_edges - sum(len(h.loop) for h in mine if h.node == node)
            if missing:
                untraced[name] = missing
    report = {"model": order["model"], "selection": selection(order), "untraced_open_edges": untraced,
              "holes": [told(whole, h) for h in mine], "sheet": "holes.png" if mine else None,
              "next": ('Green rims get filled, red ones stay open. Change one with "holes": {"3": "open"} (ways: '
                       f"{', '.join(WAYS)}), then run: complete.py fill ORDER") if mine else ("open edges do not form fillable rims" if untraced else "nothing is open")}
    parts3d.write_json(out / "holes.json", report)
    return report


def prepared(order, out, *, preview=False):
    """(the model without the triangles the caller wants redone, {stored name: numbers of those triangles})."""
    whole = load(order)
    gone = cut_out(order, whole)
    strip = strip_beside(order, whole) if order.get("widen_mm") else gone & False
    if flap_mode(order) == "remove":
        strip = strip | flaps(order, whole, strip | gone)
        strip = strip | through(order, whole, strip | gone)
        off = np.array([not wanted_part({"without": order["without"]}, whole.names[n]) for n in whole.node])
        strip = strip | cut_loose(whole, off, strip | gone)
    strip &= ~gone
    if not (gone | strip).any():
        return whole, {}
    nodes = list(whole.names)
    names = list(whole.names.values())
    label = np.array([nodes.index(n) for n in whole.node])
    taken = {names[k]: np.flatnonzero((gone | strip)[label == k]) for k in range(len(names))}
    label[gone] = len(names)
    label[strip] = next(k for k, n in enumerate(names) if not wanted_part({"without": order["without"]}, n)) if strip.any() else 0
    scene, _, _ = regroup(whole, label, [*names, "cut_out"])
    if gone.any():
        for node in [i for i in scene.active() if "mesh" in scene.nodes[i] and family(scene.nodes[i]["name"]) == "cut_out"]:
            scene.remove_mesh(node)
    before = out / ("before_proposal.glb" if preview else "before_filling.glb")
    scene.write(before)
    after = parts3d.Whole(before)
    if gone.any():
        a, b = whole.pairs.T
        newly_open = whole.seam[whole.opposed & (gone[a] != gone[b])]
        step = max(np.finfo(float).tiny, whole.size * 2e-7)
        after.fresh = whole.low, step, rim_keys(whole.points[whole.edges[newly_open]], whole.low, step)
    return after, {n: rows for n, rows in taken.items() if len(rows)}


def fill(order):
    out = Path(order["out"])
    saved = out / "holes.json"
    if (order["holes"] or order["pictures"]) and saved.is_file():
        previous = json.loads(saved.read_text()).get("selection")
        current = selection(order)
        # Older proposals omitted the mode. It is known when no part was removed.
        if isinstance(previous, dict) and not current["without"]:
            previous.setdefault("flaps", current["flaps"])
        if previous != current:
            raise ValueError("the numbered hole proposal cannot be reused with this model and geometry selection "
                             "(including flap mode): run complete.py propose again")
    outputs = ["before_filling.glb", "complete.glb", "complete.png", "verify.json", "colours.png", "gaps", "complete.json"]
    if order.get("repaint"):
        outputs.insert(0, "repainted.glb")
    destinations = [out / name for name in outputs]
    unused(*destinations)
    out.mkdir(parents=True, exist_ok=True)
    # Render privately. An input or another fill may arrive after the initial checks.
    with tempfile.TemporaryDirectory(dir=out, prefix=".fill-") as folder:
        stage = Path(folder)
        report = _fill(order, stage)
        unused(*destinations)
        for target in destinations:
            made = stage / target.name
            if made.is_dir():  # the pictures and masks for individual gaps
                target.mkdir()
                for image in made.iterdir():
                    publish_new(image, target / image.name)
            elif made.is_file():
                publish_new(made, target)
        return report


def _fill(order, out):
    whole, taken = prepared(order, out)
    repainted, redrawn = {}, []
    if order.get("repaint"):
        fresh = getattr(whole, "fresh", None)
        whole, repainted, redrawn = uncover.repaint(order, whole, out, [n for n in whole.names if wanted_part(order, whole.names[n])])
        whole.fresh = fresh
    mine, every = plan(order, whole)
    solid = np.ascontiguousarray(whole.tri)
    scene = EditScene(whole.path)
    added, made, pictures, donor_of = {}, {}, [], {}
    size = {n: whole.area[whole.node == n].sum() for n in whole.names}
    rows = []
    for hole in mine:
        row = told(whole, hole)
        if hole.way != "open" and hole.number not in made:
            holes = [hole, hole.partner] if hole.partner else [hole]
            twin, host = hole.twin, holes
            flat = hole.way in ("flat", "join", "piece") or (twin is not None and twin.way in ("flat", "join", "piece"))
            owner = None
            # The side whose surface runs on decides the shape: a sleeve first, then the larger part.
            if twin is not None and not hole.partner and (twin.partner or size[twin.node] > size[hole.node]):
                owner = [twin, twin.partner] if twin.partner else [twin]
            key = tuple(sorted(h.number for h in (owner or host)))
            asked = next((order["copies"][h.number] for h in (hole, twin) if h is not None and h.way == "copy"), None)
            if asked and key not in donor_of:
                donor_of[key] = donors.Donor(whole, (owner or host)[0].node, asked, order["folder"])
            donor = donor_of.get(key)
            if key not in added:
                gone = all(any(k in order.get("without", []) for k in (whole.names[n], family(whole.names[n]))) for n in hole.beside)
                added[key] = sheet_for(whole, owner or host, flat, solid, gone, donor)
            points, faces, rim, notes = added[key]
            turned = owner is not None
            closures = holes.copy()
            if turned and len(owner) == 2:            # both ends of a channel become one surface of this part
                other = owner[0].twin if owner[0].twin is not hole else owner[1].twin
                if other is None or other.node != hole.node or other.way == "open":
                    points, faces, rim, notes = sheet_for(whole, host, flat, solid)
                    turned = False
                else:
                    made[other.number] = hole.number
                    row["also_closes"] = other.number
                    closures.append(other)
            faces = faces[:, ::-1] if turned else faces
            try:
                fits(whole, hole, points, faces, rim, closures)
            except ValueError as error:
                if hole.number in order["holes"] or hole.ordered_bridge:
                    raise ValueError(f"hole {hole.number}: {error}") from error
                row.update(way="open", why=f"left open: {error}")       # nobody ordered this one, so it stays as it is
                made.update({h.number: None for h in closures})
                row.pop("also_closes", None)
                rows.append(row)
                continue
            if hole.partner:
                made[hole.partner.number] = hole.number
            tri = points[faces]
            sleeve = len(rim) < len(points) and not (host[0].band or (owner and owner[0].band)) and (bool(hole.partner) or "also_closes" in row)
            if sleeve and any(h.number in order["pictures"] for h in closures):
                raise ValueError(f"hole {hole.number}: a supplied flat picture cannot colour a sleeve")
            if any(h.number != hole.number and h.number in order["pictures"] for h in closures):
                raise ValueError(f"this shared fill takes its picture under hole {hole.number}")
            ends = [h.middle for h in ((owner if turned else holes) if sleeve else ())]
            chart = Chart(tri, ends[1] - ends[0], (ends[0] + ends[1]) / 2) if sleeve else Chart(tri)
            batches = [b for n, _, _, b in whole.batches if n == hole.node]
            drawn = gap_picture.Draw(order, hole.number, out, family(whole.names[hole.node])) if (
                order.get("colour") == "picture" or hole.number in order["pictures"]) and not sleeve else None
            material, uv, shown, note = colour_hole(scene, batches, tri, chart, order.get("seed", 0) + hole.number,
                                                    order.get("colour") == "plain", None if sleeve else donor, drawn)
            normal = corner_normals(whole, hole.node, points, faces, rim)
            made[hole.number] = hole.number
            pictures.append((hole.number, shown))
            row.update(triangles=len(faces), notes=[*notes, *([note] if note else [])])
            added.setdefault(("node", hole.node), []).append((hole.number, Batch(tri, {"NORMAL": normal, "TEXCOORD_0": uv}, material)))
            if hole.mates and hole is min(hole.mates, key=lambda h: h.number):
                named = next((order["copies"][h.number] for h in hole.mates if h.way == "piece" and h.number in order["copies"]), None)
                new, more = core(order, whole, scene, batches, hole.mates, named)
                added[("node", hole.node)] += [(f"{hole.number}_core_{k}", b) for k, b in enumerate(new, 1)]
                row["core_triangles"] = sum(len(b.points) for b in new)
                row["notes"] += more
        elif hole.number in made:
            if made[hole.number] is None:
                row.update(way="open", why="left open with the hole that belongs to it")
            else:
                row["filled_with"] = made[hole.number]
        rows.append(row)
    pictures += redrawn
    regions = []
    for node in whole.names:
        new = added.get(("node", node), [])
        if not new:
            continue
        kept = scene.doc["meshes"][scene.nodes[node]["mesh"]]
        scene.set_mesh(node, [b for _, b in new])
        fresh = scene.doc["meshes"].pop()
        scene.doc["meshes"].append({**deepcopy(kept), "primitives": [*deepcopy(kept["primitives"]), *fresh["primitives"]]})
        first = int((whole.node == node).sum())
        for number, batch in new:
            regions.append({"id": f"hole_{number}", "part": whole.names[node], "allow": ["shape", "colour"],
                            "triangles": [{"node": whole.names[node], "first": first, "count": len(batch.points)}],
                            "shape": "generated", "colour": "generated"})
            first += len(batch.points)
    for node, name in whole.names.items():
        if name in order.get("without", []) or family(name) in order.get("without", []):
            scene.remove_mesh(node)
    scene.write(out / "complete.glb")
    after = parts3d.Whole(out / "complete.glb")
    filled = bool(regions)
    proof = out / "verify.json"
    parts3d.write_json(proof, verify_order(order, taken, repainted, after, regions))
    if pictures:
        strip = [Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8)) for _, p in pictures]
        strip = [p.resize((max(1, round(p.width * 300 / p.height)), 300)) for p in strip]
        Image.fromarray(np.hstack([np.asarray(p) for p in strip])).save(out / "colours.png")
    closed = {after.names[n]: int((parts3d.groups_edges(after, n) == 1).sum()) for n in after.names}
    report = {"model": order["model"], "result": "complete.glb", "holes": rows, "open_edges": closed,
              "redone_triangles": {n: len(r) for n, r in taken.items()},
              "repainted_triangles": {n: len(r["before"]) for n, r in repainted.items()},
              "verify_order": "verify.json", "sheet": "complete.png"}
    views(parts3d.Whole(order["model"]) if taken or repainted else whole, after, order, out / "complete.png", taken, repainted)
    crossings = check_fill_crossings(proof, filled)
    report.update(crossings=crossings, status="fail" if crossings["status"] == "fail" else "not checked",
                  ok=crossings["status"] in {"pass", "not applicable"})
    parts3d.write_json(out / "complete.json", report)
    return report


def check_fill_crossings(proof, filled):
    review = "Inspect the draft and run verify3d with verify.json. Review inferred shape and colour against the reference."
    if not filled:
        return {"status": "not applicable", "why": "The draft added no fill triangles.", "next": review}
    retry = "Inspect the draft and verify.json, resolve the reported check problem, then run verify3d again."
    try:
        checked = verify_edit.check(proof)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, ImportError, np.linalg.LinAlgError) as error:
        return {"status": "not checked", "why": f"Protected-surface crossing check could not run: {error}", "next": retry}
    shape = checked["checks"]["shape"]
    pairs = shape["surface_crossing_pairs"]
    if pairs:
        first = next(issue for issue in checked["issues"] if "protected_location" in issue)
        return {"status": "fail", "pairs": pairs, "witness": first, "why": first["why"],
                "next": "Inspect the witness in the draft, revise the rim or fill, then verify again with verify3d."}
    if shape["status"] != "pass":
        problem = next((issue["why"] for issue in checked["issues"] if issue["channel"] == "shape"),
                       shape.get("note", "protected triangles could not be fully matched"))
        return {"status": "not checked", "why": f"Protected-surface crossing check was incomplete: {problem}", "next": retry}
    return {"status": "pass", "pairs": 0,
            "why": "No new protected-surface crossings detected. The new surface is inferred.", "next": review}


def verify_order(order, taken, repainted, after, regions):
    """What verify_edit.py needs: the caller's own file, the result, and every place where they may differ."""
    first = parts3d.Whole(order["model"])
    left = set(after.names.values())
    for name, rows in taken.items():
        regions.append({"id": f"redone_{name}", "part": name, "allow": ["shape", "colour"],
                        "before_triangles": [{"node": name, "first": a, "count": n} for a, n in runs(rows)]})
    for name, row in repainted.items():
        old = np.arange(int((first.node == next(n for n, v in first.names.items() if v == name)).sum()))
        old = np.delete(old, taken.get(name, []))[row["before"]]
        regions.append({"id": f"repainted_{name}", "part": name, "allow": ["colour"], "colour": "generated",
                        "triangles": [{"node": name, "first": row["first"], "count": len(old)}],
                        "before_triangles": [{"node": name, "first": a, "count": n} for a, n in runs(old)]})
    for node, name in first.names.items():
        if name not in left:
            regions.append({"id": f"without_{name}", "part": name, "allow": ["shape", "colour"],
                            "before_triangles": [{"node": name, "first": 0, "count": int((first.node == node).sum())}]})
    return {"version": 1, "before": order["model"], "after": "complete.glb", "regions": regions,
            "parts": [{"id": n, "before": [n], "after": [n] if n in left else []} for n in first.names.values()]}


def views(before, after, order, path, taken, repainted, side=640):
    """Before, after, and after with the new surface marked."""
    turn = parts3d.broad_side(before.points)
    turns = ((turn, 18), (turn + 180, 18), (turn, -25))
    eyes = [parts3d.Eye(before), parts3d.Eye(after)]
    eyes[1].gain = eyes[0].gain
    count = {before.names[n]: int((before.node == n).sum()) - len(taken.get(before.names[n], ()))
             - len(repainted.get(before.names[n], {}).get("before", ())) for n in before.names}
    new = np.zeros(len(after), bool)
    for n, name in after.names.items():
        mine = np.flatnonzero(after.node == n)
        new[mine[count.get(name, 0):]] = True
    rows = []
    for cam in parts3d.cameras(before.points, side, turns):
        one, two = (e.look(cam) for e in eyes)
        mark = parts3d.on_paper(two[0]).astype(float)
        on = (two[1] >= 0) & new[two[1]]
        mark[on] = .55 * mark[on] + .45 * np.array([255, 0, 200])
        rows.append(np.hstack([parts3d.on_paper(one[0]), parts3d.on_paper(two[0]), mark.astype(np.uint8)]))
    Image.fromarray(np.vstack(rows)).save(path)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("propose", "fill"))
    parser.add_argument("order", type=Path)
    args = parser.parse_args(argv)
    order = read_order(args.order)
    return propose(order) if args.action == "propose" else fill(order)


def main(argv=None):
    try:
        answer = {"ok": True, **run(argv)}
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        answer = {"ok": False, "error": str(error) or type(error).__name__}
    print(json.dumps(answer))
    return 0 if answer["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
