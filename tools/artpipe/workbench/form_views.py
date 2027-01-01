"""Where each part shows in every picture of a registered sheet, and its outline in millimetres.

    python form_views.py FORM.json --out regions.jpg
    python form_views.py SHEET.json --look VIEW [--box LEFT TOP RIGHT BOTTOM] --out look.png     a picture with rulers in pixels and mm

A part names a few pixels where it shows ("seen"). From these the pictures are divided among the parts: a division follows the
colour steps in the picture, and the outline of the whole object carries it on to the pictures without named pixels.
"""
import argparse
import colorsys
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from workbench.output_paths import unused
from capabilities.retexture.raster import nearest_faces
from workbench import carved, carved_evidence, carved_mesh
from workbench.form import FormError
from workbench.sight import Sight, from_glb

cv2.setNumThreads(1)
SKY, OTHER = -2, -1
LAB_WEIGHT = np.array([.55, 1.4, 1.4], dtype=np.float32)


def keep_memory():
    """Freed memory stays with the process. Large pictures come and go here, and on a full machine each new one waits for its pages."""
    import ctypes
    try:
        libc = ctypes.CDLL("libc.so.6")
        for name, value in ((-4, 0), (-1, 2 ** 31 - 1), (-2, 2 ** 28)):    # M_MMAP_MAX, M_TRIM_THRESHOLD, M_TOP_PAD
            libc.mallopt(name, value)
    except (OSError, AttributeError):                   # another system: only slower
        pass


def give_back():
    """Hand freed memory back to the system, before another program needs it."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def inside(mask):
    """How many pixels each place of a mask lies inside it."""
    return cv2.distanceTransform(np.ascontiguousarray(mask, "u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def nearest(mask):
    """(row, column) of the nearest place of a mask, for every pixel."""
    _, label = cv2.distanceTransformWithLabels(np.ascontiguousarray(~mask, "u1"), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    own = np.zeros((2, label.max() + 1), int)
    at = np.nonzero(mask)
    own[0][label[at]], own[1][label[at]] = at
    return own[0][label], own[1][label]


class Shot:
    """One registered picture."""

    def __init__(self, entry, folder, whole=True):
        self.name, self.whole = entry["name"], whole
        with Image.open(folder / entry["image"]) as im:
            rgba = np.asarray(im.convert("RGBA"))
        self.rgb, self.alpha = rgba[..., :3], rgba[..., 3].astype(np.float32) / 255
        self.cam = Sight.read(entry, (rgba.shape[1], rgba.shape[0]))
        self.solid = self.alpha >= .5
        self._lab = None

    @property
    def lab(self):
        """Smoothed colour with lightness counting less, because light changes it more than the material does."""
        if self._lab is None:
            soft = cv2.bilateralFilter(self.rgb.astype(np.float32) / 255, 7, .12, 3)
            self._lab = cv2.cvtColor(soft, cv2.COLOR_RGB2LAB) * LAB_WEIGHT
        return self._lab

    def flat(self, xy):
        """Pixels as (u, v) mm along the picture's right and up from the origin of the model."""
        xy = np.asarray(xy, float)
        cam = self.cam
        return np.stack([(xy[..., 0] - cam.pixel[0]) / cam.scale + cam.at @ cam.right,
                         (cam.pixel[1] - xy[..., 1]) / cam.scale + cam.at @ cam.up], -1)

    def paper(self, uv):
        uv = np.asarray(uv, float)
        cam = self.cam
        return np.stack([(uv[..., 0] - cam.at @ cam.right) * cam.scale + cam.pixel[0],
                         cam.pixel[1] - (uv[..., 1] - cam.at @ cam.up) * cam.scale], -1)


def shots_of(sheet):
    sheet = Path(sheet)
    doc = json.loads(sheet.read_text())
    out = {v["name"]: Shot(v, sheet.parent) for v in doc["views"] if v.get("reference", True)}
    for d in doc.get("details", ()):
        out[d["name"]] = Shot({"name": d["name"], "image": d["standard"], **d["camera"]}, sheet.parent, False)
    done = set()
    for shot in out.values():
        twin = opposite(shot, out)
        if twin is not None and twin.name not in done:
            done.add(shot.name)
            meet(shot, twin)
    return doc, out


def through(shot, twin, image):
    """A picture of the opposite camera as this one would see it."""
    h, w = shot.solid.shape
    at = twin.paper(shot.flat(np.stack(np.meshgrid(np.arange(w) + .5, np.arange(h) + .5), -1)) * mirror(shot, twin)).astype(np.float32) - .5
    return cv2.remap(image.astype(np.float32), at[..., 0], at[..., 1], cv2.INTER_LINEAR)


def meet(shot, twin, most=3.):
    """Two opposite pictures show one outline. A shift between them is shared, so that no part is measured twice."""
    a, b = (cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5) for m in (shot.alpha, through(shot, twin, twin.alpha)))
    try:
        _, move = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION, (3, 60, 1e-6))
    except cv2.error:
        return
    x, y = move[:, 2]
    if .05 < np.hypot(x, y) < most:                     # the twin's outline lies at +(x, y) in this picture
        shot.cam.pixel = shot.cam.pixel - np.array([x, y]) / 2
        ways = mirror(shot, twin)
        twin.cam.pixel = twin.cam.pixel + np.array([x * ways[0], y * ways[1]]) / 2


def opposite(shot, shots):
    return next((s for s in shots.values() if s.whole and shot.whole and s is not shot and s.cam.distance is None and shot.cam.distance is None
                 and np.linalg.norm(s.cam.back + shot.cam.back) < 1e-6 and abs(s.cam.scale - shot.cam.scale) < 1e-9), None)


def pieces(shot):
    """Small patches of one colour: (patch of each pixel, colour of each, neighbours, shared border in pixels)."""
    ys, xs = np.nonzero(shot.solid)
    cut = slice(max(0, ys.min() - 1), ys.max() + 2), slice(max(0, xs.min() - 1), xs.max() + 2)
    solid, lab = shot.solid[cut], shot.lab[cut]
    side = max(5, int(np.sqrt(solid.sum() / 4500)))
    flat = np.clip((lab - lab[solid].min(0)) / max(float(np.ptp(lab[solid], axis=0).max()), 1e-6) * 255, 0, 255).astype("u1")
    slope = cv2.morphologyEx(flat, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")).sum(2).astype(np.int32)
    h, w = solid.shape
    slope[~solid] = 1 << 20
    high, wide = -(-h // side), -(-w // side)
    cells = np.full((high * side, wide * side), 1 << 20, np.int32)
    cells[:h, :w] = slope
    cells = cells.reshape(high, side, wide, side).swapaxes(1, 2).reshape(high * wide, -1)
    at, ok = cells.argmin(1), cells.min(1) < 1 << 20
    row, col = np.divmod(np.arange(high * wide), wide)
    marks = np.zeros((h, w), np.int32)
    marks[(row * side + at // side)[ok], (col * side + at % side)[ok]] = np.arange(2, 2 + ok.sum())
    marks[~solid] = 1
    lines = cv2.watershed(np.ascontiguousarray(flat), marks)
    near = nearest(lines > 1)
    full = np.where(solid, lines[near] - 2, -1)
    ids, back = np.unique(full[solid], return_inverse=True)
    patch = np.full(shot.solid.shape, -1, int)
    own = np.full((h, w), -1, int)
    own[solid] = back
    patch[cut] = own
    n = len(ids)
    size = np.bincount(back, minlength=n)
    mean = np.stack([np.bincount(back, lab[..., k][solid], n) / size for k in range(3)], 1)
    pairs = np.concatenate([np.stack([a[(a != b) & (a >= 0) & (b >= 0)], b[(a != b) & (a >= 0) & (b >= 0)]], 1)
                            for a, b in ((own[:, :-1], own[:, 1:]), (own[:-1], own[1:]))])
    pairs, shared = np.unique(np.sort(pairs, 1), axis=0, return_counts=True)
    return patch, mean, pairs, shared / side


def cut_apart(cost, pairs, weight, start, sweeps=3):
    """The labelling of patches with the least cost, neighbours with different labels paying `weight`. By repeated two-way cuts."""
    label, n = start.copy(), len(cost)
    p, q = pairs.T
    for _ in range(sweeps):
        before = label.copy()
        for a in range(cost.shape[1]):
            keep, take = cost[np.arange(n), label], cost[:, a].copy()
            v00, v01, v10 = weight * (label[p] != label[q]), weight * (label[p] != a), weight * (label[q] != a)
            # Pair costs as one-way links between the patches with the rest put on each patch.
            np.add.at(take, p, v10)
            keep = keep + np.bincount(p, v00, n)
            np.add.at(take, q, -v10)
            link = np.maximum(v01 + v10 - v00, 0)
            low = np.minimum(keep, take)
            source, sink = take - low, keep - low       # on the source side a patch keeps its label
            rows = np.concatenate([np.full(n, n), np.arange(n), p])
            cols = np.concatenate([np.arange(n), np.full(n, n + 1), q])
            caps = np.rint(np.concatenate([source, sink, link]) * 1000).astype(np.int32)
            graph = sparse.csr_matrix((caps, (rows, cols)), shape=(n + 2, n + 2))
            flow = maximum_flow(graph, n, n + 1)
            rest = graph - flow.flow
            rest.data = np.maximum(rest.data, 0)
            rest.eliminate_zeros()
            side = np.zeros(n + 2, bool)
            side[breadth_first_order(rest, n, return_predecessors=False)] = True
            label = np.where(side[:n], label, a)
        if (label == before).all():
            break
    return label


def evens(ids, mean, pairs, near=3.):
    """The connected patches around each of `ids` that have nearly its colour."""
    out = [np.asarray(ids, int)]
    for k in ids:
        like = np.linalg.norm(mean - mean[k], axis=1) < near
        p = pairs[like[pairs].all(1)]
        _, group = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(p)), tuple(p.T)), shape=(len(mean),) * 2), directed=False)
        out.append(np.flatnonzero(group == group[k]))
    return np.unique(np.concatenate(out))


def without_islands(best, known, pairs, shared, colour):
    """Patches of a part that hang together with none of its known places go to the neighbour with the longest border,
    unless their colours speak clearly for the part."""
    for _ in range(len(known)):
        same = best[pairs[:, 0]] == best[pairs[:, 1]]
        _, group = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(same.sum()), tuple(pairs[same].T)), shape=(len(best),) * 2), directed=False)
        held = np.zeros(group.max() + 1, bool)
        for c, ids in enumerate(known):
            held[group[ids[best[ids] == c]]] = True
        loose = ~held[group]
        border = ~same & (loose[pairs[:, 0]] != loose[pairs[:, 1]])
        if not border.any():
            return best
        votes = np.zeros((len(held), len(known)))
        for a, b in (pairs[border].T, pairs[border][:, ::-1].T):
            ok = loose[a]
            np.add.at(votes, (group[a[ok]], best[b[ok]]), shared[border][ok])
        to, count = votes.argmax(1), np.maximum(np.bincount(group), 1)
        against = np.bincount(group, colour[np.arange(len(best)), to[group]] - colour[np.arange(len(best)), best]) / count
        move = loose & ((votes.sum(1) > 0) & (against < 1.5))[group]
        if not move.any():
            return best
        best = np.where(move, to[group], best)
    return best


def divide(shot, seeds, made=None, hint=None, inks=None):
    """The part of each pixel: an index, SKY outside the object or OTHER where no named pixel leads.
    `seeds` maps the index to a list of pixel lists and masks. Colour like that around the named pixels and a short way without colour
    steps speak for a part, borders cost least along colour steps. `hint` is a first idea of the part of each pixel, `inks` are
    colours of the parts from other pictures."""
    label = np.where(shot.solid, OTHER, SKY)
    patch, mean, pairs, shared = made or pieces(shot)
    n, known, named = len(mean), {}, {}
    size = np.bincount(patch[patch >= 0], minlength=n)
    for i, marks in seeds.items():
        for where in marks:
            if isinstance(where, np.ndarray):
                ids = np.flatnonzero(np.bincount(patch[where & (patch >= 0)], minlength=n) > .6 * size)
            else:
                xy = np.asarray(where, int).reshape(-1, 2)
                h, w = patch.shape
                ok = (xy >= 0).all(1) & (xy[:, 0] < w) & (xy[:, 1] < h)
                ids = np.unique(patch[xy[ok, 1], xy[ok, 0]])
                ids = named[i] = ids[ids >= 0]
            if len(ids):
                known[i] = np.union1d(known.get(i, np.empty(0, int)), ids).astype(int)
    for i, ids in named.items():                        # a named pixel counts for more than what other pictures say
        for j in known:
            if j != i:
                known[j] = np.setdiff1d(known[j], np.setdiff1d(ids, named.get(j, [])))
    grown = {i: evens(ids, mean, pairs) for i, ids in named.items() if len(ids)}
    for i, ids in grown.items():                        # the even patch around a named pixel goes with it, unless two parts claim it
        for j, others in [*grown.items(), *named.items()]:
            if j != i:
                ids = np.setdiff1d(ids, others)
        known[i] = np.union1d(known[i], ids).astype(int)
    known = {i: ids for i, ids in known.items() if len(ids)}
    if not known:
        return label
    keys = list(known)
    step = np.linalg.norm(mean[pairs[:, 0]] - mean[pairs[:, 1]], axis=1)
    graph = sparse.coo_matrix((step ** 2 + .3, tuple(pairs.T)), shape=(n, n)).tocsr()
    far = np.stack([dijkstra(graph, directed=False, indices=known[k], min_only=True) for k in keys], 1)
    reached = np.isfinite(far.min(1))
    far = np.where(np.isfinite(far), far, 1e6)
    share = far / np.maximum(far.sum(1, keepdims=True), 1e-9)
    off = np.empty((n, len(keys)))
    for c, k in enumerate(keys):
        own = np.union1d(known[k], np.flatnonzero((share[:, c] < .12) & (far[:, c] < np.quantile(far[reached, c], .25))))
        own = np.concatenate([mean[own], inks[k]]) if inks and len(inks.get(k, ())) else mean[own]
        off[:, c] = np.maximum(cKDTree(own).query(mean, k=min(3, len(own)))[0].reshape(n, -1).mean(1), 1.)
    # Which part's colours are nearer counts, not how near: light and dirt move all of them.
    colour = 5 * off ** 2 / (off ** 2).sum(1, keepdims=True) if len(keys) > 1 else 0 * off
    cost = colour + 2.5 * share
    if hint is not None:                                # the share of a patch that the hint gives to another part
        best = np.sort(colour, 1)
        trust = np.where(best[:, 1] - best[:, 0] < 1.5, 4, 1) if len(keys) > 1 else 0          # it counts most where colours do not tell
        for c, k in enumerate(keys):
            cost[:, c] += trust * np.bincount(patch[(patch >= 0) & (hint >= 0) & (hint != k)], minlength=n) / size
    for c, k in enumerate(keys):
        cost[known[k]] = 1e4
        cost[known[k], c] = 0
    weight = 3 * shared * np.exp(-step ** 2 / 40) + .15 * shared
    best = without_islands(cut_apart(cost, pairs, weight, cost.argmin(1)), [known[k] for k in keys], pairs, shared, colour)
    names = np.array(keys)
    label[patch >= 0] = np.where(reached, names[best], OTHER)[patch[patch >= 0]]
    return snapped(shot, label, 2)


def snapped(shot, label, band):
    """Move the borders between parts onto the strongest colour step close by."""
    ids = [k for k in np.unique(label) if k >= 0]
    if len(ids) < 2:
        return label
    marks = np.zeros(label.shape, np.int32)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1,) * 2)
    label = label.astype(np.int16)
    around = np.ones((3, 3), "u1")
    border = cv2.dilate(np.where(label == SKY, np.int16(-9), label), around) != cv2.erode(np.where(label == SKY, np.int16(999), label), around)
    border &= shot.solid
    wide = cv2.dilate(border.astype("u1"), disc) > 0
    # A border against the sky is kept as it is: only borders between two parts move.
    square = np.ones((2 * band + 1,) * 2, "u1")
    two = cv2.dilate(np.where(label < 0, np.int16(-9), label), square) != cv2.erode(np.where(label < 0, np.int16(999), label), square)
    open_ = wide & two & shot.solid
    for n, k in enumerate(ids, 1):
        marks[(label == k) & ~open_] = n
    small = [n for n, k in enumerate(ids, 1) if not (marks == n).any()]
    for n in small:                                     # a part thinner than the band keeps its middle
        own = label == ids[n - 1]
        inner = inside(own)
        marks[own & (inner >= .7 * inner.max())] = n
    marks[~shot.solid] = len(ids) + 1
    flat = np.clip(shot.lab - shot.lab.min((0, 1)), 0, 255)
    flat = (flat / max(float(flat.max()), 1e-6) * 255).astype("u1")
    lines = cv2.watershed(np.ascontiguousarray(flat), marks.copy())
    near = nearest(lines > 0)
    full = lines[near]
    out = label.copy()
    for n, k in enumerate(ids, 1):
        out[shot.solid & open_ & (full == n)] = k
    return out


def hull(doc, sheet, steps=150):
    """A coarse surface that fills the outlines of all whole pictures: (points, triangles)."""
    _, views = carved_evidence.read_sheet(Path(sheet), {}, Path(sheet).parent)
    masks = [v for v in views.values() if v.mask is not None]
    low, high = reach(masks)
    step = float((high - low).max() / steps)
    low = low - 4 * step
    shape = tuple(np.ceil((high - low) / step).astype(int) + 5)
    field, _ = carved.volume(low, shape, step, masks, (), (), .8 * step, .5)
    points, _, triangles, *_ = carved_mesh.extract(field, low, step)
    return points, triangles


def reach(masks):
    """The box around the object, from the outlines of the straight views."""
    low, high = np.full(3, -np.inf), np.full(3, np.inf)
    for v in masks:
        ys, xs = np.nonzero(v.mask == 255)
        cam = v.camera
        for axis, at, sign in ((cam.right, xs, 1), (cam.up, ys, -1)):
            k = int(np.abs(axis).argmax())
            if abs(axis[k]) > .999:
                ends = [((e - cam.pixel[0 if sign > 0 else 1]) * sign / cam.scale + cam.at @ axis) * np.sign(axis[k]) for e in (at.min(), at.max() + 1)]
                low[k], high[k] = max(low[k], min(ends)), min(high[k], max(ends))
    if not np.isfinite([low, high]).all():
        raise ValueError("the sheet needs straight views from the front or back, a side and above or below")
    return low, high


class Regions:
    """The division of every picture among the parts of a form."""

    def __init__(self, form, sheet, cache=None):
        self.doc, self.shots = shots_of(sheet)
        self.names = [p["name"] for p in form["parts"]]
        kinds = [p.get("material") or p["name"] for p in form["parts"]]
        self.looks = {n: kinds.index(k) for n, k in zip(self.names, kinds)}       # parts of one material share a number
        self.sheet = Path(sheet)
        seeds, faults = {n: {} for n in self.shots}, []
        for i, part in enumerate(form["parts"]):
            for view, pixels in part.get("seen", {}).items():
                solid, found = self.shots[view].solid, []
                ys, xs = np.nonzero(solid)
                for x, y in pixels:                     # a pixel a little beside a thin part means the part
                    k = np.hypot(xs - x, ys - y).argmin()
                    if np.hypot(xs[k] - x, ys[k] - y) > 10:
                        faults.append(FormError(part["name"], f"seen.{view}", f"pixel [{x}, {y}] shows no object there", f"a pixel in the middle of the part; the object is next to it at [{xs[k]}, {ys[k]}]"))
                    found.append([int(xs[k]), int(ys[k])])
                seeds[view][i] = found
        if faults:
            faults[0].faults = [f.row for f in faults]
            raise faults[0]
        self.label, self.fields, self.seeds, self.inks = {}, {}, seeds, None
        self.memo = {}                                  # shapes already made from this division
        made_from = hashlib.sha256(Path(__file__).read_bytes() + self.sheet.read_bytes())
        for shot in self.shots.values():
            made_from.update(shot.rgb.tobytes() + shot.alpha.tobytes())
        key = json.dumps([made_from.hexdigest(), self.names, {v: {str(k): p for k, p in s.items()} for v, s in seeds.items()}], sort_keys=True)
        saved = Path(cache) if cache else None
        if saved and saved.is_file():
            with np.load(saved, allow_pickle=False) as old:
                if str(old["key"]) == key:
                    self.label = {n: old[f"v{i}"].astype(int) for i, n in enumerate(self.shots)}
        if not self.label:
            if len(self.names) == 1:
                self.label = {n: np.where(s.solid, 0, SKY) for n, s in self.shots.items()}
            else:
                self.spread(seeds)
            if saved:
                np.savez_compressed(saved, key=key, **{f"v{i}": self.label[n].astype("i2") for i, n in enumerate(self.shots)})

    def spread(self, seeds):
        """Divide the picture that names most parts, carry the parts over the surface of the whole object to the others, then
        divide every picture once more with what all of them say together."""
        points, faces = hull(self.doc, self.sheet)
        ids, parts = {}, range(len(self.names))
        for name, shot in self.shots.items():
            xy, depth = shot.cam.project(points)
            ids[name] = nearest_faces(xy, faces, depth, shot.cam.size)
        way = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]
        votes = {}
        pieces_ = {v: pieces(s) for v, s in self.shots.items()}
        self.colours(seeds, pieces_)

        def share(v):
            """What the other pictures know of the surface in this one."""
            total = sum((w for n, w in votes.items() if n != v), np.zeros((len(faces), len(self.names))))
            known = total.sum(1) > 0
            sure = np.where(known & (total.max(1) > .7 * total.sum(1)), total.argmax(1), -1)
            seen = np.where(ids[v] >= 0, sure[ids[v]], -1)
            return seen, float((seen >= 0).sum() / max(1, (ids[v] >= 0).sum()))

        def settle(v, seen):
            shot, marks = self.shots[v], {}
            for i in parts:
                own = (inside(seen == i) > (3 if shot.whole else 12)) & shot.solid
                if own.sum() >= 6 and i not in seeds[v]:
                    marks[i] = [own]
            for i, pixels in seeds[v].items():
                marks[i] = [*marks.get(i, []), pixels]
            self.label[v] = divide(shot, marks, pieces_[v], inks=self.inks)
            votes[v] = self.vote(v, ids[v], way)

        first = max(self.shots, key=lambda v: (len(seeds[v]), self.shots[v].whole))
        settle(first, np.full(ids[first].shape, -1))
        left = [v for v in self.shots if v != first]
        while left:                                     # next the picture that already knows most of its surface
            known = {v: share(v) for v in left}
            v = max(left, key=lambda n: known[n][1] + .2 * len(seeds[n]))
            settle(v, known[v][0])
            left.remove(v)
        for v in self.shots:
            settle(v, share(v)[0])

    def colours(self, seeds, made=None):
        """The colours of each part around its named pixels in all pictures."""
        out = {}
        for v, marks in seeds.items():
            if not marks:
                continue
            patch, mean, pairs, _ = made[v] if made else pieces(self.shots[v])
            for i, pixels in marks.items():
                xy = np.asarray(pixels, int)
                ids = patch[xy[:, 1], xy[:, 0]]
                out.setdefault(i, []).append(mean[evens(ids[ids >= 0], mean, pairs)])
        self.inks = {i: np.concatenate(m) for i, m in out.items()}
        return self.inks

    def improve(self, owners):
        """Divide the pictures again with a first model as a hint: `owners` maps a view to the part of each pixel, -1 beside it."""
        if len(self.names) < 2:
            return
        made = {v: pieces(self.shots[v]) for v in owners}
        for v, own in owners.items():
            shot, marks = self.shots[v], {}
            for i in range(len(self.names)):
                if i in self.seeds[v]:                  # what the form names in this picture is surer than a first model
                    continue
                deep = inside((own == i) & shot.solid)
                sure = deep > max(3., .35 * deep.max())
                if sure.any() and deep.max() > 1.5:
                    marks[i] = [sure]
            for i, pixels in self.seeds[v].items():
                marks[i] = [*marks.get(i, []), pixels]
            self.label[v] = divide(shot, marks, made[v], own, self.inks or self.colours(self.seeds))
        self.fields, self.memo = {}, {}

    def vote(self, view, face, way):
        label, shot = self.label[view], self.shots[view]
        out = np.zeros((len(way), len(self.names)))
        hit = (face >= 0) & (label >= 0)
        slope = np.abs(way[face[hit]] @ shot.cam.back)
        np.add.at(out, (face[hit], label[hit]), slope ** 2 * (1. if shot.whole else .1))
        return out

    def mask(self, part, view):
        """255 where the part shows, 0 where it certainly is not, 127 where another part may hide it."""
        label = self.label[view]
        i = self.names.index(part)
        return np.select([label == i, label == SKY], [255, 0], 127).astype("u1")

    def field(self, part, view, both=True):
        if (part, view, both) not in self.fields:
            self.fields[part, view, both] = self._field(part, view, both)
        return self.fields[part, view, both]

    def _field(self, part, view, both):
        """Smooth share of the part at each pixel, .5 at its border, along the sky from the coverage of the picture.
        An opposite picture of the same outline is averaged in, so noise counts half. Without a part: of the whole object."""
        shot = self.shots[view]
        own = (shot.solid if part is None else self.label[view] == self.names.index(part)).astype(np.float32)
        if len(self.names) > 1 and part is not None:                         # a border between two parts is a soft line, not a chain of patches
            shape = cv2.GaussianBlur((self.label[view] != SKY).astype(np.float32), (0, 0), 2.)
            even = cv2.GaussianBlur(own, (0, 0), 2.) / np.maximum(shape, 1e-3)
            hidden = cv2.dilate(((self.label[view] >= 0) & (own == 0)).astype("u1"), np.ones((9, 9), "u1")) > 0
            own = np.where(hidden & (self.label[view] != SKY), np.clip((even - .5) * 3 + .5, 0, 1), own).astype(np.float32)
        near = cv2.dilate(own, np.ones((3, 3), "u1"))
        beside = near * (self.label[view] == SKY) * shot.alpha         # half covered pixels just outside belong to it
        soft = cv2.GaussianBlur(np.maximum(own * np.where(shot.solid, np.maximum(shot.alpha, .5), 0), beside).astype(np.float32), (0, 0), .6)
        twin = opposite(shot, self.shots) if both else None
        if twin is not None:
            other = self.field(part, twin.name, False)
            back = through(shot, twin, other)
            a, b = soft > .5, back > .5
            if (a | b).any() and (a & b).sum() > .88 * (a | b).sum():
                soft = blend(soft, back)
        return soft + (.05 if both else 0)              # smoothing takes a tenth of a pixel off every edge


def mirror(shot, twin):
    return np.array([np.sign(shot.cam.right @ twin.cam.right), np.sign(shot.cam.up @ twin.cam.up)])


def blend(a, b):
    """The outline halfway between two outlines."""
    def distance(m):
        own = m > .5
        d = inside(own) - inside(~own)
        d = d - .5 * np.sign(d)
        edge = np.abs(d) < 1
        d[edge] = np.clip((m[edge] - .5) * 1.6, -1, 1)
        return d
    one, two = distance(a), distance(b)
    both = np.where(np.abs(one - two) < 2.5, (one + two) / 2, one)      # where they differ by more, this picture shows its own
    return np.clip(both / 1.6 + .5, 0, 1).astype(np.float32)


def even(line, soft=3., most=.55, sharp=38.):
    """A closed pixel outline without the steps of slanted edges: smoothed along each run between two corners. Steps move
    by half a pixel at most; where a smooth line would lie further off, there are teeth or other small shapes, and they stay."""
    p = np.asarray(line, float)
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(p, -1, 0) - p, axis=1))])
    n = int(way[-1] * 2)
    if n < 24:
        return p
    t = np.arange(n) * way[-1] / n
    closed = np.vstack((p, p[:1]))
    q = np.stack([np.interp(t, way, closed[:, k]) for k in (0, 1)], 1)
    # The turn is read from calm lines, so that a step of one pixel is no corner.
    calm = ndimage.gaussian_filter1d(q, 2, axis=0, mode="wrap")
    k = min(9, n // 8)
    a, b = calm - np.roll(calm, k, 0), np.roll(calm, -k, 0) - calm
    turn = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    corners = np.flatnonzero((turn > sharp) & (turn >= ndimage.maximum_filter1d(turn, 2 * k + 1, mode="wrap") - 1e-9))
    corners = corners[np.diff(corners, prepend=-9) > 1] if len(corners) else corners
    if not len(corners):
        out = ndimage.gaussian_filter1d(q, 2 * soft, axis=0, mode="wrap")
    else:
        out, ring = q.copy(), np.roll(q, -corners[0], 0)
        ends = [*(corners - corners[0]), n]
        ring = np.vstack((ring, ring[:1]))
        for lo, hi in zip(ends[:-1], ends[1:]):
            run = ring[lo:hi + 1]
            r = min(len(run) - 1, int(8 * soft))
            if r < 3:
                continue
            long = np.vstack((2 * run[0] - run[r:0:-1], run, 2 * run[-1] - run[-2:-r - 2:-1]))
            out[(np.arange(lo, hi) + corners[0]) % n] = ndimage.gaussian_filter1d(long, 2 * soft, axis=0)[r:r + hi - lo]
    move = out - q
    far = ndimage.maximum_filter1d(np.linalg.norm(move, axis=1), int(8 * soft) + 1, mode="wrap")
    share = ndimage.gaussian_filter1d(np.clip((1.6 * most - far) / (.6 * most), 0, 1), 2 * soft, mode="wrap")
    return q + move * share[:, None]


def dense(line, step=.5):
    """A closed outline as points at even steps."""
    closed = np.vstack((line, line[:1]))
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    t = np.arange(0, way[-1], step)
    return np.stack([np.interp(t, way, closed[:, k]) for k in (0, 1)], 1)


def contours(field, least=8., tolerance=.06):
    """Closed outlines at .5 as pixel polygons, largest first. A negative area is a hole."""
    out = []
    for line in find_contours(np.pad(field, 1), .5):
        if len(line) < 4 or np.abs(line[0] - line[-1]).max() > 1e-6:
            continue
        xy = line[:-1, ::-1] - 1 + .5
        area = .5 * float((xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]).sum())
        if abs(area) < least:
            continue
        xy = even(xy)
        thin = cv2.approxPolyDP(xy.astype(np.float32)[:, None], tolerance, True)[:, 0].astype(float)
        if len(thin) >= 3:
            out.append((area, thin))
    return sorted(out, key=lambda r: -abs(r[0]))


def patch_at(shot, at, hole=False):
    """The patch of even colour around a pixel, or the opening around it: a smooth mask."""
    x, y = (int(c) for c in at)
    h, w = shot.solid.shape
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"pixel {list(at)} lies outside the picture {shot.name} of {w} x {h}")
    if hole:
        if shot.solid[y, x]:
            raise ValueError(f"pixel {list(at)} in {shot.name} shows the object, not an opening")
        labels, _ = ndimage.label(~shot.solid)
        own = labels == labels[y, x]
        if own[0].any() or own[-1].any() or own[:, 0].any() or own[:, -1].any():
            own_edge = True
        else:
            own_edge = False
        soft = np.where(cv2.dilate(own.astype("u1"), np.ones((3, 3), "u1")) > 0, 1 - shot.alpha, 0)
        return cv2.GaussianBlur(soft.astype(np.float32), (0, 0), .6), own_edge
    if not shot.solid[y, x]:
        raise ValueError(f"pixel {list(at)} in {shot.name} shows no object")
    # Grow from the pixel's own colour, then let the colour models of patch and surroundings settle the border.
    lab = shot.lab
    seed = np.median(lab[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3), 0)
    step = np.linalg.norm(lab - seed, axis=2)
    grown = []
    for limit in (4, 5.5, 7.5, 10, 13, 17, 22):
        labels, _ = ndimage.label((step < limit) & shot.solid)
        if labels[y, x] and (labels == labels[y, x]).sum() >= 30:
            grown.append(ndimage.binary_fill_holes(labels == labels[y, x]))
    if not grown:
        raise ValueError(f"no even patch around pixel {list(at)} in {shot.name}; give points_px along its edge")
    # The patch that grows least when more colours are let in has a clear border.
    sizes = np.array([g.sum() for g in grown], float)
    growth = sizes[1:] / sizes[:-1]
    burst = int((growth > 1.8).argmax()) if (growth > 1.8).any() else len(growth)       # there it runs over its border
    own = grown[int(growth[:burst].argmin()) if burst else 0]
    size = max(3, int(np.sqrt(own.sum()) * .06))
    rough = np.full(own.shape, cv2.GC_BGD, "u1")
    wide = cv2.dilate(own.astype("u1"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * size + 1,) * 2)) > 0
    rough[wide & shot.solid] = cv2.GC_PR_BGD
    rough[own] = cv2.GC_PR_FGD
    rough[ndimage.binary_erosion(own, iterations=size)] = cv2.GC_FGD
    ys, xs = np.nonzero(wide)
    cut = slice(max(0, ys.min() - 20), ys.max() + 21), slice(max(0, xs.min() - 20), xs.max() + 21)
    part = np.ascontiguousarray(rough[cut])
    try:
        cv2.grabCut(np.ascontiguousarray(shot.rgb[cut]), part, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        got = np.zeros_like(own)
        got[cut] = (part == cv2.GC_FGD) | (part == cv2.GC_PR_FGD)
        labels, _ = ndimage.label(got)
        got = ndimage.binary_fill_holes(labels == labels[y, x]) if labels[y, x] else own
        own = got if .5 * own.sum() < got.sum() < 2 * own.sum() else own
    except cv2.error:
        pass
    own = cv2.morphologyEx(own.astype("u1"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, size | 1),) * 2))
    return cv2.GaussianBlur(own.astype(np.float32), (0, 0), 1.), False


def picture(regions, px=420):
    """Every picture with the parts in their own colours and the names beside them."""
    ink = [tuple(int(255 * c) for c in colorsys.hsv_to_rgb(i * .381966 % 1, .75, 1)) for i in range(len(regions.names))]
    tiles = []
    for name, shot in regions.shots.items():
        rgb = shot.rgb * shot.alpha[..., None] + 236 * (1 - shot.alpha[..., None])
        label = regions.label[name]
        for i, c in enumerate(ink):
            rgb[label == i] = .5 * rgb[label == i] + .5 * np.array(c)
        rgb[label == OTHER] = 255, 0, 255
        ys, xs = np.nonzero(shot.solid)
        pad = 12
        cut = Image.fromarray(rgb.astype("u1")).crop((xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad))
        cut.thumbnail((px, px - 16))
        tile = Image.new("RGB", (px, px), (236,) * 3)
        tile.paste(cut, ((px - cut.width) // 2, 16))
        ImageDraw.Draw(tile).text((4, 2), name, (0, 0, 0))
        tiles.append(tile)
    across = 4
    rows = -(-len(tiles) // across)
    page = Image.new("RGB", (across * px, rows * px + 20), (255,) * 3)
    for i, t in enumerate(tiles):
        page.paste(t, (i % across * px, i // across * px + 20))
    draw, x = ImageDraw.Draw(page), 4
    for name, c in zip(regions.names, ink):
        draw.rectangle((x, 4, x + 12, 16), c)
        draw.text((x + 16, 4), name, (0, 0, 0))
        x += 26 + int(draw.textlength(name))
    return page


def ruled(shot, box=None, px=900):
    """A picture, or the piece `box` = [left, top, right, bottom] of it, with pixels along the top and left border and, for straight
    views, millimetres of the model along the bottom and right border."""
    if box is None:
        ys, xs = np.nonzero(shot.solid)
        box = [int(xs.min()) - 6, int(ys.min()) - 6, int(xs.max()) + 7, int(ys.max()) + 7]
    x0, y0, x1, y1 = box
    k, edge = px / max(x1 - x0, y1 - y0), 34
    rgb = Image.fromarray((shot.rgb * shot.alpha[..., None] + 236 * (1 - shot.alpha[..., None])).astype("u1"))
    page = Image.new("RGB", (int((x1 - x0) * k) + 2 * edge, int((y1 - y0) * k) + 2 * edge + 12), (255,) * 3)
    page.paste(rgb.crop(box).resize((int((x1 - x0) * k), int((y1 - y0) * k)), Image.Resampling.LANCZOS), (edge, edge + 12))
    draw = ImageDraw.Draw(page)

    def even(long):
        return next(s for s in (.1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if s * 14 > long)

    def rule(low, high, place, mark, ink):
        step = even(abs(high - low))
        for v in np.arange(np.ceil(min(low, high) / step), np.floor(max(low, high) / step) + 1) * step:
            mark(place(v), f"{v:g}", ink)
    w, h, top = page.width - 2 * edge, page.height - 2 * edge - 12, edge + 12
    down = lambda y0, y1, ty: lambda x, t, ink: (draw.line((x, y0, x, y1), ink), draw.text((x - 8, ty), t, ink))
    aside = lambda x0, x1, tx: lambda y, t, ink: (draw.line((x0, y, x1, y), ink), draw.text((tx, y - 5), t, ink))
    red, blue = (190, 0, 0), (0, 40, 190)
    rule(x0, x1, lambda v: edge + (v - x0) * k, down(top - 5, top + 5, top - 17), red)
    rule(y0, y1, lambda v: top + (v - y0) * k, aside(edge - 5, edge + 5, 2), red)
    ways = {}
    for name, way, a, b in (("across", shot.cam.right, (x0, y0), (x1, y0)), ("up", shot.cam.up, (x0, y1), (x0, y0))):
        axis = int(np.abs(way).argmax())
        if abs(way[axis]) > .9999:
            q = 0 if name == "across" else 1
            u, v = (shot.flat(p)[q] * way[axis] for p in (a, b))
            ways["xyz"[axis]] = name
            if q == 0:
                rule(u, v, lambda t: edge + (t - u) / (v - u) * w, down(top + h - 5, top + h + 5, top + h + 7), blue)
            else:
                rule(u, v, lambda t: top + h - (t - u) / (v - u) * h, aside(edge + w - 5, edge + w + 5, edge + w + 7), blue)
    text = "  ".join(f"{a} in mm {'below' if n == 'across' else 'on the right'}" for a, n in ways.items())
    draw.text((2, 1), f"{shot.name}: pixels red{', ' + text + ' blue' if text else ''}", (0, 0, 0))
    return page


def main(argv=None):
    from workbench.form import read, told
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("form", type=Path, help="a form, or a sheet together with --look")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--look", metavar="VIEW", help="only this picture, with rulers in pixels and mm")
    parser.add_argument("--box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="the piece of the picture to show")
    args = parser.parse_args(argv)
    try:
        unused(args.out)
        if args.look:
            doc = json.loads(args.form.read_text())
            shots = shots_of(args.form if "views" in doc else args.form.parent / doc["sheet"])[1]
            if args.look not in shots:
                raise ValueError(f"the sheet has no view {args.look!r}. It has: {', '.join(shots)}")
            ruled(shots[args.look], args.box).save(args.out)
            print(json.dumps({"ok": True, "picture": str(args.out)}))
            return 0
        form, _, sheet = read(args.form)
        regions = Regions(form, sheet)
        picture(regions).save(args.out, quality=88)
    except FormError as e:
        print(json.dumps(told(e)))
        return 1
    except (OSError, ValueError, KeyError) as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
    seen = {n: {v: int((regions.label[v] == i).sum()) for v in regions.shots if (regions.label[v] == i).any()} for i, n in enumerate(regions.names)}
    print(json.dumps({"ok": True, "picture": str(args.out), "pixels": seen}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
