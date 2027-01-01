"""New colours for surface that a neighbour hid: it has a shape, but nobody ever saw it. What was visible keeps its colours."""
import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt
from scipy.ndimage import label as label_bits
from scipy.spatial import cKDTree

from workbench import gap_picture, parts3d, regrow
from workbench.part_edit_scene import Batch, EditScene, unit
from workbench.regroup import some_triangles

SIDE = 1008
MOST = 120_000            # pixels of a chart that are worth matching grain for
TINY = .0004              # share of the surface under which a side gets no picture of its own
LEFT = .99                # a triangle of which the whole model shows less than this share was hidden
FEW = 60                  # pixels under which a triangle is judged by points on it, not by its pixels
SPOTS = np.array([[1, 1, 1], [8, 1, 1], [1, 8, 1], [1, 1, 8], [5, 5, 1], [1, 5, 5], [5, 1, 5]], float)
SPOTS /= SPOTS.sum(1)[:, None]


class Seen:
    """Depth pictures of the whole model from all sides: was this point visible?"""

    def __init__(self, whole, eye, kept):
        self.cams = parts3d.cameras(whole.points, SIDE)
        self.room, self.far, bare = .0012 * whole.size, [], []
        count = len(whole)
        best, most = np.zeros(count), np.zeros(count)
        groups = [np.flatnonzero(np.isin(whole.node, k)[eye.order]) for k in kept]
        for cam in self.cams:
            _, own, _, far = eye.look(cam, colour=False)
            self.far.append(far)
            before, after = np.bincount(own[own >= 0], minlength=count), np.zeros(count)
            bare.append([])
            for rows in groups:
                _, own, _, far = eye.look(cam, rows, colour=False)
                bare[-1].append(far)
                after += np.bincount(own[own >= 0], minlength=count)
            best = np.maximum(best, before / np.maximum(after, 1))
            most = np.maximum(most, after)
        self.hidden = (most > 0) & (best < LEFT)        # no single picture shows it well
        small = most < FEW                              # thin or tiny ones: pixels say little, points on them do
        for k, names in enumerate(kept):
            rows = np.flatnonzero(small & np.isin(whole.node, names))
            at = np.einsum("sc,fcd->fsd", SPOTS, whole.tri[rows]).reshape(-1, 3)
            way = np.repeat(whole.normal[rows], len(SPOTS), 0)
            free = self(at, way, [b[k] for b in bare])
            was = np.ones(len(at), bool)
            was[free] = self(at[free], way[free])
            self.hidden[rows] = (free & ~was).reshape(-1, len(SPOTS)).sum(1) >= 2

    def __call__(self, points, normal, depths=None):
        out = np.zeros(len(points), bool)
        for cam, far in zip(self.cams, depths or self.far):
            ray = cam.at + cam.back * cam.distance - points
            reach = np.linalg.norm(ray, axis=1)
            at = np.floor(cam.project(points)[0]).astype(int)
            good = ((at >= 0) & (at < SIDE)).all(1) & ((ray * normal).sum(1) > .15 * reach)
            x, y = at[good].T
            out[np.flatnonzero(good)[reach[good] < far[y, x] + self.room]] = True
        return out


def sides(whole, rows):
    """Bits of the chosen triangles that look one way and lie together, also when a few others lie between them."""
    normal, area = whole.normal[rows], whole.area[rows]
    _, axes = np.linalg.eigh((normal * area[:, None]).T @ normal)
    a, b = whole.pairs.T
    near = np.zeros(len(whole), bool)
    near[rows] = True
    for _ in range(3):
        touch = near[a] | near[b]
        near[a[touch]] = near[b[touch]] = True
    near &= np.isin(whole.node, whole.node[rows])
    along = whole.normal[near] @ axes
    side = np.abs(along).argmax(1)
    label = np.full(len(whole), -1)
    label[near] = side * 2 + (along[np.arange(len(along)), side] > 0)
    bit = parts3d.groups(len(whole), whole.pairs, (label[a] >= 0) & (label[a] == label[b]))
    return [rows[bit[rows] == k] for k in np.unique(bit[rows])]


class Side:
    """One side drawn flat: what was seen of it, and what has to be made up."""

    def __init__(self, whole, paint, old, rows, seen, strip):
        from workbench import complete
        self.chart = complete.Chart(whole.tri[rows])
        self.at, _ = self.chart.place(whole.tri[rows])
        low, high = self.at.min((0, 1)), self.at.max((0, 1))
        margin = max(.3 * max(high - low), 2 * strip)
        low, high = low - margin, high + margin
        spot, up = self.chart.place(whole.tri[old])
        near = np.flatnonzero((spot.max(1) > low).all(1) & (spot.min(1) < high).all(1)
                              & (whole.normal[old] @ self.chart.axes[:, 2] > .25))
        density = paint.density(near) or 400 / max(high - low)
        density = float(max(min(density, 2 * complete.LARGEST / max(high - low)), 64 / max(high - low)))
        self.size = tuple(int(v) for v in np.maximum(np.ceil((high - low) * density), 8))
        self.pixel = lambda p: (p - low) * (np.array(self.size) / (high - low))
        face, mix = complete.draw(self.pixel(spot[near]), up[near], self.size)
        hit = face >= 0
        self.picture, known = np.zeros((*self.size[::-1], 5)), np.zeros(self.size[::-1], bool)
        if hit.any():
            mine = near[face[hit]]
            self.picture[hit] = paint.read(mine, mix[hit])
            known[hit] = seen((whole.tri[old[mine]] * mix[hit][..., None]).sum(1), whole.normal[old[mine]])
        self.covered = complete.draw(self.pixel(self.at), np.zeros((len(rows), 3)), self.size)[0] >= 0
        self.known = binary_opening(known, iterations=1)
        lost = self.covered & ~self.known
        wanted = binary_dilation(lost, iterations=1)
        if strip:                                         # the old neighbour's shadow lies on what was seen beside it
            bit, count = label_bits(lost)
            large = np.flatnonzero(np.bincount(bit.ravel(), minlength=count + 1) > (strip * density / 2) ** 2)
            large = np.isin(bit, large[large > 0])
            # Small things, like a screw head, keep most of what was seen of them.
            strip = min(strip * density, .25 * distance_transform_edt(np.pad(self.known, 1)).max())
            if large.any():
                wanted |= distance_transform_edt(~large) < strip
        # What the strip touches beyond the chosen triangles belongs to this side too.
        self.touched = np.unique(near[face[hit & wanted]]) if hit.any() else np.zeros(0, int)
        self.wanted = wanted & binary_dilation(self.covered, iterations=2)
        self.known &= ~self.wanted

    def padded(self, filled):
        """Empty texels take the nearest filled one: a triangle thinner than a texel, and every edge, reads them too."""
        empty = ~(self.known | self.wanted)
        if empty.all():
            return filled
        return filled[tuple(distance_transform_edt(empty, return_distances=False, return_indices=True))]

    def fill(self, tone, drawn, seed, plain, detail):
        known, wanted = self.known, self.wanted
        if known.sum() < 30:
            return np.where(wanted[..., None], tone, self.picture)
        if plain or not detail:
            return regrow.flow_in(self.picture, known, wanted)
        # Large areas are made up at a smaller size; what was seen keeps every texel.
        share = min(1, (MOST / max(wanted.sum(), 1)) ** .5)
        size = tuple(max(8, round(v * share)) for v in self.size)
        scale = lambda a, way: np.dstack([cv2.resize(c.astype(np.float32), way, interpolation=cv2.INTER_AREA if way[0] < a.shape[1]
                                                     else cv2.INTER_LINEAR) for c in np.moveaxis(np.atleast_3d(a), 2, 0)])
        if share == 1:
            picture, have, need = self.picture, known, wanted
        else:
            part = scale(known, size)
            have, need = part[..., 0] > .99, scale(wanted, size)[..., 0] > 0
            have &= ~need
            picture = scale(self.picture * known[..., None], size) / np.maximum(part, 1e-6)
        made = regrow.grow(np.where(have[..., None], picture, 0), have, need, seed=seed)[0]
        if drawn is not None:
            made = drawn(made, have, need)[0]
        return np.where(wanted[..., None], made if share == 1 else scale(made, self.size), self.picture)


class Tone:
    """The colour, roughness and metal of a part where it was seen."""

    def __init__(self, whole, paint, old, seen):
        some = np.linspace(0, len(old) - 1, min(len(old), 30000)).astype(int)
        good = seen(whole.centre[old[some]], whole.normal[old[some]]) & ~seen.hidden[old[some]]
        some = some[good] if good.any() else some
        self.value = paint.read(some, np.full((len(some), 3), 1 / 3))
        self.tree, self.usual = cKDTree(whole.centre[old[some]]), np.median(self.value, axis=0)

    def near(self, points, count=9):
        """What the surface looks like around each point."""
        return np.median(self.value[self.tree.query(points, k=min(count, len(self.value)))[1].reshape(len(points), -1)], axis=1)


def repaint(order, whole, out, kept):
    """(the model with new colours on hidden surface, {part: {"before": its triangle numbers, "first": where they are now}}, pictures)."""
    from workbench import complete
    eye = parts3d.Eye(whole)
    if order.get("without"):
        staying = [n for n, name in whole.names.items() if complete.wanted_part({"without": order["without"]}, name)]
        groups = [staying]
    else:
        groups = [[n] for n in kept]
    seen = Seen(whole, eye, groups)
    scene, done, pictures, number = EditScene(whole.path), {}, [], 0
    for node in kept:
        old = np.flatnonzero(whole.node == node)
        rows = old[seen.hidden[old]]
        if not len(rows):
            continue
        name, batches, fresh, moved = whole.names[node], [b for n, _, _, b in whole.batches if n == node], [], []
        paint = complete.Paint(scene, batches)
        tone = Tone(whole, paint, old, seen)
        stored = np.concatenate([b.attrs.get("NORMAL", np.repeat(unit(np.cross(b.points[:, 1] - b.points[:, 0], b.points[:, 2]
                                                                             - b.points[:, 0]))[:, None], 3, 1)) for b in batches])
        bits = sorted(sides(whole, rows), key=lambda r: -whole.area[r].sum())
        tiny = [r for r in bits if whole.area[r].sum() < TINY * whole.area.sum()]
        if tiny:                                          # slivers and edges take the plain tone of what lies beside them
            bit = np.concatenate(tiny)
            wide = int(np.ceil(len(bit) ** .5))
            flat = np.tile(tone.usual, (wide * wide, 1))
            flat[:len(bit)] = tone.near(whole.centre[bit])
            flat = flat.reshape(wide, wide, 5).repeat(4, 0).repeat(4, 1)
            spot = np.column_stack((np.arange(len(bit)) % wide, np.arange(len(bit)) // wide)) * 4 + 2.
            material, uv = complete.store(scene, batches, flat, np.ones(flat.shape[:2], bool), np.repeat(spot[:, None], 3, 1))
            fresh.append(Batch(whole.tri[bit], {"NORMAL": stored[bit - old[0]], "TEXCOORD_0": uv}, material))
            moved.append(bit - old[0])
        free, strip = np.ones(len(whole), bool), float(order.get("widen_mm", 0))
        free[np.concatenate(tiny) if tiny else []] = False
        for bit in bits[:len(bits) - len(tiny)]:
            bit = bit[free[bit]]
            if not len(bit):
                continue
            number += 1
            side = Side(whole, paint, old, bit, seen, strip)
            for _ in range(4):
                more = old[side.touched]
                more = np.setdiff1d(more[free[more]], bit)
                if not len(more):
                    break
                bit = np.concatenate([bit, more])
                side = Side(whole, paint, old, bit, seen, strip)
            free[bit] = False
            large = whole.area[bit].sum() > .002 * whole.area.sum()
            drawn = gap_picture.Draw(order, f"u{number}", out, name) if large and order.get("colour") == "picture" else None
            filled = side.fill(tone.usual, drawn, order.get("seed", 0) + number, order.get("colour") == "plain", large)
            shown = np.where((side.known | side.wanted)[..., None], filled, .93)[..., :3]
            material, uv = complete.store(scene, batches, side.padded(filled), binary_dilation(side.covered, iterations=3), side.pixel(side.at))
            if large:
                pictures.append((f"u{number}", shown))
            fresh.append(Batch(whole.tri[bit], {"NORMAL": stored[bit - old[0]], "TEXCOORD_0": uv}, material))
            moved.append(bit - old[0])
        moved = np.concatenate(moved)
        primitives, first = [], 0
        for _, prim, _, batch in (b for b in whole.batches if b[0] == node):
            stay = np.setdiff1d(np.arange(len(batch.points)), moved - first)
            if len(stay):
                primitives.append(some_triangles(scene, scene.doc["meshes"][scene.nodes[node]["mesh"]]["primitives"][prim], stay))
            first += len(batch.points)
        scene.set_mesh(node, fresh)
        mesh = scene.doc["meshes"][scene.nodes[node]["mesh"]]
        mesh["primitives"] = primitives + mesh["primitives"]
        # Stored order of the repainted ones; the verifier compares them as a set.
        done[name] = {"before": np.sort(moved), "first": len(old) - len(moved)}
    if not done:
        return whole, {}, []
    scene.write(out / "repainted.glb")
    return parts3d.Whole(out / "repainted.glb"), done, pictures
