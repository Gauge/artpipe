"""Shape and colour for a hole from somewhere else: the mirrored or turned part itself, or a model file laid in place."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from workbench import membrane, parts3d
from workbench.part_edit_scene import unit

AXES = {"x": 0, "y": 1, "z": 2}
FIELDS = {"way", "mirror", "turn", "axis", "file"}


def check(row):
    """A readable refusal for a wrong {"way": "copy", ...} or {"way": "piece", ...}."""
    if row.get("way") == "piece":
        if set(row) != {"way", "file"}:
            raise ValueError('a piece is {"way": "piece", "file": "whole_handle.glb"}: a generated model of the whole part, lying in place')
        return row
    kinds = [k for k in ("mirror", "turn", "file") if k in row]
    if row.get("way") != "copy" or len(kinds) != 1 or set(row) - FIELDS:
        raise ValueError('a copied hole is {"way": "copy"} with one of "mirror": "x", "turn": 90 (and "axis": "z") or "file": "piece.glb"')
    if "mirror" in row and row["mirror"] not in AXES or row.get("axis", "z") not in AXES:
        raise ValueError('"mirror" and "axis" are x, y or z of the model in millimetres, z is up')
    return row


def settle_on(points, normal, target, rounds=40):
    """The small shift that lays points on a surface they nearly fit. The worst third, where the hole is, has no say."""
    tree, shift = cKDTree(target), np.zeros(3)
    for _ in range(rounds):
        far, which = tree.query(points + shift)
        good = far <= np.quantile(far, .67)
        gap, n = target[which[good]] - points[good] - shift, normal[good]
        step = np.linalg.lstsq(np.vstack((n, 1e-2 * np.eye(3) * np.sqrt(len(n)))), np.r_[(gap * n).sum(1), np.zeros(3)], rcond=None)[0]
        shift += step
        if np.linalg.norm(step) < 1e-4 * np.ptp(target):
            break
    return shift, float(np.median(tree.query(points + shift)[0]))


class Donor:
    """`tri` is the surface to copy from, laid over the hole; `face` says which stored triangle carries its colours."""

    def __init__(self, whole, node, row, folder):
        self.note, self.flip = None, False
        if "file" in row:
            other = parts3d.Whole((Path(folder) / row["file"]).resolve())
            self.tri, self.scene, self.batches = other.tri, other.scene, [b for *_, b in other.batches]
            return
        mine = whole.node == node
        tri, centre = whole.tri[mine], (whole.tri[mine].min((0, 1)) + whole.tri[mine].max((0, 1))) / 2
        move = np.eye(3)
        if "mirror" in row:
            move[AXES[row["mirror"]], AXES[row["mirror"]]] = -1
        else:
            a, b = ((1, 2), (2, 0), (0, 1))[AXES[row.get("axis", "z")]]
            angle = np.radians(float(row["turn"]))
            move[a, a] = move[b, b] = np.cos(angle)
            move[b, a], move[a, b] = np.sin(angle), -np.sin(angle)
        laid = (tri - centre) @ move.T + centre
        weight = whole.area[mine]
        some = np.random.default_rng(0).choice(len(tri), min(6000, len(tri)), p=weight / weight.sum())
        fine = np.vstack([tri.mean(1), tri.reshape(-1, 3)])
        shift, left = settle_on(laid.mean(1)[some], whole.normal[mine][some] @ move.T, fine)
        self.tri = laid + shift
        if np.linalg.det(move) < 0:
            self.flip = True
        self.scene, self.batches = whole.scene, [b for n, _, _, b in whole.batches if n == node]
        self.note = f"the copy fits the rest of the part to {left:.1f} mm"

    def normals(self):
        out = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        return unit(-out if self.flip else out)


def follow(points, faces, rim_count, around, donor):
    """The sheet raised onto the donor along its own main direction, with the rim held. Returns (points, share found)."""
    way = unit(np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]]).sum(0)[None])[0]
    side = unit(np.cross(way, np.eye(3)[np.abs(way).argmin()])[None])[0]
    axes = np.column_stack((side, np.cross(way, side), way))
    flat, tri = points @ axes, donor.tri @ axes
    low, high = flat.min(0), flat.max(0)
    reach = around / np.pi
    near = ((tri.max(1) >= low - (0, 0, reach)) & (tri.min(1) <= high + (0, 0, reach))).all(1) & (donor.normals() @ way > .05)
    tri, lift = tri[near], np.full(len(points), np.nan)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    good = np.abs(area) > 1e-12
    a, b, c, area = a[good], b[good], c[good], area[good]
    for i, p in enumerate(flat):
        u = ((b[:, 0] - p[0]) * (c[:, 1] - p[1]) - (b[:, 1] - p[1]) * (c[:, 0] - p[0])) / area
        v = ((c[:, 0] - p[0]) * (a[:, 1] - p[1]) - (c[:, 1] - p[1]) * (a[:, 0] - p[0])) / area
        hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        if hit.any():
            z = (u * a[:, 2] + v * b[:, 2] + (1 - u - v) * c[:, 2])[hit] - p[2]
            z = z[np.abs(z).argmin()]
            lift[i] = z if abs(z) <= reach else np.nan
    found = ~np.isnan(lift)
    inner = np.arange(len(points)) >= rim_count
    if not (found & inner).any():
        raise ValueError("the donor has no surface over the hole: check its place, or the axis")
    stiff = membrane.laplace(points, faces)

    def spread(value, known):
        full = np.column_stack([np.where(known, value, 0)] * 3)
        return full[:, 0] if known.all() else membrane.solve(stiff, full, ~known)[:, 0]

    at_rim = np.where(found, lift, 0)
    if not found[:rim_count].all():                       # a rim just beside the donor takes its neighbours' height
        at_rim = spread(np.where(found, lift, 0), found)
    off = spread(at_rim, ~inner)                          # what the donor misses at the rim fades inwards
    lift = spread(np.where(found, lift, at_rim), found | ~inner) - off
    lift[~inner] = 0
    return points + lift[:, None] * way, float(found[inner].mean())


def body(whole, node, row, folder, rim):
    """A generated model of the whole part for the places where the part is missing. Returns (points, faces, which faces show,
    notes). Where the old surface exists the body steps back behind it."""
    other = parts3d.Whole((Path(folder) / row["file"]).resolve())
    mine = whole.node == node
    old, size = whole.tri[mine], np.linalg.norm(np.ptp(whole.tri[mine].reshape(-1, 3), axis=0))
    shares = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3,) * 3])
    tree = cKDTree(np.einsum("ij,tjk->tik", shares, old).reshape(-1, 3))
    points, faces = other.points.copy(), other.faces
    face = np.random.default_rng(0).choice(len(faces), 100_000, p=other.area / other.area.sum())
    some = np.random.default_rng(1).dirichlet((1, 1, 1), len(face))
    spot = (other.tri[face] * some[..., None]).sum(1)
    which = cKDTree(spot).query(old.mean(1))[1]
    fit = np.abs(((old.mean(1) - spot[which]) * other.normal[face[which]]).sum(1))
    far = tree.query(points)[0]
    room = max(3 * float(np.median(fit)), .004 * size)
    fresh = (far > room) | (cKDTree(rim).query(points)[0] < 1.05 * far + 1e-6)     # beside the old edge is not behind it
    shows = fresh[faces].any(1)
    out = np.zeros_like(points)
    for k in range(3):
        np.add.at(out, faces[:, k], other.normal * other.area[:, None])
    back = float(np.quantile(fit, .95)) + .0005 * size
    points[~fresh] -= back * unit(out)[~fresh]
    within = membrane.within(points[fresh], np.ascontiguousarray(whole.tri)) if fresh.any() else 0
    notes = [f"the piece fits what is left of the part to {np.median(fit):.1f} mm"]
    if within < .95:
        notes.append(f"{round(100 - 100 * within)} % of what shows lies outside the old outline")
    return points, faces, shows, notes
