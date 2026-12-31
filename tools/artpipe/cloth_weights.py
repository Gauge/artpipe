"""Skin weights for clothes: even over the cloth, from the body only where the cloth lies on it.

Each garment solves one equation over its own surface: stay near what lies beneath where that is close, and run
evenly along the cloth everywhere else. So sleeve and side blend under the arm instead of tearing apart.
Garments go from the inside out. A later one also follows the earlier ones beneath it.
Points are metres. Plain NumPy and SciPy, no Blender."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

CLOSE = .02       # cloth nearer than about this follows what lies beneath
EVEN = .01        # weights run evenly over about this length even where the cloth is close
FAR = .0005       # pull left where nothing is close: loose cloth evens out over EVEN / sqrt(FAR)
THICK = .012      # the two sides of cloth are nearer than this
SMALL = .05       # a loose piece up to this size (button, buckle) stays stiff
LIMIT = 4


def normals(p, t):
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    out = np.stack([np.bincount(t.ravel(), np.repeat(n[:, k], 3), len(p)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def surface(p, t, count, node):
    """Stiffness between nodes and area per node. Angles over 90 degrees never push weights apart."""
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    double = np.maximum(np.linalg.norm(np.cross(b - a, c - a), axis=1), 1e-12)
    rows, cols, pull = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = p[t[:, i]] - p[t[:, k]], p[t[:, j]] - p[t[:, k]]
        rows.append(node[t[:, i]]); cols.append(node[t[:, j]])
        pull.append(np.clip((u * v).sum(1) / double, .02, 20) / 2)
    r, c_, w = map(np.concatenate, (rows, cols, pull))
    near = sparse.coo_matrix((np.r_[w, w], (np.r_[r, c_], np.r_[c_, r])), (count, count)).tocsr()
    near.setdiag(0); near.eliminate_zeros()
    area = np.bincount(node[t].ravel(), np.repeat(double / 6, 3), count)
    return sparse.diags(np.asarray(near.sum(1)).ravel()) - near, np.maximum(area, 1e-12)


def weld(p, size):
    return np.unique(np.rint(p / size).astype(np.int64), axis=0, return_index=True, return_inverse=True)[2].reshape(-1)


def opposite(p, n, piece):
    """For each point the one that faces it through the cloth, or itself."""
    tree = cKDTree(p); near, who = tree.query(p, k=min(16, len(p)), distance_upper_bound=THICK)
    ok = np.isfinite(near); who = np.where(ok, who, 0)
    through = p[who] - p[:, None]
    # Straight behind the point, looking the other way.
    ok &= (np.einsum("ijk,ik->ij", n[who], n) < -.5) & (piece[who] == piece[:, None])
    ok &= np.einsum("ijk,ik->ij", through, n) < -.6 * np.where(ok, near, 0)
    best = np.where(ok.any(1), who[np.arange(len(p)), ok.argmax(1)], -1)
    return np.where((best >= 0) & (best[best] == np.arange(len(p))), best, np.arange(len(p)))


def outward(p, t, n, below, below_n, node, facing):
    """+1 where a point's normal looks away from the wearer, -1 on the inside of the cloth. Voted along
    the surface; the two sides of the cloth vote against each other."""
    near, who = below.query(p); vote = np.exp(-(near / (3 * CLOSE)) ** 2) * (n * below_n[who]).sum(1)
    count = node.max() + 1; stiff, area = surface(p, t, count, node)
    push = np.bincount(node, vote, count) / np.bincount(node, minlength=count)
    side = splu((sparse.diags(area * 1) + .1 ** 2 * stiff).tocsc()).solve(area * push)
    side = side[node]
    return np.where(np.where(facing == np.arange(len(p)), side, side - side[facing]) < 0, -1., 1.)


def at_most(weights, limit):
    """Lower every weight by the largest one that must go, so that dropping it makes no step."""
    if weights.shape[1] > limit:
        kept = np.maximum(weights - np.partition(weights, -limit - 1, axis=1)[:, -limit - 1, None], 0)
        flat = kept.sum(1) <= 1e-9
        if flat.any():
            first = np.argsort(-weights[flat], 1)[:, :limit]; row = np.zeros_like(weights[flat])
            np.put_along_axis(row, first, np.take_along_axis(weights[flat], first, 1), 1); kept[flat] = row
        weights = kept
    return weights / np.maximum(weights.sum(1, keepdims=True), 1e-12)


def garment(p, t, below, close=CLOSE, even=EVEN, far=FAR, limit=LIMIT, instead=None):
    """Weights for one garment. `below` lists (points, triangles, weights) of the body and the garments beneath.
    `instead` (bones, bones) says which bones loose cloth follows in place of its nearest: a hem hangs from the thigh,
    it is not carried by the shin. Rows add up to 1."""
    p = np.asarray(p, float); t = np.asarray(t); n = normals(p, t)
    # Points without weight can tell a garment nothing: leave them out, so it follows the nearest that have some.
    given = [(np.asarray(b[0], float), normals(b[0], b[1]), np.asarray(b[2], float)) for b in below]
    given = [(q, m, w / np.maximum(w.sum(1, keepdims=True), 1e-12), w.sum(1) > 1e-4) for q, m, w in given]
    if not any(on.any() for *_, on in given):
        raise ValueError("Nothing beneath the garment has weights")
    seam = weld(p, 1e-6 * max(np.ptp(p, axis=0).max(), 1e-9))
    piece = connected_components(sparse.coo_matrix((np.ones(3 * len(t)), (seam[t].ravel(), seam[np.roll(t, 1, 1)].ravel())), (len(p),) * 2), False)[1][seam]
    sn = np.stack([np.bincount(seam, n[:, k]) for k in range(3)], 1)[seam]; sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
    bp, bn, bw = (np.concatenate([g[k][g[3]] for g in given]) for k in range(3))
    facing = opposite(p, sn, piece)
    side = outward(p, t, sn, cKDTree(bp), bn, seam, facing); look = sn * side[:, None]
    # Nearest point that also looks the same way: a sleeve finds the arm, not the side it hangs against.
    turn = 3 * close; tree = cKDTree(np.c_[bp, bn * turn]); _, who = tree.query(np.c_[p, look * turn], k=4)
    away = np.linalg.norm(bp[who] - p[:, None], axis=2); same = np.clip(np.einsum("ijk,ik->ij", bn[who], look), 0, 1)
    share = same / (away + 1e-4) + 1e-9; share /= share.sum(1, keepdims=True)
    data = np.einsum("ij,ijk->ik", share, bw[who]); gap = (share * away).sum(1)
    if instead is not None:
        free = 1 - np.exp(-(gap / (2 * close)) ** 2)[:, None]; data = data * (1 - free) + data @ instead * free
    trust = np.exp(-(gap / close) ** 2) * (share * same).sum(1) ** 2 + far

    # One node for all copies of a point on a seam and for the point behind it, so the cloth keeps its thickness.
    here = np.arange(len(p))
    node = connected_components(sparse.coo_matrix((np.ones(2 * len(p)), (np.r_[here, here], np.r_[len(p) + seam, facing])), (len(p) + seam.max() + 1,) * 2), False)[1][:len(p)]
    node = np.unique(node, return_inverse=True)[1]; count = node.max() + 1
    stiff, area = surface(p, t, count, node); many = np.bincount(node, minlength=count)
    pull = np.bincount(node, trust, count) / many * area
    rows = np.stack([np.bincount(node, data[:, b] * trust, count) for b in range(data.shape[1])], 1) / many[:, None] * area[:, None]
    used = np.flatnonzero(rows.any(0)); solved = np.zeros_like(rows)
    solved[:, used] = splu((sparse.diags(pull) + even ** 2 * stiff).tocsc()).solve(rows[:, used])
    out = np.maximum(solved, 0)[node]; out /= np.maximum(out.sum(1, keepdims=True), 1e-12)

    # Buttons and buckles move as one with the cloth they sit on.
    size = np.array([np.linalg.norm(np.ptp(p[piece == k], axis=0)) for k in range(piece.max() + 1)]); small = size < SMALL
    if small.any() and not small.all():
        cloth = np.flatnonzero(~small[piece]); tree = cKDTree(p[cloth])
        for k in np.flatnonzero(small):
            out[piece == k] = out[cloth[tree.query(p[piece == k].mean(0))[1]]]
    return at_most(out, limit)


def dress(body, garments, **settings):
    """Weights for each garment, inside out. `body` is (points, triangles, weights), `garments` lists (points, triangles)
    or (points, triangles, settings of its own)."""
    below, out = [body], []
    for p, t, *own in garments:
        w = garment(p, t, below, **settings, **(own[0] if own else {})); out.append(w); below.append((np.asarray(p, float), t, w))
    return out
