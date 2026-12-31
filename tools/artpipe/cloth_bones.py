"""Chains of extra bones for cloth that hangs free: the skirt of a coat or robe, a cape.

Bone weights of a body can only carry such cloth with a leg or an arm. A few chains that hang from the hips or the
chest let it move by itself: an engine swings them (spring bones, cloth) and `loose_cloth.py` bakes them for a clip.
Points are metres. Plain NumPy and SciPy, no Blender."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from cloth_weights import at_most, weld

COLUMNS = 8       # chains around. The middle of the front lies between the first and the last
BONES = 3         # bones in each chain
SOFT = .5         # share of the first bone over which the cloth passes from the body to the chains


def around(p, net):
    """Direction from the middle, in columns: 0 is the middle of the front, and columns stand at .5, 1.5, …"""
    d = p - net.centre
    return (np.arctan2(d @ net.side, d @ net.front) / (2 * np.pi) * net.columns) % net.columns


def chains(p, t, loose, centre, top, front, up, columns=COLUMNS, bones=BONES):
    """Lay chains on the resting cloth from height `top` to its hem. `loose` tells per point how free the cloth is."""
    front, up = np.asarray(front, float), np.asarray(up, float); side = np.cross(up, front)
    net = SimpleNamespace(columns=columns, bones=bones, front=front, side=side, up=up, top=float(top), centre=np.asarray(centre, float))
    corners = p[t[(loose[t] > .5).all(1)]]
    mix = np.array([(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]) / 4
    seen = (mix @ corners).reshape(-1, 3); height = seen @ up; keep = height < top + .1 * np.ptp(p @ up); seen, height = seen[keep], height[keep]
    if len(seen) < 50 or (height < top).mean() < .2: raise ValueError("No loose cloth hangs below that height")
    where = around(seen, net); flat = seen - net.centre; radius = np.hypot(flat @ side, flat @ front)
    place = np.arange(columns) + .5; off = np.abs((where - place[:, None] + columns / 2) % columns - columns / 2)
    hem = np.array([np.percentile(height[o < .5], 1) if (o < .5).any() else np.nan for o in off]); net.hem = np.where(np.isnan(hem), np.nanmedian(hem), hem)
    turn = place / columns * 2 * np.pi; out = np.sin(turn)[:, None] * side + np.cos(turn)[:, None] * front
    net.joints = np.empty((columns, bones + 1, 3)); size = .06 * (top - np.median(net.hem))
    for r in range(bones + 1):
        y = top + (net.hem - top) * r / bones
        near = np.exp(-(off / .4) ** 2 - ((height - y[:, None]) / size) ** 2) + 1e-12 * np.exp(-off)
        wide = (near * radius).sum(1) / near.sum(1)
        net.joints[:, r] = out * wide[:, None] + (net.centre - up * (net.centre @ up)) + up * y[:, None]
    # The two sides of an open coat do not hang together across the middle of its front, so they must not hold each other.
    at = around(p, net); at = np.where(at > columns / 2, at - columns, at)
    here = t[((np.abs(at) < 1) & (p @ up < (top + np.median(net.hem)) / 2) & (loose > .5))[t].all(1)]
    seam = weld(p, 1e-6 * np.ptp(p, axis=0).max())
    piece = connected_components(coo_matrix((np.ones(3 * len(here)), (seam[here].ravel(), seam[np.roll(here, 1, 1)].ravel())), (len(p),) * 2), False)[1][seam]
    used = np.unique(here); net.open = not np.intersect1d(piece[used[at[used] < -.6]], piece[used[at[used] > .6]]).size
    return net


def share(p, net):
    """Per point: how firmly each bone of the net holds it, (points, columns * bones). Rows add up to 1."""
    where = around(p, net) - .5; c = np.floor(where).astype(int); u = where - c
    if net.open:
        last = c == net.columns - 1; u = np.where(c < 0, 1, np.where(last, 0, u))
    ends = [(c % net.columns, 1 - u), ((c + 1) % net.columns, u)]
    hem = ends[0][1] * net.hem[ends[0][0]] + ends[1][1] * net.hem[ends[1][0]]
    row = np.clip((net.top - p @ net.up) / np.maximum(net.top - hem, 1e-9), 0, 1) * net.bones
    v = np.clip(row - .5, 0, net.bones - 1); r = np.minimum(v.astype(int), max(net.bones - 2, 0)); v = v - r
    out = np.zeros((len(p), net.columns * net.bones)); i = np.arange(len(p))
    for col, a in ends:
        for k, b in ((0, 1 - v), (1, v)):
            np.add.at(out, (i, col * net.bones + np.minimum(r + k, net.bones - 1)), a * b)
    free = np.clip(row / SOFT, 0, 1); return out, free * free * (3 - 2 * free)


def hang(p, weights, loose, net, limit=4):
    """Pass the loose cloth from the body's bones to the chains. Returns weights with the new bones behind the old ones."""
    held, free = share(p, net); free = (free * loose)[:, None]
    return at_most(np.hstack([weights * (1 - free), held * free]), limit)


def bones(net, name, parent):
    """[(name, head, tail, parent)] of the chains in the order of `hang`. `parent` is one bone or one for each chain."""
    parent = [parent] * net.columns if isinstance(parent, str) else parent
    return [(f"cloth_{name}_{c + 1:02d}_{r + 1}", net.joints[c, r], net.joints[c, r + 1], f"cloth_{name}_{c + 1:02d}_{r}" if r else parent[c])
            for c in range(net.columns) for r in range(net.bones)]
