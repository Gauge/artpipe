"""Lay the faces of a part flat for its own texture: straight views along three axes of the part, one scale, no face on another."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from capabilities.retexture import raster

GAP = 3             # texels between two pieces


def axes_of(points, axis=None):
    """Three columns: across, across, along. `along` is the longest way through the points unless it is given."""
    if axis is None:
        middle = points - points.mean(0)
        _, ways = np.linalg.eigh(middle.T @ middle)
        axis = ways[:, 2]
        near = np.abs(axis).argmax()
        if abs(axis[near]) > .985:              # nearly straight is meant straight
            axis = np.eye(3)[near]
        axis = axis * np.sign(axis[near])
    z = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.eye(3)[np.abs(z).argmin()]
    x = x - z * (x @ z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def pieces(tri, side):
    """Faces that hang together and look the same way, numbered from 0."""
    _, same = np.unique(np.round(tri.reshape(-1, 3), 4), axis=0, return_inverse=True)
    same, count = same.reshape(-1, 3), len(tri)
    edge = np.sort(np.concatenate([same[:, [0, 1]], same[:, [1, 2]], same[:, [2, 0]]]), axis=1)
    key = (edge[:, 0].astype(np.int64) * (same.max() + 1) + edge[:, 1]) * 6 + np.tile(side, 3)
    order = np.argsort(key, kind="stable")
    pair = np.flatnonzero(np.diff(key[order]) == 0)
    a, b = order[pair] % count, order[pair + 1] % count
    return connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count)), directed=False)[1]


def flat(tri, frame, per_mm, largest=4096):
    """(uv in texels for each corner, (width, height)) of triangles in mm. The scale gives way where the picture would be too large."""
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    look = normal @ np.hstack([frame, -frame])
    side = look.argmax(1)
    uv = np.zeros((len(tri), 3, 2))
    for k in range(6):
        u, v = frame[:, (k + 1) % 3], frame[:, (k + 2) % 3]
        uv[side == k] = np.stack([tri[side == k] @ u, tri[side == k] @ (v if k < 3 else -v)], -1)
    piece = pieces(tri, side)
    for _ in range(4):                          # a piece that folds over itself gives its covered faces away
        moved, last = np.zeros(len(tri), bool), piece.max() + 1
        order = np.argsort(piece, kind="stable")
        for ids in np.split(order, np.flatnonzero(np.diff(piece[order])) + 1):
            if len(ids) < 3:
                continue
            low, size = uv[ids].reshape(-1, 2).min(0), np.ptp(uv[ids].reshape(-1, 2), axis=0)
            k = min(per_mm, 1500 / max(size.max(), 1e-9))
            shape = tuple(np.ceil(size * k).astype(int) + 1)
            face, _, hits = raster.fill((uv[ids] - low) * k, shape)
            if (hits > 1).sum() <= max(3, .002 * (hits > 0).sum()):
                continue
            mine = np.bincount(face[face >= 0], minlength=len(ids))
            t = (uv[ids] - low) * k
            area = np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])) / 2
            moved[ids[(area > 1) & (mine < .5 * area)]] = True
        if not moved.any():
            break
        piece[moved] = last + pieces(tri[moved], side[moved])
        piece = np.unique(piece, return_inverse=True)[1].reshape(-1)
    count = piece.max() + 1
    low, high = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(low, np.repeat(piece, 3), uv.reshape(-1, 2))
    np.maximum.at(high, np.repeat(piece, 3), uv.reshape(-1, 2))
    while True:
        box = np.ceil((high - low) * per_mm).astype(int) + 2 * GAP
        turn = box[:, 0] < box[:, 1]
        lying = np.where(turn[:, None], box[:, ::-1], box)
        width = int(max(lying[:, 0].max(), np.sqrt((lying[:, 0] * lying[:, 1]).sum() * 1.15)))
        place, x, y, tall = np.zeros((count, 2), int), 0, 0, 0
        for i in np.lexsort((-lying[:, 0], -lying[:, 1])):
            if x + lying[i, 0] > width:
                x, y, tall = 0, y + tall, 0
            place[i], x, tall = (x, y), x + lying[i, 0], max(tall, lying[i, 1])
        size = (-(-width // 4) * 4, -(-(y + tall) // 4) * 4)
        if max(size) <= largest:
            break
        per_mm *= .9 * largest / max(size)
    out = (uv - low[piece][:, None]) * per_mm
    out = np.where(turn[piece][:, None, None], out[..., ::-1] * (1, 1), out)
    return out + place[piece][:, None] + GAP, size, per_mm
