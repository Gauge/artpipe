"""Whether bound skin holds together when the joints bend.

Skin that follows the wrong limb looks right at rest and comes apart in the first step. Its distance to the bone does not
tell: a stout body has skin far from every bone and walks well. So each joint is bent here by a small angle, and the
triangles that are pulled apart are counted. They are measured against the skin that the joint moves: an arm is a small part
of the surface, and may break off at the shoulder without a trace in the total.
"""
import math

import numpy as np

ANGLE = 30          # degrees, in four directions
LONGER = 2          # an edge this many times as long as at rest is torn
GAP = .008          # if it also grew by this share of the figure's largest extent
LIMIT = .03         # torn share of the skin a joint moves. Well bound figures stayed at .02 or less, wrong limbs began at .04
SMALL = .04         # share of the surface that counts at least, or a pinched finger would weigh as much as a torn leg


def comes_apart(points, triangles, weights, bones):
    """`share` of the surface that tears, and for the worst `joints` the torn share of the skin each one moves.

    bones hold name, head, tail and parent's index, parents first."""
    points, weights = np.asarray(points, float), np.asarray(weights, float)
    triangles = np.asarray(triangles, int).reshape(-1, 3)
    size = float(np.ptp(points, axis=0).max()) if len(points) else 0
    sides = points[triangles]
    area = np.linalg.norm(np.cross(sides[:, 1] - sides[:, 0], sides[:, 2] - sides[:, 0]), axis=1) if len(triangles) else np.zeros(0)
    if not size or not area.sum():
        return {"share": 0., "joints": {}}
    area /= area.sum()
    # Copies of a point on a texture seam move as one, as in a retargeted clip.
    _, weld = np.unique(np.rint(points / size * 1e5).astype(np.int64), axis=0, return_inverse=True)
    weld = weld.reshape(-1)
    merged = np.zeros((weld.max() + 1, len(bones)))
    np.add.at(merged, weld, weights)
    merged /= np.maximum(merged.sum(1, keepdims=True), 1e-9)
    moved = merged[weld]
    del merged
    for i in range(len(bones) - 1, -1, -1):         # parents come first: a joint also moves what hangs from it
        if bones[i]["parent"] is not None:
            moved[:, bones[i]["parent"]] += moved[:, i]
    # Accumulate per block instead of copying three full weight rows for every face at once.
    held = np.zeros(len(bones))
    block = max(1, 65536 // max(len(bones), 1))
    for start in range(0, len(area), block):
        rows = slice(start, start + block)
        held += area[rows] @ moved[triangles[rows]].mean(1)
    limb = np.maximum(np.minimum(held, 1 - held), SMALL)
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    a, b = edges.T
    length = np.linalg.norm(points[a] - points[b], axis=1)
    torn, joints = np.zeros(len(triangles), bool), {}
    for i, bone in enumerate(bones):
        if bone["parent"] is None or not (np.abs(moved[a, i] - moved[b, i]) > 1e-9).any():
            continue
        head = np.asarray(bone["head"], float)
        along = np.asarray(bone["tail"], float) - head
        along /= max(np.linalg.norm(along), 1e-9)
        across = np.cross(along, (1, 0, 0) if abs(along[0]) < .7 else (0, 1, 0))
        across /= max(np.linalg.norm(across), 1e-9)
        here = np.zeros(len(triangles), bool)
        for x, y, z in (across, np.cross(along, across)):
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            for angle in (math.radians(ANGLE), -math.radians(ANGLE)):
                turn = math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
                bent = points + moved[:, i:i + 1] * ((points - head) @ turn.T)
                now = np.linalg.norm(bent[a] - bent[b], axis=1)
                here |= ((now > LONGER * length) & (now - length > GAP * size)).reshape(3, -1).any(0)
        torn |= here
        if share := float(area[here].sum()):
            joints[bone["name"]] = share / limb[i]
    worst = sorted(joints, key=joints.get, reverse=True)[:4]
    return {"share": float(area[torn].sum()), "joints": {name: round(float(joints[name]), 4) for name in worst}}
