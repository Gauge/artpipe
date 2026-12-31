"""Shape the base, bring it to a T rest and pose it."""
import numpy as np

from . import base as basemesh

MAX_INFLUENCES = 4


class Body:
    """Shaped base in metres with joints, weights and a T-pose rest."""

    def __init__(self, base, macro, shape, height=None):
        self.base = base
        verts, self.applied = base.shaped(macro, shape)
        ground = verts[base.cubes["joint-ground"]].mean(0)[1]
        heads, tails = base.joints(verts)
        self.a_verts = basemesh.to_metres(verts, ground)
        self.a_heads = basemesh.to_metres(heads, ground)
        self.a_tails = basemesh.to_metres(tails, ground)
        s = 1.0
        if height:
            s = height / self.a_verts[base.faces["body"][:, :, 0].ravel(), 1].max()
            for arr in (self.a_verts, self.a_heads, self.a_tails):
                arr *= s
        self.scale = s
        self.weights = limit(base.weights)
        self.names = base.joint_names
        self.index = {n: i for i, n in enumerate(self.names)}
        self.parents = base.parents
        local = self.t_rotations()
        self.verts, self.heads, rots = basemesh.pose(self.a_verts, self.a_heads, self.parents,
                                                       self.weights, local)
        self.tails = np.array([self.heads[j] + rots[j] @ (self.a_tails[j] - self.a_heads[j])
                               for j in range(len(self.names))])
        self.t_rot = rots
        self.local_t = local

    def t_rotations(self):
        """Rotate each arm chain about the joints so it lies along +-X."""
        local = {}
        h, t = self.a_heads, self.a_tails
        for s, sign in (("l", 1), ("r", -1)):
            up, low, hand = (self.index[f"{k}_{s}"] for k in ("upperarm", "lowerarm", "hand"))
            target = np.array([sign, 0, 0.0])
            r_up = basemesh.rotation_between(h[low] - h[up], target)
            local[up] = r_up
            forearm = r_up @ (h[hand] - h[low])
            r_low = basemesh.rotation_between(forearm, target)
            local[low] = r_up.T @ r_low @ r_up  # pose() composes parent @ local
        return local

    def posed(self, local):
        """LBS from the T rest with extra rotations (joint index -> 3x3 in the parent frame)."""
        verts, heads, rots = basemesh.pose(self.verts, self.heads, self.parents, self.weights, local)
        return verts, heads, rots

    def group(self, name):
        return self.base.faces[name]


def limit(weights, k=MAX_INFLUENCES):
    w = weights.copy()
    if w.shape[1] > k:
        drop = np.argsort(w, axis=1)[:, :-k]
        np.put_along_axis(w, drop, 0, axis=1)
    total = w.sum(1, keepdims=True)
    return np.where(total > 0, w / np.maximum(total, 1e-12), 0)
