"""How far a figure can bend its hips in the squat before its thighs run through its belly."""

import numpy as np
from scipy.spatial import cKDTree

from .picture import normals
from .skeleton import eased
from .skin import move

LEAST = 40
TOUCH = 0.006  # of the body height: skin that lies on skin, not a thigh inside a belly
CREASE = 2.0  # half thicknesses of the thigh: nearer to the hip joint the skin always folds


class Belly:
    """Thighs and belly of a figure, and how deep one lies in the other."""

    def __init__(self, b):
        self.b = b
        names = np.array(b.names)[b.weights.argmax(1)]
        used = np.isin(np.arange(len(b.points)), b.tris)
        has = lambda *w: used & np.array([n.startswith(w) for n in names])  # noqa: E731
        x = b.points
        hip, knee = (b.head(n) for n in ("thigh_l", "calf_l"))
        self.leg = np.flatnonzero(has("thigh", "calf"))
        front = normals(x, b.tris)[:, 2] > 0
        self.trunk = np.flatnonzero(has("pelvis", "spine", "breast"))
        # what meets in a squat is the front of both; the seat always lies in the leg
        self.pairs = [
            (a[front[a]], c)
            for a, c in ((self.trunk, self.leg), (self.leg, self.trunk))
        ]
        self.tall = np.ptp(x[used][:, 1])
        middle = hip[1] + 0.4 * (knee[1] - hip[1])
        ring = x[self.leg]
        ring = ring[
            (np.abs(ring[:, 1] - middle) < 0.02 * self.tall)
            & (ring[:, 0] * np.sign(hip[0]) > 0)
        ]
        thick = np.ptp(ring[:, 2]) / 2
        self.free = np.hypot(*(x[:, 1:] - hip[1:]).T) > CREASE * thick

    def depth(self, x):
        """The deepest point of one part under the skin of the other, as a share of the height."""
        n, deepest = normals(x, self.b.tris), 0.0
        for a, c in self.pairs:
            a = a[self.free[a]]
            near = c[cKDTree(x[c]).query(x[a], k=6)[1]]
            above = ((x[a][:, None] - x[near]) * n[near]).sum(2).max(1)
            deepest = max(deepest, float((-above).max(initial=0)))
        return deepest / self.tall


def hip_limit(b, squat, fixes=None):
    """The largest hip angle of the squat, in whole degrees, at which thighs and belly only touch."""
    belly, full = Belly(b), b.hip

    def free(angle):
        return belly.depth(move(b, eased(squat, angle / full), fixes)[0]) <= TOUCH

    good = LEAST
    for angle in range(LEAST + 6, full + 6, 6):  # upwards: far inside, depth shrinks again
        if not free(min(angle, full)):
            break
        good = min(angle, full)
    else:
        return full
    while good + 1 < min(angle, full) and free(good + 1):
        good += 1
    return good
