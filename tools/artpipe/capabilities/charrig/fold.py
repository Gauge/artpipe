"""Deep bends of the trunk and the hips: the belly yields to the thigh, pressed skin keeps its volume, and a correcting
shape stays only where, and as far as, it helps. Every choice is measured on the figure itself."""

import numpy as np
from scipy.spatial import cKDTree
from .picture import normals
from . import skin as sk

SWELL = 1.045  # no filling makes a part thicker than this share of its thickness at rest
GOALS = {"squat": 0.88, "bow": 0.94}  # share of the volume a deep bend should keep
LEGS = ("squat", "bow", "long step", "walk")
ARMS = ("elbows bent", "arms crossed over", "arms forward", "arms up", "arms side")
FILLED = {"trunk bow": "trunk", "hip 60": "hip", "hip 112": "hip", "knee 125": "hip"}
KEYS = {
    "legs": [("hip", r) for r in ("groin", "belly", "seat", "rest")]
    + [("trunk", r) for r in ("groin", "belly", "seat")]
    + [("knee", "knee")],
    "arms": [("elbow", "all"), ("shoulder", "all")],
}


def soft(v):
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def weight(b, *names, w=None):
    w = b.weights if w is None else w
    return w[:, [k for k, n in enumerate(b.names) if n.startswith(names)]].sum(1)


def zone(b, name):
    names = ("pelvis", "thigh") + (
        ("spine",) if name == "trunk" else ("spine_01", "spine_02")
    )
    return np.clip(weight(b, *names) * 1.5 - 0.3, 0, 1)


def ease_belly(b, most=0.6):
    """A belly that stands out over the thighs hangs on the spine at its lower edge, not on the pelvis. How far it stands
    out is read from the body: a flat one keeps its weights."""
    x, tall = b.points, np.ptp(b.points[:, 1])
    hip = (b.head("thigh_l") + b.head("thigh_r")) / 2
    wide = np.abs(x[:, 0]) < np.abs(b.head("thigh_l")[0]) * 1.3
    level = lambda up, by: wide & (np.abs(x[:, 1] - hip[1] - up * tall) < by * tall)
    leg = x[level(-0.05, 0.012), 2].max()
    depth = (x[level(0.02, 0.02), 2].max() - leg) / tall
    share = most * soft((x[:, 2] - leg) / tall / 0.02 + 0.6)
    share *= soft((x[:, 1] - hip[1] + 0.04 * tall) / (0.05 * tall))
    share *= soft((depth - 0.01) / 0.025) * (x[:, 2] > hip[2] + 0.03 * tall)
    a = np.r_[b.tris[:, [0, 1]], b.tris[:, [1, 2]], b.tris[:, [2, 0]]]
    a = np.unique(np.r_[a, a[:, ::-1]], axis=0)
    count = np.bincount(a[:, 0], minlength=len(x))
    for _ in range(4):
        near = np.bincount(a[:, 0], share[a[:, 1]], len(x)) / count
        share = 0.5 * share + 0.5 * near
    w = b.weights.copy()
    low = [k for k, n in enumerate(b.names) if n.startswith(("pelvis", "thigh"))]
    give = w[:, low] * share[:, None]
    w[:, low] -= give
    w[:, b.at["spine_01"]] += give.sum(1)
    return w


def close(y, n, reach):
    """1 where other skin of the figure lies right in front of a point."""
    d, near = cKDTree(y).query(y, 24, distance_upper_bound=reach)
    hit = np.zeros(len(y))
    for k in range(1, 24):
        there = np.isfinite(d[:, k])
        o = np.where(there, near[:, k], 0)
        ahead = ((y[o] - y) * n).sum(1) > -0.002
        hit = np.maximum(hit, there & ((n[o] * n).sum(1) < -0.2) & ahead)
    return hit


def fill(F, y, m, where, goal=1.0):
    """What a bend presses out comes back beside the fold: the skin there rises until the volume is reached, nowhere
    above its thickness at rest by more than SWELL allows, and not where it is pressed or other skin lies in front."""
    b, mean = F.b, F.mean
    tall, whole = np.ptp(b.points[:, 1]), sk.volume(b.points, b.tris)
    bone = np.einsum("nab,nb->na", m[F.bone, :, :3], F.near) + m[F.bone, :, 3]
    n = normals(y, b.tris)
    shut = close(y, n, 0.03 * tall)
    for _ in range(3):
        shut, n = np.maximum(shut, 0.8 * (mean @ shut)), n + mean @ n
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    where = where * F.gives * (1 - np.clip(shut, 0, 1))
    for _ in range(4):
        where = 0.5 * where + 0.5 * (mean @ where)
    now, was = np.linalg.norm(y[F.i] - y[F.j], axis=1), np.linalg.norm(F.e, axis=1)
    tight = np.bincount(F.i, now, len(y)) / np.maximum(
        np.bincount(F.i, was, len(y)), 1e-9
    )
    for _ in range(3):
        tight = np.minimum(tight, 0.5 * tight + 0.5 * (mean @ tight))
    where = where * soft((tight - 0.72) / 0.2)
    r = np.linalg.norm(y - bone, axis=1)
    out = np.clip(((y - bone) * n).sum(1) / np.maximum(r, 1e-6), 0.3, 1)
    room = np.clip(SWELL * F.reach - r, 0, 0.03 * tall) / out

    def at(d):
        s = np.minimum(room, d) * where
        for _ in range(6):
            s = np.minimum(0.5 * s + 0.5 * (mean @ s), room)
        return y + n * s[:, None]

    low, high = 0, 0.03 * tall
    if sk.volume(at(high), b.tris) < goal * whole:
        return at(high)
    for _ in range(14):
        mid = (low + high) / 2
        if sk.volume(at(mid), b.tris) < goal * whole:
            low = mid
        else:
            high = mid
    return at(high)


def wanted(F, name, q):
    """The wanted surface of one studied pose, with its volume brought back where trunk and legs fold."""
    y, m = sk.wanted(F, name, q)
    if name in FILLED:
        y = fill(F, y, m, zone(F.b, FILLED[name]))
        if name != "knee 125":
            y = sk.apart(F, y, 30)
    return y, m


class Fold:
    """The correcting shapes of one figure, tuned in the poses in which people see them."""

    def __init__(self, b, F, first, fixes, poses):
        self.b, self.F, self.first, self.poses = b, F, first, poses
        self.fixes, self.strengths = (dict(fixes[0]), dict(fixes[1])), {}
        x, tall = b.points, np.ptp(b.points[:, 1])
        self.tall, self.whole = tall, sk.volume(x, b.tris)

        def ball(joint, r, shift=(0, 0, 0), sharp=1.7):
            at = [b.head(f"{joint}_{s}") + np.multiply(shift, (g * tall, tall, tall)) for s, g in (("l", 1), ("r", -1))]
            return np.max([soft(sharp * (1 - np.linalg.norm(x - p, axis=1) / (r * tall))) for p in at], 0)

        front = soft((x[:, 2] - b.head("thigh_l")[2]) / (0.05 * tall) + 0.3)
        groin = ball("thigh", 0.13) * front
        R = {
            "groin": groin,
            "belly": (1 - groin) * front * soft(weight(b, "spine", "pelvis") * 1.3),
            "seat": (1 - groin) * (1 - front) * soft(weight(b, "spine", "pelvis", "thigh") * 1.3),
            "knee": ball("calf", 0.1) * (1 - groin),
        }
        R["rest"] = np.clip(1 - sum(R.values()), 0, 1)
        self.region = {**R, "all": np.ones(len(x))}
        self.crease = ball("thigh", 0.13, (0.03, 0.02, 0.02), 1.9)
        self.side = np.clip(0.5 + x[:, 0] / (0.024 * tall), 0, 1)
        ends = weight(b, "head", "neck", "jaw", "hand", "thumb", *sk.FINGERS, "foot", "ball", w=first)
        limb = weight(b, "upperarm", "lowerarm", w=first) > 0.5
        plain = (ends[b.tris] < 0.5).all(1)
        self.part = {"legs": b.tris[plain], "arms": b.tris[plain & limb[b.tris].any(1)]}
        self.pairs = {k: self.neighbours(t)[0] for k, t in self.part.items()}

    @staticmethod
    def neighbours(tris):
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
        f = np.tile(np.arange(len(tris)), 3)
        o = np.lexsort((e[:, 1], e[:, 0]))
        e, f = e[o], f[o]
        same = (e[1:] == e[:-1]).all(1)
        return np.c_[f[1:][same], f[:-1][same]], e[1:][same]

    def numbers(self, y, part="legs"):
        """Volume, surfaces that cross each other, and the sharpest edge in degrees (998 of 1000 lie below it)."""
        t, pair = self.part[part], self.pairs[part]
        n = np.cross(y[t[:, 1]] - y[t[:, 0]], y[t[:, 2]] - y[t[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        edge = np.degrees(np.arccos(np.clip((n[pair[:, 0]] * n[pair[:, 1]]).sum(1), -1, 1)))
        return sk.volume(y, self.b.tris) / self.whole, len(sk.cuts(y, t, self.b.points)), np.percentile(edge, 99.8)

    def plain(self, name):
        b = self.b
        now, b.weights = b.weights, self.first
        y = b.skin(b.matrices(self.poses[name]))
        b.weights = now
        return y

    def uncorrected(self, name, part="legs"):
        return self.numbers(self.plain(name), part)

    @staticmethod
    def cost(now, first, goal=0.0, least=0.0):
        """Above all no pose may lose what it has: volume without the shapes, cuts and edges of the plain weights."""
        volume, cuts, edge = now
        return (
            max(0, cuts - first[1]) / 40
            + max(0, edge - first[2]) / 20
            + 30 * max(0, goal - volume)
            + 60 * max(0, least - 0.003 - volume)
            + 3 * max(0, 1 - volume)
            + cuts / 600
        )

    # ---- how strong a shape is, region by region ----
    def tune(self, part):
        """The strength of each group's shapes in each region, from 0 (it does not help) to 1."""
        b, keys, names = self.b, KEYS[part], LEGS if part == "legs" else ARMS
        base, more, first, least = {}, {}, {}, {}
        zero = np.zeros_like(b.points)
        for name in names:
            q = self.poses[name]
            m, share = b.matrices(sk.complete(b, q)), sk.shares(b, self.fixes, q)
            own, other = {k: zero.copy() for k in keys}, zero.copy()
            for shape, (i, d, group, _) in self.fixes[0].items():
                if share[shape] < 1e-4:
                    continue
                g, left = group.removesuffix("_l").removesuffix("_r"), np.ones(len(i))
                for k in keys:
                    if k[0] == g:
                        own[k][i] += d * (share[shape] * self.region[k[1]][i])[:, None]
                        left -= self.region[k[1]][i]
                other[i] += d * (share[shape] * np.clip(left, 0, 1))[:, None]
            still = b.skin(m, points=zero)
            base[name] = b.skin(m, points=b.points + other)
            more[name] = {k: b.skin(m, points=v) - still for k, v in own.items()}
            first[name] = self.uncorrected(name, part)
            least[name] = sk.volume(base[name], b.tris) / self.whole

        def worth(s):
            return sum(
                self.cost(self.numbers(base[n] + sum(s[k] * more[n][k] for k in keys), part), first[n], least=least[n])
                for n in names
            )

        s = dict.fromkeys(keys, 0.0)
        best = worth(s)
        for turn in range(3):
            before = best
            for k in keys:
                for v in (0.35, 0.7, 1.0) if turn == 0 else (s[k] - 0.2, s[k] - 0.1, s[k] + 0.1, s[k] + 0.2):
                    v = round(v, 2)
                    if 0 <= v <= 1 and v != s[k] and (c := worth({**s, k: v})) < best - 1e-3:
                        best, s = c, {**s, k: v}
            if best > before - 0.01:
                break
        return s

    def weaken(self, strength):
        self.strengths.update(strength)
        for shape, (i, d, group, k) in list(self.fixes[0].items()):
            g = group.removesuffix("_l").removesuffix("_r")
            own = [(r, v) for (at, r), v in strength.items() if at == g]
            if own:
                left = 1 - sum(self.region[r][i] for r, _ in own)
                f = np.clip(left, 0, 1) + sum(self.region[r][i] * v for r, v in own)
                self.fixes[0][shape] = (i, d * f[:, None], group, k)

    # ---- bends of several joints together ----
    def unfold(self, y, m, rounds=60):
        """Skin that a bend turns inside out, or folds sharper than it was at rest, runs on smoothly."""
        b, mean, t = self.b, self.F.mean, self.b.tris
        pair, edge = self.neighbours(t)
        unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
        face = lambda p: unit(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]))
        flat = face(b.points)
        turned = np.einsum("fab,fb->fa", np.einsum("fj,jab->fab", b.weights[t].mean(1), m[:, :, :3]), flat)
        smooth = (flat[pair[:, 0]] * flat[pair[:, 1]]).sum(1) > 0.5
        gives = zone(b, "trunk") * self.F.gives
        for _ in range(rounds):
            n, bad = face(y), np.zeros(len(y))
            bad[edge[smooth & ((n[pair[:, 0]] * n[pair[:, 1]]).sum(1) < 0.2)].ravel()] = 1
            bad[t[(n * turned).sum(1) < -0.1].ravel()] = 1
            if not bad.any():
                break
            for _ in range(3):
                bad = np.maximum(bad, 0.75 * (mean @ bad))
            y = y + 0.6 * (bad * gives)[:, None] * (mean @ y - y)
        return y

    def slim(self, y, m, plain):
        """Trunk and legs get at most 5 percent thicker than at rest, or within what the plain weights already gave."""
        F = self.F
        bone = np.einsum("nab,nb->na", m[F.bone, :, :3], F.near) + m[F.bone, :, 3]
        thick, was = (np.linalg.norm(p - bone, axis=1) for p in (y, plain))
        most = np.maximum(1.05 * F.reach, was)
        over = np.maximum(thick - most, 0) * zone(self.b, "trunk")
        for _ in range(3):  # the skin around goes along, so no dent is left
            over = np.maximum(over, 0.6 * (F.mean @ over))
        return y + (bone - y) * (over / np.maximum(thick, 1e-6))[:, None]

    def back(self, y, goal, m):
        """What has to be added at rest so that the pose shows goal instead of y; tiny shifts are left out."""
        d = sk.shape(self.b, m, goal) - sk.shape(self.b, m, y)
        return d * np.clip(np.linalg.norm(goal - y, axis=1) / 4e-4 - 0.5, 0, 1)[:, None]

    def look(self, name, fixes=None):
        return self.numbers(sk.move(self.b, self.poses[name], fixes or self.fixes)[0])

    @staticmethod
    def sparse(d, *rest):
        i = np.flatnonzero(np.linalg.norm(d, axis=1) > 4e-4)
        return (i, d[i], *rest)

    def bow(self):
        """The shape of the bent trunk is made once more in the bow, where pelvis and spine bend together."""
        b, q, name = self.b, self.poses["bow"], "fix_trunk_bow"
        if name not in self.fixes[0]:
            return
        m, (y, share) = b.matrices(sk.complete(b, q)), sk.move(b, q, self.fixes)
        goal = self.unfold(y, m)
        if sk.volume(goal, b.tris) < 0.965 * self.whole:
            goal = fill(self.F, goal, m, zone(b, "trunk"), 0.965)
        goal = self.slim(sk.apart(self.F, goal, 40), m, self.plain("bow"))
        i, d, *rest = self.fixes[0][name]
        whole = self.back(y, goal, m) / share[name]
        whole[i] += d
        new = {**self.fixes[0], name: self.sparse(whole, *rest)}, self.fixes[1]
        first, goal = self.uncorrected("bow"), GOALS["bow"]
        if self.cost(self.look("bow", new), first, goal) < self.cost(self.look("bow"), first, goal):
            self.fixes = new

    def squat(self, spared):
        """A shape for trunk and hips bent together. spared: how much of the filling the crease beside the hip is spared.
        Returns what it costs and the fixes with it."""
        b, q = self.b, self.poses["squat"]
        S, keys = self.fixes
        share = sk.shares(b, self.fixes, q)
        m, y = b.matrices(sk.complete(b, q)), sk.move(b, q, self.fixes)[0]
        bare = {k: v for k, v in S.items() if not k.startswith(("fix_trunk", "fix_hip"))}
        goal = self.unfold(sk.move(b, q, (bare, keys))[0], m)
        goal = fill(self.F, goal, m, (1 - spared * self.crease) * zone(b, "hip"), 0.92)
        goal = self.unfold(sk.apart(self.F, goal, 40), m, 20)
        goal = self.slim(goal, m, self.plain("squat"))
        d, first, tries = self.back(y, goal, m), self.uncorrected("squat"), []
        for strength in (1.0, 0.6):
            new = dict(S)
            for s, half in (("l", self.side), ("r", 1 - self.side)):
                pair = "fix_trunk_bow", f"fix_hip_{s}_112"
                if min(share.get(p, 0) for p in pair) > 1e-3:
                    full = float(share[pair[0]] * share[pair[1]])
                    new[f"fix_trunk_hip_{s}"] = self.sparse(d * half[:, None] * strength, "together", (*pair, full))
            # of two that are equally good the one with the rounder flank
            tries.append((self.cost(self.look("squat", (new, keys)), first, GOALS["squat"]) + 0.1 * (1 - spared), new))
        return min(tries, key=lambda t: t[0])

    def choose(self, tries):
        cost, new = min(tries, key=lambda t: t[0])
        if cost < self.cost(self.look("squat"), self.uncorrected("squat"), GOALS["squat"]):
            self.fixes = new, self.fixes[1]
