"""Where the skin should lie in a pose: stiff surface, limbs keep their thickness, folds meet at the joint's mid plane.
Then weights that follow it as well as weights can, and shapes for the rest."""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from scipy.spatial import cKDTree
from .picture import normals
from .skeleton import turn, axes, arm, fist, back, SIDES, FINGERS

TWIST = (
    ("lowerarm_twist_01", "lowerarm", "hand", 0.5),
    ("upperarm_twist_01", "upperarm", "lowerarm", 0.35),
    ("thigh_twist_01", "thigh", "calf", 0.35),
)
FOLDS = (
    ("lowerarm", "upperarm"),
    ("calf", "thigh"),
    ("thigh", "spine_02"),
    ("upperarm", "spine_03"),
    ("hand", "lowerarm"),
    ("foot", "calf"),
    ("neck_01", "spine_02"),
) + tuple(
    (f"{f}_{n}", f"{f}_{p}" if p else "hand")
    for f in FINGERS + ("thumb",)
    for n, p in (("01", ""), ("02", "01"), ("03", "02"))
)


def split_twist(r, axis):
    """r = swing @ twist about axis; the twist in degrees."""
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    w = 1 + np.trace(r)
    return np.degrees(2 * np.arctan2(v @ axis, w))


def add_twist(b):
    """Six helper joints that share the turn of forearm, upper arm and thigh; weights move over from their parent only."""
    for name, top, low, share in TWIST:
        for s, _ in SIDES:
            t, l = b.at[f"{top}_{s}"], b.at[f"{low}_{s}"]
            h, e = b.heads[t], b.heads[l]
            d = e - h
            L = np.linalg.norm(d)
            d = d / L
            u = np.clip((b.points - h) @ d / L, 0, 1)
            # forearm: from none at the elbow to all at the wrist; upper arm and thigh: all at the root, none at the joint below
            g = (
                np.clip(u / 0.97, 0, 1)
                if low == "hand"
                else np.clip(1 - (u - 0.05) / 0.85, 0, 1)
            )
            g = g if low == "hand" else g * g * (3 - 2 * g)
            w = b.weights[:, t] * g
            b.weights[:, t] -= w
            b.weights = np.c_[b.weights, w]
            b.at[f"{name}_{s}"] = len(b.names)
            b.names.append(f"{name}_{s}")
            b.heads = np.vstack([b.heads, h + d * L * share])
            b.parents = np.append(b.parents, t)
            b.order.append(len(b.names) - 1)


def complete(b, q):
    """Give the helper joints their part of the turn."""
    q = dict(q)
    A = axes(b)
    for s, _ in SIDES:
        for name, top, low, _ in TWIST:
            if f"{name}_{s}" not in b.at:
                continue
            if low == "hand":
                a = A[f"foreline_{s}"]
                r = q.get(f"hand_{s}")
                if r is not None:
                    q[f"{name}_{s}"] = turn(a, split_twist(r, a))
            else:
                a = b.head(f"{low}_{s}") - b.head(f"{top}_{s}")
                a /= np.linalg.norm(a)
                r = q.get(f"{top}_{s}")
                if r is not None:
                    q[f"{name}_{s}"] = turn(a, -0.8 * split_twist(r, a))
    return q


def toes(b):
    """The front foot bends in one line at the ball; loose toe points that hung on the foot go along."""
    for s, _ in SIDES:
        f, j = b.at[f"foot_{s}"], b.at[f"ball_{s}"]
        own = b.weights[:, f] + b.weights[:, j]
        sel = own > 0
        d = b.points[b.weights[:, j] > 0.9].mean(0) - b.heads[f]
        d[1] = 0
        d /= np.linalg.norm(d)
        L = np.ptp(b.points[own > 0.9] @ d)
        u = np.clip(((b.points - b.heads[j]) @ d / L + 0.07) / 0.14, 0, 1)
        u = u * u * (3 - 2 * u)
        b.weights[sel, j] = (own * u)[sel]
        b.weights[sel, f] = (own * (1 - u))[sel]


class Flesh:
    def __init__(self, b):
        self.b = b
        self.normal = normals(b.points, b.tris)
        x, t = b.points, b.tris
        n = len(x)
        I, J, V = [], [], []
        for k in range(3):
            i, j, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]
            u, v = x[i] - x[o], x[j] - x[o]
            c = (u * v).sum(1) / np.maximum(
                np.linalg.norm(np.cross(u, v), axis=1), 1e-12
            )
            c = np.clip(c / 2, 0.05, 3)
            I += [i, j]
            J += [j, i]
            V += [c, c]
        W = sp.coo_matrix(
            (np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)
        ).tocsr()
        self.W = W
        self.L = sp.diags(np.asarray(W.sum(1)).ravel()) - W
        c = W.tocoo()
        self.i, self.j, self.w = c.row, c.col, c.data
        self.e = x[self.i] - x[self.j]
        # nearest point of the own bones
        self.child = {}
        for j, p in enumerate(b.parents):
            if p >= 0 and "twist" not in b.names[j]:
                self.child.setdefault(p, []).append(j)
        best = np.full(n, 1e9)
        self.near = np.zeros((n, 3))
        self.bone = np.zeros(n, int)
        for j in range(len(b.names)):
            sel = np.flatnonzero(b.weights[:, j] > 0.05)
            if not len(sel):
                continue
            ends = [b.heads[c] for c in self.child.get(j, [])] or [
                b.heads[j] + (b.heads[j] - b.heads[b.parents[j]]) * 0.8
            ]
            for e in ends:
                d = e - b.heads[j]
                k = np.clip((x[sel] - b.heads[j]) @ d / max(d @ d, 1e-12), 0, 1)
                c = b.heads[j] + k[:, None] * d
                r = np.linalg.norm(x[sel] - c, axis=1)
                m = r < best[sel]
                best[sel[m]] = r[m]
                self.near[sel[m]] = c[m]
                self.bone[sel[m]] = j
        self.reach = best
        top = b.weights.max(1)
        self.hold = np.where(
            top > 0.985, 1.0, 0.012 + 0.08 * np.clip((top - 0.75) / 0.235, 0, 1) ** 2
        )
        chest = b.weights[
            :, [k for k, v in enumerate(b.names) if v.startswith("spine")]
        ].sum(1)
        self.hold = np.maximum(
            self.hold, 0.5 * np.clip((chest - 0.55) / 0.35, 0, 1)
        )  # chest and belly do not follow a limb
        a = np.zeros(n)
        np.add.at(
            a,
            t.ravel(),
            np.repeat(
                np.linalg.norm(
                    np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1
                )
                / 6,
                3,
            ),
        )
        self.area = a
        trunk = np.isin(
            self.bone,
            [
                k
                for k, v in enumerate(b.names)
                if v.startswith(("spine", "clav", "Root"))
            ],
        )
        self.thick = 0.10 * np.where((top > 0.985) | trunk, 0, 1)
        skull = b.weights[:, b.at["head"]] if "head" in b.at else 0 * top
        self.gives = skull < 0.985  # skull and mouth lining stay as they are
        self.lu = {}
        A = (W > 0).astype(float)
        self.mean = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A

    def planes(self, q, m):
        out = []
        b = self.b
        for joint, ref in FOLDS:
            for s in ("_l", "_r", ""):
                if joint + s not in b.at or joint + s not in q:
                    continue
                j = b.at[joint + s]
                r = b.at.get(ref + s, b.at.get(ref))

                def P(k, i):
                    return m[k, :, :3] @ b.heads[i] + m[k, :, 3]

                h = P(j, j)
                kids = self.child.get(j)
                e = (
                    P(j, kids[0])
                    if kids
                    else m[j, :, :3] @ (b.heads[j] * 1.8 - b.heads[b.parents[j]] * 0.8)
                    + m[j, :, 3]
                )
                if joint in ("neck_01", "head"):
                    e = h + m[j, :, :3] @ np.array([0, 0.15, 0])
                d1 = e - h
                d0 = P(r, r) - h
                L = min(np.linalg.norm(d1), np.linalg.norm(d0))
                d1 /= np.linalg.norm(d1)
                d0 /= np.linalg.norm(d0)
                if d1 @ d0 < -0.75:
                    continue  # hardly bent
                nrm = d1 - d0
                nrm /= np.linalg.norm(nrm)
                inner = d1 + d0
                inner /= np.linalg.norm(inner)
                w = b.weights
                own = w[:, [k for k in range(len(b.names)) if self.under(k, j)]].sum(1)
                near = np.linalg.norm(b.points - b.heads[j], axis=1) < L * (
                    1.1 if L < 0.12 else 0.8
                )
                mine = (
                    [r]
                    if joint not in ("neck_01", "head")
                    else [
                        k
                        for k in range(len(b.names))
                        if b.names[k].startswith(("spine", "neck", "clav"))
                    ]
                )
                mine = [
                    k
                    for k in range(len(b.names))
                    if k in mine
                    or b.parents[j] == k
                    or (b.parents[k] in mine and "twist" in b.names[k])
                ]
                near &= own + w[:, mine].sum(1) > 0.6
                if joint == "upperarm":  # only the armpit, not shoulder and neck
                    near &= b.points[:, 1] < b.heads[j][1]
                side = np.where(own > 0.5, 1.0, -1.0)
                out.append((h, nrm, inner, side, near, joint))
        return out

    def under(self, k, j):
        while k >= 0:
            if k == j:
                return True
            k = self.b.parents[k]
        return False

    def pose(self, q, rounds=40, stiff=0.0):
        b = self.b
        hold = np.maximum(self.hold, stiff)
        if stiff not in self.lu:
            self.lu[stiff] = sl.splu((self.L + sp.diags(hold + self.thick)).tocsc())
        lu = self.lu[stiff]
        m = b.matrices(q)
        y0 = b.skin(m)
        y = y0.copy()
        c = np.einsum("nab,nb->na", m[self.bone, :, :3], self.near) + m[self.bone, :, 3]
        planes = self.planes(q, m)
        n = len(y)
        goal = y0.copy()
        for it in range(rounds):
            f = y[self.i] - y[self.j]
            S = np.zeros((n, 9))
            o = (self.w[:, None, None] * self.e[:, :, None] * f[:, None, :]).reshape(
                -1, 9
            )
            for k in range(9):
                S[:, k] = np.bincount(self.i, o[:, k], n)
            U, _, Vt = np.linalg.svd(S.reshape(-1, 3, 3))
            D = np.linalg.det(np.einsum("nab,nbc->nac", U, Vt))
            U[:, :, 2] *= D[:, None]
            R = np.einsum("nba,ncb->nac", Vt, U)
            g = (
                0.5
                * self.w[:, None]
                * np.einsum("nab,nb->na", R[self.i] + R[self.j], self.e)
            )
            rhs = np.stack([np.bincount(self.i, g[:, k], n) for k in range(3)], 1)
            r = y - c
            l = np.linalg.norm(r, axis=1)
            thick = c + r * (np.maximum(l, self.reach) / np.maximum(l, 1e-6))[:, None]
            for h, nrm, inner, side, near, _ in planes:
                d = (thick - h) @ nrm * side
                bad = near & (d < 0.0008) & ((thick - h) @ inner > 0)
                thick[bad] += ((0.0008 - d[bad]) * side[bad])[:, None] * nrm
            y = lu.solve(rhs + hold[:, None] * goal + self.thick[:, None] * thick)
        for h, nrm, inner, side, near, _ in planes:
            d = (y - h) @ nrm * side
            bad = near & self.gives & (d < 0.0004) & ((y - h) @ inner > 0)
            y[bad] += ((0.0004 - d[bad]) * side[bad])[:, None] * nrm
        d = y - y0
        free = b.weights.max(1) < 0.999
        for _ in range(4):
            d = np.where(
                free[:, None], 0.5 * d + 0.5 * (self.mean @ d), d
            )  # no kinks where a fold begins
        return y0 + d, m


def study(b):
    """One joint after the other through its range, both sides at once: name -> (pose, joints it belongs to)."""
    P = {}
    A = axes(b)

    def two(name, make):
        q = {}
        for s, sign in SIDES:
            make(q, s, sign)
        P[name] = q

    for d in (70, 135):
        two(
            f"elbow {d}",
            lambda q, s, g, d=d: q.update(
                {f"lowerarm_{s}": turn(A[f"lowerarm_{s}"], d)}
            ),
        )
    for d in (65, 125):
        two(
            f"knee {d}",
            lambda q, s, g, d=d: q.update({f"calf_{s}": turn([1, 0, 0], d)}),
        )
    for d in (60, 112, -28):
        two(
            f"hip {d}",
            lambda q, s, g, d=d: q.update({f"thigh_{s}": turn([-1, 0, 0], d)}),
        )
    two("hip out", lambda q, s, g: q.update({f"thigh_{s}": turn([0, 0, 1], g * 40)}))
    two("arm side", lambda q, s, g: arm(b, q, s, (1, 0, 0), (6, 0)))
    two("arm up", lambda q, s, g: arm(b, q, s, (0.12, 1, 0), (42, 0)))
    two("arm forward", lambda q, s, g: arm(b, q, s, (0.05, 0, 1), (6, 14)))
    two("arm back", lambda q, s, g: arm(b, q, s, (0.2, -0.8, -0.6), (0, -8)))
    two("arm across", lambda q, s, g: arm(b, q, s, (-0.55, -0.1, 1), (3, 20)))
    two(
        "wrist in",
        lambda q, s, g: q.update({f"hand_{s}": turn(A[f"middle_01_{s}"], 65)}),
    )
    two(
        "wrist out",
        lambda q, s, g: q.update({f"hand_{s}": turn(A[f"middle_01_{s}"], -60)}),
    )
    two(
        "palm turned",
        lambda q, s, g: q.update({f"hand_{s}": turn(A[f"foreline_{s}"], g * 85)}),
    )
    two("foot up", lambda q, s, g: q.update({f"foot_{s}": turn([-1, 0, 0], 28)}))
    two(
        "foot down",
        lambda q, s, g: q.update(
            {f"foot_{s}": turn([-1, 0, 0], -45), f"ball_{s}": turn([-1, 0, 0], 40)}
        ),
    )
    two("fingers half", lambda q, s, g: fist(b, q, s, 0.5))
    two("fingers full", lambda q, s, g: fist(b, q, s, 1.0))
    for n, d in (("bow", 26), ("back", -24)):
        P["head " + n] = {
            "neck_01": turn([1, 0, 0], d * 0.9),
            "head": turn([1, 0, 0], d),
        }
    for n, d in (("left", 1), ("right", -1)):
        P["head " + n] = {
            "neck_01": turn([0, 1, 0], 28 * d),
            "head": turn([0, 1, 0], 42 * d),
        }
        q = {}
        back(q, 0, 0, 50 * d)
        P["trunk " + n] = q
        q = {}
        back(q, 0, 32 * d)
        P["trunk side " + n] = q
    q = {}
    back(q, 60)
    P["trunk bow"] = q
    q = {}
    back(q, -25)
    P["trunk back"] = q
    return {k: complete(b, q) for k, q in P.items()}


def relax(F, y, share, rounds, only_out=False):
    """Skin in a region evens itself out; only_out fills hollows and leaves every rise as it is."""
    t = F.b.tris
    for _ in range(rounds):
        d = F.mean @ y - y
        if only_out:
            f = np.cross(y[t[:, 1]] - y[t[:, 0]], y[t[:, 2]] - y[t[:, 0]])
            n = np.stack(
                [
                    np.bincount(t.ravel(), np.repeat(f[:, k], 3), len(y))
                    for k in range(3)
                ],
                1,
            )
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            d = n * np.maximum((d * n).sum(1), 0)[:, None]
        y = y + d * share[:, None]
    return y


def region(b, joint, radius, joints):
    """1 near a joint on the named bones, fading to 0 at radius (share of the body height)."""
    w = b.weights[:, [b.at[j] for j in joints]].sum(1)
    d = np.linalg.norm(b.points - b.head(joint), axis=1) / (
        radius * np.ptp(b.points[:, 1])
    )
    f = np.clip(1.6 * (1 - d), 0, 1)
    return f * np.clip(w * 4 - 0.1, 0, 1)


def wanted(F, name, q):
    y, m = press(F, name, q)
    b = F.b
    for s, _ in SIDES:
        if (
            name == "arm up"
        ):  # shoulder and neck meet in one round hollow above the joint
            bones = [f"upperarm_{s}", f"upperarm_twist_01_{s}", f"clavicle_{s}"]
            wide, close = (region(b, f"upperarm_{s}", r, bones) for r in (0.12, 0.09))
            top = np.clip(0.5 + 1.4 * F.normal[:, 1], 0, 1)
            y = relax(F, y, 0.9 * wide, 120, True)
            y = relax(F, y, 0.8 * top * close, 12)
            y = relax(F, y, 0.9 * wide, 40, True)
        elif name.startswith("arm"):
            y = relax(
                F,
                y,
                0.9
                * region(
                    b,
                    f"upperarm_{s}",
                    0.085,
                    [f"upperarm_{s}", f"upperarm_twist_01_{s}", f"clavicle_{s}"],
                ),
                12,
                True,
            )
        if name == "arm across":  # the soft side of the arm gives way to the chest
            bones = [
                f"upperarm_{s}",
                f"upperarm_twist_01_{s}",
                f"clavicle_{s}",
                "spine_03",
            ]
            under = np.clip(0.5 - 1.4 * F.normal[:, 1], 0, 1)
            y = relax(F, y, 0.8 * under * region(b, f"upperarm_{s}", 0.09, bones), 20)
        if name in ("hip 60", "hip 112"):
            j = b.head(f"thigh_{s}")
            H = np.ptp(b.points[:, 1])
            front = np.clip((b.points[:, 2] - j[2]) / (0.02 * H), 0, 1)
            y = relax(
                F,
                y,
                0.6
                * front
                * region(
                    b,
                    f"thigh_{s}",
                    0.10,
                    [f"thigh_{s}", f"thigh_twist_01_{s}", "pelvis"],
                ),
                25,
            )
        if name == "palm turned":
            bones = [f"lowerarm_{s}", f"lowerarm_twist_01_{s}", f"hand_{s}"]
            near = 0.6 * region(b, f"hand_{s}", 0.05, bones)
            y = relax(
                F, relax(F, y, near, 3), near, 14, True
            )  # filled, so the wrist keeps its girth
        if (
            name == "elbow 70"
        ):  # half bent, the skin rounds off; the sharp fold belongs to the full bend
            bones = [
                f"upperarm_{s}",
                f"upperarm_twist_01_{s}",
                f"lowerarm_{s}",
                f"lowerarm_twist_01_{s}",
            ]
            bend = region(b, f"lowerarm_{s}", 0.045, bones)
            y = relax(F, relax(F, y, 0.7 * bend, 5), 0.7 * bend, 10, True)
    if name.startswith(("arm", "elbow")):
        y = apart(F, y)
    return y, m


def apart(F, y, rounds=24, step=3.5e-4, rings=6):
    """Skins that go through each other both draw back into their own flesh until they only touch.
    Returns the round with the fewest cuts. step: share of the body height."""
    b = F.b
    c = cuts(y, b.tris, b.points)
    if not len(c):
        return y
    near = np.zeros(len(y))
    near[b.tris[c]] = 1
    for _ in range(rings):
        near = np.maximum(near, F.mean @ near > 0)
    part = b.tris[(near[b.tris] > 0).all(1)]
    step = step * np.ptp(b.points[:, 1])
    best, fewest, y = y, len(c), y.copy()
    for _ in range(rounds):
        c = cuts(y, part, b.points)
        if len(c) < fewest:
            best, fewest = y.copy(), len(c)
        if not len(c):
            break
        s = np.zeros(len(y))
        s[part[c]] = 1
        for _ in range(2):
            s = np.maximum(s, F.mean @ s)
        y -= normals(y, part) * (step * s * F.gives)[:, None]
    return best


def press(F, name, q):
    return F.pose(
        q,
        stiff=0.6
        if name.startswith("trunk")
        else 0.3
        if name.startswith("head")
        else 0.0,
    )


def simplex(w):
    u = -np.sort(-w, 1)
    c = np.cumsum(u, 1) - 1
    k = np.arange(1, w.shape[1] + 1)
    r = (u - c / k > 0).sum(1)
    return np.maximum(w - (c[np.arange(len(w)), r - 1] / r)[:, None], 0)


def refit(b, seen, keep=1.5e-3, most=4):
    """Weights nearest to the wanted surfaces over all studied poses; only joints of the neighbourhood, at most four."""
    w0 = b.weights
    n = len(w0)
    near = w0.copy()
    L = sp.coo_matrix(
        (np.ones(len(b.tris) * 3), (b.tris.ravel(), np.roll(b.tris, 1, 1).ravel())),
        (n, n),
    ).tocsr()
    L = ((L + L.T) > 0).astype(float)
    L = sp.diags(1 / np.asarray(L.sum(1)).ravel()) @ L
    for _ in range(6):
        near = 0.5 * near + 0.5 * (L @ near)
    C = np.argsort(-(near + w0), 1)[:, :6]
    ok = np.take_along_axis(near, C, 1) > 1e-4
    w = np.take_along_axis(w0, C, 1)
    w /= w.sum(1, keepdims=True)
    start = w.copy()
    H = np.zeros((n, 6, 6))
    G = np.zeros((n, 6))
    X = np.c_[b.points, np.ones(n)]
    for m, y in seen.values():
        T = np.einsum("jab,nb->nja", m, X)[np.arange(n)[:, None], C]
        T = T - y[:, None]
        H += np.einsum("nia,nja->nij", T, T)
    np.ptp(b.points[:, 0])
    mid = np.exp(-((b.points[:, 0] / (0.02 * np.ptp(b.points[:, 1]))) ** 2)) * (
        w0[
            :,
            [
                b.at["pelvis"],
                b.at["thigh_l"],
                b.at["thigh_r"],
                b.at.get("thigh_twist_01_l", 0),
                b.at.get("thigh_twist_01_r", 0),
            ],
        ].sum(1)
        > 0.6
    )
    trunk = w0[
        :, [k for k, v in enumerate(b.names) if v.startswith(("spine", "pelvis"))]
    ].sum(1)
    keep = keep * (1 + 60 * np.maximum(mid, np.clip((trunk - 0.3) / 0.4, 0, 1) * 0.4))
    H += np.eye(6) * keep[:, None, None]
    G = keep[:, None] * start
    step = 1 / np.linalg.eigvalsh(H)[:, -1][:, None]
    z = w.copy()
    t = 1.0
    for it in range(400):
        v = simplex(np.where(ok, z - step * (np.einsum("nij,nj->ni", H, z) - G), -1e3))
        t1 = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = v + (t - 1) / t1 * (v - w)
        w, t = v, t1
    out = np.zeros_like(w0)
    np.put_along_axis(out, C, w, 1)
    change = np.abs(out - w0).sum(1) > 1e-3
    for _ in range(2):
        out[change] = 0.5 * out[change] + 0.5 * (L @ out)[change]
    drop = np.argsort(out, 1)[:, :-most]
    np.put_along_axis(out, drop, 0, 1)
    return out / out.sum(1, keepdims=True)


def shape(b, m, y, soft=0.05):
    """The wanted surface carried back to rest: what must be added before the bones move it."""
    t = np.tensordot(b.weights, m, 1)
    A = t[:, :, :3]
    r = y - (np.einsum("nab,nb->na", A, b.points) + t[:, :, 3])
    return np.linalg.solve(
        np.einsum("nba,nbc->nac", A, A) + np.eye(3) * soft,
        np.einsum("nba,nb->na", A, r)[..., None],
    )[..., 0]


# ---- numbers ----------------------------------------------------------------------------------------------
def cuts(x, tris, rest=None):
    """Pairs of triangles that go through each other, neighbours not counted. Returns the triangle numbers."""
    T = x[tris]
    c = T.mean(1)
    r = np.linalg.norm(T - c[:, None], axis=2).max(1)
    tree = cKDTree(c)
    mid = np.percentile(r, 70)
    P = [tree.query_pairs(2 * mid, output_type="ndarray")]
    big = np.flatnonzero(r > mid)
    near = tree.query_ball_point(c[big], r[big] + np.minimum(r[big], r.max()))
    size = [len(k) for k in near]
    P.append(
        np.c_[np.repeat(big, size), np.concatenate(near).astype(int)]
        if len(big)
        else np.zeros((0, 2), int)
    )
    P = np.concatenate(P)
    P = np.sort(P[P[:, 0] != P[:, 1]], 1)
    k = np.unique(P[:, 0] * len(c) + P[:, 1])
    P = np.c_[k // len(c), k % len(c)]
    P = P[np.linalg.norm(c[P[:, 0]] - c[P[:, 1]], axis=1) < r[P[:, 0]] + r[P[:, 1]]]
    P = P[~(tris[P[:, 0]][:, :, None] == tris[P[:, 1]][:, None]).any((1, 2))]
    lo, hi = T.min(1), T.max(1)
    P = P[(lo[P[:, 0]] <= hi[P[:, 1]]).all(1) & (lo[P[:, 1]] <= hi[P[:, 0]]).all(1)]
    if rest is not None:
        q = rest[tris].mean(1)
        P = P[
            np.linalg.norm(q[P[:, 0]] - q[P[:, 1]], axis=1) > 0.004
        ]  # what touches already at rest is no fault of the pose
    hit = np.zeros(len(P), bool)
    for a, d in ((0, 1), (1, 0)):
        A, B = T[P[:, a]], T[P[:, d]]
        e1, e2 = B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]
        for k in range(3):
            o, v = A[:, k], A[:, (k + 1) % 3] - A[:, k]
            h = np.cross(v, e2)
            det = (e1 * h).sum(1)
            det = np.where(np.abs(det) < 1e-18, 1e-18, det)
            s = o - B[:, 0]
            u = (s * h).sum(1) / det
            q = np.cross(s, e1)
            w = (v * q).sum(1) / det
            t = (e2 * q).sum(1) / det
            hit |= (u > 0) & (w > 0) & (u + w < 1) & (t > 0) & (t < 1)
    return P[hit]


def volume(x, tris, centre=None, sel=None):
    T = x[tris if sel is None else tris[sel]]
    T = T - (0 if centre is None else centre)
    return np.einsum("na,na->n", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6


# ---- correcting shapes and what drives them ---------------------------------------------------------------
def tail(b, name):
    j = b.at[name]
    k = [
        c
        for c in range(len(b.names))
        if b.parents[c] == j and "twist" not in b.names[c]
    ]
    return b.heads[k[0]] if len(k) else b.heads[j] * 1.8 - b.heads[b.parents[j]] * 0.8


# group -> studied poses, how the state is read: "line" = where the limb points, "turn" = rotation vector
GROUPS = {
    "elbow": (("elbow 70", "elbow 135"), "line", ("lowerarm",)),
    "knee": (("knee 65", "knee 125"), "line", ("calf",)),
    "hip": (("hip 60", "hip 112", "hip -28", "hip out"), "line", ("thigh",)),
    "shoulder": (
        ("arm side", "arm up", "arm forward", "arm back", "arm across"),
        "line",
        ("clavicle", "upperarm"),
    ),
    "wrist": (("wrist in", "wrist out", "palm turned"), "turn", ("hand",)),
    "foot": (("foot up", "foot down"), "line", ("foot",)),
    **{
        f: (("fingers half", "fingers full"), "line", (f + "_01", f + "_02"))
        for f in FINGERS + ("thumb",)
    },
    "jaw": (("jaw half", "jaw full"), "turn", ("jaw",)),
    "neck": (
        ("head bow", "head back", "head left", "head right"),
        "turn",
        ("neck_01", "head"),
    ),
    "trunk": (
        (
            "trunk bow",
            "trunk back",
            "trunk left",
            "trunk right",
            "trunk side left",
            "trunk side right",
        ),
        "turn",
        ("spine_01", "spine_02", "spine_03"),
    ),
}


def state(b, group, side, q):
    _, how, joints = GROUPS[group]
    r = np.eye(3)
    for n in joints:
        r = r @ q.get(n + side, np.eye(3))
    if how == "line":
        d = tail(b, joints[-1] + side) - b.head(joints[-1] + side)
        return r @ (d / np.linalg.norm(d))
    a = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = np.linalg.norm(a) / 2
    t = np.arctan2(s, (np.trace(r) - 1) / 2)
    return a / max(np.linalg.norm(a), 1e-12) * t


def mix(keys, now):
    """Share of every studied pose: exact at the studied ones, zero at rest, straight lines between."""
    K = np.vstack([np.zeros_like(now) if keys is None else keys[0][None], keys[1]])
    D = np.linalg.norm(K[:, None] - K[None], axis=2)
    c = np.linalg.solve(D + np.eye(len(K)) * 1e-9, np.eye(len(K)))
    v = np.clip(np.linalg.norm(K - now, axis=1) @ c, 0, 1)
    return (v / max(v.sum(), 1.0))[1:]


def shapes(b, seen, poses, least=4e-4):
    """name -> (vertex numbers, shifts) and group -> keys. Two-sided studies are parted at the middle."""
    out = {}
    keys = {}
    side = np.clip(0.5 + b.points[:, 0] / (0.024 * np.ptp(b.points[:, 1])), 0, 1)
    for g, (names, how, joints) in GROUPS.items():
        if g == "jaw":
            continue  # made with the face
        for s in ("_l", "_r") if joints[-1] + "_l" in b.at else ("",):
            K = np.array([state(b, g, s, poses[n]) for n in names])
            keys[g + s] = (state(b, g, s, {}), K)
            near = [b.at[n + s] for n in joints] + (
                [b.at[f"{g}_03{s}"]] if g in FINGERS + ("thumb",) else []
            )
            reach = None
            if g in FINGERS + ("thumb",):
                reach = np.clip(b.weights[:, near].sum(1) * 3, 0, 1)
            for n in names:
                m, y = seen[n]
                d = shape(b, m, y)
                d *= (
                    (1 if s == "" else (side if s == "_l" else 1 - side))[..., None]
                    if s
                    else 1
                )
                if reach is not None:
                    d *= reach[:, None]
                i = np.flatnonzero(np.linalg.norm(d, axis=1) > least)
                if len(i):
                    out[f"fix_{g}{s}_{n.split(' ', 1)[1].replace(' ', '_')}"] = (
                        i,
                        d[i],
                        g + s,
                        names.index(n),
                    )
    return out, keys


def shares(b, fixes, q):
    """The share of every correcting shape in a pose. A shape for two bends together follows the product of their shares."""
    S, keys = fixes
    val = {}
    for g, k in keys.items():
        s = g[-2:] if g[-2:] in ("_l", "_r") else ""
        val[g] = mix(k, state(b, g[: len(g) - len(s)], s, q))
    out = {n: val[g][k] for n, (_, _, g, k) in S.items() if g != "together"}
    for n, (_, _, g, k) in S.items():
        if g == "together":
            out[n] = min(1.0, out[k[0]] * out[k[1]] / k[2])
    return out


def move(b, q, fixes=None, faces=None, root=None):
    """The figure in a pose: weights, then correcting shapes under them. Returns the skin and every shape's share."""
    q = complete(b, q)
    x = b.points.copy()
    share = {}
    if faces:
        for i, d, k in faces:
            x[i] += d * k
    if fixes:
        share = shares(b, fixes, q)
        for n, (i, d, *_) in fixes[0].items():
            if share[n] > 1e-4:
                x[i] += d * share[n]
    return b.skin(b.matrices(q, root), points=x), share
