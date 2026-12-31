"""Jaw and eye joints, lids, brows and mouth for a head in the shared layout. The movements are the CC0 expression units of
the hm08 base (same vertex numbers), sized to this head; lids are made to meet and to stay outside the eyeball."""

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from capabilities.charbase.raster import triangles

from .picture import normals
from .skeleton import turn

# name -> parts of the base units; "l"/"r" keeps one half of the face
MIX = {
    "blinkLeft": {"eye-left-closure": 1},
    "blinkRight": {"eye-right-closure": 1},
    "eyeWideLeft": {"eye-left-opened-up": 1},
    "eyeWideRight": {"eye-right-opened-up": 1},
    "eyeSquintLeft": {"eye-left-slit": 1},
    "eyeSquintRight": {"eye-right-slit": 1},
    "browUp": {
        "eyebrows-left-up": 1,
        "eyebrows-right-up": 1,
        "eyebrows-left-inner-up": 0.4,
        "eyebrows-right-inner-up": 0.4,
    },
    "browDown": {"eyebrows-left-down": 1, "eyebrows-right-down": 1},
    "browDownLeft": {"eyebrows-left-down": 1},
    "browDownRight": {"eyebrows-right-down": 1},
    "browInnerUp": {"eyebrows-left-inner-up": 1, "eyebrows-right-inner-up": 1},
    "browOuterUpLeft": {"eyebrows-left-extern-up": 1},
    "browOuterUpRight": {"eyebrows-right-extern-up": 1},
    "aa": {"mouth-open": 0.75},
    "ih": {"mouth-open": 0.22, "mouth-retraction": 0.5},
    "ou": {"mouth-open": 0.22, "mouth-pursing": 0.85},
    "ee": {"mouth-open": 0.12, "mouth-retraction": 0.7, "mouth-corner-puller": 0.25},
    "oh": {"mouth-open": 0.48, "mouth-pursing": 0.5},
    "jawOpen": {"mouth-open": 1},
    "mouthPucker": {"mouth-pursing": 1},
    "mouthUpperUp": {"mouth-elevation": 1},
    "mouthPress": {"mouth-compression": 1},
    "mouthSmileLeft": {"mouth-corner-puller": 1, "half": "l"},
    "mouthSmileRight": {"mouth-corner-puller": 1, "half": "r"},
    "mouthFrownLeft": {"mouth-depression": 1, "half": "l"},
    "mouthFrownRight": {"mouth-depression": 1, "half": "r"},
    "noseSneer": {"nose-left-elevation": 1, "nose-right-elevation": 1},
}
JAW = "mouth-open"


class Face:
    def __init__(self, figure, units):
        """units: base head and name -> (vertex numbers, shifts) in the base's own measure."""
        self.base, self.units = units
        self.x, ids, piece, self.names = (
            figure.points,
            figure.base_ids,
            figure.piece,
            figure.pieces,
        )
        self.piece = piece
        self.where = np.full(len(self.base), -1)
        ok = ids >= 0
        self.where[ids[ok]] = np.flatnonzero(ok)
        self.eyes = figure.eyes
        self.radius = [
            np.linalg.norm(self.x[self.of(f"eye_{s}")] - c, axis=1).mean()
            for s, c in zip("lr", self.eyes)
        ]
        self.tris = triangles(figure.faces)
        self.lining = self.mouth_lining()
        self.hinge = self.jaw()
        self.lids = [self.pairs("left"), self.pairs("right")]
        self.lips = self.lip_line()

    def of(self, name):
        return self.piece == self.names.index(name)

    def unit(self, name):
        """One base unit on this head: (rows of this mesh, shift). Its size follows this head's own measures around it."""
        i, d = self.units[name]
        m = self.where[i] >= 0
        i, d = i[m], d[m]
        r = self.where[i]
        skin = i < 13380
        a, b = self.base[i[skin]], self.x[r[skin]]
        w = np.linalg.norm(d[skin], axis=1)
        w = w / w.sum()
        ca, cb = w @ a, w @ b
        k = np.sqrt(
            (w[:, None] * (b - cb) ** 2).sum(0)
            / np.maximum((w[:, None] * (a - ca) ** 2).sum(0), 1e-9)
        )
        return r, d * k

    def pairs(self, side):
        """Rim points of upper and lower lid that lie on each other when the base shuts its eye."""
        i, d = self.units[f"eye-{side}-closure"]
        m = i < 13380
        i, d = i[m], d[m]
        down = d[:, 1] < -0.03
        other = np.setdiff1d(
            np.flatnonzero(
                np.linalg.norm(self.base[:13380] - self.base[i].mean(0), axis=1) < 0.35
            ),
            i[down],
        )
        low = np.zeros((len(self.base), 3))
        low[i] = d
        t = cKDTree(self.base[other] + low[other])
        D, k = t.query(self.base[i[down]] + d[down])
        g = np.linalg.norm(self.base[i[down]] - self.base[other[k]], axis=1)
        ok = (D < 0.022) & (g > 0.05) & (g > 2.5 * D)
        return i[down][ok], other[k][ok]

    def mouth_lining(self):
        """Skin points inside the mouth: on the base, the one connected surface that looks at the middle of teeth and tongue."""
        i = np.unique(
            np.concatenate([np.arange(13380, 13606), np.arange(14992, 15128)])
        )
        low, high = self.base[i].min(0), self.base[i].max(0)
        edge = 0.35 * (high - low)
        x, back = self.base[:13380], np.full(len(self.x), -1)
        back[self.where[:13380]] = np.arange(13380)
        tris = back[self.tris[(self.piece[self.tris] == 0).all(1)]]
        inside = (x > low - edge).all(1) & (x < high + edge).all(1)
        inside &= (normals(x, tris) * ((low + high) / 2 - x)).sum(1) > 0
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        e = e[inside[e].all(1)]
        near = sparse.coo_matrix((np.ones(len(e)), e.T), (len(x), len(x)))
        label = connected_components(near, False)[1]
        return self.where[
            np.flatnonzero(inside & (label == np.bincount(label).argmax()))
        ]

    def lip_line(self):
        """Points of the lower lip and those of the upper lip they rest on, found on the base, as rows of this mesh."""
        x, back = self.base[:13380], np.full(len(self.x), -1)
        back[self.where[:13380]] = np.arange(13380)
        tris = back[self.tris[(self.piece[self.tris] == 0).all(1)]]
        out, jaw = normals(x, tris), self.hinge[1][self.where[:13380]]
        near = (np.abs(x - self.base[13380:13606].mean(0)) < [0.4, 0.35, 0.5]).all(1)
        low, high = (
            np.flatnonzero(near & (jaw > 0.45)),
            np.flatnonzero(near & (jaw < 0.45)),
        )
        D, j = cKDTree(x[high]).query(x[low])
        high = high[j]
        touch = (D < 0.06) & ((out[low] * out[high]).sum(1) < -0.3)
        return self.where[low[touch]], self.where[high[touch]]

    def spread(self, d):
        """A mouth movement without the jaw: it runs out softly over the cheek, and lips that touch stay together."""
        low, high = self.lips
        line = (self.x[low] + self.x[high]) / 2
        wide = np.ptp(line[:, 0])
        outer = self.piece == 0
        outer[self.lining] = False
        i = np.flatnonzero(
            outer & (np.linalg.norm(self.x - line.mean(0), axis=1) < 2.5 * wide)
        )
        row = np.full(len(self.x), -1)
        row[i] = np.arange(len(i))
        t = row[self.tris]
        t = t[(t >= 0).all(1)]
        p = self.x[i]
        area = (
            np.linalg.norm(
                np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1
            )
            / 2
        )
        A = np.full(len(i), 1e-12)
        K = sparse.csr_matrix((len(i), len(i)))
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            A += np.bincount(t[:, a], area / 3, len(i))
            u, v = p[t[:, a]] - p[t[:, c]], p[t[:, b]] - p[t[:, c]]
            w = np.maximum((u * v).sum(1) / np.maximum(4 * area, 1e-12), 0)
            e = sparse.coo_matrix((w, (t[:, a], t[:, b])), K.shape).tocsr()
            K = K + e + e.T
        K = sparse.diags(np.asarray(K.sum(1)).ravel()) - K
        soft = splu((sparse.diags(A) + (0.09 * wide) ** 2 * K).tocsc()).solve(
            A[:, None] * d[i]
        )
        size = [np.linalg.norm(v, axis=1).max() for v in (d[i], soft)]
        d = d.copy()
        d[i] = soft * min(1.4, size[0] / max(size[1], 1e-12))
        # the line where the lips meet moves as one, and what lies beside it follows it less and less
        mean = (d[low] + d[high]) / 2
        far = cKDTree(line).query(self.x)[0] / wide
        inner = np.zeros(len(far), bool)
        inner[self.lining] = True
        rows = np.flatnonzero((self.piece == 0) & (inner | (far < 0.3)))
        aside = (self.x[rows, None, 0] - line[None, :, 0]) / (0.06 * wide)
        w = np.exp(-(np.minimum(np.abs(aside), 20) ** 2) / 2)
        one = (w @ mean) / np.maximum(w.sum(1, keepdims=True), 1e-9)
        share = np.exp(-((np.maximum(far[rows] - 0.05, 0) / 0.09) ** 2))
        share[inner[rows]] = 1
        d[rows] += share[:, None] * (one - d[rows])
        return d

    def behind(self, moved, gap=0.0009, rounds=8, closed=False, least=0):
        """The lining stays under the skin of cheeks and lips when the mouth moves. Where closed lips touch, it moves with them."""
        x = moved.copy()
        skin = np.flatnonzero(self.piece == 0)
        outer = np.setdiff1d(skin, self.lining)
        gap = gap * np.ptp(self.x[skin, 1])
        far = 8 * gap

        free = np.ones(len(self.lining), bool)
        if closed:
            line = self.x[np.concatenate(self.lips)]
            free = cKDTree(line).query(self.x[self.lining])[0] > 0.12 * np.ptp(
                line[:, 0]
            )

        def depth(points, out, k=4):
            D, j = cKDTree(points[outer]).query(points[self.lining], k=k)
            j = outer[j]
            w = 1 / (D + 1e-4)
            w /= w.sum(1, keepdims=True)
            v = ((points[j] - points[self.lining][:, None]) * out[j]).sum(2)
            return D[:, 0], (v * w).sum(1), (out[j] * w[..., None]).sum(1)

        rest = np.clip(depth(self.x, normals(self.x, self.tris))[1], least * gap, gap)
        for _ in range(rounds):
            D, d, way = depth(x, normals(x, self.tris))
            short = np.where((D < far) & free, rest - d, 0)
            if short.max() < 1e-5:
                break
            x[self.lining] -= np.maximum(short, 0)[:, None] * way
        return x

    def opened(self, moved, share):
        """The lining of the open mouth: its roof stays with the upper teeth, its floor goes with the lower ones, and from
        there it runs evenly to the lips. No fold of it may hang in front of a row of teeth."""
        hinge, _, ang = self.hinge
        lin = self.lining
        row = np.full(len(self.x), -1)
        t = self.tris[np.isin(self.tris, lin).any(1)]
        own = np.r_[lin, np.setdiff1d(t, lin)]
        n, row[own] = len(lin), np.arange(len(own))
        t = row[t]
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        e = np.concatenate([e, e[:, ::-1]])
        near = sparse.csr_matrix((np.ones(len(e)), e.T), (len(own),) * 2)
        near.data[:] = 1
        flat = sparse.identity(len(own)) - sparse.diags(1 / near.sum(1).A1) @ near

        def height(x):
            return np.arctan2(x[:, 1] - hinge[1], x[:, 2] - hinge[2])

        up, low = self.x[self.of("teeth_up")], self.x[self.of("teeth_low")]
        rim = cKDTree(self.x[own[n:]]).query(self.x[lin])[0] / np.ptp(low[:, 0])
        deep = np.clip(rim / 0.25, 0, 1)
        # which jaw a place of the lining belongs to: its lip says it in front, its height above or below the teeth inside
        h = height(self.x[lin])
        roof, floor = h > np.median(height(up)), h < np.median(height(low))
        hold = np.r_[(roof | floor) * deep, np.full(len(own) - n, 1e3)]
        side = np.r_[floor.astype(float), self.hinge[1][own[n:]] > 0.45]
        even = sparse.diags(near.sum(1).A1) - near
        down = splu((even + sparse.diags(hold + 1e-9)).tocsc()).solve(hold * side)[:n]
        a = np.radians(ang) * share
        R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        v = self.x[lin] - hinge
        goal = (v @ R.T - v) * down[:, None]
        weight = np.r_[0.3 * deep**2, np.full(len(own) - n, 1e4)]
        want = np.vstack([goal, moved[own[n:]]])
        A = (flat.T @ flat + sparse.diags(weight + 1e-9)).tocsc()
        return splu(A).solve(weight[:, None] * want)[:n]

    def blink(self, e):
        side = ("left", "right")[e]
        r, d = self.unit(f"eye-{side}-closure")
        m = self.piece[r] == 0
        r, d = r[m], d[m]
        full = np.zeros_like(self.x)
        full[r] = d
        u, l = self.where[self.lids[e][0]], self.where[self.lids[e][1]]
        _c, _R = self.eyes[e], self.radius[e]
        if len(u):
            # straight down to the edge of the lower lid: its points may lie further to one side
            low, top = self.x[l] + full[l], self.x[u] + full[u]
            low = low[np.argsort(low[:, 0])]
            step = np.linspace(low[0, 0], low[-1, 0], 9)
            near = np.abs(low[:, 0] - step[:, None]) < (step[1] - step[0]) * 0.75
            edge = np.where(near, low[:, 1], np.nan)
            here = near.any(1)
            goal = np.interp(top[:, 0], step[here], np.nanmean(edge[here], 1))
            miss = goal - 0.02 * _R - top[:, 1]
            k = np.clip(1 + miss / np.minimum(full[u][:, 1], -1e-5), 0.5, 4)
            # neighbours of a rim point take its length, so the lid stays one smooth sheet
            down = np.flatnonzero(d[:, 1] < 0)
            D, j = cKDTree(self.x[u][:, :1]).query(
                self.x[r[down]][:, :1], k=min(4, len(u))
            )
            D = D.reshape(len(down), -1)
            j = j.reshape(len(down), -1)
            w = 1 / (D + 5e-4)
            full[r[down]] *= ((k[j] * w).sum(1) / w.sum(1))[:, None]
        return r, self.outside(e, r, full[r])

    def outside(self, e, r, d, gap=1.035):
        """Skin in front of the eyeball slides over it."""
        c, R = self.eyes[e], self.radius[e]
        y = self.x[r] + d
        v = y - c
        l = np.linalg.norm(v, axis=1)
        front = (v[:, 2] > 0) & (np.linalg.norm(self.x[r] - c, axis=1) > R * 0.97)
        bad = front & (l < R * gap)
        d = d.copy()
        d[bad] += v[bad] * (R * gap / l[bad] - 1)[:, None]
        return d

    def shapes(self):
        """name -> (rows, shift)"""
        S = {}
        for name, mix in MIX.items():
            full = np.zeros_like(self.x)
            if name.startswith("blink"):
                r, d = self.blink(int("Right" in name))
                full[r] += d
            else:
                for u, k in mix.items():
                    if u == "half":
                        continue
                    r, d = self.unit(u)
                    full[r] += d * k
                if any(u.startswith("mouth") for u in mix) and JAW not in mix:
                    full = self.spread(full)
                if "half" in mix:
                    w = (
                        np.ptp(
                            self.x[self.where[self.units["mouth-corner-puller"][0]], 0]
                        )
                        * 0.12
                    )
                    g = np.clip(
                        0.5 + self.x[:, 0] / w * (0.5 if mix["half"] == "l" else -0.5),
                        0,
                        1,
                    )
                    full *= g[:, None]
                if name.startswith("eye"):
                    e = int("Right" in name)
                    r = np.flatnonzero(np.abs(full).max(1) > 1e-6)
                    r = r[self.piece[r] == 0]
                    keep = full[r]
                    full[:] = 0
                    full[r] = self.outside(e, r, keep)
            k = mix.get("mouth-open", 0)
            if k:  # what stands on the lower jaw moves as one piece, as it does with the bone
                hinge, W, ang = self.hinge
                on = self.of("teeth_low") | self.of("tongue")
                v = self.x[on] - hinge
                a = np.radians(ang) * k
                R = np.array(
                    [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]
                )
                full[on] = v @ R.T - v
            full[self.of("teeth_up")] = 0
            if k:
                full[self.lining] = self.opened(full, k)
                full = self.behind(self.x + full, rounds=16, least=1) - self.x
            elif any(u.startswith("mouth") for u in mix):
                full[self.lining] = (
                    self.behind(self.x + full, closed=JAW not in mix) - self.x
                )[self.lining]
            full[self.of("eye_l") | self.of("eye_r")] = 0
            r = np.flatnonzero(np.linalg.norm(full, axis=1) > 5e-5)
            S[name] = (r, full[r])
        return S

    def jaw(self):
        """Hinge of the jaw and how much every point hangs on it, read from the base's open mouth. The lower teeth turn as one."""
        r, d = self.unit(JAW)
        t = self.of("teeth_low")[r]
        x, y = self.x[r[t]], self.x[r[t]] + d[t]
        a, b = x[:, 1:] - x[:, 1:].mean(0), y[:, 1:] - y[:, 1:].mean(0)
        ang = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        shift = y[:, 1:].mean(0) - R @ x[:, 1:].mean(0)
        h = np.linalg.solve(np.eye(2) - R, shift)
        self.x[self.piece == 0]
        hinge = np.array([0, h[0], h[1]])
        v = self.x[r][:, 1:] - h
        rigid = v @ R.T - v
        w = np.clip(
            (d[:, 1:] * rigid).sum(1) / np.maximum((rigid**2).sum(1), 1e-9), 0, 1
        )
        W = np.zeros(len(self.x))
        W[r] = w
        W[self.of("teeth_low") | self.of("tongue")] = 1
        W[self.of("teeth_up") | self.of("eye_l") | self.of("eye_r")] = 0
        return hinge, W, np.degrees(ang)


def join(b, F):
    """Joints jaw, eye_l, eye_r on the head of body b (points and weights of all pieces)."""
    hinge, W, ang = F.hinge
    head = b.at["head"]
    for name, place, w in (
        ("jaw", hinge, W),
        ("eye_l", F.eyes[0], F.of("eye_l").astype(float)),
        ("eye_r", F.eyes[1], F.of("eye_r").astype(float)),
    ):
        take = b.weights[:, head] * w if name == "jaw" else w * b.weights.sum(1)
        if name == "jaw":
            b.weights[:, head] -= take
        else:
            b.weights[w > 0] = 0
        b.weights = np.c_[b.weights, take]
        b.at[name] = len(b.names)
        b.names.append(name)
        b.heads = np.vstack([b.heads, place])
        b.parents = np.append(b.parents, head)
        b.order.append(len(b.names) - 1)
    return ang


def mouth_fix(b, F, shapes, steps=(0.5, 1.0)):
    """The jaw joint alone gives a stiff mouth; these shapes make it the very mouth of jawOpen, at half and at full turn."""
    ang = F.hinge[2]
    r, d = shapes["jawOpen"]
    out = {}
    keys = []
    for i, k in enumerate(steps):
        m = b.matrices({"jaw": turn([1, 0, 0], ang * k)})
        want = b.points.copy()
        want[r] += d * k
        T = np.tensordot(b.weights, m, 1)
        e = want - np.einsum("nab,nb->na", T[:, :, :3], b.points) - T[:, :, 3]
        v = np.einsum("nba,nb->na", T[:, :, :3], e)
        v[(F.piece > 0) & ~F.of("tongue")] = 0
        i_ = np.flatnonzero(np.linalg.norm(v, axis=1) > 2e-4)
        out[f"fix_jaw_{int(k * 100)}"] = (i_, v[i_], "jaw", i)
        keys.append([np.radians(ang * k), 0, 0])
    return out, (np.zeros(3), np.array(keys))
