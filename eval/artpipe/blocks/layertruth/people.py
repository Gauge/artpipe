"""Clothed adult figures in pieces. The CC0 base body only gives the form that cloth is laid over; nothing below the
innermost clothes is ever made. Skin parts are head, neck and hands. Macro `age` is .5 (25 years) or more, always.

Each limb piece is cut from the T rest beyond both joints, closed with a round end and moved stiffly by its own bone, so
neighbours overlap by a full round about the joint.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import kit as k
from kit import M, at, rot
from scenes import bend, swing, turn

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/capabilities")]
from charbase import base as cb, body as cbody  # noqa: E402

V = Vector
BASE = None


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


@k.cached
def skin(colour="#c98f6f", lips="#a5524a"):
    g = k.G("skin")
    c = k.lin(colour)
    v = g.vec((1, 1, 1), False)
    n = g.noise(v, 9, 5)
    col = g.mix(k.mul(c, .85), k.mul(c, 1.1), n)
    red = g.node("Attribute", 2, {"attribute_name": "red"})
    col = g.mix(col, k.lin(lips), red)
    return g.out(col, .5, g.bump(g.noise(v, 220, 3), .12, .001), spec=.35, Subsurface_Weight=.12, Subsurface_Radius=(.9, .35, .2), Subsurface_Scale=.012)


class Figure:
    def __init__(self, name, T, macro, height, pose=None, head=(0, 0), skin_="#c98f6f", say=""):
        """pose: directions of the bones in the figure's own space, x = its left, y = up, z = its front."""
        global BASE
        if macro.get("age", .5) < .5:
            raise ValueError("figures are adults: age .5 or more")
        if BASE is None:
            BASE = cb.load(str(cb.archive()))
        self.name, self.T, self.say = name, T, say
        self.B = B = cbody.Body(BASE, macro, {}, height)
        self.H = height
        self.J = {n: B.heads[i].copy() for n, i in B.index.items()}
        self.E = {n: B.tails[i].copy() for n, i in B.index.items()}
        self.skin = skin(skin_)
        self.pose = pose or {}
        self.R, self.P = {}, {}
        for n in ("pelvis", "neck_01"):
            self.R[n], self.P[n] = np.eye(3), self.J[n]
        self.R["trunk"], self.P["trunk"] = np.eye(3), self.J["pelvis"]
        y, x = (math.radians(a) for a in head)
        Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
        self.R["head"], self.P["head"] = Ry @ Rx, self.J["head"]
        for s in "lr":
            for a, b, c in (("upperarm", "lowerarm", "hand"), ("thigh", "calf", "foot")):
                p = self.J[f"{a}_{s}"]
                for q, nxt in ((a, b), (b, c)):
                    d = self.J[f"{nxt}_{s}"] - self.J[f"{q}_{s}"]
                    R = cb.rotation_between(d, unit(self.pose.get(f"{q}_{s}", d)))
                    tw = self.pose.get(f"twist_{q}_{s}")
                    if tw:
                        u = R @ unit(d)
                        K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
                        t = math.radians(tw)
                        R = (np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K) @ R
                    self.R[f"{q}_{s}"], self.P[f"{q}_{s}"] = R, p
                    p = p + R @ d
                e = f"{c}_{s}"
                self.P[e] = p
                self.R[e] = self.R[f"{b}_{s}"] if c == "hand" else np.eye(3)
                if e in self.pose:
                    d = np.array([1 if s == "l" else -1, 0, 0]) if c == "hand" else np.array([0, 0, 1.0])
                    self.R[e] = cb.rotation_between(self.R[e] @ d, unit(self.pose[e])) @ self.R[e]
        low = min(self.P["foot_l"][1], self.P["foot_r"][1]) - self.J["foot_l"][1]
        self.lift = -low
        hands = {}
        for s, sg in (("l", 1), ("r", -1)):
            c = self.pose.get(f"curl_{s}", 28)
            for f in ("index", "middle", "ring", "pinky"):
                for j in ("01", "02", "03"):
                    a = math.radians(-sg * c * (1 if j != "01" else .7))
                    hands[B.index[f"{f}_{j}_{s}"]] = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            a = math.radians(sg * -18)
            hands[B.index[f"thumb_01_{s}"]] = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        self.verts = B.posed(hands)[0]

    # -- space -------------------------------------------------------------------------------------
    def put(self, p, bone):
        """Rest points to the world by one bone."""
        p = np.asarray(p, float).reshape(-1, 3)
        q = (p - (self.J[bone] if bone != "trunk" else self.J["pelvis"])) @ self.R[bone].T + self.P[bone] + [0, self.lift, 0]
        q = np.c_[q[:, 0], -q[:, 2], q[:, 1]]
        t = np.array(self.T)
        return q @ t[:3, :3].T + t[:3, 3]

    def place(self, bone):
        return self.put(self.J[bone], bone)[0]

    def way(self, d):
        d = np.asarray(d, float)
        return np.array(self.T)[:3, :3] @ np.array([d[0], -d[2], d[1]])

    def bone_way(self, bone, d):
        return self.way(self.R[bone] @ np.asarray(d, float))

    # -- cloth and skin ---------------------------------------------------------------------------
    def shell(self, name, bone, planes, mat, off=.008, group="helper-tights", folds=0.0, across=(1, 0, 0), smooth=4, dome=(.6, .6), thick=0.0, subd=1,
              loose=None, keep=None):
        """Piece of the figure's surface between planes [(point, outward normal, close with a round end)]."""
        B = self.B
        f = B.base.faces[group][:, :, 0]
        ids, inv = np.unique(f, return_inverse=True)
        v = self.verts[ids]
        f = inv.reshape(f.shape)
        if keep is not None:
            ok = keep(v)
            f = f[ok[f].all(1)]
            used, inv = np.unique(f, return_inverse=True)
            v, f = v[used], inv.reshape(f.shape)
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in v]
        for q in f:
            try:
                bm.faces.new([vs[i] for i in q])
            except ValueError:
                pass
        for p, n, close in planes:
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=V(p), plane_no=V(n), clear_outer=True)
        # keep the largest connected piece
        bm.verts.ensure_lookup_table()
        left, best = set(bm.verts), []
        while left:
            st, comp = [left.pop()], []
            while st:
                q = st.pop()
                comp.append(q)
                for e in q.link_edges:
                    o = e.other_vert(q)
                    if o in left:
                        left.discard(o)
                        st.append(o)
            if len(comp) > len(best):
                best = comp
        best = set(best)
        bmesh.ops.delete(bm, geom=[q for q in bm.verts if q not in best], context="VERTS")
        for _ in range(smooth):
            bmesh.ops.smooth_vert(bm, verts=[q for q in bm.verts if not q.is_boundary], factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bm.normal_update()
        nn = {q: q.normal.copy() for q in bm.verts}
        c = np.mean([q.co for q in bm.verts], axis=0)
        flip = np.mean([nn[q].dot(q.co - V(c)) for q in bm.verts]) < 0
        ax = unit(across)
        for q in bm.verts:
            o = off if loose is None else off + float(loose(np.array(q.co)))
            if folds:
                t = float(np.dot(q.co, ax))
                w = np.dot(q.co, np.cross(ax, [.3, .5, .8]))
                o += folds * (math.sin(t * 95 + 7 * math.sin(w * 31) + 3 * w * 40) * .5 + .5 * math.sin(t * 47 + w * 60)) * .5
            q.co += nn[q] * (-o if flip else o)
        for i, (p, n, close) in enumerate(planes):
            if not close:
                continue
            n_ = V(n).normalized()
            loop = [e for e in bm.edges if e.is_boundary and all(abs((q.co - V(p)).dot(n_)) < .035 for q in e.verts)]
            if len(loop) < 3:
                continue
            m = sum((q.co for e in loop for q in e.verts), V()) / (2 * len(loop))
            r = np.mean([(q.co - m - n_ * (q.co - m).dot(n_)).length for e in loop for q in e.verts])
            ring = loop
            start = None
            for a in (18, 38, 58, 76):
                ex = bmesh.ops.extrude_edge_only(bm, edges=ring)["geom"]
                nv = [g for g in ex if isinstance(g, bmesh.types.BMVert)]
                if start is None:
                    start = {}
                a0 = {18: 0, 38: 18, 58: 38, 76: 58}[a]
                k0, k1 = math.cos(math.radians(a0)), math.cos(math.radians(a))
                h0, h1 = math.sin(math.radians(a0)), math.sin(math.radians(a))
                for q in nv:
                    along = (q.co - m).dot(n_)
                    flat = q.co - m - n_ * along
                    q.co = m + flat * (k1 / k0) + n_ * (along * (k1 / k0) + (h1 - h0) * r * close)
                ring = [g for g in ex if isinstance(g, bmesh.types.BMEdge) and g.is_boundary and all(q in nv for q in g.verts)]
            bmesh.ops.contextual_create(bm, geom=ring)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bmesh.ops.triangulate(bm, faces=[q for q in bm.faces if len(q.verts) > 4])
        bm.verts.index_update()
        pts = np.array([q.co for q in bm.verts])
        fs = [[q.index for q in g.verts] for g in bm.faces]
        bm.free()
        # own coordinates: along the limb, round it, out
        t = pts @ ax
        u = unit(np.cross(ax, [.21, .3, .93]))
        w = np.cross(ax, u)
        mid = pts.mean(0)
        a = np.arctan2((pts - mid) @ w, (pts - mid) @ u)
        r = np.hypot((pts - mid) @ w, (pts - mid) @ u)
        co = np.c_[a * r.mean(), t, r]
        mm = M()
        mm.add(self.put(pts, bone), [np.array([q for q in fs if len(q) == 3]).reshape(-1, 3), np.array([q for q in fs if len(q) == 4]).reshape(-1, 4)], co, mat)
        o = mm.obj(name, smooth=180, subd=subd)
        if thick:
            s = o.modifiers.new("s", "SOLIDIFY")
            s.thickness, s.offset = thick, 1
            o.modifiers.move(1, 0)
        self.last = pts
        return o

    def ring_at(self, y, pad=.012, n=72, arms=False):
        """Cross section of the trunk at height y as n points round it (rest), from its left (+x) towards its front."""
        f = self.B.base.faces["helper-tights"][:, :, 0]
        v = self.verts
        e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]], f[:, [3, 0]]]
        a, b = v[e[:, 0]], v[e[:, 1]]
        s = (a[:, 1] - y) * (b[:, 1] - y) < 0
        t = ((y - a[s, 1]) / (b[s, 1] - a[s, 1]))[:, None]
        p = a[s] + (b[s] - a[s]) * t
        lim = abs(self.J["upperarm_l"][0]) + .03
        p = p[np.abs(p[:, 0]) < lim]
        c = np.array([0, y, (p[:, 2].max() + p[:, 2].min()) / 2])
        d = np.arctan2(p[:, 2] - c[2], p[:, 0])
        rad = np.hypot(p[:, 2] - c[2], p[:, 0])
        th = np.arange(n) * 2 * np.pi / n
        out = np.array([rad[np.abs((d - q + np.pi) % (2 * np.pi) - np.pi) < .2].max(initial=0) for q in th])
        out = np.where(out == 0, np.median(rad), out)
        out = np.convolve(np.r_[out[-4:], out, out[:4]], np.ones(9) / 9, "valid") + pad
        return c, th, out

    def band(self, name, y, h, thick, mat, pad=.014, tilt=0.0, buckle=None):
        c, th, r = self.ring_at(y, pad)
        mm = M()
        rows = []
        for dz, dr in ((-h / 2, 0), (-h / 2, thick), (h / 2, thick), (h / 2, 0), (-h / 2, 0)):
            rows.append(np.c_[(r + dr) * np.cos(th), y + dz + tilt * np.cos(th) * 0, c[2] + (r + dr) * np.sin(th)])
        v = np.concatenate(rows)
        n = len(th)
        i = np.arange(4)[:, None] * n
        j = np.arange(n)[None]
        q = np.stack([i + j, i + (j + 1) % n, i + n + (j + 1) % n, i + n + j], -1).reshape(-1, 4)
        co = np.c_[np.tile(th * r.mean(), 5), v[:, 1], np.tile(r, 5)]
        mm.add(self.put(v, "trunk"), [q], co, mat)
        if buckle:
            f = r[n // 4] + c[2] + thick
            for dx, dy, w_, h_ in ((-.026, 0, .008, h * 1.25), (.026, 0, .008, h * 1.25), (0, h * .58, .06, .008), (0, -h * .58, .06, .008), (.005, 0, .035, .006)):
                b = np.array([[sx * w_ / 2 + dx, y + dy + sy * h_ / 2, f + sz * .004] for sz in (0, 2) for sy in (-1, 1) for sx in (-1, 1)])
                mm.add(self.put(b, "trunk"), [[[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]], b, buckle)
        return mm.obj(name, .0015, 40)

    def panel(self, name, y0, y1, a0, a1, flare, mat, pad=.02, folds=7, amp=.018, wind=0.0, nu=60, nv=44, drape=False):
        """Free hanging cloth from y0 down to y1 between two angles about the trunk (90 = front). `drape`: it rests on whatever stands out above."""
        c, th, r = self.ring_at(y0, pad)
        c2, _, r2 = self.ring_at(self.J["pelvis"][1] - .02, pad + .008)
        a = np.radians(np.linspace(a0, a1, nu))
        t = np.linspace(0, 1, nv)
        rr = np.interp(a % (2 * np.pi), np.r_[th, 2 * np.pi], np.r_[r, r[0]])
        r3 = np.interp(a % (2 * np.pi), np.r_[th, 2 * np.pi], np.r_[r2, r2[0]])
        hip = np.clip((y0 - (self.J["pelvis"][1] - .02)) / max(.05, y0 - y1), .05, 1)
        rows, rest = [], 0
        for q in t:
            if drape:
                k_, tk, rk = self.ring_at(y0 + (y1 - y0) * q, pad)
                rest = np.maximum(rest, np.interp(a % (2 * np.pi), np.r_[tk, 2 * np.pi], np.r_[rk, rk[0]]) + (k_[2] - c[2]) * np.sin(a))
                rr = r3 = rest
            s = min(1, q / hip)
            s = s * s * (3 - 2 * s)
            R = rr + (np.maximum(r3, rr) - rr) * s + flare * max(0, q - hip * .4) + amp * q * np.sin(a * folds + 1.3 * np.sin(q * 3 + a * 2)) + .003 * np.sin(q * 25 + a * 9) * q
            rows.append(np.c_[R * np.cos(a) + wind * q ** 2, np.full(nu, y0 + (y1 - y0) * q) + .008 * np.sin(a * folds) * q, c[2] + R * np.sin(a)])
        v = np.concatenate(rows)
        i = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]).ravel()
        mm = M()
        mm.add(self.put(v, "trunk"), [np.stack([i, i + 1, i + nu + 1, i + nu], -1)], np.c_[np.tile(a * .2, nv), v[:, 1], np.zeros(len(v))], mat)
        m = nu // 2
        line = [self.put(v[int(q * (nv - 1)) * nu + m], "trunk")[0] for q in np.linspace(0, 1, 6)]
        return mm.obj(name, solid=.006, smooth=180), line

    def face_points(self):
        b = self.B.base
        return {n: self.verts[b.cubes[c]].mean(0) for n, c in (("mouth", "joint-mouth"), ("eye_l", "joint-l-eye"), ("eye_r", "joint-r-eye"), ("jaw", "joint-jaw"))}

    def chin(self, up, close):
        """Plane under the chin and up to the nape, facing the head."""
        jaw = self.face_points()["jaw"]
        nape = self.J["neck_01"] * [0, 1, 1] + [0, .055, -.03]
        d = np.array([0, jaw[1] - .012, jaw[2]]) - nape
        n = unit([0, d[2], -d[1]])
        n = n if n[1] > 0 else -n
        return nape + n * up, n, close

    def head_piece(self, lips=True):
        g = self.B.base.faces["body"][:, :, 0]
        jaw = self.face_points()["jaw"]
        nape, n, _ = self.chin(0, 0)
        o = self.shell(self.name + "_head", "head", [(nape, -n, .25)], self.skin, 0.0, "body", smooth=0, across=(0, 1, 0), subd=1)
        pts = self.last
        # red of the lips and a little on cheeks and nose, by place
        ey = (self.face_points()["eye_l"] + self.face_points()["eye_r"]) / 2
        f = pts[(np.abs(pts[:, 0]) < .012)]
        prof = lambda y: f[np.abs(f[:, 1] - y) < .006][:, 2].max(initial=0)
        chin = jaw[1] - .004
        my = chin + (ey[1] - chin) * .335
        red = np.exp(-((np.abs(pts[:, 0]) / .021) ** 4 + ((pts[:, 1] - my) / (.0068 - .0022 * np.clip(np.abs(pts[:, 0]) / .02, 0, 1))) ** 4)) * (pts[:, 2] > prof(my) - .02) * .85
        ck = np.exp(-(((np.abs(pts[:, 0]) - .035) / .018) ** 2 + ((pts[:, 1] - (ey[1] - .035)) / .016) ** 2)) * (pts[:, 2] > .05) * .22
        at_ = o.data.attributes.new("red", "FLOAT", "POINT")
        at_.data.foreach_set("value", np.maximum(red, ck).astype(np.float32))
        return o

    def eyes(self, iris="#4f3a26", hair="#3a261a"):
        """Eyes, lashes and brows as one piece."""
        mm = M()
        p = self.face_points()
        for s in ("l", "r"):
            f = self.B.base.faces[f"helper-{s}-eye"][:, :, 0]
            ids, inv = np.unique(f, return_inverse=True)
            v = self.verts[ids]
            c = (v.max(0) + v.min(0)) / 2
            r = np.ptp(v[:, 0]) / 2
            c[2] = v[:, 2].max() - r
            mm.add(self.put(v, "head"), [inv.reshape(f.shape)], v, k.ceramic("#ece6de", .12))
            look = unit([0, -.02, 1])
            for rad, out, m in ((.48, .93, k.ceramic(iris, .1)), (.22, 1.0, k.paint("#0b0908", 0, rough=.05, dirt=0))):
                a = np.arange(20) * 2 * np.pi / 20
                q = c + r * (out * look + rad * np.c_[np.cos(a), np.sin(a), 0 * a])
                mm.add(self.put(np.r_[q, [c + r * (out + .06) * look]], "head"), [np.stack([np.arange(20), (np.arange(20) + 1) % 20, np.full(20, 20)], -1)], np.zeros((21, 3)), m)
            sg = 1 if s == "l" else -1
            body = self.B.base.faces["body"][:, :, 0]
            head = self.verts[np.unique(body)]
            head = head[head[:, 1] > p["mouth"][1]]
            hm = k.cloth(hair, 900, .8)
            for t in np.linspace(0, 1, 34):
                x = c[0] + sg * (-.017 + .042 * t)
                y = c[1] + .021 + .006 * math.sin(t * math.pi * .8) - .003 * t
                near = head[(np.abs(head[:, 0] - x) < .007) & (np.abs(head[:, 1] - y) < .007)]
                z = near[:, 2].max(initial=c[2]) + .001
                a, b = np.array([x, y - .0025, z]), np.array([x + sg * .006, y + .003 * (1 - t), z + .001 - .003 * t])
                mm.tube(self.put([a, (a + b) / 2 + [0, 0, .0006], b], "head"), [.0011, .0014, .0003], hm, 5)
        return mm.obj(self.name + "_eyes", smooth=180)

    def hair(self, colour="#3a261a", length=.05, back=True, front=True, line=.62, n=2600, volume=.012, hat=False, down=1.0, bun=False):
        """Locks combed from the crown; returns (behind, before)."""
        g = self.B.base.faces["body"][:, :, 0]
        q = self.verts[g]
        c, nn = q.mean(1), np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        ey = self.face_points()["eye_l"]
        top = self.verts[np.unique(g)][:, 1].max()
        hz = self.J["head"][2] + .03
        y = (c[:, 1] - ey[1]) / (top - ey[1])
        zz = (c[:, 2] - hz) / (ey[2] - hz)
        scalp = (y > line - .02 * zz) & (zz > .25) | (zz <= .25) & (y > -.12 - .55 * np.clip(-zz, 0, 1.2) + .75 * np.clip(zz + .1, 0, .35) * 2)
        ears = (np.abs(c[:, 0]) > .066) & (np.abs(y) < .33) & (zz > -.75)
        if hat:
            scalp &= c[:, 1] < ey[1] + .062
        scalp &= ~ears & (c[:, 1] > ey[1] - .1)
        c, nn = c[scalp], nn[scalp]
        area = np.linalg.norm(np.cross(q[scalp][:, 1] - q[scalp][:, 0], q[scalp][:, 2] - q[scalp][:, 0]), axis=1)
        i = k.RNG.choice(len(c), n := int(n * 1.8), p=area / area.sum())
        w = k.RNG.dirichlet([1, 1, 1, 1], n)
        root = (q[scalp][i] * w[..., None]).sum(1)
        nr = nn[i]
        crown = np.array([0, top - .004, hz - .035])
        flow = root - crown
        flow -= nr * (flow * nr).sum(1, keepdims=True)
        flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-6)
        cols = [k.cloth(m, 900, .45, sheen=.6) for m in (colour, _shade(colour, .7), _shade(colour, 1.3))]
        mid = np.array([0, ey[1] + .02, hz])
        hb, hf = M(), M()
        cap = [self.put(c + nn * .003, "head")]
        for j in range(n):
            L = length * k.RNG.uniform(.75, 1.2)
            p, d = root[j].copy(), flow[j] + nr[j] * .5
            pts = [p - nr[j] * .002]
            m = 7
            for s in range(m):
                d = unit(d + [k.RNG.normal() * .1, -.6 * down * (s / m + .35), k.RNG.normal() * .1])
                p = p + d * L / m
                e = p - mid
                # stay outside the skull
                e_ = e / [.079, .105, .1]
                l_ = np.linalg.norm(e_)
                lim = 1.0 + volume * 5 * (1 if not hat else .4)
                if l_ < lim and p[1] > ey[1] - .06:
                    p = mid + e / l_ * lim
                # the face stays free
                if p[2] > hz + .034 and p[1] < ey[1] + .052 and abs(p[0]) < .066:
                    break
                pts.append(p)
            if len(pts) < 3:
                continue
            m_ = cols[k.RNG.integers(3)]
            r = .0027 * np.array([.8, 1, 1.05, 1, .9, .7, .45, .12])
            (hf if root[j][2] > hz + .012 else hb).tube(self.put(pts, "head"), np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, 8), r), m_, 5)
        if bun:
            o = np.array([0, ey[1] + .045, hz - .125])
            for j in range(26):
                a = np.linspace(0, 2 * np.pi, 14)
                t = j / 26 * np.pi
                r = .036 * math.sin(t * .92 + .12)
                hb.tube(self.put(np.c_[r * np.cos(a), o[1] + r * np.sin(a), o[2] - .03 * math.cos(t) + 0 * a], "head"), .0045, cols[j % 3], 6)
        return (hb.obj(self.name + "_hair_back", smooth=180) if back else None), (hf.obj(self.name + "_hair_front", smooth=180) if front and hf.parts else None)

    def dress(self, s, shirt, trousers, shoes, coat=None, belt=None, hat=None, bag=None, scarf=None, hair=None, apron=None, eyes="#4f3a26", hem=.52, vest=None):
        """Adds every piece to the scene. Materials are given per garment; None leaves the garment out."""
        n, J, G, g = self.name, self.J, [self.name], self.say
        s.roles[n] = "character"
        up = (0, 1, 0)
        view = -np.array(bpy.context.scene.camera.matrix_world.to_3x3() @ V((0, 0, -1)))
        wide = lambda b, d: self.bone_way(b, d)
        N = lambda p: f"{n}_{p}"
        cut = lambda p, a, c=0: (np.asarray(p, float), np.asarray(a, float), c)
        waist = J["pelvis"][1] + .075 * self.H / 1.8
        sh, sy = abs(J["upperarm_l"][0]), J["upperarm_l"][1]
        neck_y = J["neck_01"][1]
        trunk = [cut([sh * .98, sy, 0], [1, .12, 0], .55), cut([-sh * .98, sy, 0], [-1, .12, 0], .55), cut([0, waist - .03, 0], [0, -1, 0], 0)]
        arm = lambda sg, a, b, ea, eb: [cut([sg * a, 0, 0], [-sg, 0, 0], ea), cut([sg * b, 0, 0], [sg, 0, 0], eb)]
        W = lambda p: self.put(p, "trunk")[0]

        # skin
        neck = self.shell(N("neck"), "neck_01", [cut([0, neck_y - .05, 0], [0, -1, 0], .3), self.chin(-.006, .15)], self.skin, 0, "body", smooth=0,
                          across=up, keep=lambda v: np.abs(v[:, 0]) < .1)
        s.add(N("neck"), neck, f"neck of {g}", N("shirt"), G, turn(self.place("neck_01"), view, -12, 12, half=.05), "character")
        s.add(N("head"), self.head_piece(), f"head of {g}", N("neck"), G, turn(self.place("head"), view, -18, 18, half=.055), "character")
        hc = hair or {}
        s.add(N("eyes"), self.eyes(eyes, hc.get("colour", "#3a261a")), f"eyes and brows of {g}", N("head"), G, None, "character")
        for q, sg in (("l", 1), ("r", -1)):
            side = "left" if q == "l" else "right"
            wx = abs(J[f"hand_{q}"][0])
            hd = self.shell(N(f"hand_{q}"), f"hand_{q}", [cut([sg * (wx - .035), 0, 0], [-sg, 0, 0], .8)], self.skin, 0, "body", smooth=0, across=(1, 0, 0),
                            keep=lambda v, sg=sg: v[:, 0] * sg > .3)
            s.add(N(f"hand_{q}"), hd, f"{side} hand of {g}", N(f"shirt_lower_{q}"), G, turn(self.place(f"hand_{q}"), view, -35, 35, half=.028), "character")

        # trousers
        hip = J["thigh_l"][1]
        kn, an = J["calf_l"][1], J["foot_l"][1]
        pel = self.shell(N("trousers_top"), "pelvis", [cut([0, waist + .02, 0], [0, 1, 0], .2), cut([.0, hip - .1, 0], [0, -1, 0], .25)], trousers, .013, folds=.004, across=up, smooth=5)
        s.add(N("trousers_top"), pel, f"top of the trousers of {g}", N("shirt"), G + [N("trousers")], None, "clothing")
        s.roles[N("trousers")] = "clothing"
        for q, sg in (("l", 1), ("r", -1)):
            side = "left" if q == "l" else "right"
            th = self.shell(N(f"trousers_upper_{q}"), f"thigh_{q}", [cut([sg * .004, 0, 0], [-sg, 0, 0], .0), cut([0, hip + .0, 0], [0, 1, 0], .7), cut([0, kn - .055, 0], [0, -1, 0], .7)],
                            trousers, .017, folds=.008, across=up, smooth=5, keep=lambda v, sg=sg: v[:, 0] * sg > -.03)
            s.add(N(f"trousers_upper_{q}"), th, f"{side} thigh of the trousers of {g}", N("trousers_top"), G + [N("trousers")],
                  turn(self.place(f"thigh_{q}"), view, -30, 30, half=.085), "clothing")
            ca = self.shell(N(f"trousers_lower_{q}"), f"calf_{q}", [cut([0, kn + .055, 0], [0, 1, 0], .7), cut([0, an + .02, 0], [0, -1, 0], .1)], trousers, .021, folds=.01, across=up,
                            smooth=6, keep=lambda v, sg=sg: v[:, 0] * sg > 0, loose=lambda p: .012 * np.clip((kn - p[1]) / (kn - an), 0, 1))
            s.add(N(f"trousers_lower_{q}"), ca, f"{side} lower leg of the trousers of {g}", N(f"trousers_upper_{q}"), G + [N("trousers")],
                  turn(self.place(f"calf_{q}"), view, -30, 30, half=.065), "clothing")
            s.add(N(f"shoe_{q}"), self.shoe(N(f"shoe_{q}"), q, shoes), f"{side} shoe of {g}", N(f"trousers_lower_{q}"), G, turn(self.place(f"foot_{q}"), view, -20, 20, half=.045), "clothing")

        # shirt
        s.roles[N("shirt_all")] = "clothing"
        o = self.shell(N("shirt"), "trunk", trunk + [cut([0, neck_y + .008, 0], [0, 1, -.25], 0)], shirt, .008, folds=.005, across=up, smooth=5, thick=.003)
        s.add(N("shirt"), o, f"shirt of {g}", None, G + [N("shirt_all")], None, "clothing")
        s.add(N("collar"), self.collar(N("collar"), neck_y, shirt), f"shirt collar of {g}", N("shirt"), G + [N("shirt_all")], None, "clothing")

        def sleeves(what, word, mat, off, folds, cuff, end, rnd):
            for q, sg in (("l", 1), ("r", -1)):
                side = "left" if q == "l" else "right"
                e, w = abs(J[f"lowerarm_{q}"][0]), abs(J[f"hand_{q}"][0])
                u = self.shell(N(f"{what}_upper_{q}"), f"upperarm_{q}", arm(sg, sh - .015, e + .03, .75, rnd), mat, off, folds=folds, across=(1, 0, 0), smooth=6,
                               keep=lambda v, sg=sg: (v[:, 0] * sg > 0) & (v[:, 1] > J["upperarm_l"][1] - .15))
                s.add(N(f"{what}_upper_{q}"), u, f"{side} upper sleeve of the {word} of {g}", N("shirt") if what == "shirt" else N(f"shirt_upper_{q}"), G + [N(f"{what}_all")],
                      turn(self.place(f"upperarm_{q}"), view, -45, 45, half=.06) if what == "shirt" else None, "clothing", over=[N(f"shirt_upper_{q}")] if what != "shirt" else None)
                f = self.shell(N(f"{what}_lower_{q}"), f"lowerarm_{q}", arm(sg, e - .03, w + end, rnd, 0), mat, off + .001, folds=folds, across=(1, 0, 0), smooth=6, thick=.003, keep=lambda v, sg=sg: (v[:, 0] * sg > 0) & (v[:, 1] > J["upperarm_l"][1] - .15),
                               loose=lambda p, e=e, w=w: cuff * np.clip((abs(p[0]) - e) / (w - e), 0, 1.2))
                s.add(N(f"{what}_lower_{q}"), f, f"{side} lower sleeve of the {word} of {g}", N(f"{what}_upper_{q}") if what == "shirt" else N(f"shirt_lower_{q}"), G + [N(f"{what}_all")],
                      turn(self.place(f"lowerarm_{q}"), view, -50, 50, half=.045) if what == "shirt" else None, "clothing", over=[N(f"shirt_lower_{q}")] if what != "shirt" else None)
        sleeves("shirt", "shirt", shirt, .008, .005, .004, .0, .55)
        if belt:
            s.add(N("belt"), self.band(N("belt"), waist + (.03 if coat else -.005), .04, .005, belt, .024 if coat else .016, buckle=k.metal("#c9a04c", .25)), f"belt of {g}", N("coat") if coat else N("trousers_top"), G, None, "clothing")
        if vest:
            o = self.shell(N("vest"), "trunk", [cut([sh * .9, sy, 0], [1, .1, 0], 0), cut([-sh * .9, sy, 0], [-1, .1, 0], 0), cut([0, waist - .05, 0], [0, -1, 0], 0),
                                               cut([0, neck_y - .012, .0], [0, 1, .55], 0)], vest, .023, folds=.003, across=up, smooth=5, thick=.006)
            s.add(N("vest"), [o, self.buttons(N("vest_buttons"), waist, neck_y - .13, 5, .027)], f"waistcoat of {g}", N("shirt"), G, None, "clothing")
        if coat:
            s.roles[N("coat_all")] = "clothing"
            o = self.shell(N("coat"), "trunk", [cut([sh * .99, sy, 0], [1, .12, 0], .55), cut([-sh * .99, sy, 0], [-1, .12, 0], .55), cut([0, waist - .01, 0], [0, -1, 0], 0),
                                               cut([0, neck_y - .01, 0], [0, 1, .5], 0)], coat, .02, folds=.006, across=up, smooth=6, thick=.006)
            s.add(N("coat"), [o, self.buttons(N("coat_buttons"), waist + .07, neck_y - .13, 3, .035)], f"coat of {g}", N("shirt"), G + [N("coat_all")], None, "clothing", over=[N("shirt")])
            y1 = J["pelvis"][1] * hem
            for nm, a0, a1, w_ in (("back", 172, 368, "back skirt"), ("left", -8, 92, "left front skirt"), ("right", 86, 188, "right front skirt")):
                p, line = self.panel(N(f"coat_{nm}"), waist + .02, y1, a0, a1, .1, coat, .024 + (.004 if nm == "right" else 0), 6 if nm == "back" else 5, .014)
                s.add(N(f"coat_{nm}"), p, f"{w_} of the coat of {g}", N("coat"), G + [N("coat_all")], bend(line, -14, 14), "clothing")
            sleeves("coat", "coat", coat, .023, .008, .008, -.012, .9)
            s.add(N("coat_collar"), self.collar(N("coat_collar"), neck_y - .012, coat, .03, .055, True), f"coat collar of {g}", N("coat"), G + [N("coat_all")], None, "clothing")
        if apron:
            c, th, r = self.ring_at(waist, .026)
            p, line = self.panel(N("apron"), waist + .02, kn - .02, 28, 152, .035, apron, .03, 4, .01)
            b, _ = self.panel(N("apron_bib"), neck_y - .12, waist + .0, 52, 128, .0, apron, .032, 2, .001, drape=True)
            s.add(N("apron_bib"), b, f"bib of the apron of {g}", N("shirt"), G + [N("apron_all")], None, "clothing")
            s.add(N("apron"), p, f"apron of {g}", N("apron_bib"), G + [N("apron_all")], bend(line, -14, 14), "clothing")
            s.roles[N("apron_all")] = "clothing"
        if hair:
            b, f = self.hair(**hair, hat=bool(hat))
            s.add(N("hair_back"), b, f"back hair of {g}", N("head"), G, None, "character")
            if f:
                s.add(N("hair_front"), f, f"front hair of {g}", N("head"), G, None, "character")
        if scarf:
            self.scarf(s, scarf, neck_y, coat)
        if hat:
            s.add(N("hat"), self.hat(N("hat"), **hat), f"hat of {g}", N("head"), G, turn(self.put(self.J["head"] + [0, .13, 0], "head")[0], view, -15, 15), "clothing")
        if bag:
            self.bag(s, waist, sh, neck_y, **bag)
        return self

    def buttons(self, name, y0, y1, n, pad):
        c, th, r = self.ring_at((y0 + y1) / 2, 0)
        mm = M()
        for y in np.linspace(y0, y1, n):
            c, th, r = self.ring_at(y, pad)
            for x in (.012,):
                p = self.put([x, y, c[2] + r[len(r) // 4]], "trunk")[0]
                mm.lathe([(.001, .006), (.008, .006), (.011, .003), (.011, 0)][::-1], k.paint("#2c2018", 0, rough=.3), k.look(p, p + self.way([0, 0, 1])), 16)
        return mm.obj(name)

    def collar(self, name, y, mat, rad=.012, h=.04, lapel=False):
        """Fold round the neck, open in front."""
        f = self.B.base.faces["body"][:, :, 0]
        v = self.verts[np.unique(f)]
        q = v[(np.abs(v[:, 1] - y - .02) < .012) & (np.abs(v[:, 0]) < .1)]
        c, rx, rz = np.array([0, y, (q[:, 2].max() + q[:, 2].min()) / 2]), np.abs(q[:, 0]).max(), np.ptp(q[:, 2]) / 2
        a = np.radians(np.linspace(90 + 14, 450 - 14, 70))
        t = np.linspace(0, 1, 9)
        rows = []
        for u in t:
            hgt = np.where(u < .4, u / .4, 1 - (u - .4) / .6 * 1.25) * h
            out = rad * (.6 + 2.2 * max(0, u - .4)) + (.01 if u > .4 else 0)
            fr = np.clip(np.sin(a), 0, 1) ** 4
            rows.append(np.c_[(rx + out) * np.cos(a), y - .012 * np.sin(a) - .012 * fr + hgt - fr * u * (.05 if lapel else .02), c[2] + (rz + out) * np.sin(a) + fr * u * .012])
        v = np.concatenate(rows)
        n = len(a)
        i = (np.arange(len(t) - 1)[:, None] * n + np.arange(n - 1)[None]).ravel()
        mm = M()
        mm.add(self.put(v, "trunk"), [np.stack([i, i + 1, i + n + 1, i + n], -1)], np.c_[np.tile(a * rx, len(t)), np.repeat(t * h, n), 0 * v[:, 0]], mat)
        return mm.obj(name, solid=.004, smooth=180, subd=1)

    def shoe(self, name, s, mat):
        f = self.B.base.faces["body"][:, :, 0]
        v = self.verts[np.unique(f)]
        an = self.J[f"foot_{s}"]
        sg = 1 if s == "l" else -1
        v = v[(v[:, 0] * sg > 0) & (v[:, 1] < an[1] + .075)]
        bm = bmesh.new()
        for lo, hi in ((-1, an[1] - .005), (an[1] - .03, an[1] + .07)):
            q = v[(v[:, 1] > lo) & (v[:, 1] < hi)]
            m = q.mean(0)
            q = m + (q - m) * 1.0 + np.sign(q - m) * [.007, .004, .008]
            b2 = bmesh.new()
            for p in q:
                b2.verts.new(p)
            r = bmesh.ops.convex_hull(b2, input=b2.verts[:])
            bmesh.ops.delete(b2, geom=[e for e in set(r["geom_interior"]) if isinstance(e, bmesh.types.BMVert)], context="VERTS")
            me = bpy.data.meshes.new("t")
            b2.to_mesh(me)
            bm.from_mesh(me)
            b2.free()
        me = bpy.data.meshes.new(name)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        r = o.modifiers.new("r", "REMESH")
        r.mode, r.voxel_size = "VOXEL", .006
        q = o.modifiers.new("q", "SMOOTH")
        q.factor, q.iterations = .6, 7
        dg = bpy.context.evaluated_depsgraph_get()
        e = o.evaluated_get(dg).to_mesh()
        p = np.array([x.co for x in e.vertices])
        fs = [list(x.vertices) for x in e.polygons]
        bpy.data.objects.remove(o)
        mm = M()
        mm.add(self.put(p, f"foot_{s}"), [np.array([x for x in fs if len(x) == 4]).reshape(-1, 4), np.array([x for x in fs if len(x) == 3]).reshape(-1, 3)], p, mat)
        # sole
        q = p[p[:, 1] < .03][:, [0, 2]]
        from mathutils.geometry import convex_hull_2d
        h = q[convex_hull_2d([V(x) for x in q])]
        c = h.mean(0)
        h = c + (h - c) * 1.03
        n = len(h)
        y = p[:, 1].min()
        w = np.r_[np.c_[h[:, 0], np.full(n, y - .004), h[:, 1]], np.c_[h[:, 0], np.full(n, y + .014), h[:, 1]]]
        i = np.arange(n)
        mm.add(self.put(w, f"foot_{s}"), [np.stack([i, (i + 1) % n, (i + 1) % n + n, i + n], -1), i[None], (i + n)[None]], w, k.leather("#2a1b12", .7))
        for t in range(4):
            z = an[2] + .035 + t * .02
            top = p[(np.abs(p[:, 2] - z) < .008) & (np.abs(p[:, 0] - an[0]) < .02)][:, 1].max(initial=.05)
            mm.tube(self.put([[an[0] - .018, top - .001, z - .006], [an[0], top + .003, z + .004], [an[0] + .018, top - .001, z - .006]], f"foot_{s}"), .0022, k.cloth("#1c1510"), 6)
        return mm.obj(name, smooth=60)

    def hat(self, name, mat, band=None, brim=.075, tall=.105, tip=-6, cap=False):
        top = self.verts[np.unique(self.B.base.faces["body"][:, :, 0])]
        hd = top[top[:, 1] > self.face_points()["eye_l"][1] + .045]
        c = np.array([0, hd[:, 1].min(), (hd[:, 2].max() + hd[:, 2].min()) / 2])
        rx, rz = np.abs(hd[:, 0]).max() + .013, np.ptp(hd[:, 2]) / 2 + .013
        a = np.arange(64) * 2 * np.pi / 64
        if cap:
            prof = [(1.0, .0), (1.02, .02), (1.13, .045), (1.12, .07), (.9, .095), (.5, .108), (.02, .112)]
        else:
            prof = [(1 + brim / rx, .006), (1 + brim / rx, .012), (1.35, .008), (1.02, .014), (1.0, .03), (.95, tall * .9), (.86, tall * 1.02), (.55, tall * .97), (.02, tall * .9)]
        th = math.radians(tip)
        def ring(r, y, amp=.0):
            q = np.c_[rx * r * np.cos(a), y + amp * np.cos(2 * a) * max(0, r - 1), rz * r * np.sin(a)]
            q[:, 1], q[:, 2] = q[:, 1] * math.cos(th) - q[:, 2] * math.sin(th), q[:, 1] * math.sin(th) + q[:, 2] * math.cos(th)
            return q + c
        v = np.concatenate([ring(r, y, .03 if not cap else 0) for r, y in prof])
        n = 64
        i, j = np.arange(len(prof) - 1)[:, None] * n, np.arange(n)[None]
        mm = M()
        mm.add(self.put(v, "head"), [np.stack([i + j, i + (j + 1) % n, i + n + (j + 1) % n, i + n + j], -1).reshape(-1, 4)], np.c_[np.tile(a * rx, len(prof)), v[:, 1], 0 * v[:, 0]], mat)
        if band and not cap:
            w = np.concatenate([ring(1.03, .016), ring(1.0, .044)])
            mm.add(self.put(w, "head"), [np.stack([j[0], (j[0] + 1) % n, n + (j[0] + 1) % n, n + j[0]], -1)], np.c_[np.tile(a * rx, 2), w[:, 1], 0 * w[:, 0]], band)
        if cap:
            b = np.radians(np.linspace(35, 145, 24))
            w = np.r_[np.c_[rx * np.cos(b), 0 * b + .006, rz * np.sin(b)], np.c_[rx * 1.0 * np.cos(b), -.014 * np.sin(b), rz * np.sin(b) + .062 * np.sin((b - b[0]) / (b[-1] - b[0]) * np.pi) ** .6]] + c
            i = np.arange(23)
            mm.add(self.put(w, "head"), [np.stack([i, i + 1, i + 25, i + 24], -1)], w, mat)
        return mm.obj(name, solid=.004, smooth=60, subd=1)

    def scarf(self, s, mat, y, coat):
        n, G = self.name, [self.name]
        mm = M()
        c, rx, rz = np.array([0, y - .022, self.J["neck_01"][2] + .012]), .092, .088
        a = np.linspace(0, 2 * np.pi, 60)[:-1]
        for dy, k_ in ((0, 1.0), (.028, .93)):
            p = np.c_[rx * k_ * np.cos(a), c[1] + dy - .022 * np.sin(a) + .005 * np.sin(a * 5), c[2] + rz * k_ * np.sin(a)]
            mm.tube(self.put(p, "trunk"), .024 + .003 * np.sin(a * 7), mat, 14, True)
        s.add(f"{n}_scarf", mm.obj(f"{n}_scarf", smooth=180), f"scarf of {self.say}", f"{n}_coat" if coat else f"{n}_shirt", G + [f"{n}_scarf_all"], None, "clothing")
        ce, th, r = self.ring_at(y - .2, .05)
        z = ce[2] + r[len(r) // 4]
        top = np.array([.045, y - .005, c[2] + rz + .012])
        nu, nv = 14, 34
        u, t = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv))
        v = np.stack([top[0] + u * (.03 + .018 * t) + .012 * np.sin(t * 5), top[1] - .4 * t, top[2] + (z - top[2]) * np.clip(t * 2.2, 0, 1) + .007 * np.sin(u * 4 + t * 6)], -1).reshape(-1, 3)
        i = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]).ravel()
        e = M()
        e.add(self.put(v, "trunk"), [np.stack([i, i + 1, i + nu + 1, i + nu], -1)], np.c_[u.ravel() * .05, t.ravel() * .4, 0 * u.ravel()], mat)
        line = self.put(v.reshape(nv, nu, 3)[np.linspace(0, nv - 1, 6).astype(int), nu // 2], "trunk")
        s.add(f"{n}_scarf_end", e.obj(f"{n}_scarf_end", solid=.008, smooth=180), f"hanging end of the scarf of {self.say}", f"{n}_scarf", G + [f"{n}_scarf_all"], bend(list(line), -18, 18), "clothing")
        s.roles[f"{n}_scarf_all"] = "clothing"

    def bag(self, s, waist, sh, neck_y, mat, side="l", size=(.3, .22, .09), pad=.05):
        """Shoulder bag: the strap runs from the other shoulder across the chest."""
        n, sg = self.name, 1 if side == "l" else -1
        hip = waist - .12
        c, th, r = self.ring_at(hip, pad)
        x = sg * (np.interp(0, th, r) + size[2] / 2 + .012)
        B = np.array([x, hip - .05, c[2] + .05])
        d = M(self.T @ at(0, 0, self.lift))
        T = at(B[0], -B[2], B[1]) @ rot(z=90 * sg)
        d.box((size[0], size[2], size[1]), mat, T, (1.04, .85))
        a = np.linspace(0, 1, 12)
        f = lambda u, v: ((u - .5) * size[0] * 1.03, -(size[2] / 2 + .008) + .0 * u - .003 * np.sin(v * 3), size[1] / 2 + .008 - v * size[1] * .72 - .012 * np.abs(u - .5) * 4 * (v > .9))
        d.grid(f, 14, 12, mat, T, (size[0], size[1]))
        d.box((size[0] * 1.03, size[2] + .016, .01), mat, T @ at(0, 0, size[1] / 2 + .008))
        d.box((.03, .008, .04), k.metal("#c9a04c", .25), T @ at(0, -size[2] / 2 - .014, -size[1] * .18))
        lo = self.put(B + [0, size[1] / 2, 0], "trunk")[0]
        pts = []
        for q in np.linspace(0, 1, 26):
            y = B[1] + size[1] / 2 + (neck_y - .035 - B[1] - size[1] / 2) * q
            cc, tt, rr = self.ring_at(min(y, neck_y - .09), pad - .006 if y < neck_y - .1 else pad - .012)
            ang = math.radians(8 + 118 * q) if sg > 0 else math.radians(172 - 118 * q)
            rad = np.interp(ang, tt, rr)
            pts.append([rad * math.cos(ang) + (sg * .012 if q < .05 else 0), y, cc[2] + rad * math.sin(ang) * (1 - .55 * max(0, q - .8) / .2)])
        pts = np.array(pts)
        pts = np.r_[pts, [[pts[-1][0] - sg * .012, neck_y + .012, self.J["neck_01"][2] + .02]]]
        for _ in range(3):
            pts[1:-1] = (pts[:-2] + 2 * pts[1:-1] + pts[2:]) / 4
        st = M()
        w = self.put(pts, "trunk")
        t = np.gradient(w, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        cen = np.c_[self.put(np.c_[0 * pts[:, 0], pts[:, 1], 0 * pts[:, 0] + c[2]], "trunk")]
        o = w - cen
        o -= t * (o * t).sum(1, keepdims=True)
        o /= np.linalg.norm(o, axis=1, keepdims=True)
        sd = np.cross(t, o)
        v = np.concatenate([w + sd * .016 + o * .001, w + sd * .016 + o * .006, w - sd * .016 + o * .006, w - sd * .016 + o * .001])
        m_ = len(w)
        i, j = np.arange(4)[:, None] * m_, np.arange(m_ - 1)[None]
        i2 = (np.arange(4)[:, None] + 1) % 4 * m_
        st.add(v, [np.stack([i + j, i + j + 1, i2 + j + 1, i2 + j], -1).reshape(-1, 4)], np.c_[np.tile(np.arange(m_) * .03, 4), np.repeat([0, .005, .03, .035], m_), 0 * v[:, 0]], mat)
        s.add(f"{n}_strap", st.obj(f"{n}_strap", smooth=50), f"strap of the bag of {self.say}", f"{n}_coat" if any(p.name == f"{n}_coat" for p in s.parts) else f"{n}_shirt", [n, f"{n}_bag_all"], None, "item")
        s.add(f"{n}_bag", d.obj(f"{n}_bag", .006), f"bag of {self.say}", f"{n}_strap", [n, f"{n}_bag_all"], {"kind": "swing", "at": tuple(lo), "axis": tuple(self.way([0, 0, 1])),
              "plane": tuple(self.way([0, 0, 1])), "range": [-10, 10]}, "item")
        s.roles[f"{n}_bag_all"] = "item"


def _shade(h, f):
    c = [min(255, int(int(h[i:i + 2], 16) * f)) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(c)
