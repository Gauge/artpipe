"""Modelling kit for scenes with known layers. Runs inside Blender; every mesh and material is made here (CC0-1.0).

`M` collects simple solids into one mesh. Each solid is its own island and carries `co`, its own coordinates with
the long side along x, so wood grain, bricks and wear follow the piece and not the world.
"""
import math

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

RNG = np.random.default_rng(1)
HAZE = None  # (colour, metres to 63 %) once a scene sets it


def seed(n):
    global RNG
    RNG = np.random.default_rng(n)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global HAZE
    HAZE = None
    MATS.clear()


def haze(colour, reach):
    global HAZE
    HAZE = (colour, reach)


def rot(x=0, y=0, z=0):
    return Euler([math.radians(a) for a in (x, y, z)]).to_matrix().to_4x4()


def at(x=0, y=0, z=0):
    return Matrix.Translation((x, y, z))


def look(a, b):
    """Matrix that brings +z onto the line from a to b, origin at a."""
    d = Vector(b) - Vector(a)
    return Matrix.Translation(a) @ d.to_track_quat("Z", "X").to_matrix().to_4x4()


# -- meshes --------------------------------------------------------------------------------------
class M:
    def __init__(self, T=None):
        self.T = T or Matrix.Identity(4)
        self.parts, self.mats = [], []

    def add(self, v, faces, co, m, T=None):
        """faces: list of int arrays, each (n, k)."""
        v = np.asarray(v, float)
        t = np.array(self.T @ T if T is not None else self.T)
        if m not in self.mats:
            self.mats.append(m)
        self.parts.append((v @ t[:3, :3].T + t[:3, 3], [np.asarray(f, int) for f in faces if len(f)],
                           np.asarray(co, float), self.mats.index(m)))
        return self

    def box(self, size, m, T=None, taper=(1, 1)):
        x, y, z = (s / 2 for s in size)
        v = np.array([[sx * x, sy * y, sz * z] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float)
        v[4:, 0] *= taper[0]
        v[4:, 1] *= taper[1]
        f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
        order = np.argsort(-np.array(size), kind="stable")
        return self.add(v, [f], v[:, order], m, T)

    def beam(self, a, b, w, h, m, roll=0):
        d = (Vector(b) - Vector(a)).length
        return self.box((w, h, d), m, look(a, b) @ rot(z=roll) @ at(0, 0, d / 2))

    def lathe(self, profile, m, T=None, n=32, sweep=360, caps=True):
        """profile: [(radius, z)] from bottom to top, turned about z."""
        p = np.asarray(profile, float)
        full = sweep >= 360
        k = n if full else n + 1
        a = np.radians(np.arange(k) * sweep / n)
        r, z = p[:, 0], p[:, 1]
        v = np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(z[:, None], k, 1)], -1).reshape(-1, 3)
        s = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(z)))]
        co = np.stack([np.repeat((a * max(r.mean(), 1e-6))[None], len(p), 0),
                       np.repeat(s[:, None], k, 1), np.repeat(r[:, None], k, 1)], -1).reshape(-1, 3)
        i = np.arange(len(p) - 1)[:, None] * k
        j = np.arange(k if full else k - 1)[None]
        j2 = (j + 1) % k
        q = np.stack([i + j, i + j2, i + k + j2, i + k + j], -1).reshape(-1, 4)
        f = [q]
        if caps and full:
            f.append(np.arange(k)[None, ::-1])
            f.append((np.arange(k) + (len(p) - 1) * k)[None])
        return self.add(v, f, co, m, T)

    def cyl(self, r, h, m, T=None, n=24, r2=None):
        r2 = r if r2 is None else r2
        a = np.arange(n) * 2 * np.pi / n
        ring = np.stack([np.cos(a), np.sin(a)], -1)
        v = np.r_[np.c_[ring * r, np.zeros(n)], np.c_[ring * r2, np.full(n, h)]]
        co = np.c_[v[:, 2], np.r_[a, a] * max(r, r2), np.r_[np.full(n, r), np.full(n, r2)]]
        i = np.arange(n)
        q = np.stack([i, (i + 1) % n, (i + 1) % n + n, i + n], -1)
        return self.add(v, [q, i[None, ::-1], (i + n)[None]], co, m, T)

    def rod(self, a, b, r, m, n=12, r2=None):
        return self.cyl(r, (Vector(b) - Vector(a)).length, m, look(a, b), n, r2)

    def tube(self, pts, r, m, n=10, closed=False, T=None):
        """Round tube along points; r is one radius or one per point."""
        p = np.asarray(pts, float)
        r = np.broadcast_to(np.asarray(r, float), (len(p),))
        t = np.gradient(p, axis=0) if not closed else np.roll(p, -1, 0) - np.roll(p, 1, 0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        up = np.array([0, 0, 1.0]) if abs(t[0][2]) < .9 else np.array([1.0, 0, 0])
        u = np.zeros_like(p)
        prev = np.cross(up, t[0])
        for i in range(len(p)):
            prev = prev - t[i] * (prev @ t[i])
            prev /= max(np.linalg.norm(prev), 1e-9)
            u[i] = prev
        w = np.cross(t, u)
        a = np.arange(n) * 2 * np.pi / n
        v = (p[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None]))
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        co = np.stack([np.repeat(s[:, None], n, 1), np.repeat(a[None], len(p), 0) * r[:, None],
                       np.repeat(r[:, None], n, 1)], -1).reshape(-1, 3)
        rows = np.arange(len(p) if closed else len(p) - 1)[:, None]
        j = np.arange(n)[None]
        nx = (rows + 1) % len(p)
        q = np.stack([rows * n + j, rows * n + (j + 1) % n, nx * n + (j + 1) % n, nx * n + j], -1).reshape(-1, 4)
        f = [q]
        if not closed:
            f += [np.arange(n)[None, ::-1], (np.arange(n) + (len(p) - 1) * n)[None]]
        return self.add(v.reshape(-1, 3), f, co, m, T)

    def ring(self, R, r, m, T=None, n=48, k=10):
        a = np.arange(n) * 2 * np.pi / n
        return self.tube(np.c_[R * np.cos(a), R * np.sin(a), 0 * a], r, m, k, True, T)

    def ball(self, r, m, T=None, n=24, squash=1.0):
        a = np.linspace(-90, 90, n // 2 + 1)
        a[0], a[-1] = -89, 89
        a = np.radians(a)
        return self.lathe(np.c_[r * np.cos(a), r * squash * np.sin(a)], m, T, n)

    def plate(self, pts, thick, m, T=None):
        """Flat polygon in x/y (convex or gently concave), pushed out along z by `thick` about the middle."""
        p = np.asarray(pts, float)
        n = len(p)
        v = np.r_[np.c_[p, np.full(n, -thick / 2)], np.c_[p, np.full(n, thick / 2)]]
        i = np.arange(n)
        q = np.stack([i, (i + 1) % n, (i + 1) % n + n, i + n], -1)
        ext = np.ptp(p, axis=0)
        co = v if ext[0] >= ext[1] else v[:, [1, 0, 2]]
        return self.add(v, [i[None, ::-1], (i + n)[None], q], co, m, T)

    def grid(self, fn, nu, nv, m, T=None, size=(1, 1)):
        """Sheet: fn(u, v) -> (x, y, z), u and v in 0..1 arrays."""
        u, w = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        v = np.stack(np.broadcast_arrays(*fn(u.ravel(), w.ravel())), -1).astype(float)
        i = (np.arange(nv - 1)[:, None] * nu + np.arange(nu - 1)[None]).ravel()
        q = np.stack([i, i + 1, i + nu + 1, i + nu], -1)
        return self.add(v, [q], np.c_[u.ravel() * size[0], w.ravel() * size[1], np.zeros(u.size)], m, T)

    def obj(self, name, bevel=0.0, smooth=35, solid=0.0, seg=2, subd=0):
        n, V, C, loops, starts, mi = 0, [], [], [], [], []
        ls = 0
        for v, fs, co, k in self.parts:
            V.append(v)
            C.append(co)
            for f in fs:
                loops.append((f + n).ravel())
                starts.append(ls + np.arange(len(f)) * f.shape[1])
                ls += f.size
                mi.append(np.full(len(f), k))
            n += len(v)
        me = bpy.data.meshes.new(name)
        V, C = np.concatenate(V), np.concatenate(C)
        loops, starts, mi = np.concatenate(loops), np.concatenate(starts), np.concatenate(mi)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(len(loops))
        me.loops.foreach_set("vertex_index", loops.astype(np.int32))
        me.polygons.add(len(starts))
        me.polygons.foreach_set("loop_start", starts.astype(np.int32))
        me.polygons.foreach_set("material_index", mi.astype(np.int32))
        a = me.attributes.new("co", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", C.astype(np.float32).ravel())
        me.update(calc_edges=True)
        me.validate()
        for m in self.mats:
            me.materials.append(m)
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
        if smooth < 180:
            me.set_sharp_from_angle(angle=math.radians(smooth))
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        if solid:
            s = ob.modifiers.new("s", "SOLIDIFY")
            s.thickness, s.offset = solid, 0
        if bevel:
            b = ob.modifiers.new("b", "BEVEL")
            b.width, b.segments, b.limit_method, b.angle_limit = bevel, seg, "ANGLE", math.radians(40)
            b.harden_normals = False
        if subd:
            s = ob.modifiers.new("u", "SUBSURF")
            s.levels = s.render_levels = subd
        return ob


def fbm(x, y, s=1.0, octaves=5, k=0):
    """Cheap smooth noise in about -1..1 for shapes of ground and cloth."""
    r = np.random.default_rng(991 + k)
    out, amp, tot = 0, 1.0, 0
    for _ in range(octaves):
        for _ in range(3):
            a, p = r.uniform(0, 2 * np.pi), r.uniform(0, 2 * np.pi)
            f = r.uniform(.7, 1.3) / s
            out = out + amp * np.sin(f * (x * np.cos(a) + y * np.sin(a)) * 2 * np.pi + p) / 3
        tot += amp
        amp *= .5
        s *= .5
    return out / tot * 1.6


# -- materials -----------------------------------------------------------------------------------
MATS = {}


class G:
    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.t = self.mat.node_tree
        self.t.nodes.clear()

    def node(self, kind, out=0, props=None, **inputs):
        n = self.t.nodes.new("ShaderNode" + kind)
        for k, v in (props or {}).items():
            setattr(n, k, v)
        for k, v in inputs.items():
            key = int(k[1:]) if k[0] == "i" and k[1:].isdigit() else k.replace("_", " ")
            self.put(n.inputs[key], v)
        return n.outputs[out]

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        else:
            if sock.type == "RGBA" and len(v) == 3:
                v = (*v, 1)
            sock.default_value = v

    def math(self, op, a, b=0.0, clamp=False):
        return self.node("Math", props={"operation": op, "use_clamp": clamp}, i0=a, i1=b)

    def vec(self, scale=(1, 1, 1), island=True, attr="co"):
        c = self.node("Attribute", 1, {"attribute_name": attr}) if attr else self.node("TexCoord", 3)
        if island:
            r = self.island()
            off = self.node("CombineXYZ", X=self.math("MULTIPLY", r, 37.0), Y=self.math("MULTIPLY", r, 91.0),
                            Z=self.math("MULTIPLY", r, 17.0))
            c = self.node("VectorMath", props={"operation": "ADD"}, i0=c, i1=off)
        return self.node("VectorMath", props={"operation": "MULTIPLY"}, i0=c, i1=scale)

    def island(self):
        return self.node("NewGeometry", 8)

    def noise(self, vec, scale=1.0, detail=6.0, rough=.6, warp=0.0):
        return self.node("TexNoise", 0, Vector=vec, Scale=scale, Detail=detail, Roughness=rough, Distortion=warp)

    def ramp(self, fac, stops, smooth=False):
        n = self.t.nodes.new("ShaderNodeValToRGB")
        self.put(n.inputs[0], fac)
        e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(.5)
        for el, (p, c) in zip(e, stops):
            el.position = p
            el.color = (c, c, c, 1) if isinstance(c, (int, float)) else (*c, 1)
        if smooth:
            n.color_ramp.interpolation = "EASE"
        return n.outputs[0]

    def mix(self, a, b, fac, mode="MIX"):
        n = self.t.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", mode
        self.put(n.inputs[0], fac)
        self.put(n.inputs[6], a)
        self.put(n.inputs[7], b)
        return n.outputs[2]

    def bump(self, h, strength=.4, dist=.01, normal=None):
        kw = {"Normal": normal} if normal else {}
        return self.node("Bump", Height=h, Strength=strength, Distance=dist, **kw)

    def dirt(self, colour, amount=.5, dist=.12, tint=(.35, .28, .2)):
        """Darker in the piece's own creases (never looks at other parts)."""
        ao = self.node("AmbientOcclusion", 1, {"only_local": True, "samples": 4}, Distance=dist)
        f = self.math("MULTIPLY", self.math("SUBTRACT", 1.0, ao, True), amount * 2, True)
        return self.mix(colour, self.mix(colour, tint, 1.0, "MULTIPLY"), f)

    def wear(self, r=.01):
        """1 on sharp edges of the piece, broken up by noise."""
        b = self.node("Bevel", props={"samples": 3}, Radius=r)
        n = self.node("NewGeometry", 1)
        d = self.node("VectorMath", 1, {"operation": "DOT_PRODUCT"}, i0=b, i1=n)
        return self.ramp(d, [(.86, 1.0), (.985, 0.0)])

    def out(self, colour, rough=.7, normal=None, metal=0.0, spec=.4, extra=None, **kw):
        if normal:
            kw["Normal"] = normal
        s = self.node("BsdfPrincipled", Base_Color=colour, Roughness=rough, Metallic=metal, Specular_IOR_Level=spec, **kw)
        return self.surface(extra(s) if extra else s)

    def surface(self, s):
        if HAZE:
            d = self.node("CameraData", 2)
            f = self.math("SUBTRACT", 1.0, self.math("EXPONENT", self.math("MULTIPLY", d, -1.0 / HAZE[1])))
            e = self.node("Emission", Color=HAZE[0], Strength=1.0)
            s = self.node("MixShader", i0=f, i1=s, i2=e)
        o = self.t.nodes.new("ShaderNodeOutputMaterial")
        self.t.links.new(s, o.inputs[0])
        return self.mat


def cached(fn):
    def get(*a, **k):
        key = (fn.__name__, repr(a), repr(sorted(k.items())))
        if key not in MATS:
            MATS[key] = fn(*a, **k)
        return MATS[key]
    return get


def lin(h):
    """'#rrggbb' to linear rgb."""
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c)


def mul(c, k):
    return tuple(min(1, x * k) for x in c)


@cached
def wood(colour="#8a5f3a", rough=.6, vary=.5, grain=1.0, old=.0):
    g = G("wood")
    c = lin(colour)
    v = g.vec((2.2 * grain, 26 * grain, 26 * grain))
    n = g.noise(v, 1, 8, .65, .6)
    fine = g.noise(g.vec((9 * grain, 190 * grain, 190 * grain)), 1, 3, .7)
    ring = g.noise(g.vec((.9 * grain, 7 * grain, 7 * grain)), 1, 3, .5, 2.0)
    col = g.ramp(n, [(.28, mul(c, .42)), (.5, c), (.72, mul(c, 1.5))])
    col = g.mix(col, g.ramp(ring, [(.35, .55), (.6, 1.0)]), .7, "MULTIPLY")
    col = g.mix(col, g.ramp(fine, [(.35, .6), (.6, 1.0)]), .5, "MULTIPLY")
    col = g.mix(col, g.ramp(g.island(), [(0, 1 - vary * .7), (1, 1 + vary * .5)]), 1.0, "MULTIPLY")
    if old:
        grey = g.mix(col, (.32, .31, .29), g.math("MULTIPLY", g.ramp(g.noise(g.vec((1, 3, 3)), 1), [(.35, 0.), (.65, 1.)]), old))
        col = grey
    col = g.dirt(col, .5)
    b = g.bump(g.mix(n, fine, .4), .35, .006)
    return g.out(col, rough, b)


@cached
def paint(colour="#36635b", chip=.35, under="#7b5a3c", rough=.45, dirt=.5):
    g = G("paint")
    c = lin(colour)
    v = g.vec((3, 9, 9))
    n = g.noise(v, 1, 8, .7)
    base = g.mix(mul(c, .75), mul(c, 1.2), g.noise(g.vec((1.2, 4, 4)), 1, 5))
    wear = g.math("MULTIPLY", g.wear(.012), g.ramp(n, [(.4, 0.), (.55, 1.)]))
    patch = g.ramp(n, [(.68 + (1 - chip) * .15, 0.), (.70 + (1 - chip) * .15, 1.)])
    f = g.math("MULTIPLY", g.math("ADD", wear, patch, True), min(1, chip * 2.5))
    w = g.mix(mul(lin(under), .6), mul(lin(under), 1.2), g.noise(g.vec((3, 40, 40)), 1))
    col = g.dirt(g.mix(base, w, f), dirt)
    b = g.bump(g.math("SUBTRACT", g.math("MULTIPLY", g.noise(g.vec((3, 60, 60)), 1), .3), f), .3, .004)
    return g.out(col, g.mix((rough,) * 3, (.8,) * 3, f), b)


@cached
def plaster(colour="#cfc0a2", stain=.5, crack=.3):
    g = G("plaster")
    c = lin(colour)
    v = g.vec((1, 1, 1), False)
    big = g.noise(v, .8, 7, .65)
    col = g.mix(mul(c, .72), mul(c, 1.12), g.ramp(big, [(.3, 0.), (.65, 1.)]))
    streak = g.noise(g.node("VectorMath", props={"operation": "MULTIPLY"}, i0=v, i1=(3.5, .35, 1)), 1, 6, .7)
    col = g.mix(col, mul(c, .45), g.math("MULTIPLY", g.ramp(streak, [(.52, 0.), (.75, 1.)]), stain))
    e = g.node("TexVoronoi", 0, {"feature": "DISTANCE_TO_EDGE"}, Vector=g.mix(v, g.noise(v, 3), .15), Scale=.9)
    cr = g.math("MULTIPLY", g.ramp(e, [(0., 1.), (.006, 0.)]), g.ramp(g.noise(v, .7), [(.5, 0.), (.6, 1.)]))
    col = g.mix(col, mul(c, .3), g.math("MULTIPLY", cr, crack))
    fine = g.noise(v, 28, 6, .7)
    b = g.bump(g.math("SUBTRACT", g.math("ADD", g.math("MULTIPLY", fine, .35), big), g.math("MULTIPLY", cr, crack)), .45, .012)
    return g.out(g.dirt(col, .6, .3), .9, b)


@cached
def brick(colour="#8d4a34", mortar="#b0a48f", w=.23, h=.075, soot=.4):
    g = G("brick")
    c = lin(colour)
    v = g.vec((1, 1, 1), False)
    vw = g.node("VectorMath", props={"operation": "ADD"}, i0=v, i1=g.mix((0, 0, 0), (.012, .012, 0), g.noise(v, 9)))
    n = g.t.nodes.new("ShaderNodeTexBrick")
    g.put(n.inputs["Vector"], vw)
    for k, val in {"Color1": (*mul(c, .55), 1), "Color2": (*mul(c, 1.35), 1), "Mortar": (*lin(mortar), 1), "Scale": 1.0,
                   "Mortar Size": .008, "Mortar Smooth": .3, "Bias": 0., "Brick Width": w, "Row Height": h}.items():
        n.inputs[k].default_value = val
    grain = g.noise(v, 45, 6, .75)
    col = g.mix(n.outputs[0], g.ramp(grain, [(.3, .55), (.65, 1.1)]), .8, "MULTIPLY")
    big = g.ramp(g.noise(v, .7, 6), [(.4, 0.), (.75, 1.)])
    col = g.mix(col, (.05, .045, .04), g.math("MULTIPLY", big, soot))
    b = g.bump(g.math("ADD", g.math("MULTIPLY", n.outputs[1], -1.0), g.math("MULTIPLY", grain, .35)), .8, .012)
    return g.out(g.dirt(col, .5, .25), .88, b)


@cached
def rubble(colour="#8f887b", scale=3.2, stretch=1.7, moss=.3):
    """Laid field stones."""
    g = G("rubble")
    c = lin(colour)
    v = g.vec((1, stretch, 1), False)
    v = g.node("VectorMath", props={"operation": "ADD"}, i0=v, i1=g.mix((0, 0, 0), (.12, .12, .05), g.noise(v, 2.5)))
    e = g.node("TexVoronoi", 0, {"feature": "DISTANCE_TO_EDGE"}, Vector=v, Scale=scale)
    cell = g.node("TexVoronoi", 1, Vector=v, Scale=scale)
    val = g.node("SeparateColor", 0, Color=cell)
    grain = g.noise(v, 22, 8, .7)
    col = g.ramp(val, [(0, mul(c, .5)), (.35, mul(c, .95)), (.7, (c[0] * 1.15, c[1], c[2] * .8)), (1, mul(c, 1.35))])
    col = g.mix(col, g.ramp(grain, [(.3, .45), (.7, 1.2)]), .8, "MULTIPLY")
    gap = g.ramp(e, [(.0, 1.), (.09, 0.)])
    col = g.mix(col, mul(c, .22), gap)
    mo = g.math("MULTIPLY", g.ramp(g.noise(v, 1.1, 7), [(.5, 0.), (.66, 1.)]), moss)
    col = g.mix(col, lin("#59662c"), mo)
    h = g.math("ADD", g.ramp(e, [(0, 0.), (.22, 1.)], True), g.math("MULTIPLY", grain, .3))
    return g.out(g.dirt(col, .4, .3), .92, g.bump(h, .9, .04))


@cached
def metal(colour="#6d6f72", rough=.42, rust=.0, scratch=.4, metallic=1.0):
    g = G("metal")
    c = lin(colour)
    v = g.vec((4, 4, 4))
    n = g.noise(v, 2.2, 9, .7)
    s = g.noise(g.vec((3, 160, 160)), 1, 3)
    col = g.mix(mul(c, .7), mul(c, 1.15), n)
    r = g.math("ADD", rough * .7, g.math("MULTIPLY", g.mix(n, s, scratch), rough * .7))
    ru = g.math("MULTIPLY", g.ramp(g.noise(v, 1.0, 9, .72), [(.62 - rust * .3, 0.), (.7 - rust * .2, 1.)]), 1.0 if rust else 0.0)
    rc = g.ramp(g.noise(v, 9, 6, .7), [(.3, lin("#3b1c10")), (.5, lin("#7a3a18")), (.7, lin("#a65f2c"))])
    col = g.mix(col, rc, ru)
    return g.out(g.dirt(col, .5), g.mix(r, (.9,) * 3, ru), g.bump(g.math("ADD", n, ru), .15, .004),
                 metal=g.math("MULTIPLY", g.math("SUBTRACT", 1.0, ru), metallic))


@cached
def cloth(colour="#5a6a7a", weave=520, rough=.9, pattern=None, second="#d8d0c0", scale=6.0, sheen=.3, attr="co", fold=0.0):
    g = G("cloth")
    c = lin(colour)
    v = g.vec((1, 1, 1), False, attr)
    x = g.node("SeparateXYZ", 0, Vector=v)
    y = g.node("SeparateXYZ", 1, Vector=v)
    n = g.noise(v, 3, 6, .6)
    col = g.mix(mul(c, .8), mul(c, 1.15), n)
    if pattern == "stripe":
        f = g.ramp(g.math("FRACT", g.math("MULTIPLY", x, scale)), [(.48, 0.), (.52, 1.)])
        col = g.mix(col, lin(second), f)
    elif pattern == "check":
        a = g.ramp(g.math("FRACT", g.math("MULTIPLY", x, scale)), [(.68, 0.), (.72, 1.)])
        b = g.ramp(g.math("FRACT", g.math("MULTIPLY", y, scale)), [(.68, 0.), (.72, 1.)])
        col = g.mix(col, lin(second), g.math("MULTIPLY", g.math("ADD", a, b), .45))
    elif pattern == "ornament":
        a = g.math("ADD", g.math("SINE", g.math("MULTIPLY", x, scale * 3)), g.math("SINE", g.math("MULTIPLY", y, scale * 3)))
        b = g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", x, scale * 9)), g.math("SINE", g.math("MULTIPLY", y, scale * 9)))
        w = g.math("ADD", a, g.math("MULTIPLY", b, .9))
        col = g.mix(col, lin(second), g.ramp(w, [(.62, 0.), (.72, 1.)]))
        col = g.mix(col, mul(c, .25), g.ramp(g.math("MULTIPLY", w, -1.0), [(.72, 0.), (.82, 1.)]))
    we = g.math("MULTIPLY", g.math("SINE", g.math("MULTIPLY", x, weave)), g.math("SINE", g.math("MULTIPLY", y, weave)))
    h = g.math("ADD", g.math("MULTIPLY", we, .3), g.noise(v, 160, 2))
    nb = g.bump(h, .25, .0015)
    if fold:
        nb = g.bump(g.noise(g.vec((3, 9, 9), False, attr), fold, 3, .5, .8), .55, .02, nb)
    return g.out(col, rough, nb, spec=.15, Sheen_Weight=sheen)


@cached
def leather(colour="#5b3520", rough=.42):
    g = G("leather")
    c = lin(colour)
    v = g.vec()
    n = g.noise(v, 6, 7)
    e = g.node("TexVoronoi", 0, Vector=v, Scale=130)
    col = g.mix(mul(c, .55), mul(c, 1.4), g.ramp(n, [(.3, 0.), (.7, 1.)]))
    col = g.mix(col, mul(c, 2.2), g.math("MULTIPLY", g.wear(.008), .5))
    return g.out(g.dirt(col, .5), g.mix((rough,) * 3, (rough + .25,) * 3, n), g.bump(e, .25, .002))


@cached
def leaf(colour="#4c6b22", second="#8a8f2f", through=.45, rough=.5):
    g = G("leaf")
    a, b = lin(colour), lin(second)
    r = g.island()
    col = g.ramp(r, [(0, mul(a, .5)), (.45, a), (.8, mul(a, 1.5)), (1, b)])
    col = g.mix(col, g.ramp(g.noise(g.vec((1, 1, 1), False, None), .9, 3), [(.3, .6), (.7, 1.2)]), .8, "MULTIPLY")
    p = g.node("BsdfPrincipled", Base_Color=col, Roughness=rough, Specular_IOR_Level=.35)
    t = g.node("BsdfTranslucent", Color=g.mix(col, (1.0, .95, .45), .35, "MULTIPLY"))
    return g.surface(g.node("MixShader", i0=through, i1=p, i2=t))


@cached
def bark(colour="#5d4b3a", moss=.2):
    g = G("bark")
    c = lin(colour)
    v = g.vec((3, 22, 5))
    n = g.noise(v, 1, 9, .7, .8)
    col = g.ramp(n, [(.3, mul(c, .3)), (.5, c), (.7, mul(c, 1.6))])
    col = g.mix(col, lin("#5c6b2e"), g.math("MULTIPLY", g.ramp(g.noise(g.vec((1, 2, 1)), 1.4), [(.5, 0.), (.65, 1.)]), moss))
    return g.out(col, .95, g.bump(n, .9, .03))


@cached
def ground(kind="meadow", a="#5e6b2c", b="#8a7a48", c="#6d5a3d"):
    g = G("ground")
    v = g.vec((1, 1, 1), False, None)
    n1, n2, n3 = g.noise(v, .35, 8, .65), g.noise(v, 2.5, 8, .7), g.noise(v, 30, 6, .7)
    col = g.mix(lin(a), lin(b), g.ramp(n1, [(.38, 0.), (.62, 1.)]))
    col = g.mix(col, lin(c), g.ramp(n2, [(.5, 0.), (.68, 1.)]))
    col = g.mix(col, g.ramp(n3, [(.25, .35), (.7, 1.25)]), .85, "MULTIPLY")
    return g.out(col, .95, g.bump(g.math("ADD", n2, g.math("MULTIPLY", n3, .5)), .7, .05))


@cached
def cobble(colour="#7f7d7a", scale=7.0, wet=.0, attr=None):
    g = G("cobble")
    c = lin(colour)
    v = g.vec((1, 1.25, 1), False, attr)
    v = g.node("VectorMath", props={"operation": "ADD"}, i0=v, i1=g.mix((0, 0, 0), (.05, .05, 0), g.noise(v, 3)))
    kw = {"voronoi_dimensions": "2D"}
    e = g.node("TexVoronoi", 0, {"feature": "DISTANCE_TO_EDGE", **kw}, Vector=v, Scale=scale, Randomness=.55)
    cell = g.node("SeparateColor", 0, Color=g.node("TexVoronoi", 1, kw, Vector=v, Scale=scale, Randomness=.55))
    n = g.noise(v, 35, 7, .7)
    col = g.ramp(cell, [(0, mul(c, .55)), (.5, c), (.8, (c[0] * 1.2, c[1] * 1.02, c[2] * .85)), (1, mul(c, 1.4))])
    col = g.mix(col, g.ramp(n, [(.3, .5), (.7, 1.15)]), .8, "MULTIPLY")
    gap = g.ramp(e, [(.02, 1.), (.1, 0.)])
    col = g.mix(col, lin("#3d3a28"), gap)
    col = g.mix(col, (.5, .5, .5), g.math("MULTIPLY", g.ramp(g.noise(v, .5, 5), [(.4, 0.), (.7, 1.)]), .35), "MULTIPLY")
    h = g.math("ADD", g.ramp(e, [(0, 0.), (.3, 1.)], True), g.math("MULTIPLY", n, .15))
    r = g.mix((.85,) * 3, (.18,) * 3, g.math("MULTIPLY", g.ramp(g.noise(v, .8, 4), [(.45, 0.), (.6, 1.)]), wet))
    return g.out(col, r, g.bump(h, .9, .03))


@cached
def water(colour="#2c463f", ripple=1.0, foam=.0, stretch=(1, 1, 1)):
    g = G("water")
    v = g.vec(stretch, False, None)
    n = g.noise(v, 3.0 * ripple, 5, .55, .5)
    m = g.noise(v, .7 * ripple, 3)
    col = g.mix(mul(lin(colour), .6), mul(lin(colour), 1.5), m)
    r = .06
    if foam:
        f = g.math("MULTIPLY", g.ramp(g.noise(v, 6 * ripple, 9, .75, 1.0), [(.56, 0.), (.68, 1.)]), foam)
        col, r = g.mix(col, (.75, .8, .8), f), g.mix((.06,) * 3, (.7,) * 3, f)
    return g.out(col, r, g.bump(g.math("ADD", n, m), .35, .06), spec=.6)


@cached
def glass(tint="#1b262b", rough=.05):
    """Window pane that stays closed to the eye: dark with reflections, so each layer has an exact alpha."""
    g = G("glass")
    v = g.vec((1, 1, 1), True)
    col = g.mix(mul(lin(tint), .6), mul(lin(tint), 1.8), g.noise(v, 1.2, 4))
    return g.out(col, rough, g.bump(g.noise(v, 1.5, 2), .06, .02), spec=.9)


@cached
def glow(colour="#ffd9a0", strength=6.0):
    g = G("glow")
    return g.surface(g.node("Emission", Color=lin(colour), Strength=strength))


@cached
def ceramic(colour="#d9d2c4", rough=.2, band=None):
    g = G("ceramic")
    v = g.vec((1, 1, 1), False)
    col = g.mix(mul(lin(colour), .85), lin(colour), g.noise(v, 5))
    if band:
        y = g.node("SeparateXYZ", 1, Vector=v)
        col = g.mix(col, lin(band), g.ramp(g.math("FRACT", g.math("MULTIPLY", y, 9.0)), [(.7, 0.), (.74, 1.)]))
    return g.out(g.dirt(col, .3), rough, spec=.5)


@cached
def picture(path, scale=1.0, rough=.8, tint=None):
    """An own picture laid over `co` x/y (0..1)."""
    g = G("picture")
    n = g.t.nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(str(path), check_existing=True)
    g.put(n.inputs[0], g.vec((scale, scale, 1), False))
    col = g.mix(n.outputs[0], lin(tint), 1.0, "MULTIPLY") if tint else n.outputs[0]
    return g.out(col, rough)


# -- growing things ------------------------------------------------------------------------------
def leaves(mm, pts, size, m, down=.3, wide=.55, spread=1.0):
    """One bent leaf per point."""
    pts = np.asarray(pts, float)
    n = len(pts)
    if not n:
        return mm
    d = RNG.normal(size=(n, 3)) * [1, 1, .6 * spread]
    d[:, 2] -= down
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.cross(d, RNG.normal(size=(n, 3)))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, d)
    s = size * RNG.uniform(.6, 1.25, n)[:, None]
    p = [pts, pts + s * (.32 * d + wide * .5 * side + .1 * up), pts + s * (.72 * d + wide * .38 * side + .1 * up),
         pts + s * (d - .06 * up), pts + s * (.72 * d - wide * .38 * side + .1 * up), pts + s * (.32 * d - wide * .5 * side + .1 * up),
         pts + s * .5 * d]
    v = np.stack(p, 1).reshape(-1, 3)
    i = np.arange(n)[:, None] * 7
    f = [np.r_[i + [0, 1, 6], i + [1, 2, 6], i + [2, 3, 6], i + [3, 4, 6], i + [4, 5, 6], i + [5, 0, 6]]]
    return mm.add(v, f, v, m)


def tree(mm, base, height, m_bark, m_leaf, spread=.9, leaf_size=.12, count=16000, trunk=.05, first=.35, seed_=0, lean=(0, 0),
         depth=4, clump=.5):
    """Trunk, limbs and leaves; returns the leaf points."""
    r = np.random.default_rng(seed_)
    tips = []

    def grow(p, d, length, rad, level):
        n = 6
        pts = [np.array(p, float)]
        d = np.array(d, float)
        for _ in range(n):
            d = d + r.normal(size=3) * .13 + np.array([0, 0, .04 if level else 0])
            d /= np.linalg.norm(d)
            pts.append(pts[-1] + d * length / n)
        rr = np.linspace(rad, rad * .55, n + 1)
        if not level:
            rr[0] *= 1.5
        mm.tube(pts, rr, m_bark, 10 if level < 2 else 6)
        if level >= depth - 1:
            tips.extend(pts[2:])
            return
        k = r.integers(3, 5) + (2 if level == 0 else 0)
        for i in range(k):
            t = first + (1 - first) * (i + r.uniform(0, .8)) / k if level == 0 else r.uniform(.35, 1)
            j = min(n - 1, int(t * n))
            q = pts[j] + (pts[j + 1] - pts[j]) * (t * n - j if t < 1 else 1)
            a = r.uniform(0, 2 * np.pi) if level else i * 2.4 + r.uniform(-.5, .5)
            out = np.array([np.cos(a), np.sin(a), r.uniform(.15, .8)]) * [spread, spread, 1]
            nd = d * .55 + out
            grow(q, nd / np.linalg.norm(nd), length * r.uniform(.5, .72), rr[j] * .6, level + 1)
        grow(pts[-1], d, length * .6, rr[-1], level + 1)

    d0 = np.array([lean[0], lean[1], 1.0])
    grow(base, d0 / np.linalg.norm(d0), height * .5, height * trunk, 0)
    tips = np.array(tips)
    c = tips[r.integers(0, len(tips), count)] + r.normal(size=(count, 3)) * leaf_size * 2.2 * clump * 2
    leaves(mm, c, leaf_size, m_leaf)
    return c


def bush(mm, centre, size, m_leaf, m_bark=None, leaf_size=.05, count=5000, seed_=0):
    r = np.random.default_rng(seed_)
    k = 14
    c = r.normal(size=(k, 3)) * .38
    c[:, 2] = np.abs(c[:, 2]) * .9
    p = c[r.integers(0, k, count)] + r.normal(size=(count, 3)) * .17
    p[:, 2] = np.abs(p[:, 2])
    p = p * size + centre
    if m_bark:
        for i in range(9):
            q = c[i] * size + centre
            mm.tube([centre, (np.array(centre) * .45 + q * .55) + [0, 0, .1 * size[2]], q], [.012, .009, .004], m_bark, 6)
    return leaves(mm, p, leaf_size, m_leaf)


def grass(mm, xy, z, m, h=.25, w=.007, bend=.5, wind=(.3, 0)):
    """Blades at points."""
    n = len(xy)
    hh = h * RNG.uniform(.45, 1.25, n)
    a = RNG.uniform(0, 2 * np.pi, n)
    side = np.stack([np.cos(a), np.sin(a), 0 * a], -1) * w * RNG.uniform(.7, 1.3, n)[:, None]
    d = np.stack([RNG.normal(size=n) * bend + wind[0], RNG.normal(size=n) * bend + wind[1], 0 * a], -1) * hh[:, None]
    b = np.c_[xy, z]
    up = np.array([0, 0, 1.0])
    v = np.stack([b - side, b + side, b + d * .22 + up * hh[:, None] * .5 - side * .8, b + d * .22 + up * hh[:, None] * .5 + side * .8,
                  b + d * .8 + up * hh[:, None] * .92], 1).reshape(-1, 3)
    i = np.arange(n)[:, None] * 5
    return mm.add(v, [i + [0, 1, 3, 2], i + [2, 3, 4]], v, m)


def scatter(n, x, y, keep=None):
    p = np.c_[RNG.uniform(*x, n), RNG.uniform(*y, n)]
    return p[keep(p[:, 0], p[:, 1])] if keep else p


def tiles(mm, T, width, length, m, tw=.2, tl=.26, thick=.018, slip=.012, tilt=5, curved=False):
    """Rows of loose roof tiles on the plane x (across) by -y (down the slope), top edge at y = 0."""
    rows, cols = int(length / (tl * .72)), int(width / tw)
    for i in range(rows, -1, -1):
        for j in range(cols + (i % 2)):
            x = -width / 2 + (j + .5 - (i % 2) * .5) * tw
            if abs(x) > width / 2 - tw * .1:
                continue
            t = T @ at(x + RNG.normal() * slip * .3, -(i * tl * .72 + tl / 2) + RNG.normal() * slip, .02 + RNG.normal() * .003) \
                @ rot(x=-tilt + RNG.normal() * 1.2, z=RNG.normal() * 1.3, y=RNG.normal() * 1.2)
            if curved:
                a = np.radians(np.linspace(15, 165, 7))
                o = np.c_[tw * .52 * np.cos(a), tw * .3 * np.sin(a)]
                inn = o * .85
                p = np.r_[o, inn[::-1]]
                mm.plate(p, tl, m, t @ rot(x=90))
            else:
                mm.box((tw * .95, tl, thick), m, t)
    return mm


def planks(mm, T, width, height, m, w=.14, thick=.025, gap=.004, vertical=True, jitter=.003):
    """Boards side by side in x (width) by z (height), front towards -y."""
    span, run = (width, height) if vertical else (height, width)
    n = max(1, round(span / w))
    w = span / n
    for i in range(n):
        o = -span / 2 + (i + .5) * w
        size = (w - gap, thick, run) if vertical else (run, thick, w - gap)
        p = at(o, RNG.normal() * jitter, height / 2) if vertical else at(0, RNG.normal() * jitter, o + height / 2)
        mm.box(size, m, T @ p)
    return mm


def rope(mm, pts, r, m, twist=14):
    """Three strands."""
    p = np.asarray(pts, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.arange(0, s[-1], r * 1.1)
    p = np.stack([np.interp(q, s, p[:, k]) for k in range(3)], -1)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    ref = np.array([0, 1.0, 0]) if abs(t[len(t) // 2][1]) < .8 else np.array([1.0, 0, 0])
    u = np.cross(t, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(t, u)
    for k in range(3):
        a = q / r / twist * 2 * np.pi + k * 2 * np.pi / 3
        mm.tube(p + r * .52 * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w), r * .56, m, 6)
    return mm


# -- light and sky -------------------------------------------------------------------------------
def sun(elevation, azimuth, strength=4.0, colour="#fff0d8", soft=1.0):
    l = bpy.data.lights.new("sun", "SUN")
    l.energy, l.color, l.angle = strength, lin(colour), math.radians(soft)
    o = bpy.data.objects.new("sun", l)
    o.rotation_euler = Euler((math.radians(90 - elevation), 0, math.radians(azimuth)))
    bpy.context.scene.collection.objects.link(o)
    return o


def area(loc, target, size, power, colour="#ffffff", spread=180):
    l = bpy.data.lights.new("area", "AREA")
    l.energy, l.color, l.shape = power, lin(colour), "RECTANGLE"
    l.size, l.size_y, l.spread = *size, math.radians(spread)
    o = bpy.data.objects.new("area", l)
    o.matrix_world = look(loc, target) @ rot(x=180)
    bpy.context.scene.collection.objects.link(o)
    return o


def lamp(loc, power, colour="#ffd2a0", r=.05):
    l = bpy.data.lights.new("lamp", "POINT")
    l.energy, l.color, l.shadow_soft_size = power, lin(colour), r
    o = bpy.data.objects.new("lamp", l)
    o.location = loc
    bpy.context.scene.collection.objects.link(o)
    return o


def sky(top="#3f74b5", low="#cfdce6", cloud=.5, light=1.0, cloud_colour="#ffffff", shade="#8e98a6", scale=1.6, seed_=0.0):
    """Gradient sky with broken clouds; also the soft light of the scene."""
    w = bpy.data.worlds.new("sky")
    bpy.context.scene.world = w
    w.use_nodes = True
    g = G.__new__(G)
    g.t = w.node_tree
    g.t.nodes.clear()
    v = g.node("TexCoord", 0)
    z = g.node("SeparateXYZ", 2, Vector=v)
    col = g.ramp(g.math("ADD", g.math("MULTIPLY", z, 1.0), .02), [(0, lin(low)), (.12, mul(lin(low), .9)), (.55, lin(top)), (1, mul(lin(top), .7))])
    if cloud:
        d = g.math("ADD", g.math("MAXIMUM", z, 0.0), .13)
        p = g.node("CombineXYZ", X=g.math("DIVIDE", g.node("SeparateXYZ", 0, Vector=v), d),
                   Y=g.math("DIVIDE", g.node("SeparateXYZ", 1, Vector=v), d), Z=seed_)
        n = g.noise(p, scale, 9, .58, .25)
        n2 = g.noise(g.node("VectorMath", props={"operation": "ADD"}, i0=p, i1=(.09, .06, 0)), scale, 9, .58, .25)
        f = g.ramp(n, [(.62 - cloud * .25, 0.), (.78 - cloud * .25, 1.)], True)
        sh = g.ramp(g.math("ADD", g.math("SUBTRACT", n, n2), .5), [(.42, lin(shade)), (.56, lin(cloud_colour))])
        f = g.math("MULTIPLY", f, g.ramp(z, [(.0, .25), (.12, 1.)]))
        col = g.mix(col, sh, f)
    b = g.node("Background", Color=col, Strength=light)
    o = g.t.nodes.new("ShaderNodeOutputWorld")
    g.t.links.new(b, o.inputs[0])


def camera(loc, target, lens=35, size=(1280, 960), shift=(0, 0)):
    c = bpy.data.cameras.new("cam")
    c.lens, c.sensor_width, c.sensor_fit = lens, 36, "HORIZONTAL"
    c.shift_x, c.shift_y = shift
    c.clip_end = 5000
    o = bpy.data.objects.new("cam", c)
    d = Vector(target) - Vector(loc)
    o.matrix_world = Matrix.Translation(loc) @ d.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    s = bpy.context.scene
    s.collection.objects.link(o)
    s.camera = o
    s.render.resolution_x, s.render.resolution_y = size
    return o
