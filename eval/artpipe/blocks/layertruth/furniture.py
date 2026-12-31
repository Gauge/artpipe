"""Rooms and furniture shared by the indoor scenes. Lengths in metres; rooms run along +y away from the camera."""
import math

import numpy as np

import kit as k
from kit import M, at, look, rot


def panel_leaf(mm, w, h, t, m, T, rows=((.12, .42), (.52, .9)), cols=2, m2=None):
    """Framed door leaf standing on z = 0, front towards -y, hinge edge at x = 0."""
    f = .11 if cols > 1 else .09
    mm.box((w - .004, t * .45, h), m, T @ at(w / 2, 0, h / 2))
    zs = [0] + [z for r in rows for z in r] + [1]
    xs = np.linspace(f, w - f, cols + 1)
    for x in (f / 2, w - f / 2):
        mm.box((f, t, h), m, T @ at(x, 0, h / 2))
    for a, b in zip(zs[::2], zs[1::2]):
        mm.box((w - 2 * f, t * .98, (b - a) * h), m, T @ at(w / 2, 0, (a + b) / 2 * h))
    for (a, b) in rows:
        for i in range(1, cols):
            mm.box((f * .8, t * .98, (b - a) * h), m, T @ at(xs[i], 0, (a + b) / 2 * h))
        for i in range(cols):
            x0, x1 = xs[i] + (f * .4 if i else 0), xs[i + 1] - (f * .4 if i < cols - 1 else 0)
            for sy in (-1, 1):
                mm.box((x1 - x0 - .05, t * .3, (b - a) * h - .05), m2 or m, T @ at((x0 + x1) / 2, sy * t * .2, (a + b) / 2 * h), (1, 1))
    return mm


def knob(mm, T, m, r=.03):
    for s in (0, 180):
        mm.lathe([(.034, 0), (.034, .005), (.012, .01), (.011, .035), (r, .045), (r * 1.15, .06), (r * .8, .078), (.002, .082)], m, T @ rot(z=s) @ rot(x=90), 20)


def floorboards(x0, x1, y0, y1, m, w=.14, z=0.0):
    mm = M()
    n = int((x1 - x0) / w)
    for i in range(n):
        x = x0 + (i + .5) * w
        y = y0 - k.RNG.uniform(0, 1.6)
        while y < y1:
            L = k.RNG.uniform(1.4, 2.6)
            a, b = max(y, y0), min(y + L, y1)
            if b > a + .02:
                mm.box((w - .003, b - a - .003, .02), m, at(x, (a + b) / 2, z - .01 + k.RNG.normal() * .0006))
            y += L
    return mm


def wall(mm, p0, p1, h, m, holes=(), t=.12, base=None, z=0.0, rail=None):
    """Wall from p0 to p1 (x, y) with openings [(s0, s1, z0, z1)] along it; front to the right of the direction."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = np.linalg.norm(p1 - p0)
    a = math.degrees(math.atan2(*(p1 - p0)[::-1]))
    T = at(p0[0], p0[1], z) @ rot(z=a)

    def piece(s0, s1, z0, z1):
        if s1 - s0 > .001 and z1 - z0 > .001:
            x, zc = (s0 + s1) / 2, (z0 + z1) / 2
            v = np.array([[sx * (s1 - s0) / 2 + x, sy * t / 2 + t / 2, sz * (z1 - z0) / 2 + zc]
                          for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
            f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
            mm.add(v, [f], v[:, [0, 2, 1]], m, T)
    s = -t
    for s0, s1, z0, z1 in sorted(holes):
        piece(s, s0, 0, h)
        piece(s0, s1, 0, z0)
        piece(s0, s1, z1, h)
        if base and z0 > .2:
            mm.box((s1 - s0, .018, .16), base, T @ at((s0 + s1) / 2, -.009, .08))
        s = s1
    piece(s, L + t, 0, h)
    if base:
        s = 0
        for s0, s1, z0, z1 in sorted(holes) + [(L, L, 0, 0)]:
            if s0 - s > .01:
                mm.box((s0 - s, .018, .16), base, T @ at((s + s0) / 2, -.009, .08))
                mm.box((s0 - s, .026, .02), base, T @ at((s + s0) / 2, -.013, .165))
            s = s1
    return T


def frame(mm, T, s0, s1, z0, z1, m, w=.09, d=.03, depth=.12, sill=False):
    """Casing round an opening of `wall`."""
    c, h = (s0 + s1) / 2, z1 - z0
    for x in (s0 - w / 2, s1 + w / 2):
        mm.box((w, d, h + (w if not sill else 0)), m, T @ at(x, -d / 2, z0 + h / 2 + (w / 2 if not sill else 0)))
        mm.box((w * .3, d * 1.5, h + (w if not sill else 0)), m, T @ at(x + (-w * .35 if x < c else w * .35), -d * .75, z0 + h / 2 + (w / 2 if not sill else 0)))
    mm.box((s1 - s0 + 2 * w + .03, d * 1.25, w), m, T @ at(c, -d * .62, z1 + w / 2))
    mm.box((s1 - s0 + 2 * w + .07, d * 2, w * .25), m, T @ at(c, -d, z1 + w * 1.1))
    e = .02  # the lining runs on under the casing, or the rounded edges leave a crack
    for x, o in ((s0 + .012, -e / 2), (s1 - .012, e / 2)):
        mm.box((.024 + e, depth + e, h), m, T @ at(x + o, depth / 2 - e / 2, z0 + h / 2))
    mm.box((s1 - s0 + e, depth + e, .024 + e), m, T @ at(c, depth / 2 - e / 2, z1 - .012 + e / 2))
    if sill:
        mm.box((s1 - s0 + 2 * w + .08, .16, .035), m, T @ at(c, -.05, z0 - .017))
        mm.box((s1 - s0 + 2 * w, .03, .09), m, T @ at(c, -.015, z0 - .08))


def sash(mm, T, s0, s1, z0, z1, m, cols=2, rows=3, y=.05, bar=.03):
    c = (s0 + s1) / 2
    for x in (s0 + .05, s1 - .05):
        mm.box((.055, .045, z1 - z0 - .05), m, T @ at(x, y, (z0 + z1) / 2))
    for z in (z0 + .055, z1 - .05):
        mm.box((s1 - s0 - .05, .045, .06), m, T @ at(c, y, z))
    for i in range(1, cols):
        mm.box((bar, .035, z1 - z0 - .1), m, T @ at(s0 + (s1 - s0) * i / cols, y, (z0 + z1) / 2))
    for i in range(1, rows):
        mm.box((s1 - s0 - .1, .035, bar), m, T @ at(c, y, z0 + (z1 - z0) * i / rows))


def armchair(name, T, cl, wd, wide=.8):
    """Upholstered chair facing -y: returns (frame, seat cushion, back cushion)."""
    f = M(T)
    for sx in (-1, 1):
        f.box((.13, .72, .34), cl, at(sx * (wide / 2 - .065), .02, .38))
        f.rod((sx * (wide / 2 - .065), -.36, .575), (sx * (wide / 2 - .065), .38, .575), .085, cl, 20)
        for y in (-.3, .34):
            f.lathe([(.016, 0), (.022, .05), (.032, .13), (.036, .2)], wd, at(sx * (wide / 2 - .07), y, 0), 14)
    f.box((wide - .2, .68, .2), cl, at(0, .02, .27))
    f.box((wide - .06, .17, .62), cl, at(0, .37, .66) @ rot(x=-9))
    f.rod((-wide / 2 + .06, .44, .99), (wide / 2 - .06, .44, .99), .085, cl, 20)
    n = 15
    for i in range(n):
        f.ball(.009, k.metal("#a98742", .3), at(-wide / 2 + .06 + (wide - .12) * i / (n - 1), -.345, .19), 8)
    frm = f.obj(name, .03, 50, seg=4)
    s = M(T)
    puff(s, (wide - .27, .6, .17), cl, at(0, -.03, .44))
    seat = s.obj(name + "_seat", smooth=180)
    b = M(T)
    puff(b, (wide - .28, .46, .19), cl, at(0, .2, .72) @ rot(x=78))
    return frm, seat, b.obj(name + "_back", smooth=180)


def puff(mm, size, m, T, n=26, corner=5.0):
    """Stuffed cushion."""
    x, y, z = (s / 2 for s in size)
    u = np.linspace(-1, 1, n)
    U, V = np.meshgrid(u, u)
    r = (np.abs(U) ** corner + np.abs(V) ** corner)
    h = np.sqrt(np.clip(1 - r, 0, 1)) ** .55
    sag = 1 + .05 * k.fbm(U * x * 9, V * y * 9, 1.2, 3, 4)
    for s in (1, -1):
        v = np.stack([U * x * (1 - .05 * V ** 2), V * y * (1 - .05 * U ** 2), s * h * z * sag], -1).reshape(-1, 3)
        i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None]).ravel()
        q = np.stack([i, i + 1, i + n + 1, i + n], -1)
        mm.add(v, [q if s > 0 else q[:, ::-1]], v, m, T)
    a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    e = 2 / corner
    c = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e
    d = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e
    mm.tube(np.c_[c * x * (1 - .05 * d ** 2), d * y * (1 - .05 * c ** 2), 0 * a], .007, m, 8, True, T)
    return mm


def books(mm, x0, x1, y, z, h=.26, depth=.17, T=None, lean=True):
    cols = ["#6d2e28", "#2f4a3c", "#28425e", "#8a6a34", "#5a4a3e", "#a89878", "#3a2c44", "#94512f"]
    x = x0
    while x < x1 - .05:
        t, hh = k.RNG.uniform(.018, .05), h * k.RNG.uniform(.72, 1)
        b = (T or at()) @ at(x + t / 2, y + k.RNG.uniform(0, .02), z)
        c = k.cloth(cols[k.RNG.integers(len(cols))], 900, .7, sheen=0)
        mm.box((t, depth, hh), c, b @ at(0, 0, hh / 2))
        mm.box((t * .7, depth * .98, hh * .96), k.plaster("#d8cba8", .1, 0), b @ at(0, .006, hh / 2 + .004))
        for zz in (.16, .82):
            mm.box((t * 1.04, .004, .006), k.metal("#b8975a", .35), b @ at(0, -depth / 2 - .001, hh * zz))
        x += t + .001
        if k.RNG.uniform() < .06:
            x += .04


def table(name, T, w, d, h, m, leg=.055, apron=.1, round_=False, turned=True):
    f = M(T)
    if round_:
        f.lathe([(w / 2 - .02, 0), (w / 2, .01), (w / 2, .025), (w / 2 - .012, .035)], m, at(0, 0, h - .035), 56)
        f.lathe([(.05, .05), (.045, .12), (.07, .2), (.04, .3), (.035, h - .16), (.06, h - .08), (.09, h - .035)], m, n=24)
        for a in (30, 150, 270):
            f.tube([rot(z=a) @ k.Vector(p) for p in ((.03, 0, .16), (.14, 0, .13), (.26, 0, .05), (.34, 0, .02))], [.026, .026, .022, .02], m, 10)
        return f.obj(name, .003, 40)
    n = max(2, round(d / .17))
    for i in range(n):
        f.box((w, d / n - .002, .03), m, at(0, -d / 2 + (i + .5) * d / n, h - .015))
    for sx in (-1, 1):
        f.box((.022, d - .16, apron), m, at(sx * (w / 2 - .07), 0, h - .03 - apron / 2))
        for sy in (-1, 1):
            p = at(sx * (w / 2 - .07), sy * (d / 2 - .07), 0)
            f.box((leg, leg, apron + .04), m, p @ at(0, 0, h - .03 - (apron + .04) / 2))
            top = h - .07 - apron
            if turned:
                f.lathe([(leg * .32, 0), (leg * .42, .03), (leg * .3, .08), (leg * .36, .12), (leg * .5, top * .6), (leg * .38, top * .86), (leg * .52, top * .9), (leg * .4, top)], m, p, 18)
            else:
                f.box((leg, leg, top), m, p @ at(0, 0, top / 2))
    for sy in (-1, 1):
        f.box((w - .16, .022, apron), m, at(0, sy * (d / 2 - .07), h - .03 - apron / 2))
    return f.obj(name, .004, 40)


def pot_plant(name, T, m_pot, m_leaf, size=.8, seed=0, leafs=16):
    """Pot and a plant with long arching leaves; returns (pot, plant)."""
    p = M(T)
    p.lathe([(.1, 0), (.12, .02), (.15, .22), (.165, .23), (.165, .27), (.145, .27), (.14, .23), (.02, .225)], m_pot, n=36, caps=False)
    p.lathe([(.138, .225), (.09, .235), (.01, .24)], k.ground("soil", "#33261a", "#40301f", "#2a1e14"), n=24, caps=False)
    r = np.random.default_rng(seed)
    q = M(T)
    for i in range(leafs):
        a, L = i * 2.4 + r.uniform(-.3, .3), size * r.uniform(.6, 1.1)
        lift = r.uniform(.5, 1.25)
        t = np.linspace(0, 1, 14)
        rad = L * .62 * t ** 1.15 / lift
        z = .23 + L * (lift * t - .75 * t ** 2.4)
        wd = .055 * np.sin(np.pi * np.clip(t * .93 + .06, 0, 1)) ** .75 * (L / .6)
        d, s = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        rows = []
        for j in (-1, -.5, 0, .5, 1):
            rows.append(np.c_[rad[:, None] * d + (wd * j)[:, None] * s, z - wd * abs(j) * -.35])
        v = np.concatenate(rows)
        n = len(t)
        ii = (np.arange(4)[:, None] * n + np.arange(n - 1)[None]).ravel()
        q.add(v, [np.stack([ii, ii + 1, ii + n + 1, ii + n], -1)], v * 1.0, m_leaf)
    return p.obj(name + "_pot", .002, 40), q.obj(name, smooth=180)


def picture_frame(name, T, w, h, m, fill, mat=.04):
    f = M(T)
    for sx in (-1, 1):
        f.box((.045, .03, h + .09), m, at(sx * (w / 2 + .022), -.015, 0))
    for sz in (-1, 1):
        f.box((w, .03, .045), m, at(0, -.015, sz * (h / 2 + .022)))
    f.box((w, .01, h), k.plaster("#ded5c0", 0, 0), at(0, -.005, 0))
    if mat:
        f.box((w - 2 * mat, .004, h - 2 * mat), fill, at(0, -.012, 0))
    return f.obj(name, .004)


def rug(name, T, w, d, a="#7a2f2a", b="#c9a66b"):
    r = M(T)
    n = 60
    fn = lambda u, v: ((u - .5) * w, (v - .5) * d, .012 + .004 * k.fbm(u * w, v * d, .7, 2, 3))
    r.grid(fn, n, n, k.cloth(a, 700, .95, "ornament", b, 11), size=(w, d))
    e = k.cloth(b, 700, .95)
    for s in (-1, 1):
        r.box((w, .06, .012), e, at(0, s * (d / 2 - .11), .013))
        r.box((.06, d, .012), e, at(s * (w / 2 - .11), 0, .013))
        for x in np.arange(-w / 2 + .01, w / 2, .022):
            r.rod((x, s * d / 2, .008), (x + k.RNG.normal() * .008, s * (d / 2 + .06), .003), .003, e, 5)
    return r.obj(name, solid=0, smooth=60)


def clock(name, T, m, movement=True):
    """Wall clock with pendulum, front to -y. Returns dict of objects and the two turning places."""
    c = M(T)
    c.box((.34, .13, .98), m, at(0, .0, 0))
    c.plate([(-.22, 0), (.22, 0), (.17, .07), (.06, .1), (0, .17), (-.06, .1), (-.17, .07)], .15, m, at(0, 0, .49) @ rot(x=90))
    c.box((.4, .17, .035), m, at(0, 0, .49))
    c.box((.4, .17, .035), m, at(0, 0, -.49))
    for x in (-1, 1):
        c.lathe([(.012, -.42), (.02, -.4), (.012, -.36), (.016, 0), (.012, .36), (.02, .4), (.012, .42)], m, at(x * .15, -.075, 0), 14)
        c.lathe([(.002, -.62), (.022, -.58), (.018, -.52), (.03, -.505)], m, at(x * .12, 0, 0), 14)
    c.plate([(-.17, 0), (.17, 0), (.06, -.13), (0, -.17), (-.06, -.13)], .09, m, at(0, 0, -.5) @ rot(x=90))
    c.box((.27, .01, .5), k.wood("#2c1c12"), at(0, -.066, -.2))
    c.cyl(.135, .012, k.metal("#b48f4a", .3), at(0, -.063, .27) @ rot(x=90), 48)
    c.cyl(.12, .012, k.ceramic("#efe6d0"), at(0, -.067, .27) @ rot(x=90), 48)
    ink = k.paint("#1c1a18", 0, rough=.5)
    for i in range(60):
        big = i % 5 == 0
        c.box((.007 if big else .0022, .002, .022 if big else .007), ink, at(0, -.0795, .27) @ rot(y=i * 6) @ at(0, 0, .098 if big else .108))
    case = c.obj(name, .004)
    out = {"case": case}
    hc = (T @ at(0, -.083, .27)).translation
    for nm, L, w, a in (("hour_hand", .062, .008, 300), ("minute_hand", .095, .005, 50)):
        h = M(T @ at(0, -.082 - (.003 if L > .07 else 0), .27) @ rot(y=a))
        h.plate([(-w * .5, -.02), (w * .5, -.02), (w, L * .6), (0, L), (-w, L * .6)], .002, ink, rot(x=90))
        h.cyl(.008, .003, ink, rot(x=90) @ at(0, 0, -.001), 14)
        out[nm] = h.obj(name + "_" + nm)
    pp = (T @ at(0, -.082, .05)).translation
    p = M(T @ at(0, -.082, .05) @ rot(y=7))
    br = k.metal("#c49a48", .25)
    p.box((.009, .003, .4), br, at(0, 0, -.2))
    p.lathe([(.002, -.008), (.05, -.006), (.056, 0), (.05, .006), (.002, .008)], br, at(0, 0, -.4) @ rot(x=90), 36)
    out["pendulum"] = p.obj(name + "_pendulum", .0008)
    n = (T.to_3x3() @ k.Vector((0, -1, 0)))
    return out, hc, pp, n
