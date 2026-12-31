"""Windmill and watermill."""
import math

import numpy as np

import kit as k
from kit import M, at, look, rot
from scenes import Scene, pendulum, scene, slide, swing, turn


def hills(name, y, height, m, m_tree=None, trees=0, width=400, s=60, key=0, base=-2):
    mm = M()
    f = lambda x: height * (.55 + .5 * k.fbm(x, x * 0 + y, s * 2, 4, key))
    mm.grid(lambda u, v: ((u - .5) * width, y + v * 40, base + (f((u - .5) * width) - base) * np.sin(v * np.pi / 2)), 160, 8, m)
    if m_tree and trees:
        x = k.RNG.uniform(-width / 2, width / 2, trees)
        x = x[k.fbm(x, x * 0, 40, 3, key + 5) > -.1]
        v = k.RNG.uniform(.25, .95, len(x))
        z = base + (f(x) - base) * np.sin(v * np.pi / 2)
        n = 60
        c = np.repeat(np.c_[x, y + v * 40, z], n, 0)
        q = k.RNG.normal(size=(len(c), 3)) * .42
        h = np.repeat(k.RNG.uniform(2.5, 5.5, len(x)), n)[:, None]
        k.leaves(mm, c + q * h * [.8, .8, .7] + [0, 0, 1] * h * .8, 1.5, m_tree)
    return mm.obj(name, smooth=180)


def fence(p0, p1, m, h=1.15, step=1.9, rails=3):
    mm = M()
    p0, p1 = np.array(p0, float), np.array(p1, float)
    n = max(1, round(np.linalg.norm(p1 - p0) / step))
    pts = [p0 + (p1 - p0) * i / n + [0, 0, k.RNG.normal() * .02] for i in range(n + 1)]
    for p in pts:
        a = k.RNG.normal(size=2) * .03
        mm.beam(p - [0, 0, .2], p + [a[0], a[1], h + k.RNG.uniform(0, .12)], .11, .09, m, k.RNG.uniform(-8, 8))
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    front = np.array([d[1], -d[0], 0]) * .07
    for a, b in zip(pts, pts[1:]):
        for r in range(rails):
            z = h * (.3 + .62 * r / max(1, rails - 1))
            mm.beam(a + front - d * .12 + [0, 0, z + k.RNG.normal() * .025], b + front + d * .12 + [0, 0, z + k.RNG.normal() * .025],
                    .03, .1, m)
    return mm


@scene
def windmill():
    s = Scene("Windmill behind a tree and a fence", "photo", {"exposure": .15, "warm": .05})
    k.haze(k.lin("#c3d0da"), 420)
    k.sky("#3b70b3", "#dbe3e6", .55, 1.0, "#fff8ee", "#9aa3b0", 1.3, 4.2)
    k.sun(34, 48, 4.2, "#ffe2b4", 1.2)
    k.camera((0, 0, 1.55), (.3, 20, 4.3), 32, (1280, 960))
    s.add("sky", None, "sky", role="background")
    gm = k.ground("meadow", "#6d7a30", "#a08d4c", "#7c6a44")
    s.add("far_hills", hills("far_hills", 260, 26, k.ground("far", "#5d7038", "#8a8a50", "#5d7038"),
                             k.leaf("#3f5a26", "#5a6d2f"), 240, 460, 90, 3), "far hills", role="scene")
    s.add("near_hills", hills("near_hills", 120, 8, k.ground("nearh", "#77853a", "#b39a55", "#6b7a35"),
                              k.leaf("#46602a", "#7c7a34"), 60, 260, 50, 8), "near hills", role="scene")

    def gz(x, y):
        return .35 * k.fbm(x, y, 22, 3, 2) + np.clip((y - 6) / 60, 0, 1) * 1.6 - .1 * np.exp(-((x + 2.2 - y * .16) / 1.1) ** 2)
    path = k.G("path")
    v = path.vec((1, 1, 1), False, None)
    x, y = path.node("SeparateXYZ", 0, Vector=v), path.node("SeparateXYZ", 1, Vector=v)
    d = path.math("ABSOLUTE", path.math("ADD", x, path.math("ADD", 2.2, path.math("MULTIPLY", y, -.16))))
    d = path.math("ADD", d, path.math("MULTIPLY", path.noise(v, 1.6, 6), .9))
    grassy = path.mix(k.lin("#5f6e2a"), k.lin("#94864a"), path.ramp(path.noise(v, .35, 8), [(.38, 0.), (.62, 1.)]))
    earth = path.mix(k.lin("#a08a66"), k.lin("#6d573c"), path.noise(v, 3, 8, .7))
    fine = path.noise(v, 26, 7, .7)
    col = path.mix(earth, grassy, path.ramp(d, [(.35, 0.), (.5, 1.)]))
    col = path.mix(col, path.ramp(fine, [(.25, .4), (.7, 1.2)]), .8, "MULTIPLY")
    pm = path.out(col, .95, path.bump(fine, .7, .04))
    g = M()
    g.grid(lambda u, w: ((u - .5) * (24 + 150 * w), -1 + 125 * w ** 1.6, gz((u - .5) * (24 + 150 * w), -1 + 125 * w ** 1.6)), 220, 240, pm)
    away = lambda x, y: abs(x + 2.2 - y * .16) > .62 + .25 * k.fbm(x, y, 1.5, 2, 6)
    p = k.scatter(90000, (-9, 10), (2.5, 22), away)
    p = p[k.RNG.uniform(size=len(p)) < 5 / np.maximum(p[:, 1], 5)]
    k.grass(g, p, gz(p[:, 0], p[:, 1]), k.leaf("#6c7d2c", "#b9a04e", .35), .16, .006)
    s.add("meadow", g.obj("meadow", smooth=180), "meadow and path", role="background")

    # barn, far to the left
    b = M(at(-15.5, 52, 1.0) @ rot(z=24))
    wd = k.wood("#7a4a34", old=.35)
    b.box((9, 6, 3.4), k.plaster("#c9b994"), at(0, 0, 1.7))
    k.planks(b, at(0, -3.05, 0), 9, 3.2, wd, .3)
    b.box((2.4, .1, 2.6), k.wood("#4a3326"), at(1, -3.12, 1.3))
    rt = k.paint("#9a4e35", .1, rough=.8)
    for sd in (0, 180):
        k.tiles(b, rot(z=sd) @ at(0, 0, 6.0) @ rot(x=39), 9.8, 4.4, rt, .42, .6, .05, .02)
    b.plate([(-3, 0), (3, 0), (0, 2.5)], 9, k.wood("#6b4632"), at(0, 0, 3.4) @ rot(x=90) @ rot(y=90))
    s.add("barn", b.obj("barn"), "barn")
    row = M()
    for i in range(9):
        c = (4 + i * 5.2 + k.RNG.normal() * 1.5, 66 + k.RNG.normal() * 4, 1.4)
        k.tree(row, c, 6.5 + k.RNG.normal(), k.bark(), k.leaf("#4c6527", "#7d7c33"), .9, .4, 2600, .04, .25, 40 + i, depth=3)
    s.add("tree_row", row.obj("tree_row"), "row of trees")

    # the mill
    base = np.array([2.6, 27.0, float(gz(np.array(2.6), np.array(27.0))) - .15])
    yaw = -20
    st = k.rubble("#a59a86", 2.1, 1.6, .25)
    t = M(at(*base))
    t.lathe([(2.75, 0), (2.68, .5), (2.45, 2.2), (2.22, 4.6), (2.0, 7.2), (1.95, 7.6)], st, n=48)
    t.lathe([(2.05, 7.5), (2.18, 7.62), (2.18, 7.82), (2.02, 7.9)], k.wood("#6e5037"), n=48)
    fr = k.wood("#8a7458", old=.5)
    for zz, a in ((5.2, -14), (3.2, 22)):
        T = rot(z=yaw + a) @ at(0, -2.24 + zz * .012 - (0 if zz > 4 else .1), zz)
        t.box((.72, .3, 1.0), k.glass(), T @ at(0, .02, 0))
        for sx in (-1, 1):
            t.box((.09, .36, 1.12), fr, T @ at(sx * .38, 0, 0))
        for sz in (-1, 0, 1):
            t.box((.86, .37 if sz else .33, .09 if sz else .04), fr, T @ at(0, 0, sz * .54))
        t.box((.04, .33, 1.0), fr, T)
    D = rot(z=yaw - 8) @ at(0, -2.6, 0)
    t.box((1.36, .5, 2.35), k.wood("#3a2a20"), D @ at(0, .12, 1.17))
    for sx in (-1, 1):
        t.box((.16, .56, 2.4), fr, D @ at(sx * .68, .08, 1.2))
    t.box((1.6, .6, .18), fr, D @ at(0, .08, 2.42))
    for i in range(3):
        t.box((1.7 - i * .1, .4, .16), k.rubble("#b0a690", 4), D @ at(0, -.45 + i * .16, .06 + i * .13))
    s.add("tower", t.obj("tower", .012), "mill tower", group="windmill")
    leaf = M(at(*base) @ D)
    k.planks(leaf, at(0, -.17, .38), 1.16, 1.94, k.paint("#3f6b63", .5), .19, .06)
    for z in (.75, 1.95):
        leaf.box((1.1, .03, .09), k.metal("#33312f", rust=.4), at(0, -.215, z))
    leaf.ring(.06, .012, k.metal("#33312f", rust=.4), at(.4, -.24, 1.3) @ rot(x=80))
    axis_z = (0, 0, 1)
    hinge = (at(*base) @ D @ at(-.58, -.17, 1.3)).translation
    dn = (rot(z=yaw - 8) @ at(0, -1, 0)).translation
    s.add("mill_door", leaf.obj("mill_door", .006), "mill door", "tower", "windmill", swing(hinge, axis_z, dn, 0, 70))
    C = at(*base) @ at(0, 0, 7.85) @ rot(z=yaw)
    cap = M(C)
    sh = k.wood("#6b5a48", old=.6)
    for i in range(9):
        a0, a1 = i / 9, (i + 1) / 9
        r0, r1 = 2.25 * math.cos(a0 * 1.45), 2.25 * math.cos(a1 * 1.45)
        z0, z1 = 2.0 * math.sin(a0 * 1.45), 2.0 * math.sin(a1 * 1.45)
        n = max(8, int(r0 * 26))
        for j in range(n):
            a = 360 * (j + .5 * (i % 2)) / n
            tl = math.degrees(math.atan2(z1 - z0, r0 - r1))
            w = 2 * math.pi * r0 / n
            cap.box((w * .97, math.hypot(r0 - r1, z1 - z0) * 1.35, .035), sh,
                    rot(z=a + k.RNG.normal()) @ at(0, -(r0 + r1) / 2, (z0 + z1) / 2) @ rot(x=tl + 5 + k.RNG.normal() * 2))
    cap.ball(2.12, sh, squash=.86)
    cap.beam((0, -1.2, .75), (0, -2.75, .95), .42, .42, k.wood("#5b4634"))
    cap.box((.95, .5, .95), k.wood("#6e5037"), at(0, -2.1, .85))
    s.add("cap", cap.obj("cap", .006), "mill cap", "tower", "windmill")  # its turn would show the sails from another side
    hub = np.array((C @ at(0, -2.95, .98)).translation)
    ax = np.array((rot(z=yaw) @ at(0, -1, .13)).translation)
    ax /= np.linalg.norm(ax)
    H = look(hub, hub + ax)
    sw = k.wood("#8d7a62", old=.65)
    canvas = k.cloth("#c9b795", 180, pattern=None, fold=1.0)
    for i in range(4):
        b = M(H @ rot(z=24 + 90 * i))
        L = 6.6
        b.beam((0, .1, .02 + .1 * (i % 2)), (0, L, .02 + .1 * (i % 2)), .2, .16, sw)
        z = .1
        for j in range(17):
            y = 1.25 + j * (L - 1.4) / 16
            b.box((1.62, .045, .04), sw, at(.62, y, z) @ rot(y=9 - j * .35) @ rot(z=k.RNG.normal() * .5))
        for x in (-.16, .36, .88, 1.4):
            b.beam((x, 1.15, z + .03), (x, L - .05, z + .03), .04, .035, sw)
        if i != 2:
            top = (L - .15) if i % 2 else L * .74
            b.grid(lambda u, v: (.0 + u * 1.38, 1.3 + v * (top - 1.3) + .1 * u * np.sin(v * 9),
                                 z + .075 + .1 * np.sin(u * np.pi) * (.6 + .4 * np.sin(v * 11)) - .1 * u + .02 * np.sin(v * 40 + u * 6)), 14, 60, canvas, size=(1.4, 5))
        s.add(f"sail_{i + 1}", b.obj(f"sail_{i + 1}", .004), f"sail {i + 1}", "hub", ("windmill", "sails"))
    s.twins([f"sail_{i}" for i in range(1, 5)], 90)
    h = M(H)
    h.cyl(.3, .42, k.metal("#4a4742", rust=.5), at(0, 0, -.14), 20)
    h.cyl(.16, .2, k.metal("#4a4742", rust=.5), at(0, 0, .26), 16, .08)
    for a in range(0, 360, 90):
        h.box((.3, .95, .1), k.metal("#4a4742", rust=.5), rot(z=24 + a) @ at(0, .45, .17))
    s.add("hub", h.obj("hub", .015), "hub", "cap", ("windmill", "sails"), turn(hub, ax))

    # hay cart half behind the tree
    cz = float(gz(np.array(-3.6), np.array(15.5)))
    CT = at(-3.7, 15.5, cz) @ rot(z=28)
    cw = k.wood("#86684a", old=.45)
    c = M(CT)
    k.planks(c, at(0, 0, .82) @ rot(x=90) @ at(0, 0, -.7), 2.5, 1.4, cw, .17)
    for sy in (-1, 1):
        for zz in (.98, 1.17, 1.36):
            c.box((2.55, .035, .11), cw, at(0, sy * .72, zz))
        for x in (-1.2, -.4, .4, 1.2):
            c.box((.07, .07, .68), cw, at(x, sy * .67, 1.13))
        c.beam((1.1, sy * .45, .75), (3.0, sy * .42, .18), .09, .08, cw)
    c.rod((0, -.86, .58), (0, .86, .58), .05, k.metal("#3b3936", rust=.5))
    c.box((.2, 1.3, .18), cw, at(0, 0, .7))
    s.add("cart_body", c.obj("cart_body", .006), "hay cart", group="cart")
    hay = M(CT)
    n = 26000
    a = k.RNG.normal(size=(n, 3)) * [.52, .32, .28]
    a = a[(abs(a[:, 0]) < 1.2) & (abs(a[:, 1]) < .75)]
    a[:, 2] = np.abs(a[:, 2]) * (1 - .5 * (a[:, 0] / 1.3) ** 2) + 1.0
    k.leaves(hay, a, .22, k.leaf("#b3944a", "#d8c078", .3), .1, .06)
    hay.ball(.62, k.cloth("#a08440"), at(0, 0, 1.05) @ rot(z=0), 24, .75)
    s.add("hay", hay.obj("hay", smooth=180), "hay", "cart_body", "cart")
    for nm, sy in (("wheel_far", 1), ("wheel_near", -1)):
        w = M(CT @ at(0, sy * .84, .58) @ rot(x=90))
        wheel(w, .58, cw, k.metal("#3b3936", rust=.5), 12)
        q = CT @ at(0, sy * .84, .58)
        s.add(nm, w.obj(nm, .004), "far cart wheel" if sy > 0 else "near cart wheel", "cart_body", "cart",
              turn(q.translation, (rot(z=28) @ at(0, -1, 0)).translation))

    # oak in front of the mill, fence, front grass
    o = M()
    tz = float(gz(np.array(-1.35), np.array(11.0)))
    k.tree(o, (5.4, 12.2, float(gz(np.array(5.4), np.array(12.2))) - .1), 6.6, k.bark("#5b4c3d"), k.leaf("#55702a", "#a8983c"), 1.0, .15, 26000, .035, .3, 5, (-.12, 0))
    s.add("tree", o.obj("tree"), "tree in front of the mill")
    f = fence((-7.5, 8.4, gz(np.array(-7.5), np.array(8.4))), (-2.0, 8.0, gz(np.array(-2.0), np.array(8.0))), k.wood("#8c7a63", old=.8))
    s.add("fence_left", f.obj("fence_left", .008), "fence, left of the path", group="fence")
    f = fence((.2, 7.7, gz(np.array(.2), np.array(7.7))), (7.6, 7.0, gz(np.array(7.6), np.array(7.0))), k.wood("#8c7a63", old=.8))
    s.add("fence_right", f.obj("fence_right", .008), "fence, right of the path", group="fence")
    gg = M()
    p = k.scatter(9000, (-4, 4), (2.6, 4.2), lambda x, y: k.fbm(x, y, 1.6, 3, 4) + abs(x) * .28 > .42)
    k.grass(gg, p, gz(p[:, 0], p[:, 1]) - .02, k.leaf("#71832e", "#c7ad5a", .4), .52, .0055, .35)
    q = p[k.RNG.integers(0, len(p), 70)]
    h = k.RNG.uniform(.35, .62, len(q))
    for (x, y), hh in zip(q, h):
        z = float(gz(np.array(x), np.array(y)))
        e = np.array([x + k.RNG.normal() * .05 + .05, y, z + hh])
        gg.tube([(x, y, z), (x + .01, y, z + hh * .5), e], .0025, k.leaf("#6c7d2c", "#7c8d3c"), 5)
        for a in np.arange(8) * 45:
            gg.plate([(0, .004), (.02, .012), (.034, 0), (.02, -.012)], .001, k.paint("#d8483a", 0, rough=.7), at(*e) @ rot(x=25, z=0) @ rot(z=a) @ rot(y=-25))
        gg.ball(.009, k.paint("#2d2620", 0), at(*e), 8)
    s.add("front_grass", gg.obj("front_grass", smooth=180), "grass and poppies in front")
    return s


def wheel(w, R, m, iron, spokes=12, rim=.07, deep=.07):
    """Cart wheel in x/y about the origin, axis z."""
    n = spokes // 2
    for i in range(n):
        a = np.radians(np.linspace(i * 360 / n + .6, (i + 1) * 360 / n - .6, 9))
        p = np.r_[np.c_[np.cos(a), np.sin(a)] * R, (np.c_[np.cos(a), np.sin(a)] * (R - rim))[::-1]]
        w.plate(p, deep, m)
    w.lathe([(R, -deep / 2 - .004), (R + .012, -deep / 2 - .004), (R + .012, deep / 2 + .004), (R, deep / 2 + .004), (R, -deep / 2 - .004)], iron, n=64, caps=False)
    for i in range(spokes):
        a = i * 2 * math.pi / spokes
        d = np.array([math.cos(a), math.sin(a), 0])
        w.rod(d * .07, d * (R - rim * .7), .021, m, 8, .016)
    w.lathe([(.05, -.13), (.085, -.12), (.1, -.03), (.1, .03), (.08, .13), (.045, .15), (.02, .15)], m, n=24)
    w.cyl(.05, .05, iron, at(0, 0, .13), 16)


def house(b, T, w, d, h, roof, wall_m, tile_m, over=.35, tiles=(.24, .32), timber=None, gable_m=None):
    """Plain house on z = 0 with a tiled gable roof; ridge along x, front towards -y."""
    b.box((w, d, h), wall_m, T @ at(0, 0, h / 2))
    b.plate([(-d / 2, 0), (d / 2, 0), (0, roof)], w, gable_m or wall_m, T @ at(0, 0, h) @ rot(x=90) @ rot(y=90))
    sl = math.degrees(math.atan2(roof, d / 2))
    L = math.hypot(roof, d / 2) + over
    for sd in (0, 180):
        b.box((w + 2 * over, L, .05), k.wood("#4a382a"), T @ rot(z=sd) @ at(0, 0, h + roof) @ rot(x=sl) @ at(0, -L / 2, 0))
        k.tiles(b, T @ rot(z=sd) @ at(0, 0, h + roof + .04) @ rot(x=sl), w + 2 * over, L, tile_m, *tiles, curved=False)
    n = int((w + 2 * over) / .3)
    for i in range(n):
        b.cyl(.1, .32, tile_m, T @ at(-w / 2 - over + (i + .5) * (w + 2 * over) / n - .16, 0, h + roof + .05) @ rot(y=88), 10)
    if timber:
        y = -d / 2 - .02
        for x in np.linspace(-w / 2 + .08, w / 2 - .08, max(3, round(w / 1.1))):
            b.box((.15, .1, h), timber, T @ at(x, y, h / 2))
        for z in (.08, h * .52, h - .08):
            b.box((w, .11, .15), timber, T @ at(0, y - .005, z))


def win(b, T, w=.8, h=1.1, fr=None, cols=2, rows=3, shutters=None, pane=None):
    fr = fr or k.paint("#e4dcc8", .3)
    b.box((w, .1, h), pane or k.glass(), T @ at(0, .03, 0))
    for sx in (-1, 1):
        b.box((.08, .14, h + .1), fr, T @ at(sx * w / 2, 0, 0))
        if shutters:
            b.box((w * .52, .05, h + .06), shutters, T @ at(sx * (w * .5 + w * .3), -.05, 0))
            for z in (-.3, .3):
                b.box((w * .5, .03, .08), shutters, T @ at(sx * (w * .5 + w * .3), -.085, z * h))
    for sz in (-1, 1):
        b.box((w + .1, .14, .08), fr, T @ at(0, 0, sz * h / 2))
    for i in range(1, cols):
        b.box((.035, .13, h), fr, T @ at(-w / 2 + w * i / cols, 0, 0))
    for i in range(1, rows):
        b.box((w, .13, .035), fr, T @ at(0, 0, -h / 2 + h * i / rows))
    b.box((w + .24, .24, .06), fr, T @ at(0, -.05, -h / 2 - .06))


@scene
def watermill():
    s = Scene("Watermill by a stream", "painted", {"exposure": .15, "warm": .06, "sat": 1.15, "brush": {"size": 3.6, "relief_amount": .013}, "brushes": {"reeds": {"size": 1.8}, "tree": {"size": 2.6}, "bridge": {"size": 2.4}}})
    k.haze(k.lin("#cdd6d3"), 240)
    k.sky("#5b8fc4", "#e9e4d4", .6, 1.0, "#fff4e2", "#a9adb5", 1.5, 7.7)
    k.sun(38, -50, 4.0, "#ffe4b8", 1.5)
    k.camera((-1.5, -.6, 2.3), (.2, 12, 2.25), 30, (1280, 960))
    s.add("sky", None, "sky", role="scene")
    s.add("hills", hills("hills", 90, 14, k.ground("wm_far", "#6d7f42", "#93924f", "#5d7038"), k.leaf("#4a6630", "#8d8a3c"), 130, 260, 60, 4, -1), "wooded hills", role="scene")
    # stream runs from the right behind the wheel to the front left
    sx = lambda y: -1.6 - .35 * (y - 3) * .0 + 1.2 * np.sin(y * .16 + .4) - .9
    bank = lambda x, y: np.clip((np.abs(x - sx(y)) - 1.35) / .75, 0, 1)
    gz = lambda x, y: -.55 + .95 * bank(x, y) ** .7 + .1 * k.fbm(x, y, 5, 3, 3) * bank(x, y) + np.clip(y - 16, 0, 40) * .03
    g = M()
    g.grid(lambda u, v: ((u - .5) * (14 + 90 * v), -1 + 70 * v ** 1.7, gz((u - .5) * (14 + 90 * v), -1 + 70 * v ** 1.7)), 260, 220,
           k.ground("wm", "#66792f", "#97894a", "#75613f"))
    p = k.scatter(60000, (-9, 9), (1.5, 18), lambda x, y: bank(x, y) > .75)
    p = p[k.RNG.uniform(size=len(p)) < 4 / np.maximum(p[:, 1], 4)]
    k.grass(g, p, gz(p[:, 0], p[:, 1]), k.leaf("#6f8230", "#aa9a48", .35), .17, .008)
    s.add("meadow", g.obj("meadow", smooth=180), "meadow and banks", role="scene")
    w = M()
    w.grid(lambda u, v: (sx(-1 + 60 * v) + (u - .5) * 3.9, -1 + 60 * v, -.2 + 0 * u), 30, 200, k.water("#3c5a52", 1.1, .35, (1, .45, 1)))
    s.add("stream", w.obj("stream", smooth=180), "stream", role="scene")
    st, tm = k.rubble("#a39882", 1.9, 1.5, .35), k.wood("#5a4230", old=.2)
    rt = k.paint("#8c4a34", .15, rough=.85)
    B = at(3.3, 13.2, .3) @ rot(z=-9)
    b = M(B)
    b.box((7.2, 5.2, 2.6), st, at(0, 0, 1.0))
    house(b, at(0, 0, 2.3), 7.0, 5.0, 2.3, 2.3, k.plaster("#d9c9a4", .4), rt, .5, timber=tm)
    for x in (-1.9, .2, 2.3):
        win(b, at(x, -2.56, 3.45), .75, .95, shutters=k.paint("#4c6b58", .5))
    win(b, at(1.0, -2.62, 1.25), .7, .8, k.wood("#6d533a"))
    b.box((.8, .8, 1.6), k.brick("#8b5440"), at(1.8, .6, 6.9))
    b.box((.95, .95, .14), k.rubble("#8f887b", 5), at(1.8, .6, 7.7))
    s.add("mill_house", b.obj("mill_house", .012), "mill house", group="watermill")
    D = B @ at(2.5, -2.62, -.05)
    f = M(D)
    fr = k.wood("#7a6248", old=.4)
    f.box((1.0, .1, 2.0), k.wood("#1f1610"), at(0, .02, 1.0))
    for a in (-1, 1):
        f.box((.13, .2, 2.05), fr, at(a * .55, -.02, 1.02))
    f.box((1.3, .22, .16), fr, at(0, -.02, 2.1))
    f.box((1.4, .5, .14), k.rubble("#a39882", 4), at(0, -.25, .03))
    s.add("mill_door_frame", f.obj("mill_door_frame", .01), "mill door frame", "mill_house", "watermill")
    L = D @ at(-.48, -.07, .1) @ rot(z=-35)
    d = M(L)
    k.planks(d, at(.48, 0, 0), .95, 1.88, k.paint("#6d3b2c", .45), .16, .05)
    for z in (.35, 1.5):
        d.box((.85, .03, .07), k.metal("#2f2d2b", rust=.5), at(.45, -.04, z))
    s.add("mill_door", d.obj("mill_door", .005), "mill door", "mill_door_frame", "watermill",
          swing((L @ at(0, 0, .95)).translation, (0, 0, 1), L.to_3x3() @ k.Vector((0, -1, 0)), -40, 33))
    # wheel on the left wall
    c = np.array([-2.05, 11.6, 1.55])
    yaw = 24
    W0 = at(*c) @ rot(z=yaw) @ rot(x=90)
    ax = np.array((W0.to_3x3() @ k.Vector((0, 0, 1))))
    wm = k.wood("#6f5a41", old=.35)
    wet = k.wood("#4a3b2a", .3)
    R = 1.95
    sp = M(W0)
    for z in (-.42, .42):
        for i in range(8):
            q = np.array([math.cos(i * math.pi / 4 + .2), math.sin(i * math.pi / 4 + .2), 0])
            sp.beam(q * .12 + [0, 0, z], q * (R - .1) + [0, 0, z], .13, .08, wm)
    s.add("wheel_spokes", sp.obj("wheel_spokes", .008), "spokes of the water wheel", "axle", ("watermill", "water_wheel"), turn(c, ax))
    rm = M(W0)
    for z in (-.42, .42):
        for i in range(12):
            a = np.radians(np.linspace(i * 30 + .5, i * 30 + 29.5, 7))
            rm.plate(np.r_[np.c_[np.cos(a), np.sin(a)] * R, (np.c_[np.cos(a), np.sin(a)] * (R - .24))[::-1]], .07, wm, at(0, 0, z))
    for i in range(24):
        a = i * 15
        rm.box((.42, .04, .95), wet if i % 3 else wm, rot(z=a) @ at(R + .0, 0, 0) @ rot(z=28))
        rm.box((.05, .26, .9), wm, rot(z=a + 6) @ at(R - .2, 0, 0))
    s.add("wheel_rim", rm.obj("wheel_rim", .006), "rim and paddles of the water wheel", "axle", ("watermill", "water_wheel"), turn(c, ax))
    x = M(W0)
    x.cyl(.17, 2.6, wm, at(0, 0, -1.6), 14)
    for z in (-.42, .42, .96):
        x.cyl(.19, .06, k.metal("#33302d", rust=.6), at(0, 0, z), 20)
    s.add("axle", x.obj("axle", .006), "axle of the water wheel", "mill_house", ("watermill", "water_wheel"), turn(c, ax))
    fl = M()
    e0, e1 = np.array([-2.35, 11.9, 3.72]), np.array([1.4, 16.8, 3.95])
    k.planks(fl, look(e0, e1) @ rot(z=90) @ at(0, 0, 0), .8, np.linalg.norm(e1 - e0), wm, .2, .05)
    u = (e1 - e0) / np.linalg.norm(e1 - e0)
    v = np.array([-u[1], u[0], 0])
    for q in (-1, 1):
        fl.beam(e0 + v * q * .42 + [0, 0, .14], e1 + v * q * .42 + [0, 0, .14], .3, .05, wm, 90 if abs(u[1]) > 2 else 0)
        fl.beam(e0 + v * q * .42 + u * .3 - [0, 0, 3.6], e0 + v * q * .42 + u * .3 + [0, 0, .25], .14, .14, wm)
    s.add("flume", fl.obj("flume", .008), "water channel on posts", "mill_house", "watermill")
    fa = M()
    fa.grid(lambda a, b_: (e0[0] - u[0] * (.02 + .55 * b_ ** .5) + v[0] * (a - .5) * .7, e0[1] - u[1] * (.02 + .55 * b_ ** .5) + v[1] * (a - .5) * .7,
                           e0[2] + .12 - 1.35 * b_ ** 1.6 + .03 * np.sin(a * 17 + b_ * 5)), 20, 40, k.water("#7f9a9a", 2.0, 1.0, (3, 3, .4)))
    s.add("falling_water", fa.obj("falling_water", solid=.04, smooth=180), "water falling on the wheel", group="watermill", role="effect")
    br = M()
    for i in range(22):
        a = i / 21
        br.box((.2, 1.5, .06), wm, at(-5.2 + a * 4.6 - .2, 7.2 + .25 * a, .35 + .55 * math.sin(a * math.pi)) @ rot(y=-math.degrees(math.atan(.55 * math.pi / 4.6 * math.cos(a * math.pi)))))
    for y in (6.55, 7.95):
        pts = [(-5.4 + a * 4.6, y + .25 * a, 1.25 + .55 * math.sin(a * math.pi)) for a in np.linspace(0, 1, 9)]
        br.tube(pts, .045, wm, 8)
        for q in pts[::2]:
            br.beam((q[0], q[1], q[2] - 1.05), q, .08, .08, wm)
    s.add("bridge", br.obj("bridge", .006), "foot bridge")
    t = M()
    k.tree(t, (5.0, 7.0, .3), 5.4, k.bark("#54463a"), k.leaf("#5b772c", "#a9a040"), 1.0, .13, 22000, .035, .32, 11, (-.1, 0))
    s.add("tree", t.obj("tree"), "tree in front of the mill")
    r = M()
    for cx, cy, n in ((-3.4, 3.7, 150), (.35, 4.3, 170), (1.6, 3.4, 110)):
        for i in range(n):
            x0, y0 = cx + k.RNG.normal() * .35, cy + k.RNG.normal() * .25
            h = k.RNG.uniform(.55, 1.15)
            le = k.RNG.normal(size=2) * .12
            z = float(gz(np.array(x0), np.array(y0)))
            r.tube([(x0, y0, z), (x0 + le[0] * .4, y0 + le[1] * .4, z + h * .6), (x0 + le[0], y0 + le[1], z + h)], [.006, .005, .002], k.leaf("#6f7f35", "#a89a50", .2), 5)
            if i % 6 == 0:
                r.rod((x0 + le[0], y0 + le[1], z + h - .03), (x0 + le[0] * 1.1, y0 + le[1] * 1.1, z + h + .11), .013, k.cloth("#5a3a22"), 8)
    s.add("reeds", r.obj("reeds", smooth=180), "reeds in front")
    return s
