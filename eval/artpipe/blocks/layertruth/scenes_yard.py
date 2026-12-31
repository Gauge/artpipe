"""Outdoors: a well, a bicycle at a wall, a garden with a swing, a harbour with a crane, a street of shops."""
import math

import numpy as np

import furniture as fu
import kit as k
from kit import M, at, look, rot
from scenes import Scene, bend, pendulum, scene, slide, swing, turn
from scenes_mills import fence, hills, house, wheel, win

Z = (0, 0, 1)
V = k.Vector


def lawn(name, gz, near=(-7, 7), deep=(1.5, 16), n=60000, keep=None, tint="#66812c", tall=.13, far=60, mat=None):
    g = M()
    g.grid(lambda u, v: ((u - .5) * (14 + 80 * v), -1 + far * v ** 1.7, gz((u - .5) * (14 + 80 * v), -1 + far * v ** 1.7)), 220, 200,
           mat or k.ground(name, tint, "#8d8a48", "#6d5a3d"))
    p = k.scatter(n, near, deep, keep)
    p = p[k.RNG.uniform(size=len(p)) < 4 / np.maximum(p[:, 1], 4)]
    k.grass(g, p, gz(p[:, 0], p[:, 1]), k.leaf(tint, "#a3a24c", .35), tall, .007)
    return g.obj(name, smooth=180)


def flowers(mm, pts, h, cols, size=.03, stem="#5f7a30"):
    for i, (x, y, z) in enumerate(pts):
        hh = h * k.RNG.uniform(.7, 1.2)
        e = np.array([x + k.RNG.normal() * h * .12, y + k.RNG.normal() * h * .12, z + hh])
        mm.tube([(x, y, z), ((x + e[0]) / 2, (y + e[1]) / 2 + .01, z + hh * .55), e], .003, k.leaf(stem, "#7a8f3c"), 5)
        c = k.paint(cols[i % len(cols)], 0, rough=.7, dirt=0)
        tl = rot(x=k.RNG.uniform(30, 75), z=k.RNG.uniform(-60, 60))
        for a in range(0, 360, 60):
            mm.plate([(0, .12 * size), (.5 * size, .42 * size), (size, 0), (.5 * size, -.42 * size)], .001, c, at(*e) @ tl @ rot(z=a) @ rot(y=-18))
        mm.ball(.25 * size, k.paint("#d8a92f", 0), at(*e), 8)
        for _ in range(2):
            q = np.array([x, y, z]) + (e - [x, y, z]) * k.RNG.uniform(.2, .6)
            k.leaves(mm, [q], .3 * h, k.leaf(stem, "#7a8f3c"), -.3, .3)


@scene
def well():
    s = Scene("Draw well in a garden", "painted", {"exposure": .2, "warm": .05, "sat": 1.15, "brush": {"size": 3.4, "relief_amount": .013},
              "brushes": {"rope": {"size": 1.4}, "crank": {"size": 1.6}, "flowers": {"size": 1.8}, "bucket": {"size": 2}}})
    k.haze(k.lin("#d3d8cf"), 160)
    k.sky("#5f94cc", "#ece6d2", .45, 1.0, "#fff3df", "#b2b3bb", 1.4, 2.2)
    k.sun(42, 52, 4.2, "#ffe6bd", 1.5)
    k.camera((.3, -.3, 1.6), (0, 5, 1.42), 32, (1024, 1280))
    s.add("sky", None, "sky", role="scene")
    s.add("hills", hills("hills", 70, 11, k.ground("wh", "#71853f", "#a09a55", "#5d7038"), k.leaf("#4a6a30", "#8d8a3c"), 90, 200, 50, 9, -1), "hills", role="scene")
    gz = lambda x, y: .1 * k.fbm(x, y, 6, 3, 5) + np.clip(y - 9, 0, 50) * .02
    s.add("lawn", lawn("lawn", gz, keep=lambda x, y: np.hypot(x, y - 5) > 1.35 + .2 * k.fbm(x, y, 1, 2, 3)), "lawn", role="scene")
    c = M()
    house(c, at(-5.2, 17, .2) @ rot(z=22), 7, 4.6, 2.7, 2.4, k.plaster("#e2d5b6"), k.paint("#7d5a3e", .2, rough=.9), .4)
    for x in (-2.2, 0, 2.2):
        win(c, at(-5.2, 17, .2) @ rot(z=22) @ at(x, -2.36, 1.5), .8, 1.0, shutters=k.paint("#5d7f8c", .3))
    s.add("cottage", c.obj("cottage", .01), "cottage")
    t = M()
    k.tree(t, (3.6, 11, .1), 6.0, k.bark(), k.leaf("#5f7d2f", "#8d9a3f"), 1.0, .16, 17000, .04, .3, 23)
    s.add("apple_tree", t.obj("apple_tree"), "tree behind the well")
    f = fence((-7, 8.6, .05), (7, 8.9, .05), k.paint("#e2dccb", .3), .95, 1.5, 2)
    s.add("fence", f.obj("fence", .006), "white fence")
    G = "well"
    st = k.rubble("#9f9683", 4.2, 1.3, .35)
    b = M(at(0, 5, 0))
    r0, r1 = .92, .68
    for j in range(5):
        n = 13
        for i in range(n):
            a = np.radians(np.linspace((i + .5 * (j % 2)) * 360 / n + 1.2, (i + 1 + .5 * (j % 2)) * 360 / n - 1.2, 6))
            q = np.c_[np.cos(a), np.sin(a)]
            b.plate(np.r_[q * (r0 + k.RNG.normal() * .012), (q * r1)[::-1]], .152, k.rubble("#a89f8c", 6, 1.2, .25), at(0, 0, .08 + j * .16))
    n = 9
    for i in range(n):
        a = np.radians(np.linspace(i * 360 / n + .8, (i + 1) * 360 / n - .8, 8))
        q = np.c_[np.cos(a), np.sin(a)]
        b.plate(np.r_[q * 1.0, (q * .63)[::-1]], .1, k.rubble("#b5ab96", 7, 1.1, .1), at(0, 0, .85))
    b.cyl(.66, .02, k.water("#16211f", 2), at(0, 0, .35), 40)
    s.add("well_ring", b.obj("well_ring", .014), "stone ring of the well", group=G)
    w = k.wood("#7d5f42", old=.3)
    p = M(at(0, 5, 0))
    for x in (-1, 1):
        p.beam((x * .82, 0, 0), (x * .82, 0, 2.2), .13, .13, w)
        p.beam((x * .82, 0, 1.75), (x * .82, .42, 2.22), .07, .07, w)
        p.beam((x * .82, 0, 1.75), (x * .82, -.42, 2.22), .07, .07, w)
        p.beam((x * .82, -.72, 2.15), (x * .82, 0, 2.78), .09, .09, w)
        p.beam((x * .82, .72, 2.15), (x * .82, 0, 2.78), .09, .09, w)
    p.beam((-1.1, 0, 2.2), (1.1, 0, 2.2), .12, .11, w)
    s.add("posts", p.obj("posts", .008), "posts of the well", "well_ring", G)
    rf = M(at(0, 5, 2.84))
    for sd in (0, 180):
        rf.box((2.3, 1.12, .03), w, rot(z=sd) @ rot(x=41) @ at(0, -.52, 0))
        k.tiles(rf, rot(z=sd) @ rot(x=41) @ at(0, .02, .03), 2.35, 1.12, k.wood("#8b6a4a", old=.55, vary=.7), .13, .24, .014, .012, 4)
    rf.box((2.4, .12, .05), w, at(0, 0, .04))
    s.add("roof", rf.obj("roof", .004), "shingle roof of the well", "posts", G)
    c0 = np.array([0, 5, 1.62])
    dr = M(at(*c0))
    dr.rod((-.86, 0, 0), (.86, 0, 0), .025, k.metal("#3d3a37", rust=.5))
    dr.rod((-.55, 0, 0), (.55, 0, 0), .11, w, 20)
    k_ = np.linspace(0, 1, 170)
    dr.tube(np.c_[-.3 + .5 * k_, .125 * np.cos(k_ * 14 * 2 * np.pi), .125 * np.sin(k_ * 14 * 2 * np.pi)], .016, k.cloth("#b59a6a"), 7)
    s.add("drum", dr.obj("drum", .003), "winch with rope", "posts", G, turn(c0, (-1, 0, 0), half=.12))
    cr = M(at(*c0) @ at(.86, 0, 0) @ rot(x=-35))
    ir = k.metal("#45413d", rust=.55)
    cr.rod((0, 0, 0), (.14, 0, 0), .022, ir)
    cr.rod((.13, 0, 0), (.13, 0, .36), .018, ir)
    cr.rod((.11, 0, .36), (.33, 0, .36), .016, ir)
    cr.rod((.17, 0, .36), (.33, 0, .36), .028, k.wood("#a37a4c"), 14)
    s.add("crank", cr.obj("crank", .003), "crank", "drum", G)
    rp = M()
    k.rope(rp, [(.2, 4.875, 1.62), (.2, 4.87, 1.28)], .013, k.cloth("#b59a6a"))
    s.add("rope", rp.obj("rope", smooth=180), "rope", "drum", G)
    bk = M(at(.2, 4.87, .9))
    bw = k.wood("#96704a", old=.2)
    for i in range(14):
        a = np.radians(np.linspace(i * 360 / 14 + .8, (i + 1) * 360 / 14 - .8, 3))
        lo, hi = np.c_[np.cos(a), np.sin(a)] * .125, np.c_[np.cos(a), np.sin(a)] * .155
        v = np.r_[np.c_[lo, 0 * a], np.c_[hi, 0 * a + .27], np.c_[lo * .88, 0 * a], np.c_[hi * .9, 0 * a + .27]]
        bk.add(v, [[[0, 1, 4, 3], [1, 2, 5, 4], [6, 9, 10, 7], [7, 10, 11, 8], [3, 4, 10, 9], [4, 5, 11, 10], [0, 3, 9, 6], [2, 8, 11, 5], [0, 6, 7, 1], [1, 7, 8, 2]]], v[:, [2, 0, 1]], bw)
    bk.cyl(.115, .02, bw, at(0, 0, .015))
    for z, r in ((.05, .133), (.21, .151)):
        bk.lathe([(r, z - .014), (r + .004, z - .014), (r + .006, z + .014), (r, z + .014)], ir, n=40, caps=False)
    a = np.linspace(0, np.pi, 18)
    bk.tube(np.c_[.153 * np.cos(a), 0 * a, .24 + .15 * np.sin(a)], .007, ir, 8)
    s.add("bucket", bk.obj("bucket", .002), "bucket", "rope", G, pendulum((.2, 4.87, 1.29), (0, -1, 0), 14))
    v = M()
    q = k.RNG.normal(size=(5200, 3)) * [.16, .12, .33]
    ln = k.RNG.integers(0, 3, len(q))
    base = np.array([[-.86, 4.86, .6], [-.7, 4.45, .45], [-.9, 4.9, 1.45]])[ln]
    k.leaves(v, base + q, .075, k.leaf("#4a6a2a", "#7d8f3c"), .3, .8)
    v.tube([(-.95, 4.5, 0), (-.8, 4.6, .6), (-.92, 4.9, 1.2), (-.86, 4.88, 2.0)], [.02, .016, .012, .006], k.bark(), 7)
    s.add("ivy", v.obj("ivy"), "ivy on the post")
    fl = M()
    pts = np.c_[k.RNG.normal(size=60) * .33 + .72, k.RNG.normal(size=60) * .14 + 3.5]
    pts = np.r_[pts, np.c_[k.RNG.normal(size=46) * .26 - .85, k.RNG.normal(size=46) * .12 + 3.25]]
    flowers(fl, np.c_[pts, gz(pts[:, 0], pts[:, 1])], .42, ["#d94f3d", "#e8b23a", "#f0e6d6", "#a45fb0"], .05)
    b_ = k.scatter(1800, (-1.5, 1.6), (3.0, 3.8), lambda x, y: abs(x) > .3)
    k.grass(fl, b_, gz(b_[:, 0], b_[:, 1]), k.leaf("#5f7a2c", "#8d9a3f"), .3, .007)
    s.add("flowers", fl.obj("flowers", smooth=180), "flower bed in front")
    can = M(at(1.28, 4.1, .02) @ rot(z=-150))
    zn = k.metal("#8fa0a3", .4, .15)
    can.lathe([(.13, 0), (.14, .01), (.14, .24), (.12, .27), (.05, .275), (.045, .29), (.04, .27)], zn, n=36, caps=False)
    can.cyl(.13, .005, zn)
    can.tube([(.12, 0, .06), (.26, 0, .2), (.38, 0, .33)], [.028, .02, .017], zn, 14)
    can.cyl(.03, .05, zn, look((.38, 0, .33), (.43, 0, .39)), 20, .055)
    can.tube([(-.12, 0, .06), (-.24, 0, .14), (-.22, 0, .3), (-.06, 0, .38), (.08, 0, .27)], .011, zn, 10)
    s.add("watering_can", can.obj("watering_can", .002), "watering can")
    return s


@scene
def bicycle():
    s = Scene("Bicycle by a shop wall", "flat", {"exposure": .35, "warm": .02, "ink": {"width": 1.5},
              "inks": {"wall": {"width": 0, "inner": 0}, "pavement": {"width": 0, "inner": .5}, "flower_box_plants": {"inner": .25}, "bush": {"inner": .12}}})
    k.sky("#6ea3dd", "#eef2f4", .3, 1.0)
    k.sun(48, 38, 3.4, "#fff0d6", .8)
    k.camera((-.25, -.15, 1.35), (-.05, 4, 1.0), 33, (1280, 1024))
    wl = M()
    fu.wall(wl, (-4.5, 4.5), (4.5, 4.5), 4.2, k.plaster("#dcb27c", .15, .3), [(5.3, 6.9, .95, 2.5), (2.35, 3.45, 0, 2.35)])
    for z, x0, x1 in ((.25, -4.5, -2.17), (.25, -1.03, 4.5)):
        for i in range(int((x1 - x0) / .5)):
            wl.box((.49, .06, .46), k.rubble("#9a8f80", 6), at(x0 + .25 + i * .5, 4.47, z))
    s.add("wall", wl.obj("wall", .004), "house wall", role="scene")
    pv = M()
    for i in range(18):
        for j in range(10):
            pv.box((.485, .485, .06), k.plaster(["#b5ada0", "#a59f95", "#beb39f"][(i * 7 + j * 3) % 3], .2, .4), at(-4.4 + i * .5, .1 + j * .5, -.03 + k.RNG.normal() * .002))
    s.add("pavement", pv.obj("pavement", .008), "pavement", role="scene")
    wn = M()
    win(wn, at(1.6, 4.5, 1.72), 1.55, 1.5, k.paint("#f0ead8", .1), 3, 2, pane=k.glass("#8db4c4"))
    s.add("window", wn.obj("window", .006), "window", group="window")
    for sx, nm in ((-1, "left"), (1, "right")):
        hp = at(1.6 + sx * .83, 4.42, 1.72)
        T = hp @ rot(z=(-28 if sx < 0 else 40)) @ (rot(z=180) if sx < 0 else rot())
        sh = M(T)
        g = k.paint("#2f7f78", .12)
        for x in (.03, .72):
            sh.box((.07, .04, 1.56), g, at(x + .02, 0, 0))
        for z in (-.75, 0, .75):
            sh.box((.74, .04, .08), g, at(.39, 0, z))
        for i in range(22):
            z = -.68 + i * .0645
            if abs(z) > .05:
                sh.box((.64, .012, .06), g, at(.39, 0, z) @ rot(x=35))
        s.add(f"shutter_{nm}", sh.obj(f"shutter_{nm}", .003), f"{nm} shutter", "window", "window",
              swing(hp.translation, Z, T.to_3x3() @ V((0, 1, 0)), -25, 60))
    bx = M(at(1.6, 4.28, .78))
    bx.box((1.5, .22, .2), k.wood("#8f6238"))
    s.add("flower_box", bx.obj("flower_box", .006), "flower box", "window", "window")
    pl = M()
    q = np.c_[k.RNG.uniform(.9, 2.3, 60), k.RNG.uniform(4.2, 4.33, 60), np.full(60, .86)]
    flowers(pl, q, .2, ["#e5484d", "#f3a6b5", "#fff3e6"], .055)
    k.leaves(pl, np.c_[k.RNG.uniform(.88, 2.32, 900), k.RNG.uniform(4.17, 4.36, 900), k.RNG.uniform(.84, 1.0, 900)], .07, k.leaf("#4f8436", "#7fa348"))
    s.add("flower_box_plants", pl.obj("flower_box_plants"), "flowers in the box", "flower_box", "window")
    # shop door ajar
    fr = M()
    fg = k.paint("#23405c", .1)
    for x in (-2.13, -1.07):
        fr.box((.12, .16, 2.4), fg, at(x, 4.47, 1.2))
    fr.box((1.2, .16, .14), fg, at(-1.6, 4.47, 2.4))
    s.add("door_frame", fr.obj("door_frame", .006), "shop door frame", group="shop_door")
    ins = M()
    ins.box((3.2, .05, 2.9), k.plaster("#8d6f55", 0, 0), at(-1.6, 6.4, 1.4))
    ins.box((3.2, 1.9, .05), k.wood("#6d4a30"), at(-1.6, 5.5, -.02))
    for z in (.6, 1.1, 1.6):
        ins.box((1.6, .3, .04), k.wood("#9a7146"), at(-1.6, 6.2, z))
        for i in range(8):
            ins.cyl(.06, k.RNG.uniform(.14, .3), k.ceramic(["#c7583c", "#e0c066", "#4f7f8c", "#8fa35a"][i % 4]), at(-2.3 + i * .19, 6.2, z + .02), 14)
    s.add("shop_inside", ins.obj("shop_inside", .004), "inside of the shop", role="scene")
    L = at(-2.07, 4.42, .02) @ rot(z=-42)
    d = M(L)
    d.box((.94, .035, 2.26), fg, at(.47, 0, 1.15))
    d.box((.66, .045, 1.2), k.glass("#7fb0c4"), at(.47, 0, 1.45))
    for x in (.09, .85):
        d.box((.13, .06, 2.28), fg, at(x, 0, 1.15))
    for z in (.1, .72, 2.2):
        d.box((.94, .06, .16), fg, at(.47, 0, z))
    d.box((.56, .055, .36), k.paint("#2f5677", .1), at(.47, 0, .43))
    d.rod((.8, -.07, .95), (.8, -.07, 1.35), .014, k.metal("#c9a04a", .3))
    s.add("door", d.obj("door", .005), "shop door", "door_frame", "shop_door",
          swing((L @ at(0, 0, 1.15)).translation, Z, L.to_3x3() @ V((0, -1, 0)), -45, 30))
    sg = M(at(-.62, 4.42, 2.62))
    sg.rod((0, .02, 0), (0, -.3, 0), .018, k.metal("#2f2f33"))
    sg.rod((-.05, -.3, 0), (.75, -.3, 0), .016, k.metal("#2f2f33"))
    sg.tube([(0, 0, -.3), (.02, -.16, -.22), (.1, -.28, -.12), (.25, -.3, 0)], .012, k.metal("#2f2f33"))
    s.add("sign_arm", sg.obj("sign_arm"), "arm of the shop sign", group="sign")
    sb = M(at(-.2, 4.12, 2.62))
    for x in (-.16, .16):
        sb.rod((x, 0, 0), (x, 0, -.12), .006, k.metal("#2f2f33"))
    a = np.radians(np.arange(0, 360, 12))
    F = at(0, 0, -.31) @ rot(x=90)
    sb.plate(np.c_[.32 * np.cos(a), .22 * np.sin(a)], .03, k.paint("#c23b35", .05), F)
    sb.plate(np.c_[.27 * np.cos(a), .17 * np.sin(a)], .036, k.paint("#f5e6c4", .05), F)
    sb.lathe([(.05, 0), (.09, .04), (.09, .11), (.06, .13)], k.wood("#a8672f", 0), at(-.02, -.02, -.4), 20)
    s.add("sign", sb.obj("sign", .003), "shop sign", "sign_arm", "sign", pendulum((-.2, 4.12, 2.62), (0, -1, 0), 12))
    cycle(s, at(-.12, 3.25, 0) @ rot(z=4) @ rot(x=-7))
    bu = M()
    k.bush(bu, (.98, 2.62, .42), (.42, .3, .48), k.leaf("#3f7a3a", "#76a04a", .25), k.bark(), .075, 3600, 8)
    s.add("bush", bu.obj("bush"), "box tree in a tub", "tub", "tub")
    tb = M(at(.98, 2.62, 0))
    tb.lathe([(.19, 0), (.2, .02), (.26, .4), (.285, .41), (.285, .46), (.25, .46), (.24, .42), (.01, .42)], k.ceramic("#c96f45", .5), n=40, caps=False)
    s.add("tub", tb.obj("tub", .003), "tub in front of the wheel", group="tub")
    return s


def cycle(s, T, colour="#c43a31"):
    """City bicycle, wheels in the x/z plane, front to the right."""
    G = "bicycle"
    R = .345
    rear, front, bb = np.array([-.53, 0, R]), np.array([.53, 0, R]), np.array([-.09, 0, .29])
    seat, head0, head1 = np.array([-.26, 0, .80]), np.array([.335, 0, .74]), np.array([.30, 0, .86])
    p, st, blk = k.paint(colour, .04, rough=.3), k.metal("#c5cace", .22), k.paint("#22242a", 0, rough=.6)
    n = T.to_3x3() @ V((0, -1, 0))
    W = lambda q: (T @ at(*q)).translation
    for nm, c, w in (("rear_wheel", rear, "rear wheel"), ("front_wheel", front, "front wheel")):
        m = M(T @ at(*c) @ rot(x=90))
        m.ring(R - .017, .018, blk, n=72, k=12)
        m.lathe([(R - .05, -.011), (R - .035, -.013), (R - .032, 0), (R - .035, .013), (R - .05, .011), (R - .05, -.011)], st, n=72, caps=False)
        for i in range(28):
            a = i * 2 * math.pi / 28
            b = a + (.5 if i % 4 < 2 else -.5)
            z = .025 if i % 2 else -.025
            m.rod((.022 * math.cos(b), .022 * math.sin(b), z), ((R - .045) * math.cos(a), (R - .045) * math.sin(a), 0), .0016, st, 5)
        m.cyl(.02, .09, st, at(0, 0, -.045), 16)
        s.add(nm, m.obj(nm, smooth=50), w, "frame" if nm[0] == "r" else "fork", G, turn(W(c), n))
    f = M(T)
    for a, b, r in ((bb, seat, .016), (bb, head0, .019), (bb, rear + [0, -.05, 0], .010), (bb, rear + [0, .05, 0], .010),
                    (seat, rear + [0, -.05, 0], .008), (seat, rear + [0, .05, 0], .008), (head0 - (head1 - head0) * .15, head1, .022)):
        f.rod(a, b, r, p, 14)
    f.tube([seat - [.01, 0, .12], [-.02, 0, .56], head0 + [-.01, 0, .02]], .016, p, 14)
    f.rod(bb - [0, .035, 0], bb + [0, .035, 0], .024, st, 18)
    f.rod(seat, seat + [-.03, 0, .13], .012, st)
    for x, c in ((-1, rear),):
        a = np.radians(np.linspace(20, 185, 26))
        q = np.c_[c[0] + (R + .02) * np.cos(a), 0 * a, c[2] + (R + .02) * np.sin(a)]
        for i in range(25):
            f.beam(q[i], q[i + 1], .05, .004, p, 90)
    f.box((.34, .14, .012), st, at(-.6, 0, .75))
    for y in (-.06, .06):
        f.rod((-.7, y, .745), rear + [0, y * .9, 0], .005, st)
    s.add("frame", f.obj("frame", .001), "bicycle frame", group=G)
    sa = M(T)
    v = seat + [-.04, 0, .15]
    sa.plate([(-.13, -.075), (-.05, -.08), (.05, -.025), (.15, -.017), (.15, .017), (.05, .025), (-.05, .08), (-.13, .075)], .035, k.leather("#6b3f24"), at(*v))
    s.add("saddle", sa.obj("saddle", .012, seg=3), "saddle", "frame", G)
    fk = M(T)
    for y in (-.05, .05):
        fk.tube([head0 + [.008, y * .4, -.03], head0 + [.06, y, -.12], front + [-.03, y, .1], front + [0, y, 0]], .010, p, 10)
    a = np.radians(np.linspace(35, 160, 20))
    q = np.c_[front[0] + (R + .02) * np.cos(a), 0 * a, front[2] + (R + .02) * np.sin(a)]
    for i in range(19):
        fk.beam(q[i], q[i + 1], .05, .004, p, 90)
    s.add("fork", fk.obj("fork", .001), "front fork", "frame", G, turn(W(head0), T.to_3x3() @ V(head1 - head0), -25, 25))
    h = M(T)
    top = head1 + [-.03, 0, .13]
    h.rod(head1, top, .011, st)
    for y in (-1, 1):
        h.tube([top, top + [.04, y * .1, .03], top + [-.02, y * .24, .02], top + [-.16, y * .27, -.02]], .010, st, 10)
        h.rod(top + [-.08, y * .262, .003], top + [-.18, y * .272, -.024], .015, k.leather("#6b3f24"), 12)
    h.ball(.03, st, at(*(top + [.02, -.14, .05])), 16)
    s.add("handlebar", h.obj("handlebar"), "handlebar", "fork", G)
    b = M(T @ at(.53, 0, .93))
    wk = k.wood("#b98d52", vary=.8)
    for j in range(9):
        z, r = -.12 + j * .03, 1 + .02 * j
        a = np.linspace(0, 2 * np.pi, 41)[:-1]
        c, d = np.cos(a), np.sin(a)
        q = np.c_[np.sign(c) * np.abs(c) ** .5 * .13 * r, np.sign(d) * np.abs(d) ** .5 * .17 * r, z + .004 * np.sin(a * 20 + j * np.pi)]
        b.tube(q, .009, wk, 6, True)
    for i in range(20):
        a = i * 2 * np.pi / 20
        c, d = math.cos(a), math.sin(a)
        e = np.array([np.sign(c) * abs(c) ** .5 * .13, np.sign(d) * abs(d) ** .5 * .17])
        b.rod((*(e * .99), -.13), (*(e * 1.19), .135), .006, wk, 6)
    b.box((.25, .32, .01), wk, at(0, 0, -.125))
    s.add("basket", b.obj("basket", .001), "basket", "handlebar", G)
    lo = M(T @ at(.53, 0, .93))
    for i, y in enumerate((-.08, .0, .09)):
        lo.tube([(-.05 + .03 * i, y, -.05), (.0, y + .01, .12), (.05, y, .3 - .04 * i)], [.03, .036, .012], k.wood("#c98a45", .8, .2), 14)
    s.add("bread", lo.obj("bread", smooth=180), "bread in the basket", "basket", G)
    ch = M(T)
    ch.lathe([(.075, -.003), (.09, -.003), (.09, .003), (.075, .003), (.075, -.003)], st, at(*(bb + [0, -.045, 0])) @ rot(x=90), 40, caps=False)
    for i in range(5):
        ch.rod(bb + [0, -.045, 0], bb + [.08 * math.cos(i * 1.257), -.045, .08 * math.sin(i * 1.257)], .006, st, 6)
    ch.lathe([(.01, -.003), (.034, -.003), (.034, .003), (.01, .003)], st, at(*(rear + [0, -.045, 0])) @ rot(x=90), 24)
    for z, zz in ((.09, .034), (-.09, -.034)):
        ch.rod(bb + [0, -.045, z], rear + [0, -.045, zz], .004, blk, 6)
    a_ = -40
    for y, sg in ((-.075, 1), (.06, -1)):
        q = bb + [sg * .17 * math.cos(math.radians(a_)), y, sg * .17 * math.sin(math.radians(a_))]
        ch.beam(bb + [0, y, 0], q, .022, .012, st)
        ch.box((.1, .09, .022), blk, at(*(q + [0, -.055 * np.sign(-y), 0])))
    s.add("crank", ch.obj("crank", .001), "crank with pedals", "frame", G, turn(W(bb), n, half=.03))


@scene
def garden():
    s = Scene("Garden with a swing and an open gate", "photo", {"exposure": .15, "warm": .04})
    k.haze(k.lin("#cfd8d4"), 260)
    k.sky("#4c86c6", "#e3e8e4", .5, 1.0, "#fff8ec", "#a4abb5", 1.4, 12.5)
    k.sun(40, 28, 4.3, "#ffe6bd", 1.0)
    k.camera((-.2, -.4, 1.55), (.1, 8, 1.6), 30, (1360, 960))
    s.add("sky", None, "sky", role="scene")
    hd = M()
    p = np.c_[k.RNG.uniform(-22, 22, 70000), k.RNG.normal(size=70000) * .35 + 19, k.RNG.uniform(0, 1, 70000)]
    p[:, 2] = p[:, 2] ** .8 * (3.1 + .35 * k.fbm(p[:, 0], p[:, 0] * 0, 4, 3, 2))
    k.leaves(hd, p, .24, k.leaf("#3e5a26", "#66772f"))
    hd.box((44, .5, 2.7), k.ground("hedge_in", "#1c2a12", "#22301a", "#18200f"), at(0, 19.1, 1.35))
    s.add("hedge", hd.obj("hedge", smooth=180), "tall hedge")
    path = lambda x, y: np.abs(x + .9 - .055 * y) < .62
    gz = lambda x, y: .07 * k.fbm(x, y, 6, 3, 9)
    s.add("lawn", lawn("lawn", gz, (-9, 9), (1.5, 17), 90000, lambda x, y: ~path(x, y), "#5f7c2b", .1), "lawn", role="scene")
    pt = M()
    y = 1.0
    while y < 13:
        L = k.RNG.uniform(.42, .62)
        a = np.sort(k.RNG.uniform(0, 2 * np.pi, 9))
        a = np.linspace(0, 2 * np.pi, 10)[:-1] + k.RNG.normal(size=9) * .13
        pt.plate(np.c_[.56 * np.cos(a) * k.RNG.uniform(.85, 1.05), L * .56 * np.sin(a)], .06, k.rubble("#a19a8c", 5, 1.1, .2), at(-.9 + .055 * y, y, .035))
        y += L * 1.18
    s.add("path", pt.obj("path", .015), "stepping stones", role="scene")
    # gate in a picket fence
    wh = k.paint("#e9e6da", .22, "#8a7a66", .5)
    gy = 9.5
    fn = M()
    for x0, x1 in ((-7.5, -1.12), (.42, 7.5)):
        n = int((x1 - x0) / .13)
        for i in range(n):
            x = x0 + (i + .5) * (x1 - x0) / n
            h = 1.0 + .06 * math.sin(i * .9)
            fn.plate([(-.042, 0), (.042, 0), (.042, h - .06), (0, h), (-.042, h - .06)], .02, wh, at(x, gy, .05) @ rot(x=90))
        for z in (.3, .78):
            fn.box((x1 - x0, .04, .07), wh, at((x0 + x1) / 2, gy + .03, z))
    s.add("picket_fence", fn.obj("picket_fence", .003), "picket fence")
    ps = M()
    for x in (-1.06, .36):
        ps.box((.13, .13, 2.35), wh, at(x, gy, 1.17))
    ps.box((1.75, .16, .1), wh, at(-.35, gy, 2.36))
    for i in range(7):
        ps.beam((-.95 + i * .2, gy - .3, 2.44), (-.95 + i * .2, gy + .3, 2.44), .05, .07, wh)
    s.add("gate_arch", ps.obj("gate_arch", .006), "gate posts and arch", group="gate")
    T = at(.28, gy - .06, .1) @ rot(z=180 + 52)
    g = M(T)
    for i in range(9):
        x = .08 + i * .137
        h = .95 + .16 * math.sin((x / 1.25) * math.pi)
        g.plate([(-.045, 0), (.045, 0), (.045, h - .06), (0, h), (-.045, h - .06)], .02, wh, at(x, 0, 0) @ rot(x=90))
    for z in (.2, .72):
        g.box((1.24, .035, .08), wh, at(.62, .028, z))
    g.beam((.06, .03, .22), (1.18, .03, .7), .07, .03, wh, 0)
    s.add("gate_leaf", g.obj("gate_leaf", .003), "gate", "gate_arch", "gate", swing((T @ at(0, 0, .5)).translation, Z, T.to_3x3() @ V((0, 1, 0)), -50, 30))
    rs = M()
    q = k.RNG.normal(size=(9000, 3)) * [.12, .16, .5]
    b = np.array([[-1.12, gy - .05, .9], [-1.05, gy - .05, 1.9], [-.35, gy - .05, 2.5], [.4, gy, 2.2]])[k.RNG.integers(0, 4, 9000)]
    q[:, [0, 2]] = np.where((b[:, :1] == -.35), q[:, [2, 0]], q[:, [0, 2]])
    k.leaves(rs, b + q, .07, k.leaf("#47682a", "#6d8a36"))
    for i in k.RNG.integers(0, 9000, 90):
        c = b[i] + q[i] * 1.05 + [0, -.08, 0]
        for j in range(3):
            rs.ball(.045 - .012 * j, k.cloth(["#d8527a", "#e88aa0", "#c23c5e"][j], 400), at(*(c + k.RNG.normal(size=3) * .012)), 10, .75)
    s.add("roses", rs.obj("roses"), "climbing roses", "gate_arch", "gate")
    # tree with swing
    t = M()
    tx, ty = 3.2, 7.4
    k.tree(t, (tx, ty, 0), 7.2, k.bark("#5b4c3f"), k.leaf("#54752b", "#8d9a3c"), 1.1, .15, 26000, .045, .42, 31)
    t.tube([(tx, ty, 2.9), (tx - .8, ty - .3, 3.12), (tx - 1.9, ty - .55, 3.1), (tx - 2.9, ty - .7, 3.3)], [.14, .11, .085, .05], k.bark("#5b4c3f"), 12)
    s.add("tree", t.obj("tree"), "old tree", group="tree")
    a, b = np.array([tx - 1.05, ty - .38, 3.05]), np.array([tx - 1.75, ty - .52, 3.03])
    sw = M()
    dy = np.array([0, -.42, 0])
    for q in (a, b):
        k.rope(sw, [q, q * [1, 1, 0] + dy + [0, 0, .62]], .013, k.cloth("#b9a07a"))
        sw.ring(.095, .013, k.cloth("#b9a07a"), at(*(q + [0, 0, .02])) @ rot(y=90))
    m = (a + b) / 2 * [1, 1, 0] + dy + [0, 0, .6]
    ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    sw.box((.84, .24, .035), k.wood("#a5764a", .5), at(*m) @ rot(z=ang))
    s.add("swing", sw.obj("swing", .004), "swing", "tree", "tree", pendulum((a + b) / 2, (-.55, -.83, 0), 16))
    be = M(at(-3.3, 6.9, .02) @ rot(z=33))
    bw = k.wood("#8d6b48", old=.35)
    for i in range(4):
        be.box((1.55, .095, .03), bw, at(0, -.17 + i * .108, .45))
    for i in range(3):
        be.box((1.55, .025, .11), bw, at(0, .25 + i * .035, .6 + i * .13) @ rot(x=-14))
    ir = k.metal("#2d3132", .5, .25)
    for x in (-.66, .66):
        be.tube([(x, -.2, 0), (x, -.17, .3), (x, -.2, .43), (x, .16, .43), (x, .34, .93)], .02, ir, 10)
        be.tube([(x, .17, .43), (x, .22, .2), (x, .32, 0)], .02, ir, 10)
        be.tube([(x, -.2, .43), (x, -.2, .62), (x, .0, .66), (x, .23, .63)], .018, ir, 10)
    s.add("bench", be.obj("bench", .004), "garden bench")
    bb = M()
    k.bush(bb, (-2.35, 4.4, 0), (.62, .5, .8), k.leaf("#4a6d30", "#7a9040"), k.bark(), .07, 8000, 3)
    pts = k.RNG.normal(size=(60, 3)) * [.38, .3, .25] + [-2.35, 4.25, .75]
    for c in pts:
        for _ in range(9):
            bb.ball(.017, k.paint(["#7f8fd0", "#a48fd4", "#c9b4e0"][k.RNG.integers(3)], 0, rough=.8, dirt=0), at(*(c + k.RNG.normal(size=3) * .034)), 6)
    s.add("hydrangea", bb.obj("hydrangea"), "flowering bush in front of the bench")
    wb = barrow(at(1.45, 4.7, .02) @ rot(z=160))
    s.add("barrow", wb[0], "wheelbarrow", group="barrow")
    s.add("barrow_wheel", wb[1], "wheel of the wheelbarrow", "barrow", "barrow", turn(wb[2], wb[3]))
    fg = M()
    b_ = k.scatter(2600, (-2.6, 2.6), (2.1, 2.8), lambda x, y: np.abs(x) > .75)
    k.grass(fg, b_, gz(b_[:, 0], b_[:, 1]), k.leaf("#5f7c2b", "#a3a24c", .4), .34, .006)
    c = np.c_[k.RNG.uniform(-2.3, -.8, 26), k.RNG.uniform(2.2, 2.7, 26)]
    c = np.r_[c, np.c_[k.RNG.uniform(.85, 2.3, 26), k.RNG.uniform(2.2, 2.7, 26)]]
    flowers(fg, np.c_[c, gz(c[:, 0], c[:, 1])], .42, ["#f4f1e6", "#f0c23c", "#e7e1f0"], .034)
    s.add("front_flowers", fg.obj("front_flowers", smooth=180), "daisies in front")
    return s


def barrow(T):
    b = M(T)
    gr, ir = k.paint("#3f6b4a", .4, "#8a5a3c"), k.metal("#54585a", .45, .3)
    f = lambda u, v: (-.42 + .9 * v, (u - .5) * (.62 - .1 * v), .42 + .0 * u)
    b.plate([(-.4, -.3), (.42, -.24), (.42, .24), (-.4, .3)], .012, gr, at(0, 0, .36))
    for y in (-1, 1):
        b.add([[-.4, y * .3, .36], [.42, y * .24, .36], [.62, y * .33, .66], [-.5, y * .38, .62]], [[[0, 1, 2, 3]]], [[0, 0, 0], [.8, 0, 0], [.8, .3, 0], [0, .3, 0]], gr)
        b.tube([(.85, y * .06, .2), (.4, y * .2, .3), (-.5, y * .28, .42), (-1.0, y * .3, .58)], .017, ir, 10)
        b.rod((-1.0, y * .3, .58), (-1.14, y * .3, .6), .021, k.paint("#22242a", 0), 12)
        b.tube([(-.3, y * .25, .4), (-.36, y * .27, .02), (-.2, y * .27, .02), (-.1, y * .24, .36)], .013, ir, 8)
    b.add([[.42, -.24, .36], [.42, .24, .36], [.62, .33, .66], [.62, -.33, .66]], [[[0, 1, 2, 3]]], [[0, 0, 0], [.5, 0, 0], [.5, .3, 0], [0, .3, 0]], gr)
    b.add([[-.4, -.3, .36], [-.4, .3, .36], [-.5, .38, .62], [-.5, -.38, .62]], [[[0, 1, 2, 3]]], [[0, 0, 0], [.5, 0, 0], [.5, .3, 0], [0, .3, 0]], gr)
    s = k.RNG.normal(size=(500, 3)) * [.2, .13, .06] + [.05, 0, .5]
    b.grid(lambda u, v: (-.42 + .95 * v, (u - .5) * .62, .5 + .13 * np.sin(u * np.pi) * np.sin(v * np.pi) + .02 * k.fbm(u * 3, v * 3, .5, 3, 1)), 30, 30, k.ground("compost", "#3b2c1e", "#5a4530", "#2c2016"))
    o = b.obj("barrow", solid=.008, smooth=40)
    W = T @ at(.85, 0, .2) @ rot(x=90)
    w = M(W)
    w.ring(.165, .035, k.paint("#22242a", 0, rough=.7), n=40, k=12)
    w.lathe([(.05, -.02), (.13, -.03), (.14, 0), (.13, .03), (.05, .02)], k.paint("#c9a23a", .3), n=32)
    w.cyl(.03, .14, ir, at(0, 0, -.07), 14)
    return o, w.obj("barrow_wheel"), W.translation, T.to_3x3() @ V((0, -1, 0))


@scene
def harbour():
    s = Scene("Harbour with a crane and a steamer", "flat", {"exposure": .2, "sat": 1.15, "ink": {"width": 1.5},
              "inks": {"sky": {"width": 0, "inner": 0}, "sea": {"width": 0, "inner": .15}, "quay": {"width": 0, "inner": .6}, "hill_town": {"width": 1, "inner": .5}}})
    k.haze(k.lin("#cfe0e6"), 420)
    k.sky("#4d9fd6", "#e9f2ee", .55, 1.0, "#ffffff", "#b7c7d6", 1.2, 3.3)
    k.sun(42, 40, 3.9, "#fff0d0", .8)
    k.camera((-1.2, -2, 4.4), (1.0, 22, 6.0), 23.5, (1440, 1024))
    s.add("sky", None, "sky", role="scene")
    ht = M()
    ht.grid(lambda u, v: ((u - .5) * 300, 150 + v * 40, -1 + (9 + 7 * k.fbm((u - .5) * 300, 0 * u, 90, 4, 3)) * np.sin(v * np.pi / 2)), 140, 8, k.ground("hc", "#7d9a55", "#a3a566", "#6d8a4c"))
    for i in range(46):
        x = k.RNG.uniform(-75, 40)
        h_ = 3 + k.RNG.uniform(0, 3)
        z = k.RNG.uniform(0, 5)
        T = at(x, 149 + z * 3, z) @ rot(z=k.RNG.normal() * 10)
        ht.box((5, 5, h_), k.plaster(["#e8dcc0", "#e2b98c", "#d9d9d2", "#cf8f72"][i % 4], .1, 0), T @ at(0, 0, h_ / 2))
        ht.plate([(-2.9, 0), (2.9, 0), (0, 2)], 5.5, k.paint("#b5583f", 0, rough=.9), T @ at(0, 0, h_) @ rot(x=90) @ rot(y=90))
    s.add("hill_town", ht.obj("hill_town"), "town on the far shore", role="scene")
    se = M()
    se.grid(lambda u, v: ((u - .5) * 420, 6 + 160 * v, -.4 + 0 * u), 8, 8, k.water("#2f7f98", .5, .25, (1, 2.2, 1)))
    s.add("sea", se.obj("sea"), "water", role="scene")
    # steamer
    S = at(4.5, 31, -.4) @ rot(z=-7)
    h = M(S)
    n = 40
    xs = np.linspace(-11, 11, n)
    wd = 2.6 * np.clip(1 - np.abs(xs / 11.2) ** 4.5, 0, 1) ** .5 * np.where(xs > 4, np.clip(1 - ((xs - 4) / 7.3) ** 2, 0, 1) ** .6, 1)
    sh = .5 + .9 * np.abs(xs / 11) ** 2.4
    for z0, z1, m, e in ((-1, .55, k.paint("#a5382d", .1), 0), (.55, 2.0, k.paint("#1f3346", .08), .1), (2.0, 2.35, k.paint("#efe9d8", .05), .14)):
        for sd in (-1, 1):
            a = np.c_[xs, sd * wd * (.82 + .09 * z0), z0 + sh * (z0 > .5)]
            b = np.c_[xs * (1 + .01 * z1), sd * (wd * (.82 + .09 * z1) + e * .1), z1 + sh]
            i = np.arange(n - 1)
            h.add(np.r_[a, b], [np.stack([i, i + 1, i + n + 1, i + n], -1)[:, ::sd]], np.r_[a, b], m)
    i = np.arange(n - 1)
    d = np.r_[np.c_[xs, -wd, 2.0 + sh], np.c_[xs, wd, 2.0 + sh]]
    h.add(d, [np.stack([i, i + 1, i + n + 1, i + n], -1)], d, k.wood("#b08a5c"))
    for x in (-8, -6.5, -5, 3, 4.5, 6):
        h.cyl(.2, .05, k.metal("#c9a04a", .3), at(x, -2.55, 1.95 + .15) @ rot(x=90), 20)
    s.add("hull", h.obj("hull", solid=.03, smooth=50), "hull of the steamer", group="steamer")
    c = M(S)
    wt = k.paint("#f3eee0", .05)
    c.box((8.4, 3.0, 1.9), wt, at(-1.2, 0, 3.45))
    c.box((9, 3.5, .12), k.wood("#b08a5c"), at(-1.2, 0, 4.45))
    c.box((3.2, 2.5, 1.6), wt, at(1.4, 0, 5.3))
    c.box((3.8, 3.1, .12), k.wood("#b08a5c"), at(1.4, 0, 6.15))
    for i in range(7):
        c.cyl(.27, .06, k.glass("#7fb6cc"), at(-4.7 + i * 1.12, -1.49, 3.55) @ rot(x=90), 20)
        c.ring(.28, .04, k.metal("#c9a04a", .3), at(-4.7 + i * 1.12, -1.53, 3.55) @ rot(x=90), 24, 8)
    for i in range(3):
        c.box((.75, .05, .75), k.glass("#7fb6cc"), at(.5 + i * .92, -1.27, 5.45))
    for x in np.linspace(-10, 10, 24):
        z = 2.35 + .5 + .9 * abs(x / 11) ** 2.4
        y = -float(np.interp(x, xs, wd)) * 1.0
        c.rod((x, y, z), (x, y, z + .75), .03, wt, 6)
    s.add("deck_house", c.obj("deck_house", .02), "deck houses", "hull", "steamer")
    fu_ = M(S)
    fu_.cyl(.72, 2.5, k.paint("#d8402f", .05), at(-2.4, 0, 4.5) @ rot(y=-5), 32)
    fu_.cyl(.73, .5, k.paint("#22262c", .05), at(-2.4, 0, 4.5) @ rot(y=-5) @ at(0, 0, 2.5), 32)
    fu_.cyl(.735, .4, k.paint("#f3eee0", .05), at(-2.4, 0, 4.5) @ rot(y=-5) @ at(0, 0, 1.6), 32)
    s.add("funnel", fu_.obj("funnel", .02), "funnel", "deck_house", "steamer")
    ma = M(S)
    ma.rod((6.6, 0, 2.6), (6.6, 0, 9.2), .13, k.wood("#c79a5e"), 14, .07)
    for y in (-1.6, 1.6):
        ma.rod((6.6, 0, 8.6), (3.4, y, 4.4), .025, k.cloth("#3a3a3a"), 6)
        ma.rod((6.6, 0, 8.6), (9.8, y * .4, 3.3), .025, k.cloth("#3a3a3a"), 6)
    s.add("mast", ma.obj("mast"), "mast", "hull", "steamer")
    fg = M(S)
    fg.grid(lambda u, v: (6.6 - 1.7 * u, .12 * np.sin(u * 8), 8.1 + .95 * v - .1 * u), 24, 8, k.cloth("#f0c23c", 120, pattern="stripe", second="#d8402f", scale=.6))
    s.add("flag", fg.obj("flag", solid=.01, smooth=180), "flag", "mast", "steamer", bend([(S @ at(6.6 - 1.7 * u, 0, 8.55)).translation for u in np.linspace(0, 1, 6)], -35, 35))
    # quay
    q = M()
    for i in range(15):
        for j in range(5):
            q.box((1.48, 1.18, .5), k.plaster(["#b9b0a0", "#a9a194", "#c3b9a4"][(i * 5 + j) % 3], .2, .5), at(-10.5 + i * 1.5 + .7 * (j % 2), 1.4 + j * 1.2, 1.45 + k.RNG.normal() * .006))
    q.box((24, .5, 3), k.rubble("#8f8676", 2), at(0, 7.45, .2))
    q.box((24, .7, .28), k.rubble("#c3b9a5", 3), at(0, 7.3, 1.76))
    s.add("quay", q.obj("quay", .02), "quay", role="scene")
    # crane
    X = at(-3.7, 5.7, 1.75)
    ye, ir = k.paint("#e8a72b", .12, "#7a3a18"), k.metal("#4a5058", .5, .2)
    b = M(X)
    b.lathe([(1.0, 0), (1.0, .16), (.75, .24), (.55, 1.4), (.62, 1.5), (.62, 1.62)], k.paint("#3f5566", .15), n=40)
    s.add("crane_foot", b.obj("crane_foot", .015), "crane foot", group="crane")
    cb = M(X @ at(0, 0, 1.62) @ rot(z=-12))
    cb.cyl(.75, .14, ir, n=36)
    cb.box((1.5, 1.15, 1.5), ye, at(-.35, 0, .92))
    cb.box((1.7, 1.35, .1), k.paint("#3f5566", .15), at(-.35, 0, 1.72))
    cb.box((.7, .05, .65), k.glass("#7fb6cc"), at(-.1, -.58, 1.15))
    cb.box((.05, .8, .65), k.glass("#7fb6cc"), at(.41, 0, 1.15))
    cb.box((.6, 1.1, .7), k.paint("#3f5566", .15), at(-1.35, 0, .55))
    cb.beam((-.6, 0, 1.75), (-.2, 0, 3.0), .12, .1, ye)
    cb.beam((.35, 0, 1.75), (-.2, 0, 3.0), .1, .1, ye)
    A = X @ at(0, 0, 1.62) @ rot(z=-12)
    s.add("crane_cab", cb.obj("crane_cab", .015), "crane cab", "crane_foot", "crane", turn((A @ at(0, 0, .2)).translation, Z, -25, 25))
    J0, J1 = A @ V((.35, 0, .5)), A @ V((6.4, 0, 6.6))
    j = M()
    T = look(J0, J1)
    LL = (J1 - J0).length
    for x, y in ((-.2, -.2), (.2, -.2), (-.2, .2), (.2, .2)):
        j.beam(T @ V((x * .5, y * .5, 0)), T @ V((x * .5, y * .5, LL)), .06, .06, ye)
        j.beam(T @ V((x, y, LL * .12)), T @ V((x, y, LL * .88)), .06, .06, ye)
    n = 15
    for i in range(n):
        z0, z1 = LL * (.12 + .76 * i / n), LL * (.12 + .76 * (i + 1) / n)
        for a in range(4):
            c_ = [(-.2, -.2), (.2, -.2), (.2, .2), (-.2, .2)]
            j.beam(T @ V((*c_[a], z0)), T @ V((*c_[(a + 1) % 4], z1)), .035, .035, ye)
    j.cyl(.24, .12, ir, at(*J1) @ rot(z=-12) @ rot(x=90) @ at(0, 0, -.06), 24)
    s.add("jib", j.obj("jib", .003), "jib", "crane_cab", "crane", turn(J0, A.to_3x3() @ V((0, -1, 0)), -14, 10, half=.25))
    dv = A.to_3x3() @ V((.24, 0, 0))
    top = J1 + dv
    st = M()
    st.rod(A @ V((-.2, 0, 3.0)), J1, .022, k.cloth("#33363a"), 6)
    s.add("stay", st.obj("stay"), "stay of the jib", "jib", "crane")
    end = V((top.x, top.y, 3.95))
    rp = M()
    rp.rod(top, end, .025, k.cloth("#33363a"), 6)
    rp.box((.22, .16, .34), ir, at(end.x, end.y, end.z - .1))
    a = np.linspace(-.4, 3.6, 16)
    rp.tube(np.c_[end.x + .11 * np.sin(a) * -1, 0 * a + end.y, end.z - .42 + .11 * np.cos(a)], .028, ir, 8)
    s.add("hoist_rope", rp.obj("hoist_rope", .003), "rope and hook", "jib", "crane", pendulum(top, (0, -1, 0), 9))
    lo = M(at(end.x, end.y, end.z - 1.95) @ rot(z=16))
    wd_ = k.wood("#c39055", vary=.7)
    k.planks(lo, at(0, -.52, 0), 1.3, .95, wd_, .24, .04, vertical=False)
    k.planks(lo, at(0, .52, 0), 1.3, .95, wd_, .24, .04, vertical=False)
    for sx in (-1, 1):
        k.planks(lo, at(sx * .64, 0, 0) @ rot(z=90), 1.02, .95, wd_, .24, .04, vertical=False)
        for y in (-.55, .55):
            lo.box((.1, .05, .98), wd_, at(sx * .58, y, .48))
    k.planks(lo, at(0, 0, .97) @ rot(x=90) @ at(0, 0, -.53), 1.36, 1.06, wd_, .2, .04)
    lo.beam((-.55, -.56, .1), (.55, -.56, .86), .1, .04, wd_)
    for sx in (-.64, .64):
        for sy in (-.52, .52):
            lo.rod((sx, sy, .98), (0, 0, 1.48), .02, k.cloth("#33363a"), 6)
    s.add("crate", lo.obj("crate", .006), "crate on the hook", "hoist_rope", "crane")
    # near things on the quay
    ba = M()
    for (x, y, tl) in ((2.3, 5.85, 0), (3.15, 6.1, 0), (2.75, 5.65, 1)):
        T = at(x, y, 1.72 + (.86 if tl else 0))
        ba.lathe([(.3, 0), (.36, .2), (.385, .42), (.36, .65), (.3, .84), (.27, .84), (.27, .8), (.01, .8)], k.wood("#9a6a3c"), T, 28, caps=False)
        for z, r in ((.08, .33), (.26, .372), (.58, .372), (.76, .33)):
            ba.lathe([(r, z - .03), (r + .008, z - .03), (r + .008, z + .03), (r, z + .03)], ir, T, 32, caps=False)
    s.add("barrels", ba.obj("barrels", .003), "barrels")
    bo = M(at(-.1, 6.3, 1.88))
    bo.lathe([(.24, 0), (.26, .05), (.16, .1), (.15, .34), (.24, .42), (.24, .5), (.12, .56), (.01, .57)], k.paint("#33383d", .2), n=32)
    a = np.linspace(0, 1, 60)
    s.add("bollard", bo.obj("bollard"), "bollard", group="mooring")
    rr = M()
    t_ = np.linspace(0, 1, 30)
    e = S @ V((-9.8, -1.4, 3.2))
    rr.tube(np.c_[-.1 + (e.x + .1) * t_, 6.3 + (e.y - 6.3) * t_, 2.18 + (e.z - 2.18) * t_ - 1.5 * np.sin(t_ * np.pi)], .035, k.cloth("#c7b083"), 7)
    rr.ring(.17, .035, k.cloth("#c7b083"), at(-.1, 6.3, 2.18), 30, 7)
    s.add("mooring_rope", rr.obj("mooring_rope", smooth=180), "mooring rope", "bollard", "mooring")
    return s


@scene
def market_street():
    s = Scene("Street of shops with a hand cart", "flat", {"exposure": .25, "sat": 1.1, "ink": {"width": 1.5},
              "inks": {"sky": {"width": 0, "inner": 0}, "road": {"width": 0, "inner": .35}, "far_houses": {"width": 1.1, "inner": .6}, "tree": {"inner": .1}, "tub_plants": {"inner": .15}, **{n: {"inner": .4} for n in ("house_left", "house_left_back", "house_right", "house_right_back")}}})
    k.haze(k.lin("#dfe4e6"), 170)
    k.sky("#66aee0", "#f3efe0", .4, 1.0, "#ffffff", "#c2ccd6", 1.3, 6.1)
    k.sun(50, 62, 3.8, "#fff0d0", .8)
    k.camera((.4, -1.5, 1.65), (.2, 14, 2.5), 28, (1280, 1024))
    s.add("sky", None, "sky", role="scene")
    rd = M()
    rd.grid(lambda u, v: ((u - .5) * 16, -2 + 75 * v, .0 * u), 40, 160, k.cobble("#a59c90", 4.2))
    for sx in (-1, 1):
        rd.box((2.4, 76, .14), k.rubble("#b9b2a4", 2, 1, 0), at(sx * 4.4, 36, .05))
    s.add("road", rd.obj("road", .02), "street", role="scene")
    fh = M()
    cols = ["#e3c9a0", "#cfd8d2", "#e0a58a", "#d9cfae", "#b8c8d6", "#e8d9b8"]
    for i in range(7):
        y = 34 + i * 5.5
        for sx in (-1, 1):
            h = 7 + k.RNG.uniform(0, 3)
            T = at(sx * 8.2, y, 0) @ rot(z=-90 * sx)
            house(fh, T, 5.4, 5, h, 2.6, k.plaster(cols[(i + (sx > 0) * 3) % 6], .1, 0), k.paint("#b5583f", 0, rough=.9), .2, (.5, .6))
            for x in (-1.6, 0, 1.6):
                for z in (2.6, 5.0):
                    win(fh, T @ at(x, -2.52, z), .8, 1.3)
    T = at(0, 74, 0)
    fh.box((5, 5, 14), k.plaster("#d9cfb8", .1, 0), at(0, 76, 7))
    fh.cyl(3.6, 7, k.paint("#5f7f86", 0), at(0, 76, 14) @ rot(z=45), 4, .05)
    s.add("far_houses", fh.obj("far_houses", .02), "houses down the street and a tower", role="scene")
    for nm, sx, y, col, w_, sh in (("house_left", -1, 11, "#e6b877", 8.0, "#8c3b34"), ("house_left_back", -1, 20.5, "#a9c4bd", 9.5, "#e8dcc0"), ("house_right", 1, 13.5, "#d98f6e", 10, "#3f6f6a"), ("house_right_back", 1, 24, "#e9dcb6", 9, "#5d7fa0")):
        b = M(at(sx * 8.0, y, 0) @ rot(z=-90 * sx))
        house(b, at(), w_, 5, 6.6, 2.8, k.plaster(col, .1, .15), k.paint("#a9543c", .05, rough=.9), .3, (.36, .46))
        for x in np.linspace(-w_ / 2 + 1.3, w_ / 2 - 1.3, 3):
            win(b, at(x, -2.53, 4.9), .95, 1.45, shutters=k.paint(sh, .1))
        b.box((w_ - .8, .1, 2.3), k.glass("#6f97a3"), at(0, -2.5, 1.55))
        for x in np.linspace(-w_ / 2 + .4, w_ / 2 - .4, 5):
            b.box((.16, .2, 2.7), k.paint(sh, .1), at(x, -2.52, 1.4))
        b.box((w_ - .6, .25, .55), k.paint(sh, .1), at(0, -2.54, 2.95))
        b.box((w_ - .6, .2, .45), k.paint(sh, .1), at(0, -2.52, .27))
        s.add(nm, b.obj(nm, .012), {"house_left": "shop on the left", "house_left_back": "second shop on the left", "house_right": "shop on the right", "house_right_back": "second shop on the right"}[nm])
    for nm, sx, y, L, c1, c2 in (("awning_left", -1, 10.2, 3.6, "#d8483a", "#f6eeda"), ("awning_right", 1, 14.2, 4.2, "#2f8a86", "#f6eeda")):
        a = M()
        x0, x1 = sx * 5.45, sx * 3.7
        a.grid(lambda u, v: (x0 + (x1 - x0) * v, y + (u - .5) * L, 3.05 - .75 * v - .06 * np.sin(v * np.pi)), 2 * 14 + 1, 14, k.cloth(c1, 300, pattern="stripe", second=c2, scale=2.2), size=(L, 1.9))
        a.grid(lambda u, v: (x1 + 0 * u, y + (u - .5) * L, 2.3 - v * (.2 + .07 * np.abs(np.sin(u * L * 2.2 * np.pi)))), 120, 6, k.cloth(c1, 300, pattern="stripe", second=c2, scale=2.2), size=(L, .3))
        for e in (-.5, .5):
            a.rod((x0, y + e * L, 2.1), (x1, y + e * L, 2.3), .02, k.metal("#33363a"), 8)
        n = np.cross([0, 1, 0], [x1 - x0, 0, -.75])
        s.add(nm, a.obj(nm, solid=.012, smooth=60), "awning on the " + nm[7:], "house_" + nm[7:], "house_" + nm[7:] + "_front",
              swing((x0, y, 3.05), (0, 1, 0), n, -30, 25))
    for nm, x, y in (("lamp_post", 2.75, 7.6), ("lamp_post_far", -2.9, 17.5)):
        l = M(at(x, y, .1))
        gm = k.paint("#2c4a42", .05)
        l.lathe([(.15, 0), (.16, .1), (.1, .2), (.085, .7), (.05, .78), (.045, 2.9), (.08, 2.95), (.03, 3.05)], gm, n=20)
        l.beam((-.3, 0, 2.7), (.3, 0, 2.7), .03, .03, gm)
        l.cyl(.1, .38, k.glow("#fff0c4", 1.1), at(0, 0, 3.1), 6, .17)
        for i in range(6):
            q = np.array([math.cos(i * math.pi / 3), math.sin(i * math.pi / 3)])
            l.beam((*(q * .105), 3.08), (*(q * .18), 3.49), .022, .022, gm)
        l.cyl(.23, .18, gm, at(0, 0, 3.48), 6, .05)
        l.ball(.045, gm, at(0, 0, 3.69), 12)
        s.add(nm, l.obj(nm, .003), "street lamp" if y < 10 else "street lamp farther away")
    # hanging sign on the right house
    ar = M(at(5.4, 9.6, 3.5))
    ar.rod((0, 0, 0), (-1.15, 0, 0), .022, k.metal("#2f2f33"))
    ar.tube([(0, 0, -.5), (-.3, 0, -.36), (-.55, 0, -.14), (-.8, 0, 0)], .015, k.metal("#2f2f33"))
    s.add("sign_arm", ar.obj("sign_arm"), "arm of the hanging sign", "house_right", "hanging_sign")
    sg = M(at(4.72, 9.6, 3.5))
    for x in (-.25, .25):
        sg.rod((x, 0, 0), (x, 0, -.14), .008, k.metal("#2f2f33"), 6)
    sg.box((.78, .05, .62), k.paint("#24506b", .05), at(0, 0, -.45))
    a = np.radians(np.linspace(-60, 240, 20))
    sg.plate(np.r_[np.c_[.16 * np.cos(a), .16 * np.sin(a)]], .07, k.paint("#f0c23c", .05), at(0, 0, -.42) @ rot(x=90))
    sg.box((.36, .07, .05), k.paint("#f0c23c", .05), at(0, 0, -.62))
    s.add("sign", sg.obj("sign", .006), "hanging sign", "sign_arm", "hanging_sign", pendulum((4.72, 9.6, 3.5), (0, -1, 0), 14))
    # hand cart with fruit
    C = at(-1.55, 6.3, .02) @ rot(z=-24)
    c = M(C)
    gr = k.paint("#3f7f56", .15)
    k.planks(c, at(0, 0, .78) @ rot(x=90) @ at(0, 0, -.5), 1.9, 1.0, k.wood("#b98d5c"), .19)
    for y in (-.5, .5):
        c.box((1.95, .04, .24), gr, at(0, y, .88))
        c.beam((.9, y * .84, .74), (1.75, y * .84, .95), .06, .06, gr)
    for x in (-.96, .96):
        c.box((.04, 1.0, .24), gr, at(x, 0, .88))
    for x, y in ((-.85, -.4), (-.85, .4), (.85, -.4), (.85, .4)):
        if x > 0:
            c.beam((x, y, 0), (x, y, .75), .06, .06, gr)
    c.rod((-.35, -.62, .46), (-.35, .62, .46), .03, k.metal("#33363a"))
    c.box((.12, 1.0, .3), gr, at(-.35, 0, .62))
    s.add("cart", c.obj("cart", .006), "hand cart", group="hand_cart")
    fr = M(C)
    for i in range(150):
        g = int(i % 5 * .6)
        x, y = -.8 + 1.6 * ((i * .618) % 1), k.RNG.uniform(-.4, .4)
        kd = int((x + .8) / .54)
        r = (.062, .05, .07)[min(kd, 2)]
        fr.ball(r, k.paint(["#d8432f", "#f0a92c", "#6fa03a"][min(kd, 2)], 0, rough=.35, dirt=0), at(x, y, .84 + r + .07 * (i % 2) * (1 - abs(y) * 1.5)), 14)
    s.add("fruit", fr.obj("fruit", smooth=180), "fruit on the cart", "cart", "hand_cart")
    for nm, y in (("cart_wheel_far", .6), ("cart_wheel_near", -.6)):
        w = M(C @ at(-.35, y, .46) @ rot(x=90))
        wheel(w, .46, k.paint("#c9543a", .1), k.metal("#33363a"), 10, .06, .05)
        s.add(nm, w.obj(nm, .003), "near wheel of the cart" if y < 0 else "far wheel of the cart", "cart", "hand_cart",
              turn((C @ at(-.35, y, .46)).translation, C.to_3x3() @ V((0, -1, 0))))
    pa = M(C)
    pa.rod((.3, .1, .9), (.3, .1, 2.35), .022, k.wood("#d9b27c"))
    s.add("parasol_pole", pa.obj("parasol_pole"), "pole of the parasol", "cart", "hand_cart")
    pr = M(C @ at(.3, .1, 2.2) @ rot(x=6, y=-5))
    n = 8
    for i in range(n):
        a0, a1 = i * 2 * np.pi / n, (i + 1) * 2 * np.pi / n
        def f(u, v, a0=a0, a1=a1):
            a = a0 + (a1 - a0) * u
            r = 1.0 * v * (1 - .06 * np.sin(u * np.pi))
            return r * np.cos(a), r * np.sin(a), .42 * (1 - v ** 1.7) - .03 * np.sin(u * np.pi) * v
        pr.grid(f, 9, 12, k.cloth(["#f0c23c", "#fff6e2"][i % 2], 300))
    pr.ball(.03, k.wood("#d9b27c"), at(0, 0, .45), 10)
    s.add("parasol", pr.obj("parasol", solid=.01, smooth=70), "parasol", "parasol_pole", "hand_cart", bend([(C @ at(.3, .1, z)).translation for z in (.95, 1.6, 2.6)], -10, 10))
    tb = M(at(2.6, 4.6, .1))
    tb.box((.7, .55, .5), k.paint("#2f5f7a", .12), at(0, 0, .26))
    s.add("tub", tb.obj("tub", .01), "plant tub", group="plant_tub")
    tp = M()
    k.bush(tp, (2.6, 4.6, .58), (.36, .3, .42), k.leaf("#4a8a3c", "#8ab04a", .25), k.bark(), .09, 2200, 6)
    s.add("tub_plants", tp.obj("tub_plants"), "shrub in the tub", "tub", "plant_tub")
    bi = M()
    for i, (x, y, z, a) in enumerate(((-3.2, 4.4, .12, 20), (-3.05, 4.5, .47, 8))):
        T = at(x, y, z) @ rot(z=a)
        for zz in (.05, .17, .29):
            for yy in (-.24, .24):
                bi.box((.62, .02, .09), k.wood("#cf9f63", vary=.8), T @ at(0, yy, zz))
            for xx in (-.31, .31):
                bi.box((.02, .5, .09), k.wood("#cf9f63", vary=.8), T @ at(xx, 0, zz))
        bi.box((.6, .48, .02), k.wood("#cf9f63"), T @ at(0, 0, .02))
        for j in range(16):
            bi.ball(.075, k.paint(["#8f4a7a", "#e07a35"][i], 0, rough=.4, dirt=0), T @ at(-.22 + .148 * (j % 4), -.17 + .115 * (j // 4), .27), 12)
    s.add("fruit_boxes", bi.obj("fruit_boxes", .002), "fruit boxes")
    return s
