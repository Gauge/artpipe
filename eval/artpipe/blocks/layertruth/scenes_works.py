"""Indoors with machines and furniture: an engine hall, a long-case clock, an attic with a chest, a sitting room."""
import math

import numpy as np

import furniture as fu
import kit as k
from kit import M, at, look, rot
from scenes import Scene, bend, pendulum, scene, slide, swing, turn
from scenes_rooms import HERE_TEX

Z = (0, 0, 1)
V = k.Vector


def gear(mm, R, w, teeth, m, spokes=5, hub=.18):
    """Toothed wheel in x/y about the origin."""
    n = teeth * 4
    p = []
    d = 2.2 * R / teeth
    for i in range(teeth):
        a = i * 2 * math.pi / teeth
        s = 2 * math.pi / teeth
        for f, r in ((-.27, R - d * .55), (-.16, R + d * .45), (.16, R + d * .45), (.27, R - d * .55)):
            p.append((r * math.cos(a + f * s), r * math.sin(a + f * s)))
    p = np.array(p)
    inn = np.array([(np.cos(np.arctan2(y, x)), np.sin(np.arctan2(y, x))) for x, y in p]) * R * .8
    v = np.r_[np.c_[p, np.full(n, -w / 2)], np.c_[p, np.full(n, w / 2)], np.c_[inn, np.full(n, -w / 2)], np.c_[inn, np.full(n, w / 2)]]
    i = np.arange(n)
    j = (i + 1) % n
    q = np.r_[np.stack([i, j, j + n, i + n], -1), np.stack([i + 2 * n, i + 3 * n, j + 3 * n, j + 2 * n], -1),
              np.stack([i + n, j + n, j + 3 * n, i + 3 * n], -1), np.stack([i, i + 2 * n, j + 2 * n, j], -1)]
    mm.add(v, [q], v, m)
    for a in range(spokes):
        b = a * 2 * math.pi / spokes
        c, s = math.cos(b), math.sin(b)
        mm.beam((c * R * hub * .7, s * R * hub * .7, 0), (c * R * .84, s * R * .84, 0), .13 * R, w * .45, m, math.degrees(0))
    mm.lathe([(.05 * R, -w * .7), (hub * R, -w * .7), (hub * R * 1.1, 0), (hub * R, w * .7), (.05 * R, w * .7)], m, n=32)


@scene
def machine_hall():
    s = Scene("Engine hall with flywheel and belt", "photo", {"exposure": .5, "warm": .02})
    k.sky("#9fc0dc", "#e9eef0", .2, .7)
    k.camera((-1.6, -1.2, 1.75), (.5, 6, 1.55), 27, (1400, 1000))
    k.area((-6.7, 4, 4.2), (0, 5, .5), (5, 2.5), 1000, "#e4eefc", 140)
    k.area((0, -1, 5), (0, 5, 0), (5, 3), 260, "#fff2de")
    br = k.brick("#96543c", "#b9ab95", .24, .078, .35)
    w = M()
    fu.wall(w, (-7, 11), (7.5, 11), 5.5, br, [(2.2 + i * 3.3, 4.2 + i * 3.3, 1.7, 4.4) for i in range(4)])
    fu.wall(w, (7.5, 11), (7.5, -2), 5.5, br)
    for i in range(5):
        w.box((.5, .3, 5.5), br, at(-5.8 + i * 3.3, 10.85, 2.75))
    fu.wall(w, (-7, -2), (-7, 11), 5.5, br)
    w.box((15.5, 14, .15), k.wood("#6d5640", .7, .5), at(.2, 4.6, 5.6))
    for i in range(6):
        w.box((15.5, .22, .35), k.metal("#4d565a", .5, .3), at(.2, .5 + i * 2.1, 5.35))
    s.add("walls", w.obj("walls"), "brick walls and roof", role="scene")
    wi = M()
    for i in range(4):
        x = -7 + 3.2 + i * 3.3
        wi.box((2.0, .04, 2.7), k.glow("#dfeaf4", 1.7), at(x, 11.12, 3.05))
        ir = k.metal("#3b4244", .5, .2)
        for j in range(5):
            wi.box((.04, .05, 2.7), ir, at(x - 1 + j * .5, 11.05, 3.05))
        for j in range(7):
            wi.box((2.0, .05, .04), ir, at(x, 11.05, 1.7 + j * .45))
        wi.box((2.3, .3, .1), k.rubble("#a7a094", 5), at(x, 10.95, 1.65))
    s.add("windows", wi.obj("windows"), "factory windows", role="scene")
    f = M()
    tl = [k.ceramic("#8f8577", .3), k.ceramic("#6d5f55", .3)]
    for i in range(30):
        for j in range(26):
            f.box((.497, .497, .03), tl[(i + j) % 2], at(-7.2 + i * .5, -1.6 + j * .5, -.015 + k.RNG.normal() * .0008))
    f.box((16, 14, .04), k.plaster("#4d463e"), at(0, 4.5, -.05))
    s.add("floor", f.obj("floor", .003), "tiled floor", role="scene")
    # line shaft with pulleys
    ir, gn, brs, stl = k.metal("#50565a", .4, .15), k.paint("#2f5a4a", .2, "#5a4636", .35), k.metal("#c39a4c", .25), k.metal("#b7bcc0", .22)
    sh = M()
    for x in (-3.6, 0, 3.6):
        sh.box((.16, .35, 1.2), gn, at(x, 8.3, 4.9))
        sh.box((.34, .4, .3), gn, at(x, 8.3, 4.25))
    s.add("shaft_hangers", sh.obj("shaft_hangers", .015), "hangers of the line shaft", group="line_shaft")
    ls = M()
    ls.rod((-4.6, 8.3, 4.2), (4.6, 8.3, 4.2), .045, stl, 18)
    for x, r in ((-1.6, .55), (.95, .4), (2.2, .62)):
        P = at(x, 8.3, 4.2) @ rot(y=90)
        ls.lathe([(r - .03, -.13), (r, -.12), (r + .012, 0), (r, .12), (r - .03, .13), (r - .03, -.13)], ir, P, 48, caps=False)
        for i in range(6):
            a = i * math.pi / 3
            ls.rod(P @ V((.05 * math.cos(a), .05 * math.sin(a), 0)), P @ V((r * math.cos(a), r * math.sin(a), 0)), .022, ir, 8)
        ls.cyl(.09, .26, ir, P @ at(0, 0, -.13), 20)
    s.add("line_shaft", ls.obj("line_shaft"), "line shaft with pulleys", "shaft_hangers", "line_shaft", turn((0, 8.3, 4.2), (-1, 0, 0), half=.05))
    # engine: bed, cylinder, crosshead, rod, crank, flywheel; motion plane x/z at y = 5
    E = "engine"
    c = np.array([2.35, 5.3, 1.45])
    bd = M()
    bd.box((6.2, 1.7, .3), k.rubble("#8f8a80", 3, 1.1, 0), at(.3, 5.4, .15))
    bd.box((5.4, .8, .45), gn, at(.1, 5.3, .52))
    for x in (-1.9, -.4, 1.1):
        bd.box((.35, .95, .55), gn, at(x, 5.3, .55))
    bd.box((.5, .5, .95), gn, at(2.35, 5.0, .95), (1, 1))
    bd.box((.5, .3, .95), gn, at(2.35, 6.25, .95))
    bd.lathe([(.2, 0), (.24, .02), (.24, .3), (.2, .32)], brs, at(2.35, 4.86, 1.45) @ rot(x=-90), 32)
    for z in (1.18, 1.72):
        bd.box((1.7, .28, .09), stl, at(-.05, 5.3, z))
    for x in (-.88, .8):
        for z in (1.0, ):
            bd.box((.12, .3, .5), gn, at(x, 5.3, z))
    s.add("engine_bed", bd.obj("engine_bed", .018), "engine bed", group=E)
    cy = M(at(-2.55, 5.3, 1.45) @ rot(y=90))
    cy.lathe([(.36, 0), (.5, .02), (.5, .1), (.42, .12), (.42, 1.3), (.5, 1.32), (.5, 1.42), (.2, 1.44), (.16, 1.6), (.06, 1.6)], gn, n=48)
    for z in (.3, .55, .8, 1.05):
        cy.lathe([(.424, z - .02), (.43, z - .02), (.43, z + .02), (.424, z + .02)], brs, n=48)
    for i in range(12):
        a = i * math.pi / 6
        cy.cyl(.025, .04, stl, at(.46 * math.cos(a), .46 * math.sin(a), 1.41), 6)
        cy.cyl(.025, .04, stl, at(.46 * math.cos(a), .46 * math.sin(a), -.03), 6)
    cy.box((.4, .55, 1.0), gn, at(-.55, 0, .7))
    cy.tube([(-.75, 0, .7), (-1.1, 0, .7), (-1.25, 0, .5), (-1.25, 0, -.8), (-1.25, .4, -1.2), (-1.25, 3.5, -1.2)], .11, ir, 18)
    s.add("cylinder", cy.obj("cylinder", .01), "steam cylinder with pipe", "engine_bed", E)
    ang = math.radians(-38)
    rc = .42
    pin = c + [rc * math.cos(ang), -.62, -rc * math.sin(ang)]
    L = 2.35
    cross = np.array([pin[0] - math.sqrt(L ** 2 - (pin[2] - c[2]) ** 2), c[1] - .0, c[2]])
    ch = M()
    ch.rod((-1.15, 5.3, 1.45), cross, .045, stl, 18)
    ch.box((.32, .3, .42), ir, at(*cross))
    ch.cyl(.07, .5, brs, at(cross[0], cross[1] - .42, cross[2]) @ rot(x=-90), 20)
    s.add("crosshead", ch.obj("crosshead", .01), "piston rod and crosshead", "engine_bed", E, slide(cross, cross - [.6, 0, 0], -.6, .35))
    cr = M()
    q = cross - [0, .34, 0]
    pq = np.array([pin[0], q[1], pin[2]])
    cr.beam(q, pq, .11, .055, stl)
    for u, r in ((q, .12), (pq, .15)):
        cr.lathe([(r * .5, -.05), (r, -.05), (r, .05), (r * .5, .05)], brs, at(*u) @ rot(x=90), 28)
    s.add("connecting_rod", cr.obj("connecting_rod", .008), "connecting rod", "crosshead", E, turn(q, (0, -1, 0), -12, 12, half=.12))
    fw = M(at(*(c + [0, .3, 0])) @ rot(x=90))
    R = 1.38
    fw.lathe([(R - .17, -.11), (R, -.13), (R + .012, 0), (R, .13), (R - .17, .11), (R - .17, -.11)], k.paint("#8f2f28", .15, "#4b4440", .3), n=96, caps=False)
    for i in range(6):
        a = i * math.pi / 3 + .3
        fw.beam((.12 * math.cos(a), .12 * math.sin(a), 0), ((R - .12) * math.cos(a), (R - .12) * math.sin(a), 0), .13, .09, k.paint("#8f2f28", .15, "#4b4440", .3))
    fw.cyl(.2, .4, k.paint("#8f2f28", .15), at(0, 0, -.2), 32)
    s.add("flywheel", fw.obj("flywheel", .012), "flywheel", "engine_bed", E, turn(c + [0, .3, 0], (0, -1, 0)))
    cw = M()
    cw.rod(c - [0, .55, 0], c + [0, 1.1, 0], .09, stl, 24)
    d = np.array([math.cos(ang), 0, -math.sin(ang)])
    side = c - [0, .62, 0]
    cw.beam(side - d * .3, side + d * (rc + .1), .24, .09, ir, 90)
    cw.cyl(.055, .3, stl, at(*(side + d * rc + [0, .1, 0])) @ rot(x=90), 20)
    s.add("crank", cw.obj("crank", .012), "crank and shaft", "flywheel", E)
    bt = M()
    a0, a1 = c + [0, .3, 0], np.array([2.2, 8.3, 4.2])
    lt = k.leather("#6d4a30")
    for sg in (-1, 1):
        b0, b1 = a0 + [sg * R * .97, -.0, .2], a1 + [sg * .0, sg * .62, 0]
        v = np.array([b0 + [0, -.1, 0], b0 + [0, .1, 0], b1 + [.1, 0, 0], b1 + [-.1, 0, 0]])
        v[[2, 3]] = [b1 + [.1, 0, 0], b1 - [.1, 0, 0]] if sg > 0 else [b1 + [.1, 0, 0], b1 - [.1, 0, 0]]
        bt.add(v, [[[0, 1, 2, 3]]], [[0, 0, 0], [0, .2, 0], [4, .2, 0], [4, 0, 0]], lt)
    s.add("belt", bt.obj("belt", solid=.012), "drive belt", group="line_shaft")
    # governor in front of the cylinder
    G = np.array([-.62, 4.6, 1.0])
    go = M(at(*G))
    go.lathe([(.12, -.05), (.12, 0), (.05, .06), (.035, .2), (.03, .85), (.05, .87)], brs, n=24)
    go.box((.3, .8, .08), gn, at(0, .35, -.06))
    s.add("governor_post", go.obj("governor_post", .004), "post of the governor", "engine_bed", E)
    for sg, nm in ((-1, "left"), (1, "right")):
        o = np.array([sg * .035, 0, .84])
        e = o + [sg * .27, 0, -.36]
        g = M(at(*G))
        g.rod(o, e, .013, stl, 10)
        g.ball(.085, brs, at(*e), 28)
        s.add(f"governor_arm_{nm}", g.obj(f"governor_arm_{nm}"), f"{nm} ball arm of the governor", "governor_post", E,
              turn(G + o, (0, -1, 0), -22 if sg > 0 else -22, 22, half=.02))
    # gauge board and lever on the near left
    gb = M(at(-3.1, 4.3, 0) @ rot(z=22))
    gb.box((1.15, .1, 1.05), k.wood("#5c3a24", .3), at(0, 0, 1.6))
    for x in (-.45, .45):
        gb.beam((x, .1, 0), (x, .06, 2.0), .08, .08, ir)
    gT = at(-3.1, 4.3, 0) @ rot(z=22)
    for x, z in ((-.28, 1.75), (.28, 1.75)):
        gb.lathe([(.21, 0), (.215, .06), (.19, .075), (.185, .03), (.01, .03)], brs, at(x, -.05, z) @ rot(x=90), 44, caps=False)
        gb.cyl(.186, .004, k.ceramic("#efe8d6", .3), at(x, -.095, z) @ rot(x=90), 40)
        for i in range(21):
            a = math.radians(-135 + i * 13.5)
            gb.box((.006 if i % 5 == 0 else .003, .002, .03 if i % 5 == 0 else .015), k.paint("#1c1a18", 0), at(x, -.101, z) @ rot(y=math.degrees(a)) @ at(0, 0, .15))
    s.add("gauge_board", gb.obj("gauge_board", .005), "gauge board", group="gauges")
    for nm, x, a in (("left", -.28, -60), ("right", .28, 35)):
        nd = M(gT @ at(x, -.106, 1.75) @ rot(y=a))
        nd.plate([(-.007, -.04), (.007, -.04), (.003, .14), (-.003, .14)], .003, k.paint("#a5271f", 0), rot(x=90))
        nd.cyl(.016, .008, brs, rot(x=90), 16)
        s.add(f"needle_{nm}", nd.obj(f"needle_{nm}"), f"{nm} gauge needle", "gauge_board", "gauges",
              turn((gT @ at(x, -.106, 1.75)).translation, gT.to_3x3() @ V((0, -1, 0)), -60, 90))
    lv = M()
    p0 = np.array([-1.75, 3.7, .28])
    lv.rod(p0, p0 + [-.28, 0, 1.15], .022, stl, 14)
    lv.rod(p0 + [-.28, 0, 1.15], p0 + [-.335, 0, 1.38], .034, k.wood("#3d2416", .25), 16)
    lb = M()
    lb.box((.62, .26, .2), gn, at(p0[0], p0[1], .1))
    a = np.radians(np.linspace(40, 140, 18))
    lb.plate(np.r_[np.c_[np.cos(a), np.sin(a)] * .52, (np.c_[np.cos(a), np.sin(a)] * .44)[::-1]], .02, ir, at(p0[0], p0[1] + .05, p0[2] - .02) @ rot(x=90))
    s.add("lever_base", lb.obj("lever_base", .008), "base of the lever", group="lever")
    s.add("lever", lv.obj("lever"), "lever", "lever_base", "lever", turn(p0, (0, -1, 0), -5, 32, half=.04))
    # gears on a bench, near right
    be = fu.table("bench", at(3.0, 3.15, 0) @ rot(z=-6), 1.9, .75, .86, k.wood("#7d5c3e", .5, old=.2), .09, .12, turned=False)
    s.add("bench", be, "work bench", group="bench")
    BT = at(3.0, 3.15, .86) @ rot(z=-6)
    st = M(BT)
    st.box((1.15, .3, .05), ir, at(-.1, .1, .025))
    for x in (-.42, .27):
        st.box((.07, .07, .45), ir, at(x, .16, .24))
    s.add("gear_stand", st.obj("gear_stand", .004), "stand of the gears", "bench", "bench")
    r1, r2 = .3, .2
    x1, x2, zz = -.42, -.42 + .3 + .2 + .185, .46
    for nm, x, r, t, ph, z in (("gear_large", -.42, .32, 28, 0, .46), ("gear_small", .06, .16, 14, 12.86, .46)):
        g = M(BT @ at(x, .02, z) @ rot(x=90) @ rot(z=ph))
        gear(g, r, .06, t, brs if r > .2 else stl)
        g.cyl(.022, .16, stl, at(0, 0, -.13), 14)
        s.add(nm, g.obj(nm, .002), "large gear" if r > .2 else "small gear", "gear_stand", "bench", turn((BT @ at(x, .02, z)).translation, BT.to_3x3() @ V((0, -1, 0))))
    oc = M(BT @ at(.62, -.08, 0))
    oc.lathe([(.07, 0), (.075, .01), (.075, .1), (.05, .15), (.02, .17), (.018, .2)], k.metal("#a8763c", .3), n=32)
    oc.tube([(.0, 0, .19), (.03, 0, .25), (.15, 0, .34)], [.012, .008, .004], k.metal("#a8763c", .3), 12)
    oc.tube([(-.07, 0, .04), (-.13, 0, .06), (-.13, 0, .13), (-.05, 0, .15)], .006, k.metal("#a8763c", .3), 8)
    s.add("oil_can", oc.obj("oil_can"), "oil can", "bench", "bench")
    # railing across the front
    rl = M()
    for i in range(8):
        x = -4.6 + i * 1.3
        rl.rod((x, 2.55, 0), (x, 2.55, .92), .02, brs, 14)
        rl.ball(.034, brs, at(x, 2.55, .93), 16)
        rl.cyl(.05, .02, brs, at(x, 2.55, 0), 18)
    for z in (.5, .9):
        rl.rod((-4.9, 2.55, z), (5, 2.55, z), .015, brs, 12)
    s.add("railing", rl.obj("railing"), "brass railing in front")
    return s


@scene
def long_clock():
    s = Scene("Tall clock beside a stair window", "painted", {"exposure": .05, "warm": .06, "sat": 1.12, "brush": {"size": 3.2, "relief_amount": .012},
              "brushes": {"clock_case": {"size": 2.2}, "dial": {"size": 1.3}, "hour_hand": {"size": .9}, "minute_hand": {"size": .9}, "pendulum": {"size": 1.6},
                          "weights": {"size": 1.6}, "clock_door": {"size": 2}, "cat": {"size": 2}, "plant": {"size": 2.2}}})
    k.sky("#9cc2e0", "#eef0ec", .2, .8)
    k.camera((.15, -.2, 1.45), (.05, 3.4, 1.24), 32, (1024, 1360))
    k.area((-2.6, 1.6, 2.2), (.6, 3.1, .9), (1.4, 1.8), 130, "#e3ecfb", 150)
    k.area((.8, -.2, 2.6), (.1, 3.2, .8), (1.6, 1.2), 45, "#ffe8c8")
    k.sun(33, -58, 3.2, "#ffd9a4", 1.0)
    wm = k.plaster("#9c6b52", .15, .1)
    wh = k.paint("#e9e0cc", .05, "#8a6d4a", .35, .3)
    w = M()
    fu.wall(w, (-2.2, 3.6), (2.2, 3.6), 5.4, wm, base=wh)
    w.box((4.6, .06, .1), wh, at(0, 3.57, 3.2))
    w.box((4.4, .05, .06), wh, at(0, 3.57, .95))
    for i in range(9):
        w.box((.4, .02, .6), wh, at(-1.95 + i * .49, 3.585, .56))
    s.add("wall", w.obj("wall", .003), "panelled wall", role="scene")
    s.add("floor", fu.floorboards(-2.6, 2.6, -.6, 3.7, k.wood("#9a6b42", .35, .35), .16).obj("floor", .002), "floor", role="scene")
    wd, br = k.wood("#6b3d22", .25, .3), k.metal("#c9a04c", .22)
    C = at(-.18, 3.3, 0)
    c = M(C)
    c.box((.56, .34, .5), wd, at(0, 0, .31))
    c.box((.62, .38, .12), wd, at(0, 0, .06))
    c.box((.6, .37, .05), wd, at(0, 0, .58))
    for x in (-.2, .2):
        c.box((.06, .26, 1.0), wd, at(x, 0, 1.1))
    c.box((.4, .02, 1.0), k.wood("#2b170d", .5), at(0, .12, 1.1))
    c.box((.46, .27, .07), wd, at(0, 0, 1.6))
    c.box((.6, .36, .05), wd, at(0, 0, 1.66))
    c.box((.54, .3, .56), wd, at(0, .01, 1.95))
    for x in (-.255, .255):
        c.lathe([(.025, 0), (.03, .02), (.018, .05), (.02, .25), (.018, .46), (.03, .5), (.025, .52)], wd, at(x, -.155, 1.7), 18)
    c.plate([(-.33, 0), (.33, 0), (.3, .06), (.2, .09), (.09, .22), (.03, .16), (-.03, .16), (-.09, .22), (-.2, .09), (-.3, .06)], .34, wd, at(0, 0, 2.23) @ rot(x=90))
    c.lathe([(.005, .17), (.03, .12), (.035, .08), (.018, .04), (.03, 0)][::-1], br, at(0, -.1, 2.39), 20)
    s.add("clock_case", c.obj("clock_case", .005), "case of the tall clock", group="clock")
    dl = M(C)
    dl.box((.44, .012, .46), br, at(0, -.146, 1.95))
    dl.cyl(.19, .006, k.ceramic("#efe7d2", .3), at(0, -.153, 1.95) @ rot(x=90), 56)
    ink = k.paint("#1c1a18", 0, rough=.5)
    for i in range(60):
        b = i % 5 == 0
        dl.box((.01 if b else .003, .002, .03 if b else .008), ink, at(0, -.1605, 1.95) @ rot(y=i * 6) @ at(0, 0, .16 if b else .174))
    s.add("dial", dl.obj("dial", .001), "dial", "clock_case", "clock")
    ce = (C @ at(0, -.17, 1.95)).translation
    n = (0, -1, 0)
    for nm, L, wd_, a, y in (("hour_hand", .095, .012, -52, -.166), ("minute_hand", .15, .008, 62, -.171)):
        h = M(C @ at(0, y, 1.95) @ rot(y=a))
        h.plate([(-wd_ * .5, -.03), (wd_ * .5, -.03), (wd_ * .5, L * .5), (wd_ * 1.6, L * .7), (0, L), (-wd_ * 1.6, L * .7), (-wd_ * .5, L * .5)], .003, ink, rot(x=90))
        h.cyl(.012, .004, ink, rot(x=90), 16)
        s.add(nm, h.obj(nm), nm.replace("_", " "), "dial", "clock", turn(ce, n))
    pp = np.array([-.18, 3.28, 1.55])
    p = M(at(*pp) @ rot(y=5))
    p.box((.012, .004, .72), br, at(0, 0, -.36))
    p.lathe([(.002, -.012), (.07, -.009), (.08, 0), (.07, .009), (.002, .012)], br, at(0, 0, -.72) @ rot(x=90), 40)
    s.add("pendulum", p.obj("pendulum", .001), "pendulum", "clock_case", "clock", pendulum(pp, n, 7))
    for x, z, nm in ((-.09, .98, "left"), (.09, 1.2, "right")):
        g = M(C)
        g.cyl(.03, .2, br, at(x, -.06, z - .1), 24)
        g.rod((x, -.06, z + .1), (x, -.06, 1.57), .003, k.cloth("#2b2622"), 6)
        s.add(f"weight_{nm}", g.obj(f"weight_{nm}", .003), f"{nm} weight", "clock_case", "clock", slide((-.18 + x, 3.24, z), (-.18 + x, 3.24, z - .3), -.3, .8))
    D = C @ at(.225, -.14, .62) @ rot(z=180 + 63)
    d = M(D)
    for x in (.03, .41):
        d.box((.06, .022, .95), wd, at(x, 0, .475))
    for z in (.035, .915):
        d.box((.34, .022, .07), wd, at(.22, 0, z))
    d.box((.33, .008, .82), k.wood("#8f5a34", .2), at(.22, 0, .475))
    d.ball(.013, br, at(.41, .02, .47), 14)
    s.add("clock_door", d.obj("clock_door", .003), "door of the clock case", "clock_case", "clock",
          swing((D @ at(0, 0, .475)).translation, Z, D.to_3x3() @ V((0, 1, 0)), -60, 35))
    s.add("picture", fu.picture_frame("picture", at(.98, 3.57, 1.78), .56, .72, k.metal("#a67f3c", .35), k.picture(HERE_TEX / "painterly_foliage.png", 1.1)), "framed picture")
    ch = M(at(1.0, 2.75, 0) @ rot(z=-28))
    cw = k.wood("#7a4a2a", .3)
    ch.box((.46, .44, .035), cw, at(0, 0, .45))
    for x in (-.19, .19):
        ch.lathe([(.013, 0), (.018, .1), (.024, .3), (.02, .44)], cw, at(x, -.18, 0), 14)
        ch.tube([(x, .19, 0), (x, .19, .45), (x * .97, .26, 1.02)], .018, cw, 12)
    for z, y in ((.72, .222), (.99, .257)):
        ch.box((.38, .02, .09), cw, at(0, y, z))
    for i in range(4):
        ch.rod((-.12 + i * .08, .19, .46), (-.12 + i * .08, .255, .98), .008, cw, 8)
    for z in (.18, .27):
        ch.rod((-.19, -.18, z), (.19, -.18, z), .01, cw, 8)
        ch.rod((-.19, -.18, z - .04), (-.19, .19, z - .04), .01, cw, 8)
        ch.rod((.19, -.18, z - .04), (.19, .19, z - .04), .01, cw, 8)
    s.add("chair", ch.obj("chair", .005), "chair", group="chair")
    cu = M(at(1.0, 2.74, .47) @ rot(z=-28))
    fu.puff(cu, (.42, .4, .1), k.cloth("#4f6d8c", 500), at(0, -.01, .05))
    s.add("cushion", cu.obj("cushion", smooth=180), "cushion", "chair", "chair")
    s.add("rug", fu.rug("rug", at(.05, 2.2, 0) @ rot(z=3), 2.3, 1.1, "#38506b", "#d2b27a"), "rug")
    um = M(at(-1.02, 3.1, 0))
    um.lathe([(.12, 0), (.13, .01), (.115, .1), (.13, .5), (.14, .52), (.128, .52), (.115, .1), (.01, .02)], k.ceramic("#46707c", .2, "#d9d2c4"), n=36, caps=False)
    s.add("umbrella_stand", um.obj("umbrella_stand"), "umbrella stand", group="umbrellas")
    for i, (x, y, tx, ty, col) in enumerate(((-.03, .02, -.1, .05, "#8c2f33"), (.04, -.02, .09, .04, "#2e3d52"))):
        u = M(at(-1.02, 3.1, 0))
        a, b = np.array([x * .5, y * .5, .03]), np.array([x + tx, y + ty, .82])
        dd = (b - a) / np.linalg.norm(b - a)
        ts = np.linspace(0, 1, 14)
        u.tube(a + (b - a) * ts[:, None], .012 + .035 * np.sin(ts * np.pi) ** .6 * (1 - .35 * ts), k.cloth(col, 500, .6), 14)
        e = b + dd * .1
        hk = [b, e] + [e + np.array([.045 * (1 - math.cos(q)) * (1 if i else -1), 0, .045 * math.sin(q)]) for q in np.linspace(.3, 3.3, 9)]
        u.tube(hk, .011, k.wood("#a8743f", .3), 10)
        s.add(f"umbrella_{i + 1}", u.obj(f"umbrella_{i + 1}"), ("red", "blue")[i] + " umbrella", "umbrella_stand", "umbrellas")
    pt, pl = fu.pot_plant("plant", at(-.72, 2.15, 0), k.ceramic("#c08a4e", .4), k.leaf("#4a7a3c", "#7f9d48", .25, .35), .85, 8, 15)
    s.add("plant_pot", pt, "plant pot", group="plant")
    s.add("plant", pl, "plant in front of the clock", "plant_pot", "plant")
    return s


@scene
def attic_chest():
    s = Scene("Attic with an open chest", "photo", {"exposure": 2.2, "warm": .05})
    k.sky("#a9c6e0", "#eef0ec", .2, .6)
    k.camera((-.15, -.3, 1.4), (.1, 3.2, .72), 30, (1280, 1024))
    k.area((-2.2, 2.6, 2.5), (.3, 2.9, .3), (.8, .8), 130, "#fff0d6", 100)
    k.area((.6, -.4, 2.3), (.1, 3, .4), (1.8, 1.2), 32, "#dfe8f6")
    k.lamp((1.62, 2.55, 1.02), 7, "#ffb469", .03)
    ow = k.wood("#7a5a3e", .7, .6, old=.25)
    fl = fu.floorboards(-2.8, 2.8, -.6, 4.8, k.wood("#86633f", .6, .5, old=.15), .2)
    fl.box((6, 5.8, .02), k.wood("#33251a", .8), at(0, 2.1, -.035))
    s.add("floor", fl.obj("floor", .004), "attic floor", role="scene")
    w = M()
    k.planks(w, at(0, 4.7, 0), 5.6, 3.2, ow, .22, .03, vertical=False)
    for sx in (-1, 1):
        a = at(sx * 2.7, 2.1, .5) @ rot(y=sx * -38)
        for i in range(13):
            w.box((.03, 5.2, .24), ow, a @ at(0, 0, i * .245))
        for y in (.6, 1.9, 3.2, 4.4):
            w.box((.12, .12, 3.2), k.wood("#5f452f", .7), at(sx * 2.62, y, .5) @ rot(y=sx * -38) @ at(sx * -.08, 0, 1.6))
        w.box((.05, 5.2, .6), ow, at(sx * 2.72, 2.1, .25))
    w.box((5.8, .04, 3.4), k.wood("#33251a", .8), at(0, 4.76, 1.6))
    for sx in (-1, 1):
        w.box((.04, 5.4, 3.3), k.wood("#33251a", .8), at(sx * 2.7, 2.1, .5) @ rot(y=sx * -38) @ at(sx * .05, 0, 1.6))
    s.add("roof_boards", w.obj("roof_boards", .004), "boards of the attic", role="scene")
    H = np.array([.12, 2.95, 0])
    T = at(*H) @ rot(z=-14)
    wd, ir = k.wood("#6d4527", .4, .45), k.metal("#3d3a38", .5, .35)
    W, D, h = 1.05, .58, .46
    c = M(T)
    k.planks(c, at(0, -D / 2, .05), W, h, wd, .15, .03, vertical=False)
    k.planks(c, at(0, D / 2, .05), W, h, wd, .15, .03, vertical=False)
    for sx in (-1, 1):
        k.planks(c, at(sx * W / 2, 0, .05) @ rot(z=90), D, h, wd, .15, .03, vertical=False)
        c.ring(.055, .01, ir, at(sx * (W / 2 + .03), 0, .32) @ rot(y=90), 24, 8)
    k.planks(c, at(0, 0, .06) @ rot(x=90) @ at(0, 0, -D / 2), W, D, wd, .15, .02)
    for x in (-.4, 0, .4):
        c.box((.055, .008, h + .02), ir, at(x, -D / 2 - .018, .05 + h / 2))
        for z in (.1, .28, .45):
            c.ball(.011, ir, at(x, -D / 2 - .023, z), 10)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c.box((.05, .05, .52), ir, at(sx * W / 2, sy * D / 2, .27))
    c.box((.12, .012, .13), k.metal("#a8813c", .3), at(0, -D / 2 - .022, .4))
    s.add("chest", c.obj("chest", .004), "chest", group="chest")
    hz = T @ at(0, D / 2, h + .055)
    LT = hz @ rot(x=-68)
    l = M(LT)
    a = np.radians(np.linspace(0, 180, 12))
    r_ = D / 2
    for i in range(11):
        p0 = np.array([0, -r_ + r_ * math.cos(a[i]), .06 + .19 * math.sin(a[i])])
        p1 = np.array([0, -r_ + r_ * math.cos(a[i + 1]), .06 + .19 * math.sin(a[i + 1])])
        m = (p0 + p1) / 2
        l.box((W + .02, np.linalg.norm(p1 - p0) - .003, .024), wd, at(*m) @ rot(x=math.degrees(math.atan2(p1[2] - p0[2], p1[1] - p0[1]))))
    for sx in (-1, 1):
        q = np.c_[-r_ + r_ * np.cos(a), .06 + .185 * np.sin(a)]
        l.plate(np.r_[q, [[-D, 0], [0, 0]]], .025, wd, at(sx * (W / 2 - .003), 0, 0) @ rot(x=90) @ rot(y=90))
    for x in (-.4, 0, .4):
        for i in range(11):
            p0 = np.array([x, -r_ + r_ * 1.05 * math.cos(a[i]), .06 + .205 * math.sin(a[i])])
            p1 = np.array([x, -r_ + r_ * 1.05 * math.cos(a[i + 1]), .06 + .205 * math.sin(a[i + 1])])
            l.beam(p0, p1, .055, .008, ir)
    l.box((W, .02, .06), wd, at(0, -D + .01, .03))
    l.box((W, .02, .06), wd, at(0, -.01, .03))
    s.add("chest_lid", l.obj("chest_lid", .003), "lid of the chest", "chest", "chest",
          swing(hz.translation, T.to_3x3() @ V((1, 0, 0)), LT.to_3x3() @ V((0, 0, 1)), -30, 65))
    tr = M(T)
    v = lambda u, w_: (-.46 + .98 * u - .0, -.31 + .5 * w_, .42 + .1 * k.fbm(u * 1.0, w_ * .5, .42, 3, 12) + .05 * np.sin(u * np.pi))
    tr.grid(v, 80, 50, k.cloth("#7f2f3a", 420, .8, "ornament", "#d9b26a", 7, fold=.8), size=(1.0, .5))
    tr.grid(lambda u, w_: (-.34 + .4 * u + .02 * np.sin(w_ * 7), -.335 - .012 - .02 * np.sin(u * 9 + 1) * w_, .5 - .32 * w_ + .015 * np.sin(u * 6)), 40, 40,
            k.cloth("#e3d9c2", 420, .9, "stripe", "#5f7f8c", 9, fold=.6), size=(.4, .32))
    s.add("cloths", tr.obj("cloths", solid=.006, smooth=180), "cloths in the chest", "chest", "chest")
    gl = M(T @ at(.26, -.04, .62))
    br = k.metal("#c39a4c", .25)
    gl.ball(.115, k.cloth("#4a7d94", 50, .35, "ornament", "#c9b27a", 11), n=36)
    gl.ring(.128, .006, br, rot(x=90) @ rot(y=20), 48, 8)
    gl.rod((0, 0, -.16), (0, 0, -.115), .012, br)
    gl.cyl(.05, .02, br, at(0, 0, -.18), 28)
    s.add("globe", gl.obj("globe"), "small globe", "chest", "chest")
    # rocking horse behind, beam in front
    R = at(-1.28, 3.35, 0) @ rot(z=28)
    hw = k.paint("#d9c4a0", .35, "#7a5638", .5)
    rk = M(R)
    for y in (-.17, .17):
        a = np.radians(np.linspace(233, 307, 24))
        rk.tube(np.c_[1.0 * np.cos(a), 0 * a + y, 1.03 + 1.0 * np.sin(a)], .022, k.paint("#a5382d", .3), 10)
    for x in (-.35, .35):
        rk.rod((x, -.17, .1), (x, .17, .1), .018, k.paint("#a5382d", .3))
    s.add("rockers", rk.obj("rockers"), "rockers of the rocking horse", group="rocking_horse")
    ho = M(R)
    t_ = np.linspace(0, 1, 14)
    ho.tube(np.c_[-.36 + .66 * t_, 0 * t_, .62 + .03 * np.sin(t_ * 9)], .06 + .085 * np.sin(np.clip(t_ * .9 + .06, 0, 1) * np.pi) ** .5, hw, 22)
    ho.tube([(.2, 0, .66), (.31, 0, .8), (.38, 0, .93), (.4, 0, 1.0)], [.11, .085, .07, .062], hw, 18)
    ho.tube([(.36, 0, 1.0), (.45, 0, .97), (.55, 0, .89), (.59, 0, .86)], [.065, .062, .048, .036], hw, 16)
    for y in (-.035, .035):
        ho.rod((.36, y, 1.04), (.345, y * 1.2, 1.11), .018, hw, 8, .004)
        ho.ball(.011, k.paint("#1c1a18", 0, rough=.2), at(.455, y * 1.75, .995), 10)
    for x, dx in ((-.27, -.09), (.2, .13)):
        for y in (-.085, .085):
            ho.tube([(x, y, .6), (x + dx * .4, y * 1.6, .36), (x + dx, y * 2, .1)], [.05, .032, .024], hw, 12)
    s.add("horse", ho.obj("horse", smooth=180), "rocking horse", "rockers", "rocking_horse", pendulum((R @ at(0, 0, 1.03)).translation, R.to_3x3() @ V((0, -1, 0)), 12))
    mn = M(R)
    for i in range(420):
        u = k.RNG.uniform()
        q = np.array([.3 + .1 * u - .045, k.RNG.normal() * .012, .82 + .2 * u])
        e = q + [-.05 + k.RNG.normal() * .015, k.RNG.choice([-1, 1]) * .05 + k.RNG.normal() * .012, -.08 + k.RNG.normal() * .02]
        mn.tube([q, (q + e) / 2 + [-.03, 0, .025], e], [.0035, .003, .001], k.cloth("#5a3a24"), 4)
    for i in range(160):
        e = np.array([-.5 + k.RNG.normal() * .03, k.RNG.normal() * .03, .33 + k.RNG.normal() * .04])
        mn.tube([(-.36, 0, .66), (-.46, k.RNG.normal() * .02, .64), e], [.004, .004, .001], k.cloth("#5a3a24"), 4)
    s.add("mane", mn.obj("mane"), "mane and tail", "horse", "rocking_horse")
    sd = M(R)
    sd.grid(lambda u, v: (-.17 + .27 * u, .165 * np.sin((v - .5) * 2.6), .625 + .16 * np.cos((v - .5) * 2.6)), 20, 30, k.cloth("#2f4f6d", 500, .85, "check", "#c9a04c", 14), size=(.27, .4))
    s.add("saddle", sd.obj("saddle", solid=.012, smooth=180), "saddle cloth", "horse", "rocking_horse")
    # crate with a lantern
    C = at(1.62, 2.7, 0) @ rot(z=12)
    cr = M(C)
    for y in (-.27, .27):
        k.planks(cr, at(0, y, 0), .7, .62, k.wood("#a27c50", .7, .6), .15, .02, vertical=False)
    for sx in (-1, 1):
        k.planks(cr, at(sx * .35, 0, 0) @ rot(z=90), .54, .62, k.wood("#a27c50", .7, .6), .15, .02, vertical=False)
    k.planks(cr, at(0, 0, .63) @ rot(x=90) @ at(0, 0, -.28), .74, .56, k.wood("#a27c50", .7, .6), .14, .02)
    s.add("crate", cr.obj("crate", .004), "wooden crate", group="crate")
    la = M(C @ at(0, -.02, .642))
    mt = k.metal("#8f3a2c", .4, .25)
    la.lathe([(.075, 0), (.08, .02), (.075, .06), (.04, .085), (.045, .1)], mt, n=32)
    la.lathe([(.045, .1), (.066, .15), (.066, .2), (.045, .25)], k.glow("#ffc27a", 3.2), n=32, caps=False)
    la.lathe([(.05, .25), (.055, .27), (.03, .3), (.03, .32), (.001, .335)], mt, n=32)
    for sx in (-1, 1):
        la.tube([(sx * .07, 0, .03), (sx * .088, 0, .12), (sx * .085, 0, .22), (sx * .045, 0, .28)], .006, mt, 8)
    s.add("lantern", la.obj("lantern"), "lantern", "crate", "crate")
    hn = M(C @ at(0, -.02, .642) @ rot(x=-38))
    a = np.linspace(0, np.pi, 24)
    hb = M(C @ at(0, -.02, .642 + .27) @ rot(x=-25))
    hb.tube(np.c_[.088 * np.cos(a), 0 * a, .16 * np.sin(a)], .0035, mt, 8)
    s.add("lantern_handle", hb.obj("lantern_handle"), "handle of the lantern", "lantern", "crate",
          swing((C @ at(0, -.02, .912)).translation, C.to_3x3() @ V((1, 0, 0)), (C @ rot(x=-25)).to_3x3() @ V((0, -1, 0)), -60, 40))
    bk = M()
    for i, (cc, sz, z, a) in enumerate((("#28425e", (.34, .25, .05), 0, 14), ("#7a5a34", (.3, .22, .04), .05, -6), ("#6d2e28", (.27, .2, .035), .09, 22), ("#3f5a3c", (.24, .17, .05), .125, 3))):
        T2 = at(-.62, 1.95, z + sz[2] / 2) @ rot(z=a)
        bk.box(sz, k.cloth(cc, 900, .7, sheen=0), T2)
        bk.box((sz[0] - .008, sz[1] + .001, sz[2] - .01), k.plaster("#cdbf9c", .1, 0), T2 @ at(.006, -.003, 0))
    s.add("books", bk.obj("books", .003), "old books in front of the chest")
    st = M()
    st.beam((-1.0, 3.95, 0), (-1.0, 3.95, 2.9), .17, .17, k.wood("#5f452f", .7))
    st.beam((-1.0, 3.95, 1.9), (-.2, 3.95, 2.75), .12, .12, k.wood("#5f452f", .7))
    s.add("post", st.obj("post", .012), "roof post")
    return s


@scene
def sitting_room():
    s = Scene("Sitting room with a fan and a desk lamp", "flat", {"exposure": .9, "sat": 1.12, "ink": {"width": 1.5},
              "inks": {"wall": {"width": 0, "inner": .7}, "floor": {"width": 0, "inner": .5}, "rug": {"inner": .15}, "plant": {"inner": .7}, "window_view": {"width": 0, "inner": .3}}})
    k.sky("#7fb4e4", "#eef2ee", .3, .9)
    k.camera((-.2, -.5, 1.45), (.15, 3.6, 1.0), 26, (1360, 1000))
    k.area((-3.2, 1.6, 2.2), (.6, 3, .6), (1.8, 1.8), 220, "#e8f0ff", 150)
    k.area((.3, -.3, 2.7), (.2, 3, .3), (2.4, 1.6), 90, "#fff0da")
    k.sun(36, -60, 3.0, "#ffe6bd", .8)
    wm, wh = k.plaster("#e3b98a", 0, 0), k.paint("#f6efe0", 0)
    w = M()
    T = fu.wall(w, (-2.9, 4.3), (3.1, 4.3), 2.75, wm, [(.7, 2.3, .95, 2.3)], base=wh)
    fu.wall(w, (3.1, 4.3), (3.1, -.6), 2.75, wm, base=wh)
    fu.wall(w, (-2.9, -.6), (-2.9, 4.3), 2.75, wm, base=wh)
    w.box((6.4, 5.2, .1), k.plaster("#f3ead8", 0, 0), at(.1, 1.9, 2.8))
    s.add("wall", w.obj("wall"), "walls and ceiling", role="scene")
    s.add("floor", fu.floorboards(-3.1, 3.3, -.8, 4.4, k.wood("#b98a58", .4, .3), .18).obj("floor", .003), "floor", role="scene")
    vw = M()
    vw.box((3, .02, 2.2), k.glow("#8fc6ec", 1.3), at(-1.4, 6.5, 2.0))
    for i in range(6):
        vw.cyl(.6, .02, k.glow("#5f9a58", .8), at(-2.6 + i * .5, 6.3, .95 + .2 * (i % 2)) @ rot(x=90), 32)
    s.add("window_view", vw.obj("window_view"), "view from the window", role="scene")
    wn = M()
    fu.frame(wn, T, .7, 2.3, .95, 2.3, wh, sill=True)
    s.add("window_frame", wn.obj("window_frame", .004), "window frame", group="window")
    for nm, x0, op in (("left", .73, 0), ("right", 2.27, 62)):
        sg = 1 if nm == "left" else -1
        hx = T @ at(x0, .03, 1.62)
        L = hx @ rot(z=(op if sg < 0 else 0)) @ (rot(z=180) if sg < 0 else rot())
        f = M(L)
        for x in (.03, .74):
            f.box((.06, .035, 1.3), wh, at(x, 0, 0))
        for z in (-.62, 0, .62):
            f.box((.72, .035, .06), wh, at(.385, 0, z))
        f.ball(.02, k.metal("#c9a04a", .3), at(.74, -.03 * sg, 0), 12)
        s.add(f"sash_{nm}", f.obj(f"sash_{nm}", .003), f"{nm} casement", "window_frame", "window",
              swing(hx.translation, Z, L.to_3x3() @ V((0, 1, 0)), -op if sg < 0 else -65, 30 if sg < 0 else 0))
    for nm, x0, x1 in (("left", .42, .86), ("right", 2.12, 2.62)):
        c = M(T)
        c.grid(lambda u, v: (x0 + (x1 - x0) * (u - .5) * (1 - .22 * np.sin(v * np.pi) ** 2) + (x1 - x0) / 2, -.1 - .035 * np.sin(u * 5 * 2 * np.pi) * (.6 + .4 * v), 2.42 - 2.3 * v), 90, 40,
               k.cloth("#3f8a86", 300, .9, sheen=.2), size=(.6, 2.3))
        s.add(f"curtain_{nm}", c.obj(f"curtain_{nm}", solid=.006, smooth=180), f"{nm} curtain", "curtain_rod", "curtains",
              bend([(T @ at((x0 + x1) / 2, -.1, z)).translation for z in (2.42, 1.7, 1.0, .15)], -9, 9))
    rd = M(T)
    rd.rod((.25, -.1, 2.44), (2.8, -.1, 2.44), .014, k.wood("#8a5a34"), 12)
    for x in (.25, 2.8):
        rd.ball(.03, k.wood("#8a5a34"), at(x, -.1, 2.44), 14)
    s.add("curtain_rod", rd.obj("curtain_rod"), "curtain rod", group="curtains")
    # sofa
    S = at(.95, 3.62, 0)
    cl = k.cloth("#d9634a", 400, .85, sheen=.4)
    so = M(S)
    so.box((2.0, .8, .28), cl, at(0, 0, .24))
    so.box((2.0, .2, .62), cl, at(0, .33, .6) @ rot(x=-7))
    for sx in (-1, 1):
        so.box((.2, .8, .5), cl, at(sx * .98, 0, .37))
        so.rod((sx * .98, -.4, .62), (sx * .98, .4, .62), .11, cl, 20)
        for y in (-.32, .32):
            so.cyl(.022, .1, k.wood("#5c3520"), at(sx * .88, y, 0), 10, .03)
    s.add("sofa", so.obj("sofa", .035, seg=4), "sofa", group="sofa")
    for i, x in enumerate((-.45, .45)):
        q = M(S)
        fu.puff(q, (.86, .62, .18), cl, at(x, -.09, .47))
        s.add(f"seat_{i + 1}", q.obj(f"seat_{i + 1}", smooth=180), ("left", "right")[i] + " seat cushion", "sofa", "sofa")
    q = M(S)
    fu.puff(q, (.46, .44, .15), k.cloth("#f0c23c", 400, .9, "stripe", "#fff6e2", 9), at(-.55, .1, .74) @ rot(x=72, z=8))
    s.add("cushion", q.obj("cushion", smooth=180), "striped cushion", "sofa", "sofa")
    s.add("picture_1", fu.picture_frame("picture_1", at(.62, 4.27, 1.72), .5, .62, k.wood("#5c3520", .3), k.picture(HERE_TEX / "painterly_stone.png", 1)), "left picture")
    s.add("picture_2", fu.picture_frame("picture_2", at(1.42, 4.27, 1.78), .7, .5, k.wood("#5c3520", .3), k.picture(HERE_TEX / "painterly_foliage.png", 1)), "right picture")
    s.add("rug", fu.rug("rug", at(.45, 2.5, 0), 2.6, 1.5, "#4f7f9c", "#f3e2bd"), "rug")
    tb = fu.table("coffee_table", at(.55, 2.55, 0), 1.05, .55, .42, k.wood("#9a6438", .35), .045, .07)
    s.add("coffee_table", tb, "low table", group="low_table")
    bo = M(at(.42, 2.5, .42))
    bo.lathe([(.05, 0), (.06, .01), (.14, .08), (.15, .085), (.135, .085), (.05, .025), (.001, .02)], k.ceramic("#4f7fa8", .2), n=40, caps=False)
    s.add("bowl", bo.obj("bowl"), "bowl", "coffee_table", "low_table")
    fr = M(at(.42, 2.5, .42))
    for x, y, z, c in ((-.05, .02, .08, "#e0482f"), (.05, .03, .085, "#e8a02c"), (0, -.05, .085, "#7fae3a"), (.01, .02, .145, "#e0482f")):
        fr.ball(.05, k.paint(c, 0, rough=.35, dirt=0), at(x, y, z), 20)
        fr.rod((x, y, z + .045), (x + .008, y, z + .075), .004, k.wood("#5c3520"), 6)
    s.add("apples", fr.obj("apples", smooth=60), "fruit", "bowl", "low_table")
    # desk with fan and lamp
    dk = fu.table("desk", at(-1.42, 2.5, 0) @ rot(z=8), 1.15, .62, .74, k.wood("#a26a3c", .35), .055, .14)
    s.add("desk", dk, "desk", group="desk")
    DT = at(-1.42, 2.5, 0) @ rot(z=8)
    dr = M(DT)
    dr.box((.42, .42, .115), k.wood("#a26a3c", .35), at(-.2, -.14 - .1, .64))
    dr.ball(.018, k.metal("#c9a04a", .3), at(-.2, -.46, .64), 14)
    a_, b_ = (DT @ at(-.2, -.4, .64)).translation, (DT @ at(-.2, -.6, .64)).translation
    s.add("drawer", dr.obj("drawer", .004), "drawer of the desk", "desk", "desk", slide(a_, b_, -.4, .9))
    F = DT @ at(-.28, .02, .74) @ rot(z=14)
    gr = k.paint("#4f9a94", .05, rough=.3)
    fb = M(F)
    fb.lathe([(.11, 0), (.115, .02), (.05, .045), (.02, .07), (.018, .2), (.03, .22)], gr, n=36)
    s.add("fan_foot", fb.obj("fan_foot"), "foot of the fan", "desk", "fan")
    fc = np.array(F @ V((0, 0, .33)))
    hd = M(F @ at(0, 0, .33))
    hd.lathe([(.03, -.02), (.055, .0), (.06, .06), (.04, .12), (.01, .13)], gr, rot(x=-90), 28)
    hd.rod((0, .04, -.12), (0, .04, 0), .02, gr, 14)
    s.add("fan_motor", hd.obj("fan_motor"), "motor of the fan", "fan_foot", "fan", turn(F @ V((0, 0, .22)), Z, -30, 30, half=.02))
    n = F.to_3x3() @ V((0, -1, 0))
    fbld = M(F @ at(0, -.045, .33) @ rot(x=90))
    for i in range(4):
        def blade(u, v, i=i):
            r = .03 + .125 * v
            a = i * np.pi / 2 + (u - .5) * (1.25 * np.sin(np.clip(v * .9 + .1, 0, 1) * np.pi) ** .5) + .25 * v
            return r * np.cos(a), r * np.sin(a), .022 * (u - .5)
        fbld.grid(blade, 10, 14, k.paint("#f0c23c", 0, rough=.3))
    fbld.cyl(.034, .03, k.metal("#c9a04a", .3), at(0, 0, -.01), 24)
    s.add("fan_blades", fbld.obj("fan_blades", solid=.004, smooth=60), "blades of the fan", "fan_motor", "fan", turn(F @ V((0, -.045, .33)), n))
    cg = M(F @ at(0, -.045, .33) @ rot(x=90))
    wi = k.metal("#d5dade", .25)
    for z, R in ((-.05, .172), (0, .18), (.045, .168)):
        cg.ring(R, .0035, wi, at(0, 0, z), 48, 6)
    for i in range(18):
        a = i * 2 * np.pi / 18
        t_ = np.linspace(.03, 1, 9)
        cg.tube(np.c_[.18 * t_ * np.cos(a + .5 * t_), .18 * t_ * np.sin(a + .5 * t_), .062 * np.sqrt(np.clip(1.0 - t_ ** 4, 0, 1))], .002, wi, 5)
    cg.lathe([(.03, .058), (.034, .064), (.001, .07)], wi, n=24)
    s.add("fan_guard", cg.obj("fan_guard"), "wire guard of the fan", "fan_motor", "fan")
    P = DT @ at(.38, .06, .74)
    rdm = k.paint("#d8483a", .03, rough=.3)
    lb = M(P)
    lb.lathe([(.09, 0), (.095, .015), (.03, .03), (.014, .045), (.014, .06)], rdm, n=36)
    s.add("lamp_foot", lb.obj("lamp_foot"), "foot of the desk lamp", "desk", "lamp")
    j0, j1, j2 = np.array([0, 0, .06]), np.array([.13, 0, .32]), np.array([-.09, 0, .55])
    ny = P.to_3x3() @ V((0, -1, 0))
    a1 = M(P)
    for y in (-.012, .012):
        a1.rod(j0 + [0, y, 0], j1 + [0, y, 0], .005, rdm, 8)
    a1.cyl(.014, .034, wi, at(*j0) @ rot(x=90) @ at(0, 0, -.017), 16)
    s.add("lamp_lower_arm", a1.obj("lamp_lower_arm"), "lower arm of the lamp", "lamp_foot", "lamp", turn(P @ V(j0), ny, -30, 25, half=.014))
    a2 = M(P)
    for y in (-.012, .012):
        a2.rod(j1 + [0, y, 0], j2 + [0, y, 0], .005, rdm, 8)
    a2.cyl(.014, .036, wi, at(*j1) @ rot(x=90) @ at(0, 0, -.018), 16)
    s.add("lamp_upper_arm", a2.obj("lamp_upper_arm"), "upper arm of the lamp", "lamp_lower_arm", "lamp", turn(P @ V(j1), ny, -35, 35, half=.014))
    sh = M(P @ at(*j2) @ rot(y=-128))
    sh.lathe([(.018, -.03), (.03, -.02), (.032, .03), (.085, .11), (.09, .115), (.08, .108), (.027, .03)], rdm, n=36, caps=False)
    sh.ball(.03, k.glow("#fff0c8", 1.6), at(0, 0, .075), 18)
    sh.cyl(.014, .034, wi, rot(x=90) @ at(0, 0, -.017), 16)
    s.add("lamp_shade", sh.obj("lamp_shade"), "shade of the lamp", "lamp_upper_arm", "lamp", turn(P @ V(j2), ny, -40, 40, half=.014))
    pt, pl = fu.pot_plant("plant", at(2.25, 2.75, 0), k.ceramic("#f0ead8", .3), k.leaf("#4f9a4a", "#8fbf4f", .25, .35), 1.05, 12, 15)
    s.add("plant_pot", pt, "plant pot", group="plant")
    s.add("plant", pl, "plant in front of the sofa", "plant_pot", "plant")
    return s
