"""Rooms: a door ajar, a chest, a machine-age desk, a sitting room."""
import math

import numpy as np

import furniture as fu
import kit as k
from kit import M, at, look, rot
from scenes import Scene, bend, pendulum, scene, slide, swing, turn

Z = (0, 0, 1)


@scene
def door_ajar():
    s = Scene("Study with a door ajar", "photo", {"exposure": .35, "warm": .03})
    k.sky("#8fb4dc", "#e4ebef", .2, .55)
    k.camera((-.35, -.45, 1.42), (.28, 3.6, 1.05), 27, (1200, 1024))
    k.area((-3.4, 1.4, 2.1), (1.2, 2.6, .5), (1.6, 1.6), 170, "#dfeaff", 150)
    k.sun(33, -68, 6.0, "#ffdfae", 1.0)
    k.area((-.4, .2, 2.65), (.2, 2.6, 0), (2.2, 1.6), 45, "#fff0dc")
    k.lamp((1.05, 6.1, 2.05), 34, "#ffbe78", .09)
    boards = k.wood("#8c5f3a", .32, .35)
    wallm = k.plaster("#7d9082", .12, .1)
    white = k.paint("#e6dfcf", .08, "#8a6d4a", .35, .35)
    fl = fu.floorboards(-2.5, 2.7, -.6, 4.24, boards)
    fl.box((5.6, 5.2, .02), k.wood("#2a1a10"), at(.1, 1.8, -.035))
    s.add("floor", fl.obj("floor", .002), "floor", role="background")
    # hall behind the door
    h = M()
    hallw = k.plaster("#b98d5c", .15, .1)
    hw = fu.wall(h, (-1.0, 7.2), (3.2, 7.2), 2.8, hallw, base=white)
    fu.wall(h, (2.35, 7.2), (2.35, 4.4), 2.8, hallw, base=white)
    fu.wall(h, (-.6, 4.4), (-.6, 7.2), 2.8, hallw, base=white)
    h.box((4.4, 3.2, .1), k.plaster("#d8cfbd", 0, 0), at(1, 5.7, 2.85))
    s.add("hall_walls", h.obj("hall_walls"), "hall walls", group="hall", role="background")
    t = M()
    tl, tb = k.ceramic("#b9a78c", .25), k.ceramic("#3a3734", .25)
    for i in range(13):
        for j in range(13):
            t.box((.2475, .2475, .02), tl if (i + j) % 2 else tb, at(-.5 + i * .25, 4.24 + j * .25 + .125, -.01))
    t.box((3.6, 3.4, .02), k.plaster("#6d6558", 0, 0), at(1, 5.8, -.032))
    s.add("hall_floor", t.obj("hall_floor", .002), "hall floor", group="hall", role="background")
    s.add("hall_picture", fu.picture_frame("hall_picture", at(1.0, 7.2, 1.6), .62, .46, k.metal("#a67f3c", .35), k.picture(HERE_TEX / "painterly_foliage.png", 1.4)), "picture in the hall", group="hall")
    ht = fu.table("hall_table", at(1.05, 6.86, 0), .95, .42, .78, k.wood("#5c3520", .3))
    s.add("hall_table", ht, "hall table", group="hall")
    v = M(at(.82, 6.85, .78))
    v.lathe([(.045, 0), (.05, .01), (.085, .09), (.08, .16), (.035, .22), (.032, .25), (.05, .275), (.044, .275), (.026, .25)], k.ceramic("#355a78", .15, "#d9d2c4"), n=40, caps=False)
    for i in range(16):
        a, L = i * 2.4, k.RNG.uniform(.22, .42)
        e = np.array([math.cos(a) * L * .45, math.sin(a) * L * .3, .25 + L])
        v.tube([(0, 0, .2), e * [.3, .3, .75], e], .0025, k.leaf("#50642c", "#5f7034"), 5)
        for b in range(0, 360, 60):
            v.plate([(0, .004), (.016, .013), (.032, 0), (.016, -.013)], .001, k.paint(["#d9d3e6", "#d98a4a", "#cf5a4a"][i % 3], 0, rough=.7, dirt=0), at(*e) @ rot(x=60 + 20 * math.sin(a), z=30 * i) @ rot(z=b) @ rot(y=-20))
        v.ball(.009, k.paint("#d9b13c", 0), at(*e), 8)
    s.add("vase", v.obj("vase", smooth=60), "vase with flowers", group="hall")
    hl = M(at(1.05, 5.9, 0))
    br = k.metal("#a8813c", .3)
    hl.rod((0, 0, 2.3), (0, 0, 2.8), .006, br)
    hl.lathe([(.05, 0), (.13, .02), (.15, .1), (.12, .2), (.05, .26), (.02, .3)], k.glow("#ffd09a", 5.5), at(0, 0, 2.02), 32)
    s.add("hall_lamp", hl.obj("hall_lamp", smooth=60), "hanging lamp in the hall", group="hall", joint=pendulum((1.05, 5.9, 2.8), (0, -1, 0), 10))

    # room walls: back wall with the opening, left wall with the window, right wall
    w = M()
    bw = fu.wall(w, (-2.3, 4.12), (2.5, 4.12), 2.75, wallm, [(2.72, 3.62, 0, 2.06)], base=white)
    lw = fu.wall(w, (-2.3, -.3), (-2.3, 4.12), 2.75, wallm, [(1.1, 2.7, .85, 2.35)], base=white)
    fu.wall(w, (2.5, 4.12), (2.5, -.3), 2.75, wallm, base=white)
    w.box((5, 4.6, .1), k.plaster("#e2dccf", 0, .1), at(.1, 1.9, 2.8))
    for (a, b, T, L) in (((0, 0), 0, bw, 4.8), ((0, 0), 0, lw, 4.42)):
        w.box((L, .05, .07), white, T @ at(L / 2, -.025, 2.7))
    s.add("walls", w.obj("walls"), "room walls", role="background")
    fr = M()
    fu.frame(fr, bw, 2.72, 3.62, 0, 2.06, white)
    fr.box((.9, .13, .02), k.wood("#5c3520"), bw @ at(3.17, .06, .01))
    s.add("door_frame", fr.obj("door_frame", .004), "door frame", group="door")
    opened = 38
    hinge = bw @ at(3.595, .03, 0)
    DT = hinge @ rot(z=180 + opened)
    d = M(DT)
    fu.panel_leaf(d, .85, 2.02, .042, white, at(0, .021, .012))
    for z in (.25, 1.05, 1.85):
        d.rod((0, 0, z - .045), (0, 0, z + .045), .009, br, 10)
    d.box((.05, .006, .17), br, at(.78, .045, .95))
    n = DT.to_3x3() @ k.Vector((0, 1, 0))
    mid = (DT @ at(0, .02, 1.0)).translation
    s.add("door_leaf", d.obj("door_leaf", .004), "door leaf", "door_frame", "door", swing(mid, Z, n, -opened + 1, 45))
    kn = M(DT)
    fu.knob(kn, at(.78, .042, 1.0), br, .027)
    kc = (DT @ at(.78, .07, 1.0)).translation
    s.add("door_knob", kn.obj("door_knob", .002, 40), "door knob", "door_leaf", "door", turn(kc, n, -45, 45))

    # glazed bookcase, right leaf partly open
    cb = k.wood("#5a3420", .3, .35)
    B = at(-1.12, 3.9, 0)
    c = M(B)
    W, H, D = 1.24, 1.98, .34
    for sx in (-1, 1):
        c.box((.03, D, H), cb, at(sx * (W / 2 - .015), 0, H / 2))
    for z in (.09, .72, 1.12, 1.52, H - .02):
        c.box((W - .06, D - .02, .025), cb, at(0, .005, z))
    c.box((W, .015, H), cb, at(0, D / 2 - .01, H / 2))
    c.box((W + .1, D + .07, .05), cb, at(0, -.01, H + .02))
    c.box((W + .05, D + .03, .04), cb, at(0, -.005, H - .02))
    c.box((W + .03, D + .03, .1), cb, at(0, 0, .05))
    s.add("bookcase", c.obj("bookcase", .004), "bookcase", group="bookcase")
    bk = M(B)
    for z in (.735, 1.135):
        fu.books(bk, -.57, .56, -.01, z, .3)
    fu.books(bk, -.57, -.05, -.01, 1.535, .3)
    bk.lathe([(.05, 0), (.09, .06), (.085, .13), (.05, .19), (.06, .2), (.052, .2)], k.ceramic("#a8583a", .3), at(.2, -.02, 1.535), 32, caps=False)
    bk.ball(.07, k.ceramic("#6f8f9c", .3), at(.42, -.02, 1.6), 24)
    s.add("books", bk.obj("books", .0015), "books and bowls", "bookcase", "bookcase")
    for nm, sx, op in (("left", -1, 0), ("right", 1, 52)):
        hx = B @ at(sx * (W / 2 - .004), -D / 2 - .003, .11)
        LT = hx @ (rot(z=op) if sx > 0 else rot()) @ (rot(z=180) @ at(0, 0, 0) if sx > 0 else rot())
        lf = M(LT)
        lw_, lh = W / 2 - .006, H - .17
        yy = .01 if sx > 0 else -.01
        for x in (.028, lw_ - .028):
            lf.box((.055, .02, lh), cb, at(x, yy, lh / 2))
        for z in (.03, .56, lh - .03):
            lf.box((lw_ - .1, .02, .06), cb, at(lw_ / 2, yy, z))
        lf.box((lw_ - .1, .01, .48), cb, at(lw_ / 2, yy, .3))
        for i in (1, 2):
            lf.box((lw_ - .1, .012, .014), cb, at(lw_ / 2, yy, .59 + i * (lh - .62) / 3))
        lf.box((.014, .012, lh - .62), cb, at(lw_ / 2, yy, .59 + (lh - .62) / 2))
        lf.ball(.012, br, at(lw_ - .028, yy * 2.6, lh * .5), 14)
        nn = LT.to_3x3() @ k.Vector((0, 1, 0))
        pl = (hx @ at(0, 0, lh / 2)).translation
        s.add(f"bookcase_{nm}_door", lf.obj(f"bookcase_{nm}_door", .003), f"{nm} glazed door", "bookcase", "bookcase",
              swing(pl, Z, nn, -op if sx > 0 else -60, 40 if sx > 0 else 0))
    # clock
    cl, hc, pp, cn = fu.clock("clock", bw @ at(4.28, -.07, 1.62), k.wood("#4c2a18", .28))
    s.add("clock_case", cl["case"], "wall clock", group="clock")
    s.add("clock_pendulum", cl["pendulum"], "pendulum", "clock_case", "clock", pendulum(pp, cn, 11))
    s.add("clock_hour_hand", cl["hour_hand"], "hour hand", "clock_case", "clock", turn(hc, cn))
    s.add("clock_minute_hand", cl["minute_hand"], "minute hand", "clock_case", "clock", turn(hc, cn))

    s.add("rug", fu.rug("rug", at(.35, 2.35, 0) @ rot(z=6), 2.5, 1.6), "rug")
    cl_ = k.cloth("#a5532f", 620, .85, sheen=.5)
    A = at(1.42, 2.62, 0) @ rot(z=-38)
    a, b, c2 = fu.armchair("armchair", A, cl_, k.wood("#3f2616", .3))
    s.add("armchair", a, "armchair", group="armchair")
    s.add("armchair_back_cushion", c2, "back cushion", "armchair", "armchair")
    s.add("armchair_seat_cushion", b, "seat cushion", "armchair", "armchair")
    T = at(-.92, 2.35, 0)
    s.add("side_table", fu.table("side_table", T, .62, .62, .62, k.wood("#5c3520", .25), round_=True), "side table", group="table")
    cup = M(T @ at(.1, -.12, .62))
    ce = k.ceramic("#e7e0d0", .15)
    cup.lathe([(.03, 0), (.075, .012), (.078, .014), (.03, .006)], ce, n=36, caps=False)
    cup.lathe([(.022, .008), (.03, .02), (.04, .06), (.042, .072), (.039, .072), (.035, .055), (.004, .03)], ce, n=36, caps=False)
    cup.lathe([(.037, .06), (.001, .0605)], k.ceramic("#3a1f10", .1), n=24, caps=False)
    cup.tube([(.036, 0, .06), (.058, 0, .058), (.062, 0, .04), (.05, 0, .028), (.032, 0, .028)], .004, ce, 8)
    s.add("cup", cup.obj("cup", smooth=60), "cup and saucer", "side_table", "table")
    st = M(T @ at(-.12, .04, .62))
    for i, (cc, sz, r_) in enumerate((("#28425e", (.24, .17, .035), 12), ("#8a6a34", (.21, .15, .028), -7), ("#6d2e28", (.19, .13, .022), 20))):
        z = [0, .036, .065][i]
        st.box(sz, k.cloth(cc, 900, .7, sheen=0), at(0, 0, z + sz[2] / 2) @ rot(z=r_))
        st.box((sz[0] - .006, sz[1] + .001, sz[2] - .008), k.plaster("#d8cba8", .1, 0), at(.005, -.002, z + sz[2] / 2) @ rot(z=r_))
    s.add("book_pile", st.obj("book_pile", .002), "pile of books", "side_table", "table")
    # standing plant in front, cutting across the armchair and the frame
    pp_, pl = fu.pot_plant("plant", at(.98, 1.62, 0), k.ceramic("#a5653f", .5), k.leaf("#3f6b34", "#6c8f3f", .25, .35), .95, 4, 17)
    s.add("plant_pot", pp_, "plant pot", group="plant")
    s.add("plant", pl, "plant", "plant_pot", "plant")
    return s


from pathlib import Path  # noqa: E402
HERE_TEX = Path(__file__).resolve().parents[4] / "data/artpipe/layertruth/assets/tex"
