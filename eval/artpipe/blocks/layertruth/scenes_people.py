"""Adults, normally dressed, in streets, gardens and workshops."""
import math

import numpy as np

import furniture as fu
import kit as k
from kit import M, at, look, rot
from people import Figure
from scenes import Scene, bend, pendulum, scene, slide, swing, turn
from scenes_mills import fence, house, wheel, win
from scenes_yard import flowers, lawn

Z = (0, 0, 1)
V = k.Vector


def figure_inks(*who):
    """Thin lines on faces, hands and where a sleeve or leg is cut at its joint."""
    out = {}
    for w in who:
        out.update({f"{w}_{n}": {"width": .7, "inner": .2} for n in ("head", "neck", "hand_l", "hand_r")})
        out[f"{w}_eyes"] = {"width": 0, "inner": 0}
        out.update({f"{w}_{n}": {"width": 1, "inner": .3} for n in ("hair_back", "hair_front")})
        for cloth in ("trousers", "shirt", "coat"):
            out.update({f"{w}_{cloth}_{seg}_{side}": {"width": .6, "inner": .5} for seg in ("upper", "lower") for side in "lr"})
    return out


@scene
def coat_in_street():
    s = Scene("Person in a coat in an old street", "photo", {"exposure": .2, "warm": .04})
    k.haze(k.lin("#d5d6d3"), 120)
    k.sky("#7ea9d6", "#f0ebdc", .5, 1.0, "#fff6e6", "#b7bcc4", 1.3, 8.2)
    k.sun(36, 48, 3.8, "#ffe0b0", 1.2)
    k.camera((-.1, -1.2, 1.35), (.03, 3, .98), 60, (1024, 1360))
    s.add("sky", None, "sky", role="scene")
    rd = M()
    rd.grid(lambda u, v: ((u - .5) * 14, -2 + 60 * v, 0 * u + .01 * k.fbm(u * 14, v * 60, 3, 2, 1)), 60, 200, k.cobble("#96897a", 6.0))
    s.add("street", rd.obj("street", smooth=180), "cobbled street", role="scene")
    fh = M()
    for i, (sx, y, h, c) in enumerate(((-1, 15, 5.6, "#d8bf98"), (1, 17, 6.4, "#c9927a"), (-1, 23, 6.8, "#c4cdc6"), (1, 25, 5.8, "#dccba6"), (-1, 31, 6, "#c98f6e"), (1, 33, 6.8, "#b9c3c9"))):
        T = at(sx * 5.6, y, 0) @ rot(z=-90 * sx)
        house(fh, T, 7.6, 5, h, 2.6, k.plaster(c), k.paint("#8c4a34", .1, rough=.9), .3, (.36, .46))
        for x in (-2.3, 0, 2.3):
            for z in (1.5, 4.2):
                win(fh, T @ at(x, -2.53, z), .9, 1.3, shutters=k.paint(["#5d7f6c", "#6b4a3a"][i % 2], .3))
    house(fh, at(0, 42, 0), 8, 5, 7, 3, k.plaster("#d9cdb4"), k.paint("#8c4a34", .1, rough=.9), .3, (.4, .5))
    s.add("far_houses", fh.obj("far_houses", .012), "houses down the street", role="scene")
    b = M(at(-4.3, 6.2, 0) @ rot(z=-90))
    b.box((7, 4, 6), k.brick("#9a5a44"), at(0, 0, 3))
    for x in (-1.9, 1.2):
        win(b, at(x, -2.04, 1.75), 1.0, 1.4, shutters=k.paint("#3f6b63", .35))
    b.box((7, .2, .7), k.rubble("#8f8878", 4), at(0, -2.02, .35))
    s.add("house_left", b.obj("house_left", .008), "brick house on the left")
    dr = M(at(-4.3, 6.2, 0) @ rot(z=-90) @ at(-.35, -2.06, 0))
    dr.box((1.15, .2, 2.35), k.wood("#4f3826"), at(0, .06, 1.17))
    fu.panel_leaf(dr, .96, 2.1, .05, k.paint("#7a2f28", .25), at(-.48, -.07, .08))
    s.add("house_door", dr.obj("house_door", .005), "house door", "house_left")
    f = Figure("anna", at(.05, 3.0, .015) @ rot(z=14), dict(gender=.1, age=.56, muscle=.5, weight=.45, height=.55, proportions=.7, caucasian=.8, asian=.1, african=.1), 1.70,
               {"upperarm_l": (.22, -1, .02), "lowerarm_l": (.1, -1, .3), "upperarm_r": (-.3, -1, .05), "lowerarm_r": (.35, -.55, .8), "hand_r": (.6, -.1, .7), "thigh_l": (.1, -1, .16), "calf_l": (.02, -1, -.1),
                "thigh_r": (-.1, -1, -.05), "calf_r": (-.04, -1, -.2), "curl_r": 40}, head=(-14, 4), skin_="#d09a7c", say="the person in the coat")
    f.dress(s, k.cloth("#e8e0d0", 500), k.cloth("#3a4152", 420), k.leather("#4a2c1c", .35), coat=k.cloth("#a4632f", 260, .95, sheen=.5), belt=k.leather("#3a2416", .4),
            hat=dict(mat=k.cloth("#5a3b2c", 300, .9, sheen=.5), band=k.cloth("#26201c", 400)), bag=dict(mat=k.leather("#7a4526", .4), side="l"),
            scarf=k.cloth("#2f6b66", 200, .95, "stripe", "#d9b56a", 16), hair=dict(colour="#5a3a22", length=.2, n=2200), eyes="#5a6b4a")
    # bollard and lamp post before, bicycle stand not needed
    lp = M(at(.62, 2.25, 0))
    gm = k.paint("#26332f", .15, rough=.35)
    lp.lathe([(.1, 0), (.11, .04), (.085, .1), (.07, .32), (.045, .36), (.04, 2.6), (.05, 2.62)], gm, n=28)
    s.add("lamp_post", lp.obj("lamp_post"), "lamp post in front")
    tb = M(at(-.62, 2.25, 0))
    tb.lathe([(.14, 0), (.15, .02), (.19, .3), (.21, .31), (.21, .35), (.185, .35), (.18, .31), (.01, .31)], k.ceramic("#a5653f", .55), n=40, caps=False)
    s.add("flower_tub", tb.obj("flower_tub", .003), "flower tub", group="tub")
    fl = M()
    a, r = k.RNG.uniform(0, 6.28, 34), .16 * k.RNG.uniform(0, 1, 34) ** .5
    flowers(fl, np.c_[-.62 + r * np.cos(a), 2.25 + r * np.sin(a), np.full(34, .31)], .3, ["#d9534a", "#f0e8da", "#c96fa0"], .036)
    k.leaves(fl, np.c_[-.62 + k.RNG.normal(size=500) * .1, 2.25 + k.RNG.normal(size=500) * .1, .32 + np.abs(k.RNG.normal(size=500)) * .1], .06, k.leaf("#4a6d30", "#7a9040"))
    s.add("flowers", fl.obj("flowers"), "flowers in the tub", "flower_tub", "tub")
    return s


@scene
def garden_gate_pair():
    s = Scene("Two people at a garden gate", "flat", {"exposure": .3, "sat": 1.12, "ink": {"width": 1.4},
              "inks": {"sky": {"width": 0, "inner": 0}, "lawn": {"width": 0, "inner": 0}, "path": {"width": 1, "inner": .3}, "hedge": {"inner": .05}, "tree": {"inner": .1}, "flower_bed": {"inner": .25}, **figure_inks("omar", "mei")}})
    k.haze(k.lin("#d9e4e4"), 200)
    k.sky("#5fa8de", "#f2f0e2", .5, 1.0, "#ffffff", "#c2ccd6", 1.3, 9.9)
    k.sun(46, 40, 3.8, "#fff0d0", .8)
    k.camera((0, -1.1, 1.4), (0, 4, 1.05), 34, (1360, 1100))
    s.add("sky", None, "sky", role="scene")
    gz = lambda x, y: .0 * x + .04 * k.fbm(x, y, 6, 2, 3)
    s.add("lawn", lawn("lawn", gz, (-7, 7), (1.5, 14), 26000, lambda x, y: abs(x) > .75, "#6fa03a", .09), "lawn", role="scene")
    p = M()
    for i in range(24):
        for j in range(4):
            p.box((.36, .5, .05), k.plaster(["#c9b99c", "#b8a88c", "#d6c8ac"][(i * 3 + j) % 3], .1, .2), at(-.56 + j * .37 + .18 * (i % 2) - .09, .8 + i * .52, .03 + k.RNG.normal() * .004))
    s.add("path", p.obj("path", .012), "garden path", role="scene")
    c = M(at(-3.6, 11, 0) @ rot(z=16))
    house(c, at(), 6, 4, 2.8, 2.4, k.plaster("#f0dfbb", 0, 0), k.paint("#b5583f", 0, rough=.9), .4)
    for x in (-1.8, 1.7):
        win(c, at(x, -2.05, 1.5), .9, 1.0, shutters=k.paint("#4f8a94", .05), pane=k.glass("#8db4c4"))
    c.box((.95, .1, 2.0), k.paint("#8c3b34", .05), at(0, -2.02, 1.0))
    s.add("cottage", c.obj("cottage", .01), "cottage")
    t = M()
    k.tree(t, (3.6, 9, 0), 5.6, k.bark("#7a5c44", 0), k.leaf("#5f9a3a", "#8fb84a", .25), 1.0, .2, 9000, .045, .3, 41)
    s.add("tree", t.obj("tree"), "tree")
    hd = M()
    for x0, x1 in ((-6, -1.0), (1.0, 6)):
        q = np.c_[k.RNG.uniform(x0, x1, 9000), k.RNG.normal(size=9000) * .16 + 5.6, k.RNG.uniform(0, 1.05, 9000)]
        k.leaves(hd, q, .13, k.leaf("#3f7a34", "#6f9f3f", .2))
        hd.box((x1 - x0, .24, .95), k.ground("hin", "#2c4f22", "#355a28", "#2c4a20"), at((x0 + x1) / 2, 5.62, .47))
    s.add("hedge", hd.obj("hedge"), "hedge")
    w = k.paint("#f4efe2", .03)
    g = M()
    for x in (-.86, .86):
        g.box((.15, .15, 1.35), w, at(x, 5.35, .67))
        g.ball(.095, w, at(x, 5.35, 1.42), 20)
    s.add("gate_posts", g.obj("gate_posts", .006), "gate posts", group="gate")
    L = at(-.77, 5.3, .1) @ rot(z=-58)
    l = M(L)
    for i in range(9):
        x = .07 + i * .172
        l.plate([(-.04, 0), (.04, 0), (.04, .9 + .1 * math.sin(i / 8 * math.pi)), (0, .97 + .1 * math.sin(i / 8 * math.pi)), (-.04, .9 + .1 * math.sin(i / 8 * math.pi))], .022, w, at(x, 0, 0) @ rot(x=90))
    for z in (.2, .72):
        l.box((1.5, .035, .08), w, at(.76, .028, z))
    s.add("gate_leaf", l.obj("gate_leaf", .003), "garden gate", "gate_posts", "gate", swing((L @ at(0, 0, .5)).translation, Z, L.to_3x3() @ V((0, -1, 0)), -40, 55))
    a = Figure("omar", at(-.62, 3.35, .055) @ rot(z=24), dict(gender=.95, age=.62, muscle=.55, weight=.62, height=.6, african=.6, asian=.1, caucasian=.3), 1.80,
               {"upperarm_l": (.35, -1, .1), "lowerarm_l": (.1, .05, 1), "hand_l": (.15, .25, 1), "upperarm_r": (-.2, -1, .02), "lowerarm_r": (-.05, -1, .22), "thigh_l": (.13, -1, .05), "calf_l": (.05, -1, -.04),
                "thigh_r": (-.13, -1, .02), "calf_r": (-.05, -1, -.06), "curl_l": 16}, head=(16, 3), skin_="#8a5a3f", say="the taller person")
    a.dress(s, k.cloth("#f2ead6", 400, .9, "check", "#c9574a", 13), k.cloth("#4f5f7a", 400), k.leather("#5b3520", .4), belt=k.leather("#3a2416", .4), vest=k.cloth("#4f7a5a", 300),
            hat=dict(mat=k.cloth("#d9b56a", 90, .9), band=k.cloth("#a5382d", 400), brim=.085, tip=-8), hair=dict(colour="#241a14", length=.03, n=1500), eyes="#3a261a")
    b = Figure("mei", at(.68, 3.45, .055) @ rot(z=-26), dict(gender=.08, age=.58, muscle=.5, weight=.5, height=.5, asian=.8, african=.05, caucasian=.15), 1.66,
               {"upperarm_r": (-.3, -1, .15), "lowerarm_r": (.45, .15, .9), "hand_r": (.3, .3, .9), "upperarm_l": (.25, -1, .02), "lowerarm_l": (.08, -1, .18), "thigh_l": (.1, -1, .04), "calf_l": (.02, -1, -.06),
                "thigh_r": (-.1, -1, .1), "calf_r": (-.02, -1, -.08), "curl_r": 20}, head=(-18, 2), skin_="#dba986", say="the person with the shoulder bag")
    b.dress(s, k.cloth("#e9c04f", 400), k.cloth("#6b4a5f", 400), k.leather("#2f2a2a", .4), coat=k.cloth("#3f7f94", 260, .95), belt=None, bag=dict(mat=k.leather("#a5602f", .4), side="r"),
            hair=dict(colour="#2a1d18", length=.2, n=2400, down=3.2), eyes="#3a261a", hem=.66)
    fl = M()
    q = np.r_[np.c_[k.RNG.uniform(-2.4, -.95, 44), k.RNG.uniform(2.0, 2.4, 44)], np.c_[k.RNG.uniform(.95, 2.4, 44), k.RNG.uniform(2.0, 2.4, 44)]]
    flowers(fl, np.c_[q, gz(q[:, 0], q[:, 1])], .4, ["#e5534a", "#f5f0e4", "#f0b83c", "#c96fb0"], .05)
    b_ = k.scatter(1800, (-2.5, 2.5), (1.95, 2.45), lambda x, y: abs(x) > .85)
    k.grass(fl, b_, np.zeros(len(b_)), k.leaf("#5f9a3a", "#8fb84a"), .28, .009)
    s.add("flower_bed", fl.obj("flower_bed"), "flower beds in front")
    return s


@scene
def workshop():
    s = Scene("Carpenter at a bench with a treadle grindstone", "photo", {"exposure": .35, "warm": .04})
    k.sky("#a9c6e0", "#eef0ec", .2, .6)
    k.camera((-.25, -1.2, 1.5), (.1, 3.2, 1.05), 31, (1360, 1020))
    k.area((-3.4, 2.2, 2.6), (.4, 3.2, .8), (2, 1.8), 330, "#e6effb", 150)
    k.area((.5, -.8, 2.9), (.1, 3.2, .6), (2.4, 1.6), 95, "#ffe9cc")
    w = M()
    k.planks(w, at(0, 5.2, 0), 8, 3.4, k.wood("#a07b54", .7, .6, old=.2), .2, .03)
    w.box((8.2, .05, 3.6), k.wood("#4a3422"), at(0, 5.26, 1.7))
    k.planks(w, at(3.4, 2.3, 0) @ rot(z=-90), 6.4, 3.4, k.wood("#a07b54", .7, .6, old=.2), .2, .03)
    w.box((.05, 6.6, 3.6), k.wood("#4a3422"), at(3.46, 2.3, 1.7))
    w.box((8.2, 7, .1), k.wood("#6d5238"), at(0, 2, 3.4))
    for i in range(4):
        w.beam((-3.6, .4 + i * 1.5, 3.2), (3.4, .4 + i * 1.5, 3.2), .16, .2, k.wood("#6d5238", .7))
    s.add("walls", w.obj("walls", .004), "board walls", role="scene")
    f = fu.floorboards(-3.8, 3.6, -1.2, 5.3, k.wood("#94714c", .6, .5), .19)
    f.box((7.6, 6.7, .02), k.wood("#33251a"), at(0, 2, -.035))
    s.add("floor", f.obj("floor", .003), "floor", role="scene")
    tr = M(at(.75, 5.12, 1.75))
    tr.box((2.2, .04, 1.0), k.wood("#7a583a", .6), at(0, 0, 0))
    stl, hw = k.metal("#b9bec2", .3), k.wood("#a5683a", .4)
    for i in range(6):
        tr.rod((-.95 + i * .13, -.05, .36), (-.95 + i * .13, -.05, .2 - .03 * i), .013, hw, 10)
        tr.beam((-.95 + i * .13, -.05, .2 - .03 * i), (-.95 + i * .13, -.05, .02 - .03 * i), .02 + .004 * i, .008, stl)
    tr.plate([(0, 0), (.62, .03), (.62, .13), (.0, .1)], .004, stl, at(.05, -.05, .16) @ rot(x=90))
    tr.plate([(-.13, -.02), (0, -.01), (0, .12), (-.13, .13), (-.1, .05)], .025, hw, at(.05, -.05, .16) @ rot(x=90))
    tr.rod((.85, -.05, .4), (.85, -.05, .05), .017, hw)
    tr.box((.13, .05, .05), stl, at(.85, -.05, .41))
    s.add("tool_board", tr.obj("tool_board", .002), "tool board")
    # shelf with a cupboard door ajar
    C = at(-1.75, 4.95, 0)
    cb_ = k.paint("#5f7f7a", .3, "#8a6a48")
    c = M(C)
    for x in (-.55, .55):
        c.box((.035, .42, 2.0), cb_, at(x, 0, 1.0))
    for z in (.06, .7, 1.2, 1.98):
        c.box((1.1, .42, .035), cb_, at(0, 0, z))
    c.box((1.1, .02, 2.0), k.wood("#6d5238"), at(0, .2, 1.0))
    s.add("cupboard", c.obj("cupboard", .004), "cupboard", group="cupboard")
    j = M(C)
    for i in range(6):
        for z, h in ((.72, .2), (1.22, .26)):
            j.lathe([(.05, 0), (.06, .02), (.06, h * .7), (.035, h * .85), (.04, h)], k.ceramic(["#a5653f", "#d9d2c4", "#6f8f9c", "#8f8a5a"][(i + int(z)) % 4], .3), at(-.42 + i * .165, -.02, z), 24)
    s.add("jars", j.obj("jars"), "jars", "cupboard", "cupboard")
    for q, sg, op in (("left", -1, 78), ("right", 1, 0)):
        hx = C @ at(sg * .565, -.215, .05)
        L = hx @ rot(z=-op if sg < 0 else op) @ (rot(z=180) if sg > 0 else rot())
        d = M(L)
        fu.panel_leaf(d, .555, 1.93, .025, cb_, at(0, -.012 * (1 if sg < 0 else -1), 0), ((.05, .48), (.55, .95)), 1)
        d.ball(.016, k.metal("#c9a04c", .3), at(.5, -.03 * (1 if sg < 0 else -1), .95), 14)
        s.add(f"cupboard_{q}_door", d.obj(f"cupboard_{q}_door", .003), f"{q} cupboard door", "cupboard", "cupboard",
              swing((hx @ at(0, 0, .96)).translation, Z, L.to_3x3() @ V((0, 1, 0)), -op + 1 if sg < 0 else 0, 30 if sg < 0 else 70))
    fg = Figure("ivo", at(.12, 3.3, 0) @ rot(z=-10), dict(gender=.95, age=.68, muscle=.62, weight=.6, height=.6, caucasian=.7, asian=.2, african=.1), 1.79,
                {"upperarm_l": (.3, -1, .28), "lowerarm_l": (-.25, -.35, 1), "hand_l": (-.15, -.25, 1), "upperarm_r": (-.35, -1, .2), "lowerarm_r": (.2, -.45, 1), "hand_r": (.2, -.2, 1), "thigh_l": (.12, -1, .08), "calf_l": (.04, -1, -.08),
                 "thigh_r": (-.13, -1, -.04), "calf_r": (-.05, -1, -.12), "curl_l": 46, "curl_r": 46}, head=(8, 12), skin_="#c48a68", say="the carpenter")
    fg.dress(s, k.cloth("#7f9ab0", 400, .9, "stripe", "#dfe6ea", 34), k.cloth("#5a5148", 380), k.leather("#4a3020", .5), belt=k.leather("#3a2416", .4), apron=k.cloth("#b59468", 240, .95),
             hat=dict(mat=k.cloth("#5f5a50", 240, .95, "check", "#3a362f", 30), cap=True), hair=dict(colour="#8a7f74", length=.035, n=1600), eyes="#4a5f6b")
    # bench before the legs
    bn = fu.table("bench", at(.1, 2.55, 0) @ rot(z=2), 1.75, .55, .8, k.wood("#a87c4e", .5, .6), .08, .13, turned=False)
    s.add("bench", bn, "work bench", group="bench")
    bt = at(.1, 2.55, .8) @ rot(z=2)
    pl = M(bt)
    pl.box((.98, .17, .035), k.wood("#d9b07a", .5, .3), at(.05, .03, .018))
    s.add("plank", pl.obj("plank", .002), "plank", "bench", "bench")
    pn = M(bt @ at(.03, .05, .036) @ rot(z=5))
    pn.box((.3, .066, .055), k.wood("#9a5f34", .3), at(0, 0, .028))
    pn.box((.06, .045, .006), stl, at(.02, 0, .075) @ rot(y=-48))
    pn.plate([(-.03, 0), (.03, 0), (.045, .05), (.035, .09), (0, .085), (-.012, .04)], .026, k.wood("#6d3f22", .3), at(-.09, 0, .055) @ rot(x=90))
    pn.ball(.019, k.wood("#6d3f22", .3), at(.105, 0, .075), 16)
    a_, b_ = (bt @ at(.03, .05, .07)).translation, (bt @ at(.33, .076, .07)).translation
    s.add("plane", pn.obj("plane", .003), "wood plane", "plank", "bench", slide(a_, b_, -.8, 1.0))
    sv = M(bt)
    for i in range(34):
        a = np.linspace(0, k.RNG.uniform(4, 11), 26)
        r = k.RNG.uniform(.008, .02) * (1 + a * .03)
        c0 = [k.RNG.uniform(-.75, .8), k.RNG.uniform(-.25, .2), .012]
        x = np.c_[r * np.cos(a), a * .0012, r * np.sin(a) + r.max()]
        e = np.c_[0 * a, 0 * a + .014, 0 * a]
        ro = np.array(rot(z=k.RNG.uniform(0, 180)))[:3, :3]
        v = np.r_[(x - e) @ ro.T, (x + e) @ ro.T] + c0
        i_ = np.arange(25)
        sv.add(v, [np.stack([i_, i_ + 1, i_ + 27, i_ + 26], -1)], v, k.wood("#e3c08c", .6, .3))
    s.add("shavings", sv.obj("shavings", solid=.0008), "wood shavings", "bench", "bench")
    # treadle grindstone in front right
    G = at(1.5, 2.35, 0) @ rot(z=-24)
    gf = M(G)
    gw = k.wood("#7d5c3e", .6, .5)
    for y in (-.13, .13):
        for x in (-.3, .3):
            gf.beam((x * 1.15, y * 1.3, 0), (x * .85, y, .62), .055, .055, gw)
        gf.box((.8, .055, .08), gw, at(0, y, .62))
        gf.box((.62, .035, .05), gw, at(0, y * 1.2, .2))
    for x in (-.36, .36):
        gf.box((.05, .3, .07), gw, at(x, 0, .62))
    s.add("grinder_frame", gf.obj("grinder_frame", .005), "frame of the grindstone", group="grinder")
    gc = G @ at(0, 0, .69)
    gn = G.to_3x3() @ V((0, -1, 0))
    gs = M(gc @ rot(x=90))
    gs.lathe([(.02, -.04), (.265, -.045), (.275, -.03), (.275, .03), (.265, .045), (.02, .04)], k.rubble("#a8a196", 9, 1, 0), n=64)
    gs.cyl(.02, .42, k.metal("#4a4d50", .4, .3), at(0, 0, -.2), 16)
    gs.beam((0, 0, .2), (.085, .05, .2), .025, .012, k.metal("#4a4d50", .4, .3))
    s.add("grindstone", gs.obj("grindstone", .004), "grindstone", "grinder_frame", "grinder", turn(gc.translation, gn))
    td = M(G)
    p0 = np.array([-.33, 0, .13])
    td.box((.62, .15, .025), gw, at(-.02, -.02, .13) @ rot(y=8))
    td.rod((.09, -.2, .13), (.085, -.2, .74), .008, k.metal("#4a4d50", .4, .3))
    td.rod((.09, -.2, .11), (.09, 0, .11), .008, k.metal("#4a4d50", .4, .3))
    s.add("treadle", td.obj("treadle", .003), "treadle of the grindstone", "grinder_frame", "grinder", turn(G @ V(p0), gn, -7, 9))
    ln = M()
    ln.rod((-.95, 3.3, 3.2), (-.95, 3.3, 2.42), .006, k.cloth("#2b2622"), 6)
    ln.lathe([(.19, 0), (.18, .01), (.06, .11), (.035, .16), (.02, .18)], k.paint("#3f6b63", .1, rough=.3), at(-.95, 3.3, 2.26), 40, caps=False)
    ln.ball(.045, k.glow("#ffe2b0", 5), at(-.95, 3.3, 2.29), 20)
    s.add("lamp", ln.obj("lamp"), "hanging lamp", joint=pendulum((-.95, 3.3, 3.2), (0, -1, 0), 10))
    st = M(at(-1.12, 2.3, 0) @ rot(z=20))
    st.cyl(.17, .035, gw, at(0, 0, .5), 28)
    for i in range(3):
        a = i * 2.094 + .4
        st.rod((.2 * math.cos(a), .2 * math.sin(a), 0), (.1 * math.cos(a), .1 * math.sin(a), .5), .018, gw, 10, .014)
    s.add("stool", st.obj("stool", .004), "stool", group="stool")
    pot = M(at(-1.12, 2.3, .536))
    pot.lathe([(.06, 0), (.07, .01), (.075, .13), (.08, .135), (.072, .135), (.066, .02), (.001, .02)], k.metal("#a8763c", .35, .1), n=36, caps=False)
    pot.rod((0, .01, .03), (.05, .03, .27), .008, hw, 10)
    a = np.linspace(0, np.pi, 18)
    pot.tube(np.c_[.078 * np.cos(a), 0 * a, .12 + .1 * np.sin(a)], .004, k.metal("#4a4d50", .4), 8)
    s.add("glue_pot", pot.obj("glue_pot"), "glue pot with a brush", "stool", "stool")
    return s


@scene
def harbour_market():
    s = Scene("Three people at a harbour market", "painted", {"exposure": .2, "warm": .05, "sat": 1.12, "brush": {"size": 2.4, "relief_amount": .011},
              "brushes": {"sky": {"size": 4}, "sea": {"size": 3.2}, "quay": {"size": 3}, "far_shore": {"size": 3}, "house": {"size": 3}, "lea_eyes": {"size": 1}, "tom_eyes": {"size": 1}, "ada_eyes": {"size": 1}}})
    k.haze(k.lin("#d3dcdd"), 260)
    k.sky("#5f9ccc", "#f0e9d6", .55, 1.0, "#fff3e0", "#a9b2be", 1.4, 5.6)
    k.sun(40, 44, 4.0, "#ffe4b8", 1.2)
    k.camera((0, -1.4, 1.5), (0, 4, 1.05), 33, (1400, 1060))
    s.add("sky", None, "sky", role="scene")
    fs = M()
    fs.grid(lambda u, v: ((u - .5) * 260, 110 + v * 30, -1 + (8 + 6 * k.fbm((u - .5) * 260, 0 * u, 80, 4, 7)) * np.sin(v * np.pi / 2)), 120, 8, k.ground("fs", "#6f8a4f", "#97935a", "#5d7038"))
    s.add("far_shore", fs.obj("far_shore", smooth=180), "far shore", role="scene")
    se = M()
    se.grid(lambda u, v: ((u - .5) * 300, 7 + 120 * v, -.9 + 0 * u), 8, 8, k.water("#3a7484", .7, .3, (1, 2, 1)))
    s.add("sea", se.obj("sea"), "water", role="scene")
    q = M()
    for i in range(16):
        for j in range(8):
            q.box((.98, .98, .3), k.rubble("#a89d8b", 3, 1.1, .1), at(-7.7 + i * 1.0 + .5 * (j % 2), .1 + j, -.15 + k.RNG.normal() * .005))
    q.box((17, .3, 1.6), k.rubble("#8f8676", 2), at(0, 7.65, -.75))
    s.add("quay", q.obj("quay", .02), "quay", role="scene")
    bo = M(at(1.7, 11.5, -.75) @ rot(z=8))
    xs = np.linspace(-3, 3, 30)
    wd = 1.05 * np.clip(1 - np.abs(xs / 3.08) ** 3.2, 0, 1) ** .6
    sh = .85 + .45 * np.abs(xs / 3) ** 2.2
    for z0, z1, m in ((-.2, .55, k.paint("#e6dfcd", .2)), (.55, 1.0, k.paint("#2f6f8a", .25))):
        for sd in (-1, 1):
            a = np.c_[xs, sd * wd * (.75 + .25 * z0), z0 * sh]
            b = np.c_[xs, sd * wd * (.75 + .25 * z1), z1 * sh]
            i = np.arange(29)
            bo.add(np.r_[a, b], [np.stack([i, i + 1, i + 31, i + 30], -1)[:, ::sd]], np.r_[a, b], m)
    d = np.r_[np.c_[xs, -wd * .95, .8 * sh], np.c_[xs, wd * .95, .8 * sh]]
    i = np.arange(29)
    bo.add(d, [np.stack([i, i + 1, i + 31, i + 30], -1)], d, k.wood("#a5835a"))
    bo.box((1.2, 1.1, 1.1), k.paint("#e6dfcd", .2), at(-1.0, 0, 1.3))
    bo.box((1.4, 1.3, .08), k.paint("#a5432f", .2), at(-1.0, 0, 1.88))
    bo.box((.5, .02, .4), k.glass(), at(-1.0, -.56, 1.5))
    bo.rod((.9, 0, .8), (.9, 0, 4.2), .05, k.wood("#b98d5c"), 12, .035)
    bo.rod((.95, 0, 1.6), (2.7, 0, 2.3), .035, k.wood("#b98d5c"), 10)
    for x, z in ((3.0, 1.25), (-3.0, 1.25)):
        bo.rod((.9, 0, 4.1), (x, 0, z), .01, k.cloth("#3a332c"), 5)
    s.add("boat", bo.obj("boat", smooth=50), "fishing boat", group="boat")
    h = M(at(-6.2, 10.5, -.9) @ rot(z=-58))
    house(h, at(), 6, 4.5, 4.2, 2.5, k.plaster("#d9a77a"), k.paint("#8c4a34", .1, rough=.9), .3, (.34, .44))
    for x in (-1.8, 0, 1.8):
        win(h, at(x, -2.28, 2.7), .8, 1.1, shutters=k.paint("#3f6b7a", .3))
    s.add("house", h.obj("house", .01), "house at the water")
    # stall
    T = at(.95, 4.35, 0) @ rot(z=-5)
    wd_ = k.wood("#9c764c", .7, .5)
    st = M(T)
    k.planks(st, at(0, 0, .82) @ rot(x=90) @ at(0, 0, -.42), 2.2, .84, wd_, .17)
    for x in (-1.02, 1.02):
        for y in (-.38, .38):
            st.beam((x, y, 0), (x, y, 2.15 + (.25 if y > 0 else 0)), .07, .07, wd_)
    k.planks(st, at(0, -.42, .3), 2.16, .5, wd_, .16, .025, vertical=False)
    s.add("stall", st.obj("stall", .005), "market stall", group="stall")
    aw = M(T)
    mt = k.cloth("#c9503f", 300, .9, "stripe", "#f3e8d0", 3.2)
    aw.grid(lambda u, v: ((u - .5) * 2.4, .5 - 1.35 * v, 2.44 - .42 * v - .05 * np.sin(v * np.pi)), 60, 14, mt, size=(2.4, 1.4))
    aw.grid(lambda u, v: ((u - .5) * 2.4, -.85 + 0 * u, 2.02 - v * (.14 + .06 * np.abs(np.sin(u * 2.4 * 3.2 * np.pi)))), 100, 5, mt, size=(2.4, .2))
    hx = T @ at(0, .5, 2.44)
    s.add("awning", aw.obj("awning", solid=.008, smooth=60), "awning of the stall", "stall", "stall", swing(hx.translation, T.to_3x3() @ V((1, 0, 0)), T.to_3x3() @ V((0, .42, 1.35)), -25, 25))
    fr = M(T)
    for b in range(4):
        x0 = -.78 + b * .52
        for zz in (.03, .11):
            for y in (-.3, .3):
                fr.box((.46, .015, .06), k.wood("#cda06a", vary=.8), at(x0, y, .84 + zz))
            for x in (-.23, .23):
                fr.box((.015, .6, .06), k.wood("#cda06a", vary=.8), at(x0 + x, 0, .84 + zz))
        for i in range(24):
            r = (.052, .045, .055, .05)[b]
            fr.ball(r, k.paint(["#c9432f", "#e0a12c", "#7f9f3a", "#d9702c"][b], 0, rough=.4, dirt=0), at(x0 - .16 + .108 * (i % 4), -.23 + .092 * (i // 4), .92 + k.RNG.uniform(0, .05)), 14)
    s.add("fruit", fr.obj("fruit", .001), "boxes of fruit", "stall", "stall")
    sc = M(T @ at(.5, -.12, 2.1))
    ch = k.metal("#b9a06a", .3)
    sc.rod((0, 0, .1), (0, 0, -.32), .004, ch, 6)
    sc.lathe([(.001, 0), (.09, .012), (.12, .04)], ch, at(0, 0, -.62), 32, caps=False)
    for i in range(3):
        a = i * 2.094
        sc.rod((.115 * math.cos(a), .115 * math.sin(a), -.58), (0, 0, -.33), .0025, ch, 5)
    s.add("scale", sc.obj("scale", solid=.003, smooth=60), "hanging scale", "stall", "stall", pendulum((T @ at(.5, -.12, 2.2)).translation, (0, -1, 0), 12))
    # people: seller behind the stall, two in front
    a = Figure("tom", at(1.15, 5.05, 0) @ rot(z=-6), dict(gender=.95, age=.7, muscle=.55, weight=.72, height=.55, caucasian=.7, asian=.2, african=.1), 1.76,
               {"upperarm_l": (.3, -1, .3), "lowerarm_l": (-.1, -.3, 1), "upperarm_r": (-.3, -1, .2), "lowerarm_r": (.1, .1, 1), "thigh_l": (.12, -1, 0), "thigh_r": (-.12, -1, 0), "curl_l": 30, "curl_r": 22},
               head=(-10, 4), skin_="#c9906e", say="the seller")
    a.dress(s, k.cloth("#e9e2d0", 400), k.cloth("#4a4238", 400), k.leather("#3a2618", .5), belt=k.leather("#3a2416", .4), vest=k.cloth("#6b4a34", 300), apron=k.cloth("#4f6f8a", 260),
            hat=dict(mat=k.cloth("#3a4552", 260, .95), cap=True), hair=dict(colour="#9a8f84", length=.035, n=1500), eyes="#4a5f6b")
    b = Figure("lea", at(-.55, 3.3, 0) @ rot(z=30), dict(gender=.08, age=.55, muscle=.5, weight=.48, height=.55, african=.45, asian=.15, caucasian=.4), 1.69,
               {"upperarm_l": (.25, -1, .25), "lowerarm_l": (.2, .1, 1), "hand_l": (.2, .2, 1), "upperarm_r": (-.22, -1, 0), "lowerarm_r": (-.02, -1, .2), "thigh_l": (.1, -1, .14), "calf_l": (.02, -1, -.12),
                "thigh_r": (-.1, -1, -.06), "calf_r": (-.03, -1, -.16), "curl_l": 18}, head=(20, 2), skin_="#a5704f", say="the person in the blue coat")
    b.dress(s, k.cloth("#f0e6d2", 400), k.cloth("#5a3f3a", 400), k.leather("#5b3520", .4), coat=k.cloth("#34588a", 260, .95, sheen=.5), belt=k.leather("#8a5a34", .4),
            hat=dict(mat=k.cloth("#e0c07a", 80, .9), band=k.cloth("#34588a", 400), brim=.09), hair=dict(colour="#2a1c16", length=.22, n=2200), eyes="#3a261a")
    c = Figure("ada", at(-1.55, 3.95, 0) @ rot(z=-14), dict(gender=.12, age=.85, muscle=.45, weight=.6, height=.45, caucasian=.8, asian=.1, african=.1), 1.62,
               {"upperarm_l": (.28, -1, .05), "lowerarm_l": (0, -.8, .6), "upperarm_r": (-.25, -1, 0), "lowerarm_r": (-.05, -1, .2), "thigh_l": (.1, -1, .05), "thigh_r": (-.1, -1, 0), "curl_l": 55},
               head=(26, 0), skin_="#d9ab90", say="the older person with the scarf")
    c.dress(s, k.cloth("#d9cbb4", 400), k.cloth("#4f4a52", 400), k.leather("#2f2420", .5), coat=k.cloth("#6f4a5f", 260, .95, sheen=.5), scarf=k.cloth("#d9a33c", 200, .95),
            bag=dict(mat=k.leather("#6d3f22", .45), side="r"), hair=dict(colour="#b9b3aa", length=.1, n=2000, bun=True), eyes="#4a5f6b", hem=.42)
    bk = M(at(.32, 2.95, 0))
    for j in range(9):
        r = .17 + .012 * j
        t = np.linspace(0, 2 * np.pi, 41)[:-1]
        bk.tube(np.c_[r * np.cos(t), r * .8 * np.sin(t), .015 + j * .026 + .004 * np.sin(t * 20 + j * np.pi)], .012, k.wood("#b98d52", vary=.8), 6, True)
    t = np.linspace(0, np.pi, 24)
    bk.tube(np.c_[.265 * np.cos(t), 0 * t, .22 + .22 * np.sin(t)], .012, k.wood("#b98d52"), 8)
    bk.cyl(.18, .01, k.wood("#b98d52"), at(0, 0, .01), 24)
    s.add("basket", bk.obj("basket"), "basket on the quay", group="basket_all")
    fi = M(at(.32, 2.95, 0))
    for i in range(9):
        a = np.linspace(0, 1, 14)
        ang = k.RNG.uniform(0, 3.14)
        L = .27
        p = np.c_[(a - .5) * L * math.cos(ang) + k.RNG.normal() * .04, (a - .5) * L * .7 * math.sin(ang) + k.RNG.normal() * .03, .2 + i * .008 + .02 * np.sin(a * 3)]
        fi.tube(p, .03 * np.array([.15, .5, .75, .95, 1, 1, .95, .85, .7, .5, .32, .2, .55, .8]), k.metal("#9fb0b8", .25), 12)
    s.add("fish", fi.obj("fish", smooth=180), "fish in the basket", "basket", "basket_all")
    return s
