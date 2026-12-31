"""Machines: joints, wheels, loops and locks move as they must, and overlaps are found."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.machine import check, model, outline, simple, solve, view, works

UP = [0, 0, 1]


def part(name, at=(0, 0, 0), axis=UP, **more):
    return dict(id=name, kind="free", at=list(at), axis=list(axis), material="m", **more)


def machine(parts, joints, drive, end, **more):
    return dict(format="artpipe.machine/1", name="t", units="mm", scale=dict(what="x", mm=1),
                materials=dict(m=dict(color="#808080", metallic=0, roughness=.5)), parts=parts, joints=joints,
                controls=[dict(id="c", joint=drive, range=sorted([0, end]))],
                cycle=dict(seconds=2, ease="even", keys=[dict(t=0, c=0), dict(t=2, c=end)]), **more)


def turn(name, **more):
    return dict(part=name, type="turn", **more)


def last(m, name, frames=48):
    wrong = model.faults(m)
    if wrong:
        raise AssertionError(wrong)
    return [v[0] for v in solve.run(m, frames)["values"][name]]


class Movement(unittest.TestCase):
    def test_wheels_turn_by_their_teeth_and_axes(self):
        link = dict(type="gear", a="a", b="b", teeth=[10, 30], module=1)
        pair = [part("a"), part("b", (20, 0, 0))]
        m = machine(pair, [turn("a"), turn("b")], "a", 360, links=[link])
        self.assertAlmostEqual(last(m, "b")[-1], -120)
        flipped = deepcopy(m)
        flipped["parts"][1]["axis"] = [0, 0, -1]
        self.assertAlmostEqual(last(flipped, "b")[-1], 120)
        ring = machine([part("a"), part("b", (-10, 0, 0))], [turn("a"), turn("b")], "a", 360,
                       links=[dict(link, teeth=[10, -30])])
        self.assertAlmostEqual(last(ring, "b")[-1], 120)
        cone = machine([part("a"), part("b", (10, 0, 10), (1, 0, 0))], [turn("a"), turn("b")], "a", 360,
                       links=[dict(link, teeth=[20, 20])])
        self.assertAlmostEqual(abs(last(cone, "b")[-1]), 360)

    def test_planet_wheel_rolls_round_a_still_sun(self):
        m = machine([part("sun"), part("arm"), part("planet", (20, 0, 0))],
                    [turn("sun"), turn("arm"), turn("planet", parent="arm")], "arm", 360,
                    links=[dict(type="gear", a="sun", b="planet", teeth=[30, 10], module=1, carrier="arm")])
        m["controls"].append(dict(id="hold", joint="sun", range=[0, 0]))
        self.assertAlmostEqual(last(m, "planet")[-1], 3 * 360)

    def test_crank_and_rod_follow_the_formula(self):
        m = model.load(ROOT / "tools/artpipe/capabilities/machine/examples/crank_slider.json")
        r = solve.run(m, 60)
        a = np.radians([v[0] for v in r["values"]["crank"]])
        want = 20 * np.cos(a) + np.sqrt(100 ** 2 - (20 * np.sin(a)) ** 2) - 120
        self.assertLess(np.abs(want - [v[0] for v in r["values"]["ram"]]).max(), 1e-5)
        self.assertEqual(solve.report(m, r)["problems"], [])

    def test_four_bar_linkage_stays_closed(self):
        m = machine([part("crank"), part("rocker", (100, 0, 0)), part("rod")], [turn("crank"), turn("rocker")], "crank", 360,
                    rods=[dict(part="rod", a="crank", a_at=[20, 0, 0], b="rocker", b_at=[100, 60, 0], axis=UP)])
        r = solve.run(m, 72)
        self.assertLess(r["pin_gap"].max(), 1e-5)
        self.assertEqual(solve.report(m, r)["problems"], [])

    def test_a_rod_that_cannot_reach_is_reported(self):
        m = machine([part("crank"), part("rocker", (100, 0, 0)), part("rod")], [turn("crank"), turn("rocker")], "crank", 360,
                    rods=[dict(part="rod", a="crank", a_at=[60, 0, 0], b="rocker", b_at=[100, 10, 0], axis=UP)])
        problems = " ".join(solve.report(m, solve.run(m, 48))["problems"])
        self.assertIn("changes its length", problems)

    def test_ratchet_keeps_what_it_gained(self):
        m = machine([part("a"), part("b")], [turn("a"), turn("b")], "a", 35, links=[dict(type="ratchet", a="a", b="b", teeth=[1, 36])])
        m["cycle"]["keys"] = [dict(t=0, c=0), dict(t=.5, c=35), dict(t=1, c=0), dict(t=1.5, c=35), dict(t=2, c=0)]
        self.assertAlmostEqual(last(m, "b", 80)[-1], 65)

    def test_escapement_steps_on(self):
        m = machine([part("a"), part("b")], [turn("a"), turn("b")], "a", 720,
                    links=[dict(type="follow", a="a", b="b", table=[[0, 0], [90, 0], [120, 6], [270, 6], [300, 12]], period=360, step=12)])
        self.assertAlmostEqual(last(m, "b")[-1], 24)

    def test_lock_holds_and_is_reported(self):
        m = machine([part("a"), part("b")], [turn("a"), turn("b")], "a", 90, locks=[dict(joint="b", held=0, until=dict(joint="a", min=80))])
        m["controls"].append(dict(id="d", joint="b", range=[0, 50]))
        m["cycle"]["keys"] = [dict(t=0, c=0, d=0), dict(t=1, c=90, d=50), dict(t=2, c=0, d=0)]
        r = solve.run(m, 48)
        b, a = (np.array([v[0] for v in r["values"][n]]) for n in "ba")
        self.assertTrue((b[a < 79] == 0).all())
        self.assertIn("a lock held back b", solve.report(m, r)["problems"])

    def test_repeat_copies_part_joint_and_rod(self):
        m = machine([part("hub"), part("dog", (50, 0, 0), repeat=dict(count=4)), part("rod", (10, 0, 0), repeat=dict(count=4))],
                    [turn("hub"), dict(part="dog", type="slide", axis=[1, 0, 0])], "hub", 60,
                    rods=[dict(part="rod", a="hub", a_at=[10, 0, 0], b="dog", b_at=[50, 0, 0], axis=UP)])
        m = model.expand(m)
        r = solve.run(m, 48)
        ends = [r["values"][f"dog_{i}"][-1][0] for i in range(1, 5)]
        self.assertLess(max(ends) - min(ends), 1e-6)
        self.assertLess(ends[0], -4)

    def test_wrong_files_are_refused_in_plain_words(self):
        m = machine([part("a")], [turn("a", parent="gone")], "a", 10)
        self.assertIn("there is no part 'gone'", " ".join(model.faults(m)))
        m = machine([part("a"), part("b")], [turn("a", parent="b"), turn("b", parent="a")], "a", 10)
        self.assertIn("hangs on itself", " ".join(model.faults(m)))


class Overlaps(unittest.TestCase):
    def test_depth_is_the_true_depth(self):
        block = [[-5, -5], [5, -5], [5, 5], [-5, 5]]
        a = simple.body(*simple.build(part("a", shape=dict(solids=[dict(type="extrude", outline=block, z=[0, 10])]))))
        for gap, want in ((.01, 0), (0, 0), (-.3, .3), (-2, 2)):
            self.assertAlmostEqual(check.depth(a, a.translate([10 + gap, 0, 0]))[0], want, places=4)

    def test_thread_runs_free_in_its_nut_and_jams_when_turned(self):
        thread = dict(type="thread", radius=10, pitch=3, depth=1.2)
        screw = part("screw", shape=dict(solids=[dict(thread, z=[0, 40])]))
        nut = part("nut", (0, 0, 13), shape=dict(solids=[dict(type="hex", across=30, z=[0, 9]), dict(thread, radius=10.12, z=[-1, 10], cut=True)]))
        m = machine([screw, nut], [dict(part="screw", type="screw", lead=3, nut="nut")], "screw", 720)
        for good in (True, False):
            ready, _ = model.settle(m)
            if not good:
                ready["parts"][1]["turn"] += 180
            r = solve.run(ready, 48)
            shapes = {p["id"]: simple.build(p) for p in ready["parts"]}
            rows = check.overlaps(ready, r, shapes, every=6)
            self.assertEqual(all(row["good"] for row in rows), good)


class Reading(unittest.TestCase):
    """The rules on doors of other sizes, counts and sides than any picture they were written for."""
    def door(self, bars, mirrored=False, wide=300, high=400):
        side = -1 if mirrored else 1
        x = lambda u: 500 + side * (u - 500)
        box = lambda w, h: [[x(500 - w), 500 - h], [x(500 + w), 500 - h], [x(500 + w), 500 + h], [x(500 - w), 500 + h]]
        rods = []
        for i in range(bars):
            a = 2 * np.pi * i / bars
            rods.append(dict(id=f"rod_{i}", kind="rod", color="#666666", layer=3, width=16,
                             line=[[500 + 60 * np.cos(a), 500 - 60 * np.sin(a)], [500 + 200 * np.cos(a), 500 - 200 * np.sin(a)]]))
        hinge = [[x(500 - wide - 60), 350], [x(500 - wide - 10), 350], [x(500 - wide - 10), 370], [x(500 - wide + 80), 370], [x(500 - wide + 80), 430],
                 [x(500 - wide - 10), 430], [x(500 - wide - 10), 450], [x(500 - wide - 60), 450]]
        axis = x(500 - wide - 35)
        plate = lambda name, layer, w, h, kind: dict(id=name, kind=kind, color="#666666", layer=layer, outline=box(w, h))
        return json.loads(json.dumps(dict(format="artpipe.reading/1", name="t", scale=dict(what="height", mm=600, px=2 * high),
                    pictures=dict(front=dict(file="none.png", view="front")),
                    parts=[plate("wall", 0, wide, high, "frame"), plate("leaf", 1, wide - 50, high - 50, "housing"), *rods,
                           dict(id="handle", kind="wheel", color="#aa2222", layer=4, circle=[500, 500, 90], hub=26, rim=16, spokes=[0, 120, 240]),
                           dict(id="joint", kind="bearing", color="#666666", layer=2, outline=hinge)],
                    works=[dict(type="hinged", part="leaf", on="wall", line=[[axis, 350], [axis, 450]], by_hand=True),
                           dict(type="turns", part="handle", on="leaf", by_hand=True), dict(type="fixed", part="joint", on="wall"),
                           dict(type="star", part="handle", on="leaf", into="wall", **{"with": [r["id"] for r in rods]}),
                           dict(type="first", part="handle", **{"with": ["leaf"]})]), default=float))

    def test_doors_lock_open_and_touch_nothing(self):
        for bars, mirrored in ((4, False), (6, True)):
            with self.subTest(bars=bars, mirrored=mirrored):
                m = json.loads(json.dumps(works.Works(self.door(bars, mirrored), ".").build(), default=float))
                self.assertEqual(model.faults(m), [])
                r = solve.run(m, 48)
                self.assertEqual(solve.report(m, r)["problems"], [])
                shapes = {p["id"]: simple.build(p) for p in m["parts"]}
                self.assertEqual([row for row in check.overlaps(m, r, shapes, every=2) if not row["good"]], [])
                away = [solve.run(m, 48)["places"][:, r["names"].index("leaf")] @ np.array([*np.array([0., 0, 0]), 1])]
                self.assertLess(away[0][:, 1].min(), -20)  # towards the viewer
                # Closed, every bar stands in the wall: pull the leaf without the wheel and it hits.
                stuck = dict(m, locks=[], cycle=dict(m["cycle"], keys=[dict(t=0, handle=0, leaf=0), dict(t=1, handle=0, leaf=10), dict(t=2, handle=0, leaf=0)], seconds=2))
                rows = check.overlaps(stuck, solve.run(stuck, 48), shapes, every=4)
                self.assertEqual({row["b"] for row in rows if row["a"] == "wall" and not row["good"]} >= {f"rod_{i}_bar" for i in range(bars) if i}, True)

    def valve(self, turned, size):
        """A passage with a screw across it; `turned` lays the whole picture on its side."""
        put = lambda u, v: [500 + (v - 500) * size, 500 + (u - 500) * size] if turned else [500 + (u - 500) * size, 500 + (v - 500) * size]
        part = lambda name, kind, a, b, width, **more: dict(id=name, kind=kind, color="#444444", layer=1, line=[put(*a), put(*b)], width=width * size, **more)
        return json.loads(json.dumps(dict(
            format="artpipe.reading/1", name="t", scale=dict(what="length", mm=300, px=400 * size), pictures=dict(front=dict(file="none.png", view="front")),
            parts=[part("tube", "pipe", (300, 600), (700, 600), 220), part("end", "flange", (260, 606), (300, 606), 300),
                   part("stud", "bolt", (260, 590), (240, 590), 40), part("dome", "housing", (500, 495), (500, 400), 150), part("ring", "nut", (500, 400), (500, 360), 120),
                   part("spindle", "screw", (500, 360), (500, 300), 70), part("grip", "wheel", (500, 300), (500, 250), 260, circle=[*put(500, 275), 130 * size], rim=30 * size)],
            works=[dict(type="fixed", part="end", on="tube"), dict(type="fixed", part="stud", on="end"), dict(type="fixed", part="dome", on="tube"),
                   dict(type="fixed", part="ring", on="dome"), dict(type="fixed", part="grip", on="spindle"),
                   dict(type="screws", part="spindle", on="ring", into="tube", by_hand=True)]), default=float))

    def test_a_screw_opens_the_passage(self):
        for turned, size in ((False, 1.), (True, .6)):
            with self.subTest(turned=turned):
                m = json.loads(json.dumps(works.Works(self.valve(turned, size), ".").build(), default=float))
                self.assertEqual(model.faults(m), [])
                m, _ = model.settle(model.expand(m))
                r = solve.run(m, 48)
                self.assertEqual(solve.report(m, r)["problems"], [])
                shapes = {p["id"]: simple.build(p) for p in m["parts"]}
                self.assertEqual([row for row in check.overlaps(m, r, shapes, every=4) if not row["good"]], [])
                # A thin needle down the middle of the passage: stopped when closed, free when open.
                gate, tube = next(p for p in m["parts"] if p["id"] == "spindle_gate"), next(p for p in m["parts"] if p["id"] == "tube")
                mf, needle = simple.kernel(), dict(tube, id="needle", at=(np.array(tube["at"]) - 500 * np.array(tube["axis"])).tolist(), shape=dict(solids=[dict(type="cylinder", radius=.5, z=[0, 1500])]))
                line = simple.body(*simple.build(needle)).transform(model.frame(needle)[:3])
                closed, opened = (sum((line ^ simple.body(*shapes[p["id"]]).transform((r["places"][f, r["names"].index(p["id"])] @ model.frame(p))[:3])).volume() for p in m["parts"]) for f in (0, 24))
                self.assertGreater(closed, 1), self.assertLess(opened, 1e-6)

    def test_a_name_that_is_nowhere_is_refused(self):
        bad = self.door(4)
        bad["works"][0]["on"] = "floor"
        with self.assertRaisesRegex(ValueError, "not in parts: floor"):
            works.Works(bad, ".")


class Relations(unittest.TestCase):
    """Lists of relations in, moving machines out. The builder knows none of these machines by name."""
    folder = Path(__file__).parent / "fixtures/machine"

    def moved(self, name):
        reading = json.loads((self.folder / f"{name}.json").read_text())
        w = works.Works(reading, ".")
        m = json.loads(json.dumps(w.build(), default=float))
        self.assertEqual(model.faults(m), [])
        r = solve.run(m, 48)
        self.assertEqual(solve.report(m, r)["problems"], [])
        turn = lambda part, f: r["places"][f, r["names"].index(part)]
        return m, r, turn, w.notes

    def test_a_screw_carries_a_plate_that_cannot_turn(self):
        m, r, at, notes = self.moved("press")
        ends = np.array([at("plate", f)[2, 3] for f in range(49)])
        self.assertGreater(np.ptp(ends), 80)
        far = int(np.abs(ends).argmax())
        np.testing.assert_allclose(at("plate", far)[:3, :3], np.eye(3), atol=1e-9)
        self.assertAlmostEqual(at("spindle", far)[2, 3], ends[far], places=6)
        self.assertTrue(any("column" in n for n in notes))

    def test_a_hinge_opens_to_the_viewer_and_takes_all_along(self):
        m, r, at, _ = self.moved("vault_door")
        middle = np.array(next(p for p in m["parts"] if p["id"] == "handle_arms")["at"] + [1])
        self.assertLess(min((at("button", f) @ middle)[1] for f in range(49)), -300)
        self.assertEqual(np.abs(np.array([at("bolts", f) for f in range(49)]) - np.eye(4)).max(), 0)

    def test_a_hinge_drawn_in_one_piece_still_turns(self):
        for side in (1, -1):
            x = lambda u: 500 + side * (u - 500)
            part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
            reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                           parts=[part("ring", "frame", 0, circle=[500, 500, 200], bore=150), part("lid", "plate", 1, circle=[500, 500, 150]),
                                  part("barrel", "bearing", 2, line=[[x(325), 420], [x(325), 580]], width=44)],
                           relations=[dict(part="barrel", how="swings", on="ring", by_hand=True), dict(part="lid", how="fixed", on="barrel")])
            with self.subTest(side=side):
                w = works.Works(reading, ".")
                m, _ = model.settle(model.expand(json.loads(json.dumps(w.build(), default=float))))
                self.assertEqual(model.faults(m), [])
                r = solve.run(m, 48)
                self.assertEqual(solve.report(m, r)["problems"], [])
                self.assertAlmostEqual(np.ptp(np.array(r["values"]["barrel"])[:, 0]), 100, delta=1)
                shapes, lost = check.carve(m, r, {p["id"]: simple.build(p) for p in m["parts"]})
                self.assertLess(max(lost.values()), 6)
                self.assertEqual([row for row in check.overlaps(m, r, shapes, every=4) if not row["good"]], [])

    @staticmethod
    def held(m, r):
        """The parts that lose touch with what carries them."""
        shapes, _ = check.carve(m, r, {p["id"]: simple.build(p) for p in m["parts"]})
        points = np.concatenate([(model.frame(p) @ np.c_[shapes[p["id"]][0], np.ones(len(shapes[p["id"]][0]))].T)[2] for p in m["parts"]])
        return [row["part"] for row in check.contact(m, r, shapes, float(np.ptp(points)), 12) if not row["good"]]

    def test_a_leaf_is_held_by_its_hinge(self):
        m, r, _, _ = self.moved("vault_door")
        self.assertEqual(self.held(m, r), [])
        # The same leaf made smaller, without its arms, hangs free.
        loose = deepcopy(m)
        leaf = next(p for p in loose["parts"] if p["id"] == "leaf")
        leaf["shape"]["solids"], leaf["at"][0] = [dict(type="cylinder", radius=150, z=[0, 50])], leaf["at"][0] + 380
        for p in loose["parts"]:
            p.pop("room", None)
        self.assertIn("leaf", self.held(loose, r))

    def test_hung_and_fixed_parts_reach_what_holds_them(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                       parts=[part("wall", "frame", 0, outline=[[300, 200], [700, 200], [700, 260], [300, 260]]), part("arm", "lever", 1, outline=[[400, 220], [600, 220], [600, 240], [400, 240]]),
                              part("chain", "chain", 2, line=[[590, 252], [590, 400]], width=16, links=8), part("flag", "plate", 1, outline=[[400, 190], [430, 190], [430, 216], [400, 216]])],
                       relations=[dict(part="arm", how="swings", on="wall", at=[500, 230], by_hand=True), dict(part="chain", how="hangs", on="arm", at=[590, 230]), dict(part="flag", how="fixed", on="arm")])
        m = json.loads(json.dumps(works.Works(reading, ".").build(), default=float))
        r = solve.run(m, 24)
        self.assertEqual(self.held(m, r), [])
        for name in ("chain", "flag"):
            bad = deepcopy(m)
            solids = next(p for p in bad["parts"] if p["id"] == name)["shape"]["solids"]
            solids[:] = [s for s in solids if s["type"] == "wire"] if name == "chain" else solids[:1]
            with self.subTest(name=name):
                self.assertIn(name, self.held(bad, r))

    def test_two_chains_share_a_ring_and_carry_an_open_pan(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                       parts=[part("wall", "frame", 0, outline=[[200, 100], [500, 100], [500, 160], [200, 160]]), part("arm", "lever", 1, outline=[[300, 120], [600, 120], [600, 140], [300, 140]]),
                              part("ring", "bearing", 2, circle=[590, 156, 9], bore=6), part("left", "chain", 2, line=[[586, 164], [520, 400]], width=16, links=12),
                              part("right", "chain", 2, line=[[594, 164], [660, 400]], width=16, links=12),
                              part("pan", "housing", 3, line=[[590, 396], [590, 450]], width=180, profile=[[0, 90], [40, 80], [54, 30]], inner_profile=[[0, 85], [36, 74], [48, 25]], assumed=["the wall is a guess"])],
                       relations=[dict(part="arm", how="swings", on="wall", at=[400, 130], by_hand=True), dict(part="ring", how="hangs", on="arm", at=[590, 130]),
                                  dict(part="left", how="fixed", on="ring"), dict(part="right", how="fixed", on="ring"), dict(part="pan", how="fixed", on="left")])
        m = json.loads(json.dumps(works.Works(reading, ".").build(), default=float))
        r = solve.run(m, 24)
        self.assertEqual(self.held(m, r), [])
        pan = next(p for p in m["parts"] if p["id"] == "pan")
        self.assertIn("the wall is a guess", pan["assumed"])
        hollow = simple.body(*simple.build(pan)).volume()
        reading["parts"][5].pop("inner_profile")
        full = simple.body(*simple.build(next(p for p in works.Works(reading, ".").build()["parts"] if p["id"] == "pan"))).volume()
        self.assertLess(hollow, .35 * full)
        reading["parts"][5]["inner_profile"] = [[0, 95], [36, 74]]
        with self.assertRaisesRegex(ValueError, "has to lie inside profile"):
            works.Works(reading, ".").build()

    def test_a_chain_holds_its_pan_by_a_shackle(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        for count in (11, 12):
            reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                           parts=[part("wall", "frame", 0, outline=[[200, 100], [500, 100], [500, 160], [200, 160]]), part("arm", "lever", 1, outline=[[300, 120], [600, 120], [600, 140], [300, 140]]),
                                  part("ring", "bearing", 2, circle=[590, 156, 9], bore=6), part("left", "chain", 2, line=[[586, 164], [512, 386]], width=16, links=count, wire=4),
                                  part("grip", "bearing", 2, circle=[506, 395, 12], bore=8),
                                  part("pan", "housing", 3, line=[[590, 396], [590, 450]], width=180, profile=[[0, 90], [40, 80], [54, 30]], inner_profile=[[0, 85], [36, 74], [48, 25]])],
                           relations=[dict(part="arm", how="swings", on="wall", at=[400, 130], by_hand=True), dict(part="ring", how="hangs", on="arm", at=[590, 130]),
                                      dict(part="left", how="fixed", on="ring"), dict(part="grip", how="fixed", on="left"), dict(part="pan", how="fixed", on="grip")])
            m = json.loads(json.dumps(works.Works(reading, ".").build(), default=float))
            self.assertEqual(self.held(m, solve.run(m, 24)), [])
            body = {p["id"]: simple.body(*simple.build(p)).transform(model.frame(p)[:3]) for p in m["parts"]}
            self.assertFalse((body["grip"] ^ body["pan"]).is_empty())
            links = next(p for p in m["parts"] if p["id"] == "left")["shape"]["solids"]
            self.assertEqual(sum(s["type"] == "wire" for s in links), count)

    def test_a_bent_wire_stands_with_both_ends_on_the_rim(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        t = np.linspace(np.pi, 0, 25)
        bend = lambda u: [[u - 12, 400], *np.c_[u + 12 * np.cos(t), 385 - 12 * np.sin(t)].tolist(), [u + 12, 400]]
        reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                       parts=[part("arm", "frame", 1, outline=[[300, 120], [600, 120], [600, 140], [300, 140]]), part("ring", "bearing", 2, circle=[590, 156, 9], bore=6),
                              part("left", "chain", 2, line=[[586, 164], [520, 373]], width=16, links=12, wire=4), part("right", "chain", 2, line=[[594, 164], [660, 373]], width=16, links=12, wire=4),
                              part("one", "wire", 3, path=bend(520), wire=5, closed=False, ends=["pan", "pan"]), part("two", "wire", 3, path=bend(660), wire=5, closed=False, ends=["pan", "pan"]),
                              part("pan", "housing", 3, line=[[590, 396], [590, 450]], width=180, profile=[[0, 90], [40, 80], [54, 30]], inner_profile=[[0, 80], [36, 74], [48, 25]])],
                       relations=[dict(part="ring", how="hangs", on="arm", at=[590, 130], by_hand=True), dict(part="left", how="fixed", on="ring"), dict(part="right", how="fixed", on="ring"),
                                  dict(part="one", how="fixed", on="left"), dict(part="two", how="fixed", on="right"), dict(part="pan", how="fixed", on="left")])
        m = json.loads(json.dumps(works.Works(reading, ".").build(), default=float))
        body = {p["id"]: simple.body(*simple.build(p)).transform(model.frame(p)[:3]) for p in m["parts"]}
        for name, chain in (("one", "left"), ("two", "right")):
            self.assertEqual(len([c for c in (body[name] ^ body["pan"]).decompose() if c.volume() > 1e-3]), 2)
            self.assertLess((body[name] ^ body[chain]).volume(), .02 * body[name].volume())
        middle = [np.mean(np.reshape(body[n].bounding_box(), (2, 3)), 0)[1] for n in ("one", "two")]
        self.assertLess(middle[0] * middle[1], 0)
        reading["parts"][4]["ends"] = ["pan", "lid"]
        with self.assertRaisesRegex(ValueError, "ends names lid"):
            works.Works(reading, ".")

    def test_outlines_become_lines_and_arcs(self):
        t = np.linspace(-np.pi / 2, np.pi / 2, 30)
        bar = np.r_[np.c_[np.linspace(0, 300, 80), np.full(80, -20)], np.c_[300 + 20 * np.cos(t), 20 * np.sin(t)],
                    np.c_[np.linspace(300, 0, 80), np.full(80, 20)], np.c_[-20 * np.cos(t), -20 * np.sin(t)]]
        fitted = outline.fit(np.round(bar + np.random.default_rng(1).normal(0, .5, bar.shape)), 2.5)
        middle = fitted[(fitted[:, 0] > 30) & (fitted[:, 0] < 270)]
        self.assertLess(len(middle), 4)
        np.testing.assert_allclose([fitted.min(0), fitted.max(0)], [[-20, -20], [320, 20]], atol=1.5)
        # Steps of a real shape stay, waves of the reading go.
        rows = [[0, 40], [50, 41.5], [100, 39], [100, 60], [140, 60.8], [180, 60]]
        kept = outline.fit(rows, outline.profile_error(rows), closed=False)
        self.assertEqual(len(kept), 4)

    def test_a_leaf_with_arms_sits_in_its_ring(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        t = np.linspace(-np.pi, np.pi, 73)
        disc = np.c_[500 + 148 * np.cos(t), 500 + 148 * np.sin(t)].tolist()
        # Two arms cross the ring to the sleeves of the hinge.
        arms = [q for q in disc if not (q[0] < 400 and abs(q[1] - 500) < 60)]
        gap = next(i for i, q in enumerate(arms) if q[0] < 420 and q[1] > 500)
        rows = [[320, 555], [320, 530], [370, 530], [370, 470], [320, 470], [320, 445]]
        near = int(np.argmin([np.hypot(q[0] - 365, q[1] - 445) for q in arms]))
        outline = [[365, 445], *arms[near + 1:], *arms[:gap], [365, 555], *rows]
        ring = simple.kernel().CrossSection([np.array(outline, float)], simple.kernel().FillRule.Positive)
        outline = max(ring.to_polygons(), key=len).tolist() if not ring.is_empty() else outline[::-1]
        # Once the ring is whole, once its drawn outline stops where the arms cross it.
        big = np.c_[500 + 200 * np.cos(t), 500 + 200 * np.sin(t)]
        small = np.c_[500 + 150 * np.cos(t), 500 + 150 * np.sin(t)]
        keep = lambda ring: ring[~((ring[:, 0] < 500) & (abs(ring[:, 1] - 500) < 60))]
        turned = lambda ring: ring[np.argsort(np.arctan2(ring[:, 1] - 500, ring[:, 0] - 500))]
        for more in ({}, dict(outline=[*turned(keep(big)).tolist(), *turned(keep(small))[::-1].tolist()])):
            reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                           parts=[part("ring", "frame", 0, circle=[500, 500, 200], bore=150, side=[0, 40], **more), part("lid", "plate", 1, outline=outline, side=[0, 40]),
                                  part("barrel", "bearing", 1, line=[[318, 410], [318, 590]], width=40, seams=[.18, .36, .64, .82])],
                           relations=[dict(part="barrel", how="swings", on="ring", by_hand=True), dict(part="lid", how="fixed", on="barrel")])
            m = json.loads(json.dumps(works.Works(reading, ".").build(), default=float))
            r = solve.run(m, 48)
            front = {p["id"]: simple.body(*simple.build(p)).transform(model.frame(p)[:3]).bounding_box()[1] for p in m["parts"]}
            self.assertAlmostEqual(front["lid"], front["ring"], delta=.3)
            self.assertEqual(self.held(m, r), [])
            shapes, _ = check.carve(m, r, {p["id"]: simple.build(p) for p in m["parts"]})
            self.assertEqual([row for row in check.overlaps(m, r, shapes, every=4) if not row["good"]], [])

    def test_what_stands_on_a_base_keeps_its_measured_depth(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=100, px=100), pictures=dict(front=dict(file="none.png", view="front")),
                       parts=[part("base", "housing", 0, box=[0, 200, 300, 230], side=[-150, 150]), part("foot", "housing", 1, box=[60, 170, 240, 199], side=[-70, 10]),
                              part("left", "shaft", 1, line=[[90, 60], [90, 169]], width=20), part("right", "shaft", 1, line=[[210, 60], [210, 169]], width=20),
                              part("top", "housing", 1, box=[60, 30, 240, 57], side=[-60, 20]), part("wheel", "wheel", 2, circle=[150, 43, 12])],
                       relations=[dict(part="foot", how="fixed", on="base"), dict(part="left", how="fixed", on="foot"), dict(part="right", how="fixed", on="foot"),
                                  dict(part="top", how="fixed", on="left"), dict(part="wheel", how="turns", on="top", by_hand=True)])
        m = json.loads(json.dumps(works.Works(reading, ".").build(), default=float))
        boxes = {p["id"]: np.array(simple.body(*simple.build(p)).transform(model.frame(p)[:3]).bounding_box()).reshape(2, 3) for p in m["parts"]}
        for name in ("foot", "left", "right", "top"):
            self.assertAlmostEqual(boxes[name].mean(0)[1] - boxes["base"].mean(0)[1], -25, delta=.1)
        # The necks that close the gap under the top stay below it, within the columns.
        self.assertGreater(boxes["top"][0, 0], 59.5 - 150 + boxes["base"].mean(0)[0]), self.assertLess(boxes["top"][1, 0], 240.5 - 150 + boxes["base"].mean(0)[0])
        self.assertLess(boxes["top"][0, 2], boxes["left"][1, 2])

    def test_a_pivot_beside_its_carrier_gets_a_bracket(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                       parts=[part("post", "shaft", 0, line=[[500, 340], [500, 700]], width=40), part("beam", "rod", 1, line=[[300, 300], [700, 300]], width=24)],
                       relations=[dict(part="beam", how="swings", on="post", at=[500, 300], by_hand=True)])
        w = works.Works(reading, ".")
        m = json.loads(json.dumps(w.build(), default=float))
        r = solve.run(m, 48)
        self.assertEqual(self.held(m, r), [])
        self.assertAlmostEqual(np.ptp(np.array(r["values"]["beam"])[:, 0]), 40, delta=1)

    def test_round_parts_that_turn_together_share_one_axis(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=300, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                       parts=[part("block", "housing", 0, box=[400, 400, 600, 480]), part("screw", "screw", 1, line=[[500, 250], [500, 650]], width=40, turns=20),
                              part("bar", "handle", 2, outline=[[400, 240], [600, 240], [600, 260], [400, 260]]), part("collar", "flange", 1, line=[[506, 262], [506, 300]], width=60)],
                       relations=[dict(part="screw", how="screws", on="block", by_hand=True), dict(part="bar", how="fixed", on="screw"), dict(part="collar", how="fixed", on="screw")])
        w = works.Works(reading, ".")
        m = json.loads(json.dumps(w.build(), default=float))
        solids = {p["id"]: simple.body(*simple.build(p)).transform(model.frame(p)[:3]) for p in m["parts"]}
        low, high = np.array(solids["collar"].bounding_box()).reshape(2, 3)
        axis = next(j for j in m["joints"] if j["part"] == "screw")["at"]
        np.testing.assert_allclose((low + high)[:2] / 2, axis[:2], atol=.01)
        self.assertFalse((solids["bar"] ^ solids["screw"]).is_empty())

    def test_recesses_in_the_upper_face(self):
        def volume(**more):
            reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=100, px=100), pictures=dict(front=dict(file="none.png", view="front")),
                           parts=[dict(id="block", kind="plate", color="#777777", layer=0, outline=[[0, 0], [200, 0], [200, 100], [0, 100]], side=[0, 60], **more),
                                  dict(id="knob", kind="wheel", color="#777777", layer=1, circle=[100, 50, 10])],
                           relations=[dict(part="knob", how="turns", on="block", by_hand=True)])
            w = works.Works(reading, ".")
            m = json.loads(json.dumps(w.build(), default=float))
            p = next(p for p in m["parts"] if p["id"] == "block")
            return simple.body(*simple.build(p)).transform(model.frame(p)[:3]), w.parts["block"]["why"]
        hole = [[20, -10], [60, -10], [60, 0], [20, 0]]
        whole, _ = volume()
        cut, why = volume(top_openings=[dict(outline=hole, down=30)])
        self.assertAlmostEqual(whole.volume() - cut.volume(), 40 * 10 * 30, delta=60)
        self.assertIsNone(why)
        low, high = np.array((whole - cut).bounding_box()).reshape(2, 3)
        # Positive depth lies away from the viewer, so this slot stands on the near side.
        middle = np.mean(np.array(whole.bounding_box()).reshape(2, 3), axis=0)
        self.assertLess(np.abs(low[1] - middle[1] + 10), .1)
        cut, why = volume(top_openings=[dict(outline=hole)])
        self.assertAlmostEqual(whole.volume() - cut.volume(), 40 * 10 * 10, delta=60)
        self.assertIn("no picture shows", why)

    def test_a_hinge_is_cut_at_its_measured_seams(self):
        part = lambda name, kind, layer, **shape: dict(id=name, kind=kind, color="#777777", layer=layer, **shape)
        for line in ([[325, 420], [325, 580]], [[325, 580], [325, 420]]):
            reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="height", mm=400, px=400), pictures=dict(front=dict(file="none.png", view="front")),
                           parts=[part("ring", "frame", 0, circle=[500, 500, 200], bore=150), part("lid", "plate", 1, circle=[500, 500, 150]),
                                  part("barrel", "bearing", 2, line=line, width=44, seams=[.1, .4])],
                           relations=[dict(part="barrel", how="swings", on="ring", by_hand=True), dict(part="lid", how="fixed", on="barrel")])
            w = works.Works(reading, ".")
            m = json.loads(json.dumps(w.build(), default=float))
            low, high = np.array(simple.body(*simple.build(next(p for p in m["parts"] if p["id"] == "barrel"))).transform(model.frame(next(p for p in m["parts"] if p["id"] == "barrel"))[:3]).bounding_box()).reshape(2, 3)
            # Only the piece between the seams swings: 48 long, less the air at both ends.
            self.assertAlmostEqual(high[2] - low[2], 48, delta=3)
        reading["parts"][2]["seams"] = [.4, .1]
        with self.assertRaisesRegex(ValueError, "fractions between 0 and 1"):
            works.Works(reading, ".").build()

    def test_what_hangs_stays_upright(self):
        m, r, at, _ = self.moved("scale")
        low, high = min(range(49), key=lambda f: at("left_pan", f)[2, 3]), max(range(49), key=lambda f: at("left_pan", f)[2, 3])
        for f in (low, high):
            np.testing.assert_allclose(at("left_pan", f)[:3, :3], np.eye(3), atol=1e-9)
        self.assertGreater(at("left_pan", high)[2, 3], 20), self.assertLess(at("right_pan", high)[2, 3], -20)
        self.assertGreater(abs(at("pointer", high)[0, 2]), .2)

    def test_two_linked_levers_close_their_loop(self):
        bar = lambda name, layer, a, b: dict(id=name, kind="lever", color="#777777", layer=layer,
                                             outline=[[a[0] - 8, a[1] - 8], [b[0] + 8, b[1] - 8], [b[0] + 8, b[1] + 8], [a[0] - 8, a[1] + 8]])
        post = lambda name, layer, u: dict(id=name, kind="lever", color="#777777", layer=layer, outline=[[u - 8, 192], [u + 8, 192], [u + 8, 308], [u - 8, 308]])
        reading = dict(format="artpipe.reading/2", name="t", scale=dict(what="width", mm=300, px=300), pictures=dict(front=dict(file="none.png", view="front")),
                       parts=[bar("floor", 0, (100, 300), (400, 300)), post("crank", 1, 150), post("rocker", 1, 350), bar("link", 2, (150, 200), (350, 200))],
                       relations=[dict(part="crank", how="swings", on="floor", at=[150, 300], by_hand=True), dict(part="rocker", how="swings", on="floor", at=[350, 300]),
                                  dict(part="link", how="turns", on="crank", at=[150, 200]), dict(part="link", how="turns", on="rocker", at=[350, 200])])
        m = json.loads(json.dumps(works.Works(reading, ".").build(), default=float))
        r = solve.run(m, 48)
        self.assertEqual(solve.report(m, r)["problems"], [])
        q = np.array(r["values"]["rocker"])[:, 0]
        np.testing.assert_allclose(q, np.array(r["values"]["crank"])[:, 0], atol=1e-4)
        self.assertGreater(np.ptp(q), 20)

    def test_a_bad_list_is_answered_in_plain_words(self):
        good = json.loads((self.folder / "scale.json").read_text())
        for change, words in ((lambda q: q.append(dict(part="beam", how="fixed", on="dial")), "contradict each other"),
                              (lambda q: q[0].pop("by_hand"), "no part is moved by hand"),
                              (lambda q: q.__setitem__(1, dict(part="dial", how="turns", on="column")), "nothing moves it"),
                              (lambda q: q.pop(1), "nothing says what carries them"),
                              (lambda q: q[2].update(on="floor"), "floor is not in parts"),
                              (lambda q: q.append(dict(part="column", how="fixed", on="pointer")), "in a circle")):
            with self.subTest(words=words):
                bad = json.loads(json.dumps(good))
                change(bad["relations"])
                with self.assertRaisesRegex(ValueError, words):
                    works.Works(bad, ".").build()


class Cameras(unittest.TestCase):
    def test_the_camera_of_a_picture_is_found_again(self):
        size, true = [1200, 900], np.array([-35, 20, 0, np.log(900.), np.log(2.), 5, -3, 40])
        rounds = []
        for at, axis, radius in (((0, 0, 100), UP, 60), ((-80, 0, 0), [1, 0, 0], 50), ((80, 0, 0), [1, 0, 0], 50)):
            own, t = model.frame(dict(at=at, axis=axis)), np.linspace(0, 2 * np.pi, 120, endpoint=False)
            ring = own[:3, 3] + radius * (np.cos(t)[:, None] * own[:3, 0] + np.sin(t)[:, None] * own[:3, 1])
            q = view.project(true, ring, size)
            rounds.append(dict(at=list(at), axis=axis, radius=radius, box=[*q.min(0), *q.max(0)]))
        _, left = view.fit(dict(rounds=rounds), size)
        self.assertLess(left.max(), .5)

    def test_outline_distance(self):
        a = np.zeros((200, 200), bool)
        a[50:150, 50:150] = True
        self.assertEqual(view.outline(a, a)["max_percent"], 0)
        self.assertAlmostEqual(view.outline(a, np.roll(a, 5, 1))["max_percent"], 5)


if __name__ == "__main__":
    unittest.main()
