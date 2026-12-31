"""greybody: only grown figures, a suit that shows nothing, a block without a trunk, and small faults that do not stop."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import bodysuit  # noqa: E402
import peel_body  # noqa: E402
from capabilities.greybody import plan, run as greybody, shape  # noqa: E402

PERSON = {"id": "guide 1", "words": "A grown man, a guide.", "age": 40, "seed": 7}
NAMES = ["pelvis", "head", "neck_01", *(f"{n}_{s}" for n in ("upperarm", "lowerarm", "hand", "thigh", "calf", "foot") for s in "lr")]
PLACES = np.array([[0, 1, 0], [0, 1.6, 0], [0, 1.4, 0], *([x * s, y, 0] for x, y in ((.2, 1.35), (.35, 1.1), (.45, .9), (.1, .9), (.1, .5), (.1, .05)) for s in (1, -1))], float)
SHEET = {"distance_m": 5., "height_m": .9, "picture_size": [200, 300],
         "views": {str(int(a)): {"focal_pixels": 700., "axis_column": 100., "tilt_down_degrees": 0, "turn": int(a)} for a in plan.ANGLES}}


def tube(a, b, wide, count=9, around=12):
    t = np.arange(around) * 2 * np.pi / around
    p = np.concatenate([np.c_[wide * np.cos(t), 0 * t, wide * np.sin(t)] + c for c in np.linspace(a, b, count)])
    q = [[i * around + j, i * around + (j + 1) % around, (i + 1) * around + (j + 1) % around, (i + 1) * around + j] for i in range(count - 1) for j in range(around)]
    return p, np.array(q)


def person():
    """a figure of tubes: trunk, head, arms, thighs, lower legs"""
    parts = [("pelvis", (0, .85, 0), (0, 1.4, 0), .15), ("head", (0, 1.37, 0), (0, 1.7, 0), .09)]
    for s, x in (("l", 1), ("r", -1)):
        parts += [(f"upperarm_{s}", (.13 * x, 1.35, 0), (.4 * x, 1, 0), .04), (f"thigh_{s}", (.1 * x, .9, 0), (.1 * x, .52, 0), .07), (f"calf_{s}", (.1 * x, .55, 0), (.1 * x, 0, 0), .05)]
    points, faces, weights = [], [], []
    for name, a, b, wide in parts:
        p, q = tube(np.array(a), np.array(b), wide)
        faces.append(q + sum(map(len, points)))
        points.append(p)
        weights.append(np.repeat(np.eye(len(NAMES))[[NAMES.index(name)]], len(p), 0))
    return np.concatenate(points), np.concatenate(faces), np.concatenate(weights)


class Asked(unittest.TestCase):
    def test_the_fit_of_the_body_is_taken_over_as_it_answers(self):
        """figure.fit once answered with a third value and every own body stopped there."""
        from capabilities.basemesh import figure, view
        with mock.patch("capabilities.basemesh.common.common", lambda: SimpleNamespace(quads=None)), mock.patch.object(view, "Camera"), \
                mock.patch.object(figure, "fit", return_value=("points", "joints", {})), mock.patch.object(view, "placed", return_value=("moved", {}, [])):
            self.assertEqual(shape.fitted({}, {0: None, 90: None}, {}, "a man", 40), ("points", "joints", "moved", {}))

    def test_grown_figures_with_words_and_a_known_trunk_only(self):
        self.assertEqual(plan.figure(PERSON, Path("s"), Path("w"))["who"], "A grown man, a guide")
        for bad in ({"age": 17}, {"age": None}, {"words": " "}, {"trunk": "none"}):
            with self.assertRaisesRegex(ValueError, "character.json"):
                plan.figure({**PERSON, **bad}, Path("s"), Path("w"))
        for work in ("/tmp/x", "output/../x", "models/x"):
            with self.assertRaises(ValueError):
                plan.validate({"work": work})


class Suit(unittest.TestCase):
    def test_marks_in_the_cloth_are_gone_and_the_face_stays(self):
        pic, figure, skin = np.full((300, 200, 3), 200.), np.zeros((300, 200), bool), np.zeros((300, 200), bool)
        figure[20:280, 60:140], skin[20:60, 80:120] = True, True
        pic[figure], pic[skin] = 120, (210, 170, 150)
        clean = bodysuit.plain(pic, figure, skin)[0]
        pic[120:126, 80:86] = 20                                     # a mark in the cloth
        out, mask = bodysuit.plain(pic, figure, skin)
        np.testing.assert_allclose(out[90:270], clean[90:270])
        np.testing.assert_allclose(out[30:50, 90:110], pic[30:50, 90:110], atol=1)
        self.assertGreater((mask & figure).sum() / figure.sum(), .98)


    def test_hair_and_clothes_of_the_description_are_not_drawn_again(self):
        for said, who in (("A grown man, a hunter with long white hair", "A grown man"), ("a tall woman in a red coat", "a tall woman"), ("an old man of 70 with a beard", "an old man of 70")):
            self.assertEqual(bodysuit.person(said), who)
        self.assertNotIn("white hair", bodysuit.words({"who": "A grown man with long white hair"}, "180"))

    def test_only_the_body_itself_counts(self):
        figure = np.zeros((200, 100), bool)
        figure[10:190, 30:70], figure[60:62, 70:95], figure[50:75, 85:95] = True, True, True      # a strand and what hangs on it
        self.assertFalse(bodysuit.trunk_only(figure)[:, 76:].any())
        self.assertTrue(bodysuit.trunk_only(figure)[12:188, 32:68].all())


class Shape(unittest.TestCase):
    def test_the_block_replaces_the_whole_trunk_and_is_closed(self):
        points, faces, weights = person()
        tris = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        p, t, w, first = shape.block(points, tris, weights, NAMES, PLACES)
        own = weights[:, [i for i, n in enumerate(NAMES) if n.startswith(("pelvis", "thigh"))]].sum(1) > .5
        self.assertFalse({tuple(v) for v in p[:first].round(5)} & {tuple(v) for v in points[own].round(5)})
        inside = p[:first][w[:first].argmax(1) == NAMES.index("pelvis")]
        self.assertTrue((np.abs(inside[:, 0]) < np.abs(p[first:, 0]).max()).all())
        column = t[t.min(1) >= first]
        edge = np.sort(np.concatenate([column[:, [0, 1]], column[:, [1, 2]], column[:, [2, 0]]]), 1)
        self.assertEqual(set(np.unique(edge, axis=0, return_counts=True)[1]), {2})
        np.testing.assert_allclose(w.sum(1), 1)
        body, head = (p[first:][w[first:].argmax(1) == NAMES.index(n)] for n in ("pelvis", "head"))
        self.assertGreater(body[:, 1].max(), 1.35)
        self.assertGreater(head[:, 1].max(), 1.65)
        self.assertLess(p[first:, 1].min(), .55)

    def test_what_stands_out_of_the_clothes_is_named(self):
        points, faces, _ = person()
        from capabilities.basemesh.view import Camera
        mine = {int(a): shape.shown(points, faces, Camera(SHEET, int(a))) for a in plan.ANGLES}
        rows = shape.judge(points, faces, SHEET, mine, mine)
        self.assertEqual(shape.open_points(rows), [])
        tight = {**mine, 0: mine[0].copy()}
        tight[0][:, 110:] = False
        self.assertIn("out of the clothes", shape.open_points(shape.judge(points, faces, SHEET, mine, tight))[0])


    def test_feet_fill_the_shoes_and_a_hem_on_the_ground_says_nothing(self):
        from capabilities.basemesh.view import Camera
        points, faces, weights = person()

        def standing(long_):
            p, q, w = [points], [faces], [weights]
            for side, x in (("l", .1), ("r", -.1)):                  # from the heel behind the ankle to the toes
                foot, sides = tube(np.array([x, .03, -.05]), np.array([x, .03, long_ - .05]), .03)
                foot = np.c_[x + foot[:, 0] - x, foot[:, 1], foot[:, 2]]
                q.append(sides + sum(map(len, p)))
                p.append(foot)
                w.append(np.repeat(np.eye(len(NAMES))[[NAMES.index(f"foot_{side}")]], len(foot), 0))
            return np.concatenate(p), np.concatenate(q), np.concatenate(w)
        own, quads, weigh = standing(.26)
        seen = lambda p: {y: shape.shown(p, quads, Camera(SHEET, y)) for y in (90, 270)}
        shoes = seen(standing(.39)[0])
        grown, places, size = shape.footed(own, PLACES, weigh, NAMES, quads, SHEET, shoes)
        self.assertAlmostEqual(shape.sole(seen(grown)[90]) / shape.sole(shoes[90]), shape.SHOE, delta=.06)
        self.assertGreater(size, 1.2)
        np.testing.assert_array_equal(grown[:len(points)], points)   # legs and trunk stay
        np.testing.assert_array_equal(grown[:, 1], own[:, 1])         # and so does the ground
        np.testing.assert_array_equal(places, PLACES)
        uneven = {**shoes, 270: seen(standing(.45)[0])[270]}         # one side shows the other foot as well: the shorter one counts
        self.assertAlmostEqual(shape.footed(own, PLACES, weigh, NAMES, quads, SHEET, uneven)[2], size)
        robe = {y: m.copy() for y, m in shoes.items()}
        for m in robe.values():
            m[-60:, 20:180] = True
        same, _, size = shape.footed(own, PLACES, weigh, NAMES, quads, SHEET, robe)
        self.assertEqual(size, 1.)
        np.testing.assert_array_equal(same, own)

    def test_a_side_left_out_leaves_the_second_fit_with_its_marks_too(self):
        from capabilities.basemesh import figure, view
        asked, masks = [], {y: np.ones((4, 4), bool) for y in (0, 90, 180, 270)}

        def fit(common, cameras, masks, found, *_):
            asked.append((sorted(cameras), sorted(masks), sorted(found)))
            return np.zeros((1, 3)), np.zeros((1, 3)), {}
        with mock.patch("capabilities.basemesh.common.common", lambda: SimpleNamespace(quads=None)), mock.patch.object(figure, "fit", fit), \
                mock.patch.object(view, "Camera", lambda sheet, y: y), \
                mock.patch.object(view, "placed", lambda sheet, points, quads, masks: (sheet, {270: "still in a coat"}, [270] if 270 in masks else [])):
            left = shape.fitted({}, masks, {y: {} for y in masks}, "a man", 60)[3]
        self.assertEqual(asked, [([0, 90, 180, 270],) * 3, ([0, 90, 180],) * 3])
        self.assertEqual(left, {270: "still in a coat"})

    def test_a_side_drawn_elsewhere_moves_its_camera(self):
        points, faces, _ = person()
        from capabilities.basemesh.view import Camera, overlap
        other = json.loads(json.dumps(SHEET))
        other["views"]["90"].update(focal_pixels=640., axis_column=130., middle_row=160.)
        there = shape.shown(points, faces, Camera(other, 90))
        self.assertGreater(overlap(shape.shown(points, faces, Camera(shape.stood(SHEET, 90, points, faces, there), 90)), there), .95)


class Depth(unittest.TestCase):
    """a flat drawn side gets the depth of the clothes; belt, hair, hand and a wide skirt do not count"""
    LEVELS = [1.4, .9, .5]

    def setUp(self):
        from capabilities.basemesh.view import Camera
        self.camera = Camera(SHEET, 90)                              # looks to the left, 140 pixels to the metre
        self.clothes, self.flat = np.zeros((300, 200), bool), np.zeros((300, 200), bool)
        self.clothes[20:276, 75:126], self.flat[22:274, 90:106] = True, True
        self.signs = [np.zeros((300, 200), bool) for _ in range(3)]
        self.row = lambda high: int(np.argmin([abs(self.camera.height_at(y) - high) for y in range(300)]))

    def ends(self, high, wide=9.):
        got = np.flatnonzero(shape.deep(self.flat, self.clothes, self.signs, self.camera, self.LEVELS, lambda h: wide)[self.row(high)])
        return got[0], got[-1]

    def test_under_a_tunic_and_under_trousers(self):
        self.signs[1][self.row(.9):] = True
        np.testing.assert_allclose(self.ends(1.15), (75 + .03 * 140, 125 - .03 * 140), atol=1)
        np.testing.assert_allclose(self.ends(.7), (75 + .02 * 140, 125 - .02 * 140), atol=1)
        self.assertEqual(self.ends(.3), (90, 105))                   # below the knee as drawn

    def test_loose_things_and_a_skirt_do_not_count(self):
        plain, belt = self.ends(1.1), self.row(1.1)
        self.clothes[belt - 6:belt + 6, 60:75] = self.signs[0][belt - 6:belt + 6, 60:76] = True
        np.testing.assert_allclose(self.ends(1.1), plain, atol=1)
        self.assertLessEqual(np.ptp(self.ends(1.1, .2)), .2 * 140 + 2)

    def test_a_long_coat_tells_nothing_of_the_thighs(self):
        np.testing.assert_allclose(self.ends(.65), (90, 105), atol=1)
        np.testing.assert_allclose(self.ends(1.15), (75 + .03 * 140, 125 - .03 * 140), atol=1)

    def test_tight_cloth_stays_as_drawn(self):
        self.signs[2][:] = True
        self.assertEqual(self.ends(1.1), (90, 105))

    def test_the_fitted_body_gets_the_depth_and_head_arms_and_feet_stay(self):
        points, _, weights = person()
        high = np.linspace(.5, 1.4, 50)
        sides = [(high, np.c_[0 * high + .21 + off, 0 * high - .21 + off], [], []) for off in (.05, -.3)]      # each picture has a middle of its own
        out, joints, _ = shape.deepened(points, PLACES, weights, NAMES, sides, self.LEVELS)
        self.assertAlmostEqual(np.ptp(out[(weights[:, 0] == 1) & (np.abs(points[:, 1] - 1.1) < .05), 2]), .42, delta=.02)
        moved = np.abs(out - points).max(1) > 1e-6
        self.assertFalse(moved[weights[:, [i for i, n in enumerate(NAMES) if n.startswith(("head", "upperarm"))]].sum(1) == 1].any())
        self.assertFalse(moved[points[:, 1] < .5].any())
        self.assertEqual(np.abs(out - points)[:, :2].max(), 0)
        seen = [(*s[:2], [.2, .1], np.array([[.12, -.06]] * 2) + off) for s, off in zip(sides, (.05, -.3))]     # the head stands 3 cm before the trunk
        out, joints, _ = shape.deepened(points, PLACES, weights, NAMES, seen, self.LEVELS)
        np.testing.assert_allclose((out - points)[weights[:, NAMES.index("head")] == 1, 2], .03, atol=.002)
        self.assertAlmostEqual(joints[NAMES.index("head"), 2], .03, delta=.002)

    def test_a_side_in_a_stride_says_nothing_of_the_thighs(self):
        points, _, weights = person()
        high = np.linspace(.5, 1.4, 50)
        calm = np.c_[0 * high + .1, 0 * high - .1]
        walks = np.where((high < .9)[:, None], np.nan, calm)
        one = shape.deepened(points, PLACES, weights, NAMES, [(high, calm, [], [])], self.LEVELS)[0]
        both = shape.deepened(points, PLACES, weights, NAMES, [(high, calm, [], []), (high, walks, [], [])], self.LEVELS)[0]
        np.testing.assert_allclose(both, one, atol=.004)
        alone = shape.deepened(points, PLACES, weights, NAMES, [(high, walks, [], [])], self.LEVELS)[0]
        self.assertTrue(np.isfinite(alone).all())
        low = np.abs(points[:, 1] - .65) < .05
        np.testing.assert_allclose(alone[low], points[low], atol=.004)

    def test_only_a_straight_side_goes_into_the_fit(self):
        drawn = {a: self.flat for a in (0, 90, 270)}
        marks = {k: (100, self.row(h)) for pair, h in (((11, 12), 1.4), ((23, 24), .9), ((25, 26), .5)) for k in pair}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(greybody.six_steps, "stride", side_effect=lambda m: bool(m[0, 0])):
            (Path(d) / "body").mkdir()
            for a in ("090", "270"):
                Image.new("RGB", SHEET["picture_size"]).save(Path(d) / f"body/clothes_{a}.png")
            walks = self.clothes.copy()
            walks[0, 0] = True
            out, _, _, sides, _ = greybody.deeper(SHEET, drawn, {0: self.clothes, 90: self.clothes, 270: walks}, marks, Path(d))
            self.assertEqual(sorted(out), [0, 90])
            self.assertEqual(sorted(bool(np.isnan(s[1]).any()) for s in sides), [False, True])
            out = greybody.deeper(SHEET, drawn, {0: self.clothes, 90: walks, 270: walks}, marks, Path(d))[0]
            self.assertEqual(sorted(out), [0, 90, 270])              # without any straight side they are all there is

    def test_a_side_left_out_says_nothing_of_the_legs(self):
        points, _, weights = person()
        high = np.linspace(.5, 1.4, 90)
        thigh = (np.abs(points[:, 1] - .68) < .06) & (weights[:, [i for i, n in enumerate(NAMES) if n.startswith("thigh")]].sum(1) == 1)
        deep = lambda leg: np.where(high < .82, leg, .15)
        sides = [(high, np.c_[deep(d), -deep(d)], [], []) for d in (.1, .4)]
        size = lambda left: np.ptp(shape.deepened(points, PLACES, weights, NAMES, shape.above_legs(sides, [90, 270], left, self.LEVELS), self.LEVELS)[0]
                                   [thigh, 2])
        alone = np.ptp(shape.deepened(points, PLACES, weights, NAMES, sides[:1], self.LEVELS)[0][thigh, 2])
        self.assertAlmostEqual(size({270: "coat"}), alone, delta=.01)
        self.assertGreater(size({}), alone + .02)
        self.assertEqual(len(shape.above_legs(sides, [90, 270], {90: "", 270: ""}, self.LEVELS)[1][0]), 90)     # no better side: both count

    def test_the_gap_is_told_in_millimetres(self):
        points, faces, _ = person()
        mine = shape.shown(points, faces, self.camera)
        from scipy import ndimage as nd
        for wide, bad in ((4, False), (12, True)):
            rows, notes = shape.gaps(points, faces, SHEET, {90: nd.binary_dilation(mine, np.ones((1, 2 * wide + 1)))}, {90: self.signs}, self.LEVELS)
            self.assertAlmostEqual(rows["090"]["belly"][0], wide / 140 * 1000, delta=4)
            self.assertEqual(any("belly in front" in n for n in notes), bad)


class Whole(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.root)
        for d in ("sheet", "out"):
            (self.root / d).mkdir()
        self.points, self.faces, self.weights = person()
        for a in plan.ANGLES:
            pic = peel_body.draw(self.points, self.faces, peel_body.look(SHEET, a), SHEET["picture_size"])
            Image.fromarray(pic).save(self.root / f"sheet/cut_{a}.png")
            Image.fromarray(pic).convert("RGB").save(self.root / f"sheet/view_{a}.png")
        (self.root / "sheet/camera.json").write_text(json.dumps(SHEET))
        self.lost, self.found = set(), {0: {"face": [], "body": []}}

    def suits(self, command, **_):
        told = json.loads(Path(command[3]).read_text())
        out = Path(told["work"]) / "body"
        out.mkdir(parents=True)
        for a in set(plan.ANGLES) - self.lost:
            for name in ("suit", "whole"):
                Image.open(self.root / f"sheet/cut_{a}.png").save(out / f"{name}_{a}.png")
        return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True, "open": [f"{a}: lost" for a in sorted(self.lost)]}), stderr="")

    def go(self, **more):
        (self.root / "character.json").write_text(json.dumps({**PERSON, **more}))
        common = SimpleNamespace(quads=self.faces, weights=self.weights, base=SimpleNamespace(joint_names=NAMES), mean=np.eye(len(self.points)),
                                 tris=np.concatenate([self.faces[:, [0, 1, 2]], self.faces[:, [0, 2, 3]]]))
        with mock.patch.object(greybody.subprocess, "run", self.suits) as _, mock.patch.object(greybody, "code_root", self.root), \
                mock.patch.object(greybody, "finder", lambda _: lambda pictures: self.found), \
                mock.patch.object(shape, "fitted", lambda sheet, *_: (self.points, PLACES, sheet, {})), \
                mock.patch("capabilities.basemesh.common.common", lambda: common):
            greybody.run({"character": "character.json", "sheet": "sheet", "work": "output/w"}, self.root / "out", lambda p: self.root / p, None)
        return json.loads((self.root / "out/greybody.json").read_text())

    def test_the_body_loads_without_pickle_and_a_lost_side_is_only_named(self):
        self.lost = {"270"}
        said = self.go()
        self.assertEqual(said["open"], ["270: lost"])
        d = np.load(self.root / "out/body.npz")
        self.assertEqual((len(d["points"]), list(d["joints"])), (len(self.points), NAMES))
        self.assertTrue(all((self.root / "out" / n).is_file() for n in ("body_270.png", "trunk_000.png", "arm_090.png", "sheet.png", "camera.json")))

    def test_stops_with_a_reason(self):
        self.lost = {"090", "270"}
        with self.assertRaisesRegex(RuntimeError, "No side"):
            self.go()

    def test_no_face_asks_for_the_block(self):
        self.found = {0: {}}
        with self.assertRaisesRegex(RuntimeError, "trunk to block"):
            self.go()

    def test_a_block_figure_is_never_drawn_plain(self):
        self.suits = mock.Mock(side_effect=AssertionError("drawn"))
        self.assertEqual(self.go(trunk="block")["trunk"], "block")
        self.assertIn("block_from", np.load(self.root / "out/body.npz").files)

    def test_missing_pictures_are_named(self):
        (self.root / "sheet/cut_180.png").unlink()
        with self.assertRaisesRegex(ValueError, "cut_180.png"):
            self.go()


if __name__ == "__main__":
    unittest.main()
