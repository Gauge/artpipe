"""A made-up figure with a known face: the fit has to find it again from what a perfect finder would read."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.basemesh import colour, depth, face, figure, finer, grown, marks, parts, plan, run, shade, view  # noqa: E402
from capabilities.basemesh.common import POINTS, common  # noqa: E402
from capabilities.charbase import base, dummy, outline, raster  # noqa: E402
from capabilities.retexture.raster import fill  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
import body_archive  # noqa: E402
import glb_maps  # noqa: E402

SHEET = {"distance_m": 5., "height_m": .9, "picture_size": [416, 608], "views": {
    str(y): {"focal_pixels": 1400., "axis_column": 208., "tilt_down_degrees": 0, "turn": y} for y in range(0, 360, 45)}}
LOOK = (.5, (90, 60, 30))
long = unittest.skipUnless(body_archive.STEPS, body_archive.LONG)


class Inputs(unittest.TestCase):
    def test_the_board_has_no_empty_fields(self):
        from capabilities.basemesh.run import GREY, board
        field = lambda v: np.full((4, 3, 3), v, np.uint8)
        got = board([(field(1), field(2), field(3)), (None, field(4), field(5)), (field(6), field(7), field(8)), (None, field(9), field(10))])
        self.assertEqual(got[::4, ::3, 0].tolist(), [[1, 6], [2, 7], [3, 8], [4, 9], [5, 10]])
        got = board([(field(1), field(2), field(3)), (None, field(4), field(5)), (None, field(6), field(7))])
        self.assertEqual(got[::4, ::3, 0].tolist(), [[1, GREY[0]], [2, GREY[0]], [3, GREY[0]], [4, 6], [5, 7]])
        self.assertEqual(board([(field(1), field(2), field(3))]).shape, (12, 3, 3))

    def test_only_adults_with_words_and_their_own_trunk(self):
        good = dict(words="A tall man", age=40)
        plan.validate(good)
        for change in (dict(age=17), dict(words=" "), dict(trunk="block"), dict(head_left="head.png")):
            with self.assertRaises(ValueError):
                plan.validate({**good, **change})

    def test_a_drawing_has_the_camera_size_and_only_its_largest_solid_counts(self):
        picture = np.zeros((60, 40, 4), np.uint8)
        picture[5:50, 10:30] = 200, 100, 50, 255
        picture[55:58, 2:5] = 255
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cut.png"
            Image.fromarray(picture).save(path)
            seen, mask = run.read(path, (40, 60))
            with self.assertRaisesRegex(ValueError, "40x60"):
                run.read(path, (41, 60))
            Image.fromarray(np.full_like(picture, 255)).save(path)
            with self.assertRaisesRegex(ValueError, "transparency"):
                run.read(path, (40, 60))
        self.assertEqual((int(mask.sum()), tuple(seen[0, 0]), tuple(seen[20, 20])), (45 * 20, run.GREY, (200, 100, 50)))

    def test_camera_slope_and_height_agree_with_the_picture(self):
        sheet = json.loads(json.dumps(SHEET))
        sheet["views"]["45"]["tilt_down_degrees"] = 7
        camera, point = view.Camera(sheet, 45), np.array([[.2, 1.1, -.1]])
        at, _, slope = camera(point, True)
        moved = np.stack([(camera(point + 1e-5 * v)[0] - at)[0] / 1e-5 for v in np.eye(3)], 1)
        np.testing.assert_allclose(slope[0], moved, atol=.05)
        self.assertAlmostEqual(camera.height_at(camera(np.array([[0, 1.3, 0]]))[0][0, 1]), 1.3)


class Finer(unittest.TestCase):
    def test_four_triangles_for_one_on_the_ball_the_skin_stays_closed_and_flat_places_stay(self):
        ball = face.EYE
        tris, uv = raster.triangles(ball.quads), ball.points[:, :2] * .5
        points, faces, new_uv, uv_faces, ends = finer.finer(ball.points, ball.quads, uv, ball.quads)
        self.assertEqual((len(faces), faces.shape, len(points)), (4 * len(tris), uv_faces.shape, len(ball.points) + len(ends)))
        np.testing.assert_array_equal(points[:len(ball.points)], ball.points)
        middle = np.linalg.norm(ball.points[ends].mean(1), axis=1)
        self.assertLess(np.abs(np.linalg.norm(points, axis=1) - 1).max(), .45 * (1 - middle.min()))
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
        self.assertTrue((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())
        flat = finer.finer(ball.points, ball.quads, uv, ball.quads, np.ones(len(ball.points), bool))[0]
        np.testing.assert_allclose(flat[len(ball.points):], ball.points[ends].mean(1))


@unittest.skipUnless(body_archive.ARCHIVE, "the body archive is not installed")
class Fit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        body_archive.use(cls)
        cls.c = c = common()
        shaped, places, *_ = c.base.shaped(dict(gender=.9, age=.6), {})
        cls.start = c.even(dummy.smoother(c.base, dummy.PLAIN)(shaped)[:POINTS])
        cls.shaped, cls.low = shaped, cls.start[:, 1].min()
        cls.start[:, 1] -= cls.low
        cls.scale = 1.75 / np.ptp(cls.start[:, 1])
        cls.start *= cls.scale

    def test_every_part_is_named_and_both_sides_match(self):
        names, count = np.unique(self.c.regions, return_counts=True)
        count = dict(zip(names, count))
        self.assertEqual(set(count), {"skin", "lid_l", "lid_r", "ear_l", "ear_r", "lip_up", "lip_low", "mouth_bag"})
        ear, bag = (self.c.rest[self.c.regions == n] for n in ("ear_l", "mouth_bag"))
        self.assertLess(np.ptp(ear[:, 1]), .7)  # only the ear, not the side of the head
        self.assertGreater(np.ptp(bag[:, 1]), .6)  # floor and roof
        self.assertEqual((count["lid_l"], count["ear_l"]), (count["lid_r"], count["ear_r"]))
        np.testing.assert_array_equal(self.c.mirror[self.c.mirror], np.arange(POINTS))

    def test_all_sides_of_the_sheet_share_one_lens_also_when_it_looks_down(self):
        from capabilities.basemesh import lens
        true = json.loads(json.dumps(SHEET))
        true["picture_size"] = [416, 800]
        for v in true["views"].values():
            v["tilt_down_degrees"] = 2.2
        points, tall = self.start, self.start[:, 1].max()
        heights = [(tall * .55, tall * .83), (tall * .3, tall * .6)]  # a shirt and a skirt
        dressed, clothes = {}, {}
        for y in lens.MAIN:
            camera = view.Camera(true, y)
            dressed[y] = outline.silhouette(camera(points)[0], self.c.quads, camera.size[::-1])
            dressed[y] = dressed[y] | np.roll(dressed[y], -4, 0)  # hair
            clothes[y] = []
            for low, high in heights:
                top, bottom = (round(float(camera(np.array([[0, h, 0]]))[0][0, 1])) for h in (high, low))
                clothes[y].append(np.zeros_like(dressed[y]))
                clothes[y][-1][top:bottom, 300:500] = True
        given = json.loads(json.dumps(true))
        for y, wide, down, tilt in ((90, 1.02, 9, .1), (180, 1.015, -8, -.15), (270, .985, 6, 0)):
            v = given["views"][str(y)]
            v["focal_pixels"], v["middle_row"], v["tilt_down_degrees"] = v["focal_pixels"] * wide, v.get("middle_row", given["picture_size"][1] / 2) + down, 2.2 + tilt
        made, found = lens.solved(given, points, self.c.spots(points)[lens.NOSE], dressed, clothes)
        self.assertEqual([r for r in lens.check(made, found) if not r["good"]], [])
        for y in lens.MAIN:
            at, was = (view.Camera(s, y)(points)[0] for s in (made, true))
            self.assertLess(np.abs(at - was).max(), 3)
        hats = {y: np.logical_or.reduce([np.roll(m, -k, 0) for k in range(0, 70, 5)]) for y, m in dressed.items()}
        high, under = lens.solved(given, points, self.c.spots(points)[lens.NOSE], hats, clothes)
        self.assertEqual([r for r in lens.check(high, under) if not r["good"]], [])
        self.assertGreater(under["0"]["crown_row"] - under["0"]["hair_row"], 50)
        for y in lens.MAIN:
            at, was = (view.Camera(s, y)(points)[0] for s in (high, true))
            self.assertLess(np.abs(at - was).max(), 3)
        under["90"]["hair_row"] += 30
        self.assertEqual(len([r for r in lens.check(high, under) if not r["good"]]), 1)
        made["views"]["180"]["middle_row"] += 9
        self.assertFalse(lens.check(made, found)[0]["good"])

    def test_a_hand_takes_the_drawn_pose_and_both_sides_stay_alike(self):
        joints = self.c.base.joints(self.shaped)[0]
        joints = (joints - [0, self.low, 0]) * self.scale
        hand = figure.Hand(self.c, self.start, joints)
        camera, points = view.Camera(SHEET, 0), self.start.copy()
        value = np.array([1.1, .5, .1, .1, 0, 0, 0, 0, .2, 0, 0])
        points[hand.arm] = hand.pose(value)[0]
        points[self.c.mirror[hand.arm]] = points[hand.arm] * [-1, 1, 1]
        self.assertEqual(len(dummy.cuts(points, self.c.both[np.isin(self.c.both, hand.arm).any(1)])), 0)
        mask = outline.silhouette(camera(points)[0], self.c.quads, SHEET["picture_size"][::-1])
        made, moved = figure.hands(self.c, self.start, joints, {0: camera}, mask, {0: dict(hands=[])})
        before, after = (view.overlap(outline.silhouette(camera(p)[0], self.c.quads, mask.shape), mask) for p in (self.start, made))
        self.assertGreater(after, before)
        np.testing.assert_allclose(made[self.c.mirror], made * [-1, 1, 1], atol=2e-3)
        self.assertEqual(moved.shape, joints.shape)

    def test_the_innermost_garment_gives_the_depth_of_the_body_and_a_strap_does_not(self):
        cameras = {y: view.Camera(SHEET, y) for y in (90, 270)}
        shape = SHEET["picture_size"][::-1]

        def slab(camera, back, front, low, high):
            corner = camera(np.array([(0, low, back), (0, high, front)]))[0]
            (left, top), (right, bottom) = corner.min(0).round().astype(int), corner.max(0).round().astype(int)
            mask = np.zeros(shape, bool)
            mask[top:bottom, left:right] = True
            return mask
        masks = {y: slab(c, -.1, .1, 0, 1.7) for y, c in cameras.items()}
        clothes = {}
        for y, c in cameras.items():
            strap = slab(c, -.12, .13, 1., 1.4)
            strap[:, np.flatnonzero(strap.any(0))[5:-5]] = False
            clothes[y] = [slab(c, -.13, .19, .8, 1.5), slab(c, -.2, .3, .5, 1.5), strap]
        drawings = {y: np.full((*shape, 3), 128, np.uint8) for y in masks}
        _, made, table = depth.corrected(drawings, masks, cameras, clothes, 1.45, .8, .5)
        row = min(table, key=lambda r: abs(r["height"] - 1.25))
        self.assertAlmostEqual(row["room_front_mm"][0], 90, delta=4)
        self.assertAlmostEqual(row["room_front_mm"][1], 30, delta=6)
        self.assertAlmostEqual(row["room_back_mm"][0], row["room_back_mm"][1], delta=4)
        for y, c in cameras.items():
            front, back = (depth.edges(made[y], c)[:, round(float(c(np.array([[0, 1.25, 0.]]))[0][0, 1]))])
            self.assertAlmostEqual(front, .16, delta=.01)
            self.assertAlmostEqual(back, -.1, delta=.01)

        # Where a tight shirt lies inside the drawn body for a hand's width, the body goes back in.
        for y, c in cameras.items():
            shirt = slab(c, -.13, .13, .8, 1.5)
            shirt[slab(c, -.13, .13, 1.2, 1.26) & ~slab(c, -.13, .093, 1.2, 1.26)] = False
            clothes[y] = [shirt]
        self.assertLess(depth.left(masks, cameras, clothes, 1.45, .8)[0][0], -.005)
        made = depth.corrected(drawings, masks, cameras, clothes, 1.45, .8, .5)[1]
        chest, back = depth.left(made, cameras, clothes, 1.45, .8)
        self.assertGreater(chest[0], depth.LEAST)
        self.assertLess(chest[1], depth.MOST)
        self.assertAlmostEqual(back[0], .03, delta=.004)

        # A camera that looks down draws every height in another row. The garment stays where it is.
        tilted = json.loads(json.dumps(SHEET))
        for v in tilted["views"].values():
            v["tilt_down_degrees"] = 2.3
        cameras = {y: view.Camera(tilted, y) for y in (90, 270)}
        heights = np.arange(.6, 1.4, .004)
        self.assertAlmostEqual(cameras[90].height_at(cameras[90].row_at(1.25)), 1.25)
        _, room = depth.rooms({y: slab(c, -.1, .1, 0, 1.7) for y, c in cameras.items()}, cameras,
                              {y: [slab(c, -.13, .13, .9, 1.2)] for y, c in cameras.items()}, heights)
        found = heights[np.isfinite(room[0])]
        self.assertAlmostEqual(found[0], .9, delta=.02)
        self.assertAlmostEqual(found[-1], 1.2, delta=.02)

    def test_only_a_bright_eye_glows_and_an_upright_pupil_is_narrow(self):
        eye, light = parts.eye_picture(.6, (240, 205, 110), (.15, .5))
        self.assertGreater(light.max(), 60)
        self.assertEqual(parts.eye_picture(.6, (110, 70, 50))[1].max(), 0)
        self.assertLess(parts.eye_picture(.6, (110, 70, 50), (.33, .33), (60, 30, 25))[0][384, 384 + 220].max(), 70)  # the white in the shade of the corner
        dark = eye[340:428, 340:428].max(2) < 60  # without the rim of the iris
        self.assertLess(np.ptp(np.nonzero(dark)[1]), .5 * np.ptp(np.nonzero(dark)[0]))

    def test_the_drawn_nostrils_give_the_width_and_height_of_the_nose(self):
        camera = view.Camera(SHEET, 0)
        found = camera(self.c.spots(self.start))[0]
        middle, wide = (found[1, 0] + found[2, 0]) / 2, np.linalg.norm(found[129] - found[358])
        picture = np.full((SHEET["picture_size"][1], SHEET["picture_size"][0], 3), 200, np.uint8)
        self.assertIsNone(face.nostrils(found, picture))
        y, x = np.mgrid[:picture.shape[0], :picture.shape[1]] + .5
        across, high = .5 * wide, found[2, 1] - .12 * wide
        for side in (-1, 1):
            picture[np.hypot(x - middle - side * across / 2, y - high) < 1.2] = 60
        apart, row = face.nostrils(found, picture)
        self.assertAlmostEqual(apart, across, delta=.6)
        self.assertAlmostEqual(row, high, delta=.6)
        made = face.nose(self.c, self.start, found, picture, camera)
        spots = camera(self.c.spots(made))[0]
        self.assertAlmostEqual(np.linalg.norm(spots[129] - spots[358]), 1.6 * apart, delta=.06 * wide)
        np.testing.assert_allclose(made[self.c.head < .5], self.start[self.c.head < .5], atol=1e-9)

    def test_only_the_rim_of_a_closed_lid_is_dark(self):
        rim = self.c.marks[[159, 386]]
        np.testing.assert_array_equal(colour.upper_rim(self.c, rim - [0, .006, 0]), 1)
        np.testing.assert_array_equal(colour.upper_rim(self.c, rim + [0, .012, 0]), 0)

    @long
    def test_a_known_face_is_found_again(self):
        names, moves = self.c.sliders
        truth = self.start + self.scale * sum(v * moves[names.index(n)] for n, v in (
            ("nose/nose-scale-depth-decr-incr+", .8), ("chin/chin-width-decr-incr+", .7), ("mouth/mouth-scale-horiz-decr-incr-", .6)))
        cameras = {y: view.Camera(SHEET, y) for y in (0, 90, 270)}
        masks = {y: view.draw([(truth, self.c.tris, None)], c, (0, 0, *c.size), c.size[0])[1][::2, ::2] >= 0 for y, c in cameras.items()}
        found = {0: view.Camera(SHEET, 0)(self.c.spots(truth))[0]}
        fit = face.FaceFit(self.c, self.start, cameras, found, masks, LOOK, None)
        with mock.patch.object(fit, "read_model", lambda points: {0: view.Camera(SHEET, 0)(self.c.spots(points))[0]}):
            made = fit.solve()
        front = (self.c.head > .9) & (self.c.rest[:, 2] > .9) & (self.c.regions != "mouth_bag")

        def error(points):
            gap = (points - truth)[front]
            return np.percentile(np.linalg.norm(gap - np.median(gap, 0), axis=1), 90)
        self.assertLess(error(made), .6 * error(self.start))
        np.testing.assert_allclose(made, self.c.even(made), atol=1e-9)

    @long
    def test_the_model_is_closed_uncut_and_its_file_holds_every_piece(self):
        pieces, balls = parts.assemble(self.c, self.start)
        cameras = {y: view.Camera(SHEET, y) for y in (0, 90)}
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            parts.write(self.c, pieces, balls, np.zeros((len(self.c.base.joint_names), 3)), LOOK, folder)
            parts.render(parts.coloured(pieces, LOOK), cameras, folder, SHEET["picture_size"])
            masks = {y: np.asarray(Image.open(folder / f"render_{y:03d}.png"))[..., 3] > 127 for y in cameras}
            kept = np.load(folder / "model.npz")
            eyes = glb_maps.read_base_colors(folder / "model.glb")
            size = int.from_bytes((folder / "model.glb").read_bytes()[12:16], "little")
            glb = json.loads((folder / "model.glb").read_bytes()[20:20 + size])
        self.assertEqual(len(eyes), 1)  # the picture of the eyes can be read
        self.assertEqual([m["name"] for m in glb["meshes"]], list(parts.PIECES))
        self.assertEqual((len(glb["skins"][0]["joints"]), len(kept["joints"])), (53, 53))
        self.assertEqual(int((kept["piece"] == 0).sum()), POINTS)
        lip, up = self.start[self.c.regions == "lip_up"], pieces["teeth_up"][0]
        under = lip[np.abs(lip[:, 0]) < .008][:, 1].min() - up[:, 1].min()
        long = np.ptp(up[:, 1])  # an open mouth shows the upper teeth
        self.assertTrue(0 < under < .2 * long, f"the upper teeth end {under * 1000:.1f} mm below the lip's edge")
        solid = [(pieces["skin"][0], self.c.tris, None)] + [(pieces[n][0], raster.triangles(pieces[n][1]), None) for n in ("teeth_up", "teeth_low")]
        low = view.Camera({**SHEET, "height_m": .4}, 0)  # and closed lips hide them, also from below
        at, wide = low(self.c.spots(pieces["skin"][0])[[13]])[0][0], np.ptp(low(self.c.spots(pieces["skin"][0])[[61, 291]])[0][:, 0])
        shown = view.draw(solid, low, (*(at - .6 * wide), *(at + .6 * wide)), 400)[1]
        self.assertLess((shown >= len(self.c.tris)).mean(), .002)
        rows = parts.check(self.c, pieces, cameras, masks, {"0": 0.})
        self.assertEqual([r for r in rows if not r["good"]], [])
        sheet = {**SHEET, "views": {k: dict(v) for k, v in SHEET["views"].items()}}
        skin = pieces["skin"][0]
        moved = np.roll(masks[90], (12, -7), (0, 1))  # a side drawing may stand a little off
        fixed, notes, bad = view.placed(sheet, skin, self.c.quads, {0: masks[0], 90: moved})
        self.assertEqual((notes, bad, fixed["views"]["0"]), ({}, [], SHEET["views"]["0"]))
        at, was = (view.Camera(s, 90)(skin[:1])[0][0] for s in (fixed, SHEET))
        np.testing.assert_allclose(at - was, (-7, 12), atol=1)
        fixed, notes, bad = view.placed(sheet, skin, self.c.quads, {0: masks[0], 90: np.roll(masks[90], 60, 1)})
        self.assertEqual((bad, fixed["views"]["90"]), ([90], SHEET["views"]["90"]))
        self.assertIn("draw again", notes[90])
        shifted = {y: np.roll(m, 90, 1) for y, m in masks.items()}
        rows = parts.check(self.c, pieces, cameras, shifted, {"0": 99.})
        self.assertEqual([r["what"] for r in rows if not r["good"]],
                         ["outline at 0", "outline at 90", "face at 0, share of the head's height"])

    def test_only_a_grown_build_passes(self):
        c = self.c
        fit = outline.Fit(c.base, [], 1.7, macro=figure.person("a woman", 38), parts=dummy.PLAIN, held=figure.HELD)
        spread = dict(zip(fit.names, fit.spread))
        self.assertEqual((spread["gender"], spread["torso/torso-vshape-decr-incr"]), (.03, .12))
        self.assertEqual(spread["chest width"], outline.Fit(c.base, [], 1.7).spread[fit.names.index("chest width")])
        points, joints = fit.points(fit.value)[:POINTS], fit.heads.copy()

        def bad(points, joints, away=None):
            return [r["what"] for r in grown.rows(c, points, joints, "a woman", 38, away) if not r["good"]]
        self.assertEqual(bad(points, joints, {"weight": .1, "torso/torso-vshape-decr-incr": -.2}), [])
        self.assertEqual(len(bad(points, joints, {"weight": .1, "torso/torso-vshape-decr-incr": -.5})), 1)
        waist = np.exp(-((points[:, 1] - .63 * 1.7) / .08) ** 2)[:, None] * (np.abs(points[:, :1]) < .16)
        self.assertEqual(bad(points * (1 + .2 * waist * [1, 0, 1]), joints), ["grown: waist to hips, at most", "grown: waist to chest, at most"])

        belly, cameras = points * (1 + .2 * waist * [1, 0, 1]), {y: view.Camera(SHEET, y) for y in (0, 90)}
        shown = [{y: outline.silhouette(cameras[y](x)[0], c.quads, (608, 416)) for y in cameras} for x in (points, belly)]

        def rows(words, away, drawing, age=38):
            drawn = grown.waist_drawn(c, belly, joints, cameras, drawing)
            return [r["what"].split(" (")[0] for r in grown.rows(c, belly, joints, words, age, away, drawn) if not r["good"]]
        self.assertEqual(rows("a stout woman", {"weight": .45}, shown[1]), [])
        self.assertEqual(len(rows("a stout woman", {"weight": .45}, shown[0])), 2)  # the drawing has no such belly
        self.assertEqual(len(rows("a stout woman", {"weight": .1, "muscle": .45}, shown[1])), 1)
        self.assertEqual(len(rows("a woman", {"weight": .1}, shown[1])), 2)
        self.assertEqual(rows("a broad woman", {"weight": .1}, shown[1], 60), [])
        self.assertEqual(len(rows("a broad woman", {"weight": .1}, shown[1])), 2)
        self.assertFalse(figure.heavy("a broad-shouldered man", 60))
        self.assertEqual([figure.heavy(w) for w in ("a broad heavy man of about 60", "a big-bellied smith", "he is fat and tall")], [True] * 3)
        self.assertEqual([figure.heavy(w) for w in ("a man in heavy boots", "a slim man with a heavy cloak", "a heavy coat over a man")], [False] * 3)

    def test_heads_and_shoulders_are_held_to_the_grown_limits(self):
        def bad(*a, **k):
            return [r["what"] for r in grown.head(*a, **k) if not r["good"]]
        self.assertEqual(bad(6.5, .25, "a man", 40, .02), [])
        self.assertEqual(bad(5.9, .25, "a man", 40), ["grown: height in heads"])
        self.assertEqual(bad(6.8, .206, "a woman", 38), ["grown: shoulders to height, at least"])
        self.assertEqual(bad(6.8, .22, "a man", 38), ["grown: shoulders to height, at least"])
        self.assertEqual(bad(6.5, .25, "a man", 40, .05), ["grown: head against the dressed sheet, larger by"])
        self.assertEqual(bad(3., .15, "a man", 40, -.05, block=True), [])  # a cartoon figure is held to its own sheet
        self.assertEqual(len(bad(3., .15, "a man", 40, .07, block=True)), 1)
        self.assertIn("40 years old", grown.look(grown.head(6.5, .25, "a man", 40), 40))
        self.assertIsNone(grown.look(grown.head(7.2, .25, "a man", 40), 40))

    def test_a_new_trunk_grows_on_the_limbs_of_an_earlier_body(self):
        c, joints = self.c, (self.c.base.joints(self.shaped)[0] - [0, self.low, 0]) * self.scale
        new = self.start * [1.1, 1, 1.1]
        made, _ = figure.kept(c, new, joints, self.start, joints, trunk=True)
        limbs = figure.weight_of(c, ("calf", "lowerarm")) > .99
        np.testing.assert_allclose(made[limbs], self.start[limbs], atol=1e-6)
        chest = figure.weight_of(c, ("spine_03",)) > .9
        np.testing.assert_allclose(made[chest], new[chest], atol=2e-3)

    def test_the_skull_loses_a_bump_and_keeps_its_roundness(self):
        c, x = self.c, self.start
        own = shade.scalp(c, x)
        self.assertEqual(own[np.char.startswith(c.regions, "ear") | (c.head < .5)].max(), 0)
        np.testing.assert_allclose(shade.fair(c, x), x, atol=.002)
        i = np.flatnonzero(own == 1)[x[own == 1, 1].argmax()]
        bump = x.copy()
        bump[[i, c.mirror[i]]] += [0, .004, 0]
        self.assertLess(np.linalg.norm(shade.fair(c, bump)[i] - x[i]), .0015)

    @long
    def test_the_jaw_and_the_neck_take_the_drawn_width(self):
        c, x = self.c, self.start
        spots = c.spots(x)
        low, ear = spots[152, 1], x[np.char.startswith(c.regions, "ear")][:, 1].min()
        t = np.linspace(0, 1, 30)[:, None]
        chin, corner, top = np.array([.028, low + .008, spots[152, 2] - .012]), np.array([.052, low + .035, .4 * spots[152, 2] + .012]), None
        top = np.array([.062, ear - .004, corner[2] - .012])
        space = np.concatenate([chin + (corner - chin) * t, corner + (top - corner) * t[1:]])
        front = view.Camera(SHEET, 0)
        made = shade.jaw_set(c, shade.jaw_width(c, x, space, front), space, front)
        np.testing.assert_allclose(made, c.even(made), atol=1e-9)
        (who, share, hit), goal = shade.widest(shade.side_of(c, made), made, space, np.ptp(x[c.head > .95][:, 1]), front)
        self.assertLess(np.abs((made[who, 0] * share).sum(1) - goal)[hit][3:-3].max(), .005)
        far = np.linalg.norm(made - x, axis=1)
        self.assertLess(far[np.char.startswith(c.regions, "ear")].max(), .002)

        front.yaw = -.01  # a camera a little beside the middle
        neck = figure.weight_of(c, ("neck",))
        truth = c.even(x * (1 + .15 * np.clip(2 * neck, 0, 1)[:, None] * [1, 0, 0]))
        goals = {0: outline.contour(outline.silhouette(front(truth)[0], c.quads, front.size[::-1]))}
        made = shade.neck_set(c, x, {0: front}, goals)
        side = np.argsort(-truth[:, 0] * (neck > .6))[:8]
        self.assertLess(np.abs(made - truth)[side, 0].mean(), .8 * np.abs(x - truth)[side, 0].mean())
        mask = outline.silhouette(front(truth)[0], c.quads, front.size[::-1])
        made = shade.neck_wide(c, made, front, space, mask)
        own = outline.silhouette(front(made)[0], c.quads, front.size[::-1])
        high, drawn, shows = shade.neck_rows(c, made, front, space, mask)
        self.assertGreater(shows.sum(), 5)
        self.assertLess(np.abs(shade.half_width(own, front, high, spots[13, 2]) - drawn)[shows].max(), .005)  # one and a half pixels
        np.testing.assert_allclose(made[(c.head == 0) & (neck == 0)], x[(c.head == 0) & (neck == 0)], atol=2e-3)

    @long
    def test_the_chin_is_as_square_or_as_round_as_drawn(self):
        c, x, front = self.c, self.start, view.Camera(SHEET, 0)
        chin, wide = c.spots(x)[152], np.linspace(-.05, .05, 41)
        for name, up in (("square", np.clip(np.abs(wide) - .025, 0, 1)), ("round", .06 - np.sqrt(.06 ** 2 - wide ** 2))):
            with self.subTest(name):
                drawn = front(np.c_[wide, chin[1] + up, np.full(41, chin[2])])[0]
                made = shade.chin_set(c, x, front, drawn)
                centre, ways, goal = shade.chin_line(c, x, front, drawn)
                before, after = (np.abs(shade.chin_edge(c, p, centre, ways)[2] - goal).max() for p in (x, made))
                self.assertGreater(before, .004)
                self.assertLess(after, .0025)

    def test_the_edge_of_the_jaw_is_compared_at_the_row_where_it_is_seen(self):
        front, place = view.Camera(SHEET, 0), np.array([[.05, 1.5, .06], [.03, 1.48, .1]])
        there = shade.seen_at(front, place, .17)
        np.testing.assert_allclose(front(there)[0], front(place)[0], atol=1e-6)
        self.assertGreater(np.abs(there[:, 1] - place[:, 1]).min(), 1e-4)

    @long
    def test_the_eyes_are_seen_from_the_side(self):
        pieces, balls = parts.assemble(self.c, self.start)
        skin = pieces["skin"][0]
        for (middle, radius), side in zip(balls, (1, -1)):
            corner = self.c.spots(skin)[263 if side > 0 else 33]
            self.assertGreater(middle[2] + radius - corner[2], .001)  # the front of the ball stands before the corner of the lids

    @long
    def test_a_drawn_fold_lies_deeper_and_a_scar_does_not(self):
        c, x, camera = self.c, self.start, view.Camera(SHEET, 0)
        spots, box = c.spots(x), face.head_box(c, x, camera, .1)
        k = 800 / (box[2] - box[0])

        def moved(*sides):
            picture = Image.new("RGB", (800, 800), (200, 160, 140))
            for side in sides:
                line = [tuple(p) for p in (camera(spots[[(205, 425)[side], (207, 427)[side], (212, 432)[side]]])[0] - box[:2]) * k]
                ImageDraw.Draw(picture).line(line, (120, 80, 70), 16)
            return (shade.relief(c, x, camera, np.asarray(picture), box) - x)[:, 2]
        cheek = cKDTree(x).query(spots[[207, 427]])[1]
        both, one = moved(0, 1), moved(0)
        self.assertLess(both[cheek].max(), -.001)
        self.assertGreater(one[cheek].min(), .6 * both[cheek].min())
        self.assertLess(np.abs(moved()).max(), 1e-3)

    def test_an_earlier_body_keeps_every_point_below_the_neck(self):
        joints, new = np.zeros((len(self.c.base.joint_names), 3)), self.start * [1.1, 1, 1.1] + [0, .01, 0]
        neck, hands = figure.weight_of(self.c, ("neck_01", "head")), figure.weight_of(self.c, ("hand", "thumb", *figure.FINGERS)) > .01
        for own in (False, True):
            made, _ = figure.kept(self.c, new, joints, self.start, joints, hands=own)
            body = (neck < .1) & ~(hands & own)
            np.testing.assert_array_equal(made[body], self.start[body])
            np.testing.assert_allclose(made[self.c.head > .3], new[self.c.head > .3], atol=1e-9)
            # the neck runs evenly from the old collar bones into the new head, no step between neighbours
            share = np.linalg.norm(made - self.start, axis=1) / np.linalg.norm(new - self.start, axis=1)
            edge = self.c.tris[(neck[self.c.tris] > .02).all(1)]
            self.assertLess(np.ptp(share[edge], axis=1).max(), .25)
        self.assertGreater(np.abs(made - self.start)[hands].max(), .001)

    @long
    def test_the_shading_gives_a_hollow_cheek_and_the_side_the_chin(self):
        c, x = self.c, self.start
        spots = c.spots(x)
        middle = (spots[[50, 280]] + spots[[58, 288]]) / 2
        dent = .006 * np.exp(-(cKDTree(middle).query(x)[0] / .018) ** 2) * (c.head > .5)
        truth, camera = c.even(x - dent[:, None] * [0, 0, 1]), view.Camera(SHEET, 0)
        box = face.head_box(c, x, camera, .1)
        picture = view.draw([(truth, c.tris, None)], camera, box, 500, soft=True)[0]
        made = shade.shaped(c, x, camera, picture, box, *shade.places(c))
        there = (dent > .002) & (c.regions == "skin")
        self.assertGreater(np.corrcoef((x - made)[there, 2], (x - truth)[there, 2])[0, 1], .5)
        self.assertLess(np.abs(made - truth)[there].mean(), .95 * np.abs(x - truth)[there].mean())
        np.testing.assert_allclose(made[c.head == 0], x[c.head == 0], atol=1e-9)
        near = np.exp(-(cKDTree(spots[[152]]).query(x)[0] / .02) ** 2) * (c.head > .5)
        truth = c.even(x + .008 * near[:, None] * [0, 0, 1])
        sheet = {**SHEET, "picture_size": [832, 1216], "views": {k: {**v, "focal_pixels": 2800., "axis_column": 416.} for k, v in SHEET["views"].items()}}
        sides = {y: view.Camera(sheet, y) for y in (90, 270)}
        lines = {y: outline.contour(outline.silhouette(k(truth)[0], c.quads, (1216, 832)))[0] for y, k in sides.items()}
        made = shade.profile(c, x, sides, lines)
        self.assertLess(abs(c.spots(made)[152, 2] - c.spots(truth)[152, 2]), .003)
        np.testing.assert_allclose(made, c.even(made), atol=1e-9)

    @long
    def test_a_scar_the_bare_drawing_cut_short_is_taken_from_the_dressed_one(self):
        c, x = self.c, self.start
        sheet = {**SHEET, "picture_size": [832, 1216], "views": {"0": {**SHEET["views"]["0"], "focal_pixels": 2800., "axis_column": 416.}}}
        camera, balls = view.Camera(sheet, 0), face.eyes(c, x)
        tone = np.full((8, 8, 3), 190.) * [1, .85, .75]
        flat = [(x, c.tris, (np.zeros((len(c.tris), 3, 2)) + 4, tone))] + [(m + face.EYE.points * r, face.EYE.tris, face.EYE.colours(*LOOK)) for m, r in balls]
        bare = view.draw(flat, camera, (0, 0, 832, 1216), 832)[0]
        spots = camera(c.spots(x))[0]
        top, end = spots[374] + [0, 4], spots[[374, 291]].mean(0) + [4, 0]
        beard = np.zeros((*bare.shape[:2], 4), np.uint8)
        low = np.arange(len(bare))[:, None] > end[1] + 4
        beard[np.broadcast_to(low, bare.shape[:2])] = (90, 90, 90, 255)

        def scarred(share):
            picture = Image.fromarray(bare)
            ImageDraw.Draw(picture).line([tuple(top), tuple(top + share * (end - top))], (110, 60, 60), 2)
            return np.asarray(picture)
        whole = scarred(1)
        dressed = np.where(low[..., None], beard[..., :3], whole)
        change, line = marks.missing(dressed, scarred(.4), spots, [beard])
        made, sure = marks.added(scarred(.4), (0, 0, 832, 1216), (change, line))
        at = tuple((top + .75 * (end - top)).astype(int)[::-1])
        self.assertLess(int(made[at].mean()), int(scarred(.4)[at].mean()) - 25)
        self.assertGreater(sure[at], .5)
        self.assertLess(np.abs(made.astype(int) - whole)[~low[:, 0]].mean(), .2)
        self.assertIsNone(marks.missing(dressed, whole, spots, [beard]))  # hair and beard are no lines of the face

    @long
    def test_a_line_on_the_face_that_the_own_sheet_does_not_have_is_named(self):
        c, x = self.c, self.start
        sheet = {**SHEET, "picture_size": [832, 1216], "views": {"0": {**SHEET["views"]["0"], "focal_pixels": 2800., "axis_column": 416.}}}
        camera, balls = view.Camera(sheet, 0), face.eyes(c, x)
        tone = np.full((8, 8, 3), 190.) * [1, .85, .75]
        flat = [(x, c.tris, (np.zeros((len(c.tris), 3, 2)) + 4, tone))] + [(m + face.EYE.points * r, face.EYE.tris, face.EYE.colours(*LOOK)) for m, r in balls]
        bare = view.draw(flat, camera, (0, 0, 832, 1216), 832)[0]
        solid = colour.seen(x, raster.normals(x, c.tris), c.tris, camera, (0, 0, 832, 1216), (832, 1216))[0]
        spots = camera(c.spots(x))[0]
        wide = np.ptp(spots[:, 0])

        def lined(*ways):
            picture = Image.fromarray(bare)
            for a, b in ways:
                ImageDraw.Draw(picture).line([tuple(a), tuple(b)], (120, 70, 65), 2)
            return np.asarray(picture)
        forehead = spots[105] - [0, .12 * wide], spots[105] - [0, .02 * wide]
        cheek = spots[374] + [0, .12 * wide], spots[374] + [.03 * wide, .3 * wide]
        self.assertEqual(marks.strange(lined(cheek), bare, bare, solid, spots, []), [])
        self.assertEqual(marks.strange(lined(cheek), bare, lined(cheek), solid, spots, []), [])
        found = marks.strange(lined(cheek), bare, lined(cheek, forehead), solid, spots, [])
        self.assertEqual(len(found), 1)
        self.assertLess(np.linalg.norm(np.array(found[0][:2]) - np.mean(forehead, 0)), 4)
        hair = np.zeros((*bare.shape[:2], 4), np.uint8)
        hair[:int(spots[105][1])] = (90, 90, 90, 255)
        dressed = np.where(hair[..., 3:] > 0, hair[..., :3], lined(cheek))
        self.assertEqual(marks.strange(dressed, bare, lined(cheek, forehead), solid, spots, [hair]), [])  # what hair hides nobody can tell

    @long
    def test_only_the_line_where_two_lamps_meet_is_no_scar(self):
        c, x = self.c, self.start
        sheet = {**SHEET, "picture_size": [832, 1216], "views": {"0": {**SHEET["views"]["0"], "focal_pixels": 2800., "axis_column": 416.}}}
        camera, balls = view.Camera(sheet, 0), face.eyes(c, x)
        tone = np.full((8, 8, 3), 190.) * [1, .85, .75]
        flat = [(x, c.tris, (np.zeros((len(c.tris), 3, 2)) + 4, tone))] + [(m + face.EYE.points * r, face.EYE.tris, face.EYE.colours(*LOOK)) for m, r in balls]
        bare = view.draw(flat, camera, (0, 0, 832, 1216), 832)[0]
        spots = camera(c.spots(x))[0]
        top, end = spots[374] + [2, 4], spots[[374, 291]].mean(0) + [6, 0]
        beard = np.zeros((*bare.shape[:2], 4), np.uint8)

        def drawn(lamp):
            picture = bare.astype(float)
            if lamp:
                picture[:, int(top[0]) + 1:] *= [.75, .85, 1.3]
            picture = Image.fromarray(picture.clip(0, 255).astype(np.uint8))
            ImageDraw.Draw(picture).line([tuple(top), (top[0], end[1])], (110, 60, 60), 2)
            return np.asarray(picture)
        self.assertIsNotNone(marks.missing(drawn(False), bare, spots, [beard]))
        self.assertIsNone(marks.missing(drawn(True), bare, spots, [beard]))

    def test_skin_starts_under_the_cuff_and_the_collar_and_never_above_the_elbow(self):
        c, x = self.c, self.start
        joints = (np.array(c.base.joints(self.shaped)[0]) - [0, self.low, 0]) * self.scale
        names, cameras = c.base.joint_names, {y: view.Camera(SHEET, y) for y in (0, 180)}
        picture = np.full((608, 416, 3), (200, 160, 140), np.uint8)

        def shown(share):
            """Sleeves that end at this share of the forearm."""
            layers = {}
            for y, camera in cameras.items():
                layer = np.zeros((608, 416, 4), np.uint8)
                for side in "lr":
                    elbow, wrist = (joints[names.index(n + side)] for n in ("lowerarm_", "hand_"))
                    row = camera((elbow + share * (wrist - elbow))[None])[0][0, 1]
                    layer[int(camera(joints[[names.index("neck_01")]])[0][0, 1]):int(row)] = (200, 160, 140, 255)
                layers[y] = [layer]
            return marks.uncovered(c, x, joints, cameras, {y: picture for y in cameras}, layers, (200, 160, 140))
        fore, upper = (figure.weight_of(c, (n,)) > .95 for n in ("lowerarm", "upperarm"))
        half, none = shown(.5), shown(1.6)
        along = {s: (x - joints[names.index("lowerarm_" + s)]) @ (joints[names.index("hand_" + s)] - joints[names.index("lowerarm_" + s)])
                 / ((joints[names.index("hand_" + s)] - joints[names.index("lowerarm_" + s)]) ** 2).sum() for s in "lr"}
        t = np.where(x[:, 0] > 0, along["l"], along["r"])
        self.assertGreater(half[fore & (t > .65)].min(), .99)
        self.assertEqual(half[fore & (t < .3)].max(), 0)
        self.assertEqual(none[fore].max(), 0)
        bare = marks.uncovered(c, x, joints, cameras, {y: picture for y in cameras}, {}, (200, 160, 140))
        blue = np.full_like(picture, (70, 90, 130))
        self.assertEqual(marks.uncovered(c, x, joints, cameras, {y: blue for y in cameras}, {}, (200, 160, 140)).max(), 0)
        trunk = figure.weight_of(c, ("spine", "pelvis", "thigh", "calf")) > .9
        self.assertEqual(bare[upper | trunk].max(), 0)
        self.assertGreater(bare[(figure.weight_of(c, ("neck",)) > .7) & (c.head > .1) & (c.head < .3)].mean(), .5)

    def test_the_mouth_runs_as_drawn(self):
        c, x = self.c, self.start
        camera, tall = view.Camera(SHEET, 0), np.ptp(x[c.head > .95][:, 1])
        spots, box = c.spots(x), face.head_box(c, x, camera, .1)
        k, picture = 800 / (box[2] - box[0]), Image.new("RGB", (800, 800), (200, 160, 140))
        ends, middle = camera(spots[[61, 291]])[0], camera(spots[[13, 14]])[0].mean(0)
        line = [tuple((p - box[:2]) * k) for p in (ends[0], middle, ends[1])]
        level = line[1][1]
        ImageDraw.Draw(picture).line([(line[0][0] - 9, level), (line[2][0] + 9, level)], (60, 20, 20), 5)
        made = c.spots(shade.mouth_level(c, x, camera, np.asarray(picture), box))
        off = lambda s: abs(s[[61, 291], 1].mean() - s[[13, 14], 1].mean())
        raised = c.spots(shade.mouth_level(c, c.even(x + (np.exp(-(cKDTree(spots[[61, 291]]).query(x)[0] / .015) ** 2) * .006)[:, None] * [0, 1, 0]),
                                           camera, np.asarray(picture), box))
        self.assertLess(off(made), .003)
        self.assertLess(off(raised), .0035)
        self.assertLess(np.abs(made[152] - spots[152]).max(), .1 * tall * .1)

    @long
    def test_a_painted_head_is_found_in_the_sheet_and_gives_its_colours_without_their_light(self):
        c, x, tone, brow = self.c, self.start, np.array([200, 160, 135.]), np.array([70, 50, 40.])
        uv = c.base.uvs[raster.triangles(c.base.faces["body"][:, :, 1])] * [1, -1] + [0, 1]
        shown, bary, _ = fill(uv * 512, (512, 512))
        hit = shown >= 0
        place = (c.rest[c.tris[shown[hit]]] * bary[hit][..., None]).sum(1)
        dark = cKDTree(c.marks[[63, 105, 66, 293, 334, 296]]).query(place)[0] < .06
        truth = np.full((512, 512, 3), 175.)
        truth[hit] = np.where(dark[:, None], brow, tone)
        balls = face.eyes(c, x)
        meshes = [(x, c.tris, (uv * 512, truth))] + [(m + face.EYE.points * r, face.EYE.tris, face.EYE.colours(*LOOK)) for m, r in balls]
        cameras = {y: view.Camera(SHEET, y) for y in (0, 90, 180, 270)}
        size = SHEET["picture_size"]
        pictures = {y: view.draw(meshes, camera, (0, 0, *size), size[0])[0] for y, camera in cameras.items()}
        box = face.head_box(c, x, cameras[0], .1)
        large = view.draw(meshes, cameras[0], box, 600)[0]
        found, alike = colour.located(large, pictures[0], np.array(box) + 6)
        self.assertGreater(alike, .95)
        np.testing.assert_allclose(found, box, atol=1.)
        other = np.random.default_rng(1).integers(0, 255, large.shape, np.uint8)
        self.assertLess(colour.located(other, pictures[0], box)[1], .5)
        with TemporaryDirectory() as folder, mock.patch.object(colour, "SIZE", 1024):
            skin, step = colour.paint(c, x, balls, cameras, pictures, {0: (large, found)}, Path(folder))
        self.assertLess(step, 25)
        got = skin[::2, ::2].astype(float)[hit]
        head = (c.head[c.tris[shown[hit]]] * bary[hit]).sum(1) > .9
        head &= ~(np.isin(c.regions, ("lip_up", "lip_low")) | (c.lining > 0))[c.tris[shown[hit]]].any(1)
        bright = np.median(got[head & ~dark], 0) / tone  # how bright a drawing is lit stays open
        self.assertLess(np.ptp(bright), .04)
        off = np.abs(got / bright.mean() - np.where(dark[:, None], brow, tone)).mean(1)
        self.assertLess(off[head & ~dark].mean(), 5)
        self.assertLess(np.median(off[head & dark]), 15)

    @long
    def test_drawn_lines_on_both_halves_are_painted_and_a_closed_lid_is_plain(self):
        c, x, tone = self.c, self.start, (205, 165, 140)
        camera, balls = view.Camera(SHEET, 0), face.eyes(c, x)
        spots, box = c.spots(x), face.head_box(c, x, camera, .1)
        meshes = [(x, c.tris, tone)] + [(m + face.EYE.points * r, face.EYE.tris, face.EYE.colours(*LOOK)) for m, r in balls]
        size = SHEET["picture_size"]
        picture = view.draw(meshes, camera, (0, 0, *size), size[0])[0]
        large, k = Image.fromarray(view.draw(meshes, camera, box, 800)[0]), 800 / (box[2] - box[0])
        found = camera(spots)[0]
        at, pen = (found - box[:2]) * k, ImageDraw.Draw(large)
        faint = tuple(int(v * .86) for v in tone)
        both, one = [(205, 207), (425, 427)], [(105, 107)]
        for a, b in both + one:  # a fold on each cheek, and a faint line on one half of the forehead
            pen.line([tuple(at[a]), tuple(at[b])], faint, 9)
        for line in (colour.LIDS[:16], colour.LIDS[16:32]):  # deep shade above both eyes
            wide = np.ptp(at[line, 0]) * .75
            pen.ellipse([*(at[line].mean(0) - [wide, .8 * wide]), *(at[line].mean(0) + [wide, 0])], (110, 70, 60))
        with TemporaryDirectory() as folder, mock.patch.object(colour, "SIZE", 1024):
            skin, _ = colour.paint(c, x, balls, {0: camera}, {0: picture}, {0: (np.asarray(large), np.array(box))}, Path(folder), found)
        uv = c.base.uvs[raster.triangles(c.base.faces["body"][:, :, 1])] * [1, -1] + [0, 1]
        face_, bary, _ = fill(uv * 1024, (1024, 1024))
        hit = face_ >= 0
        place, own = (c.rest[c.tris[face_[hit]]] * bary[hit][..., None]).sum(1), skin[hit].astype(float).mean(1)

        def light(spot, reach=.05):
            return own[np.linalg.norm(place - spot, axis=1) < reach]
        usual = np.median(light(c.marks[151], .15))
        for a, b in both:
            self.assertLess(np.quantile(light((c.marks[a] + c.marks[b]) / 2), .2), .95 * usual)
        self.assertGreater(np.quantile(light((c.marks[105] + c.marks[107]) / 2 + [0, .02, 0]), .2), .95 * usual)
        upper = np.char.startswith(c.regions, "lid") & colour.lid_line(c)[1] & (colour.lid_line(c)[0] < .05)
        lids = own[np.isin(c.tris[face_[hit]], np.flatnonzero(upper)).all(1)]
        self.assertGreater(np.median(lids), .85 * usual)


if __name__ == "__main__":
    unittest.main()
