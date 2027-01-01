"""Ordinary photos to a sheet: cameras from marks, cameras without marks, straight views and what is left open."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from workbench import photosheet, photostart, together
from workbench.sides import Scene
from workbench.sight import Sight

SIZE = (600, 450)
SOLIDS = [{"part": "foot", "outline": [[-20, -12], [20, -12], [20, 14], [-20, 14]], "from": -8, "to": 0},
          {"part": "tower", "outline": [[2, -8], [17, -8], [17, 10], [2, 10]], "from": 0, "to": 16}]
LENS = 2 * np.tan(np.radians(60) / 2)
POSES = {"one": (35, 35, 0), "two": (-40, 40, 4), "three": (150, 35, -3), "four": (-130, 42, 2)}


def paint(points):
    """A colour for every place in space, with enough marks on it to be found again."""
    rng = np.random.default_rng(5)
    spots, tint = rng.uniform((-22, -14, -9), (22, 16, 18), (420, 3)), rng.uniform(.15, .95, (420, 3))
    from scipy.spatial import cKDTree
    return tint[cKDTree(spots).query(points)[1]] * (.8, .7, .6) + .05


def photos(folder):
    """Four photos of a made-up object, its true shape and the true cameras."""
    scene = Scene(str(photosheet.solids(SOLIDS, {}, folder / "true.glb")))
    normals = photosheet.corner_normals(scene)
    cams = {}
    for name, (yaw, pitch, roll) in POSES.items():
        cam = Sight(yaw, pitch, roll, 5., (1, 1, 2), (300, 225), 600 / LENS / 5., SIZE)
        look = photosheet.Look(scene, cam, SIZE, normals)
        image = np.full((*SIZE[::-1], 3), .93)
        image[look.at] = paint(look.points)
        Image.fromarray((image * 255).astype("u1")).save(folder / f"{name}.png")
        Image.fromarray(np.dstack([(image * 255).astype("u1"), look.hit * np.uint8(255)])).save(folder / f"{name}.cut.png")
        cams[name] = cam
    return scene, cams


def turn(a, b):
    axes = lambda c: np.stack([c.right, c.up, c.back])
    return axes(a) @ axes(b).T


def apart(one, other):
    """Degrees between two turns."""
    return np.degrees(np.arccos(np.clip((np.trace(one @ other.T) - 1) / 2, -1, 1)))


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kept = tempfile.TemporaryDirectory()
        cls.addClassCleanup(kept.cleanup)
        cls.folder = Path(kept.name)
        cls.scene, cls.cams = photos(cls.folder)

    def answer(self, main, *args):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = main([str(a) for a in args])
        return code, json.loads(said.getvalue())


class Marked(Case):
    def test_cameras_from_marks(self):
        places = {"a": (-20, -12, 0), "b": (20, -12, 0), "c": (20, 14, 0), "d": (-20, 14, 0), "e": (2, -8, 16), "f": (17, -8, 16), "g": (17, 10, 16), "h": (2, 10, 16)}
        points = {n: {"at": list(p) if n in "abc" else [None] * 3, "seen": {k: c.project(np.array(p, float))[0].tolist() for k, c in self.cams.items()}}
                  for n, p in places.items()}
        row = {"photos": {k: {"picture": f"{k}.png", "hint": {"yaw": y + 12, "pitch": p - 9, "roll": 0}} for k, (y, p, r) in POSES.items()}, "lens": "free", "points": points}
        m, v, found = together.solve(row, {k: SIZE for k in POSES})
        self.assertTrue(found["sure"])
        self.assertLess(found["marks_off_px"], .05)
        self.assertAlmostEqual(found["lens_degrees"], 60, delta=.3)
        self.assertAlmostEqual(found["found"]["g.z"]["mm"], 16, delta=.05)
        for i, k in enumerate(m.names):
            self.assertLess(apart(turn(m.camera(v, i), self.cams[k]), np.eye(3)), .2)
        left = together.left_out(row, {k: SIZE for k in POSES})
        self.assertEqual(set(left), set(POSES))
        self.assertTrue(all(p["middle_px"] < .1 for p in left.values()))


class Unmarked(Case):
    def test_cameras_without_marks(self):
        import trimesh
        bent = self.scene.points * (1.06, .95, 1.07)          # the rough shape of a picture model is never right
        trimesh.Trimesh(np.column_stack((bent[:, 0], bent[:, 2], -bent[:, 1])), self.scene.faces, process=False).export(self.folder / "bent.glb")
        out = self.folder / "start"
        told = photostart.start([self.folder / f"{k}.png" for k in self.cams], out, longest=40, shape=self.folder / "bent.glb",
                                cutouts=[self.folder / f"{k}.cut.png" for k in self.cams])
        views = {v["name"]: Sight.read(v, SIZE) for v in json.loads((out / "views.json").read_text())["views"]}
        names = list(self.cams)
        for a, b in zip(names, names[1:]):
            self.assertLess(apart(turn(views[a], views[b]), turn(self.cams[a], self.cams[b])), 3)
        for got, true in zip(told["size_mm"], (40, 26, 24)):
            self.assertAlmostEqual(got, true, delta=1.6)
        self.assertEqual(json.loads((out / "job.json").read_text())["shape"], "rough.glb")


class Single(Case):
    def test_one_photo_is_placed_and_said_to_be_a_guess(self):
        import trimesh
        q = self.scene.points
        trimesh.Trimesh(np.column_stack((q[:, 0], q[:, 2], -q[:, 1])), self.scene.faces, process=False).export(self.folder / "rough.glb")
        out = self.folder / "single"
        start = photostart.start([self.folder / "one.png"], out, longest=40, shape=self.folder / "rough.glb",
                                 cutouts=[self.folder / "one.cut.png"])
        self.assertIn("One photo", start["said"][0])
        self.assertGreater(start["photos"]["one"]["outline_overlap"], .9)
        self.assertTrue(start["photos"]["one"]["provisional"])
        code, told = self.answer(photosheet.main, out / "job.json", "--out", out / "reference")
        self.assertEqual(code, 1, told)
        self.assertIn("provisional", told["error"])


class Sheet(Case):
    def test_shows_the_photos_and_leaves_the_rest_open(self):
        (self.folder / "views.json").write_text(json.dumps({"views": [{"name": k, "image": f"{k}.png", **c.told()} for k, c in self.cams.items()]}))
        (self.folder / "job.json").write_text(json.dumps({"views": "views.json", "solids": SOLIDS, "photos": {k: {"cutout": f"{k}.cut.png"} for k in self.cams},
                                                          "off": {"bare": ["tower"]}}))
        out = self.folder / "sheet"
        code, told = self.answer(photosheet.main, self.folder / "job.json", "--out", out, "--px", 420)
        self.assertEqual(code, 0, told)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["views"]["bottom"]["open"], 1)
        self.assertLess(report["views"]["top"]["open"], .05)
        self.assertGreater(report["views"]["bare.top"]["open"], report["views"]["top"]["open"] + .1)        # what lay under the tower
        for k in self.cams:
            self.assertLess(report["photos"][k]["sheet"]["colour_off"], 6)
            self.assertLess(report["photos"][k]["sheet"]["place_off_px"], .5)
        self.assertLessEqual({"front", "top", "bottom"}, {v["name"] for v in json.loads((out / "sheet_views.json").read_text())["views"]})
        with Image.open(out / "photos/one.png") as image:
            self.assertEqual((image.mode, image.size), ("RGBA", SIZE))

    def test_large_photos_are_worked_at_the_scale_of_the_sheet(self):
        cam, large = self.cams["one"], [4 * v for v in SIZE]
        fine = Sight(cam.yaw, cam.pitch, cam.roll, 4 * cam.scale, cam.at, 4 * cam.pixel, cam.distance, large)
        image, cutout = (Image.open(self.folder / f"one{end}.png").resize(large, Image.Resampling.BICUBIC) for end in ("", ".cut"))
        normals = photosheet.corner_normals(self.scene)
        small, whole = (photosheet.Photo("one", image, fine, self.scene, normals, cutout, finest) for finest in (1.3 * cam.scale, np.inf))
        self.assertLess(small.rgb.size, whole.rgb.size / 8)
        masks = [np.asarray(q.whole_mask(tuple(large))) > 127 for q in (small, whole)]
        self.assertEqual(masks[0].shape, (large[1], large[0]))
        self.assertLess((masks[0] ^ masks[1]).sum() / masks[1].sum(), .01)
        value, trust, _ = small.sample(small.look.points, small.look.normal)
        inner = trust > .2
        self.assertLess(np.median(np.abs(photosheet.shown(value[inner]) - paint(small.look.points[inner]))), .03)

    def test_one_calibrated_photo_exports_a_sheet_and_reports_no_other_evidence(self):
        root = self.folder
        (root / "one-view.json").write_text(json.dumps({"views": [{"name": "one", "image": "one.png", **self.cams["one"].told()}]}))
        (root / "one-job.json").write_text(json.dumps({"views": "one-view.json", "solids": SOLIDS, "photos": {"one": {"cutout": "one.cut.png"}}}))
        out = root / "one-sheet"
        code, told = self.answer(photosheet.main, root / "one-job.json", "--out", out, "--px", 160)
        self.assertEqual(code, 0, told)
        self.assertEqual(told["photos"]["one"]["others"]["covers"], 0)
        rows = json.loads((out / "sheet_views.json").read_text())["views"]
        self.assertTrue(all(row["reference"] is False for row in rows))
        self.assertGreater(told["open"]["bottom"], .99)

    def test_drawn_pixels_cannot_improve_reprojection_score(self):
        scene, cam = self.scene, self.cams["one"]
        with Image.open(self.folder / "one.png") as image, Image.open(self.folder / "one.cut.png") as mask:
            photo = photosheet.Photo("one", image, cam, scene, photosheet.corner_normals(scene), mask)
        view = {"look": photo.look, "cam": photo.cam, "far": photo.far, "own": photo.own,
                "log": np.zeros((*photo.mask.shape, 3)), "kind": np.full(photo.mask.shape, photosheet.KINDS.index("drawn"))}
        light = {(i, j): SimpleNamespace(good=False) for j in range(len(scene.names)) for i in range(2)}
        room = SimpleNamespace(photos=[photo, photo], light=light, base=np.zeros((len(scene.names), 3)),
                               surface=lambda *_, **__: [(np.zeros((len(photo.look.points), 3)), np.zeros(len(photo.look.points)))])
        report, _ = photosheet.put_back(room, scene, [view])
        self.assertEqual(report["one"]["sheet"]["covers"], 0)

    def test_provisional_camera_cannot_publish_photographic_evidence(self):
        root = self.folder
        (root / "guess.json").write_text(json.dumps({"views": [{"name": "one", "image": "one.png", "provisional": True, **self.cams["one"].told()}]}))
        (root / "guess-job.json").write_text(json.dumps({"views": "guess.json", "solids": SOLIDS}))
        out = root / "guess-sheet"
        code, told = self.answer(photosheet.main, root / "guess-job.json", "--out", out, "--px", 160)
        self.assertEqual(code, 1)
        self.assertIn("provisional for one", told["error"])
        self.assertFalse((out / "cameras.json").exists())

    def test_calibrated_crop_and_resize_keep_the_same_camera_rays(self):
        root = self.folder
        with Image.open(root / "one.png") as image:
            image.crop((100, 50, 500, 400)).resize((200, 175)).save(root / "cropped.png")
        cam = self.cams["one"]
        (root / "cropped-views.json").write_text(json.dumps({"views": [{"name": "one", "image": "cropped.png",
                                                                       **cam.told(), "crop": [100, 50, 500, 400],
                                                                       "resize": [200, 175]}]}))
        file = root / "cropped-job.json"
        file.write_text(json.dumps({"views": "cropped-views.json", "solids": SOLIDS}))
        _, _, cameras, _, _ = photosheet.load(file, root)
        xy, _ = cam.project(self.scene.points)
        np.testing.assert_allclose(cameras["one"].project(self.scene.points)[0], (xy - [100, 50]) / 2, atol=1e-9)


class Evidence(unittest.TestCase):
    def test_same_colour_gradient_in_two_views_is_not_removed_as_light(self):
        x = np.linspace(-1, 1, 400)
        points = np.column_stack((x, np.zeros((len(x), 2))))
        normal = np.tile([0, 0, 1.], (len(x), 1))
        owner = np.zeros(len(x), int)
        value = np.tile((-1. + x * .7)[:, None], (1, 3))
        def samples(offset):
            def sample(at, *_, **__):
                seen = np.ones(len(at))
                shade = np.repeat((-1. + at[:, :1] * .7 + offset), 3, axis=1)
                return shade, seen, seen.copy()
            return sample

        scene = SimpleNamespace(points=np.array([[-1., -1., -1.], [0., 1., 0.], [1., -1., 1.]]),
                                names=["face"], faces=np.array([[0, 1, 2]]), owner=np.array([0]),
                                way=np.array([[0, 0, 1.]]))
        looks = [SimpleNamespace(points=points, normal=normal, owner=owner)]
        for offsets in ((0.,), (0., .3)):
            cameras = [SimpleNamespace(sample=samples(offset), cam=Sight(0, 0, 0, 1, (0, 0, 0), (0, 0))) for offset in offsets]
            room = photosheet.Room(cameras, looks, scene, {})
            rows = room.surface(points, normal, owner)
            for sampled in rows:
                np.testing.assert_allclose(sampled[0] + room.base[owner], value + np.mean(offsets), atol=.035)

        # A broad moving reflection should follow the clearer observation while the underlying gradient remains.
        mirror = SimpleNamespace(sample=lambda at, *_, **__: (
            np.repeat(-1. + at[:, :1] * .7 + 1.25 * ((at[:, :1] + 1) / 2) ** 2, 3, axis=1),
            np.ones(len(at)), np.ones(len(at))))
        clear = SimpleNamespace(sample=samples(0.))
        room = photosheet.Room([clear, mirror], looks, scene, {"face": {"mirror": True}})
        rows = room.surface(points, normal, owner)
        bright, count, _ = rows[0]
        self.assertGreater(count[-1], .9)
        self.assertLess(float(bright[-1, 0] + room.base[0, 0]), value[-1, 0] + .22)
        np.testing.assert_allclose(room.surface(points, normal, owner, without=(1,))[0][0], value, atol=1e-9)

    def test_reuse_does_not_cross_part_boundaries_or_use_open_pixels(self):
        cam = Sight(0, 0, 0, 1, (0, 0, 0), (2, 2), None, (4, 4))
        point = np.array([[0., 0., 0.]])
        view = {"cam": cam, "kind": np.full((4, 4), photosheet.KINDS.index("drawn")),
                "own": np.ones((4, 4), int), "far": np.zeros((4, 4)), "log": np.ones((4, 4, 3))}
        for owner, kinds, expected in ((1, ("drawn",), True), (2, ("drawn",), False), (1, ("seen",), False)):
            colour, valid = photosheet.reproject(view, point, np.array([owner]), kinds, .01)
            self.assertEqual(valid.tolist(), [expected])
            np.testing.assert_array_equal(colour, float(expected))

    def test_generated_attempt_is_compared_to_photographed_rim(self):
        kind = np.full((7, 7), photosheet.KINDS.index("seen"))
        hole = np.zeros(kind.shape, bool)
        hole[2:5, 2:5] = True
        kind[hole] = photosheet.KINDS.index("open")
        look = SimpleNamespace(face=np.zeros(kind.shape), at=np.nonzero(kind >= 0))
        view = {"kind": kind, "look": look, "owner": np.zeros(kind.size)}
        calm = np.zeros((*kind.shape, 3))
        try_colour = calm.copy()
        try_colour[~hole] = 1
        self.assertEqual(photosheet.Drawer.score(try_colour, calm, hole, view)["rim"], 1.)
        kind[~hole] = photosheet.KINDS.index("drawn")
        self.assertIsNone(photosheet.Drawer.score(try_colour, calm, hole, view)["rim"])

    def test_single_photo_black_letter_stays_black_at_sheet_resolution(self):
        hit = np.ones((64, 64), bool)
        letter = np.zeros(hit.shape, bool)
        letter[12:53, 27:30] = True
        letter[12:15, 27:44] = True
        letter[30:33, 27:39] = True
        rgb = np.repeat(np.where(letter, 0, 255)[..., None], 3, axis=2)
        source = photosheet.linear_log(rgb[hit])
        look = SimpleNamespace(hit=hit, at=np.nonzero(hit))
        result, valid = photosheet.joined([(source, np.ones(len(source)))], look, 12.)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(photosheet.shown(result), rgb / 255, atol=1e-5)

    def test_equal_half_turn_candidates_remain_unresolved(self):
        def option(roll):
            return SimpleNamespace(share=.99, spots={}, tone={}, cam=Sight(0, -40, roll, 3, (0, 0, 0), (0, 0)))

        flats = [[option(0)], [option(0), option(180)]]
        pick, table = photostart.chosen(flats)
        self.assertEqual(photostart.ambiguous(flats, pick, table), [False, True])

    def test_longer_sensor_side_sets_focal_length_for_each_resolution(self):
        # Different raster resolutions of the same full sensor have the same angles.
        sizes = {"one": (600, 450), "two": (900, 1200)}
        row = {"photos": {n: {"hint": {"yaw": 20, "pitch": -35, "roll": 172}} for n in sizes}, "lens": 60,
               "points": {str(i): {"at": list(p), "seen": {"one": [300 + i, 225 + i], "two": [450 + i, 600 + i]}}
                          for i, p in enumerate(((0, 0, 0), (0, 10, 0), (5, 10, 1)))}}
        model = together.Photos(row, sizes)
        v = np.array([20, -35, 172, np.log(5), 0, 0, 20, -35, 172, np.log(10), 0, 0])
        for i in range(2):
            self.assertAlmostEqual(model.camera(v, i).distance, 600 / LENS / 5)
        patch_size = {"one": sizes["one"], "two": (860, 1200)}
        with self.assertRaisesRegex(ValueError, "crop|uncropped"):
            together.Photos(row, patch_size)

    def test_exif_rotation_is_applied_before_cameras_see_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rotated.jpg"
            image = Image.new("RGB", (80, 30), "black")
            image.paste((250, 10, 10), (0, 0, 20, 15))
            exif = image.getexif()
            exif[274] = 6
            image.save(path, exif=exif)
            shown = np.asarray(photostart.open_photo(path))
            self.assertEqual(shown.shape, (80, 30, 3))
            self.assertGreater(shown[5, 25, 0], 200)

    def test_two_marked_photos_keep_the_underside_at_its_true_roll(self):
        sizes = {"top": (500, 400), "below": (1000, 800)}
        poses = {"top": (25, 53, 4), "below": (12, -51, 172)}
        cameras = {n: Sight(*poses[n], max(size) / 120, (0, 0, 0), np.array(size) / 2, 120 / LENS, size)
                   for n, size in sizes.items()}
        places = [(-18, -10, -7), (20, -10, -7), (20, 11, -7), (-18, 11, -7), (-18, -10, 6), (20, 11, 6)]
        row = {"photos": {n: {"hint": {"yaw": y + 5, "pitch": p - 5, "roll": r + 7}} for n, (y, p, r) in poses.items()},
               "lens": 60, "points": {str(i): {"at": list(p), "seen": {n: c.project(p)[0].tolist() for n, c in cameras.items()}}
                                      for i, p in enumerate(places)}}
        model, v, result = together.solve(row, sizes)
        self.assertTrue(result["sure"], result["said"])
        for i, n in enumerate(sizes):
            self.assertLess(apart(turn(model.camera(v, i), cameras[n]), np.eye(3)), .1)


class Wrong(unittest.TestCase):
    answer = Case.answer

    def test_plain_answers(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            Image.new("RGB", (40, 40)).save(folder / "one.png")
            Image.new("RGB", (60, 40)).save(folder / "two.png")
            code, told = self.answer(photostart.main, folder / "one.png", folder / "two.png", "--out", folder / "o")
            self.assertEqual(code, 1)
            self.assertIn("different aspect ratios", told["error"])
            code, told = self.answer(photostart.main, folder / "one.png", folder / "one.png", "--out", folder / "o")
            self.assertEqual(code, 1)
            self.assertIn("same file", told["error"])
            (folder / "job.json").write_text('{"photo": {}}')
            code, told = self.answer(photosheet.main, folder / "job.json", "--out", folder / "s")
            self.assertEqual(code, 1)
            self.assertIn("knows no photo", told["error"])


if __name__ == "__main__":
    unittest.main()
