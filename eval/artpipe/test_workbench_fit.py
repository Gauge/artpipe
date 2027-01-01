"""The shape against its pictures, walls that run out thin, and surfaces that repeat, each on small made-up things."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

for limit in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(limit, "1")

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]
import quads as q
from workbench import fit_check, frompicture, repeat_check, sight, thin_check
from workbench.sides import Scene

SIZE = 460
CAM = sight.Sight(28, 18, 0, 3.6, (0, 0, 40), (SIZE / 2, SIZE / 2), 420, (SIZE, SIZE))
TONES = {"pot": (.55, .5, .42), "lid": (.3, .32, .36), "knob": (.5, .2, .12)}


def pot(lid=0., wide=0., knob=0.):
    """A pot with a lid on it and a knob on that; the lid may sit higher, the pot be wider, the knob stand aside."""
    return {"pot": q.turned([(0, 0), (30 + wide, 0), (34 + wide, 30), (28 + wide, 52), (0, 52)], 64),
            "lid": q.turned([(0, 52 + lid), (24, 52 + lid), (24, 55 + lid), (9, 66 + lid), (0, 66 + lid)], 64),
            "knob": q.turned([(0, 66 + lid), (5, 66 + lid), (6, 74 + lid), (0, 77 + lid)], 40, at=(knob, 0, 0))}


class Temp(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def model(self, things, called="m"):
        q.write(self.dir / f"{called}.glb", things)
        return self.dir / f"{called}.glb"

    def picture(self, things, cam=CAM, told=None):
        """A photograph of things on a pale ground, and a views file that names `told` as its camera."""
        scene = Scene(self.model(things, "true"))
        tri = scene.points[scene.faces].astype(float)
        own, _, face = fit_check.drawn(cam, tri, scene.owner, (SIZE, SIZE))
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        tone = np.array([TONES.get(name, (.5, .5, .5)) for name in scene.names])
        light = .55 + .45 * (n @ (cam.back + .4 * cam.up)).clip(0, 1)
        image = np.where((own >= 0)[..., None], tone[np.maximum(own, 0)] * light[np.maximum(face, 0)][..., None], .92)
        Image.fromarray(np.rint(255 * image).astype("u1")).save(self.dir / "photo.png")
        (self.dir / "views.json").write_text(json.dumps({"views": [{"name": "photo", "image": "photo.png", "size": [SIZE, SIZE], **(told or cam).told()}]}))
        return self.dir / "views.json"


class Fit(Temp):
    def test_the_same_shape_fits(self):
        out = fit_check.check(self.model(pot()), self.picture(pot()), out=self.dir / "o")
        self.assertEqual("pass", out["status"])
        self.assertGreater(out["views"][0]["fit"], .95)
        self.assertTrue((self.dir / "o/photo.png").is_file())

    def test_a_lid_that_sits_too_low_is_named_with_its_way_and_size(self):
        out = fit_check.check(self.model(pot()), self.picture(pot(lid=2)))
        self.assertEqual("fail", out["status"])
        wrong = [p for p in out["views"][0]["places"] if p["wrong"]]
        moved = [p for p in wrong if p["part"] in ("lid", "knob")]
        self.assertTrue(any("further up" in p["say"] for p in moved), wrong)
        self.assertAlmostEqual(2, max(p["off_mm"] for p in moved), delta=.6)
        self.assertFalse([p for p in wrong if p["part"] == "pot" and "before" not in p])         # the pot's own outline is right
        self.assertRegex(fit_check.refusal({"photo": wrong}), "photo: .*(lid|knob)")

    def test_a_step_beyond_the_search_is_told_as_the_least(self):
        out = fit_check.check(self.model(pot()), self.picture(pot(lid=8)))
        self.assertIn("lies at least", " ".join(p["say"] for p in out["views"][0]["places"] if p["wrong"]))

    def test_a_small_misfit_passes_and_leaves_a_strip_without_colour(self):
        things = pot(wide=.8)
        views = self.picture(pot())
        out = fit_check.check(self.model(things), views)
        self.assertEqual("pass", out["status"])
        self.assertTrue(any(p["part"] == "pot" for p in out["views"][0]["places"]))
        self.assertIsNone(fit_check.refusal({"photo": out["views"][0]["places"]}))
        eye = frompicture.Work(self.dir / "m.glb", views, {}, threads=1).eyes[0]
        self.assertGreater(eye.strip.sum(), 100)
        self.assertEqual(0, eye.depth[::2, ::2][eye.strip].max())

    def test_ground_seen_through_a_gap_the_model_has_not_gives_no_colour(self):
        views = self.picture(pot())
        image = np.asarray(Image.open(self.dir / "photo.png")).copy()
        image[:, :, :] = np.where((image.max(-1) < 200)[..., None], image // 3, image)          # a dark thing
        y, x = np.nonzero(image.max(-1) < 90)
        image[250:262, x[(y == 256)].min() + 3:x[(y == 256)].min() + 5] = 233                   # a gap by its edge
        image[290:302, 230:232] = 233                                                           # a white letter in the middle
        Image.fromarray(image).save(self.dir / "photo.png")
        eye = frompicture.Work(self.model(pot()), views, {}, threads=1).eyes[0]
        self.assertTrue(eye.strip[252:260, x[(y == 256)].min() + 3].all())
        self.assertFalse(eye.strip[290:302, 230:232].any())

    def test_a_camera_that_is_turned_is_put_right(self):
        turned = sight.Sight(30.5, 16.5, 0, 3.6, CAM.at, (SIZE / 2 + 4, SIZE / 2 - 3), 420, (SIZE, SIZE))
        things = {**pot(), "peg": q.block((26, 8, 8), (42, 0, 20))}         # without it a turned thing looks alike from all sides
        views, new = self.picture(things, told=turned), self.dir / "sub/new.json"
        new.parent.mkdir()
        before = fit_check.check(self.model(things), views)["views"][0]["fit"]
        out = fit_check.check(self.dir / "m.glb", views, cameras=new)
        self.assertLess(before, .8)
        self.assertGreater(out["views"][0]["fit"], .95)
        row = json.loads(new.read_text())["views"][0]
        self.assertAlmostEqual(28, row["yaw"], delta=.4)
        self.assertAlmostEqual(18, row["pitch"], delta=.4)
        self.assertTrue((new.parent / row["image"]).is_file())

    def test_corrected_cropped_camera_reopens_on_the_delivered_canvas(self):
        views = self.picture(pot())
        doc = json.loads(views.read_text())
        doc["views"][0].update(size=[SIZE + 20, SIZE], crop=[10, 0, SIZE + 10, SIZE])
        doc["views"][0]["pixel"][0] += 10
        views.write_text(json.dumps(doc))
        corrected = self.dir / "corrected.json"
        # Keep the fitted pose unchanged so this checks the file format alone.
        with mock.patch.object(fit_check, "settled", side_effect=lambda cam, *_: (cam, np.zeros(7))):
            out = fit_check.check(self.dir / "true.glb", views, cameras=corrected)
        row = json.loads(corrected.read_text())["views"][0]
        reopened = sight.Sight.read(row, (SIZE, SIZE))
        np.testing.assert_allclose(reopened.pixel, CAM.pixel)
        self.assertEqual(fit_check.check(self.dir / "true.glb", corrected)["status"], out["status"])

    def test_border_check_keeps_the_levels_in_a_sixteen_bit_reference(self):
        views = self.picture(pot())
        photo = self.dir / "photo.png"
        with Image.open(photo) as image:
            grey = np.asarray(image.convert("L"), dtype=np.uint16)
        Image.fromarray(grey * 257).save(photo)
        with mock.patch.object(fit_check, "compared", wraps=fit_check.compared) as compared:
            fit_check.check(self.dir / "true.glb", views)
        rgb = compared.call_args.args[4]
        np.testing.assert_allclose(rgb[..., 0], grey / 255.)

    def test_the_finish_stops_at_a_wrong_shape_unless_told_to_go_on(self):
        class Went(Exception):
            pass
        model, views = self.model(pot()), self.picture(pot(lid=5))
        with mock.patch.object(frompicture.Work, "open_sky", side_effect=Went):
            with self.assertRaisesRegex(ValueError, "does not fit the picture.*(lid|knob).*--despite-misfit"):
                frompicture.run(model, views, self.dir / "o", threads=1)
            with self.assertRaises(Went):
                frompicture.run(model, views, self.dir / "o", threads=1, despite_misfit=True)

    def test_an_opening_shows_the_ground_and_a_pale_spot_on_the_thing_does_not(self):
        image = np.full((600, 600, 4), 255, "u1")
        image[..., :3] = 230
        image[100:500, 100:500, :3] = 70
        image[300:320, 202:204, :3] = 205                                         # a blurred gap, two pixels wide
        image[200:208, 200:208, :3] = image[400:408, 400:408, :3] = 230          # an opening of the model, and a pale spot far from its ground
        bare = np.ones((600, 600), bool)
        bare[100:500, 100:500] = False
        bare[200:208, 200:208] = bare[300:320, 201:205] = True
        cover, _ = sight.cover_of(image, ndimage.distance_transform_edt(bare) > 12, ndimage.distance_transform_edt(~bare) / 12)
        self.assertLess(cover[202:206, 202:206].max(), .1)
        self.assertLess(cover[300:320, 202:204].max(), .2)
        self.assertGreater(cover[402:406, 402:406].min(), .9)


class Thin(Temp):
    def wedge(self, low):
        """A bar whose one end runs out to `low` mm."""
        xy = [(0, 0), (60, 0), (60, 10), (30, 10), (0, low)]
        p = np.array([(x, y, z) for y in (-10, 10) for x, z in xy], float)
        f = [tuple(range(4, -1, -1)), tuple(range(5, 10))] + [(k, (k + 1) % 5, 5 + (k + 1) % 5, 5 + k) for k in range(5)]
        return q.outward(q.mesh(p, f, q.laid(p, f, q.WHOLE)))

    def test_an_end_that_runs_out_is_named_and_may_be_meant(self):
        model = self.model({"bar": self.wedge(.2), "sheet": q.block((40, 30, .8), (0, 0, 40)), "cube": q.block((20, 20, 20), (0, 60, 0), bevel=1)})
        out = thin_check.check(model)
        self.assertEqual("fail", out["status"])
        self.assertEqual({"bar"}, {s["part"] for s in out["slivers"]})      # an even sheet, square edges and bevels are none
        self.assertLess(out["slivers"][0]["at_mm"][0], 12)
        self.assertIn("bar runs out to", out["slivers"][0]["say"])
        out = thin_check.check(model, sharp=["b?r"])
        self.assertEqual(("pass", 0), (out["status"], len(out["slivers"])))
        self.assertTrue(out["meant"])

    def test_a_blunt_end_passes(self):
        self.assertEqual("pass", thin_check.check(self.model({"bar": self.wedge(5)}))["status"])


class Repeats(unittest.TestCase):
    def sheet(self, copies=0, tile=0):
        """Rolled-out bark of 120 x 600 cells: chance marks, the same marks laid again, or one stretch over and over."""
        rng = np.random.default_rng(4)
        made = ndimage.gaussian_filter(rng.normal(size=(120, 600)), 2.2, mode="wrap")
        made *= .2 / made.std()
        for _ in range(copies):
            y, x = rng.integers(0, 80), rng.integers(0, 560)
            made[y:y + 40, x:x + 40] = made[40:80, 100:140]
        if tile:
            made = np.tile(made[:, :tile], 600 // tile + 1)[:, :600]
        return repeat_check.repeats(made, np.ones(made.shape, bool), .5, 8.)

    def test_a_material_passes(self):
        self.assertIsNone(repeat_check.told("shaft", self.sheet()))

    def test_marks_laid_again_and_again_are_told(self):
        row = self.sheet(copies=40)
        self.assertGreater(row["returns"], repeat_check.RETURNS)
        self.assertIn("the surface of shaft repeats: its marks come back", repeat_check.told("shaft", row))

    def test_a_tile_tells_its_length(self):
        row = self.sheet(tile=150)
        self.assertGreater(row["rhythm"], repeat_check.RHYTHM)
        self.assertAlmostEqual(0, row["every_mm"] % 75, delta=1.5)

    def test_rings_are_no_copies(self):
        rings = .3 * np.sin(np.arange(600) / 600 * 2 * np.pi * np.linspace(3, 9, 600))[None].repeat(120, 0)
        self.assertIsNone(repeat_check.told("knob", repeat_check.repeats(rings, np.ones(rings.shape, bool), .5, 8.)))


class Whole(Temp):
    def test_the_colour_of_a_model_is_rolled_out(self):
        model = self.model({"post": q.turned([(0, 0), (12, 0), (12, 160), (0, 160)], 48), "pin": q.block((3, 3, 3), (40, 0, 0))})
        out = repeat_check.check(model, out=self.dir / "o", round_axes={"post": {"axis": (0, 0, 1), "at": (0, 0, 0)}})
        self.assertEqual("pass", out["status"])
        self.assertEqual({"post"}, set(out["parts"]))                       # the pin is too small to matter
        self.assertTrue((self.dir / "o/post.png").is_file())


if __name__ == "__main__":
    unittest.main()
