"""The measuring helper on small made-up pictures whose sizes are known."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe")]
import measure_scenes as scenes
from workbench import measure
from workbench.seen import edges, mirror, repeats, rings, stand, thick


def ellipse_picture(*ells, size=420, ink=60, ground=235):
    """Filled ellipses, one on the other, light and dark in turn, with soft edges."""
    big = np.full((size * 4, size * 4), ground, np.uint8)
    for i, (x, y, a, b, turn) in enumerate(ells):
        cv2.ellipse(big, ((x * 4 + 1.5, y * 4 + 1.5), (a * 8, b * 8), turn), ink if i % 2 == 0 else ground, -1)
    return np.repeat(cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)[..., None], 3, 2)


def wheel_picture(count, size=420, slant=.8):
    y, x = np.mgrid[:size * 2, :size * 2].astype(np.float32) / 2 - size / 2
    y = y / slant
    r, a = np.hypot(x, y), np.arctan2(y, x)
    dark = (r < 150) & (r > 132) | (r < 30) | (r < 140) & (np.abs((a * count / (2 * np.pi) + .3) % 1 - .5) < .12)
    img = np.where(dark, 70, 235).astype(np.uint8)
    return np.repeat(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)[..., None], 3, 2)


class Measure(unittest.TestCase):
    def test_a_cropped_part_mask_is_not_stretched_across_the_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            picture, mask = Path(folder) / "whole.png", Path(folder) / "cropped.png"
            Image.new("RGB", (30, 20), (90, 90, 90)).save(picture)
            Image.new("L", (12, 8), 255).save(mask)
            with self.assertRaisesRegex(ValueError, "plate.*12 x 8.*30 x 20"):
                measure.measure(picture, parts={"plate": mask})

    def test_sixteen_bit_greyscale_keeps_photo_contrast_and_cutout(self):
        with tempfile.TemporaryDirectory() as folder:
            picture, cutout = Path(folder) / "grey photo.png", Path(folder) / "grey mask.png"
            Image.fromarray(np.array([[9000, 50000]], dtype=np.uint16)).save(picture)
            Image.fromarray(np.array([[8000, 54000]], dtype=np.uint16)).save(cutout)
            rgb, mask = edges.load(picture)
            np.testing.assert_array_equal(rgb[0, :, 0], [35, 195])
            self.assertIsNone(mask)
            _, mask = edges.load(picture, cutout)
            np.testing.assert_array_equal(mask, [[False, True]])

    def run_on(self, img, marks=None, lens=None, mask=None, parts=None):
        with tempfile.TemporaryDirectory() as folder:
            name, cut = Path(folder) / "p.png", None
            cv2.imwrite(str(name), img[..., ::-1])
            if mask is not None:
                cut = Path(folder) / "cut.png"
                cv2.imwrite(str(cut), mask.astype(np.uint8) * 255)
            paths = {}
            for part, m in (parts or {}).items():
                paths[part] = Path(folder) / f"{part}.png"
                cv2.imwrite(str(paths[part]), m.astype(np.uint8) * 255)
            return measure.measure(name, cut, marks, lens, paths)

    def test_rings_have_their_size_and_tilt(self):
        img = ellipse_picture((210, 205, 150, 90, 30), (210, 205, 100, 60, 30))
        answer, ink, rgb = self.run_on(img, lens=measure.LENSES["long"])
        sure = [r for r in answer["rings"] if r["radius_px"]["sure"] == "sure"]
        self.assertEqual(len(sure), 2, answer["rings"])
        big, small = sorted(sure, key=lambda r: -r["radius_px"]["value"])
        self.assertAlmostEqual(big["radius_px"]["value"], 150, delta=1.5)
        self.assertAlmostEqual(small["radius_px"]["value"], 100, delta=1.5)
        self.assertAlmostEqual(big["short_to_long"]["value"], .6, delta=.01)
        self.assertAlmostEqual(big["tilt_degrees"]["value"], 53.1, delta=2)
        self.assertEqual(measure.mark(rgb, ink).shape, rgb.shape)

    def test_the_outline_of_a_thick_disc_is_never_a_sure_ring(self):
        img = np.full((1680, 1680), 235, np.uint8)
        for step in range(0, 81, 4):                         # the front rim and the back rim, twenty pixels apart, and all between
            cv2.ellipse(img, (840, 800 + step), (600, 420), 0, 0, 360, 90, -1)
        img = np.repeat(cv2.resize(img, (420, 420), interpolation=cv2.INTER_AREA)[..., None], 3, 2)
        answer, _, _ = self.run_on(img)
        self.assertEqual([r["short_to_long"] for r in answer["rings"] if r["short_to_long"]["sure"] == "sure"], [])

    def test_a_count_that_slips_is_not_sure(self):
        """Fifteen spokes, and where the ground turns dark one of them is lost."""
        turn = np.arange(repeats.TURN) / repeats.TURN
        wave = np.cos(2 * np.pi * 15 * turn)
        lost = np.cos(2 * np.pi * np.interp(turn, [0, .4, .5, 1], [0, 6, 6.5, 14]))
        for row, even in ((wave, True), (lost, False)):
            f = np.fft.rfft(row)[None] / repeats.TURN
            self.assertEqual(repeats._wind(f[:, :68], 9.3, 22.5)[2][0] > repeats.EVEN, even)

    def test_plain_noise_has_nothing_sure(self):
        img = np.random.default_rng(3).normal(130, 25, (300, 300, 3)).clip(0, 255).astype(np.uint8)
        answer, _, _ = self.run_on(cv2.GaussianBlur(img, (0, 0), 2))
        self.assertEqual([r for r in answer["rings"] if r["radius_px"]["sure"] == "sure"], [])
        self.assertEqual(answer["repeats"], [])
        self.assertNotEqual(answer["camera"]["sure"], "sure")

    def test_a_square_is_no_ring(self):
        img = np.full((400, 400, 3), 235, np.uint8)
        img[100:300, 90:310] = 60
        answer, _, _ = self.run_on(img)
        self.assertEqual([r for r in answer["rings"] if r["radius_px"]["sure"] != "not sure"], [])

    def test_spokes_are_counted_exactly(self):
        for count in (7, 12, 16):
            got = repeats.round_ring(wheel_picture(count).astype(np.float32), np.array([209.5, 209.5, 150, 120, 0]), (.3, .8))
            self.assertEqual(got[0]["count"], count)
            self.assertIn(got[0]["sure"], ("sure", "likely") if count == 7 else ("sure",))

    def test_an_even_disc_cannot_be_counted(self):
        img = ellipse_picture((209.5, 209.5, 150, 120, 0)).astype(np.float32)
        got = repeats.round_ring(img, np.array([209.5, 209.5, 150, 120, 0]), (.3, .8))
        self.assertFalse([r for r in got if r["sure"] == "sure"])

    def test_things_in_a_row(self):
        img = np.full((200, 500, 3), 230, np.float32)
        for i in range(9):
            img[70:130, 45 + i * 48: 65 + i * 48] = 60
        got = repeats.along(img, (55, 100), (55 + 8 * 48, 100))
        self.assertEqual((got["count"], got["sure"]), (9, "sure"))
        blank = repeats.along(np.random.default_rng(1).normal(128, 20, (200, 500, 3)).astype(np.float32), (55, 100), (439, 100))
        self.assertNotEqual(blank["sure"], "sure")

    def test_windows_drawn_as_outlines_are_never_a_sure_wrong_count(self):
        img = np.full((200, 500, 3), 240, np.uint8)
        for i in range(8):
            cv2.rectangle(img, (45 + i * 50, 70), (70 + i * 50, 130), (20, 20, 20), 2)
        got = repeats.along(img.astype(np.float32), (57, 100), (57 + 7 * 50, 100))
        self.assertTrue(got["count"] == 8, got)

    def test_thickness_from_end_to_end(self):
        img = np.full((900, 900), 235, np.uint8)
        cv2.fillPoly(img, [np.array([[380, 100], [500, 100], [480, 800], [400, 800]])], 70)
        img = np.repeat(cv2.resize(img, (450, 450), interpolation=cv2.INTER_AREA)[..., None], 3, 2)
        answer, _, _ = self.run_on(img, {"thin": {"post": {"line": [[220, 60], [220, 390]]}}})
        post = answer["thin"][0]
        for got, true in zip(post["ends_px"], (60 - 20 * 10 / 350, 60 - 20 * 340 / 350)):
            self.assertLess(abs(got / true - 1), .03)
        self.assertEqual(post["sure"], "sure")

    def test_nothing_thin_there(self):
        self.assertIsNone(thick.measure(np.full((300, 300, 3), 128, np.float32), (150, 40), (150, 260)))

    def test_mirror_line_and_the_part_that_breaks_it(self):
        mask = np.zeros((400, 400), bool)
        mask[100:300, 120:281] = True
        mask[60:100, 180:221] = True
        arm = np.zeros_like(mask)
        arm[180:210, 281:340] = True
        img = np.where((mask | arm)[..., None], 90, 235).astype(np.uint8).repeat(3, 2)
        img[140:170, 150:180] = img[140:170, 221:251] = 200
        answer, _, _ = self.run_on(img, mask=mask | arm, parts={"arm": arm, "body": mask})
        found = answer["mirror"]
        self.assertEqual(found["sure"], "sure")
        self.assertAlmostEqual(np.mean([p[0] for p in found["line"]]), 200, delta=1)
        self.assertEqual([b["part"] for b in found["breaks"]], ["arm"])
        self.assertEqual(answer["parts"]["arm"]["box"], [281, 180, 340, 210])

    def test_an_uneven_thing_has_no_mirror_line(self):
        mask = cv2.fillPoly(np.zeros((400, 400), np.uint8), [np.array([[60, 330], [350, 300], [140, 70]])], 1) > 0
        self.assertNotEqual(mirror.find(np.where(mask[..., None], 90., 235.).repeat(3, 2), mask)["sure"], "sure")

    def marks(self, view, corner, **more):
        at = lambda p: view.project(np.asarray(p, float)[None])[0, :2].tolist()
        up, back = np.array([0, 2., 0]), np.array([0, 0, 2.])
        return at, {"upright": [[at(corner[a]), at(corner[a] + up)] for a in (0, 1, 4, 5)], "along": [[at(corner[a] + back), at(corner[a])] for a in (0, 2, 4, 6)], **more}

    def test_camera_from_marks(self):
        corner = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        view = scenes.View(28, 17, 40, corner, 1000)
        at, clue = self.marks(view, corner)
        clue["pairs"] = {"eye": (at([.7, .5, 1]), at([-.7, .5, 1])), "ear": (at([.3, .9, -.6]), at([-.3, .9, -.6]))}
        got = stand.read(clue, (1000, 1000), unit="eye", miss=2.)
        numbers = got["numbers"]
        self.assertAlmostEqual(numbers["yaw"][0], 28, delta=1)
        self.assertAlmostEqual(numbers["pitch"][0], 17, delta=1)
        self.assertAlmostEqual(numbers["field"][0], 40, delta=2)
        ear, eye = np.array(numbers["at ear left"][0]), np.array(numbers["at eye left"][0])
        np.testing.assert_allclose(np.abs(ear - eye), np.array([.4, .4, 1.6]) / 1.4, atol=.03)

    def test_marks_that_do_not_fix_the_camera_say_so(self):
        img = ellipse_picture((210, 205, 150, 90, 30))
        answer, _, _ = self.run_on(img, {"pairs": {"a": [[100, 100], [300, 110]]}})
        self.assertEqual(answer["camera"]["sure"], "not sure")

    def test_wrong_marks_are_refused(self):
        img = ellipse_picture((210, 205, 150, 90, 30))
        for marks in ({"ringz": {}}, {"count": {"teeth": {}}}, {"thin": {"mast": {"ring": "x"}}}, {"round": {"rim": "across"}}):
            with self.assertRaises(ValueError):
                self.run_on(img, marks)
        answer, _, _ = self.run_on(img, {"rings": {"far off": [[10, 10], [20, 12], [30, 18], [15, 30], [12, 20]]}})
        self.assertEqual(answer["no_ring_there"], ["far off"])

    def test_lens_words(self):
        self.assertIsNone(measure.lens_of("unknown"))
        self.assertEqual(measure.lens_of("30"), (30., 30.))
        self.assertEqual(measure.lens_of("20-40"), (20., 40.))
        json.dumps(measure.num(3.14159))


if __name__ == "__main__":
    unittest.main()
