import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import face_find


def points(centre=(200, 180), apart=80, tilt=0., mouth=.9, score=.9):
    """The 28 points of a frontal face: eyes, nose, mouth and chin at common distances."""
    rows = [(-.9, .1), (-.6, .9), (0, 1.35), (.6, .9), (.9, .1),
            (-.8, -.35), (-.5, -.45), (-.2, -.4), (.2, -.4), (.5, -.45), (.8, -.35),
            *[(-.5 + .1 * dx, .05 * dy) for dx, dy in ((-1, 0), (-1, -1), (1, -1), (1, 0), (1, 1), (-1, 1))],
            *[(.5 + .1 * dx, .05 * dy) for dx, dy in ((-1, 0), (-1, -1), (1, -1), (1, 0), (1, 1), (-1, 1))],
            (0, .5), (-.3, .9), (0, .88), (.3, .9), (0, .94)]
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    out = [[centre[0] + apart * (x * c - y * s), centre[1] + apart * (x * s + y * c), score] for x, y in rows]
    for row in out[24:]:
        row[2] = mouth
    return out


class FaceFindTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "picture.png"
        Image.new("RGB", (400, 400), "white").save(self.path)

    def find(self, rows=(), masks=None, **options):
        self.words = 0

        def segmenter(path, priority):
            self.words += 1
            if masks is None:
                raise FileNotFoundError("no SAM 3")
            return masks
        return face_find.find(self.path, reader=lambda path: rows, segmenter=segmenter, **options)

    def near(self, a, b, by=2.):
        self.assertLess(math.dist(a, b), by, (a, b))

    def test_a_face_is_read_with_its_tilt_and_needs_no_words(self):
        for tilt in (0, -20, 30):
            with self.subTest(tilt=tilt):
                found = self.find([points(tilt=tilt)])
                face = found["faces"][0]
                t = math.radians(tilt)
                self.near(face["mouth"], (200 - 72 * math.sin(t), 180 + 72 * math.cos(t)))
                self.assertAlmostEqual(face["angle"], tilt, delta=1)
                self.assertAlmostEqual(face["width"], 48, delta=1)
                self.assertEqual((face["kind"], face["mouth_by"], self.words), ("person", "points", 0))
                self.assertTrue(face_find.holds(face, face["mouth"]))

    def test_a_face_without_a_mouth_gets_its_place_between_nose_and_chin(self):
        face = self.find([points(mouth=.35)])["faces"][0]
        self.assertEqual(face["mouth_by"], "between nose and chin")
        self.near(face["mouth"], (200, 180 + 80 * .925))

    def test_weak_or_scrambled_points_are_no_face(self):
        upside = points()
        upside[2][1] = 100          # a chin above the eyes
        found = self.find([points(score=.3, mouth=.3), upside])
        self.assertEqual(found["faces"], [])
        self.assertIn("no SAM 3", found["missing"]["words"])

    def test_the_largest_face_leads_unless_a_point_names_another(self):
        big, small = points((250, 180), 80), points((70, 100), 30)
        self.near(self.find([small, big])["faces"][0]["mouth"], (250, 252))
        self.near(self.find([small, big], near=(70, 125))["faces"][0]["mouth"], (70, 127))

    def creature(self, *shapes):
        y, x = np.mgrid[:400, :400]
        spot = lambda cx, cy, rx, ry: ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1  # noqa: E731
        parts = {"face": spot(200, 200, 120, 130), "eye": spot(150, 160, 14, 14) | spot(250, 160, 14, 14),
                 "nose": spot(200, 215, 18, 12), "mouth": spot(200, 260, 40, 5)}
        return {name: parts[name] for name in shapes}

    def test_words_find_the_mouth_of_a_creature(self):
        face = self.find(masks=self.creature("face", "eye", "nose", "mouth"))["faces"][0]
        self.near(face["mouth"], (200, 260), 4)
        self.assertEqual((face["kind"], face["found_by"], face["mouth_by"]), ("other", "words", "words"))
        self.assertAlmostEqual(face["width"], 77, delta=5)

    def test_a_creature_without_a_mouth_gets_one_below_its_nose_or_eyes(self):
        for shapes, by in ((("face", "eye", "nose"), "below the nose"), (("face", "eye"), "below the eyes")):
            with self.subTest(by=by):
                face = self.find(masks=self.creature(*shapes))["faces"][0]
                self.assertEqual(face["mouth_by"], by)
                self.assertTrue(face_find.holds(face, face["mouth"]))
                self.assertAlmostEqual(face["mouth"][0], 200, delta=3)
                self.assertGreater(face["mouth"][1], 180 if by == "below the eyes" else 227)

    def test_a_moustache_is_no_mouth_and_the_lips_lie_below_it(self):
        masks = self.creature("face", "eye", "nose")
        y, x = np.mgrid[:400, :400]
        masks["moustache"] = masks["mouth"] = ((x - 200) / 60) ** 2 + ((y - 245) / 14) ** 2 < 1
        face = self.find(masks=masks)["faces"][0]
        self.assertEqual(face["mouth_by"], "below the moustache")
        self.assertTrue(259 < face["mouth"][1] < 300, face["mouth"])

    def test_no_eyes_is_no_face(self):
        self.assertEqual(self.find(masks=self.creature("face", "mouth"))["faces"], [])

    def test_a_small_head_is_searched_again_enlarged(self):
        Image.new("RGB", (1200, 700), "white").save(self.path)
        head = np.zeros((700, 1200), bool)
        head[300:340, 800:832] = True                       # 32 x 40 pixels: the cut is 80 wide, 9.6 times enlarged
        k, seen = 768 / 80, []

        def reader(path):
            with Image.open(path) as im:
                seen.append(im.size)
            return [points(centre=(384, 340), apart=12 * k)] if im.size == (768, 768) else []
        face, = face_find.find(self.path, reader=reader, segmenter=lambda path, priority: {"head": head})["faces"]
        self.assertEqual(seen, [(1200, 700), (768, 768)])
        self.near(face["eyes"][0], (816 - 6, 280 + 340 / k), .6)
        self.near(face["mouth"], (815.5, 280 + 340 / k + .9 * 12), 1)
        self.assertAlmostEqual(face["eyes_apart"], 12, delta=.2)
        self.assertTrue(face_find.holds(face, face["mouth"]))
        head[100:600, 300:900] = True                       # a large head is not searched twice
        seen.clear()
        self.assertEqual(face_find.find(self.path, reader=reader, segmenter=lambda path, priority: {"head": head})["faces"], [])
        self.assertEqual(len(seen), 1)

    def test_a_missing_finder_is_named_and_words_can_be_left_out(self):
        def reader(path):
            raise FileNotFoundError("not installed")
        found = face_find.find(self.path, words=False, reader=reader, segmenter=lambda *a: self.fail("the card was asked"))
        self.assertEqual((found["faces"], found["missing"]), ([], {"points": "not installed"}))


if __name__ == "__main__":
    unittest.main()
