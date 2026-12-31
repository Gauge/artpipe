"""The crown is measured on the bare head: a shell, a bun or horns above it change nothing."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.refsheet import even_camera
import crown
import six_steps as six

CAMERA = dict(distance_m=5, height_m=1, views={str(int(a)): dict(focal_pixels=3000, axis_column=416, middle_row=608, turn=int(a), tilt_down_degrees=0) for a in six.TURN})


def drawn(*shapes):
    im = Image.new("L", six.SIZE)
    for kind, box in shapes:
        getattr(ImageDraw.Draw(im), kind)(box, fill=255)
    return np.asarray(im) > 127


def save(path, mask):
    Image.fromarray(np.dstack([mask.astype("uint8") * 255] * 4), "RGBA").save(path)


BODY = ("rectangle", (320, 300, 512, 1100))
HEAD = ("ellipse", (346, 160, 486, 330))


class Crown(unittest.TestCase):
    def folder(self, cuts, heads=None, camera=CAMERA):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = Path(temp.name) / "1-sheet"
        d.mkdir()
        six.write(d / "camera.json", camera)
        Image.new("RGB", six.SIZE).save(d / "sheet.png")
        for a, m in cuts.items():
            save(d / f"cut_{a}.png", m)
            Image.new("RGB", six.SIZE).save(d / f"view_{a}.png")
        for a, m in (heads or {}).items():
            save(d / f"head_{a}.png", m)
        return d

    def check(self, d):
        six.check_sheet(d.parent, d)
        return six.crowns(d, six.camera(d))

    def test_a_plain_figure_is_measured_as_before(self):
        body = drawn(BODY, HEAD)
        found = self.check(self.folder({a: body for a in six.ANGLES}))
        self.assertEqual({round(v, 4) for v in found.values()}, {round(six.height(CAMERA, "000", 160), 4)})

    def test_a_shell_above_the_head_does_not_count(self):
        shell = lambda top: ("ellipse", (250, top, 582, 700))
        cuts = {a: drawn(BODY, HEAD, shell(top)) for a, top in zip(six.ANGLES, (60, 100, 60, 100))}      # it leans, so its top differs
        with self.assertRaisesRegex(six.Fault, "run crown.py first"):
            self.check(self.folder(cuts))
        head = drawn(HEAD)
        found = self.check(self.folder(cuts, {a: head for a in ("000", "090", "270")}))      # from behind the shell hides it
        self.assertEqual(sorted(found), ["000", "090", "270"])
        self.assertAlmostEqual(found["000"], six.height(CAMERA, "000", 160))
        with self.assertRaisesRegex(six.Fault, "one more view"):
            self.check(self.folder(cuts, {"000": head}))
        with self.assertRaisesRegex(six.Fault, "outside the figure"):
            self.check(self.folder(cuts, {"000": head, "090": np.roll(head, 300, 1)}))

    def test_a_wrong_camera_is_still_found_on_the_head(self):
        camera = json.loads(json.dumps(CAMERA))
        camera["views"]["90"]["middle_row"] += 27
        body, head = drawn(BODY, HEAD), drawn(HEAD)
        with self.assertRaisesRegex(six.Fault, "crown at different heights"):
            self.check(self.folder({a: body for a in six.ANGLES}, {a: head for a in six.ANGLES}, camera))

    def test_a_head_before_the_body_is_measured_at_its_own_distance(self):
        """An animal's head hangs forward: seen from above it stands lower in front than from the side."""
        camera = json.loads(json.dumps(CAMERA))
        for v in camera["views"].values():
            v.update(tilt_down_degrees=2, focal_pixels=2500)
        body, heads = drawn(("rectangle", (100, 100, 732, 1100))), {}
        for a in ("000", "090", "270"):
            x, y = six.project(camera, a, (0, 1.7, .35))
            heads[a] = drawn(("ellipse", (x - 60, y, x + 60, y + 150)))
        found = self.check(self.folder({a: body for a in six.ANGLES}, heads, camera))
        self.assertLess(max(abs(v - 1.7) for v in found.values()), .003)

    def test_the_sheet_camera_is_set_from_the_head(self):
        """Horns stand behind the head and higher: the given height is that of the head, in every view that shows it."""
        cuts, heads = {}, {}
        for a, x, top in (("0", 416, 60), ("90", 470, 60), ("180", 416, 60), ("270", 362, 60)):
            cuts[a] = drawn(("rectangle", (320, 400, 512, 1100)), HEAD, ("rectangle", (x - 20, top, x + 20, 420)))
            if a != "180":
                heads[a] = drawn(HEAD)
        cam = dict(height_m=.9, distance_m=4.7, picture_size=list(six.SIZE), views={a: dict(turn=int(a), tilt_down_degrees=0, axis_column=416) for a in cuts})
        new = even_camera.calibrate(cam, {a: (60, 1100) for a in cuts}, cuts, 1.8, heads)
        found = even_camera.crowns(new, cuts, heads)
        self.assertEqual(sorted(found), ["0", "270", "90"])
        self.assertLess(max(abs(v - 1.8) for v in found.values()), .003)
        self.assertGreater(even_camera.metres(new, new["views"]["0"], 60), 1.9)
        self.assertEqual(new["views"]["180"]["focal_pixels"], new["views"]["0"]["focal_pixels"])

    def test_horns_hats_buns_and_hair_are_taken_off_the_mask(self):
        figure = np.ones(six.SIZE[::-1], bool)
        top = lambda m: int(np.flatnonzero(m.any(1))[0])
        skull = drawn(HEAD)
        self.assertLessEqual(abs(top(crown.bare({"head": skull}, figure)) - 160), 1)
        horns = drawn(("ellipse", (300, 110, 380, 230)), ("ellipse", (452, 110, 532, 230)))
        self.assertLessEqual(abs(top(crown.bare({"head": skull | horns, "horns": horns}, figure)) - 160), 2)
        spike = drawn(("rectangle", (410, 90, 424, 200)))
        self.assertLessEqual(abs(top(crown.bare({"head": skull | spike}, figure)) - 160), 1)
        hair = drawn(("ellipse", (334, 147, 498, 270)), ("ellipse", (390, 80, 442, 155)))      # close hair with a bun
        face = skull & ~drawn(("rectangle", (300, 0, 532, 215)))
        found = crown.bare({"head": face | hair, "hair": hair & ~face}, figure)
        self.assertLessEqual(abs(top(found) - 160), 3)
        speck = drawn(("rectangle", (410, 100, 420, 110)), ("rectangle", (400, 140, 430, 146)))      # places the hair label left out
        self.assertEqual(top(crown.bare({"head": face | hair, "hair": hair & ~face & ~speck}, figure)), top(found))
        self.assertFalse(crown.bare({"horns": horns}, figure).any())

    def test_hair_down_to_the_waist_changes_nothing(self):
        figure = np.ones(six.SIZE[::-1], bool)
        face, short = drawn(("rectangle", (366, 215, 466, 320))), drawn(("ellipse", (334, 147, 498, 340)))
        long = short | drawn(("rectangle", (340, 240, 492, 640)))
        look = lambda hair, seen: {"head": hair | seen, "hair": hair & ~seen}
        none = np.zeros_like(face)
        views = {"000": look(short, face), "090": look(long, face), "180": look(long, none), "270": look(long, face)}
        found = crown.heads(views, {a: figure for a in views})
        self.assertEqual(sorted(found), ["000", "090", "180", "270"])
        tops = [int(np.flatnonzero(m.any(1))[0]) for m in found.values()]
        self.assertLessEqual(max(tops) - min(tops), 2)

    def test_a_forehead_that_runs_under_a_horn_keeps_its_top(self):
        """From the side a horn cuts the skull to a wedge, and the muzzle makes the head long."""
        figure = np.ones(six.SIZE[::-1], bool)
        head = drawn(("ellipse", (400, 160, 540, 320)), ("rectangle", (290, 240, 470, 310)))
        horn = drawn(("ellipse", (455, 130, 600, 290)))
        coil = horn & ~drawn(("ellipse", (490, 175, 560, 245)))      # a horn that winds round a hole
        for horn in (horn, coil):
            found = crown.bare({"head": head & ~drawn(("ellipse", (455, 130, 600, 290))), "horns": horn}, figure)
            self.assertLessEqual(abs(int(np.flatnonzero(found.any(1))[0]) - 160), 3)
            self.assertFalse((found & horn).any())

    def test_a_sliver_of_head_is_no_view_of_it(self):
        figure = np.ones(six.SIZE[::-1], bool)
        found = {"000": {"head": drawn(HEAD)}, "180": {"head": drawn(("ellipse", (300, 200, 330, 250)))}}
        self.assertEqual(list(crown.heads(found, {a: figure for a in found})), ["000"])


if __name__ == "__main__":
    unittest.main()
