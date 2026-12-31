"""The rim walk is a review image made from finished cutout pixels."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.cutout import plan, run
from cutout_review import LINES, PAGES, WHOLE, _stroke_cues, cut_line, render, review_note, unlike


class RimReviewTests(unittest.TestCase):
    def test_opt_in_composites_at_two_times_and_preserves_cutout(self):
        options = {"kind": "cutout", "engine": "alpha", "input": "input.png", "despill": False}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = np.zeros((69, 84, 4), np.uint8)
            fixture[10:40, 20:50] = (140, 70, 20, 255)
            fixture[40, 20:50] = (204, 142, 100, 128)
            Image.fromarray(fixture).save(root / "input.png")
            plain, review = root / "plain", root / "review"
            plain.mkdir()
            review.mkdir()
            with_review = {**options, "rim_walk": True}
            run.run(options, plain, root.joinpath, None)
            run.run(with_review, review, root.joinpath, None)
            self.assertNotIn(PAGES[0], plan.outputs(options))
            self.assertTrue(plan.outputs(with_review)[PAGES[0]]["optional"])
            self.assertEqual({p.name for p in review.iterdir()} - {p.name for p in plain.iterdir()}, {WHOLE, PAGES[0]})
            for path in plain.iterdir():
                if path.name != "cutout.json":
                    self.assertEqual(path.read_bytes(), (review / path.name).read_bytes(), path.name)
            self.assertEqual({"look_first_failed"}, set(json.loads((review / "cutout.json").read_text())) ^ set(json.loads((plain / "cutout.json").read_text())))
            self.assertEqual(json.loads((review / "cutout.json").read_text())["size"], [84, 69])
            with Image.open(review / PAGES[0]) as sheet:
                # Source, the cut on the source, then pale, dark and magenta. Every picture pixel occupies 2×2.
                for k, ground in enumerate(((236, 232, 220), (30, 30, 30), (255, 0, 255)), 2):
                    x = k*(84*2+6)
                    self.assertEqual(sheet.getpixel((x, 28)), ground)
                    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                        self.assertEqual(sheet.getpixel((x+40+dx, 48+dy)), (140, 70, 20))

    def test_walk_uses_six_pages_and_names_omitted_crops(self):
        source = Image.new("RGBA", (1152, 672), (70, 78, 88, 255))
        # Every 144 x 96 tile has a small cutout.
        cut = Image.new("RGBA", source.size)
        for y in range(0, cut.height, 96):
            for x in range(0, cut.width, 144):
                cut.paste((50, 45, 40, 255), (x + 30, y + 30, x + 40, y + 40))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            render(source, cut, root)
            self.assertEqual(set(p.name for p in root.iterdir()), {WHOLE, *PAGES[:6]})
            self.assertIn("rim-walk.png through rim-walk-6.png", review_note(root))
            self.assertIn("left out 8 outline crops", review_note(root))

    def test_the_whole_cutout_stands_on_a_colour_the_picture_does_not_have(self):
        source = Image.new("RGBA", (300, 200), (40, 80, 255, 255))
        source.paste((250, 40, 250, 255), (150, 0, 300, 200))
        cut = Image.new("RGBA", source.size)
        cut.paste((120, 60, 20, 255), (50, 50, 250, 150))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            render(source, cut, root)
            with Image.open(root / WHOLE) as whole:
                self.assertEqual((cut.size, (120, 60, 20)), (whole.size, whole.getpixel((100, 100))))
                ground = whole.getpixel((0, 0))
            self.assertIn(ground, [tuple(int(v) for v in line) for line in LINES])
            self.assertNotIn(ground, [(40, 80, 255), (255, 0, 255)])
            self.assertIn(WHOLE, review_note(root))

    def test_the_cut_is_drawn_just_outside_what_is_kept(self):
        # A dark board, darker shadow beside it that was kept, and dark ground.
        source = np.full((60, 90, 3), 26, np.uint8)
        source[:, 30:36], source[:, 36:] = 6, 42
        inside = np.zeros((60, 90), bool)
        inside[:, :36] = True
        panel = cut_line(source, inside)
        self.assertEqual((120, 180, 3), panel.shape)
        line = (panel[:, :, None] == LINES).all(axis=3).any(axis=2)
        self.assertTrue(line[:, 72].all())                      # one pixel of the enlarged picture
        self.assertEqual(120, np.count_nonzero(line))
        board, shadow, ground = (int(panel[60, x, 0]) for x in (20, 66, 120))
        self.assertGreater(board - shadow, 40)                  # 20 levels apart in the source
        self.assertGreater(ground - shadow, 60)

    def test_the_ground_is_far_from_every_colour_that_covers_more_than_a_trace(self):
        import cutout_wand

        pure = np.full((256, 256, 3), LINES[0], np.uint8)
        for i, colour in enumerate(LINES[1:]):
            pure[8:16, 20 * i:20 * i + 8] = colour
        rainbow = np.asarray(Image.merge("HSV", [Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (256, 1))),
                                                 *[Image.new("L", (256, 256), 255)] * 2]).convert("RGB"))
        all_six = LINES.repeat(40, 0)[None].repeat(60, 0)
        for name, picture in (("one", pure), ("rainbow", rainbow), ("six", all_six)):
            with self.subTest(name):
                chosen = cutout_wand.lab_of(unlike(picture, .001)[None, None])[0, 0]
                self.assertLess((np.linalg.norm(cutout_wand.lab_of(picture) - chosen, axis=2) < 20).mean(), .001)

    def test_a_slit_of_one_or_two_pixels_still_shows(self):
        source = np.full((40, 60, 3), 150, np.uint8)
        for slit in (np.s_[10:30, 20:21], np.s_[10:11, 20:40], np.s_[10:30, 20:22], np.s_[10:12, 20:40], np.s_[10:11, 20:21]):
            inside = np.ones((40, 60), bool)
            inside[slit] = False
            line = (cut_line(source, inside)[:, :, None] == LINES).all(axis=3).any(axis=2)
            large = inside.repeat(2, 0).repeat(2, 1)
            with self.subTest(slit=slit):
                self.assertFalse((line & large).any())
                shown = (~line & ~large).reshape(40, 2, 60, 2).any(axis=(1, 3))[slit]
                self.assertTrue(shown[1:-1, :].all() if shown.shape[0] > 2 else shown[:, 1:-1].all() if shown.shape[1] > 2 else shown.any())
                self.assertTrue(line.any())

    def test_the_line_has_a_colour_the_crop_does_not_have(self):
        inside = np.zeros((40, 60), bool)
        inside[10:30, 10:50] = True
        for colour in LINES:
            source = np.full((40, 60, 3), 200, np.uint8)
            source[:, 30:] = colour
            drawn = cut_line(source, inside)[19:21, 100]
            self.assertFalse((drawn == colour).all())
            self.assertTrue((LINES == drawn[0]).all(axis=1).any())

    def test_a_bright_crop_keeps_its_tones_and_a_crop_without_a_cut_has_no_line(self):
        source = np.random.default_rng(1).integers(170, 230, (40, 60, 3), np.uint8)
        empty = np.zeros((40, 60), bool)
        np.testing.assert_array_equal(cut_line(source, empty), source.repeat(2, 0).repeat(2, 1))

    def test_source_line_running_through_the_outline_gets_a_cue(self):
        source = np.full((40, 60, 4), 255, np.uint8)
        inside = np.zeros((40, 60), bool)
        inside[6:34, 10:31] = True
        source[20, 18:49, :3] = 40
        cues = _stroke_cues(source, inside)
        self.assertTrue(cues[20, 34])
        self.assertFalse(cues[4:15].any())

    def test_opaque_no_page_and_retry_clears_stale_pages(self):
        import cutout

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dest = root / "out"
            dest.mkdir()
            Image.new("RGBA", (96, 64), (120, 80, 30, 255)).save(root / "input.png")
            step = {"kind": "cutout", "engine": "alpha", "input": "input.png", "despill": False}
            for rim_walk in (True, False):
                for name in PAGES:
                    (dest / name).touch()
                run.run({**step, "rim_walk": rim_walk}, dest, root.joinpath, None)
                self.assertFalse(any((dest / name).exists() for name in PAGES))
                self.assertEqual(cutout.warnings(dest, rim_walk=rim_walk), [
                    "Rim walk has no page because the cutout is fully opaque."
                ] if rim_walk else [])

    def test_source_cutout_and_drop_line_share_all_eight_orientations(self):
        from PIL import ImageOps

        picture = Image.new("RGBA", (42, 31))
        picture.paste((120, 70, 20, 255), (7, 4, 25, 23))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for turn in range(1, 9):
                with self.subTest(orientation=turn):
                    dest, edited = root / f"out-{turn}", root / f"edited-{turn}"
                    dest.mkdir()
                    edited.mkdir()
                    exif = picture.getexif()
                    exif[274] = turn
                    picture.save(root / "input.png", exif=exif)
                    with Image.open(root / "input.png") as im:
                        turned = ImageOps.exif_transpose(im)
                    step = {"kind": "cutout", "engine": "alpha", "input": "input.png", "despill": False}
                    primary = run.run({**step, "rim_walk": True}, dest, root.joinpath, None)
                    with Image.open(primary) as output:
                        self.assertEqual(output.tobytes(), turned.tobytes())
                    y, x = np.argwhere(np.asarray(turned.getchannel("A")) > 0)[0]
                    with Image.open(dest / PAGES[0]) as sheet:
                        self.assertEqual(sheet.getpixel((int(x)*2, int(y)*2 + 28)), (120, 70, 20))
                    # A default run does not save the source beside an imported alpha.
                    # The follow-up must orient the supplied source before fitting.
                    coords = [int(x) + 1, int(y) + 1]
                    line = {"drop": True, "line": [coords, [coords[0] + 1, coords[1]]], "width": 1}
                    result = run.run({**step, "input": str(primary), "opinion_source": "input.png",
                                      "places": [line], "hard_alpha": True}, edited, root.joinpath, None)
                    with Image.open(result) as output:
                        expected = turned.copy()
                        for spot in line["line"]:
                            expected.putpixel(tuple(spot), (0, 0, 0, 0))
                        self.assertEqual(output.tobytes(), expected.tobytes())
