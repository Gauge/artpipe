"""Planted defects in drawn views, and the redraw that answers them."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import multiview
import view_check

NAMES = ["front", "left", "back", "right"]
WOOD, STEEL = (190, 140, 70), (70, 80, 130)


def view(handle=WOOD, head=STEEL, loose=0, shift=0, side=192):
    """A tool on the grey ground the worker paints: a handle and a head, with optional broken-off bars."""
    image = Image.new("RGBA", (side, side), (128, 128, 128, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((88 + shift, 24, 104 + shift, 110), fill=handle)
    draw.rectangle((56 + shift, 110, 136 + shift, 140), fill=head)
    for i in range(loose):
        draw.rectangle((60 + 30 * i, 150, 76 + 30 * i, 156), fill=head)
    return image


def arrays(*images):
    return [np.asarray(i) for i in images]


class ViewCheckTests(unittest.TestCase):
    def check(self, *images, source=None):
        return view_check.inspect(np.asarray(source or view()), arrays(*images), NAMES[:len(images)])

    def test_clean_views_pass(self):
        found = self.check(view(), view(), view(), view())
        self.assertTrue(found["ok"])
        self.assertGreater(found["margin"], 0.1)
        self.assertFalse(view_check.warnings(found, 1))

    def test_broken_off_pieces_and_a_cut_subject_are_named(self):
        found = self.check(view(), view(loose=2), view(shift=60))
        self.assertEqual((found["loose"], found["cut_off"], found["ok"]), ({"left": 2}, ["back"], False))
        said = " ".join(view_check.warnings(found, 3))
        self.assertIn("left", said)
        self.assertIn("after 3 tries", said)

    def test_a_source_in_two_parts_may_stay_in_two_parts(self):
        self.assertTrue(self.check(view(loose=1), view(loose=1), source=view(loose=1))["ok"])
        self.assertFalse(self.check(view(loose=2), source=view(loose=1))["ok"])

    def test_a_hairline_gap_counts_as_broken(self):
        image = view()
        ImageDraw.Draw(image).line((80, 118, 80, 140), fill=(128, 128, 128, 255), width=1)
        ImageDraw.Draw(image).line((56, 118, 80, 118), fill=(128, 128, 128, 255), width=1)
        self.assertEqual(self.check(image)["loose"], {"front": 1})

    def test_changed_material_is_measured_but_does_not_cost_a_try(self):
        found = self.check(view(), view(), view(handle=STEEL))
        self.assertTrue(found["ok"])
        self.assertLess(found["colour_change"]["left"], 0.02)
        self.assertGreater(found["colour_change"]["back"], view_check.DRIFT)
        self.assertIn("prompt", " ".join(view_check.warnings(found, 1)))

    def test_darker_side_is_no_colour_change(self):
        shade = lambda c: tuple(int(v * .85) for v in c)
        self.assertLess(self.check(view(), view(shade(WOOD), shade(STEEL)))["colour_change"]["left"], view_check.DRIFT)


class RedrawTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "in.png"
        cut = np.asarray(view()).copy()
        cut[(cut[..., :3] == 128).all(axis=2)] = 0
        Image.fromarray(cut).save(self.source)
        self.asked = []

    def draw(self, sets, **job):
        """Run the block with one list of views, or an error, for each try."""
        left = list(sets)

        def generate(options, source, dest):
            self.asked.append((options["seed"], options["reference_share"]))
            images = left.pop(0)
            if isinstance(images, Exception):
                raise images
            (dest / "frames").mkdir()
            for i, image in enumerate(images):
                image.resize((256, 256), Image.Resampling.NEAREST).save(dest / f"frames/{i:04d}.png")
            return {"inference_seconds": 1}

        dest = self.root / "out"
        dest.mkdir()
        job = dict(kind="multiview", input=str(self.source), resolution=256, seed=17, views=2, **job)
        with mock.patch.object(multiview, "_generate", side_effect=generate), \
                mock.patch.object(multiview.profiles, "model_id", return_value="sdxl"):
            out = multiview.multiview(job, dest, Path, None)
        self.assertFalse(left)
        return json.loads(out.read_text()), dest

    def test_a_good_set_is_drawn_once(self):
        doc, dest = self.draw([[view(), view()]])
        self.assertEqual((doc["check"]["kept_try"], doc["check"]["ok"], multiview.warnings(dest)), (1, True, []))
        self.assertFalse((dest / "tries").exists())

    def test_a_cut_subject_is_drawn_again_smaller_with_another_seed(self):
        doc, dest = self.draw([[view(), view(shift=60)], [view(), view()]])
        (seed, share), (again, smaller) = self.asked
        self.assertNotEqual(seed, again)
        self.assertLess(smaller, share)
        self.assertEqual((doc["check"]["kept_try"], doc["generation"]["seed"]), (2, again))
        self.assertTrue((dest / "tries/1/frames/0001.png").is_file())
        self.assertEqual(len(list((dest / "frames").iterdir())), 2)

    def test_the_best_of_three_is_kept_and_the_rest_is_said(self):
        doc, dest = self.draw([[view(loose=2), view(loose=2)], [view(), view(loose=1)], [view(loose=1), view(loose=1)]])
        self.assertEqual((doc["check"]["kept_try"], doc["check"]["ok"]), (2, False))
        self.assertIn("Loose pieces in back after 3 tries", multiview.warnings(dest)[0])

    def test_tries_one_never_redraws(self):
        self.assertFalse(self.draw([[view(loose=1), view()]], tries=1)[0]["check"]["ok"])

    def test_a_failed_redraw_keeps_the_finished_one(self):
        doc, _ = self.draw([[view(), view(loose=1)], RuntimeError("no memory")])
        self.assertEqual(doc["check"]["kept_try"], 1)
        self.assertIn("no memory", doc["check"]["warnings"][-1])

    def test_bad_tries_are_refused(self):
        for tries in (0, 4, True, "2"):
            with self.subTest(tries=tries), self.assertRaisesRegex(ValueError, "tries"):
                multiview.validate({"input": "a.png", "tries": tries})


if __name__ == "__main__":
    unittest.main()
