"""Inspection of very large pictures: bounded memory, and the verdicts of normal pictures left as they were."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from checks import colour, figure  # noqa: E402
import inspect_checks as ic  # noqa: E402
import refbrief_image as ri  # noqa: E402
import refset_turnangle as rt  # noqa: E402
import visual_review  # noqa: E402

STORE = ROOT / "eval/artpipe/shipset/store"
RECORD = ROOT / "eval/artpipe/inspect_verdicts.json"

# One process holds the picture and a reference and runs every check that needs no model.
MEASURE = """
import re, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "tools/artpipe")
import inspect_checks as ic
side, folder = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(0)
paths = []
for name, colour in (("one", (200, 60, 40)), ("two", (60, 90, 200))):
    a = np.full((side, side, 3), 240, np.uint8)
    y0, y1, x0, x1 = side // 10, side * 9 // 10, side * 3 // 10, side * 7 // 10
    a[y0:y1, x0:x1] = colour
    a[y0:y1, x0:x1] += rng.integers(0, 40, (y1 - y0, x1 - x0, 3), np.uint8)
    paths.append(f"{folder}/{name}.png")
    Image.fromarray(a).save(paths[-1], compress_level=0)
    del a
result = ic.inspect_images(paths[:1], ref=paths[1], checks=[sys.argv[3]])
assert len(result["checks"]) == 4 and not result["pass"], result
# Not ru_maxrss: a started process takes over the peak of the one that starts it, here a test worker of any size.
print(int(re.search(r"VmHWM:\\s+(\\d+)", open("/proc/self/status").read())[1]) // 1024)
"""


def verdicts(name):
    """The parts of a report that decide or explain a verdict."""
    info = ic.Context().load_image(STORE / name)
    basics, figures = ic.check_basics(info), ic.check_figures(info)
    palette, seams = ic.check_palette(info), ic.check_seams(info)
    return {
        "pass": {"basics": basics["pass"], "figures": figures["pass"], "palette": palette["pass"], "seams": seams["pass"]},
        "why": [r["why"] for r in (basics, figures, seams)],
        "background": info["bg_kind"], "box": info["box_norm"], "touches": basics["touches"],
        "figures": [figures["count"], len(figures["others"]), figures["split_ok"]],
        "colours": [s["hex"] for s in palette["swatches"]],
        "numbers": [basics["sharpness"], basics["laplacian"], basics["colour_cast"], seams["seam"],
                    seams["speck_px"], seams["halo"], *(basics["qa"][k] for k in sorted(basics["qa"]))],
    }


class LargePictures(unittest.TestCase):
    @staticmethod
    def scratch():
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def peak(self, side, checks):
        with tempfile.TemporaryDirectory(dir=self.scratch()) as folder:
            run = subprocess.run([sys.executable, "-c", MEASURE, str(side), folder, checks], cwd=ROOT,
                                 capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        return int(run.stdout.split()[-1])

    def test_a_picture_and_its_reference_at_8192_pixels_stay_under_4_gb(self):
        self.assertLess(self.peak(8192, "basics,figures,palette,seams"), 4096)

    def test_checks_against_a_reference_need_a_quarter_of_that_at_4096_pixels(self):
        self.assertLess(self.peak(4096, "feet,diff,poseagree,rotation"), 1400)

    def test_watermark_panels_are_capped_and_normal_pictures_go_unscaled(self):
        with patch.object(Image, "open") as load:
            load.return_value.__enter__.return_value = Image.new("RGB", (8192, 8192))
            big = visual_review.panels("big.png")
            load.return_value.__enter__.return_value = Image.new("RGB", (1536, 864))
            normal = visual_review.panels("normal.png")
        self.assertEqual([p.size for p in big], [(1024, 1024)] + [(511, 511)] * 4)
        self.assertEqual([p.size for p in normal], [(1536, 864)] + [(277, 156)] * 4)


class SameVerdicts(unittest.TestCase):
    def test_twenty_pictures_keep_their_recorded_verdicts(self):
        recorded = json.loads(RECORD.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(recorded), 20)
        for name, want in recorded.items():
            with self.subTest(name):
                got = json.loads(json.dumps(verdicts(name)))
                np.testing.assert_allclose(got.pop("numbers"), want.pop("numbers"), rtol=.01, atol=.002)
                self.assertEqual(got, want)


class SharedHelpers(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(3).integers(0, 256, (90, 70, 3), np.uint8)

    def test_one_flood_gives_the_figure_and_the_sheet_background(self):
        sheet = np.full((120, 120, 3), 90, np.uint8)
        sheet[10:110, 10:110] = 245   # a paper sheet on a darker mat
        sheet[40:80, 45:70] = (160, 40, 30)
        clear = np.dstack([sheet, np.where(sheet[..., 1] == 40, 255, 0).astype(np.uint8)])
        for picture in (sheet, clear, self.rgb):
            mask, background = figure.figure_and_background(picture)
            np.testing.assert_array_equal(mask, figure.figure_mask(picture))
            self.assertEqual(background, figure.foreground(picture)[1])

    def test_bands_and_distinct_colours_give_the_whole_picture_result(self):
        whole = colour.srgb_to_lab(self.rgb), colour.srgb_to_oklab(self.rgb), colour.delta_e(self.rgb, self.rgb[:, ::-1])
        with patch.object(colour, "BAND_PIXELS", 256):
            np.testing.assert_allclose(colour.srgb_to_lab(self.rgb), whole[0], atol=1e-10)
            np.testing.assert_allclose(colour.srgb_to_oklab(self.rgb), whole[1], atol=1e-12)
            np.testing.assert_allclose(colour.delta_e(self.rgb, self.rgb[:, ::-1]), whole[2], atol=1e-9)
            np.testing.assert_allclose(colour.by_colour(colour.srgb_to_lab, self.rgb), whole[0], atol=1e-10)
            low, light = colour.by_colour(lambda p: (p.max(-1) < 99, colour.srgb_to_lab(p)[..., 0]), self.rgb)
            # One bright pixel in the last band decides how every band of a float picture is read.
            unit = np.full((40, 40, 3), .5)
            unit[-1, -1] = 200
            np.testing.assert_allclose(colour.srgb_to_lab(unit)[0, 0], colour.srgb_to_lab(unit, scale="byte")[0, 0])
        np.testing.assert_array_equal(low, self.rgb.max(-1) < 99)
        np.testing.assert_allclose(light, whole[0][..., 0], atol=1e-10)

    def test_growing_and_shrinking_match_scipy_at_the_frame(self):
        mask = self.rgb[..., 0] > 200
        mask[:9, :9] = True
        for steps in (1, 3, 8):
            np.testing.assert_array_equal(figure.grow(mask, steps), ndimage.binary_dilation(mask, iterations=steps))
            np.testing.assert_array_equal(figure.shrink(~mask, steps), ndimage.binary_erosion(~mask, iterations=steps))

    def test_large_selections_are_measured_on_an_even_spread(self):
        np.testing.assert_array_equal(figure.sample(np.arange(10), 10), np.arange(10))
        np.testing.assert_array_equal(figure.sample(np.arange(10), 4), [0, 3, 6, 9])
        rgb = np.full((40, 50, 3), (250, 240, 235), np.uint8)
        whole = ri.colour_cast(rgb, np.ones((40, 50), bool))
        with patch.object(ri, "sample", lambda pixels: figure.sample(pixels, 500)):
            self.assertEqual(ri.colour_cast(rgb, np.ones((40, 50), bool)), whole)

    def test_a_split_shares_one_label_image_and_cuts_a_bridge(self):
        mask = np.zeros((100, 120), bool)
        mask[10:90, 10:40] = mask[10:90, 60:90] = mask[50, 40:60] = True
        mask[5:8, 100:110] = True
        parts = ri.split_figures(mask)
        one, two = parts["figures"]
        self.assertIs(one.lab, two.lab)
        self.assertNotIn("mask", one)
        self.assertEqual([p["area"] for p in parts["others"]], [30])
        self.assertEqual([int(p["mask"].sum()) for p in (one, two)], [one["area"], two["area"]])
        self.assertEqual((one["box"][0], two["box"][2]), (10, 90))
        self.assertFalse((one["mask"] & two["mask"]).any())
        self.assertEqual(ri.split_checks(mask, parts["figures"]), ri.split_checks(mask, [p["mask"] for p in parts["figures"]]))

    def test_mirror_overlap_counts_match_flipped_masks(self):
        mask = cv2.GaussianBlur(np.random.default_rng(5).random((60, 81)), (9, 9), 0) > .5
        best = 0, 0
        for x2 in range(50, 111):
            overlap = sum(int((mask[:, x] & mask[:, x2 - x]).sum()) for x in range(81) if 0 <= x2 - x < 81)
            best = max(best, (overlap / (2 * mask.sum() - overlap), -x2))
        self.assertEqual(rt.mirror_iou(mask, 25, 55), (best[0], -best[1] / 2))


if __name__ == "__main__":
    unittest.main()
