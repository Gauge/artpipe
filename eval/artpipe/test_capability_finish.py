"""The finish step: every strength is the caller's, and nothing named changes nothing."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import registry  # noqa: E402
from capabilities.finish import run as finish  # noqa: E402


def picture(alpha=False):
    y, x = np.mgrid[0:96, 0:128]
    pixels = np.stack((60 + x, 90 + y, 200 - x // 2), -1).astype(np.uint8)
    pixels[30:60, 40:80] = (210, 180, 150)
    if alpha:
        pixels = np.dstack((pixels, np.where(x > 20, 255, x * 6).astype(np.uint8)))
    return pixels


class Finish(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def made(self, pixels, **step):
        Image.fromarray(pixels).save(self.root / "in.png")
        out = finish.run({"input": "in.png", "seed": 4, **step}, self.root, lambda name: self.root / name, None)
        self.assertTrue(finish.measure(step, out)["alpha_kept"])
        with Image.open(out) as image:
            return np.asarray(image).astype(int), json.loads((self.root / "finish.json").read_text())

    def test_nothing_named_changes_no_pixel(self):
        for alpha in (False, True):
            result, report = self.made(picture(alpha), sharpen_radius=3, grain_size=2)
            np.testing.assert_array_equal(result, picture(alpha))
            self.assertEqual((report["applied"], report["mean_change"]), ({}, 0))

    def test_no_option_of_the_manifest_has_a_strength_of_its_own(self):
        options = registry.PLUGINS["finish"]["options"]
        self.assertEqual({name: options[name]["default"] for name in finish.STRENGTHS}, dict.fromkeys(finish.STRENGTHS, 0))

    def test_each_strength_does_what_it_says(self):
        before = picture().astype(int)
        light = lambda pixels: pixels[..., :3] @ finish.LUMA
        spread = lambda pixels: (pixels.max(-1) - pixels.min(-1)).mean()
        self.assertGreater(light(self.made(picture(), exposure=.5)[0]).mean(), light(before).mean() + 10)
        warm = self.made(picture(), warmth=.6)[0]
        self.assertGreater((warm[..., 0] - warm[..., 2]).mean(), (before[..., 0] - before[..., 2]).mean() + 8)
        self.assertAlmostEqual(light(warm).mean(), light(before).mean(), delta=1.5)
        self.assertGreater(light(self.made(picture(), contrast=.6)[0]).std(), light(before).std() + 1)
        self.assertLess(light(self.made(picture(), contrast=-.4)[0]).std(), light(before).std() - 1)
        self.assertGreater(spread(self.made(picture(), saturation=.4)[0]), spread(before) + 5)
        self.assertLess(spread(self.made(picture(), saturation=-1)[0]), 2)
        edges = lambda pixels: np.abs(np.diff(light(pixels), axis=1)).max()
        self.assertGreater(edges(self.made(picture(), sharpen=1)[0]), edges(before) + 5)

    def test_grain_is_fixed_by_the_seed_and_grey_unless_asked(self):
        flat = np.full((96, 128, 3), 128, np.uint8)
        first, again, other = (self.made(flat, grain=.05, seed=seed)[0] for seed in (4, 4, 5))
        np.testing.assert_array_equal(first, again)
        self.assertTrue((first != other).any())
        self.assertAlmostEqual(first[..., 0].std() / 255, .05, delta=.005)
        self.assertEqual(int(np.ptp(first, axis=-1).max()), 0)
        self.assertGreater(int(np.ptp(self.made(flat, grain=.05, grain_colour=True)[0], axis=-1).max()), 5)
        coarse = self.made(flat, grain=.05, grain_size=4)[0][..., 0]
        self.assertLess(np.abs(np.diff(coarse, axis=1)).mean(), np.abs(np.diff(first[..., 0], axis=1)).mean() * .7)

    def test_sharpen_ignores_rgb_behind_fully_transparent_pixels(self):
        pixels = np.full((1, 5, 4), 128, dtype=np.uint8)
        pixels[..., 3] = [0, 0, 255, 255, 255]
        pixels[0, -1, :3] = 160
        light, dark = pixels.copy(), pixels.copy()
        light[:, :2, :3] = 255
        dark[:, :2, :3] = 0
        sharpened_light, _ = self.made(light, sharpen=1)
        sharpened_dark, _ = self.made(dark, sharpen=1)
        np.testing.assert_array_equal(sharpened_light[:, 2:], sharpened_dark[:, 2:])
        self.assertGreater(sharpened_light[0, -1, 0], pixels[0, -1, 0])

    def test_coarse_grey_grain_on_one_pixel_leaves_it_intact(self):
        pixels = np.array([[[121, 135, 140, 177]]], dtype=np.uint8)
        with np.errstate(divide="raise", invalid="raise"):
            result, report = self.made(pixels, grain=.05, grain_size=4)
        np.testing.assert_array_equal(result, pixels)
        self.assertEqual(report["mean_change"], 0)

    def test_the_report_counts_lost_lights(self):
        _, report = self.made(np.full((20, 20, 3), 220, np.uint8), exposure=1.5)
        self.assertEqual((report["before"]["white"], report["after"]["white"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
