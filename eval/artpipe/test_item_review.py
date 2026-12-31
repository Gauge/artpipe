"""Four-view effective resolution and material agreement."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from item_review import review  # noqa: E402


class ItemReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'view.png'
        self.alternate = Path(tmp.name) / 'other.png'
        self.tile = np.random.default_rng(11).integers(30, 100, (700, 250, 4), dtype=np.uint8)
        self.tile[:, :, 3] = 255
        cv.imwrite(str(self.path), self.tile)
        self.views = [self.path] * 4

    def test_opposite_width_raster_rounding(self):
        for width, refused in ((199, False), (198, True)):
            cv.imwrite(str(self.alternate), self.tile[:, :width])
            result = review([self.alternate, *self.views[1:]], self.views, symmetric=True)
            self.assertEqual(any("widths differ" in f for f in result["faults"]), refused)

    def compare(self, tile):
        cv.imwrite(str(self.alternate), tile)
        return review([self.path, self.path, self.alternate, self.path], self.views)

    def test_registered_height_difference_is_advisory(self):
        tall = np.pad(self.tile, ((0, 140), (0, 0), (0, 0)), mode="edge")
        cv.imwrite(str(self.alternate), tall)
        views = [self.path, self.alternate, self.path, self.path]
        self.assertFalse(review(views, views, symmetric=True)["ok"])
        registered = review(views, views, symmetric=True, sheet_scale=2)
        self.assertTrue(registered["ok"])
        self.assertEqual(len(registered["warnings"]), 1)

    def test_same_in_sixteen_bits(self):
        self.assertTrue(self.compare(self.tile.astype(np.uint16) * 257)['ok'])

    def test_wrong_cuff(self):
        self.tile[:230, :85, 3] = 0
        self.assertIn('top', self.compare(self.tile)['faults'][0])

    def test_soft_and_stepped(self):
        small = self.tile[::10, ::10]
        for mode in (cv.INTER_LINEAR, cv.INTER_NEAREST):
            result = self.compare(cv.resize(small, (250, 700), interpolation=mode))
            self.assertIn('detail', result['faults'][0])

    def test_different_colour(self):
        self.tile[:, :, 2] += 120
        self.assertIn('colour', self.compare(self.tile)['faults'][0])

    def test_mirror_only_for_symmetric_items(self):
        result = self.compare(self.tile[:, ::-1])
        self.assertIn("mirror", result["faults"][0])
        views = [self.path, self.path, self.alternate, self.path]
        self.assertTrue(review(views, self.views, symmetric=True)["ok"])

    def test_dark_open_lining_and_wrong_outer_material(self):
        coat = self.tile.copy()
        coat[:, :, :3] += 110
        cv.imwrite(str(self.path), coat)
        coat[:, 63:187, :3] //= 6
        cv.imwrite(str(self.alternate), coat)
        views = [self.alternate, self.path, self.path, self.path]
        self.assertTrue(review(views, views)["ok"])
        # A panel changing colour must still fail with the same opening.
        coat[:, :63, 2] //= 4
        coat[:, 187:, 2] //= 4
        bad = self.alternate.with_name("bad.png")
        cv.imwrite(str(bad), coat)
        self.assertFalse(review([bad, *views[1:]], views)["ok"])

    def test_declared_lining_that_stops_above_the_hem(self):
        cloth = self.tile.copy()
        cloth[:, :, :3] += 125
        cv.imwrite(str(self.path), cloth)
        cloth[:570, 64:186, :3] //= 6
        cv.imwrite(str(self.alternate), cloth)
        views = [self.alternate, self.path, self.path, self.path]
        (self.path.parent / "item.json").write_text(
            '{"not_cloth_outside_the_figure":[{"view":"000","what":"dark lining"}]}')
        self.assertTrue(review(views, views)["ok"])
        cloth[:, :64, 2] //= 4
        cloth[:, 186:, 2] //= 4
        cv.imwrite(str(self.alternate), cloth)
        self.assertFalse(review(views, views)["ok"])
