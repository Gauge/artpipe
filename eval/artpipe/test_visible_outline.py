from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.objectfit.visible_outline import visible_outline


class VisibleOutline(unittest.TestCase):
    def test_occluder_and_crop_do_not_make_an_edge(self):
        fg = np.zeros((8, 8), bool)
        fg[1:7, 1:7] = True
        owned = fg.copy()
        owned[:4] = False
        owned[:, 5:] = False
        edge = visible_outline(fg, owned)
        self.assertEqual(edge.sum(), 6)
        self.assertFalse(edge[4, 2:5].any())
        self.assertTrue(edge[6, 4])

    def test_short_sleeve_stops_before_other_layer(self):
        fg = np.zeros((1000, 80), bool)
        fg[:, 10:70] = True
        layer = fg.copy()
        layer[:, :13] = False
        other = np.zeros_like(layer)
        other[500:, :11] = True
        y = visible_outline(fg, layer, other=other)
        self.assertTrue(y[:490, 10].all())
        self.assertFalse(y[500:, 10].any())

    def test_long_coat_recovers_unlabelled_back(self):
        fg = np.zeros((1000, 80), bool)
        fg[:, 10:70] = True
        layer = fg.copy()
        for y in range(1000):
            layer[y, : 10 + y % 5] = False
        self.assertTrue(
            visible_outline(fg, layer, other=np.zeros_like(fg))[:, 10].all()
        )

    def test_robe_preserves_visible_sash_and_open_hem(self):
        fg = np.zeros((1000, 100), bool)
        fg[:, 10:90] = True
        fg[900:, 45:55] = False
        sash = np.zeros_like(fg)
        sash[290:320] = fg[290:320]
        layer = fg & ~sash
        edge = visible_outline(fg, layer, other=sash)
        self.assertFalse(edge[290:320].any())
        self.assertTrue(edge[900:, 44].all())
