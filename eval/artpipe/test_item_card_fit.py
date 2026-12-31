"""Geometry and evidence contracts for rigid placement."""

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import trimesh as tm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_card_fit as rigid


class RigidCards(unittest.TestCase):
    def test_equal_views_do_not_hide_width_error(self):
        cards = [Image.new("RGBA", (w, 120), "white") for w in (60, 180, 60, 180)]
        solid = tm.creation.box(extents=[57, 120, 180])
        raw = rigid.measure(cards, solid)
        self.assertFalse(raw["passed"])
        adjusted = solid.copy().apply_scale(rigid.card_scale(raw))
        self.assertTrue(rigid.measure(cards, adjusted)["passed"])
        np.testing.assert_allclose(solid.extents, [57, 120, 180])

    def test_impossible_card_is_not_stretched_to_pass(self):
        scale = rigid.card_scale(
            dict(card_hw_over_depth=[2, 1], mesh_hw_over_depth=[1, 2])
        )
        np.testing.assert_allclose(scale[:2], [0.96, 1.04])
        self.assertTrue(np.all(abs(scale - 1) < 0.040001))

    def test_orientation(self):
        for i in range(2):
            np.testing.assert_allclose(
                rigid.axes(i)[:, 0], -rigid.axes(i + 2)[:, 0], atol=1e-8
            )
            np.testing.assert_allclose(rigid.axes(i)[:, 1], [0, -1, 0])

    def test_chart_reuses_vertices_without_relief(self):
        mesh = tm.creation.icosphere(subdivisions=2)
        cards = [Image.new("RGBA", (64, 64), "beige") for _ in range(4)]
        for card in cards:
            for i in range(14, 42):
                card.putpixel((i, i), (5, 5, 5, 255))
        textured = rigid.project_cards(mesh, cards, pattern=True)
        np.testing.assert_allclose(mesh.triangles, textured.triangles)
        self.assertTrue(np.all((textured.visual.uv >= 0) & (textured.visual.uv <= 1)))
        charts = (textured.visual.uv.reshape(-1, 3, 2) * 2).astype(int)
        self.assertTrue((charts == charts[:, 0:1]).all())

    def test_symmetric_outline_detects_missing_corner(self):
        from PIL import ImageDraw

        cards = [Image.new("RGBA", (80, 80), "white") for _ in range(4)]
        ImageDraw.Draw(cards[3]).polygon([(0, 0), (0, 45), (45, 0)], fill=(0, 0, 0, 0))
        result = rigid.measure(cards, tm.creation.box())
        self.assertFalse(result["passed"])
        self.assertGreater(result["p95_longest"][3], 0.03)
