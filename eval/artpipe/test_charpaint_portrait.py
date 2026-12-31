"""One detail source and protected material transitions on built heads."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charpaint import portrait  # noqa: E402


class PortraitEdges(unittest.TestCase):
    @patch.object(portrait, "SIZE", 64)
    def test_shifted_profile_mark_does_not_repeat(self):
        face = portrait.Portrait.__new__(portrait.Portrait)
        face.roles = {"face": "skin"}
        face.views = {}
        # Both cameras see the same diagonal plane. The profile puts the
        # mark four pixels too far back.
        for angle, col in [(0, 30), (90, 34)]:
            image = np.full((64, 64, 3), 180, "f")
            image[:, col] = 40
            mask = np.ones((64, 64), bool)
            broad = portrait.tone(image[mask], mask).reshape(image.shape)
            depth = np.broadcast_to(np.arange(64) - 32, (64, 64)) * (1 if angle else -1)
            face.views[angle] = (depth, np.zeros((64, 64), int), image, broad)
        points = np.array([[-2, 0, 2], [2, 0, -2]], "f")
        face.surfaces = [
            SimpleNamespace(part=SimpleNamespace(name="face"), points=points)
        ]
        colour, _ = face.paint(
            0,
            np.arange(2)[:, None],
            np.ones((2, 1)),
            np.tile([0.8, 0, 0.6], (2, 1)),
            np.full(3, 180, "f"),
        )
        self.assertLess(colour[0].max(), 60)
        self.assertGreater(colour[1].min(), 170)

    def test_hidden_neck_uses_the_face_tone(self):
        face = portrait.Portrait.__new__(portrait.Portrait)
        face.roles = {"neck": "complexion"}
        face.complexion = np.array([183, 145, 120], "f")
        face.views = {}
        face.surfaces = [
            SimpleNamespace(part=SimpleNamespace(name="neck"), points=np.zeros((1, 3)))
        ]
        colour, weight = face.paint(
            0, np.array([[0]]), np.ones((1, 1)), np.zeros((1, 3)), np.full(3, 100, "f")
        )
        np.testing.assert_allclose(colour[0], face.complexion)
        self.assertEqual(weight[0], 0)

    def test_transition_changes_value_only_and_respects_depth(self):
        skin = np.indices((64, 64))[1] < 32
        image = np.where(skin[:, :, None], [200, 160, 140], [90, 90, 90]).astype("f")
        source = image.copy()
        depth = np.zeros(skin.shape, "f")
        depth[32:, 32:] = 50
        portrait.fringe(image, skin, ~skin, depth, 8)
        np.testing.assert_array_equal(image[32:], source[32:])
        np.testing.assert_allclose(
            np.diff(image, axis=2), np.diff(source, axis=2), atol=0.0001
        )
        self.assertLess(image[:32, 31].mean(), source[:32, 31].mean())
        self.assertGreater(image[:32, 32].mean(), source[:32, 32].mean())
        np.testing.assert_array_equal(image[:, :24], source[:, :24])

    def test_neutral_streak_is_not_a_skin_sample(self):
        picture = np.array([[[170, 120, 90, 255], [135, 132, 128, 255]]], np.uint8)
        result = portrait.family(
            picture, np.ones((1, 2), bool), "skin", np.array([171, 131, 110])
        )
        np.testing.assert_array_equal(result[0], result[1])


if __name__ == "__main__":
    unittest.main()
