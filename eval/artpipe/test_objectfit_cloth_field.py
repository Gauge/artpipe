from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from capabilities.objectfit.wrap_module.cloth_field import (
    observations,
    inspect,
    require_outline,
    longest,
)
from capabilities.objectfit.wrap_module.projection import cloth_share


class OwnOutline(TestCase):
    def test_run_across_start(self):
        self.assertEqual(longest(np.array([True, False, True, True])), 0.75)

    def test_bisector_is_half_each_over_four_centimetres(self):
        a = np.pi / 4 + np.array([-0.02, 0, 0.02]) / 0.12
        positions = np.column_stack([np.sin(a), np.cos(a)])
        one = cloth_share(positions, 0, 0.12)
        other = cloth_share(positions, np.pi / 2, 0.12)
        np.testing.assert_allclose(one, [1, 0.5, 0], atol=1.0e-7)
        np.testing.assert_allclose(one + other, 1)

    def test_wrong_height_stops_before_paint(self):
        view = dict(turn=0, tilt_down_degrees=0, focal_pixels=1000, axis_column=50)
        cam = dict(
            views={str(v): view for v in range(0, 360, 90)},
            height_m=0,
            distance_m=1,
            middle_row=50,
        )
        pts = np.array(
            [[-0.03, 0.03, 0], [0.03, 0.03, 0], [0.03, -0.03, 0], [-0.03, -0.03, 0]]
        )
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "mask.png"
            rgba = np.zeros((100, 100, 4), np.uint8)
            rgba[20:80, 20:80] = 255
            Image.fromarray(rgba).save(source)
            obs = observations(
                cam, {f"{k:03}": source for k in range(0, 360, 90)}, np.zeros(3)
            )
            result = inspect(pts, tri, obs)
            require_outline("a", result, folder)
            pts[2:, 1] += 0.020
            result = inspect(pts, tri, obs)
            self.assertAlmostEqual(result["000"]["hem_mm"], 20)
            with self.assertRaisesRegex(ValueError, "before paint"):
                require_outline("a", result, folder)
            self.assertTrue((folder / "a-outline.json").is_file())


class SectionLimits(TestCase):
    def test_clearance_cannot_force_a_shelf(self):
        from capabilities.objectfit.wrap_module.smooth_sections import support_limit

        ys = np.linspace(0, 1, 201)
        radius = np.full((len(ys), 2), 0.10)
        changed = support_limit(
            np.zeros_like(radius), radius, ys, np.array([[0.24, 0.5, 0.05]])
        )
        self.assertLessEqual(float((changed - radius).max()), 0.00800001)
        self.assertGreater(np.sum(changed[:, 0] > 0.10), 12)
        np.testing.assert_allclose(changed[0], radius[0])

    def test_sealed_mesh_is_not_an_exterior(self):
        import trimesh
        from capabilities.objectfit.wrap_module.smooth_sections import volume

        with self.assertRaisesRegex(ValueError, "exterior"):
            volume(trimesh.creation.box(), {}, {}, {}, None, None)

    def test_depth_protection_is_directional(self):
        from capabilities.objectfit.wrap_module.smooth_sections import envelope

        ys = np.linspace(0, 1, 201)
        radius = np.full((len(ys), 2), 0.10)
        extra = envelope(
            ys,
            np.zeros_like(radius),
            radius,
            np.array([[0, 0.5, 0.11]]),
            np.array([0.5, 0.5]),
            np.array([[0, 1], [0, -1]]),
        )
        self.assertGreater(extra[0], 0.003)
        self.assertEqual(extra[1], 0.0)
