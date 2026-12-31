"""Sheet metal and strap fasteners."""

import sys
import unittest
from pathlib import Path
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import band_hardware as hardware


class HardwareTest(unittest.TestCase):
    def test_mixed_metal_leaves_warm_leather_alone(self):
        image = np.full((20, 20, 3), [67, 32, 24], np.uint8)
        mask = np.ones(image.shape[:2], bool)
        self.assertIsNone(hardware.steel(image, mask))
        image[:3] = 110
        image[3] = 190
        target = hardware.steel(image, mask)
        self.assertLess(max(target), 155)
        self.assertGreater(min(target), 140)

    def test_frame_has_two_rails_and_a_shorter_pin(self):
        bars = [
            (
                trimesh.creation.box((0.04, 0.008, 0.004)).apply_translation([0, y, 0]),
                None,
                None,
                True,
            )
            for y in [0, 0.05]
        ]
        parts = list(hardware.buckle(bars, [110, 111, 108]))
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(mesh.is_watertight for mesh, *_ in parts))
        self.assertLess(parts[2][0].extents[1], parts[0][0].extents[1])

    def test_two_crossbars_do_not_imply_side_rails(self):
        image = np.full((100, 100, 3), [75, 42, 24], np.uint8)
        sites = np.array([[50, 15], [50, 85]])
        image[13:20, 30:71] = image[80:87, 30:71] = 150
        _, closed = hardware.field(image, sites, 40)
        self.assertFalse(closed)
        image[15:86, 30:34] = image[15:86, 67:71] = 150
        self.assertTrue(hardware.field(image, sites, 40)[1])
