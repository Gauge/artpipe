import unittest
import numpy as np
import trimesh
from capabilities.objectfit.wrap_module.section_finish import (
    open_front,
    waist_course,
    round_thread,
)


class Finish(unittest.TestCase):
    def setUp(self):
        self.camera = dict(
            height_m=1.0,
            middle_row=100,
            distance_m=4.0,
            views={
                str(i): dict(
                    turn=i, axis_column=100, focal_pixels=800, tilt_down_degrees=0.0
                )
                for i in (0, 90, 180, 270)
            },
        )
        self.mask = np.zeros((200, 200), bool)
        self.mask[30:170, 50:150] = True
        self.wall = trimesh.creation.box([0.35, 0.84, 0.18])
        self.wall.apply_translation([0.0, 1.0, 0.0])

    def test_front_open_without_strap_stubs(self):
        front = self.mask.copy()
        front[:30, 65:70] = True
        piece = open_front(
            [self.wall],
            dict(zip(("000", "090", "270"), [front, self.mask, self.mask])),
            self.camera,
            1.0,
        )
        self.assertEqual(piece.euler_number, 1)
        self.assertFalse(piece.is_watertight)
        self.assertLess(piece.bounds[1, 1], 1.4)
        self.assertTrue(piece.is_winding_consistent)

    def test_missing_front_is_reported(self):
        with self.assertRaisesRegex(ValueError, "front mark"):
            open_front([self.wall], {"000": ~np.ones_like(self.mask)}, self.camera, 1.0)

    def test_rear_mark_sets_height_without_moving_the_source(self):
        stripe = np.zeros_like(self.mask)
        stripe[95:106, 55:145] = True
        lower = self.wall.copy()
        lower.apply_translation([0, -0.5, 0])
        before = lower.vertices.copy()
        _, placed, y = waist_course(self.wall, lower, stripe, self.camera, "180", 0.09)
        self.assertAlmostEqual(y, 1.0)
        self.assertAlmostEqual(placed[:, 1].max() - y, 0.006)
        np.testing.assert_array_equal(lower.vertices, before)

    def test_independent_round_course(self):
        strand = round_thread([[0, 0, 0], [0.08, 0.01, 0], [0.14, 0.01, 0.02]], 0.004)
        self.assertTrue(strand.is_winding_consistent)
        self.assertEqual(strand.euler_number, 0)
