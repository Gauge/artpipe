import unittest

import numpy as np

from capabilities.objectfit.section_size import landmarks, near_centre, section_size, visible_width


class Sections(unittest.TestCase):
    def test_equal_turns_and_bounded_axes(self):
        turns = list(range(0,360,45))
        widths = np.array([[80, 100], [90, 100], [100, 100], [90, 100]]*2)
        scale, result = section_size(turns, widths, np.full_like(widths,100),
                                     [0,1], [0,.5,1])
        np.testing.assert_allclose(scale, [[.85,1],[.925,1],[1,1]])
        self.assertTrue(result['needs_review'])
        self.assertEqual(result['outside_limit'][1]['view'],180)

    def test_no_invented_depth(self):
        with self.assertRaisesRegex(ValueError, 'another view'):
            section_size([0,180], [[100],[99]], [[100],[100]], [.5], [.5])

    def test_far_side_and_transverse_edges(self):
        mask = np.zeros((100,110), bool)
        mask[20:60,10:45] = True
        mask[18:90,65:100] = True
        x = near_centre(mask, 55, 40, 35)
        self.assertEqual(x,82.5)
        self.assertEqual(visible_width(mask,x,40,35,None),35)
        rgb = np.repeat(mask[:,:,None],3,2)*150
        self.assertAlmostEqual(landmarks(rgb,x,35,19,1,9)[0],18,delta=1)

    def test_anchor_and_camera_scale(self):
        from capabilities.objectfit.section_size import axial_size

        shift, report = axial_size(["045","225"], [[0,10],[0,60]], [1,2],100,
                                   [0,1], [0,.5,1])
        np.testing.assert_allclose(shift, [0,7.5,15])
        self.assertEqual(report["residual_mm"],[0,5])
        self.assertEqual(report["drawings_disagree"][0]["views"], ["045","225"])
        self.assertTrue(report["needs_review"])
