import unittest

import numpy as np

from capabilities.objectfit.verdict import judge
from capabilities.objectfit.wrap_module.outline_check import compare, jumps
from capabilities.objectfit.wrap_module.waist_blend import blend


class Outline(unittest.TestCase):
    def test_strict_pixel_and_row_limits(self):
        drawn = np.zeros((120, 30), bool)
        drawn[:100, 5:20] = True
        fitted = drawn.copy()
        fitted[:100, 20:24] = True
        fitted[:3, 24] = True
        self.assertTrue(compare(fitted, drawn)["passes"])
        fitted[3, 24] = True
        check = compare(fitted, drawn)
        self.assertFalse(check["passes"])
        self.assertEqual(check["outside_rows"], 4)
        check["jumps"] = jumps(fitted, drawn)
        texture = {"outlines": {"090": check}}
        report = {"status": "pass", "objects": {"shirt": {"wrap": {"texture": texture}}}}
        judge(report, ["rest", "walk"], [])
        self.assertIn("Paint fault at 090", report["failures"]["shirt"][0])

    def test_drawn_step_and_empty_rows(self):
        fitted = np.zeros((5, 16), bool)
        fitted[1:4, 5:11] = True
        fitted[2, 2:13] = True
        self.assertEqual(jumps(fitted)["left"], [[2, -3], [3, 3]])
        self.assertEqual(jumps(fitted)["right"], [])
        self.assertEqual(jumps(fitted, fitted)["left"], [])

    def test_waist_release_keeps_clearance(self):
        y = np.linspace(-.2, .2, 81)
        x = np.where(y > 0, .19, .21)
        p = np.column_stack((x, y, np.zeros_like(y)))
        skin = p.copy()
        skin[:, 0] = .18
        q = blend(p, np.zeros(3), skin)
        self.assertTrue(np.all(q[:, 0] >= .186))
        self.assertLess(abs(np.diff(q[:, 0])).max(), .005)
        np.testing.assert_array_equal(p[abs(y)>.13], q[abs(y)>.13])

    def test_forearm_is_not_a_sleeve_or_apron_a_hip(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from PIL import Image
        from capabilities.objectfit.own_mask import own_outline

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/"shirt"/"object_000.png"
            p.parent.mkdir()
            folder = root/"_work/00-dressed/labels/000"
            folder.mkdir(parents=True)
            for path, row in [(p,[1,1,1,0]), (folder/"shirt.png",[1,0,0,0]),
                              (folder/"forearm.png",[0,1,0,0]), (folder/"apron.png",[0,0,1,1])]:
                Image.fromarray(np.array([row],np.uint8)*255).save(path)
            fitted = own_outline(p,"000",np.ones((1,4),bool))
            np.testing.assert_array_equal(fitted, [[True,False,True,False]])
