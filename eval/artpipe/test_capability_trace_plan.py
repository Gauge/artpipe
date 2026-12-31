"""Offline validation tests for trace planning."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))


class TracePlanTests(unittest.TestCase):
    def test_trace_plan_delivers_contours_and_declares_preview_sizes(self):
        from unittest.mock import patch
        from capabilities.trace import plan

        preview = {"type": "image", "deliver": False}
        self.assertEqual(plan.outputs({}), {f"previews/scale-{n}.png": preview for n in (32, 64, 128, 256)})
        contours = {"input": "border.JSON", "contours": {"fill_rule": "evenodd"},
                    "fill_color": "#00ffaa", "preview_sizes": [32], "input_mode": "alpha_mask"}
        plan.validate(contours)
        self.assertEqual(plan.outputs(contours), {"contours.json": {"type": "contours", "deliver": True},
                                                 "previews/scale-32.png": preview})
        self.assertIs(plan.accept_file("input", Path("border.JSON")), True)
        self.assertIs(plan.accept_file("input", Path("border.png")), False)
        self.assertIs(plan.accept_file("reference", Path("border.json")), False)
        with patch("capabilities.fracture.plan.needs", return_value={"commands": ["manifold-library"]}):
            self.assertEqual(plan.needs(contours), {"commands": ["manifold-library"]})
            self.assertEqual(plan.needs({}), {})
        for step, diagnostic in (
            ({"optical_inputs": "image.png"}, "^optical_inputs must list images$"),
            ({"input": "border.JSON"}, "^polygon input requires contours$"),
            ({"preview_sizes": []}, "^preview_sizes must be a nonempty list"),
            ({"contours": {"fill_rule": "other"}}, "^expected nonzero or evenodd$"),
            ({"fill_color": 2}, "^fill_color must be a #RRGGBB hex string$"),
            ({"fill_color": "white"}, "^fill_color must be a #RRGGBB hex string$"),
            ({"fill_color": "#abcdef"}, "^fill_color is only supported with clustering="),
            ({"input_mode": "alpha_mask"}, "^input_mode='alpha_mask' requires clustering="),
        ):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, diagnostic):
                plan.validate(step)
