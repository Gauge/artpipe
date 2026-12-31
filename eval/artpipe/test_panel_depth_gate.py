"""Regression checks for panel profile gates and the clean metal fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import trimesh

from capabilities.garmentextract.projection import project
from capabilities.objectfit.wrap_module.panel_depth_gate import profile_gate
from capabilities.objectfit.run import fitted_grown_panel
from capabilities.objectfit.verdict import judge
from capabilities.retexture.raster import fill


def camera():
    return {
        "height_m": 0.0,
        "distance_m": 2.0,
        "views": {
            f"{n:03}": {
                "turn": n,
                "tilt_down_degrees": 0.0,
                "axis_column": 100.0,
                "middle_row": 100.0,
                "focal_pixels": 400.0,
                "figure_height_px": 150.0,
            }
            for n in (0, 90, 180, 270)
        },
    }


class PanelDepthTest(unittest.TestCase):
    def test_compares_both_edges_even_if_front_outline_is_unchanged(self):
        box = trimesh.creation.box(extents=[0.20, 0.3, 0.21])
        cam = camera()
        masks = {}
        for key in ("090", "270"):
            xy, depth = project(box.vertices, cam, cam["views"][key])
            ids, _, _, _ = fill(xy[box.faces], (200, 200), -depth[box.faces])
            masks[key] = ids >= 0
        self.assertTrue(all(x["pass"] for x in profile_gate(box, cam, masks).values()))
        box.apply_scale([1.0, 1.0, 0.6])
        for key, checked in profile_gate(box, cam, masks).items():
            self.assertFalse(checked["pass"], key)
            self.assertEqual(len(checked["sections"]), 49)
            self.assertGreater(checked["worst_mm"], checked["limit_mm"])
            self.assertLess(
                checked["sections"][24]["shell_depth_mm"],
                checked["sections"][24]["card_depth_mm"],
            )


class PanelDepthStepTest(unittest.TestCase):
    def test_depth_fault_keeps_the_panel_and_requests_review(self):
        cam = camera()
        panel = trimesh.creation.box(extents=[.20, .30, .21])
        masks = {}
        for angle, view in cam["views"].items():
            xy, depth = project(panel.vertices, cam, view)
            masks[angle] = fill(xy[panel.faces], (200, 200), -depth[panel.faces])[0] >= 0
        shallow = panel.copy().apply_scale([1., 1., .6])
        item = {"grown_panel": {"coverage": "front_panel", "front_open": True, "hem_m": -.15}}
        for shape, needs_review in ((panel, False), (shallow, True)):
            result = SimpleNamespace(mesh=shape, outer=shape, report={})
            with patch("capabilities.objectfit.wrap_module.grown_surface.grow_panel", return_value=result):
                fitted = fitted_grown_panel(item, {"masks": masks}, cam, panel, {"hips": panel.centroid}, {}, None)
            report = {"status": "review", "objects": {"sample": {"wrap": fitted.report}}}
            judge(report, {"rest": {}, "walk": {}}, [])
            self.assertIs(fitted.mesh, shape)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["needs_review"], needs_review)
            if needs_review:
                fault = report["profile_depth_review"][0]
                self.assertEqual(fault["piece"], "sample")
                self.assertGreater(abs(fault["place"]["difference_mm"]), fault["limit_mm"])
