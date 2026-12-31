"""Constructed panel shell topology and projection tests."""

from types import SimpleNamespace
import unittest

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from capabilities.garmentextract.projection import project
from capabilities.objectfit.wrap_module.panel_shell import (
    _ray_depth,
    back_panel_evidence,
    build_panel_shell,
)
from capabilities.objectfit.wrap_module.garment_shell import opening_loops


def waistcoat(shoulders=True):
    view = dict(
        tilt_down_degrees=0.0, axis_column=180.0, middle_row=180.0, focal_pixels=900.0
    )
    camera = dict(
        distance_m=2.0,
        height_m=0.0,
        views={
            angle: dict(view, turn=int(angle)) for angle in ("000", "090", "180", "270")
        },
    )
    support = trimesh.creation.icosphere(subdivisions=4)
    support.apply_scale([0.27, 0.36, 0.15])
    body = support.copy()
    body.apply_scale(0.76)
    path = np.array(
        [
            [114.0, 79.0],
            [147.0, 71.0],
            [165.0, 98.0],
            [180.0, 103.0],
            [195.0, 98.0],
            [213.0, 71.0],
            [246.0, 79.0],
            [236.0, 122.0],
            [242.0, 155.0],
            [270.0, 189.0],
            [271.0, 259.0],
            [180.0, 246.0],
            [89.0, 259.0],
            [90.0, 189.0],
            [118.0, 155.0],
            [124.0, 122.0],
        ]
    )
    if not shoulders:
        path = np.array([[91.0, 128.0], [269.0, 128.0], [271.0, 246.0], [89.0, 246.0]])
    t = np.linspace(0.0, 1.0, 25, endpoint=False)[None, :, None]
    outline = (
        (1 - t) * path[:, None] + t * np.roll(path, -1, axis=0)[:, None]
    ).reshape(-1, 2)
    return (
        support,
        body,
        camera,
        {a: SimpleNamespace(points=outline) for a in ("000", "180")},
    )


class PanelShellTest(unittest.TestCase):
    def test_depth_rejects_a_batch_with_no_support(self):
        support = trimesh.creation.icosphere(subdivisions=1)
        depth, cosine = _ray_depth(
            support, np.array([0.0, 0.0, 2.0]), np.array([[0.0, 0.0, 1.0]])
        )
        self.assertTrue(np.isnan(depth[0]))
        self.assertEqual(cosine[0], 0.0)

    def test_open_and_occluded_rears(self):
        zone = np.ones((20, 20), dtype=bool)
        self.assertEqual(back_panel_evidence(zone), "open")
        self.assertEqual(back_panel_evidence(zone, occluded=zone), "occluded")
        self.assertEqual(back_panel_evidence(zone, seen=zone), "measured")
        base, body, camera, outlines = waistcoat()
        mesh, rim, result = build_panel_shell(
            base, camera, {"000": outlines["000"]}, body=body, spacing=0.009
        )
        self.assertEqual(result["joins"], [])
        self.assertEqual(len(opening_loops(rim)), 1)
        self.assertEqual(len(mesh.split(only_watertight=False)), 1)

    def test_four_strips_and_openings(self):
        base, body, camera, outlines = waistcoat()
        mesh, rim, result = build_panel_shell(
            base, camera, outlines, body=body, spacing=0.009
        )
        self.assertEqual(len(result["joins"]), 4)
        self.assertEqual(len(opening_loops(rim)), 4)
        self.assertEqual(len(mesh.split(only_watertight=False)), 1)
        for key, start, landmarks in zip(
            ("000", "180"), (0, result["panel_vertices"][0]), result["landmarks"]
        ):
            ids = np.array([i for pair in landmarks.values() for i in pair]) + start
            pixels, _ = project(mesh.vertices[ids], camera, camera["views"][key])
            error, _ = cKDTree(outlines[key].points).query(pixels)
            self.assertLess(error.max(), 1.0e-7)

    def test_without_shoulders_uses_side_strips(self):
        base, body, camera, outlines = waistcoat(False)
        _, rim, result = build_panel_shell(
            base, camera, outlines, body=body, spacing=0.009
        )
        self.assertEqual(len(result["joins"]), 2)
        self.assertEqual(len(opening_loops(rim)), 2)

    def test_open_sides_use_shoulder_strips(self):
        base, body, camera, outlines = waistcoat()
        _, rim, result = build_panel_shell(
            base, camera, outlines, body=body, joins={"shoulder"}, spacing=0.009
        )
        self.assertEqual(len(result["joins"]), 2)
        self.assertEqual(len(opening_loops(rim)), 2)
