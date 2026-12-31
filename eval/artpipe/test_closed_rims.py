"""Checks for the measured-arc and hidden-join workflow."""

import unittest

import numpy as np
import trimesh

from capabilities.garmentextract.projection import project
from capabilities.objectfit.wrap_module.cardinal_cut import DrawingOutline
from capabilities.objectfit.wrap_module.closed_rims import (
    _path,
    cover_shoulders,
    smooth_outline,
)
from capabilities.retexture.raster import fill


class ClosedRimTest(unittest.TestCase):
    def test_smoothed_outline_preserves_the_pixel_bound(self):
        theta = np.linspace(0.0, 2 * np.pi, 360, endpoint=False)
        points = np.c_[68 + 47 * np.cos(theta), 68 + 37 * np.sin(theta)]
        points += 0.35 * np.c_[np.cos(58 * theta), np.sin(47 * theta)]
        seen = np.ones(len(points), dtype=bool)
        original = DrawingOutline(points, seen, ~seen, np.zeros((136, 136), bool))
        smoothed, _ = smooth_outline(original)
        self.assertLessEqual(
            np.linalg.norm(smoothed.points - points, axis=1).max(), 1.0
        )
        self.assertGreater(smoothed.mask.sum(), 5000)
        original_bend = np.linalg.norm(np.diff(points, n=2, axis=0), axis=1).sum()
        smoothed_bend = np.linalg.norm(
            np.diff(smoothed.points, n=2, axis=0), axis=1
        ).sum()
        self.assertLess(smoothed_bend, 0.5 * original_bend)

    def test_hidden_join_continues_both_measured_arcs(self):
        first = np.linspace(0.20, 2.1, 81)
        second = np.linspace(3.3, 5.0, 81)
        t = np.r_[first, second]
        s = 0.020 * np.cos(t)
        theta, stations, hidden = _path(t, s)
        self.assertEqual(len(hidden), 2)
        wanted = 0.020 * np.cos(t)
        fitted = np.interp(t, theta, stations, period=2 * np.pi)
        self.assertLess(abs(fitted - wanted).max(), 0.002)
        self.assertLess(np.max(abs(np.diff(np.r_[stations, stations[0]]))), 0.003)

    def test_upper_support_covers_the_drawn_area(self):
        m = trimesh.creation.icosphere(radius=0.19, subdivisions=3)
        angles = dict.fromkeys(("000", "180"))
        for angle in angles:
            angles[angle] = dict(
                turn=int(angle),
                tilt_down_degrees=0.0,
                axis_column=80.0,
                middle_row=80.0,
                focal_pixels=475.0,
            )
        camera = dict(views=angles, distance_m=2.0, height_m=0.0)
        target = m.copy()
        target.vertices[:, 1] += 0.017 * np.maximum(target.vertices[:, 1], 0) / 0.19
        outlines = {}
        for key, view in angles.items():
            xy, inv = project(target.vertices, camera, view)
            ids, _, _, _ = fill(xy[target.faces], (160, 160), -inv[target.faces])
            outlines[key] = DrawingOutline(
                np.empty((0, 2)), np.empty(0), np.empty(0), ids >= 0
            )
        result = cover_shoulders(m, camera, outlines)
        self.assertGreater(result["after"]["000"], result["before"]["000"])
        self.assertGreater(result["after"]["180"], result["before"]["180"])
