"""Geometry and shared-edge contracts for label-map tracing."""

from collections import Counter
from pathlib import Path
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import planar


class PlanarTests(unittest.TestCase):
    def test_loops_cover_each_label_boundary_once(self):
        labels = np.array([[0, 1, 1, -1, -1], [1, 0, 2, 2, -1], [1, 1, 2, -1, 0]])
        padded = np.pad(labels, 1, constant_values=-1)
        expected = Counter()
        for y, x in np.argwhere(labels >= 0):
            label = labels[y, x]
            for dy, dx, start, end in (
                (-1, 0, (x + 1, y), (x, y)),
                (0, -1, (x, y), (x, y + 1)),
                (1, 0, (x, y + 1), (x + 1, y + 1)),
                (0, 1, (x + 1, y + 1), (x + 1, y)),
            ):
                if padded[y + 1 + dy, x + 1 + dx] != label:
                    expected[label, start, end] += 1

        actual = Counter()
        sizes = []
        for label, points in planar.trace_loops(labels):
            coords = list(map(tuple, points))
            actual.update((label, a, b) for a, b in zip(coords, coords[1:] + coords[:1]))
            if label == 0:
                sizes.append(len(coords))
        self.assertEqual(actual, expected)
        self.assertEqual(sizes, [4, 4, 4])
        self.assertEqual(planar.trace_loops(np.full((2, 3), -1)), [])

    def test_junctions_distinguish_shared_corners_from_straight_edges(self):
        for tile, expected in (
            ([[0, 1], [0, 1]], False), ([[0, 1], [1, 0]], True),
            ([[0, 1], [2, 1]], True), ([[0, 0], [0, 1]], False),
            ([[0, 0], [1, 2]], True), ([[0, 1], [1, 2]], True),
            ([[0, 1], [2, 2]], True), ([[0, 1], [2, 3]], True),
        ):
            with self.subTest(tile=tile):
                junctions = planar._junctions(np.array(tile))
                self.assertEqual(junctions.shape, (3, 3))
                self.assertEqual(junctions[1, 1], expected)

    def test_stacking_paints_under_color_but_preserves_transparency(self):
        labels = np.full((6, 7), 9)
        labels[1:5, 1:6] = 2
        labels[2:4, 2:5] = -1
        outer = "M0,0 L0,6 L7,6 L7,0 L0,0 Z"
        middle = "M1,1 L1,5 L6,5 L6,1 L1,1 Z"
        hole = "M2,2 L5,2 L5,4 L2,4 L2,2 Z"
        cutout = "M1,1 L6,1 L6,5 L1,5 L1,1 Z"
        self.assertEqual(planar.planar_paths(labels, curve_mode="pixel"),
                         [(9, outer + " " + hole), (2, middle + " " + hole)])
        self.assertEqual(planar.planar_paths(labels, curve_mode="pixel", layering="cutout"),
                         [(2, middle + " " + hole), (9, outer + " " + cutout)])

    def test_scaled_shared_edge_has_identical_endpoints_in_reverse(self):
        self.assertEqual(
            planar.planar_paths(np.array([[0, 1, 1], [0, 1, 1]]), curve_mode="pixel", scale=2),
            [(1, "M0.5,1 L1.5,1 L1.5,0 L0.5,0 L0.5,1 Z"),
             (0, "M0.5,1 L0.5,0 L0,0 L0,1 L0.5,1 Z")],
        )

    def test_integer_precision_keeps_trailing_zeroes(self):
        self.assertEqual(planar.planar_paths(np.zeros((2, 10), int), curve_mode="pixel", precision=0),
                         [(0, "M0,0 L0,2 L10,2 L10,0 L0,0 Z")])

    def test_stacked_hole_lookup_is_relative_to_component_origin(self):
        labels = np.full((9, 12), -1)
        labels[2:8, 3:10] = 9
        labels[3:7, 4:9] = 2
        labels[4:6, 5:8] = -1
        hole = "M5,4 L8,4 L8,6 L5,6 L5,4 Z"
        self.assertEqual(planar.planar_paths(labels, curve_mode="pixel"),
                         [(9, "M3,2 L3,8 L10,8 L10,2 L3,2 Z " + hole),
                          (2, "M4,3 L4,7 L9,7 L9,3 L4,3 Z " + hole)])

    def test_spline_paths_include_both_cubic_handles_and_endpoints(self):
        y, x = np.indices((10, 12))
        labels = np.where((x - 5) ** 2 + (y - 4) ** 2 < 15, 0, -1)
        self.assertEqual(planar.planar_paths(labels), [
            (0, "M2.5,7 C3.66,8.16 6.85,8.65 8,7.5 C9.16,6.34 9.65,3.15 8.5,2 "
                "C8.17,1.67 7.95,1.15 7.5,1 C6.62,0.71 3,0.59 3,2 "
                "C2.67,2.17 2.21,2.19 2,2.5 C1.7,2.95 1.99,6.49 2.5,7 Z"),
        ])

    def test_pixel_and_polygon_chains_at_a_single_junction(self):
        labels = np.array([[2, 2], [2, 0]])
        self.assertEqual(planar.planar_paths(labels, curve_mode="pixel"), [
            (2, "M2,1 L2,0 L0,0 L0,2 L1,2 L1,1 L2,1 Z"),
            (0, "M1,2 L2,2 L2,1 L1,1 L1,2 Z"),
        ])
        self.assertEqual(planar.planar_paths(labels, curve_mode="polygon", scale=1.1, precision=0), [
            (2, "M2,1 L1,0 L0,0 L0,1 L1,2 L1,1 L2,1 Z"),
            (0, "M1,2 L2,2 L2,1 L1,1 L1,2 Z"),
        ])

        labels = np.array([[0, -1], [-1, 1]])
        self.assertEqual(planar.planar_paths(labels, curve_mode="polygon", tolerance=0.6), [
            (0, "M1,1 L0,0.5 L1,1 Z"), (1, "M1,1 L1.5,2 L1,1 Z"),
        ])
        labels = np.array([[-1, 2], [-1, 0]])
        self.assertEqual(planar.planar_paths(labels, curve_mode="polygon"), [
            (0, "M2,1 L1,1 L1,2 L2,2 L2,1 Z"), (2, "M1,1 L2,1 L2,0 L1,0 L1,1 Z"),
        ])

    def test_closed_polygon_uses_triangle_or_falls_back_to_midpoints(self):
        labels = np.array([[0, 0], [-1, 0]])
        self.assertEqual(planar.planar_paths(labels, curve_mode="polygon", tolerance=0.8),
                         [(0, "M0,0.5 L2,1.5 L1.5,0 L0,0.5 Z")])
        self.assertEqual(planar.planar_paths(labels, curve_mode="polygon", tolerance=1.5),
                         [(0, "M0,0.5 L0.5,1 L1,1.5 L1.5,2 L2,1.5 L2,0.5 L1.5,0 L0.5,0 L0,0.5 Z")])
        self.assertEqual(planar.planar_paths(np.zeros((2, 2), int), curve_mode="polygon", tolerance=1.5, scale=1.1),
                         [(0, "M0,0.45 L0,1.36 L0.45,1.82 L1.36,1.82 L1.82,1.36 L1.82,0.45 "
                              "L1.36,0 L0.45,0 L0,0.45 Z")])

    def test_spline_chains_keep_junctions_exact_and_format_negative_zero(self):
        self.assertEqual(planar.planar_paths(np.array([[-1, 0], [1, -1]]), precision=0), [
            (0, "M1,1 C2,1 3,0 2,0 C1,0 1,1 1,1 Z"),
            (1, "M1,1 C1,1 0,1 0,2 C0,3 1,2 1,1 Z"),
        ])
        self.assertEqual(planar.planar_paths(np.array([[2, 0], [2, 0]]), scale=1.1, precision=0), [
            (0, "M1,2 C2,2 2,0 1,0 L1,2 Z"), (2, "M1,2 L1,0 C0,0 0,2 1,2 Z"),
        ])

    def test_shared_chain_can_return_to_its_starting_junction(self):
        labels = np.array([[-1, -1, 2, 1], [0, 1, 1, 1], [-1, 1, 0, 1], [1, 1, 1, 0]])
        paths = planar.planar_paths(labels, curve_mode="polygon", scale=1.1)
        self.assertEqual(paths[0], (1, "M2.73,2.73 L3.64,2.73 L3.64,0.45 L2.73,0 L2.73,0.91 L1.82,0.91 "
                                     "L0.91,0.91 L0.91,1.82 L0,3.18 L0.45,3.64 L2.73,3.64 L2.73,2.73 "
                                     "L1.82,2.27 L2.73,2.73 Z"))
        self.assertIn((0, "M2.73,2.73 L1.82,2.27 L2.73,2.73 Z"), paths)

    def test_fit_modes_preserve_corners_and_chain_endpoints(self):
        points = np.array([(1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3),
                           (3, 3), (2, 3), (1, 3), (0, 3), (0, 2), (0, 1), (0, 0)])

        def check(pts, closed, mode, tolerance, expected, scale=1):
            start, segments = planar._fit_chain(pts, closed, mode, tolerance, 135, scale)
            self.assertEqual([tuple(start), *(tuple(seg[-1]) for seg in segments)], expected)
            self.assertEqual([seg[0] for seg in segments], ["L"] * (len(expected) - 1))

        corners = [(4, 0), (4, 3), (0, 3), (0, 0), (4, 0)]
        check(points, True, "pixel", 1, corners)
        check(points + [3, 5], True, "pixel", 1, [(x + 3, y + 5) for x, y in corners])
        check(points, True, "polygon", 0, corners)
        check(points, True, "polygon", 1.4, [(0, .5), (3.5, 0), (4, 2.5), (.5, 3), (0, .5)])
        midpoints = (points + np.roll(points, -1, axis=0)) / 2
        check(points, True, "polygon", 10, list(map(tuple, np.vstack([midpoints, midpoints[:1]]))))
        check(points[:3], False, "polygon", 0.5, [(1, 0), (3, 0)])
        check(points[:7], False, "polygon", 0.4, [(1, 0), (3.5, 0), (4, 0.5), (4, 3)])
        check(points[:7], False, "polygon", 0.4, [(1, 0), (4, 0), (4, 3)], scale=2)

    def test_reversing_chain_swaps_cubic_handles(self):
        start, reversed_segments = planar._reverse((1, 2), [
            ("L", (3, 2)), ("C", (4, 3), (6, 5), (7, 6)),
        ])
        self.assertEqual(start, (7, 6))
        self.assertEqual(reversed_segments, [("C", (6, 5), (4, 3), (3, 2)), ("L", (1, 2))])
    def test_areas_run_under_what_is_drawn_over_them(self):
        labels = np.zeros((20, 30), int)
        labels[:, 15:] = 1
        (_, plain), _ = planar.planar_paths(labels, curve_mode="polygon")
        (_, under), top = planar.planar_paths(labels, curve_mode="polygon", under=2.0)

        def across(path):
            x = [float(v) for v in re.findall(r"[\d.]+", path)[::2]]
            return min(x), max(x)
        self.assertEqual(across(plain), (0.0, 15.0))
        self.assertEqual(across(under), (0.0, 17.0))
        self.assertEqual(across(top[1]), (15.0, 30.0))

    def test_running_under_leaves_the_visible_edges_as_they_were(self):
        """A corner where three areas meet must not be rounded away because the edge is fitted in one go."""
        labels = np.random.default_rng(2).integers(0, 4, (9, 9)).repeat(3, 0).repeat(3, 1)
        plain, under = (planar.planar_paths(labels, under=u) for u in (0.0, 1.0))
        self.assertEqual(plain[-1], under[-1])                                  # drawn last, so all of it is seen


if __name__ == "__main__":
    unittest.main()
