"""Tests for the contour refinement gates and calibrated view requests."""

import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from workbench import carved_evidence as evidence, carved_refine
from workbench.carved_refine_geometry import safe_motion, valid_motion
from workbench.carved_refine_patches import chromatic_patch
from workbench.carved_refine_photo import accept_colours, gate
from workbench.carved_refine_views import camera, rank
from workbench.sight import Sight


class CarvedRefinementTests(unittest.TestCase):
    def test_untrained_view_checks_same_pixels_and_visibility(self):
        a = np.full((1, 100), 0.15)
        seen = np.ones_like(a)
        before = {"check": (a, seen)}
        worse = gate(before, {"check": (a + 0.02, seen)})
        same = gate(before, {"check": (a, seen)})
        hidden = seen.copy()
        hidden[:, :8] = 0.0
        good = gate(before, {"check": (a - 0.01, seen)})
        cheating = gate(before, {"check": (a - 0.01, hidden)})
        self.assertTrue(accept_colours(good))
        for reject in (worse, same, cheating, {}):
            self.assertFalse(accept_colours(reject))

    def test_newly_visible_samples_do_not_replace_lost_holdout_evidence(self):
        errors = np.full((1, 100), 0.15)
        old = np.ones_like(errors)
        old[:, -10:] = 0
        shifted = np.roll(old, 10, axis=1)
        before = {"front": (errors, old), "detail": (errors, old)}
        good = (errors - .01, old)
        after = {"front": good, "detail": (errors - .01, shifted)}
        scores = gate(before, after)
        self.assertGreater(scores["detail"]["lost_coverage"], .10)
        self.assertFalse(accept_colours(scores))
        self.assertFalse(accept_colours(gate(before, {"front": good})))
        self.assertTrue(accept_colours(gate(before, {"front": good, "detail": good})))

    def test_local_motion_retires_before_a_face_flips(self):
        seed = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]]
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        attempt = seed.copy()
        attempt[1] = [-4, 1, 0]
        self.assertFalse(valid_motion(seed, attempt, faces))
        result, restricted = safe_motion(seed, attempt, faces)
        self.assertGreater(restricted, 0)
        self.assertTrue(valid_motion(seed, result, faces))
        self.assertNotEqual(result[1, 0], seed[1, 0])

    def test_brightness_only_does_not_create_patch_pigment(self):
        log_rgb = np.broadcast_to(
            np.linspace(-3, -1, 25, dtype=np.float32).reshape(5, 5, 1), (5, 5, 3)
        )
        chroma = log_rgb - log_rgb.mean(2, keepdims=True)
        pixels = np.array([[[x + 0.5, 2.5] for x in range(5)]])
        _, energy = chromatic_patch(chroma, pixels)
        self.assertLess(energy[0], 1e-5)
        chroma = chroma.copy()
        chroma[:, 1, 0] += 0.1
        _, energy = chromatic_patch(chroma, pixels)
        self.assertGreater(energy[0], 0.05)

    def test_request_camera_round_trips_at_original_pixel_scale(self):
        box = np.array(list(np.ndindex(2, 2, 2)), float) * [46, 22, 19]
        payload = camera(82.5, -44.0, box, 640)
        copy = Sight.read({"size": 640, **payload.told()})
        expected = payload.project(box)[0]
        np.testing.assert_allclose(copy.project(box)[0], expected)
        self.assertGreater(expected.min(), 0.0)
        self.assertLess(expected.max(), 640.0)

    def test_oblique_request_precedes_more_views_of_a_well_seen_side(self):
        grid = np.linspace(-20.0, 20.0, 42)
        x, y = np.meshgrid(grid, grid)
        depth = 5 * np.exp(-((x - 2) ** 2 + (y + 3) ** 2) / 55)
        bottom = np.column_stack((x.ravel(), y.ravel(), depth.ravel()))
        top = bottom.copy()
        top[:, 2] = 16
        points = np.concatenate((bottom, top))
        cells = np.arange(len(bottom)).reshape(x.shape)
        a, b, c, d = (part.ravel() for part in
                      (cells[:-1, :-1], cells[:-1, 1:], cells[1:, 1:], cells[1:, :-1]))
        floor = np.column_stack((a, c, b))
        floor = np.concatenate((floor, np.column_stack((a, d, c))))
        edge = np.concatenate((cells[0, :-1], cells[:-1, -1],
                               cells[-1, :0:-1], cells[:0:-1, 0]))
        n = len(bottom)
        next_edge = np.roll(edge, -1)
        sides = np.concatenate((np.column_stack((edge, next_edge, next_edge + n)),
                                np.column_stack((edge, next_edge + n, edge + n))))
        faces = np.concatenate((floor, floor[:, ::-1] + n, sides))
        alternate = points.copy()
        alternate[:n, 2] *= 0.5
        alternate[n:, :2] *= 1.12
        angles = [(0, -90), (0, 90), (45, 40), (225, 40)]
        angles += [(yaw, 0) for yaw in range(0, 360, 45)]

        for flip, surface, prefix in (
            (1, "underside", "lowered"), (-1, "upper surface", "raised")
        ):
            with self.subTest(surface=surface):
                reflection = np.array([1, 1, flip])
                shape = points * reflection
                other = alternate * reflection
                triangles = faces if flip == 1 else faces[:, ::-1]
                views = [
                    evidence.View(str(i), camera(yaw, pitch * flip, shape, 150),
                                  Path(f"view_{i}.png"), "views", np.full((150, 150), 255))
                    for i, (yaw, pitch) in enumerate(angles)
                ]

                request = rank(shape, triangles, other, triangles, views, {}, count=1)[0]
                self.assertEqual(request["target_surface"], surface)
                self.assertTrue(-80 < request["pitch"] * flip < -12)
                self.assertTrue(request["name"].startswith(prefix + "_"))
                self.assertEqual(request["image"], request["name"] + ".png")

    def test_reserve_keeps_the_paired_image_out_as_well(self):
        cam = Sight(45.0, 35.0, 0.0, 4.0, [0, 0, 0], [96, 96], size=(192, 192))
        whole = evidence.View(
            "raised", cam, Path("example.png"), "views", np.ones((192, 192))
        )
        detail = evidence.View("lip", cam, Path("detail.png"), "details.standard")
        low = evidence.View(
            "lip (low side)", cam, Path("detail_low.png"), "details.low_side"
        )
        views = {v.name: v for v in (whole, detail, low)}
        self.assertEqual(
            carved_refine.holdout_views(views, ["lip"]), {"lip", "lip (low side)"}
        )
        with self.assertRaises(ValueError):
            carved_refine.holdout_views(views, ["lip (low side)"])


if __name__ == "__main__":
    unittest.main()
