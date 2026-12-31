"""Offline validation tests for photoscan planning."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))


class PhotoscanPlanTests(unittest.TestCase):
    def test_plan_check_camera_and_measurement_boundaries(self):
        from capabilities.photoscan import plan

        anchors = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
        pixels = [[0, 0], [1, 0], [0, 1], [1, 1], None]
        step = {"views": ["$front", "$left", "$right"], "anchors": anchors, "pixels": [pixels] * 4,
                "intrinsics": [.5, .5, 0, 0], "bounds": [[0, 0, 0], [1, 1, 1]],
                "distances": [[0, 0, 1, 1, 1]]}
        plan.validate(step)
        for options, diagnostic in (
            ({"views": step["views"][:2], "pixels": [pixels] * 3}, "Supply at least three views and pixels for each followed by the holdout"),
            ({"intrinsics": [.5, 0, 0, 0]}, "Expected intrinsics [fx,fy,cx,cy] with positive focal lengths"),
            ({"intrinsics": (.5, .5, 0, 0)}, "Expected intrinsics [fx,fy,cx,cy] with positive focal lengths"),
            ({"intrinsics": [.5, .5, 0, float("nan")]}, "Expected intrinsics [fx,fy,cx,cy] with positive focal lengths"),
            ({"anchors": anchors[:3], "pixels": [pixels[:3]] * 4}, "Supply four or more [x,y,z] anchors in metres"),
            ({"anchors": [anchors[0][:2], *anchors[1:]]}, "Supply four or more [x,y,z] anchors in metres"),
            ({"pixels": [tuple(pixels)] * 4}, "Give [u,v] pixels or null per anchor with at least four visible"),
            ({"pixels": [[[0], *pixels[1:]]] * 4}, "Give [u,v] pixels or null per anchor with at least four visible"),
            ({"bounds": [[0, 0, 0], [1, 1, 0]]}, "Expected bounds as increasing [min,max] XYZ vectors"),
            ({"bounds": [[0, 0], [1, 1, 1]]}, "Expected bounds as increasing [min,max] XYZ vectors"),
            ({"distances": [[0, 0, 1, -1, 1]]}, "Supply distances as [u1,v1,u2,v2,metres] using distinct integer pixels"),
            ({"distances": [[0, 0, 1, 1, 0]]}, "Supply distances as [u1,v1,u2,v2,metres] using distinct integer pixels"),
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as error:
                    plan.validate({**step, **options})
                self.assertEqual(str(error.exception), diagnostic)
