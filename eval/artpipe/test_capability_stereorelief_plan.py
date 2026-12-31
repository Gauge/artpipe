"""Offline validation tests for stereorelief planning."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))


class StereoreliefPlanTests(unittest.TestCase):
    def test_calibration_plan_validates_full_and_rectified_cameras(self):
        from capabilities.stereorelief import plan

        step = {"disparities": 32, "block": 3}
        intrinsics = [[.5, 0, 3], [0, .5, 0], [0, 0, 1]]
        camera = {"K1": intrinsics, "K2": intrinsics, "R": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
                  "T": [-.2, 0, 0]}
        rectified = {"focal_px": .5, "baseline_m": .1, "cx": 2, "cy": 3, "cx_offset": 0}
        plan.validate({**step, "calibration": rectified})
        for size in (4, 5, 8, 12, 14):
            with self.subTest(size=size):
                plan.validate({**step, "calibration": {**camera, "D1": [0] * size, "D2": [0] * size}})
        for bad in ({"disparities": 33}, {"block": 4}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "^Use a multiple of 16 disparities and an odd block$"):
                plan.validate({**step, **bad, "calibration": camera})
        translation = "^Use horizontal stereo translation T with negative x in metres$"
        positive = "^Use positive focal_px and baseline_m$"
        for calibration, diagnostic in (
            ({**camera, "K1": intrinsics[:2]}, "^Expected 3x3 K1$"),
            ({**camera, "K2": [[0, 0, 3], intrinsics[1], intrinsics[2]]}, "^Expected positive focal lengths$"),
            ({**camera, "K1": [tuple(intrinsics[0]), *intrinsics[1:]]}, "^Expected 3x3 K1$"),
            ({**camera, "K1": [[.5, 0, float("inf")], *intrinsics[1:]]}, "^Expected 3x3 K1$"),
            ({**camera, "T": [-.2, 0]}, translation),
            ({**camera, "T": [.5, 0, 0]}, translation),
            ({**camera, "T": [0, 0, 0]}, translation),
            ({**camera, "T": [-.2, .2, 0]}, translation),
            ({**camera, "D1": [0] * 3}, "^Invalid distortion vector D1$"),
            ({**camera, "D2": [0] * 3}, "^Invalid distortion vector D2$"),
            ({**rectified, "focal_px": 0}, positive),
            ({**rectified, "baseline_m": 0}, positive),
            ({k: v for k, v in rectified.items() if k != "focal_px"}, positive),
            ({k: v for k, v in rectified.items() if k != "baseline_m"}, positive),
            ({**rectified, "cx": "bad"}, positive),
            ({**rectified, "extra": 0}, r"^Unexpected calibration fields \['extra'\]$"),
        ):
            with self.subTest(calibration=calibration), self.assertRaisesRegex(ValueError, diagnostic):
                plan.validate({**step, "calibration": calibration})
