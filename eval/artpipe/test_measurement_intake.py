"""Image reference readings retain the calibration uncertainty and the drawing tolerance."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe/workbench"))

from measurement_intake import convert


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.mark = {"name": "head.x", "where": "opposed edges in the front orthographic view",
                     "from_px": [12, 24], "to_px": [42, 64], "endpoint_uncertainty_px": 1, "tolerance": 0.2}
        self.spec = {"source": "calibrated sheet A", "pixels_per_mm": 5,
                     "relative_scale_uncertainty": 0.01, "spans": [self.mark]}

    def test_a_calibrated_span_remains_image_evidence(self):
        row, = convert(self.spec)
        self.assertEqual(row["value"], 10)
        self.assertEqual(row["kind"], "reference")
        self.assertEqual(row["tolerance"], 0.2)
        self.assertAlmostEqual(row["uncertainty_mm"], 52 / 4.95 - 10)

    def test_invalid_calibration_and_duplicate_marks_fail(self):
        with self.assertRaisesRegex(ValueError, "orthographic scale"):
            convert(dict(self.spec, pixels_per_mm=0))
        with self.assertRaisesRegex(ValueError, "unique"):
            convert(dict(self.spec, spans=[self.mark, self.mark]))
