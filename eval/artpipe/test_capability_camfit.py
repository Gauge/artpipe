import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.camfit import plan, run


class RoomTests(unittest.TestCase):
    def test_metric_reconstruction(self):
        step = json.loads((ROOT / "workflows/artpipe/camfit.json").read_text())["steps"][-1]
        plan.validate(step)
        K, R, t, errors = run.fit(step, (64, 48))
        self.assertAlmostEqual(K[0, 0], 32, places=3)
        np.testing.assert_allclose(-R.T @ t, [3.6, 1.5, 4.8], atol=.001)
        self.assertLess(max(errors["line_px"] + errors["anchor_px"]), .001)
        step["lines"]["y"] = [[32, 32, 32, 16], [48, 36, 48, 12]]
        del step["lines"]["z"]
        with self.assertRaisesRegex(ValueError, "focal_px"):
            run.fit(step, (64, 48))
        _, R, t, _ = run.fit(dict(step, focal_px=32), (64, 48))
        np.testing.assert_allclose(-R.T @ t, [3.6, 1.5, 4.8], atol=.001)
        step["anchors"] = [[i, 0, 0, i, 16] for i in range(3)]
        with self.assertRaisesRegex(ValueError, "collinear"):
            run.fit(dict(step, focal_px=32), (64, 48))

    def test_degenerate_measurements(self):
        with self.assertRaisesRegex(ValueError, "Coincident"):
            run.vanishing(np.array([[0, 0, 5, 5], [1, 1, 7, 7]]), np.zeros(2), 8)
