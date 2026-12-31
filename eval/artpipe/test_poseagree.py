"""Pose agreement (eval/artpipe/refset/poseagree.py) on synthetic re-posed figures."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe/refset"))
import poseagree as PA  # noqa: E402

SKIN = (236, 196, 176)
HAIR = (120, 60, 170)
BAND = {"hair_hue": (255, 290)}   # this fixture's hair hue; real callers pass their character's
BODY = (245, 245, 250)
BG = (200, 200, 200)


def figure(arm):
    """A torso, a hair strip on each side and one arm: 'down' beside the torso or 'out' across the hair."""
    im = np.zeros((400, 300, 3), np.uint8)
    im[:] = BG
    im[60:300, 120:180] = BODY
    im[40:330, 60:90] = HAIR
    im[40:330, 210:240] = HAIR
    if arm == "down":
        im[80:250, 100:118] = SKIN
    else:
        for i in range(150):     # diagonal arm from the shoulder over the left hair strip
            y, x = 80 + i, 118 - int(i * 0.7)
            im[y:y + 16, max(x - 9, 0):x + 9] = SKIN
    return im


def limits():
    return json.loads((ROOT / "workflows/artpipe/refset/acceptance.json").read_text())["pose_agreement"]["max"]


class PoseAgreeTest(unittest.TestCase):
    def test_identity_is_clean(self):
        src = figure("down")
        m = PA.measure(src, src.copy(), BAND)
        assert (m["outside_change"], m["behind_change"], m["islands"]) == (0.0, 0.0, 0)

    def test_clean_repose_passes(self):
        src, good = figure("down"), figure("out")
        m = PA.measure(src, good)
        assert PA.verdict(m, limits())["ok"], m
        assert m["new_px"] > 0 and m["old_px"] > 0

    def test_loose_hair_and_redrawn_strands_fail(self):
        src, bad = figure("down"), figure("out")
        bad[150:160, 100:108] = HAIR              # a loose piece where the old arm was
        bad[200:300, 60:90] = (30, 120, 200)      # hair behind the arm redrawn in another colour
        m = PA.measure(src, bad, BAND)
        v = PA.verdict(m, limits())
        assert not v["ok"]
        assert m["islands"] >= 1 and m["behind_change"] > limits()["behind_change"]

    def test_global_redraw_fails_outside(self):
        src, bad = figure("down"), figure("out")
        bad[60:300, 120:180] = (170, 190, 240)    # the dress repainted a different colour
        m = PA.measure(src, bad)
        assert m["outside_change"] > limits()["outside_change"]

    def test_hair_hue_band_is_the_callers(self):
        src, bad = figure("down"), figure("out")
        bad[150:160, 100:108] = HAIR              # a loose hair-coloured piece
        self.assertGreaterEqual(PA.measure(src, bad, BAND)["islands"], 1)
        self.assertEqual(PA.measure(src, bad, {"hair_hue": (0, 40)})["islands"], 0)
        self.assertIsNone(PA.measure(src, bad)["islands"])   # no built-in hair colour
        red = np.zeros((1, 2, 3), np.uint8)
        red[0, 0], red[0, 1] = (200, 30, 60), (200, 60, 30)      # hues about 350 and 10
        self.assertTrue(PA.hair(red, (340, 20)).all())          # a band may wrap through 0
        self.assertNotIn("islands", PA.verdict(PA.measure(src, bad), limits())["failed"])

    def test_canvas_mismatch_raises(self):
        src = figure("down")
        try:
            PA.measure(src, src[:-1])
        except ValueError:
            return
        raise AssertionError("expected a ValueError")


if __name__ == "__main__":
    unittest.main()
