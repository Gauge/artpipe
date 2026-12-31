import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reviewer_checks_r8 as R


class Intent(unittest.TestCase):
    def test_norm_checks_switch_off_on_declared_intent(self):
        brief = {"subject_kind": "figure", "style": "anime", "aligned": False}
        on = {c[0] for c in R.CHECKS if R.applies(c, brief)[0]}
        self.assertTrue({"body_ratios", "hand_state", "tag_shift"} <= on)
        brief["intent"] = R.declared_intent("surreal poster with deliberate distortion")
        self.assertEqual(brief["intent"], ["deliberate_distortion", "surreal"])
        off = {c[0] for c in R.CHECKS if R.applies(c, brief)[0]}
        self.assertFalse({c[0] for c in R.CHECKS if R.CHECK_CLASS[c[0]] == "norm"} & off)
        self.assertIn("quality", off); self.assertIn("palette", off)
        self.assertIn("does not apply", R.applies(R.CHECKS[3], brief)[1])


if __name__ == "__main__":
    unittest.main()
