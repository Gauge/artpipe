"""Check the planner's published look consumers independently of import-time fixtures."""

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))


class LookRegistrationTests(unittest.TestCase):
    def test_description_lists_draw_repair_edit_and_pose_consumers(self):
        import looklock

        self.assertEqual(looklock.DESCRIPTION["use"]["steps"], [
            "image", "background", "character", "portrait", "icon", "prop", "texture", "illustration",
            "repair", "inpaint", "outpaint", "img2img", "edit", "pose",
        ])
