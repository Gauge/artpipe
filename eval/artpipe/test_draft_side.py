"""The note beside each draft: how much wider or narrower its body came back than the first picture shows it."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))

import draft_side
import segment


class DraftSide(unittest.TestCase):
    def _picture(self, folder, coat, arm=None):
        image = np.full((300, 300, 3), (200, 180, 150), np.uint8)
        image[60:260, 100:coat] = (60, 90, 150)
        if arm:
            image[60:200, arm[0]:arm[1]] = (190, 60, 60)
        Image.fromarray(image).save(folder)
        return folder

    def test_a_wider_and_a_narrower_body_are_told_beside_the_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._picture(root / "first.png", 180, (150, 210))      # below the arm the coat ends at 180
            drafts = {"wide": self._picture(root / "wide.png", 200), "narrow": self._picture(root / "narrow.png", 168), "same": self._picture(root / "same.png", 180)}

            def outlines(batch, **kw):
                docs = []
                for row in batch:
                    out, picture = Path(row["out"]), np.asarray(Image.open(row["image"]))
                    out.mkdir(parents=True, exist_ok=True)
                    red = picture[..., 0] == 190
                    for name, mask in (("body", red | (picture[..., 2] == 150) & (picture[..., 0] == 60)), ("arm", red)):
                        Image.fromarray(mask.astype(np.uint8) * 255).save(out / f"{name}.png")
                    docs.append({"parts": [{"name": n, "found": n != "sleeve" and n != "hand", "mask": f"{n}.png"} for n in row["parts"]]})
                return docs

            with mock.patch.object(segment, "segment_batch", side_effect=outlines):
                said = draft_side.widths(first, drafts, root / "out")
            self.assertAlmostEqual(said["wide"]["wider_px"], 20, delta=3)
            self.assertLessEqual(said["wide"]["narrower_px"], 2)
            self.assertAlmostEqual(said["narrow"]["narrower_px"], 12, delta=3)
            self.assertLessEqual(max(said["same"].values()), 2)

    def test_the_chain_of_drafts_leads_back_to_the_first_picture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._picture(root / "first.png", 180)
            before = first
            for name in ("one", "two"):
                (root / name / "candidates").mkdir(parents=True)
                (root / name / "removal.json").write_text(json.dumps({"picture": str(before)}))
                before = self._picture(root / name / "candidates/whole_1.png", 180)
            self.assertEqual(draft_side.first_picture(before), first)
            self.assertIsNone(draft_side.first_picture(first))


class Asked(unittest.TestCase):
    """The body is only measured where a job asks for it, and then plan and doctor name the finder."""
    STEP = {"id": "off", "kind": "edit", "operation": "remove", "keep_unchanged": True, "input": "a.png", "seed": 1, "box": [1, 1, 9, 9], "box_mode": "rectangle"}

    def test_the_finder_is_named_only_where_the_body_is_measured(self):
        import block_needs
        self.assertNotIn("sam3", block_needs.groups(self.STEP))
        self.assertIn("sam3", block_needs.groups({**self.STEP, "body_side": True}))

    def test_a_join_of_saved_drafts_cannot_ask_for_it(self):
        import contract
        with tempfile.TemporaryDirectory() as tmp:
            picture = Path(tmp) / "a.png"
            Image.new("RGB", (64, 64)).save(picture)
            step = {**self.STEP, "input": str(picture), "behind": "the wall"}
            contract.step({**step, "body_side": True}, {}, Path)
            with self.assertRaisesRegex(ValueError, "body_side is true or false"):
                contract.step({**step, "body_side": "yes"}, {}, Path)
            with self.assertRaisesRegex(ValueError, "fresh removal"):
                contract.step({**step, "body_side": True, "rejoin": str(Path(tmp) / "removal.json")}, {}, Path)
            with self.assertRaisesRegex(ValueError, "only for removing"):
                contract.step({**step, "operation": "replace", "prompt": "a red coat", "body_side": True}, {}, Path)


if __name__ == "__main__":
    unittest.main()
