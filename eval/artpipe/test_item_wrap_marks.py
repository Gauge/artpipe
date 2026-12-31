"""Fitting labels are registered in the camera of the peel."""
from pathlib import Path
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_wrap_marks as wm  # noqa: E402


class WrapMarks(unittest.TestCase):
    def test_disappearing_inset_and_occluders(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"shirt"
            before = folder.parent/"outer/labels/000"
            after = folder/"labels/000"
            for path in (before, after):
                path.mkdir(parents=True)
            image = np.zeros((160, 100, 4), np.uint8)
            image[20:130, 10:90] = [55, 50, 45, 255]
            cv.imwrite(str(folder/"object_000.png"), image)
            for label, (x, y) in {"figure":(10,90), "shirt":(10,40), "mail":(40,65),
                                  "hand":(65,75), "hair":(75,82), "other":(82,90)}.items():
                mask = np.zeros(image.shape[:2], np.uint8)
                mask[20:130, x:y] = 255
                cv.imwrite(str(before/f"{label}.png"), mask)
                if label in ("figure", "hand", "hair"):
                    cv.imwrite(str(after/f"{label}.png"), mask)
            row = dict(id="shirt", kind="cloth", material="cloth and mail",
                       _before="outer", _layers=["other", "shirt"])
            files = wm.write(folder, row)
            self.assertIn("material_mail_000.png", files)
            mask = wm.binary(folder/"mask_000.png")
            unknown = wm.binary(folder/"unknown_000.png")
            self.assertTrue(mask[40, 50])
            self.assertTrue(unknown[40, 65] and unknown[40, 78])
            self.assertFalse(mask[40, 85] or (mask & unknown).any())
            self.assertEqual(wm.binary(folder/"material_mail_000.png").sum(), 25*110)

    def test_pattern_not_hue(self):
        image = np.full((100, 100, 4), 50, np.uint8)
        image[..., 3] = 255
        image[20:80:2, 20:80:2, :3] = 95
        masks = wm.textiles(image, {"material":"mail and cloth"}, {})
        self.assertTrue(masks["mail"][40, 40])
        self.assertFalse(masks["mail"][:, :10].any())
        self.assertTrue((masks["mail"] ^ masks["cloth"]).all())
