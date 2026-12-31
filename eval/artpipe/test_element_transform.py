"""Offline pixel and affine contracts for deterministic element moves."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import element_transform as edit


class ElementTransformTests(unittest.TestCase):
    def test_validate_supported_moves_and_boundary_values(self):
        base = {"kind": "edit", "id": "move", "seed": 3, "input": "source.png",
                "fill": "none", "seam_width": 1}
        edit.validate({**base, "transform": [
            {"name": "lift", "from": "second.png", "from_mask": "mask.png", "box": [1, 2, 3, 5]},
            {"name": "move", "mask": "mask.png", "anchor": [0, 1], "offset": [2, 3],
             "scale": [0.05, 20], "blend": "poisson", "mirror": True, "rotate": -90},
            {"name": "same", "mask": "mask.png"},
        ]})
        self.assertIsNone(edit.validate({"kind": "edit"}))
        self.assertEqual(edit.EVIDENCE, {"seam.png": "image", "moved.png": "image", "transform.json": "json"})

    def test_validate_rejects_invalid_moves(self):
        move = {"name": "part", "mask": "mask.png"}
        cases = [
            (None, "nonempty list"), ([], "nonempty list"), ([3], "each transform"),
            ([{"mask": "mask.png"}], "each transform"), ([{**move, "other": 1}], "each transform"),
            ([{**move, "name": " "}], "distinct nonempty"), ([move, move], "distinct nonempty"),
            ([{**move, "from": "other.png"}], "from needs from_mask"),
            ([{"name": "part"}], "needs mask"),
        ]
        for fields, message in (
            ({"box": [1, 2, 3, 4], "scale": 1}, "box places"),
            ({"box": [1, 2, 1, 4]}, "box is"), ({"box": [1, 2, 3, 2]}, "box is"),
            ({"box": [True, 2, 3, 4]}, "box is"), ({"box": [1, 2, 3]}, "box is"),
            ({"scale": 0.049}, "scale is"), ({"scale": [1]}, "scale is"),
            ({"offset": [1, "2"]}, "offset is"), ({"anchor": [1]}, "anchor is"),
            ({"mirror": 1}, "mirror is"), ({"rotate": True}, "mirror is"),
            ({"blend": "mix"}, "blend is"),
        ):
            cases.append(([{**move, **fields}], message))
        for entries, message in cases:
            with self.subTest(entries=entries), self.assertRaisesRegex(ValueError, message):
                edit.validate({"transform": entries})
        with self.assertRaisesRegex(ValueError, "each transform takes name and some of") as error:
            edit.validate({"transform": [{**move, "unknown": 1}]})
        self.assertEqual(str(error.exception), "each transform takes name and some of "
                         "['anchor', 'blend', 'box', 'from', 'from_mask', 'mask', 'mirror', 'offset', 'rotate', 'scale']")
        for fields, message in (
            ({"fill": "invalid"}, "fill is"), ({"seam_width": 0}, "seam_width"),
            ({"seam_width": True}, "seam_width"), ({"seam_width": 65}, "seam_width"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, message):
                edit.validate({"transform": [move], **fields})

    def test_affine_places_box_and_rotates_about_explicit_anchor(self):
        bbox = (2, 4, 6, 10)
        cases = [
            ({"box": [10, 20, 18, 23]}, [[2, 0, 6], [0, 0.5, 18]]),
            ({"scale": 2}, [[2, 0, -4], [0, 2, -7]]),
            ({"anchor": [5, 6], "offset": [7, -2], "scale": [2, 3], "rotate": 90, "mirror": True},
             [[0, -3, 30], [-2, 0, 14]]),
            ({}, [[1, 0, 0], [0, 1, 0]]),
        ]
        for item, expected in cases:
            with self.subTest(item=item):
                np.testing.assert_allclose(edit._matrix(item, bbox), expected, atol=1e-12)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def save(self, name, image):
        image.save(self.root / name)
        return name

    def read(self, name):
        with Image.open(self.root / name) as image:
            return np.array(image)

    def run_edit(self, items, **fields):
        job = {"input": "source.png", "transform": items, **fields}
        edit.validate(job)
        return edit.run(job, self.root, self.root.__truediv__)

    def test_move_writes_exact_pixels_and_seam_with_protection(self):
        source = Image.new("RGBA", (25, 20), (30, 60, 90, 255))
        source.paste((230, 20, 10, 255), (3, 4, 5, 6))
        self.save("source.png", source)
        mask = Image.new("L", source.size)
        mask.paste(255, (3, 4, 5, 6))
        self.save("mask.png", mask)
        protect = Image.new("L", source.size)
        protect.putpixel((13, 8), 255)
        protect.putpixel((14, 8), 128)
        self.save("protect.png", protect)

        result = self.run_edit([{"name": "part", "mask": "mask.png", "offset": [10, 4]}],
                               protect="protect.png", fill="none", seam_width=1)
        self.assertEqual(result, self.root / "edited.png")
        self.assertEqual(json.loads((self.root / "changes.json").read_text())["names"], ["part"])
        expected = np.array(source)
        expected[8:10, 13:15] = (230, 20, 10, 255)
        np.testing.assert_array_equal(self.read("moved.png"), expected)
        expected[8, 13] = (30, 60, 90, 255)
        expected[8, 14] = (130, 40, 50, 255)
        np.testing.assert_array_equal(self.read("edited.png"), expected)
        seam = np.zeros((20, 25), np.uint8)
        for x, y in ((3, 4), (13, 8)):
            seam[y - 1:y + 3, x:x + 2] = 255
            seam[y:y + 2, x - 1:x + 3] = 255
        seam[8, 13] = 0
        np.testing.assert_array_equal(self.read("seam.png"), seam)
        self.assertEqual(json.loads((self.root / "transform.json").read_text()), {
            "entries": [{"name": "part", "matrix": [[1, 0, 10], [0, 1, 4]]}],
            "vacated_pixels": 4, "filled_pixels": 4, "seam_pixels": 23, "fill": "none",
        })
        self.save("protect.png", Image.new("L", (1, 1)))
        with self.assertRaisesRegex(ValueError, "protect must match the input"):
            self.run_edit([{"name": "part", "mask": "mask.png"}], protect="protect.png")

    def test_external_element_multiplies_source_alpha_by_mask(self):
        self.save("source.png", Image.new("RGBA", (20, 20), (0, 0, 40, 255)))
        self.save("other.png", Image.new("RGBA", (4, 4), (200, 100, 0, 128)))
        self.save("mask.png", Image.new("L", (4, 4), 128))
        self.run_edit([{"name": "overlay", "from": "other.png", "from_mask": "mask.png",
                        "offset": [8, 7]}])
        expected = np.full((20, 20, 4), (0, 0, 40, 255), dtype=np.uint8)
        expected[7:11, 8:12] = (50, 25, 30, 255)
        np.testing.assert_array_equal(self.read("edited.png"), expected)
        record = json.loads((self.root / "transform.json").read_text())
        self.assertEqual((record["vacated_pixels"], record["filled_pixels"], record["fill"]), (0, 0, "telea"))
        self.assertEqual(record["seam_pixels"], 172)
        self.save("mask.png", Image.new("L", (4, 4), 0))
        with self.assertRaisesRegex(ValueError, "from_mask must match"):
            self.run_edit([{"name": "overlay", "from": "other.png", "from_mask": "mask.png"}])

    def test_default_seam_width_leaves_large_element_interior_clear(self):
        self.save("source.png", Image.new("RGBA", (31, 31), (0, 0, 0, 255)))
        self.save("other.png", Image.new("RGBA", (15, 15), (100, 150, 200, 255)))
        self.save("mask.png", Image.new("L", (15, 15), 255))
        self.run_edit([{"name": "part", "from": "other.png", "from_mask": "mask.png", "offset": [8, 8]}])
        seam = self.read("seam.png")
        self.assertEqual(seam[15, 14:17].tolist(), [255, 0, 255])

    def test_seam_keeps_positive_protection_weight_at_requested_width(self):
        self.save("source.png", Image.new("RGBA", (13, 13), (20, 40, 60, 255)))
        self.save("other.png", Image.new("RGBA", (1, 1), (120, 160, 200, 255)))
        self.save("mask.png", Image.new("L", (1, 1), 255))
        protect = Image.new("L", (13, 13))
        protect.putpixel((6, 6), 254)
        self.save("protect.png", protect)
        self.run_edit([{"name": "part", "from": "other.png", "from_mask": "mask.png", "offset": [6, 6]}],
                      protect="protect.png", seam_width=1)
        self.assertEqual(self.read("changes.png")[6, 4:9, 3].tolist(), [0, 255, 1, 255, 0])
        self.assertEqual(self.read("seam.png")[6, 4:9].tolist(), [0, 255, 255, 255, 0])

    def test_telea_leaves_destination_outside_inpaint_mask(self):
        source = Image.new("RGBA", (20, 16), (40, 50, 60, 255))
        source.paste((200, 100, 0, 255), (4, 6, 6, 8))
        self.save("source.png", source)
        mask = Image.new("L", source.size)
        mask.paste(255, (4, 6, 6, 8))
        self.save("mask.png", mask)
        with mock.patch.object(cv2, "inpaint", wraps=cv2.inpaint) as inpaint:
            self.run_edit([{"name": "part", "mask": "mask.png", "offset": [2, 0]}])
        _, region, radius, mode = inpaint.call_args.args
        self.assertEqual((radius, mode), (5, cv2.INPAINT_TELEA))
        self.assertEqual(region[6:8, 4:8].tolist(), [[255, 255, 0, 0]] * 2)
        self.assertEqual(self.read("moved.png")[6, 6].tolist(), [200, 100, 0, 255])

    def test_one_level_mask_is_vacated_but_does_not_cover_destination(self):
        self.save("source.png", Image.new("RGBA", (19, 19), (60, 100, 150, 255)))
        mask = Image.new("L", (19, 19))
        mask.putpixel((9, 9), 1)
        self.save("mask.png", mask)
        self.run_edit([{"name": "part", "mask": "mask.png"}], fill="none")
        record = json.loads((self.root / "transform.json").read_text())
        self.assertEqual((record["vacated_pixels"], record["filled_pixels"], record["seam_pixels"]), (1, 1, 85))
        self.assertEqual(np.count_nonzero(self.read("changes.png")[..., 3]), 85)

    def test_poisson_passes_aligned_gradient_region_and_masks_output(self):
        self.save("source.png", Image.new("RGBA", (25, 23), (30, 60, 90, 255)))
        other = Image.new("RGBA", (9, 7), (12, 10, 8, 255))
        other.paste((150, 120, 100, 255), (2, 2, 7, 5))
        self.save("other.png", other)
        self.save("mask.png", Image.new("L", other.size, 255))

        def clone(src, dest, mask, center, mode):
            self.assertEqual(src.shape, (13, 15, 3))
            self.assertEqual(center, (7, 6))
            self.assertEqual(mode, cv2.NORMAL_CLONE)
            np.testing.assert_array_equal(src[0, 0], [12, 10, 8])
            np.testing.assert_array_equal(src[5, 5], [150, 120, 100])
            self.assertTrue(np.all(dest == [30, 60, 90]))
            expected = np.zeros((13, 15), np.uint8)
            expected[3:10, 3:12] = 255
            np.testing.assert_array_equal(mask, expected)
            return np.full_like(dest, (140, 110, 80))

        with mock.patch.object(cv2, "seamlessClone", side_effect=clone) as cloned:
            self.run_edit([{"name": "overlay", "from": "other.png", "from_mask": "mask.png",
                            "offset": [8, 7], "blend": "poisson"}], seam_width=1)
        cloned.assert_called_once()
        expected = np.full((23, 25, 4), (30, 60, 90, 255), np.uint8)
        expected[7:14, 8:17] = (140, 110, 80, 255)
        np.testing.assert_array_equal(self.read("edited.png"), expected)
