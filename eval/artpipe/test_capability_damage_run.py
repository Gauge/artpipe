"""Pixel and published-asset contracts for CPU decal composition."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.damage import run


class DamageRunTests(unittest.TestCase):
    def test_image_decode_preserves_alpha_and_rejects_wrong_bit_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            Image.new("LA", (2, 3), (17, 128)).save(path)
            self.assertEqual(run._read(path).getpixel((1, 2)), (17, 17, 17, 128))
            indexed = Image.new("P", (1, 1), 0)
            indexed.putpalette([50, 75, 100] + [0] * 765)
            indexed.save(path, transparency=0)
            self.assertEqual(run._read(path).getpixel((0, 0)), (50, 75, 100, 0))
            Image.new("I;16", (1, 1), 511).save(path)
            with self.assertRaisesRegex(ValueError, "^Use 8-bit maps or decals$"):
                run._read(path)

    def test_stamp_hits_only_visible_pixels_and_tangent_vectors_are_renormalized(self):
        albedo = np.array([[[20, 40, 60, 0], [20, 40, 60, 1], [20, 40, 60, 255]]], dtype=np.uint8)
        normal = np.array([[[128, 128, 255, 255]] * 3], dtype=np.uint8)
        maps = {"albedo": albedo.copy(), "normal": normal.copy()}
        dirty = {role: np.zeros((1, 3), bool) for role in maps}
        paint = Image.new("RGBA", (3, 1))
        paint.putdata([(100, 0, 0, 255), (100, 0, 0, 128), (100, 0, 0, 0)])
        tilt = Image.new("RGBA", (1, 1), (255, 128, 128, 128))
        run._stamp(maps, dirty, [paint, tilt], [0, 0, 3, 1], {
            "uv": [0, 0, 1, 1], "paint": {"albedo": 0, "normal": 1},
        })
        np.testing.assert_array_equal(maps["albedo"], [[[20, 40, 60, 0], [60, 20, 30, 1], [20, 40, 60, 255]]])
        np.testing.assert_array_equal(dirty["albedo"], [[False, True, False]])
        np.testing.assert_array_equal(maps["normal"], [[[128, 128, 255, 255], [218, 128, 217, 255], [218, 128, 217, 255]]])
        np.testing.assert_array_equal(dirty["normal"], [[False, True, True]])
        # The mixed vector rounds to unit length in float32 and must remain accepted.
        maps["normal"][0, 1, :3] = [147, 145, 251]
        unit = Image.new("RGBA", (1, 1), (44, 21, 234, 128))
        run._stamp(maps, dirty, [unit], [1, 0, 1, 1], {"uv": [0, 0, 1, 1], "paint": {"normal": 0}})
        np.testing.assert_array_equal(maps["normal"][0, 1], [95, 83, 242, 255])
        eraser = Image.new("RGBA", (1, 1), (0, 0, 0, 128))
        maps["albedo"][0, 2, 3] = 128
        run._stamp(maps, dirty, [eraser], [2, 0, 1, 1], {"uv": [0, 0, 1, 1], "erase": 0})
        np.testing.assert_array_equal(maps["albedo"][0, 2], [20, 40, 60, 64])

    def test_run_exports_registered_damage_masks_and_typed_asset_maps(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, mode, size, pixel in (
                ("base", "RGBA", (5, 4), (20, 40, 60, 255)),
                ("normal", "RGB", (5, 4), (128, 128, 255)),
                ("light", "RGB", (5, 4), (10, 10, 10)),
                ("decal", "RGBA", (1, 1), (100, 0, 0, 128)),
                ("small", "RGB", (4, 4), (0, 0, 0)),
            ):
                Image.new(mode, size, pixel).save(root / f"{name}.png")
            step = {"roles": ["albedo", "normal", "emissive"], "images": ["base.png", "normal.png", "light.png"],
                    "decals": ["decal.png"], "normal_y": "up",
                    "stamps": [{"state": "worn", "uv": [.6, .5, .4, .5], "paint": {"emissive": 0}}]}
            reject = root / "invalid"
            reject.mkdir()
            with self.assertRaisesRegex(ValueError, "^Facing 0 requires registered maps$"):
                run.run({**step, "images": ["base.png", "small.png", "light.png"]}, reject, root.joinpath, None)
            with self.assertRaisesRegex(ValueError, "^Part outside facing 0$"):
                run.run({**step, "parts": [[1, 0, 5, 3]]}, reject, root.joinpath, None)
            for dest_name, option in (("default", {}), ("custom", {"parts": [[1, 0, 4, 4]], "pivots": [[.3, .7]]})):
                dest = root / dest_name
                dest.mkdir()
                path = run.run({**step, **option}, dest, root.joinpath, None)
                fixture = json.loads(path.read_text(encoding="utf-8"))
                intact, worn, broken = fixture["sets"]
                self.assertEqual(worn["size"], [5, 4])
                self.assertEqual(worn["part"], option.get("parts", [[0, 0, 5, 4]])[0])
                self.assertEqual(broken["changed"], {"albedo": 0, "normal": 0, "emissive": worn["changed"]["emissive"]})
                with Image.open(dest / worn["mask"]) as mask:
                    self.assertEqual(mask.getbbox(), (3, 2, 5, 4))
                with Image.open(dest / worn["files"]["emissive"]) as image:
                    self.assertEqual(image.getpixel((4, 3)), (55, 5, 5, 255))
                    self.assertEqual(image.getpixel((1, 0)), (10, 10, 10, 255))
                self.assertEqual(run.measure({**step, **option}, path), {"untouched": True, "registered": True})
                report = run.asset(step, path, {"kind": "damage"})
                self.assertEqual(report["attachments"], {"damage": "damage.json"})
                self.assertEqual(report["provenance"], {"kind": "damage"})
                self.assertEqual(report["pages"][0], {
                    "image": intact["files"]["albedo"], "role": "albedo", "alpha": "straight", "size": [5, 4],
                    "maps": {
                        "normal": {"path": intact["files"]["normal"], "color_space": "linear", "space": "tangent", "y": "up"},
                        "emissive": {"path": intact["files"]["emissive"], "color_space": "srgb"},
                        "damage": {"path": intact["mask"], "color_space": "linear"},
                    },
                })
                expected_frame = {"page": 0, "rect": [0, 0, 5, 4]}
                if option:
                    expected_frame["pivot"] = [.3, .7]
                self.assertEqual(report["frames"][0], expected_frame)
