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

from capabilities.billboardfx import run


class BillboardTests(unittest.TestCase):
    def test_light_and_hold(self):
        import numpy as np
        from capabilities.billboardfx.scene import light
        from capabilities.billboardfx.run import flow

        a = np.full((9, 12), .5)
        maps = light(a, 4)
        self.assertTrue(np.allclose(maps[:, :, 0], maps[:, ::-1, 3]))
        self.assertTrue(np.allclose(maps[:, :, 1], maps[::-1, :, 4]))
        self.assertGreater(maps[0, 0, 1], maps[-1, 0, 1])
        self.assertTrue((maps[..., 2] > maps[..., 5]).all())
        np.testing.assert_array_equal(flow(np.zeros((9, 12, 4), np.uint8), None, 8),
                                      np.full((9, 12, 2), 128, np.uint8))

    def test_flow_guide_alpha_mask_and_signed_encoding(self):
        current = np.array([[[128, 50, 0, 255], [20, 40, 60, 128], [255, 255, 255, 0]],
                            [[0, 0, 0, 1], [255, 0, 0, 100], [20, 0, 0, 200]]], np.uint8)
        following = current[:, ::-1]
        vectors = np.array([[[-12, 12], [-8, 8], [2, 3]],
                            [[1, -1], [-4, 4], [0, -2]]], np.float32)
        with mock.patch.object(cv2, "calcOpticalFlowFarneback", return_value=vectors) as calc:
            encoded = run.flow(current, following, 8)
        start, end, *settings = calc.call_args.args
        np.testing.assert_array_equal(start, [[192, 79, 0], [0, 100, 108]])
        np.testing.assert_array_equal(end, start[:, ::-1])
        self.assertEqual(settings, [None, .5, 3, 15, 3, 5, 1.2, 0])
        np.testing.assert_array_equal(encoded, [[[1, 255], [1, 255], [128, 128]],
                                                [[144, 112], [64, 192], [128, 96]]])


class BillboardExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    @staticmethod
    def atlas(pad=1, count=2):
        actual = 0 if pad is None else pad
        stride = 3 + 2 * actual
        meta = {"image": "source.png", "size": {"w": stride * count, "h": 2 + 2 * actual}}
        if pad is not None:
            meta["padding"] = pad
        return {"meta": meta, "frames": [
            {"frame": {"x": actual + i * stride, "y": actual, "w": 3, "h": 2}, "pivot": {"x": .2 + .3 * i, "y": .75},
             "duration": (i + 1) * 50}
            for i in range(count)
        ]}

    def test_rectangles_rejects_bad_alpha_orientation_trim_and_padding(self):
        for key, value, message in (
            ("origin", "bottom-left", "top-left straight alpha"), ("alpha", "premultiplied", "top-left straight alpha"),
            ("pages", [{"image": "source.png", "size": {"w": 10, "h": 4}}], "single page"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                atlas = self.atlas()
                atlas["meta"][key] = value
                run.rectangles(atlas, (10, 4))
        for field in ("rotated", "trimmed"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "equal untrimmed upright"):
                atlas = self.atlas()
                atlas["meta"]["packer"] = "fixture"
                atlas["frames"][0][field] = True
                run.rectangles(atlas, (10, 4))
        for rect, message in (
            ({"w": 2}, "equal untrimmed upright"), ({"x": 4}, "overlapping or out-of-bounds"),
            ({"x": 0}, "overlapping or out-of-bounds"), ({"x": 7}, "overlapping or out-of-bounds"),
            ({"y": 0}, "overlapping or out-of-bounds"), ({"y": 2}, "overlapping or out-of-bounds"),
        ):
            with self.subTest(rect=rect), self.assertRaisesRegex(ValueError, message):
                atlas = self.atlas()
                atlas["frames"][-1]["frame"].update(rect)
                run.rectangles(atlas, (10, 4))

    def test_export_copies_layout_and_writes_map_gutters_loop_metadata_and_assets(self):
        for pad, loop in ((1, False), (None, True)):
            with self.subTest(pad=pad, loop=loop):
                atlas = self.atlas(pad, count=3)
                if not loop:
                    atlas["meta"].update(loop=False, blend="additive")
                size = tuple(atlas["meta"]["size"].values())
                rects = [list(f["frame"].values()) for f in atlas["frames"]]
                tiles = np.arange(72, dtype=np.uint8).reshape(3, 2, 3, 4) + 30
                light = np.arange(126, dtype=np.uint8).reshape(3, 2, 3, 7) + 100
                if pad is None:
                    tiles[..., :3] = tiles[..., :1]
                sheet = np.zeros((size[1], size[0], 4), np.uint8)
                for tile, (x, y, w, h) in zip(tiles, rects):
                    sheet[y:y + h, x:x + w] = tile
                source = sheet if pad is not None else sheet[..., [0, 3]]
                Image.fromarray(source).save(self.root / "sheet.png")
                (self.root / "input.json").write_text(json.dumps(atlas))
                dest = self.root / f"bake-{pad}"
                dest.mkdir()
                job = {"input": "input.json", "sheet": "sheet.png", "thickness_px": 5, "flow_px": 8,
                       "fade_m": .2, "billboard": "vertical"}

                def bake(folder, script):
                    self.assertEqual((folder, script), (dest, "capabilities/billboardfx/scene.py"))
                    self.assertEqual(json.loads((folder / "bake.json").read_text()), {"rects": rects, "thickness_px": 5})
                    (folder / "light.bin").write_bytes(light.tobytes())

                calls = []

                def flow(current, following, limit):
                    i = len(calls)
                    np.testing.assert_array_equal(current, tiles[i])
                    if loop or i < 2:
                        np.testing.assert_array_equal(following, tiles[(i + 1) % 3])
                    else:
                        self.assertIsNone(following)
                    self.assertEqual(limit, 8)
                    calls.append(i)
                    return np.full((2, 3, 2), 50 + i, np.uint8)

                with mock.patch.object(run.spatial, "run_blender", side_effect=bake), mock.patch.object(run, "flow", side_effect=flow):
                    result = run.run(job, dest, self.root.__truediv__, None)
                self.assertEqual(calls, [0, 1, 2])
                self.assertEqual(result, dest / "billboard.json")
                self.assertFalse((dest / "light.bin").exists())
                self.assertEqual(json.loads((dest / "atlas.json").read_text()),
                                 {**atlas, "meta": {**atlas["meta"], "image": "atlas.png"}})
                with Image.open(dest / "atlas.png") as copied:
                    np.testing.assert_array_equal(copied, sheet)
                playback = json.loads((dest / "flipbook.json").read_text())
                self.assertEqual(playback["loop"], loop)
                info = json.loads(result.read_text())
                self.assertEqual(info, {
                    "schema": "artpipe.billboardfx.v1", "atlas": "atlas.json", "playback": "flipbook.json",
                    "maps": {"positive": "positive.png", "negative": "negative.png", "flow": "flow.png", "depth": "depth.png"},
                    "axes": ["right", "up", "viewer"], "billboard": "vertical",
                    "light": "dot(L*L, select(negative.rgb, positive.rgb, L>=0))", "thickness_px": 5,
                    "flow": "(flow.rg * 255 - 128) * flow_px / 127, right/down to next frame", "flow_px": 8,
                    "fade_m": .2, "fade": "smoothstep(0, fade_m, sceneZ - billboardZ + (depth.r - 0.5) * thickness_px * metres_per_pixel)",
                })
                for name, values in (
                    ("positive", light[..., :3]), ("negative", light[..., 3:6]), ("depth", light[..., 6]),
                    ("flow", np.stack([np.full((2, 3, 2), 50 + i, np.uint8) for i in range(3)])),
                ):
                    if name == "flow":
                        values = np.concatenate((values, tiles[..., 3:]), axis=-1)
                    expected = np.zeros((size[1], size[0], *values.shape[3:]), np.uint8)
                    margin = pad or 0
                    yy, xx = ([0, 0, 1, 1], [0, 0, 1, 2, 2]) if margin else ([0, 1], [0, 1, 2])
                    for tile, (x, y, w, h) in zip(values, rects):
                        expected[y - margin:y + h + margin, x - margin:x + w + margin] = tile[np.ix_(yy, xx)]
                    with Image.open(dest / f"{name}.png") as page:
                        self.assertEqual(page.mode, "L" if name == "depth" else "RGB")
                        np.testing.assert_array_equal(page, expected)

                provenance = {"source": "fixture"}
                asset = run.asset(job, result, provenance)
                asset_maps = {name: {"path": f"{name}.png", "color_space": "linear"} for name in info["maps"]}
                asset_maps["depth"].update(encoding="relative", near=1)
                self.assertEqual(asset, {
                    "schema": "artpipe.25d.v1", "pages": [{"image": "atlas.png", "alpha": "straight",
                                                              "maps": asset_maps, "size": list(size)}],
                    "directions": [], "pivot": None, "pixels_per_unit": None, "billboard": "vertical",
                    "frames": [{"page": 0, "rect": rect, "pivot": [f["pivot"]["x"], .75]}
                               for rect, f in zip(rects, atlas["frames"])],
                    "blend": "normal" if loop else "additive",
                    "clips": [{"name": "fx", "direction": None, "loop": loop,
                               "keys": [{"frame": 0, "duration_ms": 50}, {"frame": 1, "duration_ms": 100},
                                        {"frame": 2, "duration_ms": 150}]}],
                    "attachments": {"settings": "billboard.json", "playback": "flipbook.json", "atlas": "atlas.json"},
                    "provenance": provenance,
                })

    def test_requires_sheet_with_an_alpha_channel(self):
        Image.new("RGB", (10, 4)).save(self.root / "sheet.png")
        (self.root / "input.json").write_text(json.dumps(self.atlas()))
        with self.assertRaisesRegex(ValueError, "expected an alpha channel"):
            run.run({"input": "input.json", "sheet": "sheet.png"}, self.root, self.root.__truediv__, None)
