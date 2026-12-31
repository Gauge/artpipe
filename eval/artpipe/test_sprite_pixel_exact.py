"""Pixel-art exactness for animate and cutoutrig, with tiny CPU fixtures."""

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import registry
import sprites
from capabilities.cutoutrig import run


def pixel_sprite():
    """A crisp four-colour lantern on a transparent, binary-alpha canvas."""
    rgba = np.zeros((32, 32, 4), dtype=np.uint8)
    rgba[4:28, 8:24] = (240, 128, 0, 255)
    rgba[8:24, 12:20] = (255, 220, 0, 255)
    rgba[12:20, 14:18] = (180, 40, 20, 255)
    rgba[28:30, 10:22] = (80, 80, 80, 255)
    return Image.fromarray(rgba, "RGBA")


def continuous_sprite():
    y, x = np.mgrid[:32, :32]
    rgba = np.stack([
        (x * 8) % 256, (y * 8) % 256, ((x + y) * 4) % 256,
        np.full((32, 32), 255, dtype=np.uint8),
    ], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def palette(image):
    return {tuple(int(v) for v in row) for row in np.asarray(image.convert("RGBA"))[..., :3].reshape(-1, 3)}


def rotation(degrees, centre=(16, 16)):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    cx, cy = centre
    return np.array([[c, -s, cx - c * cx + s * cy],
                     [s, c, cy - s * cx - c * cy], [0, 0, 1]], dtype=float)


class PixelExactTests(unittest.TestCase):
    def assert_exact(self, image, colours):
        rgba = np.asarray(image.convert("RGBA"))
        self.assertTrue(set(np.unique(rgba[..., 3]).tolist()) <= {0, 255},
                        f"semi-transparent pixels: {np.unique(rgba[..., 3])}")
        self.assertTrue({tuple(int(v) for v in row) for row in rgba[..., :3].reshape(-1, 3)} <= colours,
                        "output introduced an off-palette RGB colour")

    def animate(self, root, name, image, option=None, include_option=False):
        source = root / f"{name}.png"
        image.save(source)
        dest = root / name
        dest.mkdir()
        job = {
            "kind": "animate", "size": [48, 48], "count": 4, "fps": 8, "loop": False,
            "preview": False,
            "parts": [{"name": "lantern", "input": source.name, "at": [24, 24],
                       "pivot": [16, 16], "ease": "linear",
                       "keys": [{"frame": 0, "angle": 0}, {"frame": 3, "angle": 6}]}],
        }
        if include_option:
            job["pixel_exact"] = option
        sprites._animate(job, dest, root.joinpath)
        return dest, json.loads((dest / "atlas.json").read_text())

    def test_animate_forces_auto_and_honours_false(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = pixel_sprite()
            colours = palette(image)
            dest, meta = self.animate(root, "forced", image, True, True)
            self.assertTrue(meta["meta"]["pixel_exact"])
            self.assertFalse(meta["meta"]["pixel_exact_auto"])
            with Image.open(dest / "frames/0001.png") as frame:
                self.assert_exact(frame, colours)

            dest, meta = self.animate(root, "auto", image)
            self.assertTrue(meta["meta"]["pixel_exact"])
            self.assertTrue(meta["meta"]["pixel_exact_auto"])
            with Image.open(dest / "frames/0001.png") as frame:
                self.assert_exact(frame, colours)

            dest, meta = self.animate(root, "disabled", image, False, True)
            self.assertFalse(meta["meta"]["pixel_exact"])
            self.assertFalse(meta["meta"]["pixel_exact_auto"])
            with Image.open(dest / "frames/0001.png") as frame:
                alpha = np.asarray(frame.getchannel("A"))
                self.assertTrue(((alpha > 0) & (alpha < 255)).any())

            dest, meta = self.animate(root, "continuous", continuous_sprite())
            self.assertFalse(meta["meta"]["pixel_exact"])
            self.assertFalse(meta["meta"]["pixel_exact_auto"])

    def test_cutoutrig_deform_uses_nearest_rgba_for_affine_and_mesh(self):
        image = pixel_sprite()
        colours = palette(image)
        matrix = rotation(10)
        affine = run.deform(image, {"bone": "root"}, {"root": matrix}, pixel_exact=True)
        self.assert_exact(affine, colours)

        bones = {"a": {"pivot": [0, 0]}, "b": {"pivot": [32, 0]}}
        part = {"bone": "a", "blend": "b"}
        part["mesh"] = run.bind(part, bones, image.size, 4)
        mesh = run.deform(image, part, dict.fromkeys(bones, matrix), pixel_exact=True)
        self.assert_exact(mesh, colours)

    def test_cutoutrig_run_reports_automatic_choice_and_false_disables_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = pixel_sprite()
            image.save(root / "sprite.png")
            colours = palette(image)
            step = {
                "kind": "cutoutrig", "images": ["sprite.png"],
                "layers": {"body": {"image": 0}},
                "bones": {"root": {"pivot": [16, 16], "keys": [
                    {"frame": 0, "angle": 0}, {"frame": 1, "angle": 10}]}},
                "parts": {"body": {"bone": "root", "layer": "body"}},
                "facings": {"front": {"order": ["body"]}},
                "count": 2, "fps": 8, "loop": False, "spacing": 4,
            }
            dest = root / "auto"
            dest.mkdir()
            with mock.patch.object(run.sprites, "sprites"):
                path = run.run(step, dest, root.joinpath, None)
            rig = json.loads(path.read_text())
            self.assertTrue(rig["pixel_exact"])
            self.assertTrue(rig["pixel_exact_auto"])
            self.assertTrue(any("automatically" in note for note in run.warnings(step, dest)))
            with Image.open(dest / "frames/0001.png") as frame:
                self.assert_exact(frame, colours)

            disabled = root / "disabled"
            disabled.mkdir()
            with mock.patch.object(run.sprites, "sprites"):
                path = run.run({**step, "pixel_exact": False}, disabled, root.joinpath, None)
            rig = json.loads(path.read_text())
            self.assertFalse(rig["pixel_exact"])
            self.assertFalse(rig["pixel_exact_auto"])
            with Image.open(disabled / "frames/0001.png") as frame:
                alpha = np.asarray(frame.getchannel("A"))
                self.assertTrue(((alpha > 0) & (alpha < 255)).any())

    def test_cutoutrig_auto_exact_composite_ignores_hidden_transparent_rgb(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rgba = np.asarray(pixel_sprite()).copy()
            rgba[rgba[..., 3] == 0, :3] = (17, 233, 91)
            image = Image.fromarray(rgba, "RGBA")
            image.save(root / "sprite.png")
            visible = {tuple(int(v) for v in row) for row in rgba[..., :3][rgba[..., 3] > 0]}
            step = {
                "kind": "cutoutrig", "images": ["sprite.png"],
                "layers": {"body": {"image": 0}},
                "bones": {"root": {"pivot": [16, 16], "keys": [
                    {"frame": 0, "angle": 0}, {"frame": 1, "angle": 10}]}},
                "parts": {"body": {"bone": "root", "layer": "body"}},
                "facings": {"front": {"order": ["body"]}},
                "count": 2, "fps": 8, "loop": False, "spacing": 4,
            }
            dest = root / "rig"
            dest.mkdir()
            path = run.run(step, dest, root.joinpath, None)
            rig = json.loads(path.read_text())
            self.assertTrue(rig["pixel_exact_auto"])
            with Image.open(dest / "composite.png") as frame:
                self.assert_exact(frame, visible)
            with Image.open(dest / "frames/0001.png") as frame:
                self.assert_exact(frame, visible)


    def test_pixel_exact_is_exposed_by_both_contracts(self):
        self.assertIn("pixel_exact", contract.describe()["animate"]["fields"])
        self.assertIn("pixel_exact", registry.PLUGINS["cutoutrig"]["options"])
        step = {
            "kind": "cutoutrig", "images": ["flat.png"], "count": 2, "fps": 8,
            "layers": {"body": {"image": 0}}, "bones": {"root": {"pivot": [4, 4]}},
            "parts": {"body": {"bone": "root", "layer": "body"}},
            "facings": {"front": {"order": ["body"]}},
        }
        for value in (None, True, False):
            with self.subTest(value=value):
                registry.validate({**step, "pixel_exact": value})

    def test_m2_auto_rejects_upscaled_photo_smooth_panels_facade_and_vector_icon(self):
        from PIL import ImageDraw
        import flat_pixel

        # 1. Smooth photo enlarged 3x with nearest-neighbor (192x192, large palette)
        rng = np.random.default_rng(7)
        y, x = np.mgrid[:64, :64]
        photo_small = np.stack([
            np.clip(x * 3 + y + rng.integers(-6, 7, (64, 64)), 0, 255),
            np.clip(y * 3 + (64 - x) + rng.integers(-6, 7, (64, 64)), 0, 255),
            np.clip((x + y) * 2 + rng.integers(-6, 7, (64, 64)), 0, 255),
        ], axis=-1).astype(np.uint8)
        photo_3x = Image.fromarray(photo_small, "RGB").resize((192, 192), Image.Resampling.NEAREST).convert("RGBA")

        # 2. 128x128 smooth-gradient panels with crisp outlines
        panels = np.zeros((128, 128, 4), dtype=np.uint8)
        panels[..., 3] = 255
        for py0 in (4, 66):
            for px0 in (4, 66):
                yy, xx = np.mgrid[:56, :56]
                panels[py0:py0 + 56, px0:px0 + 56, 0] = np.clip(40 + xx * 3, 0, 255)
                panels[py0:py0 + 56, px0:px0 + 56, 1] = np.clip(60 + yy * 3, 0, 255)
                panels[py0:py0 + 56, px0:px0 + 56, 2] = np.clip(120 + (xx + yy), 0, 255)
        panels_img = Image.fromarray(panels, "RGBA")

        # 3. 256x256 hard-edged architectural facade with smooth sky/wall shading
        facade = np.zeros((256, 256, 4), dtype=np.uint8)
        facade[..., 3] = 255
        yy = np.arange(256)[:, None]
        facade[:, :, 0] = np.clip(95 + yy // 4, 0, 255)
        facade[:, :, 1] = np.clip(145 + yy // 5, 0, 255)
        facade[:, :, 2] = np.clip(210 - yy // 8, 0, 255)
        facade[96:240, 48:208, 0] = np.clip(180 - (np.arange(144)[:, None] // 3), 0, 255)
        facade[96:240, 48:208, 1] = np.clip(170 - (np.arange(144)[:, None] // 3), 0, 255)
        facade[96:240, 48:208, 2] = np.clip(155 - (np.arange(144)[:, None] // 3), 0, 255)
        for wy in (120, 176):
            for wx in (72, 120, 168):
                facade[wy:wy + 28, wx:wx + 20, :3] = (30, 40, 55)
        facade_img = Image.fromarray(facade, "RGBA")

        # 4. 128x128 crisp vector icon (circle, rectangle, triangle, no pixel grid)
        vector = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        draw = ImageDraw.Draw(vector)
        draw.ellipse((14, 14, 114, 114), fill=(35, 95, 195, 255), outline=(18, 26, 44, 255), width=3)
        draw.rectangle((42, 42, 86, 86), fill=(240, 200, 60, 255))
        draw.polygon([(64, 24), (98, 92), (30, 92)], fill=(215, 70, 55, 255))

        for label, img in (
            ("photo_3x_nearest", photo_3x),
            ("smooth_panels", panels_img),
            ("architectural_facade", facade_img),
            ("vector_icon", vector),
        ):
            with self.subTest(case=label):
                exact, report = sprites._pixel_exact_choice([img], None, resampling="bicubic")
                self.assertFalse(exact, f"{label} wrongly got auto pixel_exact=True: {report}")
                self.assertTrue(report.get("reason"))

        # Explicit pixel_exact=True still wins on non-pixel-art
        exact, report = sprites._pixel_exact_choice([photo_3x], True, resampling="bicubic")
        self.assertTrue(exact)
        self.assertFalse(report["auto_selected"])
        self.assertTrue(report.get("reason"))
        # Minor 3: 1px-wide/tall images never produce NaN in analyze_style
        for dims in ((1, 1), (1, 5), (5, 1)):
            with self.subTest(dims=dims):
                tiny = Image.new("RGBA", dims, (200, 100, 50, 255))
                style = flat_pixel.analyze_style(tiny)
                json.dumps(style, allow_nan=False)

    def test_m2_auto_accepts_sparse_native_1x_pixel_art_and_pixel_art_with_soft_shadow(self):
        # Sparse 16x16 8-colour pixel knight centred on 64x64 transparent canvas
        knight = np.zeros((64, 64, 4), dtype=np.uint8)
        cols = [
            (20, 20, 30), (180, 185, 200), (110, 118, 136), (220, 175, 140),
            (190, 45, 45), (235, 195, 65), (75, 50, 35), (60, 120, 195),
        ]
        for y in range(16):
            for x in range(16):
                if 2 <= x <= 13 and 1 <= y <= 14:
                    c = cols[(x // 2 + y // 2) % len(cols)]
                    knight[24 + y, 24 + x] = (*c, 255)
        knight_img = Image.fromarray(knight, "RGBA")
        exact, report = sprites._pixel_exact_choice([knight_img], None, resampling="bicubic")
        self.assertTrue(exact, f"sparse 1x pixel knight rejected: {report}")
        self.assertTrue(report["auto_selected"])
        self.assertTrue(report.get("reason"))

        # Pixel art with semi-transparent soft shadow keeps nearest RGB and preserves shadow alpha
        shadowed = np.asarray(pixel_sprite()).copy()
        shadowed[30:32, 8:24] = (20, 20, 30, 96)
        shadowed_img = Image.fromarray(shadowed, "RGBA")
        exact_s, report_s = sprites._pixel_exact_choice([shadowed_img], None, resampling="bicubic")
        self.assertTrue(exact_s, f"pixel art with soft shadow rejected: {report_s}")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest, meta = self.animate(root, "shadow", shadowed_img)
            self.assertTrue(meta["meta"]["pixel_exact"])
            with Image.open(dest / "frames/0001.png") as frame:
                alpha = np.asarray(frame.getchannel("A"))
                self.assertIn(96, set(np.unique(alpha).tolist()))

    def test_m3_animate_auto_pixel_exact_preserves_opacity_fade_keyframes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = pixel_sprite()
            source = root / "lantern.png"
            image.save(source)
            dest = root / "fade"
            dest.mkdir()
            job = {
                "kind": "animate", "size": [48, 48], "count": 4, "fps": 8, "loop": False,
                "preview": False,
                "parts": [{"name": "lantern", "input": source.name, "at": [24, 24],
                           "pivot": [16, 16], "ease": "linear",
                           "keys": [{"frame": 0, "opacity": 0.2}, {"frame": 3, "opacity": 1.0}]}],
            }
            sprites._animate(job, dest, root.joinpath)
            max_alphas = []
            for i in range(4):
                with Image.open(dest / f"frames/{i:04d}.png") as frame:
                    max_alphas.append(int(np.asarray(frame.getchannel("A")).max()))
            self.assertEqual(max_alphas[0], round(255 * 0.2))
            self.assertGreater(max_alphas[1], 80)
            self.assertLess(max_alphas[1], 160)
            self.assertEqual(max_alphas[-1], 255)

    def test_m4_cutoutrig_auto_pixel_exact_preserves_soft_masks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # Opaque pixel-art sheet (32x32, 4 colours, alpha=255) + feathered soft mask
            sheet = np.asarray(pixel_sprite()).copy()
            sheet[sheet[..., 3] == 0] = (30, 30, 50, 255)
            Image.fromarray(sheet, "RGBA").save(root / "sheet.png")
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[6:26, 8:24] = 255
            mask[5, 8:24] = 120
            mask[26, 8:24] = 64
            Image.fromarray(mask, "L").save(root / "soft_mask.png")
            step = {
                "kind": "cutoutrig", "images": ["sheet.png"], "masks": ["soft_mask.png"],
                "layers": {"body": {"image": 0, "mask": 0}},
                "bones": {"root": {"pivot": [16, 16], "keys": [
                    {"frame": 0, "angle": 0}, {"frame": 1, "angle": 0}]}},
                "parts": {"body": {"bone": "root", "layer": "body"}},
                "facings": {"front": {"order": ["body"]}},
                "count": 2, "fps": 8, "loop": False, "spacing": 4,
            }
            dest = root / "soft"
            dest.mkdir()
            with mock.patch.object(run.sprites, "sprites"):
                run.run(step, dest, root.joinpath, None)
            with Image.open(dest / "frames/0000.png") as frame:
                alphas = set(np.unique(np.asarray(frame.getchannel("A"))).tolist())
                self.assertIn(120, alphas)
                self.assertIn(64, alphas)

    def test_minor2_atlas_background_black_palette_and_transparent_layer(self):
        # Black (0, 0, 0) as part 0's first pixel must not be overwritten by part 1
        p0 = Image.new("RGBA", (8, 8), (0, 0, 0, 255))
        p1 = Image.new("RGBA", (8, 8), (200, 100, 50, 255))
        _, bg = sprites._pixel_exact_assets([p0, p1])
        self.assertEqual(bg, (0, 0, 0))

        # animate atlas.png unused cells stay in source palette (no off-palette (0,0,0) when black not in source)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = pixel_sprite()
            visible = {tuple(int(v) for v in row) for row in np.asarray(image)[..., :3][np.asarray(image)[..., 3] > 0]}
            dest, _ = self.animate(root, "atlasbg", image, True, True)
            with Image.open(dest / "atlas.png") as atlas_img:
                self.assert_exact(atlas_img, visible)

        # cutoutrig deform does not re-scan palette per call and handles all-transparent layer cleanly
        empty = Image.new("RGBA", (16, 16), (17, 233, 91, 0))
        with mock.patch.object(sprites, "_pixel_exact_assets", side_effect=AssertionError("must not rescan per frame")):
            moved = run.deform(empty, {"bone": "root"}, {"root": rotation(10, (8, 8))},
                               pixel_exact=True, background=(240, 128, 0))
        rgba = np.asarray(moved)
        self.assertTrue((rgba[..., 3] == 0).all())
        self.assertTrue((rgba[..., :3] == np.array([240, 128, 0])).all())

    def test_minor3_analyze_style_one_pixel_strips_no_nan(self):
        import warnings as py_warnings
        import flat_pixel
        for size in ((1, 1), (1, 5), (5, 1)):
            img = Image.new("RGBA", size, (40, 80, 120, 255))
            with py_warnings.catch_warnings(record=True) as caught:
                py_warnings.simplefilter("always")
                style = flat_pixel.analyze_style(img)
            self.assertFalse(any("empty slice" in str(w.message).lower() for w in caught), caught)
            # Must serialize with allow_nan=False
            json.dumps(style, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
