"""Regression tests for fixed registration and border-connected chroma keying."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from video_fixtures import ClipFixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contract
import vid2sheet


def no_render(*args):
    raise AssertionError("unexpected GPU request")


class Vid2SheetFinding4Tests(ClipFixture, unittest.TestCase):
    def extract(self, path, name="out", **settings):
        job = {"kind": "vid2sheet", "input": str(path), "fps": 8, **settings}
        return vid2sheet.vid2sheet(job, self.folder(name), Path, no_render)

    def test_default_key_anchor_keeps_planted_feet_stationary(self):
        sequence = self.folder("finding4-anchor-input")
        for i, extension in enumerate((0, 20, 40, 20)):
            frame = Image.new("RGB", (128, 128), (0, 255, 0))
            frame.paste((120, 80, 60), (45, 35, 83, 100))
            frame.paste((120, 80, 60), (50, 100, 64, 120))
            frame.paste((120, 80, 60), (64, 100, 78, 120))
            if extension:
                frame.paste((200, 200, 200), (83, 50, 83 + extension, 56))
            frame.save(sequence / f"{i}.png")

        path = self.extract(sequence, "finding4-anchor-output", alpha="key", key="#00ff00",
                            tolerance=0.1, padding=0)
        meta = json.loads(path.read_text())
        centres = []
        for file in sorted((path.parent / "frames").glob("*.png")):
            with Image.open(file) as frame:
                alpha = np.asarray(frame.getchannel("A"))
            # The feet occupy the last 20 source rows; no other part reaches them.
            xs = np.nonzero(alpha[-20:])[1]
            self.assertTrue(len(xs))
            centres.append(float(xs.mean()))
        self.assertLess(max(centres) - min(centres), 1.0, centres)
        self.assertEqual(meta["anchor_mode"], "fixed")

        # Explicit registration choices remain accepted and retain their names.
        for mode in ("bottom-center", "centroid", "fixed"):
            with self.subTest(anchor=mode):
                explicit = self.extract(sequence, f"finding4-explicit-{mode}", alpha="key", key="#00ff00",
                                        tolerance=0.1, padding=0, anchor=mode)
                self.assertEqual(json.loads(explicit.read_text())["anchor_mode"], mode)

    @staticmethod
    def key_fixture(with_clothing=False):
        canvas = np.full((64, 64, 4), (0, 255, 0, 255), dtype=np.uint8)
        canvas[16:48, 16:48] = (120, 80, 60, 255)
        canvas[24:32, 24:32] = (0, 255, 0, 255)  # enclosed backdrop hole
        if with_clothing:
            canvas[36:40, 36:40] = (10, 240, 10, 255)  # near-key green clothing
        return Image.fromarray(canvas)

    def test_key_default_preserves_enclosed_matching_colour(self):
        out = np.asarray(vid2sheet._chroma_key(self.key_fixture(True), (0, 255, 0), 0.15))
        self.assertEqual(out[0, 0, 3], 0)  # border-connected backdrop is removed
        self.assertEqual(out[28, 28, 3], 255)  # enclosed hole is not arbitrarily keyed
        self.assertEqual(out[38, 38, 3], 255)  # interior green clothing stays foreground

    def test_key_default_preserves_isolated_spill_coloured_clothing(self):
        canvas = np.full((32, 32, 4), (0, 255, 0, 255), dtype=np.uint8)
        canvas[8:24, 8:24] = (120, 80, 60, 255)
        canvas[9:11, 9:11] = (0, 180, 0, 255)
        out = np.asarray(vid2sheet._chroma_key(Image.fromarray(canvas), (0, 255, 0), 0.15))
        np.testing.assert_array_equal(out[9, 9], [0, 180, 0, 255])

    def test_key_closed_outline_protects_realistic_green_shirts(self):
        for shirt in ((65, 135, 55), (100, 160, 95), (140, 210, 40)):
            with self.subTest(shirt=shirt):
                canvas = np.full((80, 80, 4), (0, 255, 0, 255), dtype=np.uint8)
                canvas[18:62, 18:62] = (30, 30, 30, 255)
                canvas[20:60, 20:60] = (*shirt, 255)
                out = np.asarray(vid2sheet._chroma_key(Image.fromarray(canvas), (0, 255, 0), 0.15))
                expected = np.broadcast_to(np.array((*shirt, 255), dtype=np.uint8), (40, 40, 4))
                np.testing.assert_array_equal(out[20:60, 20:60], expected)

    def test_key_coloured_outline_with_green_aa_protects_interior_collar(self):
        for outline in ((50, 30, 15), (15, 25, 60)):
            for shirt in ((65, 135, 55), (100, 160, 95), (140, 210, 40)):
                with self.subTest(outline=outline, shirt=shirt):
                    canvas = np.full((80, 80, 4), (0, 255, 0, 255), dtype=np.uint8)
                    ground = np.array((0, 255, 0), dtype=np.float32)
                    halo = np.rint(0.5 * (np.asarray(outline, dtype=np.float32) + ground)).astype(np.uint8)
                    canvas[17:63, 17:63, :3] = halo
                    canvas[18:62, 18:62, :3] = outline
                    canvas[20:60, 20:60, :3] = (200, 40, 40)
                    canvas[20:23, 20:60, :3] = shirt
                    out = np.asarray(vid2sheet._chroma_key(Image.fromarray(canvas), (0, 255, 0), 0.15))
                    expected = np.broadcast_to(np.array((*shirt, 255), dtype=np.uint8), (3, 40, 4))
                    np.testing.assert_array_equal(out[20:23, 20:60], expected)

    def test_key_preserves_different_green_shirt_touching_bottom_edge(self):
        for shirt in ((65, 135, 55), (30, 140, 40), (100, 160, 95)):
            with self.subTest(shirt=shirt):
                canvas = np.full((80, 80, 4), (0, 255, 0, 255), dtype=np.uint8)
                canvas[10:80, 20:60] = (*shirt, 255)
                out = np.asarray(vid2sheet._chroma_key(Image.fromarray(canvas), (0, 255, 0), 0.15))
                expected = np.broadcast_to(np.array((*shirt, 255), dtype=np.uint8), (70, 40, 4))
                np.testing.assert_array_equal(out[10:80, 20:60], expected)

    def test_key_cleans_connected_multi_pixel_fringe(self):
        canvas = np.full((80, 80, 4), (0, 255, 0, 255), dtype=np.uint8)
        foreground = np.array((200, 40, 40), dtype=np.float32)
        ground = np.array((0, 255, 0), dtype=np.float32)
        for x in range(20, 26):
            coverage = (x - 19) / 6.0
            colour = np.rint(coverage * foreground + (1.0 - coverage) * ground).astype(np.uint8)
            canvas[20:60, x, :3] = colour
        canvas[20:60, 26:60, :3] = foreground
        out = np.asarray(vid2sheet._chroma_key(Image.fromarray(canvas), (0, 255, 0), 0.15))
        fringe = out[20:60, 20:26].astype(int)
        self.assertTrue((fringe[..., 3] < 255).any())
        green_excess = fringe[..., 1] - np.maximum(fringe[..., 0], fringe[..., 2])
        self.assertLessEqual(int(green_excess.max()), 2)

    def test_key_holes_option_removes_enclosed_matching_colour(self):
        out = np.asarray(vid2sheet._chroma_key(self.key_fixture(), (0, 255, 0), 0.15, key_holes=True))
        self.assertEqual(out[0, 0, 3], 0)
        self.assertEqual(out[28, 28, 3], 0)
        self.assertEqual(out[20, 20, 3], 255)

    def test_key_holes_is_a_public_boolean_option(self):
        self.assertIn("key_holes", vid2sheet.FIELDS.split())
        spec = contract.describe()["vid2sheet"]
        self.assertIs(spec["defaults"]["key_holes"], False)
        self.assertEqual(spec["applies_to"]["key_holes"], ["key"])
        for value in (True, False):
            vid2sheet.validate({"input": "x", "alpha": "key", "key_holes": value})
        for value in (1, "yes", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "key_holes"):
                vid2sheet.validate({"input": "x", "alpha": "key", "key_holes": value})
        with self.assertRaisesRegex(ValueError, "key_holes"):
            vid2sheet.validate({"input": "x", "alpha": "matte", "key_holes": True})


if __name__ == "__main__":
    unittest.main()
