"""CPU regressions for tiny animation QA and mixed-size atlas geometry."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import animqa
import flipbook
import sprites
import webformats
from capabilities.tpjson import run as tpjson_run


WALKS = (
    [-2, -1, 0, 1, 2, 1, 0, -1],
    [-3, -2, -1, 0, 3, 2, 1, 0],
)


def walk_frames(folder, steps, broken=False, leg_jump=False):
    """Four-colour 32x32 character with separate head, torso, and swinging legs."""
    folder.mkdir()
    for i, dx in enumerate(steps):
        image = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        # These are the audit's half-open slices [4:10, 12:20],
        # [10:20, 12:20], and [20:30, ...], expressed for PIL.
        draw.rectangle((12, 4, 19, 9), fill=(167, 167, 167, 255))
        draw.rectangle((12, 10, 19, 19), fill=(24, 24, 24, 255))
        jump = 8 if leg_jump and i == len(steps) - 1 else 0
        draw.rectangle((12 + dx + jump, 20, 15 + dx + jump, 29), fill=(25, 25, 25, 255))
        draw.rectangle((16 - dx, 20, 19 - dx, 29), fill=(18, 18, 18, 255))
        if broken and i == 7:
            shifted = Image.new("RGBA", image.size, (0, 0, 0, 0))
            shifted.paste(image, (4, 0))
            image = shifted
        image.save(folder / f"{i:04d}.png")


class Finding10Tests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def qa(self, name, frames, **options):
        dest = self.root / name
        dest.mkdir()
        path = animqa.animqa(
            {"input": str(frames), "fps": 8, "loop": True,
             "pivots": [[0.5, 1.0]] * len(list(frames.glob("*.png"))),
             "check_contacts": True, **options},
            dest, lambda value: Path(value), None,
        )
        return json.loads(path.read_text())

    def assert_tp_pixels(self, tp, image_path, originals):
        decoded = webformats.reconstruct_texturepacker_frames(tp, image_path)
        for index, original in enumerate(originals):
            actual = decoded[f"s{index}.png"]
            self.assertEqual(actual.size, original.size)
            self.assertEqual(actual.tobytes(), original.tobytes())

    def test_clean_tiny_walk_passes_and_broken_wrap_still_fails(self):
        for name, steps in zip(("exact", "audit"), WALKS):
            with self.subTest(walk=name):
                clean = self.root / f"{name}-clean-frames"
                walk_frames(clean, steps)
                report = self.qa(f"{name}-clean", clean)
                self.assertIsNone(report["ok"], report["issues"])
                self.assertEqual(report["review_state"], "needs review")
                self.assertEqual(report["contacts"], "estimated")
                codes = {item["code"] for item in report["issues"]}
                self.assertNotIn("loop_flow_jump", codes)
                self.assertNotIn("pivot_jitter", codes)

                broken = self.root / f"{name}-broken-frames"
                walk_frames(broken, steps, broken=True)
                report = self.qa(f"{name}-broken", broken)
                self.assertFalse(report["ok"])
                codes = {item["code"] for item in report["issues"]}
                self.assertIn("loop_motion_jump", codes)
                self.assertNotIn("loop_flow_jump", codes)

    def test_tiny_loop_note_names_wrap_measure_and_eight_times_preview(self):
        frames = self.root / "frames"
        walk_frames(frames, WALKS[0])
        report = self.qa("tiny", frames)
        seam = report["directions"][0]["seam"]
        notes = [note for note in report["warnings"] if "single leg" in note]
        self.assertEqual(len(notes), 1)
        self.assertIn("missing step", notes[0])
        self.assertIn(f"{seam['delta']:.2%}", notes[0])
        self.assertIn(f"{seam['median_delta']:.2%}", notes[0])
        self.assertIn("loop-preview-800.png at 800%", notes[0])
        self.assertIsNone(report["ok"])
        preview = self.root / "tiny" / "loop-preview-800.png"
        with Image.open(preview) as im, Image.open(frames / "0007.png") as last:
            self.assertEqual(im.size, (512, 256))
            self.assertEqual(im.crop((0, 0, 256, 256)).tobytes(),
                             last.resize((256, 256), Image.Resampling.NEAREST).tobytes())

        for name, steps, leg_jump in (("leg-jump", WALKS[0], True), ("missing-step", WALKS[0][:-1], False)):
            with self.subTest(name=name):
                changed = self.root / f"{name}-frames"
                walk_frames(changed, steps, leg_jump=leg_jump)
                result = self.qa(name, changed)
                self.assertIsNot(result["ok"], True)
                self.assertTrue(any("missing step" in note for note in result["warnings"]))

        large = self.root / "large-frames"
        large.mkdir()
        for path in frames.glob("*.png"):
            with Image.open(path) as im:
                im.resize((128, 128), Image.Resampling.NEAREST).save(large / path.name)
        report = self.qa("large", large, max_pivot_jitter_px=5)
        self.assertTrue(report["ok"], report["issues"])
        self.assertFalse(any("missing step" in note for note in report["warnings"]))
        self.assertFalse((self.root / "large" / preview.name).exists())

    def test_tiny_defaults_are_not_one_pixel_and_explicit_limits_win(self):
        thresholds = animqa.scaled_thresholds((32, 32))
        self.assertGreaterEqual(thresholds["max_flow_jump_px"], 3)
        self.assertGreaterEqual(thresholds["max_pivot_jitter_px"], 3)
        explicit = animqa.scaled_thresholds(
            (32, 32), {"max_flow_jump_px": 1, "max_pivot_jitter_px": 1}
        )
        self.assertEqual(explicit["max_flow_jump_px"], 1)
        self.assertEqual(explicit["max_pivot_jitter_px"], 1)
        clean = self.root / "strict-frames"
        walk_frames(clean, WALKS[0])
        report = self.qa("strict", clean, max_flow_jump_px=1)
        self.assertIn("loop_flow_jump", {item["code"] for item in report["issues"]})

    def test_mixed_atlas_geometry_roundtrips_without_pixel_error(self):
        source = self.root / "source"
        source.mkdir()
        originals = []
        paths = []
        for i, size in enumerate(((24, 24), (64, 48), (24, 24))):
            image = Image.new("RGBA", size, (30 + i * 40, 80 + i * 30, 160 - i * 20, 255))
            ImageDraw.Draw(image).rectangle((1, 1, size[0] - 2, size[1] - 2),
                                             fill=(220 - i * 30, 40 + i * 50, 90 + i * 20, 255))
            path = source / f"s{i}.png"
            image.save(path)
            paths.append(path)
            originals.append(image)

        sprites._pack({"columns": 3, "pivot": [0.5, 0.5], "preview": False, "texturepacker": "hash"},
                      self.root, paths)
        atlas_path = self.root / "atlas.json"
        doc = json.loads(atlas_path.read_text())
        # This conversion is the reported crash on the unmodified checkout.
        tp = webformats.to_texturepacker(doc)
        for entry, original in zip(doc["frames"], originals):
            self.assertEqual(entry["sourceSize"], {"w": original.width, "h": original.height})
            self.assertEqual(entry["sourceOffset"], {"x": 0, "y": 0})
            self.assertFalse(entry["trimmed"])
            self.assertEqual((entry["frame"]["w"], entry["frame"]["h"]), original.size)
        self.assert_tp_pixels(tp, self.root / "atlas.png", originals)

        flip_dir = self.root / "flip"
        flip_dir.mkdir()
        flip_path = flipbook.flipbook({"input": str(atlas_path)}, flip_dir,
                                      lambda value: Path(value), None)
        flip_doc = json.loads(flip_path.read_text())
        self.assert_tp_pixels(webformats.to_texturepacker(flip_doc),
                              self.root / "atlas.png", originals)

        export_dir = self.root / "tpjson"
        export_dir.mkdir()
        primary = tpjson_run.run({"input": str(flip_path), "layout": "hash"},
                                 export_dir, lambda value: Path(value), None)
        exported = json.loads(primary.read_text())
        self.assert_tp_pixels(exported, self.root / "atlas.png", originals)


if __name__ == "__main__":
    unittest.main()
