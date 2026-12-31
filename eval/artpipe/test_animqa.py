"""Animation QA with a real CPU render and deterministic frame-level defects."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from atlas_compat_fixture import make_packed_atlas
import acceptance
import animqa
import capacity
import main
import sprites
import steer


def render_bounce(dest):
    if not capacity.blender_available():
        raise unittest.SkipTest("Blender unavailable")
    env = {key: str(dest) for key in ("TMPDIR", "TEMP", "TMP", "BLENDER_USER_CONFIG",
                                     "BLENDER_USER_SCRIPTS", "BLENDER_USER_EXTENSIONS",
                                     "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME")}
    env["OCIO"] = str(ROOT / "tools/artpipe/sprite.ocio")
    command = capacity.blender_command(env=env, root=ROOT)
    if len(command) > 1 and subprocess.run(
        [command[0], "info", "org.blender.Blender"], capture_output=True, timeout=300
    ).returncode:
        raise unittest.SkipTest("Blender Flatpak unavailable")
    command += ["-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                "--python", str(Path(__file__).with_name("animqa_scene.py").resolve()), "--", str(dest)]
    with (dest / "blender.log").open("w") as log:
        result = subprocess.run(command, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT,
                                timeout=300)
    if result.returncode:
        raise AssertionError((dest / "blender.log").read_text()[-2000:])


def variants(root):
    strips = {name: Image.new("RGBA", (16 * 80, 80))
              for name in ("bounce", "contacts", "wrap", "slide", "slide_masks", "jitter", "pop")}
    for i, path in enumerate(sorted((root / "frames").glob("*.png"))):
        with Image.open(path) as image, Image.open(root / "masks" / path.name) as contact:
            x = 80 * i
            slide = 4 if 2 <= i <= 6 else 0
            strips["bounce"].paste(image, (x, 0))
            strips["contacts"].paste(contact, (x, 0))
            strips["wrap"].paste(image, (x + i // 2, 0))
            strips["slide"].paste(image, (x + slide, 0))
            strips["slide_masks"].paste(contact, (x + slide, 0))
            strips["jitter"].paste(image, (x, 6 if i == 8 else 0))
            strips["pop"].paste(image, (x, 0))
            if i == 7:
                ImageDraw.Draw(strips["pop"]).rectangle((x+18, 18, x+62, 62), fill="white")
    for name, sheet in strips.items():
        sheet.save(root / f"{name}.png")


class AnimationTests(unittest.TestCase):
    def setUp(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(exist_ok=True, parents=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def qa(self, name, source, **options):
        dest = self.root / name
        dest.mkdir()
        path = animqa.animqa({"input": str(source), **options}, dest, main.local, None)
        self.assertEqual(path, dest / "qa.json")
        return json.loads(path.read_text())

    def test_direction_boundaries_gutters_and_holds(self):
        # Each direction is constant. Comparing across rows or including the
        # gutters would introduce spurious motion or pixels in the silhouette.
        sheet = Image.new("RGBA", (30, 20), "white")
        for direction in range(2):
            cell = Image.new("RGBA", (8, 8))
            x = 5 if direction else 0
            ImageDraw.Draw(cell).rectangle((x, 2, x+2, 6), fill="black")
            for i in range(3):
                sheet.paste(cell, (i*10+1, direction*10+1))
        source = self.root / "sheet.png"
        sheet.save(source)
        report = self.qa("rows", source, directions=2, columns=3, padding=1, fps=10,
                         durations_ms=[100, 100, 100, 100, 150, 100])
        self.assertEqual([("timing_irregularity", 1, 1)], [
            (v["code"], v["direction"], v["frame"]) for v in report["issues"]])
        self.assertEqual(report["size"], [8, 8])
        for direction in report["directions"]:
            self.assertEqual([p["iou"] for p in direction["transitions"]], [1]*3)
            self.assertEqual(direction["seam"]["flow_jump_px"], 0.)
        with Image.open(self.root / "rows/silhouettes.png") as image:
            self.assertEqual(image.size, (24, 16))
            self.assertEqual(image.histogram()[255], 6*15)
        gates = acceptance.Gates({"kind": "animqa"}, {})
        warnings = gates.inspect(self.root / "rows/qa.json")["warnings"]
        self.assertEqual(warnings[0], "timing_irregularity (1)")
        self.assertIn("loop-preview-800.png at 800%", warnings[1])

    def test_atlas_pivots_and_timing(self):
        source = self.root / "cell.png"
        image = Image.new("RGBA", (32, 32))
        ImageDraw.Draw(image).ellipse((6, 6, 25, 25), fill="white")
        image.save(source)
        schedule = [100, 100, 250, 100, 100]
        sprites._pack({"columns": 3, "fps": 10, "loop": False, "durations_ms": schedule,
                       "preview": False}, self.root, [source]*5)
        atlas = self.root / "atlas.json"
        clean = self.qa("clean", atlas, durations_ms=schedule)
        self.assertTrue(clean["ok"])
        self.assertIsNone(clean["directions"][0]["seam"])
        self.assertEqual(len(clean["directions"][0]["transitions"]), 4)
        doc = json.loads(atlas.read_text())
        doc["frames"][2]["pivot"]["x"] = .75
        atlas.write_text(json.dumps(doc))
        report = self.qa("irregular", atlas)
        findings = {(v["code"], v["frame"]) for v in report["issues"]}
        self.assertIn(("pivot_jitter", 2), findings)
        self.assertIn(("timing_irregularity", 2), findings)
        self.assertEqual(report["directions"][0]["frames"][2]["pivot_jitter_px"], 8)
        expected = self.qa("expected", atlas, fps=20, durations_ms=schedule, max_pivot_jitter_px=8)
        self.assertEqual([v["code"] for v in expected["issues"]], ["fps_mismatch"])

    def test_packed_atlas_planning_verifies_every_page(self):
        import contract

        atlas, _ = make_packed_atlas(self.root, "planning-pages")
        doc = json.loads(atlas.read_text(encoding="utf-8"))
        page = atlas.parent / doc["meta"]["pages"][1]["image"]
        page.unlink()
        with self.assertRaises(FileNotFoundError):
            animqa.read_source(atlas, {}, main.local, contract._image_header)

    def test_nonuniform_source_sizes_are_rejected(self):
        atlas, _ = make_packed_atlas(self.root, "unequal")
        doc = json.loads(atlas.read_text(encoding="utf-8"))
        doc["frames"][0]["sourceSize"]["w"] += 1
        with self.assertRaisesRegex(ValueError, "equal frame sizes"):
            animqa._atlas(atlas, doc, main.local, None)

    def test_sequence_and_explicit_empty_masks(self):
        frames = self.root / "frames"
        masks = self.root / "contacts"
        frames.mkdir()
        masks.mkdir()
        for i, dx in enumerate([0, 4, 4]):
            image = Image.new("RGBA", (48, 48))
            ImageDraw.Draw(image).rectangle((8+dx, 16, 28+dx, 38), fill="white")
            image.save(frames / f"{i:04d}.png")
            Image.new("L", image.size).save(masks / f"{i:04d}.png")
        direct = self.qa("direct", frames, loop=False)
        self.assertEqual(direct["warnings"], ["foot_slide (1)"])
        source = self.root / "frames.json"
        source.write_text(json.dumps({"schema": "artpipe.frames.v1", "count": 3, "size": [48, 48],
                                      "fps": 30, "loop": False, "anchor": [24, 48], "blend": "normal"}))
        report = self.qa("masked", source, contact_masks=str(masks))
        self.assertTrue(report["ok"], report["issues"])
        self.assertFalse(report["loop"])
        timing = report["directions"][0]["timing"]
        self.assertEqual(timing["fps"], 30)
        self.assertFalse(timing["measured"])
        self.assertTrue(all(pair["slide_px"] is None for pair in report["directions"][0]["transitions"]))
        (masks / "0000.png").unlink()
        with self.assertRaisesRegex(ValueError, "contact_masks"):
            self.qa("invalid", frames, contact_masks=str(masks))

    def test_interior_pop_and_wrap_are_separate(self):
        strip = Image.new("RGB", (64*5, 64), "black")
        strip.paste("white", (64*3, 0, 64*5, 64))
        path = self.root / "jump.png"
        strip.save(path)
        report = self.qa("jumps", path, columns=5, check_contacts=False, max_pop=.1, max_seam_delta=.1)
        direction = report["directions"][0]
        self.assertEqual(direction["peak_frame"], 3)
        self.assertAlmostEqual(direction["pop"], direction["seam"]["excess_delta"])
        self.assertTrue({"frame_pop", "loop_motion_jump"} <= {item["code"] for item in report["issues"]})

    def test_motion_inside_a_fixed_silhouette(self):
        strip = Image.new("RGBA", (64*8, 64))
        draw = ImageDraw.Draw(strip)
        for i in range(8):
            x = 64*i
            draw.rectangle((x+6, 6, x+56, 56), fill="black")
            draw.rectangle((x+14+i, 16, x+32+i, 46), fill="white")
        path = self.root / "stripe.png"
        strip.save(path)
        report = self.qa("flow", path, columns=8, check_contacts=False)
        self.assertEqual(report["warnings"], ["loop_flow_jump (1)"])
        self.assertEqual(report["issues"][0]["severity"], "note")
        self.assertTrue(report["ok"])
        strict = self.qa("flow-strict", path, columns=8, check_contacts=False, max_flow_jump_px=1)
        self.assertFalse(strict["ok"])
        self.assertTrue(all(pair["iou"] == 1 for pair in report["directions"][0]["transitions"]))

    def test_two_rendered_contacts_on_a_static_silhouette(self):
        # Opposing drifts cancel if both feet are averaged into one contact.
        strip = Image.new("RGBA", (64, 32))
        masks = Image.new("L", strip.size)
        for x, dx in ((0, 0), (32, 4)):
            ImageDraw.Draw(strip).rectangle((x+2, 4, x+29, 27), fill="black")
            for foot in (7-dx, 23+dx):
                ImageDraw.Draw(masks).point((x+foot, 27), fill=255)
        source = self.root / "pose.png"
        contacts = self.root / "feet.png"
        strip.save(source)
        masks.save(contacts)
        report = self.qa("feet", source, columns=2, contact_masks=str(contacts), loop=False)
        self.assertEqual(report["warnings"], ["foot_slide (1)"])
        self.assertEqual(report["issues"][0]["value"], 4)

    def test_validation_and_routing(self):
        brief = {"goal": "animqa", "input": "$source", "contact_masks": "$contacts"}
        slots = {}
        step, = main.validate(brief, slots=slots)["steps"]
        self.assertEqual(slots["contacts"], ["directory", "image"])
        self.assertEqual(steer.runtime_packages([step]), ["PIL", "numpy", "cv2"])
        self.assertEqual(steer.resources([step]), ["cpu"])
        self.assertEqual(main.contract.describe()["animqa"]["defaults"], animqa.DEFAULTS)
        for key, value in (("fps", 0), ("columns", False), ("directions", -1), ("padding", .5),
                           ("min_iou", 2), ("max_flow_jump_px", float("inf")), ("max_slide_px", -1),
                           ("alpha_threshold", 256), ("durations_ms", [20, 0]), ("pivots", [[2, .5]])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                main.validate({**brief, key: value}, slots={})
        doc = {"steps": [{"id": "take", "kind": "particles"},
                         {"id": "qa", "kind": "animqa", "input": "@take/atlas.json"},
                         {"id": "review", "kind": "pixelize", "input": "@qa/silhouettes.png"}]}
        main.validate(doc)
        doc["steps"][2]["input"] = "@qa"
        with self.assertRaisesRegex(ValueError, "expected"):
            main.validate(doc)

    def test_blender_bounce(self):
        render_bounce(self.root)
        variants(self.root)
        masks = str(self.root / "contacts.png")
        slide_masks = str(self.root / "slide_masks.png")
        for source, code, options in (
            ("bounce", None, {"contact_masks": masks}),
            ("bounce", None, {}),
            ("wrap", "loop_flow_jump", {}),
            ("slide", "foot_slide", {"contact_masks": slide_masks}),
            ("slide", "foot_slide", {}),
            ("jitter", "pivot_jitter", {}),
            ("pop", "silhouette_pop", {}),
        ):
            with self.subTest(source=source, options=options):
                name = source + ("_masked" if options else "_auto")
                report = self.qa(name, self.root / f"{source}.png", columns=16, fps=16, loop=True, **options)
                self.assertEqual(report["contacts"], "rendered" if options else "estimated")
                if code:
                    self.assertIn(code, {v["code"] for v in report["issues"]}, report)
                    if code == "loop_flow_jump" or code == "foot_slide" and not options:
                        self.assertEqual(next(v["severity"] for v in report["issues"] if v["code"] == code), "note")
                    else:
                        self.assertFalse(report["ok"])
                else:
                    self.assertTrue(report["ok"], report["issues"])
                    for image in animqa.IMAGES:
                        with Image.open(self.root / name / image) as sheet:
                            self.assertEqual(sheet.size, (16*80, 80))
                            self.assertIsNotNone(sheet.getbbox())

    def test_packed_atlas_reconstructs_source_size_frames(self):
        import contract

        atlas, originals = make_packed_atlas(self.root, "qa")
        source = animqa.read_source(atlas, {"check_contacts": False}, main.local, contract._image_header)
        self.assertEqual(source.size, (64, 64))
        self.assertEqual(source.count, len(originals))
        for actual, expected in zip(source.images(), originals):
            self.assertEqual(actual.size, expected.size)
            self.assertEqual(actual.tobytes(), expected.tobytes())
        report = self.qa("packed", atlas, check_contacts=False)
        self.assertEqual(report["size"], [64, 64])


if __name__ == "__main__":
    unittest.main()
