"""Offline preflight checks plus tiny, real headless Blender renders when available."""
import json
import os
from pathlib import Path
from unittest import mock
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

from blender_session import BlenderSession
import contract
import render_lock
import spatial
import sprites
import flipbook
import main
from runs import Run
import steer
import vfx3d

TMP = ROOT / "data/artpipe/tmp"
COUNT, SIZE = 4, 40
BRIEF = {"goal": "fx", "engine": "vfx3d", "frames": COUNT, "resolution": SIZE, "seed": 17}


NO_LEASE = mock.patch.object(render_lock, "render_lock", side_effect=AssertionError("Blender renders on the processor here"))


class Vfx3dTests(unittest.TestCase):
    def test_routing(self):
        route = steer.route("fx", main.KINDS, main.ROUTE)
        self.assertIn("vfx3d", route["engines"])
        self.assertEqual(route["effects"], list(sprites.PARTICLE_EFFECTS))
        self.assertEqual(route["vfx3d"]["effects"], list(vfx3d.EFFECTS))
        with mock.patch.object(sys, "argv", ["art", "describe", "fx", "--full"]):
            told = main.main()["goals"]["fx"]["engine_fields"]
        self.assertTrue({"frames", "resolution"} <= set(told["vfx3d"]) and not {"count", "size"} & set(told["vfx3d"]))
        self.assertTrue({"count", "size"} <= set(told["particles"]))
        self.assertEqual(main.validate({"goal": "fx"})["steps"][0]["kind"], "particles")
        desc = contract.describe()
        self.assertEqual(set(desc["vfx3d"]["fields"]), {
            "effect", "preset", "frames", "resolution", "seed", "color", "palette", "loop", "camera",
            "sim_resolution", "samples", "density", "blur", "glow", "blend", "motion_vectors",
            "fps", "padding", "columns", "pivot", "durations_ms", "preview",
            "texturepacker", "ktx2", "image_formats",
        })
        self.assertEqual(desc["vfx3d"]["defaults"]["palette"], list(vfx3d.NEUTRAL_PALETTE))
        self.assertEqual(desc["particles"]["defaults"]["palette"], list(sprites.NEUTRAL_PALETTE))
        self.assertIn("preset", desc["vfx3d"]["deprecated"])
        self.assertIn("preset", desc["particles"]["deprecated"])
        self.assertIn("effects", desc["vfx3d"]["facts"])
        self.assertIn("effects", desc["particles"]["facts"])
        from runs import bundle_files
        for vectors in (True, False):
            step = main.validate({**BRIEF, "motion_vectors": vectors, "image_formats": ["webp"],
                                  "texturepacker": "both"})["steps"][0]
            expected = {"atlas.png", "atlas.json", "atlas.webp", "atlas.tp.json", "atlas.tp-array.json"}
            if vectors:
                expected.add("motion_vectors.png")
            self.assertEqual(set(bundle_files([step])["asset"]), expected)
        job = main.validate({**BRIEF, "variants": 2, "flipbook": {"origin": "bottom-left"}})
        self.assertEqual(steer.resources(job["steps"]), ["blender", "cpu"])
        self.assertEqual([s["seed"] for s in job["steps"]], [17, 18, 17, 18])
        self.assertEqual(job["steps"][2]["origin"], "bottom-left")
        self.assertEqual(job["steps"][2]["input"], "@asset_01/atlas.json")

    def test_validation_and_frame_references(self):
        for key, value in (("engine", "unknown"), ("frames", 0), ("frames", True), ("resolution", 0),
                           ("effect", "invalid"), ("preset", "invalid"), ("seed", -1), ("motion_vectors", 1),
                           ("camera", "side"), ("loop", "yes"), ("color", "#zzz"), ("palette", ["#123456"]),
                           ("sim_resolution", 1), ("sim_resolution", 10**6), ("samples", 0), ("samples", 999),
                           ("density", -0.1), ("blur", -1), ("glow", -0.5), ("blend", "unknown"),
                           ("durations_ms", [50]), ("padding", 99999)):
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                main.validate({**BRIEF, key: value})
        with self.assertRaises(ValueError):
            main.validate({**BRIEF, "color": "#ff00ff", "palette": ["#ff00ff"] * 3})
        with self.assertRaises(ValueError):
            main.validate({**BRIEF, "effect": "smoke", "preset": "smoke"})
        for bad_part in ({"effect": "invalid"}, {"preset": "invalid"}, {"effect": "motes", "preset": "motes"},
                         {"color": "#zzz"}, {"color": "#112233", "palette": ["#112233"] * 3}):
            with self.subTest(particles=bad_part), self.assertRaises(ValueError):
                main.validate({"goal": "fx", **bad_part})
        source = {"id": "fx", "kind": "vfx3d", "frames": 3, "motion_vectors": True}
        atlas = {"id": "sheet", "kind": "atlas", "frames": ["@fx/frames/0002.png", "@fx/motion_vectors.png"]}
        main.validate({"steps": [source, atlas]})
        for bad in ({"frames": 2}, {"motion_vectors": False}):
            with self.assertRaises(ValueError):
                main.validate({"steps": [{**source, **bad}, atlas]})

    def test_no_effect_injects_palette_or_hidden_defaults(self):
        self.assertFalse(hasattr(vfx3d, "PALETTES"))
        self.assertFalse(hasattr(sprites, "_PALETTES"))
        TMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP) as root:
            base = Path(root)
            for effect in sprites.PARTICLE_EFFECTS:
                with self.subTest(kind="particles", effect=effect):
                    dest = base / f"p_{effect}"
                    dest.mkdir()
                    sheet = sprites.sprites(
                        {"kind": "particles", "effect": effect, "size": [16, 16], "count": 2,
                         "amount": 8, "seed": 17, "preview": False},
                        dest, Path, lambda *_: None,
                    )
                    with Image.open(sheet) as im:
                        arr = np.asarray(im)
                    visible = arr[arr[..., 3] > 0]
                    self.assertGreater(len(visible), 0)
                    # Neutral grey-to-white ramp injects zero chroma into any effect.
                    self.assertTrue((visible[:, 0] == visible[:, 1]).all())
                    self.assertTrue((visible[:, 1] == visible[:, 2]).all())
                    atlas = json.loads((dest / "atlas.json").read_text())
                    self.assertEqual(atlas["meta"]["loop"], effect != "burst")      # a burst plays once
                    # Deprecated preset alias maps identically to effect.
                    alias = base / f"p_alias_{effect}"
                    alias.mkdir()
                    alias_sheet = sprites.sprites(
                        {"kind": "particles", "preset": effect, "size": [16, 16], "count": 2,
                         "amount": 8, "seed": 17, "preview": False},
                        alias, Path, lambda *_: None,
                    )
                    self.assertEqual(sheet.read_bytes(), alias_sheet.read_bytes())
            # Explicit color tint applies non-neutral chroma on particles.
            tinted = base / "p_tint"
            tinted.mkdir()
            tint_sheet = sprites.sprites(
                {"kind": "particles", "effect": "motes", "color": "#ff4411", "size": [16, 16],
                 "count": 2, "amount": 8, "seed": 17, "preview": False},
                tinted, Path, lambda *_: None,
            )
            with Image.open(tint_sheet) as im:
                arr = np.asarray(im)
            visible = arr[arr[..., 3] > 0]
            self.assertGreater(int(visible[:, 0].max()) - int(visible[:, 2].min()), 30)

            # Every vfx3d effect receives identical neutral defaults and palette in vfx3d.json.
            for key in ("effect", "preset"):
                for effect in vfx3d.EFFECTS:
                    with self.subTest(kind="vfx3d", key=key, effect=effect):
                        dest = base / f"v_{key}_{effect}"
                        dest.mkdir()
                        captured = {}

                        def fake_blender(folder, script):
                            captured.update(json.loads((folder / "vfx3d.json").read_text()))
                            frames = folder / "frames"
                            frames.mkdir()
                            for i in range(captured["frames"]):
                                im = Image.new("RGBA", (32, 32))
                                im.paste((180, 180, 180, 200), (6, 6, 26, 26))
                                im.save(frames / f"{i:04d}.png")

                        with (NO_LEASE,
                              mock.patch.object(spatial, "run_blender", side_effect=fake_blender)):
                            vfx3d.vfx3d(
                                {"kind": "vfx3d", key: effect, "frames": 2, "resolution": 32, "preview": False},
                                dest, Path, lambda *_: None,
                            )
                        self.assertEqual(captured["effect"], effect)
                        self.assertNotIn("preset", captured)
                        for field in ("palette", "samples", "density", "blur", "glow", "blend", "loop"):
                            self.assertEqual(captured[field], vfx3d.DEFAULTS[field])
                        atlas = json.loads((dest / "atlas.json").read_text())
                        self.assertEqual(atlas["meta"]["blend"], vfx3d.DEFAULTS["blend"])

    def test_forward_flow(self):
        y, x = np.indices((64, 64))
        a = np.exp(-((y - 28)**2 + (x - 30)**2) / 72).astype(np.float32)
        flow = vfx3d._flow(a, np.roll(a, (2, 4), axis=(0, 1)))
        np.testing.assert_allclose(np.median(flow[a > .25], axis=0), [4, 2], atol=.2)
        np.testing.assert_array_equal(vfx3d._flow(a, a), 0)

    def test_loop_overlaps_tail_in_premultiplied_alpha(self):
        TMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP) as root:
            paths = [Path(root) / f"{i:04d}.png" for i in range(5)]
            for i, path in enumerate(paths):
                frame = Image.new("RGBA", (32, 32))
                frame.paste((0, 0, 255, 255) if i == 4 else (255, 0, 0, 85), (6, 6, 26, 26))
                frame.save(path)
            kept = vfx3d._finish(paths, {"frames": 4, "overlap": 1, "preset": "smoke", "resolution": 32})
            self.assertEqual(kept, paths[:4])
            self.assertFalse(paths[-1].exists())
            with Image.open(paths[0]) as head:
                np.testing.assert_allclose(head.getpixel((12, 12)), (64, 0, 191, 170), atol=2)
            with Image.open(paths[1]) as second:
                self.assertEqual(second.getpixel((12, 12)), (255, 0, 0, 85))


class BlenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Blender draws on the CPU here. A host with several cards must not have to name one first.
        cls.enterClassContext(mock.patch.dict(os.environ, ARTPIPE_GPU_DEVICE="unset"))
        cls.enterClassContext(mock.patch.object(main.probe, "nvidia", return_value=[{"name": "GPU", "type": "cuda", "vram_mib": 8192}] * 2))
        check = main.doctor(False, main.validate(BRIEF)["steps"])
        if "Blender" in check["missing_or_changed"]:
            raise unittest.SkipTest("Blender not installed, set ARTPIPE_BLENDER or install the Blender Flatpak")
        if not check["ok"]:
            raise RuntimeError(check)

        TMP.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=TMP)
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.session = BlenderSession(cls.root)
        cls.addClassCleanup(cls.session.close)

    def render(self, brief):
        with (mock.patch.object(main, "ROOT", self.root),
              mock.patch.object(main, "OUT", self.root / "output/artpipe"),
              mock.patch.object(main, "api", side_effect=AssertionError("unexpected server request")),
              mock.patch("execution.fingerprint", return_value={"fixture": "0" * 64}),
              NO_LEASE,
              mock.patch.object(spatial, "run_blender", self.session.run)):
            result = main.run(brief)
        self.assertTrue(result["ok"], result)
        run = Run(self.root, result["manifest"], home=self.root)
        self.assertEqual(run.folder.parent, self.root / "output/artpipe")
        return run

    def check_frames(self, run, loop):
        folder = run.verified("asset", "frames")
        files = sorted(folder.glob("*.png"))
        self.assertEqual([f.name for f in files], [f"{i:04d}.png" for i in range(COUNT)])
        atlas = json.loads(run.verified("asset", "atlas.json").read_text())
        book = json.loads(run.verified("asset_flipbook").read_text())
        with Image.open(run.verified("asset")) as sheet:
            self.assertEqual(book, flipbook.convert(atlas, name="asset", actual_size=sheet.size))
            self.assertEqual(book["loop"], loop)
            self.assertEqual(book["timeline"]["count"], COUNT)
            self.assertEqual(book["frame_size"], [SIZE, SIZE])
            for path, entry in zip(files, atlas["frames"]):
                with Image.open(path) as im:
                    self.assertEqual((im.format, im.mode, im.size), ("PNG", "RGBA", (SIZE, SIZE)))
                    box = im.getchannel("A").getbbox()
                    self.assertIsNotNone(box, path)
                    self.assertGreater(min(box[:2]), 0)
                    self.assertLess(max(box[2:]), SIZE)
                    x, y = entry["frame"]["x"], entry["frame"]["y"]
                    self.assertEqual(sheet.crop((x, y, x + SIZE, y + SIZE)).tobytes(), im.tobytes())
        self.assertGreater(len({f.read_bytes() for f in files}), 1)
        with Image.open(run.verified("asset", "preview.webp")) as preview:
            self.assertEqual(preview.n_frames, COUNT)
            for i, duration in enumerate(book["timeline"]["durations_ms"]):
                preview.seek(i)
                preview.load()
                self.assertEqual(preview.info["duration"], duration)

        info = atlas["meta"]["motion_vectors"]
        vectors = run.verified("asset", info["image"])
        self.assertIn(vectors, run.delivery(run.steps[0]))
        with Image.open(vectors) as image:
            self.assertEqual(list(image.size), book["atlas_size"])
            flow = (np.asarray(image, dtype=float)[..., :2] - info["zero"]) * info["pixels_per_unit"]
        self.assertTrue(np.isfinite(flow).all())
        with Image.open(run.verified("asset")) as sheet:
            self.assertFalse(flow[np.asarray(sheet)[..., 3] == 0].any())
        for i, entry in enumerate(atlas["frames"]):
            x, y = entry["frame"]["x"], entry["frame"]["y"]
            self.assertEqual(flow[y:y+SIZE, x:x+SIZE].any(), i < COUNT - 1 or loop)

    def check_fills(self, run):
        boxes = []
        for path in sorted(run.verified("asset", "frames").glob("*.png")):
            with Image.open(path) as im:
                boxes.append(im.getchannel("A").getbbox())
        left, top, right, bottom = (f(b[i] for b in boxes) for i, f in enumerate((min, min, max, max)))
        self.assertGreater(max(right - left, bottom - top), .7 * SIZE)
        self.assertLess(abs(left + right - SIZE), .16 * SIZE)
        self.assertLess(abs(top + bottom - SIZE), .16 * SIZE)

    def check_effect(self, effect, **settings):
        brief = {**BRIEF, "effect": effect, "motion_vectors": True, **settings}
        run = self.render(brief)
        self.check_frames(run, brief.get("loop", False))
        if effect != "magic_ring":
            self.check_fills(run)
        if effect in ("magic_ring", "sparks"):
            # Repack through the public atlas step as well as checking the built-in packer.
            job = main.validate({**brief, "motion_vectors": False})
            job["steps"].extend([
                {"kind": "atlas", "id": "sheet", "input": "@asset/frames", "columns": 4, "padding": 0},
                {"kind": "flipbook", "id": "uv", "input": "@sheet/atlas.json"},
            ])
            repeat = self.render(job)
            repacked = json.loads(repeat.verified("uv").read_text())
            self.assertEqual(repacked["atlas_size"], [SIZE * COUNT, SIZE])
            self.assertEqual(run.verified("asset").read_bytes(), repeat.verified("asset").read_bytes())
            self.assertFalse((repeat.folder / "asset/motion_vectors.png").exists())

    def test_smoke(self):
        self.check_effect("smoke", loop=True, sim_resolution=32, blur=0.55)

    def test_fire(self):
        self.check_effect("fire", color="#ffaa33", density=0.015, blend="additive-src-alpha")

    def test_explosion(self):
        self.check_effect("explosion")

    def test_magic_ring(self):
        self.check_effect("magic_ring", loop=True, palette=["#472aff", "#30d4ff", "#edf9ff"],
                          samples=24, glow=1.6, blend="additive-src-alpha")

    def test_sparks(self):
        self.check_effect("sparks", camera="top", columns=4, padding=0)


class ColourWarningTests(unittest.TestCase):
    def test_grey_fire_is_named_and_coloured_or_neutral_effects_are_not(self):
        import vfx3d
        self.assertIn("grey", vfx3d.warnings({"effect": "fire"})[0])
        for job in ({"effect": "fire", "palette": ["#200", "#f80", "#ffc"]}, {"effect": "sparks", "color": "#fa0"}, {"effect": "smoke"}):
            self.assertEqual(vfx3d.warnings(job), [])


if __name__ == "__main__":
    unittest.main()
