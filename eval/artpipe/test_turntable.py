"""Share a CPU Blender session across the turntable and sprite lighting checks."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from blender_session import BlenderSession
import dircheck
import litsprite
import main
import spatial
from test_atlaspack import _assert_no_overlap, _reconstruct_frame
from test_litsprite import sphere, pixels


class TurntableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        vase_step = json.loads((ROOT / "workflows/artpipe/lathe-vase.json").read_text(encoding="utf-8"))["steps"][0]
        job = {"seed": 42, "steps": [
            {**vase_step, "id": "vessel", "height": 0.3, "sides": 24, "body": "#5b7c8d"},
            {"id": "views", "kind": "dirsprite", "input": "@vessel",
             "directions": 8, "size": 96, "columns": 4, "fps": 8, "samples": 2,
             "denoise": False, "preview": False},
            {"id": "qa", "kind": "dircheck", "input": "@views/atlas.json", "directions": 8},
            {"id": "pack", "kind": "atlaspack", "frames": [f"@views/clips/00/{i:02}/frames/0000.png" for i in range(8)], "trim": True,
             "extrude": 1, "padding": 2, "max_size": [128, 128], "power_of_two": True,
             "allow_rotation": True, "pivot": [0.5, 1.0], "fps": 8, "preview": False},
            {"id": "fb", "kind": "flipbook", "input": "@pack/atlas.json", "origin": "bottom-left"},
        ]}
        cls.session = BlenderSession(cls.root)
        cls.addClassCleanup(cls.session.close)
        with (mock.patch.object(main, "ROOT", cls.root),
              mock.patch.object(main, "OUT", cls.root / "output/artpipe"),
              mock.patch.object(main, "api", side_effect=AssertionError("unexpected ComfyUI call")),
              mock.patch.object(spatial, "run_blender", cls.session.run)):
            cls.result = main.run(job)

    def test_contact_preview_with_and_without_shadow(self):
        import registry
        from capabilities.litscene import run

        folder = self.root / "contact"
        folder.mkdir()
        sprite = folder / "sprite.png"
        Image.new("RGBA", (12, 28), (200, 100, 50, 255)).save(sprite)
        job = registry.normalize(dict(kind="litscene", input=str(sprite), size=[96, 96], samples=2, seed=17))
        with mock.patch.object(spatial, "run_blender", self.session.run):
            lit = run.run(job, folder, Path, None)
        self.assertEqual(lit.name, "lit.png")
        self.assertFalse((folder / "scene.glb").exists())
        self.assertTrue(np.any(pixels(lit) != pixels(folder / "unshadowed.png")))

    def test_blender_lights_move_on_a_flat_card(self):
        # Neutralize painted lighting so only tangent-space normals change it.
        uniform, expected, radius = sphere()
        uniform[..., :3] = 160
        source = self.root / "card.png"
        Image.fromarray(uniform).save(source)
        job = dict(input=str(source), materials=[], preview=True, bevel=40, blur=1,
                   strength=40, convention="directx")
        with mock.patch.object(spatial, "run_blender", self.session.run):
            out = litsprite.litsprite(job, self.root / "lit", Path, self.fail)
        left = pixels(out.parent / "light-left.png")
        right = pixels(out.parent / "light-right.png")
        self.assertEqual(left.shape, uniform.shape)
        for side in (-1, 1):
            mask = (radius < 0.9) & (expected[..., 0] * side > 0.3)
            change = right[mask, :3].mean() - left[mask, :3].mean()
            self.assertGreater(change * side, 30)

    def test_blender_procedural_turntable_packed_and_roundtripped(self):
        self.assertTrue(self.result["ok"], self.result)
        atlas_path = self.root / self.result["results"]["pack"]
        pack_dir = atlas_path.parent
        doc = json.loads(atlas_path.read_text(encoding="utf-8"))
        _assert_no_overlap(self, doc)
        self.assertEqual(len(doc["frames"]), 8)
        self.assertTrue(any(f["trimmed"] for f in doc["frames"]))
        frames_dir = (self.root / self.result["results"]["views"]).parent / "clips/00"
        for i, entry in enumerate(doc["frames"]):
            with Image.open(frames_dir / f"{i:02d}/frames/0000.png") as orig:
                orig_rgba = orig.convert("RGBA")
                rebuilt = _reconstruct_frame(pack_dir, doc, entry)
                self.assertEqual(rebuilt.size, orig_rgba.size)
                # Compare every non-transparent pixel exactly (trimmed alpha==0 borders are zeroed).
                orig_arr = np.asarray(orig_rgba)
                reb_arr = np.asarray(rebuilt)
                visible = orig_arr[:, :, 3] > 0
                np.testing.assert_array_equal(reb_arr[visible], orig_arr[visible])
                self.assertTrue((reb_arr[~visible, 3] == 0).all())
        fb = json.loads((self.root / self.result["results"]["fb"]).read_text(encoding="utf-8"))
        self.assertEqual(fb["timeline"]["count"], 8)
        self.assertEqual(fb["origin"], "bottom-left")

    def test_real_8dir_lathe_turntable_passes_and_catches_shift_and_tint(self):
        self.assertTrue(self.result["ok"], self.result)
        qa_path = self.root / self.result["results"]["qa"]
        run_dir = qa_path.parent.parent
        self.assertEqual(run_dir.parent, self.root / "output/artpipe")
        clean_report = json.loads(qa_path.read_text(encoding="utf-8"))
        self.assertTrue(clean_report["ok"], clean_report)
        self.assertEqual(clean_report["direction_count"], 8)
        self.assertEqual(clean_report["hard_failures"], [])
        self.assertGreaterEqual(clean_report["metrics"]["mirror"]["min_iou"], 0.80)
        self.assertLessEqual(clean_report["metrics"]["silhouette"]["max_pivot_drift_px"], 4.0)
        self.assertLessEqual(clean_report["metrics"]["palette"]["max_delta_e"], 0.06)

        # Copy the 8 rendered frames, shift one direction by 8 px and tint another.
        frames_src = run_dir / "views/clips/00"
        mutated = self.root / "mutated"
        mutated.mkdir()
        frame_files = sorted(frames_src.glob("*/frames/0000.png"))
        self.assertEqual(len(frame_files), 8)
        for i, src in enumerate(frame_files):
            shutil.copyfile(src, mutated / f"{i:04}.png")

        # Shift direction 2 by +8 px horizontally.
        shift_path = mutated / "0002.png"
        with Image.open(shift_path) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        shifted = np.zeros_like(rgba)
        shifted[:, 8:, :] = rgba[:, :-8, :]
        Image.fromarray(shifted, mode="RGBA").save(shift_path)

        # Tint direction 5 strongly toward warm magenta/red over opaque pixels.
        tint_path = mutated / "0005.png"
        with Image.open(tint_path) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        tinted = rgba.copy()
        fg = tinted[:, :, 3] > 0
        tinted[fg, 0] = np.clip(tinted[fg, 0].astype(np.int32) + 110, 0, 255).astype(np.uint8)
        tinted[fg, 1] = np.clip(tinted[fg, 1].astype(np.int32) - 50, 0, 255).astype(np.uint8)
        tinted[fg, 2] = np.clip(tinted[fg, 2].astype(np.int32) - 40, 0, 255).astype(np.uint8)
        Image.fromarray(tinted, mode="RGBA").save(tint_path)

        mut_report = dircheck.inspect_directions(mutated, max_palette_drift=0.06, max_pivot_drift_px=4)
        self.assertFalse(mut_report["ok"])
        codes = {f["code"] for f in mut_report["hard_failures"]}
        self.assertIn("pivot_drift", codes)
        self.assertIn("palette_drift", codes)
        self.assertIn("pivot_drift", mut_report["directions"]["dir_02"]["failures"])
        self.assertIn("palette_drift", mut_report["directions"]["dir_05"]["failures"])
        self.assertGreaterEqual(mut_report["directions"]["dir_02"]["pivot_drift_px"], 7.0)
        self.assertGreater(mut_report["directions"]["dir_05"]["palette_drift"], 0.06)

        # Exercise identity QA with a deterministic stand-in for the external
        # model. The separate unit fixture checks the outlier/failure path.
        def embeddings(images, weights, device_pref):
            self.assertEqual(len(images), 8)
            features = np.array([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) for im in images])
            return features / np.linalg.norm(features, axis=1, keepdims=True), "cpu"

        stub = self.root / "stub.safetensors"
        stub.touch()
        with mock.patch.object(dircheck, "_compute_dinov3_embeddings", embeddings):
            report = dircheck.inspect_directions(run_dir / "views/atlas.json", directions=8, identity_check=True,
                                                min_identity_similarity=0.60, weights_path=stub)
        self.assertTrue(report["ok"], report)
        identity = report["metrics"]["identity"]
        self.assertTrue(identity["checked"])
        self.assertGreater(identity["mean_pairwise_similarity"], 0.80)
        self.assertEqual(len(identity["similarity_matrix"]), 8)


if __name__ == "__main__":
    unittest.main()
