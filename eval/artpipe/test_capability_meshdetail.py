from contextlib import contextmanager
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import numpy as np
from PIL import Image
import trimesh

import main
import registry
from capabilities.meshdetail import infer, plan
from capabilities.meshdetail import run as block
from capabilities.meshdetail.run import jobs, run
import spatial

try:
    import torch
except ImportError:
    torch = None


class MeshdetailTests(unittest.TestCase):
    def step(self, **extra):
        return registry.normalize({"kind": "meshdetail", "seed": 5, "mesh": "a.glb", "picture": "a.png", **extra})

    def test_every_file_a_stage_loads_is_pinned(self):
        locks = main.read_job("workflows/artpipe/weights.lock.json")
        for resolution, strength, count in (("512", 1, 3), ("1024", 1, 4), ("1024", .7, 3)):
            step = self.step(resolution=resolution, strength=strength)
            rows = plan.weights(step, locks)
            self.assertEqual(len(rows), count)
            self.assertTrue(all(len(r["sha256"]) == 64 for r in rows))
            used = {job["weights"][name] for job in jobs(step, "a.png", False, Path("/home")) for name in job["loads"]}
            self.assertEqual(used, {"/home/" + r["path"] for r in rows})

    def test_the_fine_step_runs_after_the_coarse_one_and_loads_only_its_own_model(self):
        count, first, second, last = jobs(self.step(resolution="1024", strength=1), "a.png", True, Path("/home"))
        self.assertEqual([first["stage"], second["stage"]], [512, 1024])
        self.assertEqual(first["loads"], ["512", "vision"])     # its own transparency needs no matte model
        self.assertEqual(second["loads"], ["1024"])
        self.assertEqual([count["stage"], count["loads"], last["stage"], last["loads"]], ["count", [], "reduce", []])
        self.assertEqual(plan.stages(self.step(resolution="512", strength=1)), [512])

    def test_below_full_strength_the_fine_stage_starts_from_the_given_mesh(self):
        self.assertEqual(plan.stages(self.step(resolution="1024", strength=.75)), [1024])
        self.assertEqual(plan.stages(self.step(resolution="512", strength=.75)), [512])
        job = jobs(self.step(resolution="1024", strength=.75), "a.png", False, Path("/home"))[1]
        self.assertEqual((job["strength"], job["loads"]), (.75, ["1024", "vision", "matte"]))

    @unittest.skipUnless(torch, "needs Torch")
    def test_the_size_of_the_surface_comes_from_the_part_before(self):
        def saved(folder, patches):
            grid = {"direct3d_coords": torch.zeros((patches, 3), dtype=torch.int32), "direct3d_resolution": 1024}
            latent = {"samples": torch.zeros(1, 512, 4, 1), "direct3d_frames": [{"center": torch.ones(3), "scale": .1}], **grid}
            infer.save([[torch.ones(1, 2, 3), {}]], [[torch.zeros(1, 1, 3), {}]], latent, folder / "latent.safetensors")

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            saved(folder, 170798)
            (folder / "stagecount.json").write_text('[{"patches": 39738}]')
            self.assertEqual(block.surface({"stage": 512, "stages": [512, 1024]}, folder), 39738)
            self.assertEqual(block.surface({"stage": 1024, "stages": [512, 1024]}, folder), 170798)
            positive, negative, latent = infer.load(folder / "latent.safetensors")
            self.assertEqual(latent["direct3d_coord_counts"], [170798])
            self.assertEqual(latent["direct3d_frames"][0]["scale"], .1)
            self.assertEqual(positive[0][1]["direct3d_resolution"], 1024)
            self.assertFalse(negative[0][0].any())

    def test_the_memory_asked_for_covers_every_measured_peak(self):
        for stage, patches, peak in ((512, 13911, 3466), (512, 39738, 4249), (1024, 33087, 3812), (1024, 69959, 5689),
                                     (1024, 170798, 10953), (1024, 192255, 11792)):
            need = plan.need_mib(stage, patches)
            self.assertTrue(peak + 700 < need < peak + 1500, (stage, patches, need))

    @unittest.skipUnless(torch, "needs Torch")
    def test_skip_layers_stay_in_main_memory_and_come_back_one_at_a_time(self):
        class Block(torch.nn.Module):
            def __init__(self, skip):
                super().__init__()
                if skip:
                    self.skip_linear = torch.nn.Identity()

            def forward(self, x, skip=None):
                return skip.device.type if skip is not None else None

        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList(Block(i > 2) for i in range(5))
        card = torch.empty((1, 7, 4), device="meta")    # stands for the card
        with infer.keep_skips_in_main_memory(model):
            kept = card.new_empty((2, *card.shape))
            other = card.new_empty((1, 7, 4, 2))
        self.assertEqual((kept.device.type, tuple(kept.shape), kept.dtype), ("cpu", (2, 1, 7, 4), card.dtype))
        self.assertEqual(other.device.type, "meta")
        self.assertEqual(model.blocks[4](card, skip=kept[0]), "meta")

    def test_run_gives_a_plain_non_metal_mesh_and_leaves_no_work_files(self):
        box = trimesh.creation.box()
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            box.export(dest / "in.glb")
            Image.new("RGB", (8, 8), "grey").save(dest / "in.png")
            step = dict(self.step(resolution="1024", strength=1), mesh=dest / "in.glb", picture=dest / "in.png")
            seen = []

            def worker(job, work, name):
                from safetensors.numpy import load_file, save_file
                seen.append(job["stage"])
                self.assertEqual(len(load_file(work / "input.safetensors")["faces"]), 12)
                if job["stage"] == "reduce":
                    save_file({"vertices": np.asarray(box.vertices, "<f4"), "faces": np.asarray(box.faces, "<i4")},
                              work / "fine.safetensors")
                return [{"part": "sample", "seconds": 1}]

            with patch.object(block, "stage", side_effect=worker):
                path = run(step, dest, Path, None)
            self.assertEqual(seen, ["count", 512, 1024, "reduce"])
            doc = spatial.glb_info(path)
            self.assertEqual(doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"], 0)
            self.assertIn("NORMAL", doc["meshes"][0]["primitives"][0]["attributes"])
            self.assertEqual({p.name for p in dest.iterdir()}, {"in.glb", "in.png", "detailed.glb", "meshdetail.json"})
            self.assertEqual(json.loads((dest / "meshdetail.json").read_text())["faces"], 12)
            Image.new("RGBA", (8, 8)).save(dest / "in.png")
            with self.assertRaisesRegex(ValueError, "fully transparent"):
                run(step, dest, Path, None)

    def test_a_tiny_folded_triangle_does_not_turn_the_normal_around(self):
        # A flat square and a sliver at its corner that faces down and has a wide angle there.
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [.001, .00001, 0], [-.001, .00001, 0], [5, 5, 5]], "<f4")
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 5, 4], [0, 5, 4]])
        self.assertLess(trimesh.Trimesh(points, faces, process=False).vertex_normals[0][2], 0)
        normals = block.smooth_normals(points, faces)
        np.testing.assert_allclose(normals[:4], [[0, 0, 1]] * 4, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)      # the loose point too

    def real_process(self, folder, code, job):
        """Run one part with a small stand-in for the model process. Gives the report and what the lease saw."""
        script = folder / "worker.py"
        script.write_text(code)
        (folder / "stagecount.json").write_text('[{"patches": 40000}]')
        seen = []

        @contextmanager
        def lease(ticket, priority, free, **_):
            seen.append(("asked", ticket["resources"]["vram_mib"], "process started" if (folder / "pid").exists() else "no process yet"))
            try:
                yield
            finally:
                try:
                    os.kill(int((folder / "pid").read_text()), 0)
                    seen.append("process alive")
                except ProcessLookupError:
                    seen.append("process gone")

        with patch.object(block, "WORKER", script), patch("segment.ml_python", return_value=Path(sys.executable)), \
                patch("broker_runner.gpu", lease), patch("gpu_admission.physical_sample", return_value={"total_vram_mib": 16000}):
            try:
                return block.stage(dict(job, stages=[job["stage"]], weights={}, loads=[]), folder, "s"), seen
            except RuntimeError as error:
                return str(error), seen

    STAND_IN = """import json, os, sys, time
from pathlib import Path
folder = Path(sys.argv[1])
(folder / "pid").write_text(str(os.getpid()))
(folder / "stage512.json").write_text(json.dumps([{"part": "sample", "peak_mib": 5}]))
print("done", flush=True)
sys.stdout.close()
os.close(1)
time.sleep(.5)      # results are written, but the process still holds its graphics memory
END
"""

    def test_the_card_is_held_exactly_while_the_model_process_lives(self):
        for end, wanted in (("", list), ("raise ValueError('no luck')", str)):
            with self.subTest(end=end), tempfile.TemporaryDirectory() as name:
                got, seen = self.real_process(Path(name), self.STAND_IN.replace("END", end), {"stage": 512})
                self.assertIsInstance(got, wanted)
                self.assertEqual(seen, [("asked", plan.need_mib(512, 40000), "no process yet"), "process gone"])
                if end:
                    self.assertIn("no luck", got)

    def test_a_shape_too_large_for_the_card_says_so_and_never_waits(self):
        with tempfile.TemporaryDirectory() as name:
            Path(name, "stagecount.json").write_text("")
            with patch.object(block, "surface", return_value=400000):
                got, seen = self.real_process(Path(name), "", {"stage": 1024})
            self.assertIn("Use resolution 512", got)
            self.assertEqual(seen, [])

    def test_the_count_and_the_reduction_take_no_lease_and_cannot_see_the_card(self):
        code = """import json, os, sys
from pathlib import Path
folder = Path(sys.argv[1])
part = json.loads((folder / "job.json").read_text())["stage"]
(folder / f"stage{part}.json").write_text(json.dumps(os.environ["CUDA_VISIBLE_DEVICES"]))
"""
        for part in ("count", "reduce"):
            with self.subTest(part=part), tempfile.TemporaryDirectory() as name:
                self.assertEqual(self.real_process(Path(name), code, {"stage": part}), ("", []))


if __name__ == "__main__":
    unittest.main()
