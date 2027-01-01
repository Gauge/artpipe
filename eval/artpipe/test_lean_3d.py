"""Exercise lean Pixal3D selection and admission without loading GPU packages."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import job_fit
import main
import model_profiles
import spatial
import steer
from capabilities.mesh import run as lean
from model_registry import load_locks

FIXTURE = "eval/artpipe/shipset/store/chars/cel_anime_apprentice.cutout.alpha.png"


class LeanMeshTest(unittest.TestCase):
    def test_public_bindings_and_pins(self):
        ordinary = {"kind": "mesh", "input": "cutout.png"}
        named = {"kind": "mesh", "front": "front.png", "back": "back.png"}
        self.assertEqual(steer.backend(ordinary), "comfy/mesh")
        self.assertEqual(steer.backend(named), "comfy/pixal3d")
        job = dict(ordinary, loading="lean", model=lean.PIXAL)
        self.assertEqual(model_profiles.model_id(job), lean.PIXAL)
        self.assertEqual(steer.backend(job), "cuda")
        deps = steer.dependencies([job], load_locks())
        self.assertFalse(deps["nodes"])
        self.assertFalse(deps["blender"])
        self.assertIn(str(lean.python_path()), deps["commands"])
        self.assertEqual(len(deps["files"]), 4)
        self.assertTrue(all(row.get("sha256") for row in deps["files"]))

    def test_validation(self):
        choose = {"id": "model", "kind": "mesh", "model": lean.PIXAL, "loading": "lean", "input": FIXTURE}
        main.validate({"steps": [choose]})
        with self.assertRaisesRegex(ValueError, "model=pixal3d"):
            main.validate({"steps": [dict(choose, model="mesh")]})
        with self.assertRaisesRegex(ValueError, "transparent cutouts"):
            main.validate({"steps": [dict(choose, matte="birefnet")]})
        with self.assertRaisesRegex(ValueError, "PBR mesh"):
            main.validate({"steps": [dict(choose, material="clay")]})
        with self.assertRaisesRegex(ValueError, "needs front"):
            main.validate({"steps": [dict(choose, loading="comfy")]})

    def test_unsupported_platform_refuses_before_intake_lease_or_worker(self):
        step = {"id": "model", "kind": "mesh", "loading": "lean", "model": lean.PIXAL, "input": FIXTURE}
        for platform in ("Windows", "Darwin"):
            with self.subTest(platform=platform), \
                    patch.object(lean.platform, "system", return_value=platform), \
                    patch("broker_runner.gpu") as lease, patch.object(lean, "launch") as launch, \
                    patch.object(main, "diagnostic_hardware") as hardware:
                row, = job_fit.rows([step], {}, [], steer.backend)
                self.assertEqual(row["verdict"], "never")
                self.assertIn("loading=comfy", row["reason"])
                with self.assertRaisesRegex(ValueError, "require Linux"):
                    main.run({"steps": [step]})
                with self.assertRaisesRegex(ValueError, "require Linux"):
                    lean.run(step, Path("."), Path("subject.png"))
                hardware.assert_not_called()
                lease.assert_not_called()
                launch.assert_not_called()

    def test_multiview_lean_admission_preserves_ordinary_mesh(self):
        host = {"device_resolution": {"device": {"vram_mib": 24576, "free_mib": 23000}},
                "ram_mib": 65536, "ram_available_mib": 45000}
        named = {"id": "model", "kind": "mesh", "front": FIXTURE, "back": FIXTURE}
        single = {"id": "model", "kind": "mesh", "input": FIXTURE}
        with patch.object(lean.platform, "system", return_value="Linux"):
            row, = job_fit.rows([dict(named, loading="lean")], host, [], steer.backend)
            self.assertEqual(row["verdict"], "never")
            self.assertIn("Multi-view memory is unmeasured", row["reason"])
            with patch("broker_runner.gpu") as lease, patch.object(lean, "launch") as launch:
                with self.assertRaisesRegex(ValueError, "Multi-view memory is unmeasured"):
                    main.run({"steps": [dict(named, loading="lean")]})
                lease.assert_not_called()
                launch.assert_not_called()
            row, = job_fit.rows([dict(single, loading="lean")], host, [], steer.backend)
            self.assertEqual(row["verdict"], "now")
            self.assertEqual((row["vram_mib"], row["ram_mib"]), (10500, 15100))
        with patch.object(lean.platform, "system", return_value="Windows"):
            for step in (named, single):
                main.validate({"steps": [step]})
                self.assertIsNone(lean.preflight(step))
                row, = job_fit.rows([step], host, [], steer.backend)
                self.assertNotEqual(row["verdict"], "never")

    def test_spatial_uses_lean_runner_and_preserves_batch_layout(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            image = folder / "subject.png"
            Image.new("RGBA", (8, 8)).save(image)
            render = Mock()
            with patch.object(lean, "run", side_effect=lambda job, dest, source, **kw: dest / "pass-01.glb") as run:
                path = spatial.spatial({"kind": "mesh", "input": str(image), "loading": "lean",
                                        "id": "model", "seed": 13, "batch_size": 2},
                                       folder, Path, render)
            self.assertEqual(path, folder / "pass-01.glb")
            self.assertEqual([(args[0]["seed"], args[1]) for args, _ in run.call_args_list],
                             [(13, folder), (14, folder / "batch/0002")])
            render.assert_not_called()
