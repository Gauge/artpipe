"""Offline checks for Print Prep's public runtime diagnostic and worker selection."""

import json
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import printprep_runtime as runtime
import setup_runtime
import setup_tools
import workbench_jobs


class PrintPrepRuntimeTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(prefix="test-printprep-", dir=scratch)
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)

    def empty_cli(self):
        clean = self.home / "empty-python"
        venv.create(clean)
        python = str(runtime.venv_python(clean))
        env = {**os.environ, "ARTPIPE_HOME": str(self.home), "ARTPIPE_PYTHON": python}
        env.pop("ARTPIPE_PRINT_PYTHON", None)
        return [python, "-B", str(ROOT / "art.py")], env

    def art(self, cli, env, *args, code=0):
        process = subprocess.run([*cli, *args], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(process.returncode, code, process.stdout + process.stderr)
        return json.loads(process.stdout)

    def test_doctor_points_an_empty_python_to_the_printprep_stage(self):
        fix = runtime.setup_command()
        if fix is None:
            self.skipTest("managed Print Prep platform")
        cli, env = self.empty_cli()
        model = self.home / "model.glb"
        model.write_bytes(b"glTF")
        step = json.dumps({"goal": "printprep", "mode": "check", "model": str(model), "wall_mm": 1})
        self.art(cli, env, "plan", step, "--save", "check-runtime")
        report = self.art(cli, env, "doctor", "--job", "check-runtime", code=1)
        self.assertFalse(report["ok"])
        reason = report["runnability"][0]["reason"]
        self.assertIn(cli[0], reason)
        self.assertIn("manifold3d, embreex, rtree, numba", reason)
        self.assertTrue(reason.endswith(f"Run {fix}"), report)
        self.assertNotIn("--stage comfy", json.dumps(report))
        self.assertEqual(report["setup_fix_cmd"], fix)
        self.assertEqual(report["next"], fix)
        preview = self.art(cli, env, "install", "--dry-run", "--job", "check-runtime", "--full")
        self.assertFalse(preview["ready"])
        self.assertEqual(preview["setup_fix_cmd"], fix)
        self.assertEqual(preview["next"], fix)

    @unittest.skipUnless(os.environ.get("ARTPIPE_TEST_PRINTPREP_CACHE"), "needs pinned setup archives")
    def test_public_doctor_command_repairs_an_unloadable_managed_module(self):
        fix = runtime.setup_command()
        if fix is None:
            self.skipTest("managed Print Prep platform")
        cli, env = self.empty_cli()
        # Setup still verifies every pin and installs into a fresh, isolated home.
        shutil.copytree(os.environ["ARTPIPE_TEST_PRINTPREP_CACHE"], self.home / "data/artpipe/cache/setup")

        def run_fix(command):
            args = ["cmd.exe", "/d", "/c", command] if sys.platform == "win32" else shlex.split(command)
            result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(json.loads(result.stdout)["ok"])

        run_fix(fix)
        prefix = self.home / "packages/printprep"
        worker = runtime.venv_python(prefix)
        model = self.home / "box.glb"
        subprocess.run([str(worker), "-I", "-B", "-c",
                        "import sys, trimesh; trimesh.creation.box().export(sys.argv[1])", str(model)],
                       env=env, check=True)
        step = {"goal": "printprep", "mode": "check", "model": str(model), "wall_mm": 1}
        self.art(cli, env, "plan", json.dumps(step), "--save", "repair-runtime")
        self.assertTrue(self.art(cli, env, "doctor", "--job", "repair-runtime")["ok"])
        self.art(cli, env, "run", "repair-runtime")
        ext = next(path for path in prefix.rglob("manifold3d.*") if path.suffix in {".so", ".pyd"})
        ext.unlink()
        ext.write_bytes(b"invalid native module")
        self.assertTrue((prefix / ".artpipe.json").is_file())

        doctor = self.art(cli, env, "doctor", "--job", "repair-runtime", code=1)
        self.assertIn("cannot import manifold3d", doctor["runnability"][0]["reason"])
        self.assertEqual(doctor["setup_fix_cmd"], fix)
        run_fix(doctor["setup_fix_cmd"])
        self.assertTrue(self.art(cli, env, "doctor", "--job", "repair-runtime")["ok"])
        result = self.art(cli, env, "run", "repair-runtime")
        status = self.art(cli, env, "status", Path(result["manifest"]).parent.name, "--outputs")
        self.assertTrue(status["outputs"])

    def test_cold_import_timeout_names_a_retry_instead_of_reinstall(self):
        with patch.object(runtime, "import_fault", return_value=runtime.PROBE_TIMEOUT):
            detail = runtime.worker_fault("slow-python")
        self.assertIn("Retry doctor", detail)
        self.assertNotIn("--stage printprep", detail)

    def test_failed_publish_restores_the_previous_prefix(self):
        previous = self.home / "printprep"
        previous.mkdir()
        marker = previous / "old"
        marker.touch()
        with self.assertRaises(FileNotFoundError):
            setup_tools.replace_printprep(self.home / "missing-staged-prefix", previous)
        self.assertTrue(marker.is_file())
        self.assertEqual(list(self.home.iterdir()), [previous])

    @unittest.skipUnless(all(find_spec(name.split(".", 1)[0]) for name in runtime.IMPORTS),
                         "Print Prep worker dependencies")
    def test_public_plate_export_with_an_empty_cli(self):
        import trimesh

        cli, env = self.empty_cli()
        env["ARTPIPE_PRINT_PYTHON"] = sys.executable
        model = self.home / "box.glb"
        trimesh.creation.box().export(model)
        settings = self.home / "printer.json"
        settings.write_text(json.dumps({"technology": "fff", "nozzle_mm": 0.4, "min_wall_mm": 0.6,
                                        "min_detail_mm": 0.4, "layer_mm": 0.15, "overhang_degrees": 45}),
                            encoding="utf-8")
        job = {"seed": 17, "steps": [
            {"id": "solid", "kind": "printprep", "mode": "solidify", "model": str(model),
             "settings": str(settings), "height_mm": 20, "distance_mm": 0.05},
            {"id": "plate", "kind": "printprep", "mode": "export", "bundle": "@solid/bundle"},
        ]}
        self.art(cli, env, "plan", json.dumps(job), "--save", "check-plate")
        self.assertTrue(self.art(cli, env, "doctor", "--job", "check-plate")["ok"])
        result = self.art(cli, env, "run", "check-plate")
        manifest = Path(result["manifest"])
        status = self.art(cli, env, "status", manifest.parent.name, "--outputs")
        self.assertIn("data/pieces.png", json.dumps(status["outputs"]["plate"]))
        self.assertTrue(status["ok"])
        plate = manifest.parent / "plate/data"
        self.assertTrue((plate / "plate.3mf").is_file())
        print_report = json.loads((plate / "print.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(next(iter(print_report["pieces"].values()))["volume_mm3"], 8000)

    @unittest.skipUnless(find_spec("PIL"), "Pillow for the Print Prep worker")
    def test_missing_cli_pillow_still_rejects_a_malformed_proof_png(self):
        from PIL import Image
        from acceptance import Gates, Rejected

        png = self.home / "pieces.png"
        Image.new("RGB", (4, 4), "white").save(png)
        png.write_bytes(png.read_bytes()[:-12])
        step = {"kind": "printprep", "mode": "export"}
        with patch.dict(sys.modules, {"PIL": None}), patch.dict(os.environ, ARTPIPE_PRINT_PYTHON=sys.executable):
            with self.assertRaisesRegex(Rejected, "decode"):
                Gates(step, {}).inspect(png, primary=False)

    def test_probe_checks_that_a_native_module_actually_loads(self):
        name = "artpipe_unloadable_test_extension"
        (self.home / (name + EXTENSION_SUFFIXES[0])).write_bytes(b"invalid shared library")
        with patch.dict(os.environ, PYTHONPATH=str(self.home)):
            self.assertIn(f"cannot import {name}:", runtime.import_fault(sys.executable, (name,)))

    def test_geometry_prefers_override_and_ranges_use_the_cli(self):
        geometry = {"kind": "printprep", "mode": "export"}
        ranges = {"kind": "printprep", "mode": "ranges"}
        managed = runtime.venv_python(self.home / "packages/printprep")
        managed.parent.mkdir(parents=True)
        managed.touch()
        with patch.object(runtime, "runtime_home", self.home), patch.dict(os.environ, ARTPIPE_PRINT_PYTHON=""):
            self.assertEqual(workbench_jobs.worker_python(geometry), str(managed))
            with patch.dict(os.environ, ARTPIPE_PRINT_PYTHON="missing-print-python"):
                self.assertEqual(workbench_jobs.worker_python(geometry), "missing-print-python")
                self.assertEqual(workbench_jobs.worker_python(ranges), sys.executable)
                self.assertIn("Set ARTPIPE_PRINT_PYTHON", workbench_jobs.input_fault(geometry, lambda _: None))
                self.assertIsNone(workbench_jobs.input_fault(ranges, lambda _: None))
            managed.unlink()
            self.assertEqual(workbench_jobs.worker_python(geometry), sys.executable)

    def test_windows_uses_native_wheels_and_existing_platform_archives(self):
        with patch.object(sys, "platform", "win32"):
            lock = setup_runtime.pins()
        self.assertEqual(lock["platform"], "windows-x86_64")
        self.assertEqual(lock["archives"]["python"]["executable"], "python.exe")
        self.assertIn("msvc-runtime", lock["archives"])
        data = json.loads((ROOT / lock["environments"]["printprep"]["wheels"]).read_text(encoding="utf-8"))
        for platform in ("linux-x86_64", "windows-x86_64"):
            self.assertEqual(data[platform].keys(), data["licenses"].keys())
            self.assertNotIn("libigl", data[platform])
        for pin in data["windows-x86_64"].values():
            self.assertTrue(pin["url"].endswith(("win_amd64.whl", "none-any.whl")))
