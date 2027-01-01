"""Workbench imports without fit packages, plus full sweeps for installed native workers."""

from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve()
TOOLS = HERE.parents[2] / "tools/artpipe"
WORKBENCH = TOOLS / "workbench"
BLENDER = {"delivery_mesh", "delivery_render", "finishing", "mesh_reduce", "render", "surfaces"}
CAD = {"partkit", "precision", "precision_drawing", "precision_threads", "solid_geometry", "solid_mesh"}
FIT_PACKAGES = ("torch", "mitsuba", "drjit")
PROCESSOR_PACKAGES = ("cv2", "manifold3d", "numpy", "PIL", "scipy", "skimage", "trimesh")
CLI_SCRIPTS = ("carved", "carved_refine", "carved_relief", "fitviews", "fitviews_directions")


class BlockFitPackages:
    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in FIT_PACKAGES:
            self.attempts.append(fullname)
            raise ModuleNotFoundError(f"No module named {fullname!r} (blocked by test)", name=fullname)


def check_help(test):
    for name in CLI_SCRIPTS:
        script = WORKBENCH / (name + ".py")
        with patch.object(sys, "argv", [str(script), "--help"]), redirect_stdout(StringIO()) as help_text:
            with test.assertRaises(SystemExit) as stopped:
                runpy.run_path(str(script), run_name="__main__")
        test.assertEqual(stopped.exception.code, 0)
        test.assertIn("usage:", help_text.getvalue())


def check_import_regression():
    sys.path.insert(0, str(TOOLS))
    test = unittest.TestCase()
    blocked = BlockFitPackages()
    sys.meta_path.insert(0, blocked)
    for module in (*CLI_SCRIPTS, "carved_refine_photo", "fitviews_surface"):
        import_module(f"workbench.{module}")
    check_help(test)
    test.assertFalse(blocked.attempts)
    test.assertFalse(set(FIT_PACKAGES) & sys.modules.keys())


def check_install_advice(test, error, index):
    message = str(error)
    test.assertIn("Surface fitting requires torch. Run ", message)
    command = message.split("Run ", 1)[1]
    argv = shlex.split(command, posix=sys.platform != "win32")
    test.assertEqual(argv[argv.index("--python") + 1].strip('"'), sys.executable)
    test.assertIn("torch==2.11.0", argv)
    test.assertIn(f"https://download.pytorch.org/whl/{index}", argv)


def check_preflight(folder):
    # Real sheet and GLB, with only the optional packages and GPU entry blocked.
    sys.path.insert(0, str(TOOLS))
    test = unittest.TestCase()
    blocked = BlockFitPackages()
    sys.meta_path.insert(0, blocked)
    from test_fitviews import f, part_glb, sheet
    from workbench_run import argv_for, short_answer

    model = folder / "source.glb"
    part_glb(model, "#765333")
    sheet(folder, size=64)
    out = folder / "direct"
    calibration = folder / "sheet_views.json"
    order = {"kind": "finish3d", "mode": "lights", "model": str(model), "views": str(calibration)}
    public = folder / "public"
    public.mkdir()
    for args, result, index in (
        ([str(model), str(folder), "--out", str(out), "--broker"], out, "cu128"),
        (argv_for(public, order), public / "data", "cpu"),
    ):
        stderr = StringIO()
        with (patch.object(sys, "argv", [str(WORKBENCH / "fitviews.py"), *args]),
              patch("gpu_cards.bind") as bind,
              patch("broker_runner.gpu", side_effect=AssertionError("entered GPU lease")) as lease,
              redirect_stdout(StringIO()), redirect_stderr(stderr),
              test.assertRaises(SystemExit) as stopped):
            f.main()
        test.assertEqual(stopped.exception.code, 1)
        error = stderr.getvalue().strip()
        check_install_advice(test, error, index)
        if index == "cpu":
            answer = short_answer(order, {"error": error}, stopped.exception.code, {})
            test.assertEqual(answer["status"], "not checked")
            test.assertEqual(answer["next"], error.split("Run ", 1)[1])
        test.assertFalse(result.exists())
        bind.assert_not_called()
        lease.assert_not_called()

    # An estimate-only legacy fit and a qualified material finish both reach proposal.
    recorded = json.loads(calibration.read_text())
    legacy = {key: value for key, value in recorded.items() if key not in ("details", "lighting")}
    calibration.write_text(json.dumps(legacy))
    options = SimpleNamespace(model=model, sheet=folder, out=folder / "legacy",
                              backend="llvm", threads=1, fit_px=320, eval_px=1024, map_px=256,
                              detail_px=4096, epochs=24, spp=16, eval_spp=32, shape_mm=0.)

    class ReachedProposal(Exception):
        pass

    def check_materials():
        with (patch.object(f, "load_renderer"),
              patch.object(f, "estimate_light", return_value=(None, {"confidence": "low"})) as estimate,
              patch.object(f, "propose", side_effect=ReachedProposal) as propose,
              test.assertRaises(ReachedProposal)):
            f.run_on_card(options)
        test.assertEqual(propose.call_args.args[0], "materials")
        test.assertEqual(estimate.call_count, 0 if getattr(options, "all_views", False) else 1)

    check_materials()
    calibration.write_text(json.dumps(recorded))
    options.all_views = True
    options.qualification = folder / "qualification.json"
    options.out = folder / "qualified"
    views, *_ = f.read_sheet(folder, all_views=True)
    modules = (f, f.fitviews_detail, f.fitviews_gloss, f.fitviews_paint, f.fitviews_surface, f.fitviews_unwrap)
    options.qualification.write_text(json.dumps({
        "fitting_settings": f.fitting_settings(options),
        "implementation_sha256": {Path(module.__file__).name: f.file_digest(Path(module.__file__)) for module in modules},
        "input_glb_sha256": f.file_digest(model),
        "sheet_calibration_sha256": f.file_digest(calibration),
        "sheet_reference_images_sha256": f.reference_digest(views),
        "fit_scope": "reserved cameras",
        "held_out": {"back": {"before": {"mean_delta_e76": 5.}, "after": {"mean_delta_e76": 4.}}},
        "judged_finish": "materials",
        "other_proposals": {"surface": {
            "held_out": {"back": {"before": {"mean_delta_e76": 5.}, "after": {"mean_delta_e76": 6.}}}}},
        "output_glb_sha256": f.file_digest(model),
        "mean_delta_e76": {"before": 5., "after": 4.},
    }))
    check_materials()
    test.assertEqual(blocked.attempts, ["torch", "torch"])


def check_imports(lane, package_paths, *, automatic=False):
    sys.path[:0] = [str(TOOLS), str(WORKBENCH / "inside")]
    sys.path.extend(package_paths)
    test = unittest.TestCase()
    if automatic and (missing := [package for package in PROCESSOR_PACKAGES if find_spec(package) is None]):
        print("Processor Workbench runtime is missing " + ", ".join(missing))
        raise SystemExit(77)
    installed = [package for package in FIT_PACKAGES if find_spec(package) is not None]
    if automatic and installed:
        sys.meta_path.insert(0, BlockFitPackages())
    else:
        test.assertFalse(installed, f"{lane} must not have {', '.join(installed)} installed")
    imported = []
    for path in sorted(WORKBENCH.rglob("*.py")):
        relative = path.relative_to(TOOLS)
        runtime = "cpu"
        if path.parent.name == "inside":
            if path.stem in BLENDER:
                runtime = "blender"
            elif path.stem in CAD:
                runtime = "cad"
        if runtime != lane:
            continue
        name = ".".join(relative.with_suffix("").parts)
        test.assertEqual(Path(import_module(name).__file__).resolve(), path)
        imported.append(name)
    for package in FIT_PACKAGES:
        test.assertNotIn(package, sys.modules)
    if lane == "cpu":
        from workbench import carved_refine_photo, fitviews
        from workbench_jobs import packages_for

        test.assertIn("workbench.fitviews_surface", imported)
        test.assertNotIn("torch", packages_for({"kind": "finish3d", "mode": "lights"}))
        check_help(test)
        for package, fit in (
            ("torch", lambda: fitviews.fit_surface(SimpleNamespace(backend="llvm"), None, [], None, [], None)),
            ("mitsuba", lambda: fitviews.load_renderer(1, backend="llvm")),
            ("mitsuba", carved_refine_photo.start_renderer),
        ):
            with test.assertRaisesRegex(ValueError, rf"\b{package}\b.*Run ") as missing:
                fit()
            command = str(missing.exception).split("Run ", 1)[1]
            argv = shlex.split(command, posix=sys.platform != "win32")
            test.assertEqual(argv[argv.index("--python") + 1].strip('"'), sys.executable)
            test.assertTrue(any(arg == package or arg.startswith(package + "==") for arg in argv), command)
            if package == "torch":
                test.assertIn("https://download.pytorch.org/whl/cpu", argv)
        with patch.object(fitviews.fitviews_surface, "load_torch", side_effect=ImportError("invalid binary")):
            with test.assertRaisesRegex(ImportError, "invalid binary"):
                fitviews.require_surface("llvm")
    print(f"{lane}: imported {len(imported)} Workbench modules")


class WorkbenchRuntimeTests(unittest.TestCase):
    def run_child(self, command, *, optional=False):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
               **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"), "1")}
        child = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
        if optional and child.returncode == 77:
            self.skipTest(child.stdout.strip())
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        if child.stdout:
            print(child.stdout.strip())

    def test_workbench_imports_with_fit_packages_blocked(self):
        self.run_child([sys.executable, "-B", str(HERE), "import-regression"])

    def test_surface_refuses_missing_torch_before_lease_or_output(self):
        with TemporaryDirectory(dir=os.environ.get("ART_TEST_TMPDIR")) as folder:
            self.run_child([sys.executable, "-B", str(HERE), "preflight-regression", folder])

    def test_all_processor_imports_in_processor_runtime(self):
        sys.path.insert(0, str(TOOLS))
        import printprep_runtime

        python = printprep_runtime.worker_python()
        if python == sys.executable and not os.environ.get("ARTPIPE_PRINT_PYTHON"):
            self.skipTest("full import sweep needs the processor Workbench runtime")
        packages = list(filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep)))
        with patch.dict(os.environ):
            os.environ.pop("PYTHONPATH", None)
            self.run_child([python, "-IB", str(HERE), "cpu-if-installed", *packages], optional=True)

    def test_all_cad_imports_in_cad_runtime(self):
        sys.path.insert(0, str(TOOLS))
        from workbench.closed import cad_python

        python = cad_python()
        if not python.is_file():
            self.skipTest("CAD runtime is not installed")
        self.run_child([str(python), "-IB", str(HERE), "cad"])

    def test_all_blender_imports_in_blender_runtime(self):
        sys.path.insert(0, str(TOOLS))
        from workbench.closed import blender

        try:
            program = blender()
        except ValueError as error:
            self.skipTest(str(error))
        self.run_child([str(program), "--background", "--factory-startup", "--threads", "1", "--python-exit-code", "1",
                        "--python", str(HERE), "--", "blender"])


if __name__ == "__main__":
    if "--" in sys.argv:
        check_imports(sys.argv[-1], [])
    elif len(sys.argv) > 1 and sys.argv[1] in {"cpu", "cad"}:
        check_imports(sys.argv[1], sys.argv[2:])
    elif sys.argv[1:2] == ["cpu-if-installed"]:
        check_imports("cpu", sys.argv[2:], automatic=True)
    elif sys.argv[1:2] == ["import-regression"]:
        check_import_regression()
    elif sys.argv[1:2] == ["preflight-regression"]:
        check_preflight(Path(sys.argv[2]))
    else:
        unittest.main()
