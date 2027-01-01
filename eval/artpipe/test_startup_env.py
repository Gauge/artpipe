"""Check the actual startup boundaries without loading models or starting services."""

import ast
import builtins
from contextlib import redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/artpipe"
sys.path[:0] = [str(TOOLS), str(ROOT)]
import art
import callers
import civitai
import comfy_env
import comfy_launch_windows
import comfy_sandbox
import comfy_server
import comfy_unit
import comfy_window
import layer_pool
import model_fetch
import warm_worker
import workbench_run
import worker_run
from workbench import closed

SWITCHES = ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_UPDATE_CHECK", "ORT_DISABLE_TELEMETRY",
            "ALBUMENTATIONS_NO_TELEMETRY")
CONFLICT = dict.fromkeys(SWITCHES, "0")


class ImportReached(Exception):
    pass


class StartupEnvironment(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, CONFLICT))

    def check_env(self, env):
        for key in SWITCHES:
            self.assertEqual(env.get(key), "1", key)

    def test_launcher_and_child(self):
        # Before the launcher re-enters Python with site packages enabled.
        with patch.object(art, "enter_runtime_view", side_effect=ImportReached), self.assertRaises(ImportReached):
            art.main(["--help"])
        self.check_env(os.environ)
        child = art.build_env(self.home, base_env=dict(CONFLICT, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0"))
        self.check_env(child)
        # Hub CLI's agent registry refresh is independent of its telemetry and update checks.
        self.assertEqual(child["HF_HUB_OFFLINE"], "1")
        self.assertEqual(child["TRANSFORMERS_OFFLINE"], "1")
        self.check_env(art.build_env(self.home, base_env={}))

    def test_bench_before_suite_import(self):
        blocks = ROOT / "eval/artpipe/blocks"
        spec = importlib.util.spec_from_file_location

        def before_suite(name, *args, **kwargs):
            if name == "blocksuite_keypoints":
                self.check_env(os.environ)
                raise ImportReached
            return spec(name, *args, **kwargs)

        with patch.object(sys, "path", list(sys.path)), patch.object(importlib.util, "spec_from_file_location", before_suite):
            launcher = runpy.run_path(str(ROOT / "tools/dev/art_dev.py"))
            self.check_env(launcher["build_env"](self.home, base_env=CONFLICT))
            path = str(blocks / "harness.py")
            with patch.object(sys, "argv", [path, "keypoints", "-j", "1", "--fresh"]), self.assertRaises(ImportReached):
                runpy.run_path(path, run_name="__main__")

    def stop_before_import(self, *names):
        # Intercept even cached packages without importing any model libraries.
        real_import = builtins.__import__

        def before_import(name, *args, **kwargs):
            if name in names:
                self.check_env(os.environ)
                raise ImportReached
            return real_import(name, *args, **kwargs)

        return patch.object(builtins, "__import__", before_import)

    def test_worker_initializers_before_opencv(self):
        for path, fn, args in (("blocks/harness.py", "_single_thread", ()),
                               ("fastdiag/fastdiag_external.py", "_init_worker", (ROOT,))):
            with self.subTest(path=path), patch.object(sys, "path", list(sys.path)), patch.dict(os.environ, CONFLICT):
                module = runpy.run_path(str(ROOT / "eval/artpipe" / path))
                with self.stop_before_import("cv2"), self.assertRaises(ImportReached):
                    module[fn](*args)

    def test_independent_onnx_import(self):
        # A dynamically loaded suite or library may have no Artpipe launcher at all.
        import refpose

        with patch.dict(os.environ, CONFLICT, HF_HUB_OFFLINE="0"):
            with self.stop_before_import("onnxruntime"), self.assertRaises(ImportReached):
                refpose.DWPose(threads=1)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")

    def test_onnx_imports_stay_in_the_shared_loader(self):
        def imports_ort(node):
            if isinstance(node, ast.Import):
                return any(alias.name.split(".")[0] == "onnxruntime" for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                return (node.module or "").split(".")[0] == "onnxruntime"
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                return name in {"import_module", "__import__"} and node.args[0].value == "onnxruntime"
            return False

        paths = [ROOT / "art.py"]
        for folder in ("tools/artpipe", "tools/dev", "eval", "comfyui_nodes"):
            paths.extend((ROOT / folder).rglob("*.py"))
        bypasses = []
        for path in paths:
            if path == TOOLS / "startup_env.py":
                continue
            source = path.read_bytes()
            if b"onnxruntime" in source:
                bypasses.extend(f"{path.relative_to(ROOT)}:{node.lineno}"
                                for node in ast.walk(ast.parse(source, filename=str(path))) if imports_ort(node))
        self.assertEqual(bypasses, [], "Use startup_env.load_onnxruntime() for optional ONNX imports")

    def test_turnangle_face_before_numpy(self):
        for path in (ROOT / "eval/artpipe/refset/turnangle.py", TOOLS / "refset_turnangle.py"):
            with self.subTest(path=path.name), patch.dict(os.environ, CONFLICT), \
                    patch.object(sys, "argv", [str(path), "--face", "sign.png:0"]), \
                    self.stop_before_import("numpy", "PIL", "refpose", "onnxruntime"), self.assertRaises(ImportReached):
                runpy.run_path(str(path), run_name="__main__")

    def test_direct_scripts_before_imports(self):
        # Stop at the first non-stdlib import, including already cached dependencies.
        # The few stdlib-only scripts run --help. Blender's inside/ runs via closed below.
        def before_import(name, *args, **kwargs):
            if name != "startup_env" and name.split(".")[0] not in sys.stdlib_module_names:
                self.check_env(os.environ)
                raise ImportReached
            return builtins.__import__(name, *args, **kwargs)

        scripts = [p for p in (TOOLS / "workbench").glob("*.py") if "__main__" in p.read_text(encoding="utf-8")]
        self.assertIn(TOOLS / "workbench/measure.py", scripts)
        scripts.extend([ROOT / "tools/dev/feed_tagger.py", ROOT / "tools/dev/dev_main.py"])
        scripts.extend(TOOLS / f"{name}.py" for name in (
            "face_find", "part_find", "warm_worker",
            "main", "refset_feet", "refset_poseagree", "refset_rotation", "standard_reviewer", "hand_check",
            "band_build", "dress_weights", "peel", "peel_body", "crown", "six_eye", "six_marks", "six_steps",
            "gap_cluster", "gap_repro", "gap_diag", "gap_embed", "gap_sheets", "gap_report",
            "finer_skin", "bodysuit", "item_card_fit",
        ))
        scripts.extend(ROOT / "eval/artpipe" / f"{name}.py" for name in (
            "blocks/generate/judge", "blocks/partkeys/build", "blocks/textblock/build_cases",
            "fastdiag/fastdiag_bench", "fastdiag/fastdiag_timing", "intake/item_sweep", "intake/knownbad",
            "quality2d/bench", "shipset/shipset", "validation/check_manifest",
            "abstract/maps", "refcheck/knownbad", "refset/build", "refset/defects", "refset/gate",
            "refset/knownbad", "refset/measure", "refset/posekit", "serve_hf_vlm", "abstract/parts",
            "char3d/view_segment", "intake/briefcheck", "style_encoders", "unusual_checks_r10",
            "reviewer_checks_r8", "reviewer_crops_r7", "reviewer_specialists_r12", "reviewer_tools_r7",
            "reviewer_unaligned_r8", "reviewer_noref_r12", "reviewer_ocr_r12", "reviewer_florence_r8",
            "blocks/lightkeys/bench", "blocks/lightkeys/blocks", "blocks/lightkeys/build_cases", "blocks/lightkeys/compare",
            "blocks/layers/build_artist", "blocks/layers/build_cases", "blocks/layers/build_real",
            "blocks/layers/build_soft", "blocks/layers/build_subjects",
        ))
        for path in scripts:
            with self.subTest(path=path.relative_to(ROOT)), patch.dict(os.environ, CONFLICT, ARTPIPE_CLI_LAUNCHED="1"), \
                    patch.object(sys, "path", list(sys.path)), patch.object(sys, "argv", [str(path), "--help"]), \
                    redirect_stdout(io.StringIO()):
                namespace = {"__name__": "__main__", "__file__": str(path), "__package__": None,
                             "__builtins__": dict(vars(builtins), __import__=before_import)}
                try:
                    exec(compile(path.read_bytes(), str(path), "exec"), namespace)
                except ImportReached:
                    pass
                except SystemExit as exc:
                    self.assertEqual(exc.code, 0)
                self.check_env(os.environ)

    def test_layer_pool_before_first_request(self):
        with patch.object(sys, "stdin"), patch.object(sys, "stdout"), patch.object(sys, "path", list(sys.path)), \
                patch.object(layer_pool, "_recv", side_effect=EOFError):
            layer_pool._worker_main()
        self.check_env(os.environ)

    def test_windows_wrapper_before_server(self):
        with patch.object(sys, "argv", ["launch", "runtime", "server.py"]), patch.object(sys, "path", list(sys.path)), \
                patch.object(os, "add_dll_directory", create=True), patch.object(runpy, "run_path", side_effect=ImportReached), \
                self.assertRaises(ImportReached):
            comfy_launch_windows.main()
        self.check_env(os.environ)

    def test_worker_environments(self):
        self.enterContext(patch.object(callers, "process", return_value={"pid": 1}))
        self.enterContext(patch.object(callers, "chain", return_value=[]))
        self.enterContext(patch("lease_ram.trim_host_ram"))
        with patch.object(worker_run, "_nice_zero_prefix", return_value=None), \
                patch.object(subprocess, "run", side_effect=ImportReached) as run, self.assertRaises(ImportReached):
            worker_run.run(["python"], {}, "fixture")
        self.check_env(run.call_args.kwargs["env"])
        with patch.object(warm_worker, "usable", return_value=True), patch.object(warm_worker, "_connect", return_value=None), \
                patch.object(warm_worker, "_own_scope", return_value=None), patch.object(warm_worker, "address"), \
                patch.object(warm_worker, "_start", side_effect=ImportReached) as start, self.assertRaises(ImportReached):
            warm_worker.ask("cutout", {}, CONFLICT, "fixture")
        self.check_env(start.call_args.args[1])
        self.check_env(callers.detached(CONFLICT))
        with patch.object(subprocess, "Popen") as spawn:
            layer_pool._Worker(str(TOOLS))
        self.check_env(spawn.call_args.kwargs["env"])

    def test_isolated_inspectors(self):
        source = self.home / "model.safetensors"
        source.touch()
        for inspect in (model_fetch.inspect_safetensors_isolated, civitai.inspect_safetensors_header):
            with self.subTest(inspect=inspect), patch.object(subprocess, "run", side_effect=ImportReached) as run:
                with self.assertRaises(ImportReached):
                    inspect(source)
                env = run.call_args.kwargs["env"]
                self.check_env(env)
                self.assertNotIn("PATH", env)

    def test_managed_start_sandbox_and_units(self):
        scratch = self.home / "scratch"
        self.check_env(comfy_env.environment(self.home))
        with patch.object(comfy_server, "_service_paths", return_value=(TOOLS, scratch)):
            self.check_env(comfy_server._service_env())
        with patch.object(comfy_sandbox.comfy_launch, "start_flags", return_value=[]), \
                patch.object(subprocess, "Popen", side_effect=ImportReached) as spawn, self.assertRaises(ImportReached):
            comfy_sandbox.start_child(["python", "-B", "-s", "main.py"], self.home, {}, None, None)
        self.check_env(spawn.call_args.kwargs["env"])
        with patch.object(comfy_unit, "_loaded", return_value=False), patch.object(subprocess, "run") as run:
            run.return_value.returncode = 0
            comfy_unit.launch(self.home, TOOLS, scratch, 8188, "default", 60, [])
        window = comfy_window.Window(self.home, [])
        server = dict(port=8190, profile="default", idle_timeout=60, device=None)
        env = window._env(server)
        self.check_env(env)
        with patch.object(comfy_window, "_service", return_value=True):
            other, _ = window._command(server, env)
        for words in (run.call_args.args[0], other):
            for key in SWITCHES:
                self.assertIn(f"--setenv={key}=1", words)

    def test_workbench_worker(self):
        with patch.object(workbench_run.registry, "inputs", return_value=[]), patch.object(workbench_run.jobs, "rule") as rule, \
                patch.object(workbench_run.jobs, "worker_python", return_value=sys.executable), \
                patch.object(workbench_run, "argv_for", return_value=[]), \
                patch.object(subprocess, "run", side_effect=ImportReached) as run, self.assertRaises(ImportReached):
            rule.return_value.script = "measure"
            workbench_run.run({}, self.home, None, None)
        self.check_env(run.call_args.kwargs["env"])

    def test_closed_workbench_linux_and_windows(self):
        args = ("blender", "render.py", self.home, None, 10, 1024, 1, 100)
        with patch.object(closed, "blender", return_value=self.home / "blender"):
            command = closed.command(*args)
            self.assertIn("--clearenv", command)
            self.check_env({command[i+1]: command[i+2] for i, word in enumerate(command) if word == "--setenv"})
            with patch.object(closed, "windows_process") as spawn, closed.windows_child(*args, None):
                self.check_env(spawn.call_args.args[2])
