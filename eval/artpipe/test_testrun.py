"""Regression tests for discovery, impact selection, scheduling and timing history."""
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import testrun


class TestRunner(unittest.TestCase):
    def test_a_run_without_3d_keeps_real_failures_apart_from_the_listed_ones(self):
        listed = {"a.T.test_mesh", "a.T.test_flat", "b.Whole", "a.T.test_skipped"}
        failures = [("test_mesh (a.T.test_mesh) (goal='x')", "held"), ("setUpClass (b.Whole)", "held"),
                    ("test_new (a.T.test_new)", "broken"), ("a.py", "does not import")]
        timings = [dict(test="a.T.test_mesh", passed=False), dict(test="a.T.test_flat", passed=True),
                   dict(test="a.T.test_skipped", passed=False), dict(test="a.T.test_other", passed=True)]
        real, needs_3d = testrun.sort_held(failures, timings, listed)
        self.assertEqual(needs_3d, ["a.T.test_mesh", "b.Whole"])
        self.assertEqual([name for name, _ in real], ["test_new (a.T.test_new)", "a.py", "a.T.test_flat"])
        self.assertIn("take it off", real[-1][1])

    def test_the_list_of_tests_that_need_3d_names_real_tests(self):
        for line in (ROOT / testrun.HELD_TESTS).read_text(encoding="utf-8").splitlines():
            if not line.startswith("#"):
                parts = line.split(".")
                at = next(i for i, part in enumerate(parts) if part[0].isupper())      # the class ends the path of the file
                source = (ROOT / ("/".join(parts[:at]) + ".py")).read_text(encoding="utf-8")
                for name in parts[at:]:
                    self.assertRegex(source, rf"(?:class|def) {name}\(", line)

    def test_tool_gates(self):
        self.assertFalse(testrun.gate_errors({Path("test_interpolate.py"): 'os.getenv("ARTPIPE_TEST_RIFE")'}))
        gates = {Path("test_example.py"): 'os.getenv("ARTPIPE_GODOT")\nos.environ["ARTPIPE_BLENDER"]'}
        gates[Path("test_tools.py")] = ('os.environ.get("ARTPIPE_XVFB")\nos.environ["ARTPIPE_PYTHON"]'
                                        '\nos.environ.get("ARTPIPE_TEST_ENGINES")')
        gates[Path("test_live.py")] = 'os.environ.get("ARTPIPE_TEST_COMFY_PORT")'
        gates[Path("test_workbench.py")] = ('os.getenv("ARTPIPE_TEST_CROSSING_PYTHON")'
                                           '\nos.getenv("ARTPIPE_WINDOWS_WORKBENCH_SMOKE")')
        gates[Path("test_printprep_runtime.py")] = 'os.environ.get("ARTPIPE_TEST_PRINTPREP_CACHE")'
        gates[Path("test_configuration.py")] = ('os.environ["ARTPIPE_PROJECT"] = "demo"'
                                               '\nos.environ.get("ARTPIPE_GPU_DEVICE")')
        self.assertFalse(testrun.gate_errors(gates))
        gates[Path("test_other.py")] = 'os.environ.get("ARTPIPE_OTHER")'
        error, = testrun.gate_errors(gates)
        self.assertIn("ARTPIPE_OTHER", error[1])

    def test_tool_environment(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            root = Path(tmp)
            tool = root / ("Godot_v4.6-stable_win64.exe" if os.name == "nt" else "Godot_v4.6-stable_linux.x86_64")
            tool.touch()
            tool.chmod(0o700)
            env = {"PATH": "", "ARTPIPE_XVFB": sys.executable, "ARTPIPE_TEST_ENGINES": "1",
                   "ARTPIPE_TEST_CROSSING_PYTHON": sys.executable}
            with (mock.patch.dict(os.environ, env, clear=True),
                  mock.patch.object(testrun, "runtime_path", return_value=root),
                  mock.patch.object(testrun.capacity, "blender_command", return_value=[sys.executable]) as blender):
                tools = testrun.detect_tools(root)
            blender.assert_called_once()
            self.assertEqual(tools["ARTPIPE_GODOT"], str(tool))
            self.assertEqual(tools["ARTPIPE_BLENDER"], sys.executable)
            self.assertEqual(tools["ARTPIPE_XVFB"], sys.executable)
            self.assertEqual(tools["ARTPIPE_PYTHON"], sys.executable)
            self.assertEqual(tools["ARTPIPE_TEST_CROSSING_PYTHON"], sys.executable)

    def test_plugin_run_without_blender_skips_detection(self):
        with (mock.patch.dict(os.environ, ARTPIPE_TEST_ENGINES=""),
              mock.patch.object(testrun.capacity, "blender_command") as probe):
            tools = testrun.detect_tools(ROOT, need_blender=False)
            self.assertEqual(tools["ARTPIPE_PYTHON"], sys.executable)
            self.assertNotIn("ARTPIPE_BLENDER", tools)
            probe.assert_not_called()

    def test_runner_uses_managed_blender_when_the_override_is_unset(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            portable = Path(tmp) / ("blender.exe" if os.name == "nt" else "blender")
            portable.write_bytes(b"fixture")
            portable.chmod(0o700)
            with (mock.patch.dict(os.environ, {"ARTPIPE_BLENDER": ""}, clear=True),
                  mock.patch.object(testrun, "runtime_path", return_value=portable) as locate,
                  mock.patch.object(testrun.capacity, "blender_command") as fallback):
                self.assertEqual(testrun.detect_tools(Path(tmp))["ARTPIPE_BLENDER"], str(portable))
            locate.assert_called_once_with(f"packages/blender/{portable.name}")
            fallback.assert_not_called()

    def test_plugin_preflight_checks_its_recipes_and_declared_models(self):
        import main

        plugins = {"ink": {"example": {}, "models": []}, "paint": {"example": {}, "models": ["oil"]}}
        with (tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp,
              mock.patch.object(main.registry, "PLUGINS", plugins),
              mock.patch.object(main.registry, "audit") as audit,
              mock.patch.object(main, "locks", side_effect=ValueError("missing pin")) as locks,
              mock.patch.object(main, "validate"), mock.patch.object(main, "examples") as files):
            ink = Path(tmp) / "ink.json"
            ink.write_text('{"goal":"ink"}')
            files.return_value = [ink, Path(tmp) / "paint.json"]
            report = main.check(core=True, plugin_kinds={"ink"})
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["jobs"], 1)
            self.assertEqual(audit.call_args.args[0], plugins["ink"])
            locks.assert_not_called()
            failures = main.check(core=True, plugin_kinds={"paint"})["errors"]
            self.assertIn("model_registry", failures)
            self.assertTrue(any(name.endswith("paint.json") for name in failures))

    def test_engine_policy_ignores_configured_editors_without_opt_in(self):
        with (mock.patch.object(testrun, "detect_engines") as engines,
              mock.patch.object(testrun, "runtime_path", return_value=ROOT / "absent-blender"),
              mock.patch.object(testrun.capacity, "blender_command", return_value=[sys.executable])):
            for opt in (None, "", "0", "false", "yes"):
                for configured in (False, True):
                    env = {"ARTPIPE_TEST_ENGINES": opt} if opt is not None else {}
                    if configured:
                        env.update(ARTPIPE_GODOT=sys.executable, ARTPIPE_XVFB=sys.executable)
                    with (self.subTest(opt=opt, configured=configured),
                          mock.patch.dict(os.environ, env, clear=True)):
                        tools = testrun.detect_tools(ROOT)
                        self.assertEqual(tools["ARTPIPE_BLENDER"], sys.executable)
                        self.assertNotIn("ARTPIPE_GODOT", tools)
                        self.assertNotIn("ARTPIPE_XVFB", tools)
                        engines.assert_not_called()

    def test_live_comfy_requires_a_separate_port(self):
        key = "ARTPIPE_TEST_COMFY_PORT"
        with (mock.patch.dict(os.environ, {"PATH": ""}, clear=True),
              mock.patch.object(testrun.capacity, "blender_command", return_value=[])):
            self.assertNotIn(key, testrun.detect_tools(ROOT))
            for port in ("0", "8188", "08188", "65536", "localhost"):
                with self.subTest(port=port), self.assertRaisesRegex(ValueError, key):
                    os.environ[key] = port
                    testrun.detect_tools(ROOT)
            for port in ("8190", "49156"):
                os.environ[key] = port
                self.assertEqual(testrun.detect_tools(ROOT)[key], port)

    def test_selection(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            root = Path(temp)
            tools = root / "tools/artpipe"
            tools.mkdir(parents=True)
            (tools / "engine.py").write_text("from lib import fn")
            tests = {Path("eval/one/test_render.py"): "import engine",
                     Path("eval/two/test_render.py"): "import other",
                     Path("eval/test_steer.py"): "",
                     Path("eval/test_cli.py"): "import model_profiles"}
            for path, src in tests.items():
                (root / path.parent).mkdir(exist_ok=True, parents=True)
                (root / path).write_text(src)
            self.assertEqual(testrun.discover(root), sorted(tests))

            def select(name):
                return testrun.affected({Path(name)}, tests, root)

            self.assertEqual(select("tools/artpipe/lib.py"), [Path("eval/one/test_render.py")])
            self.assertEqual(select("eval/two/test_render.py"), [Path("eval/two/test_render.py")])
            self.assertEqual(select("docs/dev/process/TESTING.md"), [])
            self.assertEqual(select("workflows/artpipe/render.json"), sorted(tests.keys() - {Path("eval/test_cli.py")}))
            self.assertIn(Path("eval/test_cli.py"), select("workflows/artpipe/models/custom.json"))
            self.assertEqual(select("new.config"), sorted(tests))
            tests[Path("eval/test_variants.py")] = "import corpus"
            self.assertEqual(select("eval/artpipe/corpus/mesh.json"), [Path("eval/test_variants.py")])
            tests[Path("eval/artpipe/test_quality2d.py")] = "import bench"
            self.assertEqual(select("eval/artpipe/quality2d/briefs.json"), [Path("eval/artpipe/test_quality2d.py")])
            tests[Path("eval/artpipe/test_localfix.py")] = "localfix_metrics"
            self.assertEqual(select("eval/artpipe/localfix/metrics.py"), [Path("eval/artpipe/test_localfix.py")])
            tests[Path("eval/test_rig.py")] = "from test_retarget import RetargetChecks"
            tests[Path("eval/test_retarget.py")] = "import motions"
            for name in ("retarget_scene", "motions"):
                with self.subTest(name=name):
                    self.assertEqual(select(f"tools/artpipe/{name}.py"),
                                     [Path("eval/test_retarget.py"), Path("eval/test_rig.py")])

    def test_capability_paths_do_not_confuse_identically_named_entry_points(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            root = Path(tmp)
            architecture = Path("eval/artpipe/test_architecture.py")
            ink_tests = Path("eval/artpipe/test_capability_ink.py")
            tests = {architecture: "", ink_tests: "",
                     Path("eval/test_voice.py"): "", Path("eval/test_consumer.py"): 'kind = "ink"'}
            for kind in ("ink", "voice"):
                folder = Path("tools/artpipe/capabilities") / kind
                (root / folder).mkdir(parents=True)
                (root / folder / "run.py").write_text(f"import {kind}_impl")
                tests[folder / "test_api.py"] = ""
            for path, source in tests.items():
                (root / path.parent).mkdir(parents=True, exist_ok=True)
                (root / path).write_text(source)
            self.assertEqual(testrun.discover(root), sorted(tests))
            ink = Path("tools/artpipe/capabilities/ink")
            for file in ("run.py", "plan.py", "manifest.json", "README.md"):
                with self.subTest(file=file):
                    picked = testrun.affected({ink / file}, tests, root)
                    self.assertEqual(picked, sorted([architecture, ink_tests, ink / "test_api.py"]))
            picked = testrun.affected({Path("tools/artpipe/ink_impl.py")}, tests, root)
            self.assertIn(ink_tests, picked)
            self.assertIn(ink / "test_api.py", picked)
            self.assertNotIn(ink.parent / "voice/test_api.py", picked)
            self.assertNotIn(Path("eval/test_voice.py"), picked)

    def test_plugin_only_skips_shared_graph_and_explains_each_module(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as tmp:
            root = Path(tmp)
            folder = Path("tools/artpipe/capabilities/ink")
            (root / folder).mkdir(parents=True)
            extra = Path("eval/artpipe/test_brush.py")
            (root / folder / "manifest.json").write_text(json.dumps({"tests": [str(extra)]}))
            recipe = Path("workflows/artpipe/ink.json")
            direct = Path("eval/artpipe/test_capability_ink.py")
            nested = folder / "test_api.py"
            shared = Path("eval/artpipe/test_architecture.py")
            unrelated = Path("eval/artpipe/test_render.py")
            tests = {direct: "", shared: "", nested: "", extra: "", unrelated: 'import main\nkind = "ink"'}
            changed = {folder / "run.py", folder / "README.md", recipe, direct, nested}
            for files in (changed, {recipe}, {direct}, {nested}):
                with self.subTest(files=files):
                    why = {}
                    read = mock.Mock(side_effect=AssertionError("unexpected full import scan"))
                    scope = set()
                    picked = testrun.affected(files, list(tests), root, reasons=why, read=read, scope=scope)
                    self.assertEqual(scope, {"ink"})
                    self.assertEqual(set(picked), {shared, direct, nested, extra})
                    self.assertEqual(set(why), set(picked))
                    self.assertIn("discovery", why[shared])
                    self.assertIn("ink", why[direct])
            why = {}
            picked = testrun.affected(changed | {Path("tools/artpipe/main.py")}, tests, root, reasons=why)
            self.assertIn(unrelated, picked)
            self.assertEqual(set(why), set(picked))

    def test_changed_files_uses_merge_base_and_includes_untracked(self):
        # Comparing with the tip would also select work unique to main.
        with mock.patch.object(testrun.subprocess, "run", side_effect=[
                mock.Mock(returncode=0, stdout=b"my/test.py\0"),
                mock.Mock(returncode=0, stdout=b"my/untracked file.py\0")]) as git:
            self.assertEqual(testrun.changed_files("main"),
                             {Path("my/test.py"), Path("my/untracked file.py")})
        diff, untracked = [call.args[0] for call in git.call_args_list]
        self.assertIn("--merge-base", diff)
        self.assertEqual(diff[-2:], ["main", "--"])
        self.assertIn("--exclude-standard", untracked)

    def test_coverage_origin_preserves_diagnostic_without_scanning_imports(self):
        original = mock.Mock()
        collector = mock.Mock(short_stack=original)
        trace = mock.Mock()
        origins = []
        trace.start.side_effect = lambda: origins.append(collector.short_stack())
        with mock.patch.dict(sys.modules, {"coverage": mock.Mock(collector=collector)}):
            testrun.start_trace(trace)
        self.assertIn("test_coverage_origin", origins[0])
        self.assertIs(collector.short_stack, original)
        original.assert_not_called()
        trace.start.assert_called_once_with()

    def test_early_setup_loads_full_suite_once_and_keeps_utf8(self):
        with mock.patch.dict(os.environ, LANGUAGE="original"), mock.patch.object(sys, "platform", "linux"), \
                mock.patch.object(testrun, "_startup", None), mock.patch.object(testrun, "collect") as collect:
            encoding = sys.getfilesystemencoding()
            for flags in (["--report"], ["-j", "1"], ["--help"]):
                testrun.start_setup(flags)
                self.assertIsNone(testrun._startup)
            collect.assert_not_called()
            for flags, ref in ((["--details"], None), (["--changed"], "main"),
                               (["--details", "--changed", "HEAD"], "HEAD")):
                testrun.start_setup(flags)
                pool, loading = testrun._startup
                with pool:
                    loading.result()
                collect.assert_called_once_with(ref, True)
                collect.reset_mock()
            self.assertEqual(os.environ["LANGUAGE"], "C")
            self.assertEqual(sys.getfilesystemencoding(), encoding)
            with mock.patch.object(os, "get_terminal_size", side_effect=AssertionError("unexpected ioctl")):
                self.assertEqual(testrun.shutil.get_terminal_size(), (80, 24))

    def test_pressure_is_optional(self):
        for text, expected in [("some avg60=7\nfull avg10=1 avg60=5.25", 5.25),
                               ("some avg60=18", None), ("full avg60=invalid", None)]:
            with mock.patch.object(Path, "read_text", return_value=text):
                self.assertEqual(testrun.io_pressure(), expected)
        with mock.patch.object(Path, "read_text", side_effect=OSError):
            self.assertIsNone(testrun.io_pressure())

    def test_shared_imports_follow_selection(self):
        with mock.patch.object(testrun.importlib, "import_module") as load:
            tests = {Path("one"): "import litsprite"}
            self.assertEqual(testrun.preload(tests), {})
            load.assert_not_called()
            tests[Path("two")] = "import litsprite"
            self.assertIn("cv2", testrun.preload(tests))
            load.assert_called_once_with("cv2")
            load.return_value.setNumThreads.assert_called_once_with(1)
            load.reset_mock()
            images = {Path("one"): "from PIL import Image", Path("two"): "from PIL import Image, ImageDraw"}
            self.assertIn("PIL.Image", testrun.preload(images))
            load.assert_called_once_with("PIL.Image")

    def test_cap_and_parallelism(self):
        tests = {Path("a"): "from blender_session import BlenderSession",
                 Path("b"): "capacity.blender_command()",
                 Path("c"): 'self.assertEqual(resources, ["blender"])',
                 Path("d"): 'subprocess.run(["blender"])'}
        pool = mock.Mock()
        calls = []

        def submit(fn, name, cover):
            calls.append(name)
            future = Future()
            future.set_result({"module": name.as_posix()})
            return future

        pool.submit.side_effect = submit
        self.assertCountEqual((Path(row["module"]) for row in testrun.schedule(pool, tests, 2, 1, False)), tests)
        self.assertEqual(calls, [Path("a"), Path("c"), Path("b"), Path("d")])

    def test_fixture_store_keeps_its_lock_until_the_merge_is_published(self):
        from render_lock import file_lock

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.zip"
            testrun.save_fixtures(path, {"first": b"first"})
            original = os.replace

            def replace(temporary, target):
                with self.assertRaises(BlockingIOError):
                    with file_lock(path.with_name(path.name + ".lock"), blocking=False, track=False):
                        pass
                original(temporary, target)

            with mock.patch.object(testrun.os, "replace", side_effect=replace):
                testrun.save_fixtures(path, {"second": b"second"})
            self.assertEqual(testrun.read_fixtures(path), {"first": b"first", "second": b"second"})

    def test_schedule_honors_two_blender_slots_when_memory_fits(self):
        tests = {Path("blend-a"): "import blender_session", Path("blend-b"): "import blender_session",
                 Path("large"): ""}
        pool = mock.Mock()

        def submit(fn, path, cover):
            future = Future()
            future.set_result({"module": path.as_posix()})
            return future

        pool.submit.side_effect = submit
        with mock.patch.object(testrun.host_info, "_physical_ram_mib", return_value=8192):
            run = testrun.schedule(pool, tests, 3, 2, False, reserve=2048, peaks={"large": 1536})
            first = next(run)
            self.assertIn(first["module"], ["blend-a", "blend-b"])
            self.assertEqual(pool.submit.call_count, 2)
            self.assertCountEqual([Path(row["module"]) for row in (first, *run)], tests)

    def test_memory_headroom_respects_the_machine_floor(self):
        with (mock.patch.object(testrun.host_info, "_physical_ram_mib", return_value=16 * 1024),
              mock.patch.object(testrun.lease_ram, "queue_policy", return_value={})):
            self.assertEqual(testrun.memory_headroom(), 2048)
        with mock.patch.object(testrun.lease_ram, "queue_policy", return_value={"ram_headroom_mib": 15360}):
            self.assertEqual(testrun.memory_headroom(4096), 15360)
            self.assertEqual(testrun.memory_headroom(16000), 16000)

    def test_schedule_rechecks_memory_before_dispatching_the_next_module(self):
        tests = {Path("large"): "", Path("small"): "", Path("another"): ""}
        calls = []

        def submit(fn, path, cover):
            calls.append(path)
            future = Future()
            future.set_result({"module": path.as_posix()})
            return future

        pool = mock.Mock()
        pool.submit.side_effect = submit
        # 16 GiB installed, only 3 GiB available above what the rest of the machine uses.
        # The first large job fits by itself, then another program uses the free space.
        with mock.patch.object(testrun.host_info, "_physical_ram_mib", side_effect=(3072, 2559)):
            run = testrun.schedule(pool, tests, 4, 1, False, reserve=2048, peaks={"large": 1024})
            self.assertEqual(next(run)["module"], "large")
            with self.assertRaises(StopIteration) as stopped:
                next(run)
        self.assertEqual(calls, [Path("large")])
        missing, stalled = stopped.exception.value
        self.assertFalse(stalled)
        reason = "2559 MiB available, need 512 MiB for a module plus 2048 MiB kept free"
        self.assertEqual(missing, {Path("another"): reason, Path("small"): reason})

    def test_full_schedule_waits_for_a_temporary_memory_shortage(self):
        module = Path("queued")
        pool = mock.Mock()
        future = Future()
        future.set_result({"module": module.as_posix()})
        pool.submit.return_value = future
        with (mock.patch.object(testrun.host_info, "_physical_ram_mib", side_effect=[2000, 16384, 3000]),
              mock.patch.object(testrun.time, "sleep") as sleep):
            self.assertEqual(list(testrun.schedule(pool, {module: ""}, 1, 0, False,
                                                   reserve=2048, wait_for_ram=True)), [{"module": "queued"}])
        sleep.assert_called_once_with(.25)
        pool.submit.assert_called_once()

    def test_full_schedule_sends_large_jobs_to_the_separate_pool(self):
        def submit(run, path, cover):
            future = Future()
            future.set_result({"module": path.as_posix()})
            return future

        small = mock.Mock()
        large = mock.Mock()
        small.submit.side_effect = large.submit.side_effect = submit
        tests = dict.fromkeys(map(Path, ("render", "helper")), "")
        rows = testrun.schedule(small, tests, 2, 1, False, peaks={"render": 1536}, large_pool=large)
        self.assertCountEqual((Path(row["module"]) for row in rows), tests)
        small.submit.assert_called_once_with(testrun.run_module, Path("helper"), False)
        large.submit.assert_called_once_with(testrun.run_module, Path("render"), False)

    def test_worker_exit_preserves_finished_results_and_names_unfinished_modules(self):
        finished = Future()
        finished.set_result({"module": "finished"})
        lost = Future()
        lost.set_exception(BrokenProcessPool())
        pool = mock.Mock()
        pool.submit.side_effect = [finished, lost]
        tests = dict.fromkeys(map(Path, ("finished", "lost", "never_started")), "")
        iterator = testrun.schedule(pool, tests, 1, 0, False)
        self.assertEqual(next(iterator)["module"], "finished")
        with self.assertRaises(StopIteration) as stopped:
            next(iterator)
        self.assertEqual(stopped.exception.value, ({Path("lost"): "BrokenProcessPool: ",
                                                   Path("never_started"): "A test worker exited unexpectedly"}, False))

    def test_dispatch_never_loses_a_path_when_the_executor_reuses_a_future(self):
        future = Future()
        future.set_result({"module": "eval/a/test_names.py"})
        pool = mock.Mock()
        pool.submit.return_value = future
        a, b = map(Path, ("eval/a/test_names.py", "eval/b/test_names.py"))
        run = testrun.schedule(pool, {a: "", b: ""}, 2, 0, False)
        self.assertEqual(next(run)["module"], a.as_posix())
        with self.assertRaises(StopIteration) as stopped:
            next(run)
        self.assertEqual(stopped.exception.value, ({b: f"Executor reused the Future for {a.as_posix()}"}, False))

    def test_submit_error_and_cancelled_result_are_named(self):
        path = Path("eval/test_transport.py")
        future = Future()
        future.cancel()
        for outcome, message in ((OSError("cannot spawn"), "Could not submit module: OSError: cannot spawn"),
                                 (future, "Test work was cancelled")):
            with self.subTest(message=message):
                pool = mock.Mock()
                pool.submit.side_effect = [outcome]
                run = testrun.schedule(pool, {path: ""}, 1, 0, False)
                with self.assertRaises(StopIteration) as stopped:
                    next(run)
                self.assertEqual(stopped.exception.value, ({path: message}, False))

    def test_accounting_names_missing_duplicate_and_unexpected_module_paths(self):
        a, b = map(Path, ("eval/a/test_names.py", "eval/b/test_names.py"))
        results = [{"module": a.as_posix()}, {"module": a.as_posix()}, {"module": "eval/c/test_names.py"}]
        rows, missing, errors = testrun.account_modules({a: "", b: ""}, results, {})
        self.assertEqual(rows, [])
        self.assertEqual(missing, [a.as_posix(), b.as_posix()])
        self.assertIn("2 results", dict(errors)[a.as_posix()])
        self.assertIn("no result", dict(errors)[b.as_posix()])
        self.assertIn("Unexpected", dict(errors)["eval/c/test_names.py"])

    def test_deadlines_name_stalled_worker_and_memory_wait(self):
        from concurrent import futures

        for waits_for_ram in (False, True):
            with self.subTest(waits_for_ram=waits_for_ram):
                time = 0

                def advance(delay):
                    nonlocal time
                    self.assertGreater(delay, 0)
                    time += delay

                def wait(_pending, *, timeout, return_when):
                    advance(timeout)

                def ram(available=False):
                    return 0 if available and waits_for_ram else 16384

                path = Path("eval/test_waits.py")
                pool = mock.Mock()
                pool.submit.return_value = Future()
                with (mock.patch.object(testrun.time, "monotonic", side_effect=lambda: time),
                      mock.patch.object(testrun.time, "sleep", side_effect=advance),
                      mock.patch.object(futures, "wait", side_effect=wait),
                      mock.patch.object(testrun.host_info, "_physical_ram_mib", side_effect=ram),
                      mock.patch.multiple(testrun, MODULE_WAIT_S=2, MEMORY_WAIT_S=2)):
                    run = testrun.schedule(pool, {path: ""}, 1, 0, False, reserve=1, wait_for_ram=True)
                    with self.assertRaises(StopIteration) as stopped:
                        next(run)
                errors, stalled = stopped.exception.value
                self.assertEqual(time, 2)
                self.assertIs(stalled, not waits_for_ram)
                self.assertIn("deadline expired" if waits_for_ram else "did not return", errors[path])

    def test_measured_costs_update_duration_and_keep_the_tree_reservation(self):
        history = Path("history")
        initial = {"eval/test_small.py": [1.0, 256], "eval/test_render.py": [12.0, 1408]}
        measured = {"by_module": [
            {"module": "eval/test_render.py", "wall_s": 8.5, "process_peak_mib": 400.4, "memory_peak_scope": "worker"},
            {"module": "eval/test_small.py", "wall_s": .25, "process_peak_mib": 272.5, "memory_peak_scope": "module"},
        ]}
        with (mock.patch.object(testrun.Path, "read_text", return_value=json.dumps(initial)),
              mock.patch.object(testrun, "recent", return_value=[measured]) as rows):
            times, peaks = testrun.measured_costs(history)
        rows.assert_called_once_with(history)
        self.assertEqual(times, {"eval/test_small.py": .25, "eval/test_render.py": 8.5})
        self.assertEqual(peaks, {"eval/test_small.py": 273, "eval/test_render.py": 1408})

    def test_full_output_puts_failures_before_the_compact_summary(self):
        summary = dict(failures=[("first", "cause"), ("second", "another cause")],
                       passed=5, executed=7, skipped=2, modules=3, wall_s=19.5)
        lines = list(testrun.full_lines(summary))
        self.assertEqual(lines[:2], ["FAIL first\ncause", "FAIL second\nanother cause"])
        self.assertEqual(lines[2], "5/7 executed tests passed, 2 skipped in 3 modules, 19.5s")

    def test_limits_allow_two_cpu_blenders_only_with_headroom(self):
        with (mock.patch.object(testrun.capacity, "available_cpus", return_value=32),
              mock.patch.dict(os.environ, ARTPIPE_THREADS="")):
            self.assertEqual(testrun.limits(30, 5, None, None), (8, 2))
            self.assertEqual(testrun.limits(30, 10, None, None), (8, 2))
            for load, threads in ((0, 8), (5, 8), (10.1, 7), (12, 7), (14, 6), (16, 5), (17, 4), (18, 4)):
                with self.subTest(load=load):
                    workers, slots = testrun.limits(30, load, None, None)
                    self.assertEqual((workers, slots), (8, 2))
                    self.assertEqual(testrun.bake_threads(workers, 32 - math.ceil(load)), threads)
                    self.assertLessEqual(threads * slots + workers - slots, 32 - load)
            self.assertEqual(testrun.limits(30, 18.1, None, None), (8, 1))
            self.assertEqual(testrun.limits(30, 35, None, None), (1, 1))
            self.assertEqual(testrun.limits(30, 35, 4, 3), (4, 3))
            self.assertEqual(testrun.limits(1, 0, 4, 3), (1, 1))
            with mock.patch.dict(os.environ, ARTPIPE_THREADS="16"):
                self.assertEqual(testrun.limits(30, 0, None, None), (8, 1))

    def test_full_and_changed_history(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            path = Path(temp) / "history.jsonl"
            self.assertEqual(testrun.report(path)["full"], [])
            rows = [dict(changed=ref, coverage={"percent": pct, "lines": {"a.py": [pct, 100]}},
                         at="today", checkout="tree", wall_s=3, load=4, tests=5, budget_s=300,
                         ok=True, slowest=[pct], io_full_pct=12, setup_s=1, pool_load=2)
                    for ref, pct in [(None, 70), (None, 74), ("main", 10)]]
            path.write_text("\n".join(map(json.dumps, rows)) + "\n{")
            report = testrun.report(path)
            self.assertEqual((len(report["full"]), len(report["changed"])), (2, 1))
            self.assertEqual(report["slowest"], [74])
            self.assertEqual(report["change_pp"], 4)
            self.assertEqual(report["full"][-1]["io_full_pct"], 12)
            self.assertEqual(report["full"][-1]["setup_s"], 1)
            self.assertEqual(report["full"][-1]["pool_load"], 2)
            self.assertEqual(report["changed_lines"], {"a.py": [[70, 100], [74, 100]]})

    def test_failures_are_reported(self):
        with mock.patch.object(testrun, "import_test_module", side_effect=ImportError("missing")):
            result = testrun.run_module(Path("missing.py"), False)
        self.assertIn("ImportError: missing", result["failures"][0][1])

    def test_importing_an_optional_module_reports_its_skip_reason(self):
        with mock.patch.object(testrun, "import_test_module", side_effect=unittest.SkipTest("needs a fixture")):
            result = testrun.run_module(Path("eval/test_optional.py"), False)
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["skipped_tests"], {"eval.test_optional": "needs a fixture"})

    def test_runtime_discards_a_bare_helper_from_a_private_test_directory(self):
        helper = type(sys)("score")
        helper.__file__ = str(ROOT / "tools/dev/buildtrial/score.py")
        test_module = type(sys)("eval.test_search")
        with (mock.patch.dict(sys.modules, {"score": helper}),
              mock.patch.object(testrun, "import_test_module", return_value=test_module)):
            result = testrun.run_module(Path("eval/test_search.py"), False)
            self.assertEqual(result["failures"], [])
            self.assertIsNone(sys.modules.get("score"))

    def test_dotted_folder_and_nested_folder_run_distinct_test_files(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            root = Path(temp)
            paths = {Path("eval/accounting.t45/test_names.py"): "dotted",
                     Path("eval/accounting/t45/test_names.py"): "nested"}
            for path, case in paths.items():
                (root / path).parent.mkdir(parents=True)
                (root / path).write_text(f"import unittest\nclass T(unittest.TestCase):\n def test_{case}(self): pass\n")
            with (mock.patch.object(testrun, "ROOT", root), mock.patch.dict(sys.modules),
                  mock.patch.object(sys, "path", [str(root), *sys.path])):
                self.assertCountEqual(testrun.discover(root), paths)
                for path, case in paths.items():
                    result = testrun.run_module(path, False)
                    self.assertEqual(result["failures"], [])
                    self.assertEqual(result["module"], path.as_posix())
                    self.assertEqual([t["test"].rsplit(".", 1)[-1] for t in result["timings"]], [f"test_{case}"])

    def test_runtime_reset_restores_only_the_approved_fixture(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            base = Path(temp)
            staged = base / "pinned"
            staged.write_bytes(b"fixture")
            home = base / "runtime"
            home.mkdir()
            local = Path("packages/pinned/library")
            with (mock.patch.object(testrun, "_test_home", home),
                  mock.patch.object(testrun, "_runtime_fixtures", ((staged, local),))):
                result = testrun.Results()

                def check():
                    self.assertEqual((home / local).read_bytes(), b"fixture")
                    self.assertFalse((home / "scratch").exists())
                    (home / "scratch").touch()
                    (home / local).unlink()

                unittest.TestSuite([unittest.FunctionTestCase(check) for _ in range(2)]).run(result)
            self.assertTrue(result.wasSuccessful(), result.failures)
            self.assertEqual(staged.read_bytes(), b"fixture")

    def test_offline_compiler_fixture_is_a_private_copy(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            base = Path(temp)
            home = base / "installation"
            source = home / "packages/altvisual/lib/numba/__init__.py"
            source.parent.mkdir(parents=True)
            source.write_text("fixture", encoding="utf-8")
            with (mock.patch.object(testrun, "runtime_path", side_effect=lambda path: home / path),
                  mock.patch("capabilities.fracture.plan.needs", return_value={"commands": [str(home / "missing.so")]})):
                testrun.stage_runtime_fixtures(base)
            staged = base / "compiler-fixture/lib/numba/__init__.py"
            self.assertEqual(staged.read_text(encoding="utf-8"), "fixture")
            staged.unlink()
            self.assertTrue(source.is_file())

    def test_fixture_cache_survives_workers_and_rejects_stale_inputs(self):
        with (tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp,
              mock.patch.dict(testrun._fixtures, clear=True),
              mock.patch.dict(testrun._generated, clear=True),
              mock.patch.dict(testrun._hits, clear=True)):
            folder = Path(temp)
            path = folder / "cache/fixtures.zip"
            source = folder / "input.py"
            build = mock.Mock(return_value=bytearray(b"input"))
            source.write_text("version=1")
            self.assertEqual(testrun.read_fixtures(path), {})
            first = testrun.cached_fixture(source, "video", build)
            self.assertIsInstance(first, bytes)
            testrun.save_fixtures(path, testrun._generated)
            testrun._fixtures.clear()
            testrun._fixtures.update(testrun.read_fixtures(path))
            self.assertEqual(testrun.cached_fixture(source, "video", build), b"input")
            build.assert_called_once()
            source.write_text("version=2")
            testrun.fixture_version.cache_clear()  # A new runner starts with a fresh digest.
            build.return_value = b"updated"
            self.assertEqual(testrun.cached_fixture(source, "video", build), b"updated")
            self.assertEqual(testrun._hits, {"built": 2, "hits": 1})
            path.write_bytes(b"broken")
            self.assertEqual(testrun.read_fixtures(path), {})

    def test_detail_counters(self):
        with mock.patch.dict(testrun._file_ops, clear=True):
            testrun.count_stats(None, "c_call", os.stat)
            testrun.count_stats(None, "c_call", os.lstat)
            testrun.count_stats(None, "c_return", os.stat)
            testrun.audit("open", (__file__,))
            self.assertEqual(testrun._file_ops, {"stat": 1, "lstat": 1, "open": 1})

    def test_pass_rate_counts_executed_cases_only(self):
        class MissingTool(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                raise unittest.SkipTest("tool unavailable")

            def test_external(self):
                self.fail("must not run")

        class Cases(unittest.TestCase):
            def test_pass(self):
                pass

            def test_failure(self):
                self.fail("expected in the synthetic suite")

            def test_skip(self):
                self.skipTest("opt-in")

        result = testrun.Results()
        loader = unittest.TestLoader()
        loader.loadTestsFromTestCase(MissingTool).run(result)
        self.assertIsNone(testrun.pass_counts(result.timings)["pass_pct"])
        loader.loadTestsFromTestCase(Cases).run(result)
        self.assertEqual(len(result.skipped), 2)
        self.assertEqual(testrun.pass_counts(result.timings), {"executed": 2, "passed": 1, "pass_pct": 50.0})

    def test_runtime_guard(self):
        shared = ROOT / "mock_shared"
        for path in ("data/artpipe/render.lock", "comfyui/input/example.png", "output/job", "models/example"):
            with self.assertRaisesRegex(AssertionError, "shared runtime"):
                testrun.guard(shared / path, shared)
            with self.assertRaisesRegex(AssertionError, "shared runtime"):
                testrun.guard(ROOT / path, shared)
        testrun.guard(ROOT / "data/artpipe/tmp/isolated/data/artpipe/render.lock", ROOT)
        testrun.guard(shared / "models_lookalike" / "fixture.bin", shared)
        with self.assertRaises(AssertionError):
            testrun.guard(ROOT / "data/artpipe/tmp-adjacent/file", ROOT)
        with self.assertRaisesRegex(AssertionError, "Mock ComfyUI"):
            testrun.audit("socket.connect", (None, ("127.0.0.1", 8188)))

    def test_runtime_guard_allows_a_self_contained_interpreter(self):
        shared = ROOT / "mock_shared"
        base = shared / "data/artpipe/comfy/python/cpython"
        with mock.patch.object(sys, "base_prefix", str(base)):
            testrun.guard(base / "lib/python3.12/linecache.py", shared)
            with self.assertRaisesRegex(AssertionError, "shared runtime"):
                testrun.guard(shared / "data/artpipe/comfy/state.json", shared)

    def test_one_worker_resets_runtime_between_cases(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            runtime = Path(temp) / "runtime"
            runtime.mkdir()
            shared = Path(temp) / "class_fixture"
            shared.touch()
            lock = runtime / "render.lock"

            def check():
                self.assertFalse(lock.exists())
                self.assertTrue(shared.exists())
                lock.touch()

            with mock.patch.object(testrun, "_test_home", runtime):
                result = testrun.Results()
                unittest.TestSuite([unittest.FunctionTestCase(check) for _ in range(2)]).run(result)
                self.assertTrue(result.wasSuccessful(), result.failures)
                self.assertEqual(result.testsRun, 2)

    def test_forked_worker_drops_inherited_runtime_paths(self):
        names = ("paths", "render_lock", "comfy_server", "comfy_graphs", "broker", "broker_runner",
                 "model_profiles", "visual", "video", "spatial", "installation", "portable", "looklock", "capacity", "placement",
                 "catalog_cli", "catalog", "job_queue")
        with mock.patch.dict(sys.modules):
            for name in names:
                sys.modules[name] = mock.Mock(__file__=str(testrun.TOOLS / (name + ".py")))
            testrun.reset_worker_imports(False)
            self.assertFalse(set(names).intersection(sys.modules))
