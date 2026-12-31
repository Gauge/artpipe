"""Offline checks for the developer launcher and its subprocess arguments."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))

import art_dev


class DeveloperLauncherTests(unittest.TestCase):
    def test_bare_dev_tests_select_local_python_only_for_the_recorded_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            home = base / "content"
            ready = base / "runtime/ready"
            ready.mkdir(parents=True)
            (ready / "source").write_text(f"{home}\n")
            python = base / "venv/bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            with patch.object(art_dev.subprocess, "check_output", return_value=f"{base / 'repo/.git'}\n") as common:
                checkout = base / "worker"
                self.assertEqual(art_dev.staged_test_python(checkout, home, {}), python)
                self.assertIsNone(art_dev.staged_test_python(checkout, home, {"ARTPIPE_PYTHON": "explicit"}))
                self.assertIsNone(art_dev.staged_test_python(checkout, home, {"ARTPIPE_NVME": "0"}))
                self.assertIsNone(art_dev.staged_test_python(checkout, base / "other", {}))
                self.assertEqual(common.call_count, 2)

    def test_environment_adds_developer_tools_once_and_forces_safe_queries(self):
        dev = str(ROOT / "tools/dev")
        shared = str(ROOT / "tools/artpipe")
        for supplied in (shared, os.pathsep.join((dev, shared))):
            with self.subTest(supplied=supplied), patch.object(
                art_dev, "_base_build_env", return_value={"PYTHONPATH": supplied, "ARTPIPE_CIVITAI_SFW": "0"},
            ) as base:
                self.assertEqual(art_dev.build_env(ROOT / "tools/.."), {
                    "PYTHONPATH": os.pathsep.join((dev, shared)), "ARTPIPE_CIVITAI_SFW": "1", "ARTPIPE_THREE_D": "1",
                })
                base.assert_called_once_with(ROOT, None, scratch=None, tools=None)

    def test_test_launch_marks_disk_and_prepares_bytecode_only_for_full_runs(self):
        command = [sys.executable, "-B", "-s", str(ROOT / "tools/dev/dev_main.py")]
        for args, prepares in ((["test", "--disk"], True), (["test", "--disk", "--changed=HEAD"], False)):
            with (self.subTest(args=args), patch.object(art_dev, "find_python", return_value=sys.executable),
                  patch.object(art_dev, "test_prefix") as prefix,
                  patch.object(art_dev.subprocess, "Popen") as spawn,
                  patch.object(art_dev, "prepare_test_bytecode") as compile_cache):
                spawn.return_value.__enter__.return_value.wait.return_value = 7
                self.assertEqual(art_dev.launch(args, {}, 12.25, False), 7)
                spawn.assert_called_once_with(command + args, cwd=str(ROOT), env={
                    "ARTPIPE_HOME": str(art_dev.runtime_home),
                    "ARTPIPE_TEST_STARTED": "12.25", "ARTPIPE_TEST_SCRATCH": "disk",
                })
                prefix.assert_not_called()
                self.assertEqual(compile_cache.call_count, int(prepares))

    def test_other_commands_run_synchronously_and_forward_exit_status(self):
        argv = ["docs", "--lint"]
        with (patch.object(art_dev, "find_python", return_value=sys.executable) as find,
              patch.object(art_dev.os, "execve") as replace,
              patch.object(art_dev.subprocess, "run", return_value=subprocess.CompletedProcess([], 3)) as run):
            env = {"EXAMPLE": "value"}
            self.assertEqual(art_dev.launch(argv, env, 0, True), 3)
            self.assertEqual(env, {"EXAMPLE": "value", "ARTPIPE_HOME": str(art_dev.runtime_home)})
            run.assert_called_once_with(
                [sys.executable, "-B", "-s", str(ROOT / "tools/dev/dev_main.py"), *argv], cwd=str(ROOT), env=env,
            )
            find.assert_called_once_with(ROOT, env, in_venv=True)
            replace.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "exec handover is POSIX-only")
    def test_mutation_launch_replaces_the_process_from_the_checkout(self):
        argv = ["mutate", "--module", "tools/artpipe/paths.py"]
        with (patch.object(art_dev, "find_python", return_value=sys.executable),
              patch.object(art_dev.os, "chdir") as chdir,
              patch.object(art_dev.os, "execve") as replace,
              patch.object(art_dev.subprocess, "run")):  # a real execve never returns to it
            env = {"EXAMPLE": "value"}
            art_dev.launch(argv, env, 0, True)
            chdir.assert_called_once_with(ROOT)
            replace.assert_called_once_with(
                sys.executable, [sys.executable, "-B", "-s", str(ROOT / "tools/dev/dev_main.py"), *argv],
                {"EXAMPLE": "value", "ARTPIPE_HOME": str(art_dev.runtime_home)},
            )

    def test_bytecode_only_caches_regular_sources(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            module = root / "tools/dev/command.py"
            module.parent.mkdir(parents=True)
            for path in (root / "art.py", module, module.with_name("view_scene.py")):
                path.write_text("ANSWER = 42\n")
            module.with_name("alias.py").symlink_to(module.name)
            with patch.object(art_dev.sys, "pycache_prefix", None):
                art_dev.prepare_test_bytecode(root)
            self.assertEqual([p.name.split(".")[0] for p in (module.parent / "__pycache__").glob("*.pyc")], ["command"])
            self.assertEqual([p.name.split(".")[0] for p in (root / "__pycache__").glob("*.pyc")], ["art"])

    def test_bwrap_scratch_rewrites_only_checkout_paths_after_successful_probe(self):
        executable = "/usr/bin/python3"
        root = Path("/workspace/artpipe")
        env = {"TMPDIR": str(root / "data/artpipe/tmp"), "XDG_CACHE_HOME": "/var/cache/example",
               "PYTHONPATH": str(root / "tools/dev"), "ARTPIPE_HOME": str(root)}
        with (patch.object(art_dev, "ROOT", root), patch.object(art_dev.sys, "platform", "linux"),
              patch.object(art_dev.sys, "executable", executable),
              patch.object(art_dev.shutil, "which", return_value="/usr/bin/bwrap"),
              patch.object(art_dev.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as probe):
            prefix = art_dev.test_prefix(env)
        view = Path("/tmp") / root.name
        self.assertEqual(prefix, ["/usr/bin/bwrap", "--die-with-parent", "--unshare-pid",
                                  "--dev-bind", "/", "/", "--proc", "/proc",
                                  "--tmpfs", "/tmp", "--ro-bind", str(root), str(view), "--tmpfs", str(view / "data"),
                                  "--dir", str(view / "data/artpipe/tmp"), "--chdir", str(view), "--"])
        probe.assert_called_once_with([*prefix, "/bin/true"], capture_output=True)
        self.assertEqual(env, {"TMPDIR": str(view / "data/artpipe/tmp"), "XDG_CACHE_HOME": "/var/cache/example",
                               "PYTHONPATH": str(view / "tools/dev"), "ARTPIPE_HOME": str(root)})
        with patch.object(art_dev.sys, "platform", "linux"), patch.object(art_dev.shutil, "which", return_value=None):
            self.assertEqual(art_dev.test_prefix(env), [])

    def test_test_main_removes_its_private_runtime_after_launch(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            project = Path(folder)
            runtime = project / "data/artpipe/tmp/worker"
            allocated = []

            def env(root, base, *, scratch, tools):
                self.assertEqual((root, scratch, tools), (project, runtime, runtime))
                home = Path(base["ARTPIPE_HOME"])
                self.assertEqual(home.parent, runtime / "data/artpipe/tmp")
                self.assertTrue(home.is_dir())
                allocated.append(home)
                return {"ARTPIPE_HOME": str(home)}

            with (patch.multiple(art_dev, ROOT=project, runtime_home=runtime),
                  patch.object(art_dev, "build_env", side_effect=env),
                  patch.object(art_dev, "launch", return_value=11) as launch):
                self.assertEqual(art_dev.main(["test", "--changed"], in_venv=False), 11)
            self.assertEqual(launch.call_args.args[:2], (["test", "--changed"], {"ARTPIPE_HOME": str(allocated[0])}))
            self.assertFalse(allocated[0].exists())


class DeveloperCommandTests(unittest.TestCase):
    def setUp(self):
        import dev_main
        self.dev = dev_main

    def invoke(self, *args):
        stream = io.StringIO()
        with patch.object(sys, "argv", ["art-dev", *args]), redirect_stdout(stream):
            status = self.dev.cli()
        return status, json.loads(stream.getvalue())

    def test_doc_operations_and_plugin_guides(self):
        import docs_tool
        import registry

        for args in (["--lint"], ["--coverage"], ["--stale"], ["--history-report", "evidence.json"], ["--history-report"]):
            with (self.subTest(args=args), patch.object(docs_tool, "command", return_value={"ok": True, "files": 4}) as docs):
                self.assertEqual(self.invoke("docs", *args), (0, {"ok": True, "files": 4}))
                parsed, root = docs.call_args.args
                self.assertEqual(root, ROOT)
                option = args[0].removeprefix("--").replace("-", "_")
                value = args[1] if len(args) == 2 else "-" if option == "history_report" else True
                self.assertEqual(getattr(parsed, option), value)
        with (patch.object(docs_tool, "command", return_value=None),
              patch.object(registry, "markdown", return_value="Guide text") as markdown,
              patch.object(registry, "write_guide", return_value="docs/artpipe/example.md") as write):
            self.assertEqual(self.invoke("docs", "foliage"), (0, {"ok": True, "markdown": "Guide text"}))
            markdown.assert_called_once_with(registry.PLUGINS["foliage"])
            self.assertEqual(self.invoke("docs", "foliage", "--write"),
                             (0, {"ok": True, "guide": "docs/artpipe/example.md"}))
            write.assert_called_once_with("foliage")
            self.assertEqual(self.invoke("docs")[1]["detail"], "Expected --lint, --coverage, --stale or a plugin kind")
            self.assertIn("Expected a plugin kind", self.invoke("docs", "missing-kind")[1]["detail"])

    def test_command_dispatch_forwards_arguments_without_starting_work(self):
        import mutate
        import testrun
        import main

        cases = (
            (self.dev.corpus, "command", ["corpus", "sample", "foliage", "--seed", "9"], {"seed": 9}, ()),
            (mutate, "command", ["mutate", "--module", "paths.py", "--jobs", "2"], {"module": "paths.py", "jobs": 2}, (ROOT,)),
            (testrun, "command", ["test", "-j", "2"], {"workers": 2}, (main.check,)),
        )
        for module, function, argv, expected, rest in cases:
            with (self.subTest(command=argv[0]),
                  patch.object(module, function, return_value={"ok": True, "selected": argv[0]}) as command):
                self.assertEqual(self.invoke(*argv), (0, {"ok": True, "selected": argv[0]}))
                parsed, *args = command.call_args.args
                self.assertEqual(tuple(args), rest)
                self.assertEqual({key: getattr(parsed, key) for key in expected}, expected)
        with patch.object(self.dev.gallery, "command", return_value={"ok": True, "count": 7}) as gallery:
            self.assertEqual(self.invoke("gallery", "--kind", "foliage"), (0, {"ok": True, "count": 7}))
            root, home, parsed = gallery.call_args.args
            self.assertEqual((root, home, parsed.kind, parsed.serve), (ROOT, self.dev.OUT.parents[1], ["foliage"], False))
        with patch.object(self.dev.regress, "command", return_value={"ok": True, "cases": []}) as regress:
            self.assertEqual(self.invoke("regress", "--list"), (0, {"ok": True, "cases": []}))
            parsed, *args = regress.call_args.args
            self.assertTrue(parsed.list)
            self.assertEqual(args, [main.run, main.api, main.ROUTE])
        with patch.dict(sys.modules, {"quality": SimpleNamespace(command=Mock(return_value={"ok": True, "rating": 3}))}):
            self.assertEqual(self.invoke("quality", "foliage", "--source", "independent"), (0, {"ok": True, "rating": 3}))
            sys.modules["quality"].command.assert_called_once_with(self.dev.OUT.parents[1], main.ROUTE.keys(), "foliage", "independent")

    def test_sweep_accepts_inline_and_utf8_file_specs(self):
        import tune_sweep

        with tempfile.TemporaryDirectory() as folder:
            spec = {"title": "Péridot"}
            path = Path(folder) / "brief.json"
            path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
            with (patch.object(tune_sweep, "run_sweep", return_value={"ok": True, "takes": 2}) as sweep,
                  patch.object(tune_sweep, "describe", return_value={"ok": True, "schema": "sweep"}) as describe):
                self.assertEqual(self.invoke("sweep", "--describe"), (0, {"ok": True, "schema": "sweep"}))
                describe.assert_called_once_with()
                self.assertEqual(self.invoke("sweep")[1]["detail"], "sweep needs SPEC and --out DIR (or --describe)")
                for source in (json.dumps(spec), str(path)):
                    with self.subTest(source=source):
                        self.assertEqual(self.invoke("sweep", source, "--out", "draft", "--priority", "4",
                                                     "--dry-run", "--no-record", "--replace-recorded"),
                                         (0, {"ok": True, "takes": 2}))
                        sweep.assert_called_once_with(spec, out_dir=Path("draft"), priority=4, dry_run=True, record_task=False,
                                                      replace_recorded=True, write_checked_in=False, root=ROOT,
                                                      home=self.dev.OUT.parents[1])
                        sweep.reset_mock()

    def test_bench_receives_arguments_and_requires_installed_harness(self):
        command = Mock(return_value={"ok": True, "case": "sample"})
        with patch.dict(sys.modules, {"harness": SimpleNamespace(command=command)}), patch.object(sys, "path", sys.path[:]):
            self.assertEqual(self.invoke("bench", "sample", "--case", "first"), (0, {"ok": True, "case": "sample"}))
            command.assert_called_once_with(["sample", "--case", "first"])
            self.assertEqual(sys.path[0], str(ROOT / "eval/artpipe/blocks"))
        with tempfile.TemporaryDirectory() as folder, patch.object(self.dev, "ROOT", Path(folder)):
            self.assertEqual(self.invoke("bench", "sample"), (1, {
                "ok": False, "error": "eval/artpipe/blocks is not installed in this checkout",
            }))

    def test_executable_registers_test_start_only_for_test_command(self):
        import docs_tool
        import testrun

        script = str(ROOT / "tools/dev/dev_main.py")
        with (patch.object(sys, "argv", [script, "test", "-j", "2"]), patch.object(testrun, "start_setup") as setup,
              patch.object(testrun, "command", return_value={"ok": True}), redirect_stdout(io.StringIO())):
            runpy.run_path(script, run_name="dev_startup_test")
            setup.assert_not_called()
            with self.assertRaises(SystemExit) as exit_code:
                runpy.run_path(script, run_name="__main__")
            self.assertEqual(exit_code.exception.code, 0)
            setup.assert_called_once_with(["-j", "2"])
        with (patch.object(sys, "argv", [script, "docs", "--lint"]), patch.object(testrun, "start_setup") as setup,
              patch.object(docs_tool, "command", return_value={"ok": True}), redirect_stdout(io.StringIO()),
              self.assertRaises(SystemExit) as exit_code):
            runpy.run_path(script, run_name="__main__")
        setup.assert_not_called()
        self.assertEqual(exit_code.exception.code, 0)

    def test_executable_resolves_checkout_tools_from_an_isolated_interpreter(self):
        process = subprocess.run(
            [sys.executable, "-I", "-B", str(ROOT / "tools/dev/dev_main.py"), "docs", "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertIn("--history-report", process.stdout)

    def test_help_includes_command_purpose_and_meaning_of_flags(self):
        help_text = (
            ([], ["lint, coverage and stale checks", "check recipes and run offline tests",
                  "rebuild workflow evidence", "summarize local owner feedback"]),
            (["docs"], ["front matter, size caps, links, privacy", "modules and commands no doc mentions",
                        "return the history-phrase hit list"]),
            (["quality"], ["read only the independent example ratings"]),
            (["sweep"], ["print the spec format, checks and review policy", "output directory for sweep.json and review cache",
                         "GPU queue priority (default 1)",
                         "validate spec and print model-grouped job plan only", "do not update the ./art models --tasks overlay",
                         "let weaker evidence replace an existing --tasks row"]),
        )
        for args, descriptions in help_text:
            with self.subTest(args=args), patch.object(sys, "argv", ["art-dev", *args, "--help"]):
                stream = io.StringIO()
                with redirect_stdout(stream), self.assertRaises(SystemExit) as exit_code:
                    self.dev.cli()
                self.assertEqual(exit_code.exception.code, 0)
                words = " ".join(stream.getvalue().split())
                for description in descriptions:
                    self.assertIn(description, words)

    def test_cli_serializes_retryable_typed_error_and_nested_codes(self):
        cause = ValueError("source failed")
        cause.codes = ["fixture_missing"]
        failure = TimeoutError("Café check took too long")
        failure.code = "upstream_timeout"
        failure.__cause__ = cause
        with patch.object(self.dev, "main", side_effect=failure):
            self.assertEqual(self.invoke("docs", "--lint"), (1, {
                "ok": False, "error": "Café check took too long", "code": "upstream_timeout",
                "type": "urn:artpipe:upstream_timeout", "title": "Upstream timeout",
                "detail": "Café check took too long", "retryable": True, "codes": ["fixture_missing"],
            }))
        status, problem = self.invoke("mutate", "--mod=paths.py")
        self.assertEqual(status, 1)
        self.assertEqual(problem["code"], "invalid_request")
        self.assertIn("unrecognized arguments: --mod=paths.py", problem["detail"])

    def test_cli_writes_single_utf8_json_line(self):
        stream = io.StringIO()
        with patch.object(self.dev, "main", return_value={"ok": True, "title": "Café"}), redirect_stdout(stream):
            self.assertEqual(self.dev.cli(), 0)
        self.assertEqual(stream.getvalue(), '{"ok":true,"title":"Café"}\n')
