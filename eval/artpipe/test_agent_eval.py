"""Agent eval coverage without a network call, GPU, model or external agent."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
if not (HERE / "agent_eval.py").exists():
    raise unittest.SkipTest("the portable bundle omits the benchmark driver")
sys.path.insert(0, str(HERE))
import agent_eval as bench


def events(*records):
    return "\n".join(map(json.dumps, records))


class MetricTests(unittest.TestCase):
    def test_claude_stream(self):
        data = events(
            {"type": "assistant", "message": {"id": "m", "model": "test", "content": [
                {"type": "tool_use", "id": "a", "name": "Bash"},
                {"type": "tool_use", "id": "b", "name": "Read"}]}},
            {"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "a", "is_error": True},
                {"type": "tool_result", "tool_use_id": "b", "is_error": True}]}},
            {"type": "result", "num_turns": 3, "permission_denials": [{}], "usage": {
                "input_tokens": 11, "cache_creation_input_tokens": 32, "cache_read_input_tokens": 80,
                "output_tokens": 9}},
        )
        row = bench.metrics("claude", data)
        self.assertEqual((row["turns"], row["tool_calls"], row["failed_commands"]), (3, 2, 1))
        self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (123, 80, 9))
        self.assertEqual(row["permission_denials"], 1)

    def test_codex_counts_completions_once(self):
        item = {"type": "command_execution", "command": "./art plan bad", "exit_code": 1}
        data = events(
            {"type": "item.started", "item": item},
            {"type": "item.completed", "item": item},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Done"}},
            {"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": 40, "output_tokens": 7}},
            {"type": "turn.completed", "usage": {"input_tokens": 90, "cached_input_tokens": 60, "output_tokens": 8}},
        )
        row = bench.metrics("codex", "warning\n" + data + "\n{")
        self.assertEqual((row["turns"], row["tool_calls"], row["failed_commands"]), (2, 1, 1))
        self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (140, 100, 15))

    def test_missing_usage_and_retries(self):
        self.assertIsNone(bench.metrics("codex", '{"type":"turn.failed"}')["input_tokens"])
        row = bench.art_counts("1 plan\n0 route\n1 plan\n0 plan\n0 plan\n1 run\n")
        self.assertEqual((row["art_invocations"], row["art_failures"], row["retries"]), (6, 3, 2))

    def test_antigravity_stream(self):
        step = {"step_type": "tool", "tool_name": "run_command", "tool_info": {"error": {"type": "bad"}}}
        data = events(
            {"event": "step_update", "step_update": dict(step, state="ACTIVE")},
            {"event": "step_update", "step_update": dict(step, state="DONE")},
            {"event": "result", "result": {"status": "SUCCESS", "num_turns": 2, "usage": {
                "input_tokens": 42, "cache_read_tokens": 31, "output_tokens": 7}}},
        )
        row = bench.metrics("agy", data)
        self.assertEqual((row["turns"], row["tool_calls"], row["failed_commands"]), (2, 1, 1))
        self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (42, 31, 7))

    def test_interpreter_override_and_short_circuit(self):
        record = {"type": "item.completed", "item": {
            "type": "command_execution", "exit_code": 1,
            "command": "/bin/bash -c 'export ARTPIPE_PYTHON=/usr/bin/python3; ./art doctor --job j && ./art run j'",
            "aggregated_output": '{"required_files":1,"ok":false}\n'}}
        row = bench.metrics("codex", events(record), "0 route\n1 doctor\n")
        self.assertEqual(row["art"], ["route", "doctor"])
        self.assertEqual(row["art_failures"], 1)
        record["item"]["command"] = "python art.py doctor --job j && python art.py run j"
        self.assertEqual(bench.metrics("codex", events(record))["art"], ["doctor"])

    def test_direct_retry_does_not_inflate_cli_count(self):
        record = {"type": "item.completed", "item": {
            "type": "command_execution", "exit_code": 0,
            "command": 'sys.argv = ["tools/artpipe/main.py", "make", "pixelize"]\nrunpy.run_path(sys.argv[0])',
            "aggregated_output": '{"ok":true}\n'}}
        row = bench.metrics("codex", events(record), "1 make\n")
        self.assertEqual((row["art_invocations"], row["retries"], row["in_process"]), (1, 1, ["make"]))

    def test_driver_arguments(self):
        for name in ("claude", "codex", "agy"):
            argv = bench.command(name, "test-model", {"prompt": "One task", "mock": "private"}, bench.ROOT)
            self.assertIn("test-model", argv)
            self.assertNotIn("private", argv)
            self.assertEqual(" ".join(argv).count("One task"), 1)
            if name == "claude":
                self.assertIn("Bash(CUDA_VISIBLE_DEVICES= ./art run *)", argv)
                self.assertIn('Bash(CUDA_VISIBLE_DEVICES="" ./art run *)', argv)
                self.assertIn("Bash(env CUDA_VISIBLE_DEVICES='' ./art doctor *)", argv)
                allowed = argv[argv.index("--allowedTools") + 1:argv.index("--append-system-prompt")]
                for rule in allowed:
                    self.assertRegex(rule, r"^Bash\((?:(?:env )?CUDA_VISIBLE_DEVICES=(?:''|\"\"|-1)? )?"
                                           r"\./art (?:run |doctor |make )?\*\)$")

    def test_unavailable_driver(self):
        with mock.patch.object(bench.shutil, "which", return_value=None):
            row = bench.evaluate("claude", None, "repair", "HEAD")
        self.assertFalse(row["pass"])
        self.assertIn("not installed", row["blocked"])


class MockTests(unittest.TestCase):
    def test_compact_cli_report(self):
        args = ["agent_eval.py", "--driver", "mock", "--task", "repair"]
        output = io.StringIO()
        with mock.patch.object(sys, "argv", args), mock.patch.object(bench, "git", return_value="abc"), \
                mock.patch.object(bench, "evaluate", return_value={"pass": True}), redirect_stdout(output):
            self.assertEqual(bench.main(), 0)
        self.assertEqual(output.getvalue(), '{"revision":"abc","runs":[{"pass":true}]}\n')

    def test_unsupported_python_blocks_before_launch(self):
        import agent_assets

        with mock.patch.object(agent_assets, "sys", version_info=(3, 10)), self.assertRaisesRegex(
                RuntimeError, "Python 3.11"):
            agent_assets.prepare(None, "repair", {})

    @unittest.skipUnless(os.name == "posix" and bench.shutil.which("bash"), "requires POSIX Bash")
    def test_plain_art_uses_shared_cpu_runtime(self):
        tmp = bench.ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            home = Path(folder) / "runtime home"
            tree = Path(folder) / "work tree"
            tree.mkdir()
            runtime = home / "comfyui/.venv/bin/python"
            runtime.parent.mkdir(parents=True)
            runtime.write_text('#!/bin/sh\nprintf "%s" "$ARTPIPE_HOME"\nexit "$1"\n')
            runtime.chmod(0o700)
            (runtime.parent / "python3").symlink_to("python")
            art = tree / "art"
            art.write_text('#!/usr/bin/env bash\n'
                           '[[ -z "${ARTPIPE_PYTHON+x}" && "${CUDA_VISIBLE_DEVICES-missing}" == "" ]] || exit 80\n'
                           'exec python3 "$2"\n')
            art.chmod(0o700)
            with mock.patch.dict(os.environ, ARTPIPE_HOME=str(home), ARTPIPE_PYTHON="/missing",
                                 CUDA_VISIBLE_DEVICES="0"), mock.patch.object(bench, "git", return_value=folder):
                self.assertEqual(bench.runtime(), (home, str(runtime)))
                env = bench.environment(tree, home, str(runtime), "repair")
            self.assertNotIn("ARTPIPE_PYTHON", env)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            # Simulate a login shell putting an older Python back on PATH.
            (tree / "python3").symlink_to("/bin/false")
            result = subprocess.run(["bash", "-c", "PATH=.:$PATH; ./art doctor 0; "
                                     "ARTPIPE_PYTHON=/missing CUDA_VISIBLE_DEVICES= ./art run 7"],
                                    cwd=tree, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(result.stdout, str(home) * 2)
            self.assertEqual((tree / "data/artpipe/tmp/art.log").read_text(), "0 doctor\n7 run\n")

    def test_scripted_repair(self):
        # Test the script without launching three more copies of the Artpipe CLI.
        task = json.loads(bench.TASKS["repair"].read_text())
        stream = io.StringIO()
        calls = [subprocess.CompletedProcess([], code, json.dumps({"ok": not code})) for code in (1, 0, 0)]
        with mock.patch.object(bench.subprocess, "run", side_effect=calls) as run, redirect_stdout(stream):
            bench.scripted(task)
        self.assertEqual([c.args[0][:2] for c in run.call_args_list],
                         [["./art", "plan"], ["./art", "plan"], ["./art", "run"]])
        row = bench.metrics("mock", stream.getvalue(), "1 plan\n0 plan\n0 run\n")
        self.assertEqual((row["failed_commands"], row["retries"], row["tool_calls"]), (1, 1, 3))
        self.assertEqual((row["input_tokens"], row["cached_tokens"], row["output_tokens"]), (100, 40, 12))

    def test_output_gates(self):
        # Keep fixtures in the checkout. Exercise the same hash and metadata
        # checks as live runs without starting an agent, model or renderer.
        import agent_assets
        from capabilities.uikit.plan import compute_layout

        tmp = bench.ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        task = json.loads(bench.TASKS["repair"].read_text())
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            root = Path(folder)
            if sys.version_info >= (3, 11):
                sources = agent_assets.prepare(root, "repair", task)

                def passed():
                    return agent_assets.verify(root, "repair", task, sources)["pass"]
            else:  # runs.sha needs the Artpipe runtime's hashlib.file_digest.
                _, python = bench.runtime()
                sources = bench.assets("prepare", root, python, "repair")

                def passed():
                    return bench.assets("verify", root, python, "repair", sources)["pass"]

            # A clean driver exit or claim of completion alone cannot pass.
            self.assertFalse(passed())
            manifest = root / "output/artpipe/example/manifest.json"
            target = manifest.parent / "panel/uikit.json"
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps(compute_layout(32, 24, [6, 4, 6, 4])))
            primary = {"path": str(target.relative_to(root)), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
            panel = {"path": "input/panel.png", "sha256": sources["inputs"]["panel.png"]}
            step = {"id": "panel", "state": "ok", "inputs": {"input/panel.png": panel}, "result": primary}
            data = {"id": "example", "manifest": str(manifest.relative_to(root)),
                    "job": task["mock"], "steps": [step], "state": "ok"}
            manifest.write_text(json.dumps(data))
            self.assertTrue(passed())
            sources["existing_runs"].append("example")
            self.assertFalse(passed())
            sources["existing_runs"].clear()
            for change in ({"state": "running"}, {"state": "failed"}, {"ok": False}):
                manifest.write_text(json.dumps({**data, **change}))
                self.assertFalse(passed())
            manifest.write_text(json.dumps(data))
            target.write_text("{}")
            self.assertFalse(passed())
            target.unlink()
            self.assertFalse(passed())

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_checkout_cleanup_on_exception(self):
        # Use a real Git registration in a disposable repository. A standalone
        # checkout's own registry is read-only inside the test sandbox.
        repo = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(bench, "ROOT", repo))
        git = bench.git
        git("init", "--quiet", "--template=")
        git("-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
            "commit", "--quiet", "--allow-empty", "-m", "fixture")

        def sparse(*args):
            if args[:2] == ("worktree", "add"):
                return git(*args[:2], "--no-checkout", *args[2:])
            return git(*args)

        with mock.patch.object(bench, "git", side_effect=sparse), self.assertRaisesRegex(RuntimeError, "injected"):
            with bench.checkout("HEAD") as tree:
                self.assertTrue(tree.is_relative_to(bench.ROOT))
                gitdir = tree / (tree / ".git").read_text().strip().removeprefix("gitdir: ")
                self.assertTrue(gitdir.is_dir())
                (tree / "untracked").touch()
                raise RuntimeError("injected")
        self.assertFalse(tree.parent.exists())
        self.assertFalse(gitdir.exists())


if __name__ == "__main__":
    unittest.main()
