"""Queue integration with fake CPU steps, SQLite and the real recovery planner."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import job_queue
import main
from art_store import database
from runs import Run, sha


class Killed(BaseException):
    """Leave a running database row just as a lost process lease would."""


class StubRunner:
    def __init__(self, root):
        self.root = root
        self.calls = []
        self.fail = self.kill = self.prompt = None

    def __call__(self, doc, *, on_start):
        steps = doc["steps"]
        self.calls.append(steps)
        run_id = f"mock{len(self.calls)}"
        folder = self.root / "output/artpipe" / run_id
        folder.mkdir(parents=True)
        path = folder / "manifest.json"
        state = {"id": run_id, "job": doc, "state": "running", "steps": [],
                 "manifest": path.relative_to(self.root).as_posix()}

        def checkpoint():
            path.write_text(json.dumps(state))

        checkpoint()
        on_start(state["manifest"])
        for step in steps:
            name = step["id"]
            dest = folder / name
            dest.mkdir()
            row = {"id": name, "state": "running", "inputs": {}, "graphs": []}
            state["steps"].append(row)
            checkpoint()
            if name == self.kill:
                self.kill = None
                raise Killed
            if name == self.fail:
                self.fail = None
                row["state"] = state["state"] = "failed"
                if self.prompt:
                    row["graphs"].append({"prompt_id": self.prompt})
                (folder / "error.log").write_text("stub failure")
                checkpoint()
                return 9, {"ok": False, "error": "stub failure"}
            output = dest / ("atlas.png" if step["kind"] == "particles" else "flipbook.json")
            (dest / "atlas.json").write_text("{}")
            output.write_bytes(b"stub")
            row.update(state="ok", files={p.name: sha(p) for p in dest.iterdir()},
                       result={"path": output.relative_to(self.root).as_posix(), "sha256": sha(output)})
            checkpoint()
        state["state"] = "ok"
        checkpoint()
        if self.kill == "after":
            self.kill = None
            raise Killed
        return 0, {"ok": True, "manifest": state["manifest"]}


class QueueTests(unittest.TestCase):
    def setUp(self):
        # In-process CLI calls can bind a card for the rest of the process.
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        for key in ("ARTPIPE_CARD_UUID", "ARTPIPE_GPU_DEVICE", "ARTPIPE_INTERNAL_BOUND_UUID"):
            os.environ.pop(key, None)
        self.enterContext(patch("probe.nvidia", return_value=[]))
        temp = self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp"))
        self.root = Path(temp)
        self.db = self.enterContext(database(self.root, job_queue.SCHEMA))
        self.runner = StubRunner(self.root)
        self.api = Mock(side_effect=AssertionError("Unexpected ComfyUI request"))

    def add(self, name, retries=1):
        path = self.root / (name + ".json")
        path.write_text(json.dumps({"goal": "fx", "id": name, "preset": "burst", "seed": 7}))
        return job_queue.add(self.root, self.db, path.name, main.validate, retries)["id"]

    def drain(self):
        return job_queue.drain(self.root, self.db, self.runner, self.api)

    def status(self, key):
        return job_queue.status(self.db, key)["jobs"][0]

    def test_queue_ids_select_only_the_requested_queue(self):
        import catalog_cli

        for number in ("1", "42", "2048", "999999999"):
            with self.subTest(number=number):
                self.assertEqual(catalog_cli.queue_id(number), int(number))
        for key in ("a" * 32, "1" * 32, "9F" * 16):
            with self.subTest(key=key):
                self.assertEqual(catalog_cli.queue_id(key), key.lower())
        for bad in ("", "no-id", "0", "-1", "f" * 31, "1" * 33):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                catalog_cli.queue_id(bad)

    def test_queue_operations_report_exact_states_and_transactions(self):
        with self.assertRaisesRegex(ValueError, "^Expected a saved Artpipe job under the project root$"):
            job_queue.add(self.root, self.db, "missing.json", main.validate)
        with self.assertRaisesRegex(ValueError, "^Unknown queue ID$"):
            job_queue.status(self.db, 123)
        statements = []
        self.db.set_trace_callback(statements.append)
        self.addCleanup(self.db.set_trace_callback, None)
        for i in range(11):
            path = self.root / f"job{i}.json"
            path.write_text(json.dumps({"goal": "fx", "seed": 7}), encoding="utf-8")
            self.assertEqual(job_queue.add(self.root, self.db, path.name, main.validate),
                             {"ok": True, "id": i + 1, "state": "queued"})
        summary = job_queue.status(self.db)
        self.assertEqual(summary["counts"], {"queued": 11})
        self.assertIs(summary["ok"], True)
        self.assertEqual([job["id"] for job in summary["jobs"]], list(range(1, 11)))
        self.assertNotIn("last", summary["jobs"][0])
        active = job_queue._claim(self.db)
        self.assertEqual(statements.count("BEGIN IMMEDIATE"), 12)
        with self.assertRaisesRegex(ValueError, r"^Cancel only a queued job[.] Active renders are left alone$"):
            job_queue.cancel(self.db, active["id"])
        self.assertEqual(job_queue.cancel(self.db, 2), {"ok": True, "id": 2, "state": "cancelled"})
        self.assertEqual(job_queue._finish(self.db, active, 1, False, "error", retryable=False), "failed")
        self.assertEqual(job_queue.retry(self.db, active["id"]), {"ok": True, "id": 1, "state": "queued"})
        first = job_queue.status(self.db)["jobs"][0]
        self.assertEqual({field: first["last"][field] for field in ("n", "exit_code", "ok", "error")},
                         {"n": 1, "exit_code": 1, "ok": False, "error": "error"})
        self.assertIs(first["last"]["ok"], False)

    def test_runner_result_and_traceback_are_preserved_in_attempt_log(self):
        key = self.add("unicode", retries=0)
        message = "café " * 50
        self.runner = Mock(return_value=(1, {"ok": False, "error": message}))
        self.assertFalse(self.drain()["ok"])
        attempt = self.status(key)["history"][0]
        self.assertEqual(attempt["error"], message[:200])
        text = (self.root / attempt["log"]).read_text(encoding="utf-8")
        self.assertIn("café", text)
        self.assertEqual(json.loads(text), {"ok": False, "error": message})

        failed = self.add("exception", retries=0)
        self.runner.side_effect = ValueError("Fixture runner failed")
        self.assertFalse(self.drain()["ok"])
        attempt = self.status(failed)["history"][0]
        self.assertEqual((attempt["exit_code"], attempt["ok"], attempt["error"]), (1, False, "Fixture runner failed"))
        self.assertIn("ValueError: Fixture runner failed", (self.root / attempt["log"]).read_text(encoding="utf-8"))

    def test_stale_attempts_validate_final_artifacts_and_keep_terminal_failures(self):
        key = self.add("finished")
        self.runner.kill = "after"
        with self.assertRaises(Killed):
            self.drain()
        out = self.root / "output/artpipe/mock1/finished/atlas.png"
        out.write_bytes(b"changed")
        self.assertEqual(self.drain(), {"ok": False, "succeeded": 0, "failed": 1, "retries": 0})
        self.assertEqual(len(self.runner.calls), 1)
        attempt, = self.status(key)["history"]
        self.assertEqual((attempt["exit_code"], attempt["ok"]), (-1, False))
        self.assertIn("atlas.png", attempt["error"])

        key = self.add("failed", retries=0)
        self.runner.kill = "failed"
        with self.assertRaises(Killed):
            self.drain()
        manifest = self.root / "output/artpipe/mock2/manifest.json"
        state = json.loads(manifest.read_text(encoding="utf-8"))
        manifest.write_text(json.dumps({**state, "state": "failed", "error": "terminal fixture"}), encoding="utf-8")
        runtime = self.root / "runtime"
        runtime.mkdir()
        with patch.object(job_queue, "Run", wraps=Run) as run:
            self.assertEqual(job_queue.drain(self.root, self.db, self.runner, self.api, home=runtime)["failed"], 1)
            run.assert_called_once_with(self.root, state["manifest"], home=runtime)
        attempt, = self.status(key)["history"]
        self.assertEqual((attempt["exit_code"], attempt["ok"], attempt["error"]), (1, False, "terminal fixture"))

    def test_interrupted_qwen_step_is_left_for_manual_retry(self):
        path = self.root / "speech.json"
        path.write_text(json.dumps({"goal": "voice", "id": "speech", "engine": "qwen", "text": "hello"}),
                        encoding="utf-8")
        key = job_queue.add(self.root, self.db, path.name, main.validate)["id"]
        self.runner.kill = "speech"
        with self.assertRaises(Killed):
            self.drain()
        self.assertEqual(self.drain(), {"ok": False, "succeeded": 0, "failed": 1, "retries": 0})
        attempt, = self.status(key)["history"]
        self.assertEqual((attempt["exit_code"], attempt["ok"], attempt["error"]),
                         (-1, False, "Check the interrupted Blender or Qwen process before retry"))

    def test_recover_requires_a_confirmed_prompt_and_uses_the_selected_home(self):
        work = self.root / "current"
        work.mkdir()
        runtime = self.root / "runtime"
        row = {"id": "current", "graphs": []}
        fixture = SimpleNamespace(root=self.root, folder=self.root, current=row, unfinished=[row],
                                  summary=lambda: {"state": "running"}, remaining=Mock(return_value={"steps": []}))
        diagnostic = "^Unconfirmed prompt[.] Check ComfyUI before explicit retry$"
        with patch.object(job_queue, "Run", return_value=fixture) as run, contextlib.redirect_stdout(io.StringIO()) as out:
            path = work / "pass-01.api.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, diagnostic):
                job_queue._recover(self.root, "manifest", self.api, False, runtime)
            self.assertEqual(json.loads(out.getvalue()), {"state": "running"})
            run.assert_called_once_with(self.root, "manifest", home=runtime)
            fixture.current["graphs"].append({})
            with self.assertRaisesRegex(ValueError, diagnostic):
                job_queue._recover(self.root, "manifest", self.api, False, runtime)
            fixture.current["graphs"][0] = {"prompt_id": "fixture"}
            self.api.side_effect = None
            self.api.return_value = {"fixture": {"status": {"status_str": "success"}}}
            with self.assertRaisesRegex(ValueError, "^Check completed prompt fixture before explicit retry$"):
                job_queue._recover(self.root, "manifest", self.api, False, runtime)
            fixture.current["graphs"][0]["seconds"] = .5
            self.assertEqual(job_queue._recover(self.root, "manifest", self.api, False, runtime), {"steps": []})
            self.assertEqual(fixture.remaining.call_args.kwargs["prompt_state"]("fixture"), ("success", None))

    def test_three_jobs_retry_only_unfinished_steps(self):
        a, b, c = (self.add(name) for name in ("a", "b", "c"))
        (self.root / "a.json").write_text("{}")  # the queued snapshot is immutable
        self.runner.fail = "b_flipbook"
        self.assertEqual(self.drain(), {"ok": True, "succeeded": 3, "failed": 0, "retries": 1})
        self.assertEqual([[step["id"] for step in call] for call in self.runner.calls],
                         [["a", "a_flipbook"], ["b", "b_flipbook"], ["b_flipbook"], ["c", "c_flipbook"]])
        self.assertEqual(self.runner.calls[2][0]["input"], "output/artpipe/mock2/b/atlas.json")
        for key in (a, b, c):
            self.assertEqual(self.status(key)["state"], "succeeded")
        history = self.status(b)["history"]
        self.assertEqual([(entry["exit_code"], entry["ok"]) for entry in history],
                         [(9, False), (0, True)])
        for attempt in history:
            self.assertGreaterEqual(attempt["duration"], 0)
            self.assertTrue((self.root / attempt["log"]).is_file())
        self.assertIn("stub failure", (self.root / history[-1]["log"]).read_text())
        self.assertEqual(self.drain()["succeeded"], 0)
        self.assertEqual(len(self.runner.calls), 4)
        self.api.assert_not_called()

    def test_stale_lease_mid_job_and_after_final_checkpoint(self):
        key = self.add("one", retries=0)
        self.runner.kill = "one_flipbook"
        with self.assertRaises(Killed):
            self.drain()
        # Open a new connection as a restarted worker would.
        self.db = self.enterContext(database(self.root, job_queue.SCHEMA))
        with patch.object(job_queue.os, "kill", side_effect=ProcessLookupError):
            row = self.status(key)
            self.assertEqual(row["state"], "running")
            if job_queue.os.name == "posix":
                self.assertTrue(row["stale"])
        record = Run(self.root, row["history"][0]["manifest"], home=self.root)
        with self.assertRaises(ValueError):
            record.remaining()  # ordinary recover cannot take over a running job
        self.assertEqual(self.drain()["succeeded"], 1)
        self.assertEqual([s["id"] for s in self.runner.calls[-1]], ["one_flipbook"])
        self.assertEqual(record.state["state"], "running")
        self.assertEqual(self.status(key)["history"][0]["exit_code"], -1)
        self.assertEqual(self.status(key)["history"][0]["error"], "Worker interrupted")
        other = self.add("two")
        self.runner.kill = "after"
        with self.assertRaises(Killed):
            self.drain()
        self.assertEqual(self.drain()["succeeded"], 1)
        self.assertEqual(self.status(other)["attempts"], 1)
        self.assertEqual(len(self.runner.calls), 3)
        self.assertEqual(self.drain()["succeeded"], 0)

    def test_status_keeps_running_job_visible_and_cancel_leaves_it_alone(self):
        active = self.add("active")
        waiting = self.add("waiting")
        self.runner.kill = "active"
        with self.assertRaises(Killed):
            self.drain()
        summary = job_queue.status(self.db, limit=1)
        self.assertEqual([job["id"] for job in summary["jobs"]], [active])
        self.assertEqual(summary["counts"], {"running": 1, "queued": 1})
        with self.assertRaises(ValueError):
            job_queue.cancel(self.db, active)
        job_queue.cancel(self.db, waiting)
        self.assertEqual(self.drain()["succeeded"], 1)
        self.assertEqual(self.status(waiting)["state"], "cancelled")

    def test_cancel_manual_retry_and_hard_cap(self):
        key = self.add("a")
        with self.assertRaisesRegex(ValueError, "already queued"):
            self.add("a")
        job_queue.cancel(self.db, key)
        self.assertEqual(self.status(key)["state"], "cancelled")
        with self.assertRaises(ValueError):
            self.add("b", retries=job_queue.MAX_RETRIES + 1)
        b = self.add("b", retries=0)
        self.runner = Mock(return_value=(0, {"ok": False}))
        self.assertFalse(self.drain()["ok"])
        self.assertEqual(self.status(b)["state"], "failed")
        self.runner.return_value = (1, {"ok": True})
        for _ in range(job_queue.MAX_RETRIES):
            job_queue.retry(self.db, b)
            self.assertFalse(self.drain()["ok"])
        self.assertEqual(self.runner.call_count, job_queue.MAX_RETRIES + 1)
        with self.assertRaises(ValueError):
            job_queue.retry(self.db, b)
        self.assertEqual(self.status(key)["attempts"], 0)

    def test_retry_names_the_other_active_entry_for_the_same_saved_job(self):
        first = self.add("a", retries=0)
        self.runner = Mock(return_value=(1, {"ok": False, "error": "fixture failed"}))
        self.assertFalse(self.drain()["ok"])
        second = self.add("a", retries=0)
        with self.assertRaisesRegex(ValueError, f"Job already queued as {second}"):
            job_queue.retry(self.db, first)
        self.assertEqual(self.status(first)["state"], "failed")
        self.assertEqual(self.status(second)["state"], "queued")
        job_queue.cancel(self.db, second)
        self.assertEqual(job_queue.retry(self.db, first)["state"], "queued")

    def test_what_someone_cancelled_is_not_started_again(self):
        import broker_runner

        def told(doc, *, on_start):
            return 1, {"ok": False, "error": "Prompt 1 cancelled", "cancelled": True}

        def raised(doc, *, on_start):
            raise broker_runner.Cancelled("Queue job 1 cancelled")
        for number, runner in enumerate((told, raised)):
            with self.subTest(runner=runner.__name__):
                key = self.add(f"stop{number}", retries=3)
                job_queue.drain(self.root, self.db, runner, self.api)
                self.assertEqual((self.status(key)["state"], self.status(key)["attempts"]), ("failed", 1))

    def test_a_prompt_stopped_in_comfyui_waits_for_a_manual_retry(self):
        key = self.add("stopped", retries=1)
        self.runner.fail, self.runner.prompt = "stopped", "prompt-1"
        self.api.side_effect = None
        self.api.return_value = {"prompt-1": {"status": {"status_str": "error", "messages": [["execution_interrupted", {"node_id": "5"}]]}}}
        self.drain()
        self.assertEqual((self.status(key)["state"], len(self.runner.calls)), ("failed", 1))

    def test_no_resubmit_over_an_unresolved_prompt(self):
        key = self.add("a")
        self.runner.fail = "a"
        self.runner.prompt = "example"
        self.api = Mock(return_value={})
        self.assertFalse(self.drain()["ok"])
        self.assertEqual(len(self.runner.calls), 1)
        self.api.assert_called_once_with("/history/example")
        self.assertIn("Unresolved prompt", self.status(key)["history"][-1]["error"])
        self.api.return_value = {"example": {"status": {"status_str": "error"}}}
        job_queue.retry(self.db, key)
        self.assertTrue(self.drain()["ok"])
        self.assertEqual(len(self.runner.calls), 2)

    def test_retry_does_not_resubmit_successful_or_running_prompts(self):
        for index, state in enumerate(("success", "running", "pending")):
            with self.subTest(state=state):
                name = f"job{index}"
                key = self.add(name, retries=0)
                self.runner.fail = name
                self.runner.prompt = name
                self.api = Mock(return_value={name: {"status": {"status_str": state}}})
                self.assertFalse(self.drain()["ok"])
                before = len(self.runner.calls)
                job_queue.retry(self.db, key)
                self.assertFalse(self.drain()["ok"])
                self.assertEqual(len(self.runner.calls), before)
                self.api.assert_called_once_with("/history/" + name)

    def test_interrupted_external_step_requires_manual_retry(self):
        path = self.root / "job.json"
        path.write_text(json.dumps({"goal": "lathe", "id": "flask", "profile": [[0, 0.2], [1, 0.2]]}))
        key = job_queue.add(self.root, self.db, path.name, main.validate)["id"]
        self.runner.kill = "flask"
        with self.assertRaises(Killed):
            self.drain()
        self.assertFalse(self.drain()["ok"])
        self.assertEqual(len(self.runner.calls), 1)
        self.assertIn("Blender", self.status(key)["history"][0]["error"])
        job_queue.retry(self.db, key)
        self.assertTrue(self.drain()["ok"])

    def test_other_blender_steps_wait_for_manual_retry(self):
        jobs = [
            [{"kind": "vfx3d", "id": "effect"}],
            [{"kind": "lathe", "id": "source", "profile": [[0, 0.2], [1, 0.2]]}, {"kind": "meshprep", "input": "@source", "id": "low"}],
        ]
        for steps in jobs:
            with self.subTest(kind=steps[-1]["kind"]):
                path = self.root / (steps[-1]["id"] + ".json")
                path.write_text(json.dumps({"steps": steps}))
                key = job_queue.add(self.root, self.db, path.name, main.validate)["id"]
                self.runner.kill = steps[-1]["id"]
                with self.assertRaises(Killed):
                    self.drain()
                self.assertFalse(self.drain()["ok"])
                self.assertEqual(self.status(key)["attempts"], 1)
                self.assertIn("Blender", self.status(key)["history"][0]["error"])

    def test_recovery_failure_never_replays_the_original_job(self):
        key = self.add("a", retries=0)
        self.runner.fail = "a_flipbook"
        self.assertFalse(self.drain()["ok"])
        source = self.root / "output/artpipe/mock1/a/atlas.json"
        source.write_text("changed")
        job_queue.retry(self.db, key)
        self.assertFalse(self.drain()["ok"])
        self.assertEqual(len(self.runner.calls), 1)
        source.write_text("{}")
        job_queue.retry(self.db, key)
        self.assertTrue(self.drain()["ok"])
        self.assertEqual([s["id"] for s in self.runner.calls[-1]], ["a_flipbook"])

    def test_cli_plan_queue_run_and_catalog_share_the_same_manifest(self):
        def invoke(*args):
            with patch.object(sys, "argv", ["art", *args]):
                return main.main()

        def fake_cpu(step, dest, resolve, render):
            print("mock progress")
            result = dest / "atlas.json"
            result.write_text("{}")
            return result

        stdout, stderr = io.StringIO(), io.StringIO()
        home = self.root / "shared"
        with patch.multiple(main, ROOT=self.root, OUT=home / "output/artpipe", api=self.api), \
                patch("execution.fingerprint", return_value={"fixture": "0" * 64}), \
                patch("host_info._physical_ram_mib", return_value=32768), \
                patch.dict(main.ROUTE, particles="fake_cpu", flipbook="fake_cpu"), \
                patch.dict(sys.modules, fake_cpu=SimpleNamespace(fake_cpu=fake_cpu)), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            brief = {"goal": "fx", "preset": "burst", "seed": 0}
            path = invoke("plan", json.dumps(brief), "--save", "take")["job"]
            self.assertTrue((home / path).is_file())
            key = invoke("queue", "add", path)["id"]
            with self.assertRaisesRegex(ValueError, "already queued"):
                invoke("queue", "add", "take")
            self.assertEqual(invoke("queue", "run")["succeeded"], 1)
            attempt = invoke("queue", "status", str(key))["jobs"][0]["history"][0]
            self.assertTrue((home / attempt["manifest"]).is_file())
            self.assertFalse((self.root / attempt["manifest"]).exists())
            self.assertIn("mock progress", (self.root / attempt["log"]).read_text())
            import broker
            cpu = broker.Broker(home, device="cpu")
            self.addCleanup(cpu.close)
            self.assertEqual([row["state"] for row in cpu.list(history=True)], ["succeeded", "succeeded"])
            self.assertEqual(invoke("catalog", "index")["indexed"], 2)
            results = invoke("catalog", "query", "--goal", "fx", "--kind", "flipbook")
            asset = invoke("catalog", "show", results["assets"][0]["id"])["asset"]
            self.assertEqual(asset["brief"], brief)
            self.assertEqual(asset["manifest"], attempt["manifest"])
            self.assertIn("promote", invoke("describe", "catalog")["catalog"])
            with self.assertRaises(ValueError):
                invoke("queue", "status", "--limit", "invalid")
        self.assertEqual((stdout.getvalue(), stderr.getvalue()), ("", ""))
        self.api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
