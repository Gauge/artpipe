"""Offline checks for diagnostics on a ticket that stays short of card memory."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import broker
import broker_runner
import gpu_wait
import main
from runs import Run

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(patch("host_info._physical_ram_mib", return_value=64000))


class GPUWaitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_id = "20261223T100000Z-0123abcd"
        self.scope = self.run_id + "/look"
        self.now = 100
        self.queue = broker.Broker(self.root, clock=lambda: self.now)
        self.key = self.queue.submit({"model": "fixture", "step_scope": self.scope,
                                      "resources": {"vram_mib": 8200, "hard_limit": True}})
        self.job = {"id": "look", "kind": "lookreview", "device": "cuda"}
        self.facts = {"id": self.key, "required_vram_mib": 8200, "free_vram_mib": 3900}
        self.room = {"total_vram_mib": 16000, "free_vram_mib": 3900, "available_vram_mib": 4000}

    def claim(self):
        return self.queue.claim({"name": "run", "job_id": self.key}, self.room, {})

    def positions(self):
        with patch("broker.time.time", return_value=self.now):
            return broker.positions(self.root, [self.key])

    def test_status_preserves_blocking_start_and_uses_the_latest_memory_reading(self):
        self.now = 120
        self.assertIsNone(self.claim())
        self.now = 179
        self.assertNotIn("vram_wait", self.positions()[self.key])
        self.room["free_vram_mib"] = 3800
        self.now = 180
        self.assertIsNone(self.claim())
        positions = self.positions()
        self.assertEqual(positions[self.key]["vram_wait"], {**self.facts, "free_vram_mib": 3800})

        path = self.root / "output/artpipe" / self.run_id / "manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            "id": self.run_id, "state": "running", "manifest": path.relative_to(self.root).as_posix(),
            "job": {"steps": [self.job]},
            "steps": [{"id": "look", "state": "running", "graphs": [{"queue_id": self.key}]}],
        }))
        record = Run(self.root, self.run_id, self.root)
        with patch.object(gpu_wait, "memory_user", return_value="editor PID 4242 uses 6000 MiB"):
            result = main.run_status(record, SimpleNamespace(outputs=False, full=False, max_bytes=2048), positions)
        self.assertEqual(result["state"], "queued")
        self.assertEqual(result["next"], f"./art queue cancel {self.key}")
        self.assertEqual(result["warning"],
                         f"GPU needs 8200 MiB, free 3800 MiB, editor PID 4242 uses 6000 MiB. "
                         f"./art queue cancel {self.key}. After exit: ./art retry {self.run_id} --device cpu")
        self.assertTrue(self.queue.queued(self.key))
        self.room.update(free_vram_mib=10000, available_vram_mib=10000)
        lease = self.claim()
        self.assertNotIn("vram_wait", self.positions()[self.key])
        self.queue.finish(lease, {"ok": True})

    def test_run_progress_observes_a_child_scope_and_reports_once(self):
        self.assertIsNone(self.claim())
        self.now = 160
        stopped = Mock()
        stopped.wait.side_effect = [False, False, True]
        stopped.is_set.return_value = False
        event = Mock()

        class ImmediateThread:
            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                self.target()

            def join(self):
                pass

        with (patch("broker.time.time", return_value=self.now),
              patch("gpu_wait.threading.Event", return_value=stopped),
              patch("gpu_wait.threading.Thread", ImmediateThread),
              patch.object(gpu_wait, "memory_user", return_value=None)):
            with gpu_wait.watch(self.root, self.run_id, [{"id": "look", "kind": "image"}], event):
                pass
        self.assertEqual([call.args[0] for call in stopped.wait.call_args_list], [60, 5, 5])
        event.assert_called_once_with(warning=f"GPU needs 8200 MiB, free 3900 MiB. ./art queue cancel {self.key}")
        self.assertTrue(self.queue.queued(self.key))

    def test_retry_changes_only_the_current_step_when_cpu_is_explicit(self):
        other = {"kind": "image", "id": "draw"}
        record = MagicMock(current={"id": "look"})
        pending = {"steps": [self.job.copy(), other]}
        record.remaining.return_value = pending
        with (patch.object(main, "Run", return_value=record), patch.object(main, "run", return_value={"ok": True}) as run,
              patch.object(sys, "argv", ["art", "retry", self.run_id, "--device", "cpu"])):
            main.main()
        self.assertEqual(run.call_args.args[0]["steps"], [{**self.job, "device": "cpu"}, other])
        self.assertEqual(run.call_args.kwargs["previous"], record)

    def test_memory_user_reports_a_driver_pid_without_exposing_the_executable_path(self):
        with (patch.object(gpu_wait.gpu_admission, "physical_sample", return_value={"device": "GPU-one"}),
              patch.object(gpu_wait.subprocess, "check_output", return_value=(
                  '5, /example/bin/worker, 400\n8, /example/bin/editor, 2140\n9, unsupported, [N/A]\n'))):
            self.assertEqual(gpu_wait.memory_user(self.root), "editor PID 8 uses 2140 MiB")

    def test_queue_status_names_the_waiting_programs_using_vram(self):
        self.assertIsNone(self.claim())
        programs = {
            "8189": b"python\0/private/sandbox/comfyui/main.py\0--port\08189\0",
            "111": b"python\0/private/tools/artpipe/main.py\0inspect\0/private/image.png\0",
            "222": b"/private/art\0inspect\0",
        }
        with (patch.object(broker_runner, "Broker", return_value=self.queue),
              patch.object(gpu_wait.gpu_admission, "physical_sample", return_value={"device": "GPU-one"}),
              patch.object(gpu_wait.subprocess, "check_output",
                           return_value="8189, python, 1192\n111, python, 260\n222, python, 260\n"),
              patch.object(Path, "read_bytes", lambda path: programs[path.parent.name])):
            result = broker_runner.command(SimpleNamespace(action="status", id=self.key), None)
        self.assertEqual(result["warning"],
                         f"GPU needs 8200 MiB, free 3900 MiB, ComfyUI sandbox on 8189 PID 8189 uses 1192 MiB; "
                         f"art inspect PID 222 uses 260 MiB; art inspect PID 111 uses 260 MiB. "
                         f"./art queue cancel {self.key}")


if __name__ == "__main__":
    unittest.main()
