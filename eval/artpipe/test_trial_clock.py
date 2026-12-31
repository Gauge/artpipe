"""A trial's deadline excludes only the times its foreground runs await admission."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe/acceptance")]
from main import run_status
from runs import Run
from trial_clock import WorkClock


def shell_event(background=False):
    return event("assistant", {"type": "tool_use", "id": "call", "name": "run_shell_command",
                               "input": {"command": "cd /project && ./art run take", "is_background": background}})


def event(role, content):
    return (json.dumps({"type": role, "message": {"content": [content]}}) + "\n").encode()


class TrialTiming(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run_id = "20261223T100000Z-0123abcd"
        self.run_path = self.root / "output/artpipe" / self.run_id / "manifest.json"
        self.run_path.parent.mkdir(parents=True)
        self.trace = self.root / "runs.jsonl"
        self.trace.write_text(json.dumps({"manifest": str(self.run_path), "overlap_cpu": False}) + "\n")
        self.manifest("running")
        self.db = self.root / "data/artpipe/broker.sqlite3"
        self.db.parent.mkdir(parents=True)
        with sqlite3.connect(self.db) as database:
            database.execute("CREATE TABLE jobs (seq INTEGER PRIMARY KEY, job TEXT, id TEXT, state TEXT)")
            database.executemany("INSERT INTO jobs(job, id, state) VALUES (?, ?, ?)", (
                (json.dumps({"step_scope": "another-run/draw"}), "another-ticket", "queued"),
                (json.dumps({"step_scope": self.run_id + "/draw"}), "ours", "queued"),
            ))

    def manifest(self, state):
        name = self.run_path.relative_to(self.root).as_posix()
        self.run_path.write_text(json.dumps({
            "state": state, "id": self.run_id, "manifest": name, "job": {"steps": [{"id": "draw", "kind": "image"}]},
            "steps": [{"id": "draw", "state": state, "graphs": [{"queue_id": "ours", "prompt_id": "prompt"}]}],
        }))

    def test_work_clock_pauses_for_the_foreground_ticket_only(self):
        clock = WorkClock(self.trace, self.root)
        stdout = shell_event()
        clock(1, b"")
        clock(2, stdout)
        spent = clock(302, stdout)
        self.assertEqual(spent, 1.5)
        with sqlite3.connect(self.db) as database:
            database.execute("UPDATE jobs SET state='running' WHERE id='ours'")
        clock(303, stdout)
        self.assertEqual(clock(306, stdout), 5)
        self.assertEqual(clock.queue_seconds, 301)

    def test_background_wait_keeps_the_caller_clock_and_records_next_command(self):
        clock = WorkClock(self.trace, self.root)
        stdout = shell_event(background=True)
        clock(1, stdout)
        done = event("user", {"type": "tool_result", "tool_use_id": "call"})
        self.assertEqual(clock(8, stdout + done), 8)
        pending = clock.pending()
        self.assertEqual([(row["state"], row["next"]) for row in pending],
                         [("queued", f"./art status {self.run_id}")])

    def test_status_points_to_the_same_run_until_it_can_be_collected(self):
        args = SimpleNamespace(outputs=False, full=False, max_bytes=1000)
        record = Run(self.root, self.run_id, self.root)
        later = {"id": "later-in-this-step", "state": "queued"}
        initial = {"id": "ours", "state": "succeeded"}
        queued = run_status(record, args, {record.queue_scope(): later, "ours": initial})
        self.assertEqual((queued["state"], queued["queue"], queued["next"]),
                         ("queued", later, f"./art status {self.run_id} --wait"))
        self.manifest("waiting")
        record = Run(self.root, self.run_id, self.root)
        with patch("main.comfy_triage.triage", return_value={"prompt_status": "running"}):
            running = run_status(record, args, {})
        self.assertEqual((running["state"], running["next"]), ("waiting", f"./art status {self.run_id} --wait"))
        with patch("main.comfy_triage.triage", return_value={"prompt_status": "success"}):
            ready = run_status(record, args, {})
        self.assertEqual((ready["state"], ready["next"]), ("ready", ready["collect"]))


if __name__ == "__main__":
    unittest.main()
