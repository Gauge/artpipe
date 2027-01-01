"""The short window of a live ComfyUI switch: queues held, servers stopped, and always up again."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import comfy_env as env
import comfy_server
import comfy_window as window
import qwen_env
from broker import Broker
from render_lock import file_lock

SERVERS = [{"port": 8188, "pid": 1, "profile": "default", "idle_timeout": 0, "device": "cuda:0"},
           {"port": 8190, "pid": 2, "profile": "default", "idle_timeout": 0, "device": "cuda:1"}]


class HoldTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.cards = [self.root / "data/artpipe", self.root / "data/artpipe/cuda-1"]
        for number, card in enumerate(self.cards):
            with patch.dict(os.environ, ARTPIPE_GPU_DEVICE=f"cuda:{number}"):
                self.assertEqual(Broker(self.root, server=Mock(PORT=8188)).folder, card)
        self.events = []
        for name, value in (("survey", lambda root: SERVERS), ("torch_users", lambda root, but=(): []), ("REST", .02), ("_say", Mock()),
                            ("_prompts", lambda servers: [])):
            mock = patch.object(window, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        for name in ("stop", "start"):
            mock = patch.object(window.Window, name, lambda _self, *a, name=name: self.events.append(name) or [])
            mock.start()
            self.addCleanup(mock.stop)

    def free(self, card):
        try:
            with file_lock(card / "render.lock", blocking=False):
                return True
        except BlockingIOError:
            return False

    def test_both_queues_are_held_and_the_servers_come_back(self):
        with window.hold(self.root) as opened:
            self.assertEqual([self.free(card) for card in self.cards], [False, False])
            self.assertEqual(os.environ[window.HELD], "1")
        self.assertEqual(self.events, ["stop", "start"])
        self.assertNotIn(window.HELD, os.environ)
        self.assertEqual([self.free(card) for card in self.cards], [True, True])
        self.assertIn("seconds", opened.times)

    def test_an_error_inside_still_starts_the_servers(self):
        with self.assertRaisesRegex(ValueError, "switch failed"), window.hold(self.root):
            raise ValueError("switch failed")
        self.assertEqual(self.events, ["stop", "start"])

    def test_a_stop_request_starts_the_servers_before_leaving(self):
        with self.assertRaises(SystemExit), window.hold(self.root):
            signal.raise_signal(signal.SIGTERM)
        self.assertEqual(self.events, ["stop", "start"])

    def test_a_running_step_ends_first_and_a_long_one_gives_the_other_card_back(self):
        taken, let_go, seen = threading.Event(), threading.Event(), []
        now = [1.0]

        def step():
            with file_lock(self.cards[1] / "render.lock"):
                taken.set()
                let_go.wait()

        def advance(seconds):
            now[0] += seconds

        worker = threading.Thread(target=step)
        worker.start()
        try:
            self.assertTrue(taken.wait(5))
            clock = SimpleNamespace(monotonic=lambda: now[0], sleep=advance)
            with (patch.object(window, "time", clock),
                  self.assertRaisesRegex(window.Busy, "still runs on cuda-1.*Nothing was changed"),
                  window.hold(self.root, patience=.05, limit=.15)):
                self.fail("the card was busy")
            self.assertEqual((self.events, self.free(self.cards[0])), ([], True))

            def finish_on_wait(seconds):
                advance(seconds)
                if not let_go.is_set():
                    seen.append("step ended")
                    let_go.set()
                    worker.join()

            clock.sleep = finish_on_wait
            with patch.object(window, "time", clock), window.hold(self.root, patience=5):
                self.assertEqual(seen, ["step ended"])
        finally:
            let_go.set()
            worker.join()

    def test_a_prompt_sent_past_the_queue_is_waited_for(self):
        answers = [[8190], [8190], []]
        now = [1.0]
        def advance(seconds):
            now[0] += seconds
        self.enterContext(patch.object(window, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=advance)))
        with patch.object(window, "_prompts", lambda servers: answers.pop(0)), window.hold(self.root):
            self.assertEqual((answers, self.events), ([], ["stop"]))
        with patch.object(window, "_prompts", lambda servers: [8190]), \
                self.assertRaisesRegex(window.Busy, r"works on a prompt: \[8190\]"), window.hold(self.root, patience=.05, limit=.1):
            self.fail("the server was busy")

    def job(self, process):
        path = self.cards[0] / "broker.sqlite3"
        with window.closing(window.sqlite3.connect(path)) as db:
            db.execute("DELETE FROM jobs")
            db.execute("INSERT INTO jobs(id,job,state,process,usage) VALUES('a','{}','leased',?,'{}')", (json.dumps(process),))
            db.commit()

    def test_the_record_of_a_killed_worker_does_not_block(self):
        from broker import owner
        self.job(owner())
        self.assertEqual(window._active(self.cards[0]), 1)
        self.job({**owner(), "birth": "1", "pid": 2**22 + 5})
        self.assertEqual(window._active(self.cards[0]), 0)

    def test_a_process_with_the_installed_pytorch_blocks(self):
        with patch.object(window, "torch_users", lambda root, but=(): [77]), \
                self.assertRaisesRegex(window.Busy, r"use the installed PyTorch: \[77\]"), window.hold(self.root, limit=0):
            self.fail("the files were in use")


class ServerTests(unittest.TestCase):
    def test_a_server_beside_the_shared_one_starts_in_a_unit_of_its_own_and_without_the_hold(self):
        opened = window.Window(Path("/home-of-art"), SERVERS)
        with patch.dict(os.environ, {window.HELD: "1", "ARTPIPE_ML_PYTHON": "x", "COMFY_PORT": "1"}), \
                patch.object(window, "_service", return_value=True):
            shared, _ = opened._command(SERVERS[0], opened._env(SERVERS[0]))
            other, _ = opened._command(SERVERS[1], opened._env(SERVERS[1]))
            variables = opened._env(SERVERS[1])
        self.assertNotIn(window.HELD, variables)
        self.assertNotIn("ARTPIPE_ML_PYTHON", variables)
        self.assertNotIn("systemd-run", shared)
        self.assertEqual(other[:2], ["systemd-run", "--user"])
        self.assertIn("--setenv=ARTPIPE_GPU_DEVICE=cuda:1", other)
        self.assertIn("--setenv=COMFY_PORT=8190", other)
        self.assertEqual(other[other.index("comfy"):][:4], ["comfy", "start", "--profile", "default"])

    def test_a_server_with_flags_of_a_job_is_refused_before_anything_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "output").mkdir()
            import psutil
            me = psutil.Process()
            record = {"pid": me.pid, "created": me.create_time(), "profile": "default", "flags": [], "idle_timeout": 7}
            (root / "output/comfyui-8190.lock").write_text(json.dumps(record))
            self.assertEqual([(r["port"], r["idle_timeout"]) for r in window.survey(root)], [(8190, 7)])
            (root / "output/comfyui-8190.lock").write_text(json.dumps({**record, "flags": ["--cache-lru", "3"]}))
            with self.assertRaisesRegex(ValueError, "port 8190 runs with flags of a job"):
                window.survey(root)

    def test_stop_needs_no_second_lock_from_the_one_who_holds_it(self):
        with patch.object(comfy_server, "LOCAL", True), patch.object(comfy_server, "_stop_idle", return_value={"ok": True}) as idle, \
                patch.object(comfy_server, "idle_render_lock", side_effect=BlockingIOError):
            self.assertFalse(comfy_server.stop()["ok"])
            idle.assert_not_called()
            with patch.dict(os.environ, {window.HELD: "1"}):
                self.assertTrue(comfy_server.stop()["ok"])


class LiveSwitchTests(unittest.TestCase):
    def test_a_new_build_that_does_not_come_up_brings_the_old_one_back_in_the_same_window(self):
        for failed in ([], ["port 8188: PyTorch 1 instead of 2"]):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as folder:
                order, opened = [], SimpleNamespace(times={"seconds": 1}, servers=SERVERS)
                opened.start = lambda torch: order.append(f"start {torch}") or failed
                opened.stop = lambda: order.append("stop")

                @contextmanager
                def hold(root):
                    order.append("held")
                    yield opened
                    order.append("released")
                (Path(folder) / env.STATE).mkdir(parents=True)
                with patch.object(window, "hold", hold), patch.object(env, "_freeze", return_value="a==1\ntorch==2\n"), \
                        patch.object(env, "_apply", side_effect=lambda *a: order.append("switch") or Path("snap")), \
                        patch.object(env, "_restore", side_effect=lambda *a: order.append("restore")):
                    result = env._apply_live(Path(folder), {}, "", {}, Path(folder))
                back = ["stop", "restore"] if failed else []
                self.assertEqual(order, ["held", "switch", "start 2", *back, "released"])
                self.assertEqual((result.get("applied", False), result.get("restored")), (not failed, "snap" if failed else None))

    def test_a_way_back_without_its_voice_tools_is_found_before_the_window(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / env.STATE).mkdir(parents=True)
            (root / qwen_env.POINTER).write_text(json.dumps({"id": "0" * 64}))
            with patch.object(env, "_freeze", return_value="torch==2\n"), patch.object(window, "hold") as hold, \
                    self.assertRaisesRegex(ValueError, "Missing pinned Qwen tools"):
                env._apply_live(root, {}, "", {}, root)
            hold.assert_not_called()


if __name__ == "__main__":
    unittest.main()
