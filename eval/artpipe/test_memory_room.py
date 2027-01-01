"""Exercise the command prefix against real child processes and private queue files."""

import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import art_config  # noqa: E402
import broker  # noqa: E402
import broker_runner  # noqa: E402
import memory_room  # noqa: E402


@unittest.skipUnless(sys.platform == "linux", "room supervises Linux process trees")
class Room(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env = {**os.environ, "ARTPIPE_HOME": str(self.home), "PYTHONPATH": str(ROOT / "tools/artpipe")}
        self.env.pop(broker_runner.CPU_ROOM, None)
        art_config.store(["ram_headroom_mib=1"], home=self.home)
        self.queue = broker.Broker(self.home, device="cpu")
        self.addCleanup(self.queue.close)

    def launch(self, code, *, size="small", tool="fixture"):
        process = subprocess.Popen([sys.executable, str(ROOT / "room"), "--ram-mib", "128", "--size", size,
                                    "--tool", tool, "--", sys.executable, "-c", code],
                                   cwd=self.home, env=self.env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def close():
            if process.poll() is None:
                process.terminate()
            process.communicate(timeout=8)

        self.addCleanup(close)
        return process

    def until(self, ready):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if value := ready():
                return value
            time.sleep(.025)
        self.fail("fixture process did not reach its checkpoint")

    def test_wait_line_and_nested_cpu_step_share_one_room(self):
        self.queue.submit({"resources": {"ram_mib": 128}})
        hold = self.queue.claim("fixture", None, [])
        self.assertIsNotNone(hold)
        program = self.launch("import broker_runner, os; "
                              "ctx = broker_runner.cpu({'model':'inner'}, 2); "
                              "print(ctx.__enter__()[0]['id'] == os.environ[broker_runner.CPU_ROOM]); "
                              "ctx.__exit__(None, None, None)")
        readable, _, _ = select.select([program.stderr], [], [], 8)
        self.assertTrue(readable)
        line = program.stderr.readline()
        self.assertIn("room: fixture: waiting", line)
        self.assertIsNone(program.poll())
        self.queue.finish(hold, {"ok": True})
        stdout, stderr = program.communicate(timeout=8)
        self.assertEqual((program.returncode, stdout.strip()), (0, "True"), stderr)
        self.assertEqual(stderr, "")
        self.assertEqual(len(self.queue.list(history=True)), 2)

    def test_peak_for_same_tool_and_size_replaces_the_next_guess(self):
        program = self.launch("import time; data = bytearray(20 * 2**20); time.sleep(.4)")
        stdout, stderr = program.communicate(timeout=8)
        self.assertEqual((program.returncode, stdout), (0, ""), stderr)
        row, = self.queue.list(history=True)
        self.assertGreaterEqual(row["result"]["host_ram_peak_mib"], 20)
        for size, corrected in (("small", True), ("large", False)):
            job = memory_room.work([sys.executable, "-c", ""], "fixture", size, 512)
            ticket = self.queue.submit(dict(job, transient=True))
            amount = self.queue.status(ticket)["job"]["resources"]["ram_mib"]
            self.assertEqual(amount < 512, corrected)
            self.queue.cancel(ticket)

    def test_room_holds_ticket_after_main_program_exits(self):
        child = ("from pathlib import Path; import time; "
                 "Path('ready').touch(); "
                 "exec('while not Path(\"leave\").exists(): time.sleep(.02)')")
        program = self.launch(f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}], "
                              "start_new_session=True); sys.exit(7)")
        self.until((self.home / "ready").exists)
        self.assertIsNone(program.poll())
        row, = self.queue.list()
        self.assertEqual(row["state"], "running")
        (self.home / "leave").touch()
        program.communicate(timeout=8)
        self.assertEqual(program.returncode, 7)
        row, = self.queue.list(history=True)
        self.assertEqual((row["state"], row["result"]["program_exit"]), ("failed", 7))

    def test_signal_reaches_only_the_owned_tree(self):
        code = ("from pathlib import Path; import signal; "
                "signal.signal(signal.SIGTERM, lambda *_: (Path('ended').touch(), exit(0))); "
                "Path('ready').touch(); signal.pause()")
        program = self.launch(code)
        self.until((self.home / "ready").exists)
        program.send_signal(signal.SIGTERM)
        program.communicate(timeout=8)
        self.assertEqual(program.returncode, 128 + signal.SIGTERM)
        self.assertTrue((self.home / "ended").exists())

    def test_killed_room_keeps_its_claim_until_the_detached_child_is_gone(self):
        import psutil

        child = ("from pathlib import Path; import os, signal, time\n"
                 "def stop(*_):\n"
                 "    Path('stopping').touch()\n"
                 "    while not Path('release-stop').exists(): time.sleep(.02)\n"
                 "    raise SystemExit(0)\n"
                 "signal.signal(signal.SIGTERM, stop)\n"
                 "Path('child-tmp').write_text(str(os.getpid()))\n"
                 "Path('child-tmp').replace('child')\n"
                 "signal.pause()")
        program = self.launch(f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}], "
                              "start_new_session=True)")
        marker = self.home / "child"
        self.until(lambda: marker.exists() and marker.read_text())
        process = psutil.Process(int(marker.read_text()))

        def cleanup():
            if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                process.kill()
        self.addCleanup(cleanup)

        first, = self.queue.list()
        program.kill()
        program.wait(timeout=5)
        next_key = self.queue.submit({"resources": {"ram_mib": 128}})
        lease = self.queue.claim("fixture", None, [])
        if lease:
            self.queue.finish(lease, {"ok": True})
        self.assertIsNone(lease)
        self.until((self.home / "stopping").exists)
        self.assertTrue(process.is_running())
        (self.home / "release-stop").touch()
        self.until(lambda: not process.is_running() or process.status() == psutil.STATUS_ZOMBIE)
        next_lease = self.until(lambda: self.queue.claim("fixture", None, []))
        self.assertEqual(next_lease["id"], next_key)
        self.assertEqual(self.queue.status(first["id"])["state"], "failed")
        self.queue.finish(next_lease, {"ok": True})

    def test_thread_configuration_is_part_of_a_room_memory_profile(self):
        args = ([sys.executable, "-c", "pass"], "fixture", "small", 128)
        with patch.dict(os.environ, OMP_NUM_THREADS="1"):
            single = memory_room.work(*args)
        with patch.dict(os.environ, OMP_NUM_THREADS="2"):
            double = memory_room.work(*args)
        self.assertNotEqual(single["cpu_work"], double["cpu_work"])
