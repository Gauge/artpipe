"""A test reaches no real server and starts no job in the installation, however it was started."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import item_draw  # noqa: E402
import no_servers  # noqa: E402
import paths  # noqa: E402


class NoServersTests(unittest.TestCase):
    def test_only_a_stand_in_of_this_computer_is_reached(self):
        for port in (8188, 8190, 18080):
            for name in ("connect", "connect_ex"):
                with self.subTest(port=port, name=name), socket.socket() as s, self.assertRaisesRegex(ConnectionRefusedError, "Tests reach no real server"):
                    getattr(s, name)(("127.0.0.1", port))
        with socket.create_server(("127.0.0.1", 0)) as server, socket.create_connection(server.getsockname(), timeout=5):
            pass
        self.assertFalse(no_servers.allowed(("192.0.2.1", 40000)))
        self.assertTrue(no_servers.allowed("/tmp/worker.sock"))
        with mock.patch.dict(os.environ, ARTPIPE_TEST_COMFY_PORT="8299"):
            self.assertTrue(no_servers.allowed(("127.0.0.1", 8299)))
            self.assertFalse(no_servers.allowed(("127.0.0.1", 8188)))
            self.assertFalse(no_servers.allowed(("192.0.2.1", 8299)))      # that port of this computer, not of another

    def test_a_cleared_environment_does_not_open_the_lock(self):
        code = "import json, os, sys; import paths, no_servers; print(json.dumps([os.environ.get(no_servers.MARK), no_servers._home()]))"
        home = os.environ[no_servers.MARK]
        lib = {"PYTHONPATH": str(ROOT / "tools/artpipe")}
        with mock.patch.dict(os.environ, lib, clear=True):
            with socket.socket() as s, self.assertRaisesRegex(ConnectionRefusedError, f"unset {no_servers.MARK}"):
                s.connect(("127.0.0.1", 8188))
            for env in (dict(lib), None):
                done = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
                self.assertEqual(json.loads(done.stdout), [home, home], done.stderr)

    def test_a_program_is_told_from_a_test(self):
        def says(name=None, file=None):
            return no_servers.started_by_tests(SimpleNamespace(__spec__=name and SimpleNamespace(name=name), __file__=file), ROOT)

        self.assertTrue(says("unittest.__main__", "/usr/lib/unittest/__main__.py"))
        self.assertTrue(says("pytest.__main__"))
        self.assertTrue(says(file=__file__))
        self.assertFalse(says(file="/home/someone/test_picture.py"))      # a script of a user
        self.assertFalse(says(file=str(ROOT / "art.py")))
        self.assertFalse(says())

    def test_a_command_that_a_test_starts_runs_no_job_in_the_installation(self):
        self.assertTrue(os.environ.get(no_servers.MARK))
        env = {**os.environ, "ARTPIPE_HOME": os.environ[no_servers.MARK]}
        job = json.dumps({"kind": "image", "id": "a", "seed": 1, "prompt": "A red ball"})
        for command in (("run", job), ("make", "image"), ("run", "--detach", job), ("comfy", "start"), ("comfy", "stop")):
            done = subprocess.run([sys.executable, "-B", str(ROOT / "art.py"), *command], env=env, capture_output=True, text=True)
            said = json.loads(done.stdout.strip().splitlines()[-1])
            self.assertFalse(said["ok"], command)
            self.assertIn("ARTPIPE_TESTS is set", said["error"], command)

    def test_a_drawing_that_nobody_stood_in_for_fails_like_one_without_a_model(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, PEEL_THROUGH="", ARTPIPE_PYTHON=sys.executable, ARTPIPE_HOME=os.environ[no_servers.MARK]):
            log = Path(folder) / "log"
            self.assertIsNone(item_draw.run_drawing({"steps": [{"kind": "image", "id": "draw", "seed": 1, "prompt": "A red ball"}]}, Path(folder) / "stage", log))
            self.assertIn("ARTPIPE_TESTS is set", (log / "failure.txt").read_text())

    def test_a_program_of_the_user_is_not_held_back(self):
        code = "import os, sys; import paths, no_servers; print(no_servers.MARK in os.environ, no_servers._home()); no_servers.refuse_job(paths.runtime_home)"
        done = subprocess.run(["env", "-u", no_servers.MARK, sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(ROOT / "tools/artpipe")}, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "False None"), done.stderr)
        self.assertTrue(paths.runtime_home)


if __name__ == "__main__":
    unittest.main()
