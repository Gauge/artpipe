"""Offline process ownership checks for the remote vision runner."""
import os
import select
import socket
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r14_serve as serve


@unittest.skipUnless(sys.platform == "linux", "the SSH vision launcher supervises a Linux child")
class OwnedServer(unittest.TestCase):
    SERVER = [sys.executable, "-c", "import time; time.sleep(60)"]

    def supervisor(self, port, command):
        proc = subprocess.Popen([sys.executable, "-u", "-c", serve.REMOTE_CHILD, str(port), *command],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(proc.stderr.close)
        self.addCleanup(proc.stdout.close)
        self.addCleanup(serve.finish_child, proc, 15)
        self.addCleanup(proc.stdin.close)
        return proc

    def test_control_eof_reaps_only_the_started_process(self):
        unrelated = subprocess.Popen(self.SERVER)
        self.addCleanup(serve.finish_child, unrelated)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        supervisor = self.supervisor(port, self.SERVER)
        self.assertTrue(select.select([supervisor.stdout], [], [], 10)[0])
        started = supervisor.stdout.readline().decode()
        self.assertRegex(started, r"^STARTED [1-9][0-9]*\n$")
        own_pid = int(started.split()[1])
        self.assertNotEqual(own_pid, unrelated.pid)
        os.kill(own_pid, 0)

        supervisor.stdin.close()
        self.assertEqual(supervisor.wait(timeout=15), 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(own_pid, 0)
        self.assertIsNone(unrelated.poll())

    def test_an_occupied_port_cannot_launch_or_stop_a_server(self):
        with socket.socket() as incumbent:
            incumbent.bind(("127.0.0.1", 0))
            incumbent.listen()
            address = incumbent.getsockname()
            supervisor = self.supervisor(address[1], self.SERVER)
            self.assertNotEqual(supervisor.wait(timeout=10), 0)
            self.assertEqual(supervisor.stdout.read(), b"")
            with socket.create_connection(address, timeout=1), incumbent.accept()[0]:
                pass
