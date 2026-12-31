"""Test workers end when the main test process is killed."""

import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
MAIN = """
import multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import testrun

def busy(_):
    print(os.getpid(), flush=True)
    time.sleep(60)

if __name__ == "__main__":
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork"), initializer=testrun.init_worker,
                             initargs=(False, sys.argv[1], {}, False, None, 1, os.getpid())) as pool:
        list(pool.map(busy, range(2)))
"""


def running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] not in "ZX"
    except (FileNotFoundError, ProcessLookupError):
        return False


@unittest.skipUnless(sys.platform == "linux", "the parent signal is Linux-only")
class WorkerParentTests(unittest.TestCase):
    def test_killed_main_process_leaves_no_worker(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("tools/dev", "tools/artpipe")))
        pids = []
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "main.py"
            script.write_text(MAIN)
            with subprocess.Popen([sys.executable, "-B", str(script), tmp], stdout=subprocess.PIPE, env=env) as main:
                try:
                    while len(pids) < 2:
                        self.assertTrue(select.select([main.stdout], [], [], 30)[0], "workers did not start")
                        line = os.read(main.stdout.fileno(), 4096)
                        self.assertTrue(line, "main process ended early")
                        pids += map(int, line.split())
                    self.assertTrue(all(map(running, pids)))
                finally:
                    main.send_signal(signal.SIGKILL)
                    main.wait()
                try:
                    deadline = time.monotonic() + 10
                    while any(map(running, pids)) and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertEqual([p for p in pids if running(p)], [])
                finally:
                    for pid in filter(running, pids):
                        os.kill(pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
