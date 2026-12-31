"""Background tagging for the gallery feed: runs `feed_tagger.py` over untagged images, newest first, and stores the results.

One worker process at a time, nice'd and pinned to six cores; the server's thumbnail pool adds two threads, so the whole
background load stays within eight CPU threads. The GPU is taken through the shared broker at the lowest priority, so renders
always go first. Results are cached by content hash in the feed's SQLite file.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from gentle import Stopped

BATCH = 64
IDLE = 60
BACKOFF = 600
WORKER = Path(__file__).with_name("feed_tagger.py")
THREADS = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "NUMEXPR_NUM_THREADS": "2",
           "TOKENIZERS_PARALLELISM": "false"}


class Tagger:
    def __init__(self, feed, home, db, python=None, runner=None, batch=BATCH, gentle=None):
        self.feed, self.home, self.db = feed, Path(home), Path(db)
        self.python, self.runner, self.batch = python or sys.executable, runner or self.spawn, batch
        self.gentle = gentle  # waits while a card job of someone else runs
        self.stop = threading.Event()
        self.thread = None
        self.done = 0
        self.error = None
        self.busy = False
        self.process = None

    def start(self):
        self.thread = threading.Thread(target=self.loop, daemon=True, name="feed-tagger")
        self.thread.start()

    def close(self):
        self.stop.set()
        process = self.process
        if process and process.poll() is None:
            process.terminate()

    def status(self):
        return dict(running=self.busy, done=self.done, error=self.error)

    def spawn(self, jobs):
        """Run the worker on `jobs`; yield each result line as it arrives."""
        env = {**os.environ, **THREADS, "ARTPIPE_HOME": str(self.home)}
        log = tempfile.TemporaryFile("w+")  # a pipe could fill with progress bars and stall the worker
        self.process = subprocess.Popen([self.python, "-I", "-B", str(WORKER), "--home", str(self.home), "--db", str(self.db)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
        process = self.process
        try:
            process.stdin.write(json.dumps(jobs))
            process.stdin.close()
            for line in process.stdout:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
            process.wait(timeout=60)
            if process.returncode:
                log.seek(0)
                tail = log.read()[-600:].strip().splitlines()[-3:]
                raise RuntimeError("tagger exited %s: %s" % (process.returncode, " | ".join(tail))[:400])
        finally:
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            log.close()

    def once(self):
        """Tag one batch. Returns the number of images handled, or None when the worker had only transient failures."""
        jobs = self.feed.pending(self.batch)
        if not jobs:
            return 0
        handled, transient, rows = 0, 0, []
        for row in self.runner(jobs):
            if row.get("retry"):
                transient += 1
                continue
            rows.append(row)
            handled += 1
            if len(rows) >= 16:
                self.feed.accept(rows)
                rows = []
        if rows:
            self.feed.accept(rows)
        self.done += handled
        return None if transient and not handled else handled

    def loop(self):
        while not self.stop.is_set():
            wait = IDLE
            try:
                if self.gentle:
                    self.gentle.hold()
                self.busy = True
                self.error = None
                count = self.once()
                if count is None:
                    wait = BACKOFF
                elif count:
                    wait = 1
            except Stopped:
                break
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"[:300]
                wait = BACKOFF
            finally:
                self.busy = False
            self.stop.wait(wait)
