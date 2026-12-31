"""Pace for background reads: a small share of the disk, and none of it while a card job runs."""
import os
from pathlib import Path
import sys
import threading
import time


class Stopped(Exception):
    """The server ends, so the background work ends too."""


class Gentle:
    """Call it between two disk reads. It rests four times as long as the last read took, and waits while the card is leased."""
    REST = 4        # so background reads get about a fifth of the disk
    LONGEST = 2.0   # seconds, the longest single rest
    LOOK = 1.0      # seconds between two looks at the card lease
    CALM = 15.0     # seconds the card must stay free: the steps of one job take a lease each

    def __init__(self, home, stopping=None):
        self.lock = Path(home) / "data/artpipe/render.lock"
        self.stopping = stopping or threading.Event()
        self.own = lambda: None  # the process of our own tagger, whose lease is no reason to wait
        self.inode = None
        self.looked = self.seen = float("-inf")
        self.count, self.guard = 0, threading.Lock()
        self.local = threading.local()

    @property
    def waiting(self):
        return self.count > 0

    def leased(self):
        """Does another process hold the render lock? Reads /proc, not the disk, and never takes the lock."""
        try:
            self.inode = self.inode or os.stat(self.lock).st_ino
        except OSError:
            return False
        try:
            with open("/proc/locks", encoding="ascii") as rows:
                own = str(self.own())
                return any(r[1] == "FLOCK" and r[4] != own and r[5].endswith(f":{self.inode}") for r in map(str.split, rows) if len(r) > 5)
        except OSError:  # no Linux
            sys.path.insert(0, tools) if (tools := str(Path(__file__).parents[1] / "artpipe")) not in sys.path else None
            from render_lock import holder
            return bool((holder(self.lock) or {}).get("held"))

    def busy(self):
        """Is a card job running, or was one a moment ago?"""
        now = time.monotonic()
        if now - self.looked >= self.LOOK:
            self.looked = now
            if self.leased():
                self.seen = now
        return now - self.seen < max(self.CALM, self.LOOK)

    def hold(self):
        """Wait until the card is free."""
        if self.stopping.is_set():
            raise Stopped()
        if not self.busy():
            return
        with self.guard:
            self.count += 1
        try:
            while self.busy():
                if self.stopping.wait(self.LOOK):
                    raise Stopped()
        finally:
            with self.guard:
                self.count -= 1

    def __call__(self):
        mine = self.local
        now = time.monotonic()
        mine.debt = getattr(mine, "debt", 0) + (now - getattr(mine, "back", now)) * self.REST
        if mine.debt >= .05:
            if self.stopping.wait(min(mine.debt, self.LONGEST)):
                raise Stopped()
            mine.debt = 0
        self.hold()
        mine.back = time.monotonic()
