"""What the samples page needs of earlier reports, kept in one small file, so that opening a report reads only its own folder."""
import json
import os
import threading
import time

from gentle import Stopped
import samples

CACHE = "data/artpipe/cache/samples/past.json"
AGAIN = 600  # seconds between two looks for changed earlier reports


class Past:
    def __init__(self, home, gentle):
        self.home, self.gentle, self.path = home, gentle, home / CACHE
        self.busy = threading.Lock()
        self.looked = float("-inf")
        try:
            self.known = {k: v for k, v in json.loads(self.path.read_text(encoding="utf8")).items() if len(v) == 2}
        except (OSError, ValueError, AttributeError, TypeError):
            self.known = {}  # {report: [time of report.json, [[id, kind, status, has findings], …]]}
        self.names = set(self.known)

    def folders(self):
        """Report folders, oldest first. Only a folder not seen before is looked into."""
        base = samples.base(self.home)
        try:
            names = [n for n in os.listdir(base) if samples.NAME.fullmatch(n)]
        except FileNotFoundError:
            return []
        self.names &= set(names)
        self.names |= {n for n in names if n not in self.names and (base / n / "report.json").is_file()}
        return [base / n for n in sorted(self.names)]

    def samples(self, name):
        """The samples of an earlier report, or None until it was read."""
        row = self.known.get(name)
        return row and [dict(id=i, kind=k, status=s, findings=f) for i, k, s, f in row[1]]

    def update(self, soon=False):
        """Read new and changed reports in the background, at most every ten minutes unless one is missing."""
        if not soon and time.monotonic() - self.looked < AGAIN or not self.busy.acquire(blocking=False):
            return None
        thread = threading.Thread(target=self.fill, daemon=True, name="samples-past")
        thread.start()
        return thread

    def fill(self):
        try:
            found = {}
            for folder in reversed(self.folders()):
                self.gentle()
                path, old = folder / "report.json", self.known.get(folder.name)
                try:
                    stamp = path.stat().st_mtime_ns
                    found[folder.name] = old if old and old[0] == stamp else [stamp, [
                        [s["id"], s["kind"], s["status"], bool(s["findings"])] for s in samples.read(path)["samples"]]]
                except FileNotFoundError:
                    continue
                except (OSError, ValueError, KeyError, TypeError):
                    found[folder.name] = old or [0, []]  # unreadable: the page goes on without it
                self.known = {**self.known, **found}
            if found != self.saved():
                samples.write(self.path, found)
            self.known, self.looked = found, time.monotonic()
        except (OSError, Stopped):
            pass
        finally:
            self.busy.release()

    def saved(self):
        try:
            return json.loads(self.path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return None
