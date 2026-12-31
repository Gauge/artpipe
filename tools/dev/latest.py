"""Newest output media across the home's output folder and watched roots. Read-only.

The gallery server keeps the folder list in `data/artpipe/cache/feed/folders.sqlite3` and gives the scan a `gentle` pace.
After a start the saved list is shown at once. Then only folders whose time changed are listed again.
"""

from collections import defaultdict
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time

import gallery
from paths import contained


TYPES = {ext: name for name, exts in {
    "image": "png jpg jpeg webp gif", "video": "mp4 webm",
    "model": "glb vrm", "audio": "wav ogg mp3 flac",
}.items() for ext in ("." + e for e in exts.split())}
# tmp[a-z0-9_]{8} is Python's tempfile naming, used by test evidence folders.
SKIP_DIR = re.compile(r"^\.|^__pycache__$|^node_modules$|^tmp[a-z0-9_]{8}$"
                      r"|(^|[-_.])(cache|caches|tmp|temp|scratch|thumbs?)([-_.]|$)", re.I)
SKIP_FILE = re.compile(r"^\.|^comfyui_temp_|\.(tmp|partial)\.", re.I)
# Files the feed lists as non-viewable. Run bookkeeping (manifests, API graphs, logs) is not an asset.
OTHER = {".json": "data", ".csv": "data", ".obj": "data", ".fbx": "data", ".blend": "data", ".mid": "data", ".midi": "data"}
SKIP_OTHER = re.compile(r"^(manifest|review|catalog|showcase|inventory|summary|report|history|state|index)\.json$|\.api\.json$|^(error|stats)\b", re.I)
# The static export and review bundles only repeat media found elsewhere.
SKIP_TOP = {"gallery", "review"}
ARCHIVE = re.compile(r"(^|-)archive$", re.I)  # folders named `archive` or `<name>-archive` hold set-aside work, not Latest
FRAME_DIR = re.compile(r"^(frames?|seq|sequence)([-_.].*)?$|[-_]frames$", re.I)
NUMBERED = re.compile(r"^(.*?)(\d+)$")
CONTACT = re.compile(r"(^|[-_. ])contact(s|[-_ ]?sheet)?$", re.I)
CONTAINERS = {"showcase", "worktrees", "validation"}
HOT_SECONDS = 600
QUIET_SECONDS = 3600
FULL_SECONDS = 300
STALE_SECONDS = 20
RECHECK_SECONDS = 3600  # with a pace: how often the time of every quiet folder is checked
BUDGET_SECONDS = 30     # with a pace: what was found is shown after this time, then the scan goes on
SEEDED = -1             # time of a folder known only from the feed's file cache, so it is still to be listed


def sheet_label(folder, name):
    """Label of a review sheet, else None.

    A sheet is any PNG directly in a `checkpoints` folder (labelled by its stem), or `latest.png` at any depth
    below one (labelled by the folder path under it, such as `C1-refset/breakdown-pass-1`).
    """
    parts = Path(folder).parts
    if "checkpoints" not in parts:
        return None
    below = parts[len(parts) - parts[::-1].index("checkpoints"):]
    if not below:
        return Path(name).stem if name.lower().endswith(".png") else None
    return "/".join(below) if name == "latest.png" else None


def is_sheet(folder, name):
    return sheet_label(folder, name) is not None


def uid(path):
    return hashlib.sha256(f"latest/{path}".encode()).hexdigest()[:20]


def one_line(text):
    text = " ".join(str(text or "").split())
    return text if len(text) <= 160 else text[:157] + "…"


class Folder:
    __slots__ = ("mtime", "newest", "subdirs", "files", "others", "manifest", "report", "stamp", "facts")

    def __init__(self, path, mtime, old=None):
        self.mtime, self.newest = mtime, mtime / 1e9
        self.subdirs, self.files, self.others = [], [], []
        self.manifest = self.report = self.stamp = self.facts = None
        if mtime == SEEDED:
            return
        with os.scandir(path) as entries:
            for e in entries:
                try:
                    if e.is_dir(follow_symlinks=False):
                        if not SKIP_DIR.search(e.name):
                            self.subdirs.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        ext = os.path.splitext(e.name)[1].lower()
                        if e.name == "manifest.json":
                            self.manifest, self.stamp = e.path, e.stat(follow_symlinks=False).st_mtime_ns
                        elif e.name == "REPORT.md":
                            self.report = e.path
                        elif ext in TYPES and not SKIP_FILE.search(e.name):
                            st = e.stat(follow_symlinks=False)
                            if st.st_size:
                                self.files.append((e.name, st.st_mtime))
                                self.newest = max(self.newest, st.st_mtime)
                        elif ext in OTHER and not SKIP_FILE.search(e.name) and not SKIP_OTHER.search(e.name):
                            st = e.stat(follow_symlinks=False)
                            if 0 < st.st_size <= 64 * 2**20:
                                self.others.append((e.name, st.st_mtime))
                except OSError:
                    continue
        self.subdirs.sort()  # the scan takes the last one first, which is the newest dated run
        self.files.sort()
        self.others.sort()
        if old and old.stamp == self.stamp:
            self.facts = old.facts

    def row(self):
        return [self.mtime, self.newest, [os.path.basename(p) for p in self.subdirs], self.files, self.others,
                bool(self.manifest), bool(self.report), self.stamp, self.facts]

    @classmethod
    def saved(cls, path, row):
        self = cls(path, SEEDED)
        self.mtime, self.newest, subdirs, files, others, manifest, report, self.stamp, self.facts = row
        self.subdirs = [os.path.join(path, name) for name in subdirs]
        self.files, self.others = [tuple(f) for f in files], [tuple(f) for f in others]
        self.manifest = os.path.join(path, "manifest.json") if manifest else None
        self.report = os.path.join(path, "REPORT.md") if report else None
        return self


class Index:
    """The saved folder list: one row per folder, written only when the folder changed. A damaged file starts new."""

    def __init__(self, path):
        self.path, self.db, self.lock = Path(path), None, threading.Lock()

    def open(self):
        if self.db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
            try:
                db.executescript("CREATE TABLE IF NOT EXISTS folders(path TEXT PRIMARY KEY, data TEXT);"
                                 "CREATE TABLE IF NOT EXISTS kept(name TEXT PRIMARY KEY, data TEXT);")
            except sqlite3.DatabaseError:
                db.close()
                raise
            self.db = db
        return self.db

    def run(self, work):
        with self.lock:
            try:
                return work(self.open())
            except sqlite3.OperationalError:
                raise  # busy or unreadable, not damaged
            except sqlite3.DatabaseError:
                if self.db:
                    self.db.close()
                self.db = None
                for end in ("", "-journal"):
                    Path(str(self.path) + end).unlink(missing_ok=True)
                return work(self.open())

    def folders(self):
        found = {}
        for path, data in self.run(lambda db: db.execute("SELECT path,data FROM folders").fetchall()):
            try:
                found[path] = Folder.saved(path, json.loads(data))
            except (ValueError, TypeError):
                continue  # listed again
        return found

    def save(self, changed, gone):
        def work(db):
            with db:
                db.executemany("INSERT OR REPLACE INTO folders VALUES(?,?)", ((p, json.dumps(f.row())) for p, f in changed.items()))
                db.executemany("DELETE FROM folders WHERE path=?", ((p,) for p in gone))
        self.run(work)

    def get(self, name):
        rows = self.run(lambda db: db.execute("SELECT data FROM kept WHERE name=?", (name,)).fetchall())
        return json.loads(rows[0][0]) if rows else None

    def put(self, name, data):
        def work(db):
            with db:
                db.execute("INSERT OR REPLACE INTO kept VALUES(?,?)", (name, json.dumps(data)))
        self.run(work)


class Latest:
    def __init__(self, home, watch=(), gentle=None, index=None):
        self.home = Path(home)
        self.output = (self.home / "output").resolve()
        self.watch = tuple(watch)
        self.lock = threading.Lock()
        self.folders = {}
        self.roots = []
        self.groups = None  # id -> (folder, root, [(path, mtime)], newest)
        self.sheet_files = []  # (path, mtime) of review sheets
        self.others = []  # (path, mtime) of JSON, MIDI, mesh sources and other files the viewer cannot show
        self.scanned = self.full = 0.0
        self.built = {}  # group id -> (inputs, card)
        self.paths = {}  # media id -> path, for files the view has named
        self.sequences = {}  # media id of a sequence's first frame -> frame paths
        self.parsed = {}
        self.gentle, self.index = gentle, Index(index) if index else None
        self.version = 0       # rises when a scan found a change
        self.more = False      # the last scan ended on its time budget
        self.checked = 0.0     # when the time of every folder was last known to be checked
        self.due = None        # quiet folders of the running recheck
        self.changed, self.gone = {}, set()
        self.relisted = set()  # folders the feed knew from its file cache and that are now listed
        self.saved_check = 0.0

    def find_roots(self):
        found = [self.output]
        for pattern in self.watch:
            found += map(Path, sorted(glob.glob(os.path.expanduser(pattern))))
        roots = []
        for path in found:
            path = path.resolve()
            if path.is_dir() and not any(path.is_relative_to(r) for r in roots):
                roots.append(path)
        return roots

    def load(self, sizes=()):
        """Show the saved list without a look at the folders. `sizes` names the files the feed knew before there was a list."""
        with self.lock:
            if self.index is None or self.folders or not (sizes or self.index.path.is_file()):
                return False
            if self.index.path.is_file():
                self.folders, self.checked = self.index.folders(), self.index.get("checked") or 0.0
            if not self.checked:
                self.seed(sizes)
            if not self.folders:
                return False
            self.scan(look=False)
            return True

    def seed(self, sizes):
        """Folders the saved list does not have yet, as far as the feed's file cache names their files."""
        tops = tuple(str(r) for r in self.find_roots())
        made = {}
        for path, row in dict(sizes).items():
            folder, name = os.path.split(path)
            top = next((t for t in tops if path.startswith(t + os.sep)), None)
            if not top or folder in self.folders or os.path.splitext(name)[1].lower() not in TYPES:
                continue
            new = made.get(folder)
            if new is None:
                at = folder
                while at not in made and at not in self.folders:
                    made[at] = Folder(at, SEEDED)
                    if at == top:
                        break
                    at = os.path.dirname(at)
                new = made[folder]
            new.files.append((name, row[0]))
            new.newest = max(new.newest, row[0])
        for path in sorted(made):
            if os.path.dirname(path) in made:
                made[os.path.dirname(path)].subdirs.append(path)
        self.folders.update(made)

    def save(self):
        with self.lock:
            if self.index and (self.changed or self.gone):
                self.index.save(self.changed, self.gone)
                self.changed, self.gone = {}, set()
            if self.index and self.checked != self.saved_check:
                self.index.put("checked", self.checked)
                self.saved_check = self.checked

    def scan(self, look=True):
        """List only folders whose mtime moved, plus recently active ones (in-place overwrites).

        Deep folders that have been quiet for an hour are checked every five minutes. With a pace they are checked every
        hour, and the scan ends after BUDGET_SECONDS with `more` set. Without `look` nothing is read.
        """
        now, began, pace = time.time(), time.monotonic(), self.gentle
        full = not pace and (began - self.full >= FULL_SECONDS or not self.folders)
        if pace and look and self.due is None and abs(now - self.checked) >= RECHECK_SECONDS:
            self.due = set(self.folders)
        self.more = not look
        roots, folders, groups = self.find_roots(), {}, {}
        sheets, others = [], []
        moved = roots != self.roots

        def current(path, folder, depth):
            """The listing of one folder, read again when it is new, active, near the top or due. None when it is gone."""
            nonlocal moved
            if not look:
                return folder
            unknown = folder is None or folder.mtime == SEEDED
            late = pace and time.monotonic() - began >= BUDGET_SECONDS
            active = not unknown and (now - folder.newest < QUIET_SECONDS or depth < (2 if pace else 3))
            due = pace and self.due is not None and path in self.due
            if late and not active and (unknown or due):
                self.more = True
                return folder
            if not (unknown or active or due or full):
                return folder
            if pace:
                pace()
            try:
                mtime = os.stat(path, follow_symlinks=False).st_mtime_ns
                if unknown or folder.mtime != mtime or now - folder.newest < HOT_SECONDS:
                    new = Folder(path, mtime, folder)
                    if unknown or new.row() != folder.row():
                        moved = True
                        self.changed[path] = new
                        self.gone.discard(path)
                        if folder and unknown:
                            self.relisted.add(path)
                    folder = new
            except (FileNotFoundError, NotADirectoryError):
                return None
            except OSError:
                if unknown:
                    return None
            if due:
                self.due.discard(path)
            return folder

        for root in roots:
            stack = [(str(root), None, 0)]
            while stack:
                path, run, depth = stack.pop()
                folder = current(path, self.folders.get(path), depth)
                if folder is None:
                    continue
                folders[path] = folder
                if folder.manifest:
                    run = path
                top = path == str(root)
                stack.extend((sub, run, depth + 1) for sub in folder.subdirs
                             if not (top and os.path.basename(sub) in SKIP_TOP) and not ARCHIVE.search(os.path.basename(sub)))
                others.extend((os.path.join(path, name), stamp) for name, stamp in folder.others)
                if folder.files:
                    owner = run or path
                    if not run and not top and FRAME_DIR.search(os.path.basename(path)):
                        owner = os.path.dirname(path)
                    group = groups.setdefault(uid(owner), [owner, root, [], 0.0])
                    for name, stamp in folder.files:
                        group[2].append((os.path.join(path, name), stamp))
                        if is_sheet(path, name):
                            sheets.append((os.path.join(path, name), stamp))
                        group[3] = max(group[3], stamp)
        lost = self.folders.keys() - folders.keys()
        if look:
            tops = tuple(str(r) + os.sep for r in roots)
            self.gone.update(p for p in lost if (p + os.sep).startswith(tops))  # a root that is away for a while keeps its rows
            for path in lost:
                self.changed.pop(path, None)
        self.roots, self.folders, self.groups, self.sheet_files, self.others = roots, folders, groups, sheets, others
        if moved or lost or not self.version:
            self.version += 1
        self.scanned = time.monotonic()
        if full:
            self.full = self.scanned
        if pace and look and not self.more:
            if self.due is not None:
                self.checked = now
            self.due = None

    def refresh(self, wait=True):
        if self.groups is not None and not self.more and time.monotonic() - self.scanned < STALE_SECONDS:
            return
        if not self.lock.acquire(blocking=wait and (self.groups is None or self.more)):
            return
        try:
            if self.groups is None or self.more or time.monotonic() - self.scanned >= STALE_SECONDS:
                self.scan()
        finally:
            self.lock.release()

    def facts(self, run, parse):
        """What `parse` keeps of a run's manifest, read once per change and saved with the folder."""
        folder = self.folders[run]
        if folder.facts is None:
            if self.gentle:
                self.gentle()
            try:
                folder.facts = parse(Path(folder.manifest))
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                folder.facts = {}
            self.changed[run] = folder
        return folder.facts

    def read(self, path, parse):
        """Parse a small metadata file once per modification."""
        try:
            stamp = os.stat(path).st_mtime_ns
        except OSError:
            return None
        key = path, parse.__name__
        old = self.parsed.get(key)
        if not old or old[0] != stamp:
            try:
                old = stamp, parse(Path(path))
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                old = stamp, None
            self.parsed[key] = old
        return old[1]

    def examples(self, root):
        """Map output paths and run ids named by showcase.json entries to their captions."""
        def parse(path):
            rows = {}
            for ex in json.loads(path.read_text(encoding="utf8"))["examples"]:
                text = one_line(ex.get("caption") or ex.get("use_case"))
                if not text:
                    continue
                for ref in ex.get("outputs") or []:
                    rows[str(root.parent / ref["path"])] = text
                run = str(ex.get("run") or "").removesuffix("/manifest.json")
                if run:
                    rows.setdefault(Path(run).name, text)
            return rows
        rows = {}
        for path in glob.glob(glob.escape(str(root)) + "/showcase/*/showcase.json"):
            rows.update(self.read(path, parse) or {})
        return rows

    def label(self, owner, root):
        parts = Path(owner).relative_to(root).parts
        folder = self.folders.get(owner)
        worker = root.parent.name if root != self.output else ""
        if folder and folder.manifest:
            def kinds(path):
                data = json.loads(path.read_text(encoding="utf8"))
                steps = (data.get("job") or {}).get("steps") or data.get("steps") or []
                names = list(dict.fromkeys(s.get("kind") for s in steps if s.get("kind")))
                return " + ".join(names[:3]) + (" + …" if len(names) > 3 else "")
            name = self.read(folder.manifest, kinds)
            if name:
                return name + (" · " + worker if worker else "")
        if len(parts) > 1 and parts[0] in CONTAINERS:
            name = parts[1]
        elif worker:
            name = worker
        else:
            name = parts[0] if parts else "output"
        return name.lstrip("_") or name

    def caption(self, owner, root, files, examples):
        for path, _ in files:
            if path in examples:
                return examples[path]
        if Path(owner).name in examples:
            return examples[Path(owner).name]
        for path, _ in files:
            stem = Path(path).stem
            if TYPES[Path(path).suffix.lower()] == "image" and CONTACT.search(stem):
                title = re.sub(r"[-_.]+", " ", CONTACT.sub("", stem)).strip()
                if title:
                    return one_line(title + " contact sheet")

        def heading(path):
            with path.open(encoding="utf8", errors="replace") as f:
                match = re.search(r"^#\s+(.+)$", f.read(4096), re.M)
            return one_line(match[1]) if match else ""
        folder = Path(owner)
        while folder.is_relative_to(root) and folder != root:
            listing = self.folders.get(str(folder))
            if listing and listing.report:
                return self.read(listing.report, heading) or ""
            if folder != Path(owner):
                break
            folder = folder.parent
        return ""

    def entries(self, files):
        """Newest-first viewer items, with each numbered frame sequence as one item."""
        runs = defaultdict(list)
        singles = []
        for path, stamp in files:
            folder, name = os.path.split(path)
            stem, ext = os.path.splitext(name)
            match = NUMBERED.match(stem)
            if (match and TYPES[ext.lower()] == "image"
                    and (len(match[2]) >= 3 or FRAME_DIR.search(os.path.basename(folder)))):
                runs[folder, match[1], ext].append((int(match[2]), path, stamp))
            else:
                singles.append((path, stamp, None))
        for frames in runs.values():
            frames.sort()
            if len(frames) < 4:
                singles += [(path, stamp, None) for _, path, stamp in frames]
            else:
                singles.append((frames[0][1], max(f[2] for f in frames), [f[1] for f in frames]))
        return sorted(singles, key=lambda e: (-e[1], e[0]))

    def item(self, path, stamp, frames):
        key = uid(path)
        self.paths[key] = path
        row = dict(id=key, path=path, type=TYPES[os.path.splitext(path)[1].lower()], time=stamp)
        if frames:
            self.sequences[key] = frames
            row.update(animation=True, sequence=len(frames))
        return row

    @staticmethod
    def pick(entries):
        """Index of the file a card shows: its newest contact sheet, else its newest file."""
        return next((i for i, (path, _, frames) in enumerate(entries)
                     if not frames and TYPES[os.path.splitext(path)[1].lower()] == "image"
                     and CONTACT.search(Path(path).stem)), 0)

    def cards(self, hours):
        now = time.time()
        cutoff = now - hours * 3600
        cards, examples = [], {}
        for key, (owner, root, files, newest) in (self.groups or {}).items():
            if newest < cutoff:
                continue
            if root not in examples:
                examples[root] = self.examples(root)
            inputs = (newest, len(files), examples[root])
            old = self.built.get(key)
            if not old or old[0] != inputs or now - newest < HOT_SECONDS:
                entries = self.entries(files)
                path, stamp, frames = entries[self.pick(entries)]
                old = inputs, dict(
                    id=key, label=self.label(owner, root), folder=owner, time=newest,
                    caption=self.caption(owner, root, files, examples[root]),
                    more=len(files) - (len(frames) if frames else 1),
                    file=self.item(path, stamp, frames))
                self.built[key] = old
            cards.append(old[1])
        cards.sort(key=lambda c: (-c["time"], c["folder"]))
        return cards

    def sheets(self, limit=48):
        """The newest review sheets first, each with its pixel size. Not limited by the time window."""
        rows = []
        for path, stamp in sorted(self.sheet_files, key=lambda e: (-e[1], e[0]))[:limit]:
            item = self.item(path, stamp, None)
            size = gallery._image_dimensions(Path(path)) or (0, 0)
            parent = Path(path).parent
            rows.append(dict(id=item["id"], label=sheet_label(parent, Path(path).name), time=stamp, width=size[0], height=size[1], folder=str(parent)))
        return rows

    def files(self, key):
        owner, root, files, _ = self.groups[key]
        entries = self.entries(files)
        entries.insert(0, entries.pop(self.pick(entries)))
        return [self.item(*e) for e in entries[:500]]

    def resolve(self, key):
        """A served path must still be a plain media file inside a current root."""
        path = Path(self.paths[key])
        root = next(r for r in self.roots if path.is_relative_to(r))
        path = contained(root, path.relative_to(root))
        if not path.is_file() or path.suffix.lower() not in TYPES:
            raise ValueError("Not a media file")
        return path

    def animation(self, key):
        frames = self.sequences[key]
        width, height = gallery._image_dimensions(Path(frames[0])) or (512, 512)
        rows = []
        for path in frames:
            self.paths[uid(path)] = path
            rows.append(dict(src=uid(path), ms=1000 / 12))
        return dict(frame_w=width, frame_h=height, frames=rows)
