"""The gallery feed: every rendered file as one record, newest first, with filters, search, thumbnails and details.

Read-only over `output/`. Files come from `latest.Latest` (the scan), run facts from each run's `manifest.json`, review
evidence from the catalog, review bundles, owner feedback and the review log. Per-file facts (size, content hashes,
automatic tags) are cached in `data/artpipe/cache/feed/feed.sqlite3`, so a restart does not read the images again. The
server gives a `gentle` pace: the saved state is shown at once, then the disk is read slowly and never during a card job.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import threading
import time
from urllib.parse import parse_qs

from latest import CONTACT, OTHER, RECHECK_SECONDS, TYPES, is_sheet, uid
from paths import contained

CACHE = "data/artpipe/cache/feed"
REVIEW_LOG = "data/artpipe/reviews/log.jsonl"  # the review log of tools/artpipe/reviewlog.py
THUMB = 360
PAGE = 120
STALE = 30
THUMBS = threading.BoundedSemaphore(2)
STATUSES = ("unreviewed", "notfinal", "final", "rejected")
VERDICTS = {"pass": 1, "fail": 2, "advisory": 4, "defects": 8}
TYPE_NAMES = ("image", "animation", "sheet")
SHAPES = ("portrait", "landscape", "square")
SORTS = ("newest", "oldest", "largest", "smallest")
DATES = {"today": 1, "week": 7, "month": 30, "all": 0}
SHEET_NAME = re.compile(r"(^|[-_. ])(sheet|sheets|atlas|contact|montage|breakdown)([-_. 0-9]|$)", re.I)
PREVIEW_STEMS = ("{stem}", "{stem}_preview", "{stem}-preview", "preview", "thumbnail", "thumb")
VOCAB = json.loads((Path(__file__).with_name("feed_vocab.json")).read_text(encoding="utf8"))
STYLE_RX = {name: re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(w) for w in words) + r")(?![a-z0-9])")
            for name, words in VOCAB["styles"].items()}
ILLUSTRATION_RX = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(w) for w in VOCAB["illustration"]) + r")(?![a-z0-9])")
SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS dims(path TEXT PRIMARY KEY, mtime REAL, w INTEGER, h INTEGER, frames INTEGER);
CREATE TABLE IF NOT EXISTS hashes(path TEXT PRIMARY KEY, mtime REAL, sha TEXT, pixel TEXT);
CREATE TABLE IF NOT EXISTS tags(sha TEXT PRIMARY KEY, at REAL, data TEXT);
CREATE TABLE IF NOT EXISTS skips(path TEXT PRIMARY KEY, mtime REAL, reason TEXT);
"""


def styles_in(text):
    return frozenset(name for name, rx in STYLE_RX.items() if rx.search(text))


def words(*parts):
    return " ".join(str(p) for p in parts if p).lower()


class Store:
    """Persistent per-file cache. One connection guarded by a lock; writes are small batches."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.executescript(SCHEMA)

    def rows(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def put(self, sql, rows):
        with self.lock, self.db:
            self.db.executemany(sql, rows)

    def dims(self):
        return {p: (m, w, h, n) for p, m, w, h, n in self.rows("SELECT path,mtime,w,h,frames FROM dims")}

    def hashes(self):
        return {p: (m, s, x) for p, m, s, x in self.rows("SELECT path,mtime,sha,pixel FROM hashes")}

    def tags(self):
        out = {}
        for sha, data in self.rows("SELECT sha,data FROM tags"):
            try:
                out[sha] = json.loads(data)
            except ValueError:
                continue
        return out

    def skips(self):
        return {p: (m, r) for p, m, r in self.rows("SELECT path,mtime,reason FROM skips")}


class Meta:
    """Facts shared by every file of one run step (or one plain folder)."""

    __slots__ = ("run", "step", "workflow", "block", "engine", "model", "seed", "prompt", "character", "tags",
                 "source", "worker", "state", "blob", "styles", "illustration", "stamp", "order")


class Rec:
    __slots__ = ("id", "path", "time", "w", "h", "type", "frames", "preview", "meta", "sha", "pixel", "auto", "caption",
                 "chars", "search", "styles", "status", "verdicts", "stem")

    def __init__(self, id, path, time, kind, meta, stem):
        self.id, self.path, self.time, self.type, self.meta, self.stem = id, path, time, kind, meta, stem
        self.w = self.h = self.frames = 0
        self.preview = self.sha = self.pixel = self.search = None
        self.auto = self.chars = ()
        self.caption = ""
        self.styles = meta.styles
        self.status = self.verdicts = 0


def text_of(value, limit=2000):
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def parse_manifest(path):
    """Trim a run manifest to what the feed shows: each step's workflow, engine, seed, prompt and tags."""
    data = json.loads(Path(path).read_text(encoding="utf8"))
    job = data.get("job") or {}
    steps = {}
    for step in job.get("steps") or []:
        if not isinstance(step, dict) or not step.get("id"):
            continue
        tags = [t for t in step.get("tags") or [] if isinstance(t, str)]
        steps[str(step["id"])] = dict(
            kind=step.get("kind") if isinstance(step.get("kind"), str) else None,
            engine=step.get("engine") if isinstance(step.get("engine"), str) else None,
            model=next((step[k] for k in ("variant", "model") if isinstance(step.get(k), str)), None),
            seed=step.get("seed") if isinstance(step.get("seed"), int) else None,
            prompt=text_of(step.get("prompt") or step.get("text") or step.get("brief")),
            character=step.get("character") if isinstance(step.get("character"), str) else None, tags=tags)
    return dict(state=data.get("state"), tags=[t for t in job.get("tags") or [] if isinstance(t, str)],
                character=job.get("character") if isinstance(job.get("character"), str) else None, steps=steps)


def probe_image(path):
    """(width, height, frames) from the file header; (0, 0, 0) when it cannot be read."""
    import warnings
    from PIL import Image
    try:
        with warnings.catch_warnings(), Image.open(path) as im:
            warnings.simplefilter("ignore")
            n = getattr(im, "n_frames", 1) if os.path.splitext(path)[1].lower() in (".gif", ".webp") else 1
            return im.width, im.height, n
    except Exception:
        return 0, 0, 0


def probe_video(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
                             capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        w, _, h = out.partition("x")
        return int(w), int(h), 2
    except (OSError, ValueError, subprocess.SubprocessError):
        return 640, 360, 2  # an unreadable video still gets a tile; its thumbnail falls back to a glyph


class Joins:
    """Review evidence from the catalog, review bundles, owner feedback and the review log."""

    def __init__(self, home, base, bundles):
        self.catalog, self.bundles, self.owner, self.log = {}, {}, {}, defaultdict(dict)
        home = Path(home)
        try:
            db = sqlite3.connect(f"file:{home / 'data/artpipe/catalog.sqlite3'}?mode=ro", uri=True, timeout=5)
            for review, detail in db.execute("SELECT review,detail FROM assets WHERE review!='pending'"):
                try:
                    asset = json.loads(detail)
                except ValueError:
                    continue
                info = dict(state=review, reviewer=asset.get("reviewer"), defects=text_of(asset.get("defects"), 400),
                            tags=[t for t in asset.get("tags") or [] if isinstance(t, str)],
                            prompt=text_of((asset.get("brief") or {}).get("prompt")))
                for f in asset.get("files") or []:
                    if isinstance(f, dict) and isinstance(f.get("path"), str):
                        self.catalog[str(base.parent / f["path"])] = info
            db.close()
        except (sqlite3.Error, OSError):
            pass
        for _, _, run, assets in bundles.values():
            for asset, info in assets.items():
                self.bundles[run, asset] = info
        try:
            import quality
            for row in quality.latest(home).values():
                if isinstance(row.get("path"), str) and (row.get("verdict") or row.get("rating") or row.get("note")):
                    self.owner[str(base.parent / row["path"])] = row
        except (OSError, ValueError, KeyError, ImportError, AttributeError):
            pass
        try:
            with contained(home, REVIEW_LOG).open(encoding="utf8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and row.get("event") == "review" and row.get("ok", True) \
                            and not row.get("control") and row.get("image"):
                        old = self.log[row["image"]].get(row.get("reviewer"))
                        if not old or str(row.get("at")) >= str(old.get("at")):
                            self.log[row["image"]][row.get("reviewer")] = row
        except OSError:
            pass

    def judge(self, rec):
        """(status, verdict bits, details) for one file."""
        meta, bits, final, seen, rejected = rec.meta, 0, False, False, False
        details = dict(reviews=[], defects=[], owner=None)
        asset = self.catalog.get(rec.path)
        if asset:
            final, seen = asset["state"] == "accepted", True
            if asset["defects"]:
                details["defects"].append(asset["defects"])
            if asset["reviewer"]:
                details["reviews"].append(dict(reviewer=asset["reviewer"], verdict="accepted" if final else "reviewed"))
        bundle = self.bundles.get((meta.run, meta.step)) if meta.run else None
        if bundle:
            seen = seen or bundle["reviewed"]
            if bundle["defects"]:
                details["defects"].append(bundle["defects"])
        row = self.owner.get(rec.path)
        if row:
            verdict = row.get("verdict")
            details["owner"] = dict(verdict=verdict, rating=row.get("rating"), note=text_of(row.get("note"), 400), tags=row.get("tags") or [])
            seen = True
            bits |= 1 if verdict == "good" else 2 if verdict in ("needs work", "reject") else 0
            rejected = verdict == "reject"
        accepts = fails = 0
        for reviewer, entry in (self.log.get(rec.pixel) or {}).items() if rec.pixel else ():
            verdict = entry.get("verdict")
            seen = True
            accepts += verdict == "accept"
            fails += verdict == "reject"
            bits |= 1 if verdict == "accept" else 2 if verdict == "reject" else 4
            details["reviews"].append(dict(reviewer=reviewer, verdict=verdict or "advisory", score=entry.get("score"), at=entry.get("at")))
        if details["defects"]:
            bits |= 8
        rejected = rejected or (fails and not accepts and not (row and row.get("verdict") == "good"))
        status = 2 if final else 3 if rejected else 1 if seen else 0
        return status, bits, details


def read_bundle(path):
    """[run, {asset: what the feed shows of its review}] of one review bundle."""
    data = json.loads(path.read_text(encoding="utf8"))
    run = Path(str(data.get("manifest") or "")).parent.name
    return [run, {str(a["id"]): dict(reviewed=a.get("reviewed") is True, defects=text_of(a.get("defects"), 400),
                                     reviewer=a.get("reviewer") or data.get("reviewer"))
                  for a in data.get("assets") or [] if run and isinstance(a, dict) and a.get("id")}]


def shape_of(w, h):
    ratio = h / w if w else 1
    return "portrait" if ratio > 1.15 else "landscape" if ratio < 0.87 else "square"


class Filters:
    """A normalized view of the URL query. `key` identifies it for caching.

    Every value group is three-state. `wf=a,b` includes (a record needs one of them), `wf_not=c` excludes (a record with
    it is dropped), and groups combine with AND. `x` is the exclusion tuple next to each inclusion tuple.
    """

    GROUPS = {"type": TYPE_NAMES, "status": STATUSES, "verdict": tuple(VERDICTS), "wf": None, "engine": None,
              "style": None, "subject": None, "shape": SHAPES}

    def __init__(self, params):
        def many(name, allowed=None):
            found = {v for raw in params.get(name, []) for v in raw.split(",") if v}
            return tuple(sorted(found if allowed is None else found.intersection(allowed)))
        def one(name, default=""):
            return (params.get(name) or [default])[0]
        self.q = one("q").strip()
        self.include, self.exclude = {}, {}
        for name, allowed in self.GROUPS.items():
            self.include[name], self.exclude[name] = many(name, allowed), many(name + "_not", allowed)
        if "type" not in params:
            self.include["type"] = ("animation", "image")
        self.hide = one("nv", "1") != "0"
        self.audio, self.m3d = one("audio") == "1", one("m3d") == "1"
        self.min = max(0, int(one("min", "0") or 0)) if one("min", "0").isdigit() else 0
        self.date = one("date", "all") if one("date", "all") in DATES else "all"
        self.sort = one("sort", "newest") if one("sort", "newest") in SORTS else "newest"
        self.key = (self.q, self.hide, self.audio, self.m3d, self.min, self.date, self.sort,
                    tuple(self.include.items()), tuple(self.exclude.items()))

    # Readable names for the groups the selection code reads most.
    types = property(lambda self: self.include["type"])
    status = property(lambda self: self.include["status"])
    verdict = property(lambda self: self.include["verdict"])
    workflow = property(lambda self: self.include["wf"])
    engine = property(lambda self: self.include["engine"])
    style = property(lambda self: self.include["style"])
    subject = property(lambda self: self.include["subject"])
    shape = property(lambda self: self.include["shape"])


VALUES = {
    "status": lambda r: (STATUSES[r.status],),
    "verdict": lambda r: [n for n, b in VERDICTS.items() if r.verdicts & b],
    "wf": lambda r: (r.meta.workflow or "",),
    "engine": lambda r: (r.meta.engine or "",),
    "style": lambda r: r.styles,
    "subject": lambda r: {r.meta.character, *r.chars},
    "shape": lambda r: (shape_of(r.w, r.h),) if r.w else (),
}


def keeps(values, include, exclude):
    """The combination rule for one group. `values` are the record's values in that group.

    Included values are OR-ed (none included means no restriction); any excluded value removes the record."""
    if exclude and not exclude.isdisjoint(values):
        return False
    return not include or not include.isdisjoint(values)


TERM = re.compile(r'(-?)(?:([a-z]+):)?("[^"]*"|\S+)')
FIELDS = {"run": "run", "seed": "seed", "engine": "engine", "wf": "workflow", "workflow": "workflow", "block": "block",
          "char": "character", "character": "character", "prompt": "prompt", "path": "path", "tag": "tag", "caption": "caption"}


def terms(query):
    """Search terms as (negated, field, text). `-word` excludes, `field:word` limits, quotes keep a phrase."""
    out = []
    for neg, field, text in TERM.findall(query.lower()):
        text = text.strip('"')
        if text and (not field or field in FIELDS):
            out.append((bool(neg), FIELDS.get(field), text))
        elif text:
            out.append((bool(neg), None, (field + ":" + text) if field else text))
    return out


def field_text(rec, field):
    meta = rec.meta
    if field == "run":
        return meta.run or ""
    if field == "seed":
        return str(meta.seed) if meta.seed is not None else ""
    if field == "path":
        return rec.path.lower()
    if field == "tag":
        return " ".join(rec.auto + tuple(meta.tags)).lower()
    if field == "caption":
        return rec.caption.lower()
    if field == "character":
        return words(meta.character, *rec.chars)
    return words(getattr(meta, field) or "")


def matches(rec, parsed):
    text = rec.search or rec.meta.blob
    for neg, field, term in parsed:
        hay = text if not field else field_text(rec, field)
        if (hay == term if field == "seed" else term in hay) == neg:
            return False
    return True


class Feed:
    def __init__(self, home, latest, store=None):
        self.home, self.latest = Path(home), latest
        self.output = latest.output
        self.store_path = contained(self.home, CACHE + "/feed.sqlite3")
        self._store = store  # opened on first use, so an idle server writes nothing
        self.lock = threading.Lock()  # one build at a time
        self.recs, self.by_path, self.by_id, self.by_sha = [], {}, {}, defaultdict(list)
        self.metas, self.rundirs, self.joins = {}, {}, None
        self.dims, self.hashes, self.tags, self.skips = {}, {}, {}, {}
        self.version = 0
        self.built = self.joined = 0.0
        self.ready = False
        self.measuring = 0
        self.error = None
        self.cache = {}
        self.facet_cache = None
        self.loaded = False
        self.extras = {}
        self.group_recs = {}
        self.unsized = []   # records whose size is still to be read
        self.removed = False
        self.seen = None    # version of the folder list the records were made from
        self.bundles = {}   # review folder -> [time, size, run, {asset: review}]
        self.bundled = 0.0  # when the times of all of them were last checked
        self.bundle_dir = None
        self.stamp = None
        self.all = []

    @property
    def store(self):
        if self._store is None:
            self._store = Store(self.store_path)
        return self._store

    # ------------------------------------------------------------------ building

    def ensure(self, wait=False):
        """Start a refresh in the background when the index is older than STALE seconds."""
        if time.monotonic() - self.built < STALE or self.lock.locked():
            return
        thread = threading.Thread(target=self.refresh, daemon=True, name="feed-refresh")
        thread.start()
        if wait:
            thread.join()

    def refresh(self):
        if not self.lock.acquire(blocking=False):
            return
        try:
            self.error = None
            if not self.loaded:
                self.dims, self.hashes, self.tags, self.skips = (self.store.dims(), self.store.hashes(),
                                                                  self.store.tags(), self.store.skips())
                self.loaded = True
                index = self.latest.index
                if self.latest.load(self.dims):
                    kept = (index.get("bundles") if index.path.is_file() else None) or {}
                    self.bundles, self.bundled, self.bundle_dir = kept.get("rows") or {}, kept.get("checked") or 0.0, kept.get("dir")
                    self.build(look=False)
            while True:
                self.pause()
                self.latest.refresh()
                if self.latest.groups is None:
                    return
                self.build()
                self.latest.save()
                if not self.latest.more:
                    break
            self.built = time.monotonic()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.built = time.monotonic()
        finally:
            self.lock.release()

    def pause(self):
        if self.latest.gentle:
            self.latest.gentle()

    def build(self, look=True):
        """Bring the records up to the folder list. Without `look` only from what is saved."""
        fresh = []
        if self.seen != self.latest.version:
            version = self.latest.version
            fresh = self.collect()
            self.seen = version
        if fresh or self.unsized or not self.ready or self.removed:
            self.measure(fresh, look)
        self.rejoin(fresh, look)

    def rundir(self, folder):
        """The run folder (one with a manifest.json) containing `folder`, else None."""
        found = self.rundirs.get(folder, 0)
        if found != 0:
            return found
        listing = self.latest.folders.get(folder)
        if listing is not None and listing.manifest:
            found = folder
        elif folder == str(self.output) or folder == os.path.dirname(folder) or not any(
                folder.startswith(str(r)) for r in self.latest.roots):
            found = None
        else:
            found = self.rundir(os.path.dirname(folder))
        self.rundirs[folder] = found
        return found

    def meta_for(self, path, root):
        folder = os.path.dirname(path)
        run = self.rundir(folder)
        step = None
        if run:
            rel = Path(path).relative_to(run).parts
            step = rel[0] if len(rel) > 1 else None
        key = (run, step) if run else (folder, None)
        manifest = self.latest.folders[run].manifest if run else None
        stamp = self.latest.folders[run].stamp if manifest else None
        old = self.metas.get(key)
        if old is not None and old.stamp == stamp:
            return old
        meta = Meta()
        parts = Path(path).relative_to(root).parts
        meta.source = parts[0] if len(parts) > 1 else ""
        meta.worker = root.parent.name if root != self.output else ""
        meta.block = parts[1] if meta.source == "blocks" and len(parts) > 2 else None
        meta.run, meta.step, meta.stamp = (Path(run).name if run else None), step, stamp
        info = self.latest.facts(run, parse_manifest) if manifest else {}
        row = (info.get("steps") or {}).get(step or "", {})
        ids = list(info.get("steps") or {})
        meta.order = (ids.index(step) + 1, len(ids)) if step in ids else None
        meta.state = info.get("state")
        meta.workflow = row.get("kind") or meta.block or meta.source or None
        meta.engine, meta.model = row.get("engine") or row.get("model"), row.get("model")
        meta.seed, meta.prompt = row.get("seed"), row.get("prompt") or ""
        meta.character = row.get("character") or info.get("character")
        meta.tags = tuple(dict.fromkeys((row.get("tags") or []) + (info.get("tags") or [])))
        rel = "/".join(Path(folder).relative_to(root).parts) if folder != str(root) else ""
        meta.blob = words(meta.run, meta.step, meta.workflow, meta.block, meta.engine, meta.model, meta.seed, meta.prompt,
                          meta.character, " ".join(meta.tags), meta.source, meta.worker, rel)
        meta.styles = styles_in(meta.blob)
        meta.illustration = bool(meta.workflow in VOCAB["illustration_workflows"] or meta.engine in VOCAB["illustration_engines"]
                                 or ILLUSTRATION_RX.search(meta.blob))
        self.metas[key] = meta
        return meta

    def collect(self):
        """Record every current file. Returns the records that still need their size read.

        A group whose file list has not changed since the last pass keeps its records without being listed again.
        """
        L = self.latest
        known, recs, fresh, groups = self.by_path, [], [], {}
        if L.relisted:  # their run was not known before
            listed, L.relisted = L.relisted, set()
            known = {p: r for p, r in known.items() if os.path.dirname(p) not in listed}
            self.group_recs = {}
            self.rundirs.clear()
        for key, (owner, root, files, newest) in list(L.groups.items()):
            sig = (len(files), newest, sum(stamp for _, stamp in files))
            old = self.group_recs.get(key)
            if old and old[0] == sig:
                groups[key] = old
                recs.extend(old[1])
                continue
            mine = []
            for path, stamp, frames in L.entries(files):
                rec = known.get(path)
                if rec is None or rec.time != stamp:
                    kind = TYPES[os.path.splitext(path)[1].lower()]
                    row = L.item(path, stamp, frames)
                    rec = Rec(row["id"], path, stamp, kind, self.meta_for(path, root), Path(path).stem)
                    if frames:
                        rec.type, rec.frames = "animation", len(frames)
                    elif kind == "image" and (is_sheet(os.path.dirname(path), os.path.basename(path)) or CONTACT.search(rec.stem)
                                              or SHEET_NAME.search(rec.stem)):
                        rec.type = "sheet"
                    elif kind == "video":
                        rec.type = "video"
                    if kind == "model":
                        rec.preview = self.preview_of(path)
                    fresh.append(rec)
                mine.append(rec)
            groups[key] = (sig, mine)
            recs.extend(mine)
        self.group_recs = groups
        for path, stamp in list(L.others):
            rec = known.get(path)
            if rec is None or rec.time != stamp:
                root = next((r for r in L.roots if path.startswith(str(r))), self.output)
                rec = Rec(uid(path), path, stamp, "data", self.meta_for(path, root), Path(path).stem)
                self.extras[rec.id] = path
                fresh.append(rec)
            recs.append(rec)
        before, self.by_path = len(self.by_path), {r.path: r for r in recs}
        self.removed = len(self.by_path) != before + len(fresh)
        self.by_id = {r.id: r for r in recs}
        for rec in fresh:
            self.attach(rec)
        self.all = recs
        return fresh

    def preview_of(self, path):
        folder = self.latest.folders.get(os.path.dirname(path))
        if folder is None:
            return None
        names = {name for name, _ in folder.files}
        stem = Path(path).stem
        for pattern in PREVIEW_STEMS:
            for ext in (".png", ".webp", ".jpg", ".jpeg"):
                name = pattern.format(stem=stem) + ext
                if name in names:
                    return os.path.join(os.path.dirname(path), name)
        return None

    def attach(self, rec):
        """Give a record its cached hashes and tags."""
        row = self.hashes.get(rec.path)
        if row and row[0] == rec.time and row[1]:
            rec.sha, rec.pixel = row[1], row[2]
            self.by_sha[rec.sha].append(rec)
            data = self.tags.get(rec.sha)
            if data:
                self.retag(rec, data)

    def retag(self, rec, data):
        tags = [t for t in data.get("tags") or [] if isinstance(t, str)]
        rec.chars = tuple(c for c in data.get("chars") or [] if isinstance(c, str))
        rec.auto = tuple(dict.fromkeys(tags + [o for o in data.get("objects") or [] if isinstance(o, str)]))
        rec.caption = text_of(data.get("caption"), 400)
        rec.search = words(rec.meta.blob, " ".join(rec.auto), " ".join(rec.chars), rec.caption)
        rec.styles = rec.meta.styles | styles_in(rec.search)

    def measure(self, fresh, look=True):
        """Read each new file's size (header only), newest first, publishing as it goes. Cached sizes need no read."""
        todo, waiting = [], [r for r in self.unsized if self.by_path.get(r.path) is r]
        for rec in waiting + fresh:
            if rec.type == "data":
                continue
            cached = self.dims.get(rec.path)
            if cached and cached[0] == rec.time:
                self.apply(rec, cached[1:])
            else:
                todo.append(rec)
        todo.sort(key=lambda r: -r.time)
        self.measuring = len(todo)
        self.publish()
        self.unsized = todo
        if not look:
            return
        gentle = self.latest.gentle
        size, readers = (200, 1) if gentle else (1000, 2)

        def probe(rec):
            self.pause()
            return (probe_video if rec.type == "video" else probe_image)(rec.preview or rec.path)
        with ThreadPoolExecutor(readers, thread_name_prefix="feed-probe") as pool:
            for i in range(0, len(todo), size):
                chunk = todo[i:i + size]
                rows = list(pool.map(probe, chunk))
                saves = []
                for rec, found in zip(chunk, rows):
                    self.apply(rec, found)
                    saves.append((rec.path, rec.time, *found))
                    self.dims[rec.path] = (rec.time, *found)
                self.store.put("INSERT OR REPLACE INTO dims VALUES(?,?,?,?,?)", saves)
                self.unsized = todo[i + size:]
                self.measuring = len(self.unsized)
                self.publish()
        self.measuring = 0

    def apply(self, rec, size):
        w, h, n = size
        rec.w, rec.h = w, h
        if n > 1 and rec.type == "image":
            rec.type, rec.frames = "animation", n

    def publish(self):
        recs = sorted((r for r in getattr(self, "all", ()) if r.w or r.type in ("data", "audio") or (r.type == "model" and not r.preview)),
                      key=lambda r: (-r.time, r.path))
        self.recs = recs
        self.version += 1
        self.ready = True

    def evidence_stamp(self):
        """Sizes and times of every file the review joins read, so unchanged evidence is not read again."""
        names = [self.home / "data/artpipe/catalog.sqlite3", self.home / "data/artpipe/catalog.sqlite3-wal",
                 self.home / "data/artpipe/feedback/owner.jsonl", self.home / REVIEW_LOG]
        out = []
        for path in names:
            try:
                st = path.stat()
                out.append((str(path), st.st_size, st.st_mtime_ns))
            except OSError:
                continue
        return tuple(out)

    def find_bundles(self):
        """Look for new and changed review bundles. With a pace, those older than a day are checked once an hour."""
        folder, now, gentle = self.output / "review", time.time(), self.latest.gentle
        every = not gentle or abs(now - self.bundled) >= RECHECK_SECONDS
        try:
            stamp = os.stat(folder).st_mtime_ns
            names = sorted(e.name for e in os.scandir(folder)) if every or stamp != self.bundle_dir else list(self.bundles)
        except OSError:
            stamp, names = None, []
        found = {}
        for name in names:
            old, path = self.bundles.get(name), folder / name / "review.json"
            if old and not every and now - old[0] / 1e9 > 86400:
                found[name] = old
                continue
            self.pause()
            try:
                st = path.stat()
                same = old and old[:2] == [st.st_mtime_ns, st.st_size]
                found[name] = old if same else [st.st_mtime_ns, st.st_size, *read_bundle(path)]
            except (FileNotFoundError, NotADirectoryError):
                continue
            except (OSError, ValueError, AttributeError, TypeError):
                if old:
                    found[name] = old
        changed = found != self.bundles
        if changed or every or stamp != self.bundle_dir:
            self.bundles, self.bundle_dir, self.bundled = found, stamp, now if every else self.bundled
            if self.latest.index:
                self.latest.index.put("bundles", dict(rows=found, dir=stamp, checked=self.bundled))
        return changed

    def rejoin(self, fresh=(), look=True):
        """Recompute review status from the evidence. Everything when it changed, else only the new records."""
        changed = look and self.find_bundles()
        stamp = self.evidence_stamp()
        if self.joins is None or changed or stamp != self.stamp:
            self.joins, self.stamp = Joins(self.home, self.output, self.bundles), stamp
            fresh = self.all
        for rec in fresh:
            rec.status, rec.verdicts, _ = self.joins.judge(rec)
        if fresh:
            self.publish()

    # --------------------------------------------------------------- tagging hooks

    def pending(self, limit):
        """Newest viewable images with no content hash yet: what the tagger should read next."""
        out = []
        for rec in self.recs:
            if rec.sha or rec.type not in ("image", "animation", "sheet") or rec.w < 48 or rec.h < 48:
                continue
            skip = self.skips.get(rec.path)
            if skip and skip[0] == rec.time:
                continue
            out.append(dict(path=rec.path, mtime=rec.time, illustration=rec.meta.illustration))
            if len(out) >= limit:
                break
        return out

    def accept(self, results):
        """Store tagger output (one dict per image) and update the records that share its hash."""
        hashes, tags, skips = [], [], []
        for r in results:
            rec = self.by_path.get(r.get("path"))
            if rec is None or r.get("mtime") != rec.time:
                continue
            if r.get("error") or not r.get("sha"):
                skips.append((rec.path, rec.time, str(r.get("error") or "unreadable")[:200]))
                self.skips[rec.path] = (rec.time, str(r.get("error") or ""))
                continue
            hashes.append((rec.path, rec.time, r["sha"], r.get("pixel")))
            self.hashes[rec.path] = (rec.time, r["sha"], r.get("pixel"))
            if r.get("data"):
                tags.append((r["sha"], time.time(), json.dumps(r["data"])))
                self.tags[r["sha"]] = r["data"]
        if hashes:
            self.store.put("INSERT OR REPLACE INTO hashes VALUES(?,?,?,?)", hashes)
        if tags:
            self.store.put("INSERT OR REPLACE INTO tags VALUES(?,?,?)", tags)
        if skips:
            self.store.put("INSERT OR REPLACE INTO skips VALUES(?,?,?)", skips)
        for path, _, sha, pixel in hashes:
            rec = self.by_path[path]
            if rec.sha != sha:
                rec.sha, rec.pixel = sha, pixel
                self.by_sha[sha].append(rec)
            data = self.tags.get(sha)
            if data:
                self.retag(rec, data)
            if self.joins:
                rec.status, rec.verdicts, _ = self.joins.judge(rec)
        if hashes or skips:
            self.version += 1

    # ------------------------------------------------------------------- queries

    def state(self):
        gentle = self.latest.gentle
        return dict(ready=self.ready, waiting=bool(gentle and gentle.waiting), indexed=len(self.recs), version=self.version, measuring=self.measuring,
                    error=self.error, tagged=sum(1 for r in self.recs if r.auto or r.caption))

    def visible(self, rec, f, include, exclude):
        t = rec.type
        if t in ("image", "sheet", "animation", "video"):
            return keeps(("animation" if t == "video" else t,), include, exclude)
        if t == "model":
            return f.m3d if rec.preview else not f.hide
        if t == "audio":
            return f.audio or not f.hide
        return not f.hide

    def select(self, f):
        key = (self.version, f.key)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        now = datetime.now()
        since = (now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=DATES[f.date] - 1)).timestamp() if DATES[f.date] else 0
        inc, exc = ({k: set(v) for k, v in side.items()} for side in (f.include, f.exclude))
        active = [(VALUES[n], inc[n], exc[n]) for n in VALUES if inc[n] or exc[n]]
        parsed = terms(f.q)
        rows = []
        for rec in self.recs:
            if rec.time < since or not self.visible(rec, f, inc["type"], exc["type"]):
                continue
            if active and not all(keeps(values(rec), i, e) for values, i, e in active):
                continue
            if f.min and min(rec.w, rec.h) < f.min:
                continue
            if parsed and not matches(rec, parsed):
                continue
            rows.append(rec)
        if f.sort == "oldest":
            rows.reverse()
        elif f.sort in ("largest", "smallest"):
            rows.sort(key=lambda r: (r.w * r.h, r.time), reverse=f.sort == "largest")
        if len(self.cache) > 12:
            self.cache.clear()
        self.cache[key] = rows
        return rows

    def query(self, params, offset=0, limit=PAGE):
        f = Filters(params)
        rows = self.select(f)
        page = rows[offset:offset + min(limit, 500)]
        return dict(total=len(rows), offset=offset, version=self.version, items=[self.tile(r) for r in page])

    @staticmethod
    def tile(rec):
        # Short keys: a page of tiles stays small however many thousand renders there are.
        item = dict(id=rec.id, w=rec.w or 256, h=rec.h or 256, t=rec.type, m=int(rec.time))
        if rec.frames > 1:
            item["n"] = rec.frames
        if rec.type in ("audio", "data") or (rec.type == "model" and not rec.preview):
            item["g"] = 1
        return item

    def facets(self):
        if self.facet_cache and self.facet_cache[0] == self.version:
            return self.facet_cache[1]
        counts = {k: Counter() for k in ("wf", "engine", "style", "subject")}
        statuses = Counter()
        for rec in self.recs:
            if rec.type in ("audio", "data", "model"):
                continue
            meta = rec.meta
            counts["wf"][meta.workflow or ""] += 1
            counts["engine"][meta.engine or ""] += 1
            counts["style"].update(rec.styles)
            counts["subject"].update(c for c in {meta.character, *rec.chars} if c)
            statuses[STATUSES[rec.status]] += 1
        out = {k: [[name, n] for name, n in c.most_common(60) if name] for k, c in counts.items()}
        out["status"] = dict(statuses)
        self.facet_cache = (self.version, out)
        return out

    def detail(self, key):
        rec = self.by_id.get(key)
        if rec is None:
            raise KeyError(key)
        meta = rec.meta
        status, bits, review = self.joins.judge(rec) if self.joins else (0, 0, dict(reviews=[], defects=[], owner=None))
        try:
            size = os.stat(rec.path).st_size
        except OSError:
            size = None
        rel = os.path.relpath(rec.path, self.output) if rec.path.startswith(str(self.output)) else rec.path
        return dict(
            id=rec.id, name=os.path.basename(rec.path), path=rel, type=rec.type, w=rec.w, h=rec.h, frames=rec.frames, bytes=size,
            time=rec.time, run=meta.run, step=meta.step, position=meta.order, workflow=meta.workflow, block=meta.block,
            engine=meta.engine, model=meta.model, seed=meta.seed, prompt=meta.prompt, character=meta.character,
            source=meta.source, worker=meta.worker, state=meta.state, tags=list(meta.tags), auto=list(rec.auto),
            chars=list(rec.chars), caption=rec.caption, styles=sorted(rec.styles), status=STATUSES[status],
            verdicts=[n for n, b in VERDICTS.items() if bits & b], review=review, tagged=bool(rec.sha and (rec.auto or rec.caption)),
            media=("/feed/file/" if rec.type == "data" else "/media/") + rec.id, thumb=not (rec.type in ("audio", "data") or (rec.type == "model" and not rec.preview)),
            preview=("/media/" + self.by_path[rec.preview].id) if rec.preview and rec.preview in self.by_path else None,
            sequence=rec.frames > 1 and rec.id in self.latest.sequences,
            manifest=bool(meta.run))

    def manifest(self, key):
        rec = self.by_id[key]
        run = self.rundir(os.path.dirname(rec.path))
        if not run:
            raise KeyError(key)
        root = next(r for r in self.latest.roots if run.startswith(str(r)))
        return contained(root, Path(run).relative_to(root) / "manifest.json")

    def file(self, key):
        """A listed file of any type, for download. Must still sit inside a scanned root."""
        rec = self.by_id[key]
        root = next(r for r in self.latest.roots if rec.path.startswith(str(r)))
        path = contained(root, Path(rec.path).relative_to(root))
        if not path.is_file():
            raise ValueError("Not a file")
        return path

    # ----------------------------------------------------------------- thumbnails

    def thumb(self, key):
        """Path of a cached WebP thumbnail (360 px wide, original aspect), made on first use."""
        rec = self.by_id[key]
        src = rec.preview or rec.path
        if rec.type in ("audio", "data") or (rec.type == "model" and not rec.preview):
            raise KeyError(key)
        name = hashlib.sha1(f"{src}\0{rec.time}".encode()).hexdigest()[:24]
        dest = contained(self.home, f"{CACHE}/thumbs/{name[:2]}/{name}.webp")
        with THUMBS:
            if dest.is_file():
                return dest
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                if rec.type == "video" or not make_thumb(src, temp):
                    ffmpeg_thumb(src, temp)
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
        return dest


def make_thumb(src, dest):
    from PIL import Image
    try:
        with Image.open(src) as im:
            im.seek(0)
            if im.width * im.height > 60_000_000:
                return False  # a huge picture is scaled by ffmpeg, which streams it instead of holding every pixel
            if im.format == "JPEG":
                im.draft("RGB", (THUMB * 2, THUMB * 2))
            alpha = "A" in im.getbands() or "transparency" in im.info
            if im.mode in ("I;16", "I", "F"):
                im = im.point(lambda v: v / 256).convert("L") if im.mode == "I;16" else im.convert("L")
            im = im.convert("RGBA" if alpha else "RGB")
            if im.width > THUMB:
                im = im.resize((THUMB, max(1, round(im.height * THUMB / im.width))), Image.LANCZOS)
            im.save(dest, "WEBP", quality=82, method=2)
        return True
    except Exception:
        return False


def ffmpeg_thumb(src, dest):
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-threads", "1", "-protocol_whitelist", "file,pipe",
                    "-i", str(src), "-frames:v", "1", "-vf", f"scale='min({THUMB},iw)':-2", "-threads", "1", "-f", "webp", str(dest)],
                   capture_output=True, check=True, timeout=30)


def params_of(query):
    return parse_qs(query, keep_blank_values=False)
