"""Finished rounds on disk, so that a split goes on from the last one after a stop or a change.

One folder: `NN.json` for each finished round (00 is the plan before the first), `arrays/` with every picture and mask once,
named by its content, `drawings/` with every drawing named by what was asked, and `choice/` with the drawings to choose from.
A round file is written last and in one move, so a file that is there is whole. Arrays are read without pickle."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

VERSION = 2                                             # 2: the plan knows what stays on a person (`layer_signs.staying`)
BATCH = 8                                               # max unsaved edits per runner call so others get their turn on the card
CURRENT = ContextVar("round_findings", default=None)
LARGEST = 2_000_000                                     # bytes of a text file whose own paths are looked at in `asked`
_IMPORT_LINE = re.compile(
    r"^[ \t]*(?:from[ \t]+(\.*[A-Za-z_][\w.]*|\.+)[ \t]+import[ \t]+(\([^)]*\)|[^\n#\\]+)|import[ \t]+([^\n#\\]+))",
    re.M,
)
_IMPORT_CACHE: dict[str, tuple[tuple[str, int, tuple[str, ...]], ...]] = {}
_CORRUPT_ERRORS = (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile, zlib.error)


def _sha(data):
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _same_inode(a: Path, b: Path) -> bool:
    try:
        sa, sb = a.stat(), b.stat()
        return sa.st_dev == sb.st_dev and sa.st_ino == sb.st_ino
    except OSError:
        return False


def _atomic_write(path: Path, write_fn) -> None:
    """Write `path` via a unique temp file in the same directory and `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            write_fn(f)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_image(image, path, *, mode=None, **kwargs) -> Path:
    """Write a PIL Image or ndarray to a new file and atomically rename it over `path`."""
    from PIL import Image

    dest = Path(path)
    im = image if isinstance(image, Image.Image) else (Image.fromarray(image, mode) if mode is not None else Image.fromarray(image))
    ext = dest.suffix.lower()
    fmt = kwargs.pop("format", None) or ("PNG" if ext == ".png" else Image.registered_extensions().get(ext, "PNG"))
    _atomic_write(dest, lambda f: im.save(f, format=fmt, **kwargs))
    return dest


def save_json(data, path, *, indent=None, trailing_newline: bool = False, **kwargs) -> Path:
    """Write JSON to a new file and atomically rename it over `path`."""
    dest = Path(path)
    text = json.dumps(data, indent=indent, **kwargs) + ("\n" if trailing_newline else "")
    raw = text.encode("utf-8")
    _atomic_write(dest, lambda f: f.write(raw))
    return dest


def save_text(text: str, path) -> Path:
    """Write UTF-8 text to a new file and atomically rename it over `path`."""
    dest = Path(path)
    raw = text.encode("utf-8")
    _atomic_write(dest, lambda f: f.write(raw))
    return dest


def append_text(text: str, path) -> Path:
    """Append UTF-8 text without writing in place into an existing (possibly hardlinked) file."""
    dest = Path(path)
    prior = dest.read_text(encoding="utf-8") if dest.is_file() else ""
    return save_text(prior + text, dest)


def _link(src, dst):
    src, dst = Path(src), Path(dst)
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except FileExistsError:
        return
    except OSError:
        _atomic_write(dst, lambda f: f.write(src.read_bytes()))


def _link_replace(src, dst):
    """Hardlink `src` onto `dst` atomically, falling back to an atomic copy when linking is impossible."""
    src, dst = Path(src), Path(dst)
    if _same_inode(src, dst):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.unlink(missing_ok=True)
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _link_tree(src, dst):
    """Mirror directory `src` into `dst` with hardlinks (copying where linking is not possible)."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if not src.is_dir():
        return
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        if any(p.startswith(".finding-") or p.endswith(".part") for p in rel.parts):
            continue
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            _link_replace(path, target)


def detach_linked(folder, *, keep=()):
    """Unlink any hardlinked files (`st_nlink > 1`) under `folder` before a stage writes there.

    Only names inside `folder` are removed; other runs and the findings store keep their own
    directory entries and content untouched. Paths in `keep` are left in place.
    """
    from owned_paths import unlinked
    folder = Path(folder)
    unlinked(folder)
    if not folder.is_dir():
        return []
    keep_resolved = {Path(p).resolve() for p in keep if p is not None}
    removed = []
    for path in list(folder.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if keep_resolved and path.resolve() in keep_resolved:
            continue
        try:
            if path.stat().st_nlink > 1:
                path.unlink()
                removed.append(path)
        except OSError:
            pass
    return removed


def _valid_png(path: Path) -> bool:
    """Fast structural check that `path` is a whole PNG file (header + IEND trailer)."""
    try:
        size = path.stat().st_size
        if size < 24:
            return False
        with path.open("rb") as f:
            head = f.read(8)
            if head != b"\x89PNG\r\n\x1a\n":
                return False
            f.seek(max(0, size - 16))
            tail = f.read(16)
            return b"IEND" in tail
    except OSError:
        return False


def _extract_imports(path: Path, digest: str) -> tuple[tuple[str, int, tuple[str, ...]], ...]:
    cached = _IMPORT_CACHE.get(digest)
    if cached is not None:
        return cached
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return ()
    entries = []
    for match in _IMPORT_LINE.finditer(text):
        from_mod, from_names, bare_names = match.groups()
        if from_mod:
            level = len(from_mod) - len(from_mod.lstrip("."))
            mod = from_mod[level:]
            names = []
            for raw in from_names.strip("() \n\r\t").replace("\n", ",").split(","):
                name = raw.strip().split(" as ")[0].strip()
                if name and name != "*" and name.isidentifier():
                    names.append(name)
            entries.append((mod, level, tuple(names)))
        elif bare_names:
            for raw in bare_names.split(","):
                name = raw.strip().split(" as ")[0].strip()
                if name:
                    entries.append((name, 0, ()))
    result = tuple(entries)
    _IMPORT_CACHE[digest] = result
    return result


def _imported_code_hashes(root: Path, tools: Path, entries: tuple[Path, ...]) -> dict[str, str]:
    """Hash every project `.py` module imported directly or transitively from `entries` or loaded in `sys.modules`."""
    root = root.resolve()
    search = (tools.resolve(), root)
    hashes: dict[str, str] = {}
    queue: list[Path] = [p.resolve() for p in entries if p.is_file()]
    for mod in list(sys.modules.values()):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        p = Path(mod_file)
        if p.suffix == ".py" and p.is_file():
            rp = p.resolve()
            if rp.is_relative_to(root):
                queue.append(rp)

    def resolve_name(base_dir: Path, name: str, level: int) -> list[Path]:
        if level > 0:
            pkg = base_dir
            for _ in range(level - 1):
                pkg = pkg.parent
            bases = (pkg,)
        else:
            bases = search
        parts = [p for p in name.split(".") if p] if name else []
        found = []
        for base in bases:
            cand = base.joinpath(*parts) if parts else base
            for p in (cand.with_suffix(".py"), cand / "__init__.py"):
                if p.is_file():
                    rp = p.resolve()
                    if rp.is_relative_to(root):
                        found.append(rp)
        return found

    visited: set[Path] = set()
    while queue:
        cur = queue.pop()
        if cur in visited:
            continue
        visited.add(cur)
        try:
            digest = content(cur)
        except OSError:
            continue
        hashes[cur.relative_to(root).as_posix()] = digest
        base_dir = cur.parent
        for mod, level, names in _extract_imports(cur, digest):
            for p in resolve_name(base_dir, mod, level):
                if p not in visited:
                    queue.append(p)
            for name in names:
                sub = f"{mod}.{name}" if mod else name
                for p in resolve_name(base_dir, sub, level):
                    if p not in visited:
                        queue.append(p)
    return hashes


def array_id(value):
    import numpy as np

    a = np.ascontiguousarray(value)
    return _sha(f"{a.dtype.str}{a.shape}".encode() + hashlib.blake2b(a, digest_size=16).digest())


@contextmanager
def measuring(saves):
    token = CURRENT.set(saves)
    try:
        yield
    finally:
        CURRENT.reset(token)


def content(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, lambda: hashlib.blake2b(digest_size=16)).hexdigest()


def asked(step, seed):
    """The name of a drawing: what was asked for, with files by content and without the step's own name."""
    import numpy as np

    def plain(value):
        if isinstance(value, np.ndarray):
            return {"array": array_id(value)}
        if type(value).__module__.startswith("PIL."):
            return {"image": [value.mode, array_id(np.asarray(value))]}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, slice):
            return {"slice": [value.start, value.stop, value.step]}
        if isinstance(value, (set, frozenset)):
            return {"set": [plain(v) for v in sorted(value)]}
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        if isinstance(value, Path) or isinstance(value, str) and value.startswith("/"):
            path = Path(value)
            if path.is_file():
                if path.suffix == ".json" and path.stat().st_size < LARGEST:      # a graph names its pictures by path
                    return {"json": plain(json.loads(path.read_text(encoding="utf-8-sig")))}
                return {"file": content(path)}
        return value if isinstance(value, (int, float, bool, type(None))) else str(value)
    return _sha(json.dumps([plain({k: v for k, v in step.items() if k != "id"}), int(seed)], sort_keys=True).encode())


def readable(doc, name="this file"):
    """`doc`, if it is a saved round that this version may go on from; its plan was made with the rules of its own version."""
    if not isinstance(doc, dict) or doc.get("schema") != "artpipe.rounds" or not isinstance(doc.get("version"), int) or doc["version"] > VERSION:
        raise ValueError(f"{name} is no saved round of this version: give resume a file NN.json from steps/rounds of a layerise run")
    if doc["version"] < VERSION:
        raise ValueError(f"{name} was saved by an older version, so start the step again without resume")
    return doc


def remaining_rounds(doc):
    """Read only the names in the saved schedule, without loading any image arrays."""
    state = dict(doc["state"]["$dict"])
    plan = dict(state["todo"]["$dict"])
    return plan["rounds"][doc["round"]:]


def names_only(doc):
    """The state of a saved round without its pictures and masks, for what can be told from the names."""
    def plain(value):
        if isinstance(value, list):
            return [plain(v) for v in value]
        if not isinstance(value, dict):
            return value
        (kind, inner), = value.items()
        return None if kind == "$array" else {k if isinstance(k, (str, int)) else str(k): plain(v) for k, v in inner} if kind == "$dict" else [plain(v) for v in inner]
    return plain(doc["state"])


def some_of(path, *keys):
    """Only these parts of the state of a saved round, as reading all of its pictures takes long."""
    path = Path(path)
    saves = Saves.__new__(Saves)
    saves.folder = path.parent
    state = json.loads(path.read_text(encoding="utf-8"))["state"]["$dict"]
    return {k: saves._unpack(v) for k, v in state if k in keys}


class Saves:
    def __init__(self, folder, older=None):
        """`older`: a round file of an earlier run to go on from. What it needs is linked here, so this folder is whole too."""
        self.folder, self.start, self.reused, self.later = Path(folder), None, 0, []
        self.findings = None
        self.reuse_rounds = False                       # whether finished rounds may be taken over, now or by a later run
        self.origin = Path(older) if older is not None else None
        self.fallback_note = None
        self.folder.mkdir(parents=True, exist_ok=True)
        if older is None:
            return
        older = Path(older)
        self.start = readable(json.loads(older.read_text(encoding="utf-8")), older.name)
        start_round = int(self.start["round"])
        if older.parent.resolve() == self.folder.resolve():
            for path in sorted(self.folder.glob("*.json")):
                if (m := re.fullmatch(r"(\d+)\.json", path.name)) and int(m.group(1)) > start_round:
                    self.later.append(path.name)
            return
        self._take_round_files(older.parent, start_round)
        for kind in ("arrays", "drawings", "findings"):
            base = older.parent / kind
            if not base.is_dir():
                continue
            for path in base.rglob("*"):
                rel = path.relative_to(older.parent)
                if not path.is_file() or any(p.startswith(".finding-") or p.endswith(".part") for p in rel.parts):
                    continue
                dst = self.folder / rel
                if kind == "drawings" and path.name == "done" and path.stat().st_size == 0:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with dst.open("x", encoding="utf-8") as f:
                            f.write("ok\n")
                    except FileExistsError:
                        pass
                else:
                    _link(path, dst)

    def _take_round_files(self, origin, start_round):
        for path in origin.glob("*.json"):
            if (m := re.fullmatch(r"(\d+)\.json", path.name)) and int(m.group(1)) <= start_round:
                _link(path, self.folder / path.name)
        for path in (origin / "choice").glob("*.png"):
            if (m := re.match(r"(\d+)_", path.name)) and int(m.group(1)) <= start_round:
                _link(path, self.folder / "choice" / path.name)
        for path in (origin / "looks").glob("*"):
            if (m := re.match(r"(\d+)_", path.name)) and int(m.group(1)) <= start_round and path.is_file():
                _link(path, self.folder / "looks" / path.name)

    def ensure_whole_start(self):
        """Ensure `self.start` unpacks cleanly; if a saved round's array is damaged, fall back to the last whole round."""
        if self.start is None:
            return None
        try:
            state = self._unpack(self.start["state"])
            self._held = state
            return state
        except _CORRUPT_ERRORS:
            broken = int(self.start["round"])
            roots = [self.folder]
            if self.origin is not None and self.origin.parent.resolve() != self.folder.resolve():
                roots.append(self.origin.parent)
            for number in range(broken - 1, -1, -1):
                for base in roots:
                    cand = base / f"{number:02d}.json"
                    try:
                        doc = readable(json.loads(cand.read_text(encoding="utf-8")), cand.name)
                        state = self._unpack(doc["state"])
                    except _CORRUPT_ERRORS:
                        continue
                    self.start = doc
                    self._held = state
                    self.fallback_note = (
                        f"Saved round {broken:02d} had a damaged array; fell back to round {number:02d} to work it out again."
                    )
                    if base.resolve() != self.folder.resolve():
                        self._take_round_files(base, number)
                    return state
            raise

    def advance(self, step):
        """Take the contiguous, completed suffix of a checkpoint when its answers, inputs and arrays are whole."""
        if not self.reuse_rounds or self.origin is None:
            return []
        previous, adopted, last_state = self.origin, [], None
        for number in range(self.start["round"] + 1, self.start["round"] + 1 + int(self.start["settings"].get("rounds") or 0)):
            path = previous.with_name(f"{number:02d}.json")
            try:
                doc = readable(json.loads(path.read_text(encoding="utf-8")), path.name)
            except (OSError, ValueError):
                break
            if doc.get("round") != number or doc.get("reuse") != [self.findings, content(previous)]:
                break
            old = doc["settings"]
            if bool(old.get("review_rounds")) != bool(step.get("review_rounds")):
                break
            if any([v for v in old.get(key, ()) if v["round"] <= number] !=
                   [v for v in step.get(key, ()) if v["round"] <= number] for key in ("picks", "again")):
                break
            try:
                unpacked = self._unpack(doc["state"])
            except _CORRUPT_ERRORS:
                self.fallback_note = (
                    f"Saved round {number:02d} had a damaged array and was not adopted; "
                    f"continuing from round {self.start['round']:02d}."
                )
                break
            self.start, previous, last_state = doc, path, unpacked
            adopted.append(number)
        if adopted:
            self._held = last_state
            if previous.parent.resolve() != self.folder.resolve():
                self._take_round_files(previous.parent, adopted[-1])
        return adopted

    def _pack(self, value):
        import numpy as np

        if isinstance(value, np.ndarray):
            value = np.ascontiguousarray(value)
            name = array_id(value)
            path = self.folder / "arrays" / f"{name}.npz"
            if not path.is_file():
                _atomic_write(path, lambda f: np.savez_compressed(f, a=value))
            return {"$array": name}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {"$dict": [[self._pack(k), self._pack(v)] for k, v in value.items()]}
        if isinstance(value, (set, frozenset)):
            return {"$set": sorted(value)}
        if isinstance(value, tuple):
            return {"$tuple": [self._pack(v) for v in value]}
        if isinstance(value, list):
            return [self._pack(v) for v in value]
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise TypeError(f"a round cannot keep a {type(value).__name__}")

    def _unpack(self, value):
        import numpy as np

        if isinstance(value, list):
            return [self._unpack(v) for v in value]
        if not isinstance(value, dict):
            return value
        (kind, inner), = value.items()
        if kind == "$array":
            from owned_paths import unlinked
            unlinked(self.folder / "arrays")
            if not isinstance(inner, str) or not re.fullmatch("[0-9a-f]{32}", inner):
                raise ValueError("Invalid cached array id")
            path = self.folder / "arrays" / f"{inner}.npz"
            if path.is_symlink():
                raise ValueError(f"Linked cached array {path.name}")
            try:
                with np.load(path, allow_pickle=False) as f:
                    return f["a"]
            except _CORRUPT_ERRORS as exc:
                path.unlink(missing_ok=True)
                raise ValueError(f"corrupt cached array {path.name}: {exc}") from exc
        if kind == "$dict":
            return {self._unpack(k): self._unpack(v) for k, v in inner}
        return {"$set": set, "$tuple": tuple}[kind](self._unpack(inner))

    def save(self, number, state, settings=None, *, complete=False):
        """Keep the state after round `number`."""
        doc = {"schema": "artpipe.rounds", "version": VERSION, "round": number, "settings": settings or {}, "state": self._pack(state)}
        path = self.folder / f"{number:02d}.json"
        if complete and self.reuse_rounds and (parent := self.folder / f"{number - 1:02d}.json").is_file():
            doc["reuse"] = [self.findings, content(parent)]
        data = json.dumps(doc).encode("utf-8")
        _atomic_write(path, lambda f: f.write(data))

    def answered(self, **settings):
        """Put answers that no round had to wait for into the newest saved round, so that the next resume knows them. The rounds before stay as they are."""
        path = max((p for p in self.folder.glob("*.json") if p.stem.isdigit()), key=lambda p: int(p.stem), default=None)
        doc = json.loads(path.read_text(encoding="utf-8")) if path else None
        if doc and any(doc["settings"].get(k) != v for k, v in settings.items()):
            doc["settings"].update(settings)
            data = json.dumps(doc).encode("utf-8")
            _atomic_write(path, lambda f: f.write(data))

    def state(self, keep=False):
        """What was saved. With `keep` the next call gets the same arrays and does not read them once more."""
        held, self._held = getattr(self, "_held", None), None
        held = held or self._unpack(self.start["state"])
        if keep:
            self._held = held
        return held

    def hold(self, state):
        """The next `state` is this one: the saved round with what was added to it (`layer_added`). The file stays as it is."""
        self._held = state

    def bind_findings(self, source, *, seed, settings, engine):
        """Pin the dependencies once before inspecting any picture in this call."""
        import cutout
        import execution
        import layer_depth
        import segment
        import setup_settings
        from paths import runtime_home

        def installed(resolve):
            try:
                path = resolve()
                stat = path.stat()
                return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns]
            except OSError:
                return None

        tools = Path(__file__).resolve().parent
        root = tools.parents[1]
        locks = root / "workflows" / "artpipe"
        workflows = {p.relative_to(root).as_posix(): content(p) for p in sorted(locks.rglob("*.json")) if p.is_file()}
        models = {name: content(locks / name) for name in ("weights.lock.json", "sdxl.lock.json") if (locks / name).is_file()}
        models.update(sam3=installed(segment.find_sam3_weights),
                      cut=installed(lambda: cutout.find_weights(engine)),
                      depth=installed(lambda: layer_depth.model_dir() / "model.safetensors"))
        for model in ("fastdiag-face", "fastdiag-hands"):
            models[model] = [content(p) for p in sorted((runtime_home / "models" / model).glob("*.onnx"))]
        code = {
            **execution.fingerprint(tools, root),
            **_imported_code_hashes(root, tools, (tools / "layer_steps.py", tools / "layer_saves.py")),
        }
        self.findings = asked({
            "source": content(source),
            "code": code,
            "workflows": workflows,
            "models": models,
            "settings": settings,
            "device": setup_settings.configured_gpu_device(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }, seed)

    def finding_key(self, kind, inputs):
        """A measurement depends on its operation, inputs and the effective round settings."""
        return asked({"kind": kind, "inputs": inputs, "round": self.findings}, 0)

    def _finding_intact(self, home: Path, *, need_files: bool = False, require_file: str | None = None) -> bool:
        try:
            doc = json.loads((home / "result.json").read_text(encoding="utf-8"))
            self._unpack(doc)
        except _CORRUPT_ERRORS:
            return False
        if need_files and not (home / "files").is_dir():
            return False
        if require_file is not None:
            target = home / "files" / require_file
            if not target.is_file():
                return False
            if target.suffix.lower() == ".png" and not _valid_png(target):
                return False
        return True

    def recalled(self, key, folder=None):
        home = self.folder / "findings" / key
        if folder is not None and not (home / "files").is_dir():
            return False, None
        try:
            value = self._unpack(json.loads((home / "result.json").read_text(encoding="utf-8")))
            if folder is not None:
                _link_tree(home / "files", Path(folder))
        except _CORRUPT_ERRORS:
            return False, None
        return True, value

    def remember(self, key, value, folder=None, *, require_file: str | None = None):
        parent = self.folder / "findings"
        parent.mkdir(exist_ok=True)
        final = parent / key
        need_files = folder is not None
        with tempfile.TemporaryDirectory(dir=parent, prefix=".finding-") as scratch:
            staged = Path(scratch) / "complete"
            staged.mkdir()
            if need_files:
                _link_tree(folder, staged / "files")
            (staged / "result.json").write_text(json.dumps(self._pack(value)), encoding="utf-8")
            try:
                staged.rename(final)
                return
            except OSError:
                if self._finding_intact(final, need_files=need_files, require_file=require_file):
                    return
            # Half-written or corrupt existing directory: move it into our scratch so it is cleaned up, then publish staged.
            stale = Path(scratch) / "stale"
            try:
                final.rename(stale)
            except OSError:
                pass
            try:
                staged.rename(final)
            except OSError:
                if not self._finding_intact(final, need_files=need_files, require_file=require_file):
                    raise

    def measure_many(self, kind, items, run_batch):
        """Recall cached findings for `items` (`(inputs, folder[, keep])`), detach linked files
        in every missed folder before running `run_batch(missed_indices)`, and remember each result."""
        found, todo = [None] * len(items), []
        for idx, item in enumerate(items):
            inputs, folder, keep = item if len(item) == 3 else (*item, ())
            key = self.finding_key(kind, inputs)
            hit, found[idx] = self.recalled(key, folder)
            if not hit:
                if folder is not None:
                    detach_linked(folder, keep=keep)
                todo.append((idx, key, folder))
        if todo:
            fresh = run_batch([idx for idx, _, _ in todo])
            for (idx, key, folder), answer in zip(todo, fresh, strict=True):
                self.remember(key, answer, folder)
                found[idx] = answer
        return found

    def measure(self, kind, inputs, run, *, folder=None, keep=()):
        return self.measure_many(kind, [(inputs, folder, keep)], lambda _: [run()])[0]

    def cached(self, step, seed):
        """Folder of a drawing already finished on disk for `(step, seed)`, or None."""
        home = self.folder / "drawings" / asked(step, seed)
        return home if (home / "done").is_file() else None

    def _save_one(self, step, seed, rep, folder):
        if rep.get("state") == "ok" and folder is not None:
            home = self.folder / "drawings" / asked(step, seed)
            for path in Path(folder).glob("*.png"):
                _atomic_write(home / path.name, lambda f, p=path: f.write(p.read_bytes()))
            _atomic_write(home / "done", lambda f: f.write(b"ok\n"))

    def runner(self, inner, batch=BATCH):
        """`inner` with a memory: cached drawings come from disk; unsaved ones go out together in chunks of at most `batch`.

        When `inner` exposes `_on_step` (as `layer_fill_model.render_runner` does), every finished drawing is kept on disk
        immediately so a stop in the middle of a batch loses at most the drawing under way."""
        step_cap = max(1, int(batch))

        def run(steps, seed):
            reports, dirs, todo = {}, {}, []
            for step in steps:
                home = self.cached(step, seed)
                if home is not None:
                    self.reused += 1
                    reports[step["id"]], dirs[step["id"]] = {"id": step["id"], "state": "ok"}, home
                else:
                    todo.append(step)
            for offset in range(0, len(todo), step_cap):
                chunk = todo[offset:offset + step_cap]
                by_id = {s["id"]: s for s in chunk}
                saved = set()

                def on_step(sid, rep, folder, _by_id=by_id, _saved=saved):
                    if sid in _by_id and sid not in _saved and rep.get("state") == "ok" and folder is not None:
                        self._save_one(_by_id[sid], seed, rep, folder)
                        _saved.add(sid)

                hooked = hasattr(inner, "_on_step")
                prev_hook = getattr(inner, "_on_step", None) if hooked else None
                if hooked:
                    inner._on_step = on_step
                try:
                    told, made = inner(chunk, seed)
                finally:
                    if hooked:
                        inner._on_step = prev_hook
                reports.update(told)
                dirs.update(made)
                for step in chunk:
                    sid = step["id"]
                    if sid not in saved:
                        self._save_one(step, seed, told.get(sid, {}), made.get(sid))
            return reports, dirs
        return run

    def choice(self, number):
        """`kept(thing, name, picture)` for round `number`: writes a drawing to choose from and returns its place in the run."""
        def kept(thing, name, picture):
            path = self.folder / "choice" / f"{number:02d}_{thing}_{name}.png"
            path.parent.mkdir(exist_ok=True)
            if self.findings is None:
                save_image(picture, path, compress_level=3)
            else:
                key = self.finding_key("choice-picture", array_id(picture))
                image = self.folder / "findings" / key / "files" / "choice.png"
                if not _valid_png(image):
                    with tempfile.TemporaryDirectory(dir=self.folder, prefix=".finding-") as scratch:
                        save_image(picture, Path(scratch) / "choice.png", compress_level=3)
                        self.remember(key, True, scratch, require_file="choice.png")
                if not _same_inode(image, path) and (not _valid_png(path) or content(path) != content(image)):
                    _link_replace(image, path)
            return f"steps/rounds/choice/{path.name}"
        return kept
