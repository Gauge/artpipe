"""Preflight work areas before changing files in a reusable directory."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile


def unlinked(path):
    """Return the mode or None. Never follow a link, including a dangling one."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    directory = stat.S_ISDIR(info.st_mode)
    if ((not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1))
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"{path} is a link or special file. Choose a separate working folder.")
    return info.st_mode


def destination(base, relative):
    """Every existing component below the trusted base must be a private file or real directory."""
    relative = Path(relative)
    if relative.anchor or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Expected a path inside {base}: {relative}")
    path = Path(base)
    for name in relative.parts:
        path = path / name
        unlinked(path)
    return path


def check_tree(path, *, protected=None):
    """Check the entire subtree before the first write. Never traverse linked directories."""
    mode = unlinked(path)
    if mode is None or not stat.S_ISDIR(mode):
        return
    for entry in path.iterdir():
        if entry.name == protected:
            raise ValueError(f"{entry} belongs to another source folder. Move that folder outside the working area.")
        check_tree(entry, protected=protected)


def empty_folder(path):
    """Claim a new or empty destination before writing any part of a result."""
    folder = Path(path)
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        if folder.is_symlink() or not folder.is_dir() or any(folder.iterdir()):
            raise ValueError(f"{folder} already exists. Please choose another output folder.") from None


def unused(*paths):
    """For a single output, or a stage written beside its input files."""
    seen = set()
    for path in paths:
        if os.path.lexists(path) or Path(path).resolve() in seen:
            raise ValueError(f"{path} already exists. Choose a new output path.")
        seen.add(Path(path).resolve())


def new_text(path, text):
    """Reject existing reports and aliases even if they appear after a preflight."""
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text)


def spare(path):
    """Keep earlier backups intact when the same work is retried."""
    candidate = path
    number = 1
    while os.path.lexists(candidate):
        candidate = path.with_name(f"{path.stem}-{number}{path.suffix}")
        number += 1
    return candidate


def component(name):
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name or ":" in name:
        raise ValueError(f"Expected a single filename, got {name!r}")
    return name


def atomic_text(path, text):
    """Replace an owned state file without borrowing any existing scratch name."""
    unlinked(path)
    stream = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recorded_files(folder, kind, names, inputs=()):
    """Preflight fixed outputs in a shared folder. Never claim unrelated siblings."""
    folder = Path(folder)
    unlinked(folder)
    marker = folder / f".artpipe-{component(kind)}.json"
    paths = {name: destination(folder, name) for name in names}
    protected = {Path(p).resolve() for p in inputs if p}
    for path in (marker, *paths.values()):
        if path.resolve() in protected:
            raise ValueError(f"{path} is in use as an input. Choose another output path.")
    previous = {}
    if unlinked(marker) is not None:
        if not marker.is_file():
            raise ValueError(f"Expected an ownership record at {marker}")
        record = json.loads(marker.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("kind") != kind or not isinstance(record.get("files"), dict):
            raise ValueError(f"Unrecognized ownership record at {marker}")
        previous = record["files"]
    for name, path in paths.items():
        if path.exists() and (name not in previous or not path.is_file() or previous[name] != _digest(path)):
            raise ValueError(f"Unrecognized or edited output {path}. Choose another output path.")

    def finish():
        files = {name: _digest(path) for name, path in paths.items() if path.is_file()}
        atomic_text(marker, json.dumps({"kind": kind, "files": files}))

    return finish


def report_folder(folder, kind, inputs=(), *, create=True):
    """Allow rerunning a report only over its own unchanged working files."""

    folder = Path(folder)
    check_tree(folder)
    resolved = folder.resolve()
    for path in inputs:
        if path and Path(path).resolve().is_relative_to(resolved):
            raise ValueError(f"Choose a report folder separate from {path}")
    marker = folder / ".artpipe-report.json"

    def snapshot():
        files = {}
        for path in folder.rglob("*"):
            if path != marker and path.is_file():
                files[path.relative_to(folder).as_posix()] = _digest(path)
        return {"kind": kind, "files": files}

    if folder.exists() and any(folder.iterdir()):
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != snapshot():
            raise ValueError(f"Unrecognized or edited files in {folder}. Choose a new report folder.")
    if create:
        folder.mkdir(parents=True, exist_ok=True)

    def finish():
        check_tree(folder)
        atomic_text(marker, json.dumps(snapshot()))

    return finish


def _prepare_work(base, relative, kind, inputs):
    folder = destination(base, relative)
    finish = report_folder(folder, "work-" + kind, inputs)
    mark = folder / ".artpipe-work"
    if any(folder.iterdir()):
        if not mark.is_file() or mark.read_text(encoding="utf-8") != kind:
            raise ValueError(f"Unrecognized working folder {folder}. Choose a new work path.")
    else:
        new_text(mark, kind)
    return folder, finish


def work_folder(base, relative, kind, inputs=()):
    """Claim or validate an existing work folder without adopting future additions."""
    folder, finish = _prepare_work(base, relative, kind, inputs)
    finish()
    return folder


@contextmanager
def managed_work(base, relative, kind, inputs=()):
    """Checkpoint even partial work on a normal exception, for a verified retry."""
    folder, finish = _prepare_work(base, relative, kind, inputs)
    try:
        yield folder
    finally:
        finish()
