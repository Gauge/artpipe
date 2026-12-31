"""Record and validate ComfyUI snapshot links without opening their weights."""

import os
from pathlib import Path
import re
import stat

import weight_pins


def placement(root, target):
    try:
        return os.path.relpath(target, root)
    except ValueError:  # Windows volumes need an absolute destination.
        return str(target)


def _path(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or len(rel.parts) < 2 or rel.parts[0] != "models" or ".." in rel.parts:
        raise ValueError(f"Invalid snapshot model link: {relative}")
    link = root / "comfyui" / rel
    if link.parent.resolve() != link.parent:
        raise ValueError(f"Snapshot model link has a symlinked parent: {relative}")
    return link


def _target(link, raw, relative):
    try:
        return (link.parent / raw).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Cannot resolve snapshot model link target for {relative}: {link.parent / raw} ({exc})") from exc


def _pinned_digests(root):
    from model_records import fetched_records
    from model_registry import load_locks

    try:
        fetched = fetched_records(root)
    except (OSError, ValueError):
        fetched = {}  # Local download metadata is optional in a rollback snapshot.
    pins = {}
    for row in [*load_locks(), *fetched.values()]:
        path, size, sha = row.get("path"), row.get("bytes"), row.get("sha256")
        if (isinstance(path, str) and isinstance(size, int) and isinstance(sha, str)
                and re.fullmatch(r"[0-9a-fA-F]{64}", sha)):
            pins.setdefault((path, size), set()).add(sha.lower())
    return pins


def _matches_type(mode, kind):
    return stat.S_ISDIR(mode) if kind == "directory" else stat.S_ISREG(mode)


def _entries(state):
    yield from ((rel, target, "directory") for rel, target in state["local_model_links"].items())
    yield from ((rel, pin["target"], "file") for rel, pin in state.get("model_file_links", {}).items())


def capture(root, state):
    """Keep link text for restore and metadata for external destinations."""
    groups = {"models": {}, "files": {}, "external": {}}
    pins = None
    for rel, recorded, kind in _entries(state):
        link = _path(root, rel)
        raw = os.readlink(link)
        dest = _target(link, raw, rel)
        info = dest.stat()
        if placement(root, dest) != recorded or not _matches_type(info.st_mode, kind):
            raise ValueError(f"Model link changed during snapshot: {rel}")
        groups["models" if kind == "directory" else "files"][rel] = raw
        if dest.is_relative_to(root):
            continue
        row = {"target": str(dest), "bytes": info.st_size, "kind": kind}
        if kind == "file":
            if pins is None:
                pins = _pinned_digests(root)
            declared = pins.get((f"comfyui/{rel}", info.st_size), set()) | pins.get((rel, info.st_size), set())
            known = next(iter(declared)) if len(declared) == 1 else weight_pins.cached_digest(root, dest)
            if known:
                row["sha256"] = known
        groups["external"][rel] = row
    return groups


def restore_targets(root, state, links):
    """Fail before changing the installation if a recorded link cannot be restored."""
    external = links.get("external", {})  # Old snapshots only restore internal targets.
    expected = {rel: target for rel, target, _ in _entries(state)}
    targets = []
    for group, kind in (("models", "directory"), ("files", "file")):
        for rel, raw in links[group].items():
            link = _path(root, rel)
            dest = _target(link, raw, rel)
            outside = not dest.is_relative_to(root)
            row = external.get(rel)
            actual = placement(root, dest)
            if (outside and (not row or row["target"] != str(dest) or row["kind"] != kind)
                    or not outside and row is not None
                    or actual != expected.get(rel, actual) or not _matches_type(dest.stat().st_mode, kind)):
                raise ValueError(f"Invalid snapshot model link: {rel} -> {dest}")
            if link.exists() and not link.is_symlink():
                raise ValueError(f"Refusing to replace a regular path with a snapshot model link: {link}")
            targets.append((link, raw, kind == "directory"))
    return targets
