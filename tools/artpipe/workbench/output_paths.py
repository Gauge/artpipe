"""Standalone Workbench commands may receive a caller's own folder."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

from owned_paths import empty_folder as empty_folder, unused
from paths import publish_new


def _digest(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"{path} must be a regular, unlinked proposal file. Choose a new output path.")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _stamp(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def _previous(report, files):
    """An existing report must account for every file we would overwrite."""
    if not os.path.lexists(report):
        unused(*files)
        return {}
    existing = {report: _digest(report)}
    try:
        old = json.loads(report.read_text())
        stamp = old.pop("_proposal_sha256")
        if stamp != _stamp(old) or not isinstance(old["_generated"], dict):
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError(f"{report} is not an unchanged proposal. Choose a new output path.") from None
    for path in files:
        if os.path.lexists(path):
            if path.name not in old["_generated"] or _digest(path) != old["_generated"][path.name]:
                raise ValueError(f"{path} is not an unchanged proposal output. Choose a new output path.")
            existing[path] = old["_generated"][path.name]
    return existing


@contextmanager
def proposal_files(report, *files, inputs, repeat=True):
    """Stage a revision next to the previous proposal. Only refresh our unchanged, named outputs."""
    paths = (*files, report)
    if not repeat:
        unused(*paths)
    destinations = {p.resolve() for p in paths}
    for source in inputs:
        if Path(source).resolve() in destinations:
            raise ValueError(f"{source} is an input. Choose a new output path.")
    existing = _previous(report, files)
    report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=report.parent, prefix=".proposal-") as scratch:
        stage = Path(scratch)
        yield stage
        # Keep the file list local to this command. The old report never chooses a write target.
        index = stage / report.name
        doc = json.loads(index.read_text())
        doc["_generated"] = {p.name: existing[p] for p in files if p in existing}
        for path in files:
            if (stage / path.name).exists():
                doc["_generated"][path.name] = _digest(stage / path.name)
        doc["_proposal_sha256"] = _stamp(doc)
        index.write_text(json.dumps(doc, indent=1) + "\n")
        for path in paths:
            if path in existing:
                if _digest(path) != existing[path]:
                    raise ValueError(f"{path} changed during the proposal. Choose a new output path.")
            else:
                unused(path)
        for path in paths:
            made = stage / path.name
            if made.is_file():
                if path in existing:
                    made.replace(path)
                else:
                    publish_new(made, path)
