"""Key reusable fitting results by input contents."""

import hashlib
import json
import shutil


def signature(data, files):
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode())
    for item in files:
        for path in sorted(item.rglob("*")) if item.is_dir() else [item]:
            if path.is_file():
                digest.update(str(path.relative_to(item.parent)).encode())
                with path.open("rb") as source:
                    for block in iter(lambda: source.read(1 << 20), b""):
                        digest.update(block)
    return digest.hexdigest()[:24]


def cached(work, state, inputs, targets, build):
    """Reuse only complete sets built on the same lower surfaces and rig."""
    entry = work / "pieces" / signature(state, inputs)
    if not (entry / "done").is_file():
        build()
        if not all(path.is_file() for path in targets):
            return
        entry.mkdir(parents=True, exist_ok=True)
        for n, path in enumerate(targets):
            shutil.copyfile(path, entry / str(n))
        (entry / "done").touch()
    else:
        for n, path in enumerate(targets):
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(entry / str(n), path)
