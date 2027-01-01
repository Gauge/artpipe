"""Tools-only export and a dry-run-first audit of links in a full installation."""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
from zipfile import ZipFile, ZIP_DEFLATED

import model_profiles
import model_records
from runs import sha
from paths import loader_path


CLASSES = ("relative-ok", "absolute-inside-root", "absolute-outside-root", "broken")
MODEL_DIR = Path("comfyui/models")
MODEL_FORMATS = {".safetensors", ".ckpt", ".gguf", ".sft"}
WEIGHTS = MODEL_FORMATS | {".pt", ".pth", ".bin", ".onnx"}
RECORDS = Path("data/artpipe")
DEFAULT_LIMIT = 20
# Picture research and checks that need the complete source tree stay in the repository.
REPOSITORY_ONLY = ("tools/artpipe/liked_sweep.py",
                   "eval/artpipe/blocks/own_liked/", "eval/artpipe/test_liked_sweep.py", "eval/artpipe/test_unliked_sweep.py",
                   "eval/artpipe/test_family_corpus.py", "eval/artpipe/test_file_deletions.py",
                   "eval/artpipe/test_startup_env.py", "eval/artpipe/test_publication_ownership.py")


def package_files(root):
    """The files of the export: programs, workflow data, guides and the pages they link to. No inputs, outputs or weights."""
    patterns = [
        "setup.lock.json","comfyui.requirements.txt","workflows/artpipe/setup/*.txt",
        "art","art.cmd","art.py","room","AGENTS.md","README.md","LICENSE","licenses/*.txt","THIRD_PARTY_NOTICES.md","comfyui.lock.json","comfyui.changes.md",
        ".gitignore",".gitattributes",
        "comfyui_nodes/**/*.py","comfyui_nodes/**/*.json","comfyui_nodes/Artpipe/example_workflows/*.jpg",
        "comfyui_nodes/Artpipe/artpipe-example-cup.jpg","comfyui_nodes/Artpipe/artpipe-example-painted-lemon.png",
        "tools/artpipe/capabilities/*/*.py","tools/artpipe/capabilities/*/manifest.json",
        "tools/artpipe/capabilities/*/doc-rules.json",
        "tools/artpipe/capabilities/*/*.lock.json","tools/artpipe/capabilities/*/example.json",
        "tools/artpipe/capabilities/basemesh/facelink.json",
        "tools/artpipe/capabilities/*/*schema.json","tools/artpipe/capabilities/*/examples/*.json",
        "tools/artpipe/capabilities/objectfit/wrap_module/*.py",
        "tools/artpipe/capabilities/*/*.xpm","tools/artpipe/capabilities/*/*.html",
        "tools/artpipe/capabilities/*/README.md",
        "tools/artpipe/workbench/*.py","tools/artpipe/workbench/inside/*.py","tools/artpipe/workbench/seen/*.py","tools/artpipe/workbench/limits.json",
        "tools/artpipe/*.py","tools/artpipe/checks/*.py",
        "tools/artpipe/viewer_ui/*.js","tools/artpipe/viewer_ui/*.css","tools/artpipe/viewer_ui/*.html",
        "tools/dev/review_ui/three/*.js","tools/dev/review_ui/three/LICENSE",
        "tools/artpipe/*.ocio","tools/artpipe/*.sh","tools/artpipe/*.ps1","tools/artpipe/*.txt",
        "docs/artpipe/**/*.md","docs/dev/3D-BUILDERS.md","docs/dev/TEST-RUN.md","workflows/artpipe/**/*.json","workflows/artpipe/*.txt",
        "workflows/artpipe/*.xpm","eval/**/*.py","eval/artpipe/viewer3d_loaders.mjs","eval/**/LICENSE",
        "eval/artpipe/shipset/*.json","eval/artpipe/shipset/README.md","eval/artpipe/shipset/store/*/*",
    ]
    return sorted({p for glob in patterns for p in root.glob(glob)
                   if not p.relative_to(root).as_posix().startswith(REPOSITORY_ONLY)})


def build(root):
    paths = package_files(root)
    dest = root / "output/portable"
    if dest.resolve()!=dest:
        raise ValueError("Invalid export directory")
    dest.mkdir(parents=True,exist_ok=True)
    archive=dest/("artpipe-"+secrets.token_hex(5)+".zip")
    with ZipFile(archive,"x",ZIP_DEFLATED) as z:
        for p in paths:
            if p.resolve()!=p or not p.is_file():
                raise ValueError(f"Invalid package file {p}")
            z.write(p, p.relative_to(root).as_posix())
    return {"ok":True,"zip":archive.relative_to(root).as_posix(),"files":len(paths),
            "bytes":archive.stat().st_size,"sha256":sha(archive)}


def add_parser(sub):
    cmd = sub.add_parser("portable", allow_abbrev=False,
                         help="build a tools-only ZIP or audit installation links")
    mode = cmd.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="preview link repairs and list model files")
    mode.add_argument("--undo", metavar="RECORD", help="preview restoring original links")
    cmd.add_argument("--apply", action="store_true", help="commit --audit or --undo changes")
    cmd.add_argument("--models-only", action="store_true",
                     help="restrict audited links to comfyui/models")
    cmd.add_argument("--limit", type=int,
                     help=f"rows per list (default {DEFAULT_LIMIT}), does not limit changes")


def command(root, args):
    limit = DEFAULT_LIMIT if args.limit is None else args.limit
    if args.audit:
        return audit(root, limit=limit, models_only=args.models_only, apply=args.apply)
    if args.models_only:
        raise ValueError("--models-only requires --audit")
    if args.undo is not None:
        return undo(root, args.undo, limit=limit, apply=args.apply)
    if args.apply or args.limit is not None:
        raise ValueError("Specify --audit or --undo RECORD")
    return build(root)


def _profiles(root):
    """Index declared slot paths. Profile validation itself rejects external links."""
    store = root / "workflows/artpipe/models"
    base = model_profiles.BASE
    custom, errors = {}, []
    if (store / "terms.json").is_file():
        try:
            custom = {name: model_records.metadata(name, root=root, local=False)["files"]
                      for name in model_records.profile_names(local=False, root=root)}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
    elif store.is_dir() and store.resolve() == store:
        for path in sorted(store.glob("*.json")):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if path.name == "base.json" and isinstance(data, dict):
                    base = data
                elif isinstance(data["files"], dict):
                    custom[path.stem] = data["files"]
                else:
                    errors.append(path.name)
            except (OSError, ValueError, KeyError, TypeError):
                errors.append(path.name)
    paths = {}
    for name, slots in {**custom, **base}.items():
        if not isinstance(slots, dict):
            errors.append(name)
            continue
        for slot, filename in slots.items():
            folder = model_profiles.FOLDERS.get(slot)
            if (not folder or not isinstance(filename, str) or not filename.endswith(".safetensors")
                    or Path(filename).is_absolute() or ".." in Path(filename).parts or "\0" in filename):
                errors.append(name)
                continue
            path = loader_path(root, MODEL_DIR / folder / filename)
            paths.setdefault(path, set()).add(name)
    return paths, sorted(set(errors))


def _scan(root):
    """Never enumerate a directory reached through a link, even outside models/."""
    pending = [root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():
                    yield Path(entry.path), True
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif (os.path.splitext(entry.name)[1].lower() in WEIGHTS
                      and entry.is_file(follow_symlinks=False)):
                    yield Path(entry.path), False


def _replacement(root, path, target, resolved):
    # Preserve the immediate destination, including aliases. Never bypass an
    # outside dependency simply because the end of a link chain comes back in.
    dest = Path(target)
    if not (dest.is_relative_to(root) and Path(os.path.normpath(dest)).is_relative_to(root)
            and resolved.is_relative_to(root)):
        return None
    if ".." in dest.parts:  # normpath would incorrectly collapse symlink/..
        return str(Path(os.path.relpath(root, path.parent)) / dest.relative_to(root))
    return os.path.relpath(dest, path.parent)


def _link(root, path):
    target = os.readlink(path)
    row = {"path": path.relative_to(root).as_posix(), "target": target}
    try:
        info = path.stat()
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        row["class"] = "broken"
        return row, None, None
    if not os.path.isabs(target):
        row["class"] = "relative-ok"
    elif (relative := _replacement(root, path, target, resolved)) is not None:
        row.update({"class": "absolute-inside-root", "relative": relative})
    else:
        row["class"] = "absolute-outside-root"
    if not resolved.is_relative_to(root):
        row["external"] = True
    return row, resolved, info


def _check_options(limit, apply):
    if type(limit) is not int or limit < 0:
        raise ValueError("--limit must be a non-negative integer")
    if type(apply) is not bool:
        raise ValueError("apply must be a boolean")


def audit(root, *, limit=DEFAULT_LIMIT, models_only=False, apply=False):
    """Return pre-change counts. The display limit never selects links to change."""
    _check_options(limit, apply)
    root = Path(root).resolve(strict=True)
    profiles, errors = _profiles(root)
    weights = {}
    entries, manifest = [], []
    counts = dict.fromkeys(CLASSES, 0)

    def weight(path, size):
        inside = path.is_relative_to(root)
        key = path.relative_to(root).as_posix() if inside else str(path)
        weights.setdefault(key, {"path": key, "bytes": size, "external": not inside})
        return weights[key]

    # Stat individual declared files, including those behind directory links.
    # Directory contents of external stores are never crawled.
    for path, names in list(profiles.items()):
        try:
            resolved = path.resolve(strict=True)
            info = resolved.stat()
        except (OSError, RuntimeError):
            continue
        if stat.S_ISREG(info.st_mode):
            profiles.setdefault(resolved, set()).update(names)
            weight(resolved, info.st_size)["profiles"] = sorted(profiles[resolved])

    for path, is_link in _scan(root):
        rel = path.relative_to(root)
        model = rel.is_relative_to(MODEL_DIR) or rel.is_relative_to("models")
        if not is_link:
            if model or path.suffix.lower() in MODEL_FORMATS:
                weight(path, path.stat().st_size)
            continue
        if models_only and not rel.is_relative_to(MODEL_DIR):
            continue
        row, resolved, info = _link(root, path)
        entries.append(row)
        counts[row["class"]] += 1
        if resolved is None:
            continue
        size = info.st_size if stat.S_ISREG(info.st_mode) else None
        formats = WEIGHTS if model else MODEL_FORMATS
        if size is not None and (path.suffix.lower() in formats or resolved.suffix.lower() in formats):
            weight(resolved, size)
        # Also report relative links that escape the tree directly. Relative
        # aliases to an already listed dependency need no extra copy.
        dest = Path(os.path.abspath(path.parent / row["target"]))
        if row["class"] == "absolute-outside-root" or not dest.is_relative_to(root):
            users = {name for file, names in profiles.items()
                     if file.is_relative_to(path) or file.is_relative_to(resolved) for name in names}
            dependency = {"path": row["path"], "target": row["target"],
                          "bytes": size, "profiles": sorted(users)}
            if str(resolved) != row["target"]:
                dependency["resolved"] = str(resolved)
            manifest.append(dependency)

    entries.sort(key=lambda r: r["path"])
    manifest.sort(key=lambda r: r["path"])
    changes = [r for r in entries if "relative" in r]
    models = sorted(weights.values(), key=lambda r: r["path"])
    result = {"ok": True, "dry_run": not apply, "counts": counts, "planned": len(changes),
              "changed": 0, "manifest_count": len(manifest), "model_count": len(models),
              "external_model_count": sum(m["external"] for m in models),
              "truncated": max(len(entries), len(manifest), len(models), len(errors)) > limit,
              "entries": entries[:limit], "manifest": manifest[:limit], "model_files": models[:limit]}
    if errors:
        result.update(profile_error_count=len(errors), profile_errors=errors[:limit])
    if apply and changes:
        record = _save(root, changes)
        _commit(root, changes, record, reverse=False)
        result.update(changed=len(changes), undo_record=record)
    return result


def _record_name(data):
    return "relink-" + hashlib.sha256(data).hexdigest()[:24] + ".json"


def relink_models(root, *, apply=False):
    """Plan relative internal links while preserving resolved external links."""
    root = Path(root).resolve(strict=True)
    folder = root / MODEL_DIR
    if folder.resolve() != folder:
        raise ValueError("Expected a project model directory")
    changes = []
    for path, is_link in _scan(folder):
        if is_link:
            row, _, _ = _link(root, path)
            if row["class"] == "broken":
                raise ValueError(f"Invalid model link {row['path']}")
            if "relative" in row:
                changes.append(row)
    result = {"planned": len(changes), "changed": 0, "paths": [row["path"] for row in changes]}
    if apply and changes:
        record = _save(root, changes)
        try:
            _commit(root, changes, record, reverse=False)
        except BaseException:
            undo(root, record, apply=True)
            raise
        result.update(changed=len(changes), undo_record=record)
    return result


def _save(root, changes):
    folder = root / RECORDS
    if folder.resolve() != folder:
        raise ValueError("Invalid undo directory")
    folder.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"root": str(root), "id": secrets.token_hex(8), "links": changes}).encode()
    path = folder / _record_name(data)
    # Write every original target before the first rename. Undo skips unchanged
    # rows, so an interrupted batch can be rolled back from this same record.
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return path.relative_to(root).as_posix()


def _check_link(root, row, reverse):
    rel = Path(row["path"])
    path = root / rel
    if (rel.is_absolute() or ".." in rel.parts or not rel.parts
            or path.parent.resolve(strict=True) != path.parent or not path.is_symlink()):
        raise ValueError(f"Invalid link path {rel}")
    target, relative = row["target"], row["relative"]
    if _replacement(root, path, target, Path(target).resolve(strict=True)) != relative:
        raise ValueError(f"Invalid link target for {rel}")
    current = os.readlink(path)
    if reverse and current == target:
        return None
    if current != (relative if reverse else target):
        raise ValueError(f"Link changed since audit: {rel}")
    return path


def _commit(root, changes, record, *, reverse):
    try:
        for row in changes:
            path = _check_link(root, row, reverse)
            if path is None:
                continue
            temp = path.with_name(".artpipe-" + secrets.token_hex(12))
            dest = row["target" if reverse else "relative"]
            temp.symlink_to(dest, target_is_directory=path.is_dir())
            try:
                if os.readlink(temp) != dest or not temp.samefile(path) or _check_link(root, row, reverse) != path:
                    raise ValueError(f"Link changed: {path}")
                os.replace(temp, path)
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
    except Exception as exc:
        raise ValueError(f"{exc} (undo record {record})") from exc


def undo(root, record, *, limit=DEFAULT_LIMIT, apply=False):
    """Validate the whole record before restoring any link. Preview by default."""
    _check_options(limit, apply)
    root = Path(root).resolve(strict=True)
    path = root / record
    if (path.parent != root / RECORDS or not re.fullmatch(r"relink-[0-9a-f]{24}\.json", path.name)
            or path.resolve() != path or not path.is_file()):
        raise ValueError("Expected a project relink record under data/artpipe")
    data = path.read_bytes()
    if path.name != _record_name(data):
        raise ValueError("Modified undo record")
    state = json.loads(data)
    if state["root"] != str(root):
        raise ValueError("Undo record belongs to a different root")
    changes = [r for r in state["links"] if _check_link(root, r, reverse=True)]
    if apply:
        _commit(root, changes, record, reverse=True)
    return {"ok": True, "dry_run": not apply, "planned": len(changes),
            "changed": len(changes) if apply else 0, "truncated": len(changes) > limit,
            "entries": changes[:limit]}
