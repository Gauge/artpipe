"""Generic per-character-set slot registry with recipe bundling, review policy, sheet layout and replay checks.

Top-level imports stay stdlib-only so CLI parsing and offline checks run without site-packages.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager, ExitStack
from owned_paths import atomic_text, destination, unlinked, unused
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile

import artifacts
import contract
from paths import Store, contained
import steer

SCHEMA = "artpipe.set_registry.v1"
STATUSES = ("accepted", "candidate", "rejected")
SLOT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
GROUP_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_POLICY = {
    "min_score": 8.0,
    "min_blind_reviews": 2,
    "require_recipe": True,
    "require_gate": True,
}


def now_iso(now=None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def is_registry(doc) -> bool:
    return isinstance(doc, dict) and doc.get("schema") == SCHEMA


def registry_paths(target) -> tuple[Path, Path]:
    """Return (registry_dir, registry_json_path) for a folder or JSON path."""
    p = Path(target).expanduser()
    unlinked(p)
    p = p.resolve()
    if p.suffix.lower() == ".json":
        return p.parent, p
    return p, p / "registry.json"


@contextmanager
def _registry_lock(reg_dir):
    """Lock a stable sibling. Publishing an index replaces its inode."""
    from render_lock import file_lock

    lock = destination(reg_dir, ".artpipe-set.lock")
    with ExitStack() as stack:
        try:
            stack.enter_context(file_lock(lock, blocking=False, track=False))
        except BlockingIOError:
            raise ValueError(f"Registry {reg_dir} is busy. Retry the command after the current change finishes.") from None
        yield


def _registry_writer(action):
    """Hold the same lock from before load through publication and any rollback."""
    @wraps(action)
    def write(target, *args, **kwargs):
        reg_dir, reg_file = registry_paths(target)
        if not reg_file.is_file():
            raise FileNotFoundError(f"Registry not found: {reg_file}")
        with _registry_lock(reg_dir):
            return action(reg_file, *args, **kwargs)

    return write


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_text(path, json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _read_json(path: Path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    json.dumps(doc, allow_nan=False)
    return doc


def _image_size(path: Path) -> list[int]:
    """Read raster [width, height], checking PNG headers in stdlib before falling back to Pillow."""
    p = Path(path)
    if p.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(f"Expected a raster image file, got {p.name}")
    if not p.is_file():
        raise FileNotFoundError(f"Missing image file: {p}")
    with p.open("rb") as f:
        head = f.read(24)
    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w, h = struct.unpack(">II", head[16:24])
        if w > 0 and h > 0:
            return [int(w), int(h)]
    from PIL import Image
    with Image.open(p) as img:
        return [int(img.width), int(img.height)]


def _check_slot_id(slot: str) -> str:
    if not isinstance(slot, str) or not SLOT_ID.fullmatch(slot):
        raise ValueError(f"Invalid slot ID {slot!r}: use lowercase letters, digits, _ or -")
    return slot


def _check_group(group: str | None) -> str:
    if group is None:
        return "default"
    if not isinstance(group, str) or not GROUP_ID.fullmatch(group):
        raise ValueError(f"Invalid group {group!r}: use lowercase letters, digits, _ or -")
    return group


def _status_detail(status: str, rebuildable: bool) -> str:
    if status == "accepted":
        return "accepted" if rebuildable else "accepted, not rebuildable"
    return status


def load(target) -> tuple[Path, Path, dict]:
    reg_dir, reg_file = registry_paths(target)
    if not reg_file.is_file():
        raise FileNotFoundError(f"Registry not found: {reg_file}")
    doc = _read_json(reg_file)
    if not is_registry(doc):
        raise ValueError(f"Expected schema {SCHEMA} in {reg_file}")
    if not isinstance(doc.get("slots"), dict):
        raise ValueError(f"Invalid slots table in {reg_file}")
    return reg_dir, reg_file, doc


def init(
    target,
    *,
    name: str | None = None,
    title: str | None = None,
    source_image: str | None = None,
    source_caption: str | None = None,
    min_score: float = 8.0,
    min_blind_reviews: int = 2,
    now=None,
) -> dict:
    reg_dir, reg_file = registry_paths(target)
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)) or not 0.0 <= float(min_score) <= 10.0:
        raise ValueError("min_score must be between 0 and 10")
    if isinstance(min_blind_reviews, bool) or not isinstance(min_blind_reviews, int) or min_blind_reviews < 1:
        raise ValueError("min_blind_reviews must be at least 1: accepting always needs a blind review")
    reg_dir.mkdir(parents=True, exist_ok=True)
    with _registry_lock(reg_dir):
        for sub in ("images", "recipes", "candidates", "archive", "inputs"):
            contained(reg_dir, sub).mkdir(parents=True, exist_ok=True)

        if reg_file.is_file():
            _, _, doc = load(reg_file)
        else:
            doc = {
                "schema": SCHEMA,
                "name": name or reg_dir.name,
                "title": title or (name or reg_dir.name),
                "source": None,
                "policy": dict(DEFAULT_POLICY),
                "created_at": now_iso(now),
                "updated_at": now_iso(now),
                "slots": {},
            }
        if name:
            doc["name"] = name
        if title:
            doc["title"] = title
        doc["policy"] = {
            **DEFAULT_POLICY,
            **doc.get("policy", {}),
            "min_score": float(min_score),
            "min_blind_reviews": int(min_blind_reviews),
        }
        if source_image:
            src = Path(source_image).expanduser().resolve()
            size = _image_size(src)
            digest = sha256_file(src)
            leaf = f"inputs/source{src.suffix.lower()}"
            dest = contained(reg_dir, leaf)
            if src != dest and (not dest.exists() or sha256_file(dest) != digest):
                unused(dest)
                shutil.copyfile(src, dest)
            doc["source"] = {
                "image": leaf,
                "sha256": digest,
                "size": size,
                "caption": source_caption or "",
            }
        elif source_caption and isinstance(doc.get("source"), dict):
            doc["source"]["caption"] = source_caption
        doc["updated_at"] = now_iso(now)
        _write_json(reg_file, doc)
    return {"ok": True, "path": str(reg_file), "name": doc["name"], "policy": doc["policy"]}


def parse_review(raw) -> dict:
    """Validate one review record. Requires reviewer, type and numeric score."""
    obj = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if not isinstance(obj, dict):
        raise ValueError("Expected review as a JSON object")
    reviewer = str(obj.get("reviewer") or "").strip()
    rtype = str(obj.get("type") or "").strip()
    if not reviewer or not rtype:
        raise ValueError("Review requires non-empty 'reviewer' and 'type'")
    score = obj.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0.0 <= float(score) <= 10.0:
        raise ValueError("Review requires numeric 'score' in 0..10")
    default_blind = rtype.lower() != "self"
    blind = obj.get("blind", default_blind)
    if not isinstance(blind, bool):
        raise ValueError("Review 'blind' must be true or false")
    if rtype.lower() == "self":
        blind = False
    rec = {
        "reviewer": reviewer,
        "type": rtype,
        "blind": blind,
        "score": round(float(score), 4),
    }
    if "passed" in obj and obj["passed"] is not None:
        if not isinstance(obj["passed"], bool):
            raise ValueError("Review 'passed' must be true or false")
        rec["passed"] = obj["passed"]
    if obj.get("control_score") is not None:
        cs = obj["control_score"]
        if isinstance(cs, bool) or not isinstance(cs, (int, float)) or not math.isfinite(cs):
            raise ValueError("Review 'control_score' must be numeric")
        rec["control_score"] = round(float(cs), 4)
    if obj.get("note"):
        rec["note"] = str(obj["note"]).strip()
    return rec


def parse_gate(raw, slot: str | None = None, gate_key: str | None = None) -> dict:
    """Normalize inline JSON or a gate.py / posekit gate report into {passed, summary, checks}."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        data = copy.deepcopy(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if s.startswith(("{", "[")):
            data = json.loads(s)
        else:
            p = Path(s).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Gate file not found: {s}")
            data = _read_json(p)
    else:
        raise ValueError("Expected gate as JSON or file path")

    if isinstance(data, list):
        if len(data) != 1 or not isinstance(data[0], dict):
            raise ValueError("Gate list must contain one candidate entry")
        data = data[0]
    if not isinstance(data, dict):
        raise ValueError("Expected gate result as an object")

    # Standard normalized gate dict
    for flag_key in ("passed", "pass", "ok", "accepted"):
        if isinstance(data.get(flag_key), bool):
            checks = data.get("checks") if isinstance(data.get("checks"), dict) else {}
            if not checks and isinstance(data.get("agree"), dict):
                checks = dict(data["agree"])
            return {
                "passed": data[flag_key],
                "summary": str(data.get("summary") or ("pass" if data[flag_key] else "fail")),
                "checks": checks,
            }

    # eval/artpipe/refset/gate.py gate.json format
    if isinstance(data.get("summary"), dict):
        summary_map = data["summary"]
        key = gate_key or (slot if slot in summary_map else None)
        if key is None and len(summary_map) == 1:
            key = next(iter(summary_map))
        if key is None or key not in summary_map:
            raise ValueError(f"Gate report has keys {sorted(summary_map)}, specify --gate-key for slot {slot!r}")
        entry = summary_map[key]
        passed = bool(entry.get("accepted"))
        cand_idx = entry.get("candidate", 0)
        checks = {}
        for cand in (data.get("results") or {}).get(key, ()):
            if cand.get("candidate") == cand_idx and isinstance(cand.get("checks"), dict):
                for ck, cv in cand["checks"].items():
                    if isinstance(cv, dict):
                        checks[ck] = {"ok": cv.get("ok"), "value": cv.get("value")} if "value" in cv else cv.get("ok")
                    else:
                        checks[ck] = cv
                break
        reasons = entry.get("reasons")
        text = "pass" if passed else f"fail: {reasons}" if reasons else "fail"
        return {"passed": passed, "summary": text, "checks": checks, "key": key}

    raise ValueError("Gate JSON needs a boolean 'passed' (or gate.py 'summary' table)")


def _resolve_input_source(val: str, search_dirs: list[Path]) -> Path | None:
    p = Path(val).expanduser()
    if p.is_absolute():
        resolved = p.resolve()
        return resolved if resolved.is_file() else None
    for base in search_dirs:
        if base is None:
            continue
        cand = (Path(base) / p).resolve()
        if cand.is_file():
            return cand
    return None


def _extract_seeds(steps: list[dict], top_seed=None) -> list[int]:
    seeds = []
    for step in steps:
        s = step.get("seed", top_seed)
        if isinstance(s, int) and not isinstance(s, bool) and s not in seeds:
            seeds.append(s)
    return seeds


def _brief_files(path: Path) -> list[str] | None:
    """Files a character brief names relative to its folder, or None for other inputs."""
    if path.suffix.lower() != ".json":
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or not str(doc.get("schema", "")).startswith("artpipe.character_brief/"):
        return None
    folder, found = path.parent.resolve(), set()

    def walk(value):
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str) and value and len(value) < 512 and not Path(value).is_absolute():
            try:
                cand = (folder / value).resolve()
                if cand.is_relative_to(folder) and cand.is_file() and cand != path.resolve():
                    found.add(cand.relative_to(folder).as_posix())
            except OSError:  # prose such as notes can exceed the name length limit
                pass

    walk(doc)
    return sorted(found)


def _place_brief(src: Path, files: list[str], dest: Path, *, link: bool) -> Path:
    """Copy (or hard-link) a brief and the files it names into dest, keeping its layout."""
    for rel in [src.name, *files]:
        target = destination(dest, rel)
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        origin = src.parent / rel
        try:
            if not link:
                raise OSError
            os.link(origin, target)
        except OSError:
            shutil.copyfile(origin, target)
    return dest / src.name


def _stage_input(src: Path, tmp_path: Path, counter: int, *, link=True) -> Path:
    """Stage one input file under tmp_path; a brief brings the files it names."""
    files = _brief_files(src)
    if files is not None:
        return _place_brief(src, files, tmp_path / f"{counter:03d}-{src.parent.name}", link=link)
    staged = tmp_path / f"{counter:03d}-{src.name}"
    if link:
        try:
            os.link(src, staged)
            return staged
        except OSError:
            pass
    shutil.copyfile(src, staged)
    return staged


def _stage_and_validate_job(
    doc: dict,
    *,
    reg_dir: Path,
    checkout: Path,
    home: Path,
    validate_fn,
    output_ref: str | None = None,
    stage: Path | None = None,
) -> tuple[bool, str | None, list[int]]:
    """Expand and validate a recipe job by staging registry-local inputs into checkout tmp."""
    try:
        expanded = steer.expand(copy.deepcopy(doc))
    except Exception as exc:
        return False, str(exc), []
    if not isinstance(expanded, dict) or not isinstance(expanded.get("steps"), list) or not expanded["steps"]:
        return False, "expected a job with non-empty steps", []
    step_ids = {s.get("id") for s in expanded["steps"] if isinstance(s, dict)}
    if output_ref:
        ref = output_ref[1:] if output_ref.startswith("@") else output_ref
        target_step = ref.partition("/")[0]
        if target_step not in step_ids:
            return False, f"output reference {output_ref!r} names unknown step {target_step!r}", []

    seeds = _extract_seeds(expanded["steps"], expanded.get("seed"))
    if validate_fn is None:
        return True, None, seeds

    allowed = [reg_dir.resolve(), home.resolve(), checkout.resolve()]
    tmp_root = contained(checkout, "data/artpipe/tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="setreg-") as tmp:
        tmp_path = Path(tmp)
        counter = 0
        for step in expanded["steps"]:
            if not isinstance(step, dict) or step.get("kind") is None:
                return False, "step missing kind", seeds
            try:
                path_iter = list(contract.paths(step))
            except Exception as exc:
                return False, str(exc), seeds
            for owner, key in path_iter:
                val = owner[key]
                if not isinstance(val, str):
                    return False, f"expected path string for {key}", seeds
                if val.startswith("$"):
                    return False, f"unbound template slot {val}", seeds
                if val.startswith("@"):
                    continue
                if Path(val).is_relative_to("output/artpipe") or Path(val).is_relative_to("output/review"):
                    continue
                src = _resolve_input_source(val, [stage, reg_dir, home, checkout])
                if src is None:
                    return False, f"missing input file {val}", seeds
                if not any(src.is_relative_to(root) for root in allowed):
                    return False, f"input outside allowed roots: {val}", seeds
                if src.is_relative_to(checkout.resolve()):
                    owner[key] = src.relative_to(checkout.resolve()).as_posix()
                else:
                    counter += 1
                    staged = _stage_input(src, tmp_path, counter)
                    owner[key] = staged.relative_to(checkout.resolve()).as_posix()
        try:
            validate_fn(expanded)
        except Exception as exc:
            return False, str(exc), seeds
    return True, None, seeds


def _bundle_recipe_file(
    recipe_path: Path,
    *,
    dest_rel: str,
    reg_dir: Path,
    checkout: Path,
    home: Path,
    validate_fn,
    output_ref: str | None = None,
    stage: Path | None = None,
) -> tuple[dict, bool, str | None, list[int]]:
    """Read relative to the live registry, but bundle new files in the private slot stage."""
    src_file = Path(recipe_path).expanduser().resolve()
    if not src_file.is_file():
        raise FileNotFoundError(f"Recipe file not found: {recipe_path}")
    output = stage or reg_dir
    dest = destination(output, dest_rel)
    if dest_rel.startswith("candidates/"):
        unused(dest)
    raw_doc = _read_json(src_file)
    if not isinstance(raw_doc, dict):
        raise ValueError("Recipe file must hold a JSON object")

    try:
        bundled = steer.expand(copy.deepcopy(raw_doc))
    except Exception as exc:
        _write_json(dest, raw_doc)
        return raw_doc, False, str(exc), []

    search = [reg_dir, src_file.parent, home, checkout]
    for step in bundled.get("steps", ()):
        if not isinstance(step, dict):
            continue
        try:
            path_iter = list(contract.paths(step))
        except Exception:
            continue
        for owner, key in path_iter:
            val = owner[key]
            if not isinstance(val, str) or val.startswith(("@", "$")):
                continue
            p = Path(val)
            if not p.is_absolute() and (p.is_relative_to("output/artpipe") or p.is_relative_to("output/review")):
                continue
            found = _resolve_input_source(val, search)
            if found is None:
                continue
            if found.is_relative_to(reg_dir.resolve()):
                owner[key] = found.relative_to(reg_dir.resolve()).as_posix()
            elif any(found.is_relative_to((base / "output/artpipe").resolve()) for base in (home, checkout)
                     if (base / "output/artpipe").exists()):
                for base in (home, checkout):
                    oa = (base / "output/artpipe").resolve()
                    if oa.exists() and found.is_relative_to(oa):
                        owner[key] = ("output/artpipe/" + found.relative_to(oa).as_posix())
                        break
            elif (brief_files := _brief_files(found)) is not None:
                # Keep the brief's layout: it names its files relative to its folder.
                h = hashlib.sha256()
                for rel in [found.name, *brief_files]:
                    h.update(rel.encode() + b"\0" + sha256_file(found.parent / rel).encode())
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", found.parent.name)
                in_dir = f"inputs/{h.hexdigest()[:12]}-{safe_name}"
                _place_brief(found, brief_files, contained(output, in_dir), link=False)
                owner[key] = f"{in_dir}/{found.name}"
            else:
                digest = sha256_file(found)[:12]
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", found.name)
                in_rel = f"inputs/{digest}-{safe_name}"
                in_dest = destination(output, in_rel)
                if not in_dest.is_file():
                    in_dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(found, in_dest)
                owner[key] = in_rel

    _write_json(dest, bundled)
    ok, err, seeds = _stage_and_validate_job(
        bundled, reg_dir=reg_dir, checkout=checkout, home=home, validate_fn=validate_fn, output_ref=output_ref, stage=stage
    )
    return bundled, ok, err, seeds


def _next_seq(slot_entry: dict) -> int:
    existing = len(slot_entry.get("archive", ()))
    if slot_entry.get("candidate"):
        existing += 1
    if slot_entry.get("image"):
        existing += 1
    return existing + 1


def _registry_inputs(root, recipe):
    """Resolve the same typed inputs and bundled brief files used by the recipe loader."""
    for step in _read_json(recipe).get("steps", ()):
        if not isinstance(step, dict) or "kind" not in step:
            continue
        for owner, key in contract.paths(step):
            value = owner[key]
            if not isinstance(value, str) or value.startswith(("@", "$")):
                continue
            src = _resolve_input_source(value, [root])
            if src is not None and src.is_relative_to(root):
                yield src
                for rel in _brief_files(src) or ():
                    yield (src.parent / rel).resolve()


def _protect_recipe_inputs(root, stage, doc, changing, recipe_file):
    """Check the recipes that will be indexed, including already bundled candidates."""
    if not changing:
        return
    for slot in doc["slots"].values():
        for record in (slot, slot.get("candidate"), *slot.get("archive", ())):
            if not record or not record.get("image"):
                continue
            name = (record.get("recipe") or {}).get("file")
            if not name:
                continue
            path = destination(stage, name)
            if not path.is_file():
                path = destination(root, name)
            if not path.is_file():
                continue
            for src in _registry_inputs(root, path):
                if src in changing:
                    supplied = recipe_file and path.is_relative_to(stage) and not name.startswith("archive/")
                    raise ValueError(f"Recipe {recipe_file if supplied else name} needs {src.relative_to(root).as_posix()}. "
                                     "Use a separate input before replacing or retiring that file.")


@contextmanager
def _slot_change(reg_file, doc, *, retire=None, replace=None, image=None, recipe_file=None):
    """Stage one slot's delta. Only verified files may leave the live tree.

    Validate the whole batch (including index serialization) before publishing.
    Keep the old files until the index commits, and undo moves on ordinary errors.
    """
    root = reg_file.parent
    retire = retire or {}
    replace = replace or {}
    sources = {Path(p).expanduser().resolve() for p in (image, recipe_file) if p}
    for name in (*retire, *replace):
        if destination(root, name).resolve() in sources:
            raise ValueError(f"Input {name} would be retired. Supply the original source instead.")
    unlinked(reg_file)
    original = sha256_file(reg_file)
    # Automatic cleanup must never discard the last copy after a failed restore.
    tmp = Path(tempfile.mkdtemp(dir=root, prefix=".set-"))
    cleanup = True
    try:
        stage = tmp / "new"
        stage.mkdir()
        yield stage
        changing = {root / name for name in retire}
        changing.update(root / name for name, digest in replace.items() if sha256_file(stage / name) != digest)
        _protect_recipe_inputs(root, stage, doc, changing, recipe_file)
        index = tmp / "index.json"
        _write_json(index, doc)
        pending = {}
        for src in stage.rglob("*"):
            if not src.is_file():
                continue
            name = src.relative_to(stage).as_posix()
            dest = destination(root, name)
            if name.startswith("inputs/") and dest.is_file() and sha256_file(dest) == sha256_file(src):
                continue  # An unchanged content-addressed input is shared, never replaced.
            if name not in replace:
                unused(dest)
            pending[name] = src
        for name, digest in {**retire, **replace}.items():
            path = destination(root, name)
            if not path.is_file() or sha256_file(path) != digest:
                raise ValueError(f"Unverified or edited slot file: {path}")
        unlinked(reg_file)
        if sha256_file(reg_file) != original:
            raise ValueError("The registry changed while preparing this slot. Retry the command.")

        undo = []
        try:
            for number, name in enumerate([*pending, *retire]):
                dest = destination(root, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if name in retire or name in replace:
                    backup = tmp / "previous" / name
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(dest, backup)
                    undo.append((backup, dest))
                if name in pending:
                    # Reserve, then move the staged bytes without copying the file again.
                    with dest.open("xb"):
                        undo.append((dest, tmp / f"discard-{number}"))
                    os.replace(pending[name], dest)
            os.replace(index, reg_file)
        except BaseException as failure:
            cleanup = False
            for src, dest in reversed(undo):
                try:
                    os.replace(src, dest)
                except OSError as restore:
                    raise OSError(f"Publication failed ({failure}). Cannot restore {src} to {dest} ({restore}). "
                                  f"All recovery files retained in {tmp}.") from restore
            cleanup = True
            raise
    finally:
        if cleanup:
            shutil.rmtree(tmp)


def _check_candidate_paths(reg_dir, slot, record):
    """Only generated candidate names in this slot can be retired. Legacy shared inputs stay."""
    _check_slot_id(slot)
    retire = {}
    for name, recipe in ((record.get("image"), False), ((record.get("recipe") or {}).get("file"), True)):
        if not name:
            continue
        path = destination(reg_dir, name)
        if Path(name).parts[0] != "candidates":
            continue
        digest = record.get("sha256") or ""
        suffix = r"\.recipe\.json" if recipe else r"\.[a-z0-9]+"
        expected = record.get("recipe_sha256") if recipe else digest
        if (not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not re.fullmatch(rf"candidates/{slot}/[0-9]{{4,}}-{digest[:12]}{suffix}", name)
                or not path.is_file() or sha256_file(path) != expected):
            raise ValueError(f"Unrecognized candidate for {slot}: {name}")
        retire[name] = expected
    return retire


def _archived_digest(reg_dir, slot_id, entry, suffix):
    """A suffix change or a manual import can leave a previously accepted file in place."""
    archive = entry.get("archive", [])
    recipe = suffix == ".recipe.json"
    for seq in range(len(archive), 0, -1):
        row = archive[seq - 1]
        if row.get("reason") != "replaced_accepted" or row.get("status") != "accepted":
            continue
        image = row.get("image") or ""
        name = (row.get("recipe") or {}).get("file") if recipe else image
        if not name or (not recipe and Path(image).suffix != suffix):
            continue
        digest = row.get("sha256") or ""
        base = f"archive/{slot_id}/{seq:04d}-{digest[:12]}"
        if (name != base + suffix or image != base + Path(image).suffix
                or Path(image).suffix not in IMAGE_EXTS):
            break
        image_path = destination(reg_dir, image)
        if not image_path.is_file() or sha256_file(image_path) != digest:
            break
        if not recipe:
            return digest
        recipe_path = destination(reg_dir, name)
        if recipe_path.is_file() and sha256_file(recipe_path) == row.get("recipe_sha256"):
            return row["recipe_sha256"]
        break  # Never fall back to older history when the last matching pair fails verification.
    return None


def _final_files(reg_dir, slot_id, entry, ext, recipe):
    """Authorize each replacement by its active digest or its last archived copy."""
    replace = {}
    files = [(f"images/{slot_id}{ext}", entry.get("image"), "sha256", ext)]
    if recipe:
        files.append((f"recipes/{slot_id}.json", (entry.get("recipe") or {}).get("file"), "recipe_sha256", ".recipe.json"))
    for rel, previous, key, suffix in files:
        dest = destination(reg_dir, rel)
        if not dest.is_file():
            unused(dest)
            continue
        if rel == previous and entry.get("image"):
            digest = entry.get(key)
        else:
            digest = _archived_digest(reg_dir, slot_id, entry, suffix)
        if digest != sha256_file(dest):
            raise ValueError(f"Accepted file was edited locally or is unverified: {dest}")
        replace[rel] = digest
    return replace


def _archive_record(reg_dir: Path, slot_id: str, slot_entry: dict, record: dict, *, reason: str, status: str,
                    now=None, stage=None, imported_image=None) -> None:
    """Prepare archive copies. Candidate retirement belongs to the slot transaction."""
    _check_candidate_paths(reg_dir, slot_id, record)
    seq = len(slot_entry.setdefault("archive", [])) + 1
    stem = f"archive/{slot_id}/{seq:04d}-{(record.get('sha256') or 'none')[:12]}"
    copies = []
    archived_img = None
    if imported_image or record.get("image"):
        src_img = imported_image or destination(reg_dir, record["image"])
        if record.get("sha256") and sha256_file(src_img) != record["sha256"]:
            raise ValueError(f"Slot image was edited locally: {src_img}")
        archived_img = stem + (src_img.suffix.lower() or ".png")
        copies.append((src_img, archived_img))

    recipe = copy.deepcopy(record.get("recipe") or {})
    if recipe.get("file"):
        src_rec = destination(reg_dir, recipe["file"])
        if sha256_file(src_rec) != record.get("recipe_sha256"):
            raise ValueError(f"Slot recipe was edited locally or is unverified: {src_rec}")
        recipe["file"] = stem + ".recipe.json"
        copies.append((src_rec, recipe["file"]))

    unused(*(destination(reg_dir, name) for _, name in copies))
    for src, name in copies:
        dest = destination(stage or reg_dir, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    entry = {
        "archived_at": now_iso(now),
        "reason": reason,
        "status": status,
        "rebuildable": bool(record.get("rebuildable", False)),
        "image": archived_img,
        "sha256": record.get("sha256"),
        "recipe_sha256": record.get("recipe_sha256"),
        "size": record.get("size"),
        "recipe": recipe,
        "gate": copy.deepcopy(record.get("gate")),
        "reviews": copy.deepcopy(record.get("reviews") or []),
    }
    if record.get("replay") is not None:
        entry["replay"] = copy.deepcopy(record["replay"])
    if record.get("accepted_at"):
        entry["accepted_at"] = record["accepted_at"]
    if record.get("note"):
        entry["note"] = record["note"]
    if record.get("defects"):
        entry["defects"] = record["defects"]
    if record.get("report_source"):
        entry["report_source"] = record["report_source"]
    slot_entry["archive"].append(entry)


def _new_slot(slot_id: str, group: str, label: str | None) -> dict:
    return {
        "slot": slot_id,
        "group": group,
        "label": label or slot_id,
        "status": "candidate",
        "status_detail": "candidate",
        "rebuildable": False,
        "image": None,
        "sha256": None,
        "size": None,
        "accepted_at": None,
        "note": "",
        "defects": "",
        "report_source": "",
        "recipe": {"file": None, "output": None, "runs": [], "seeds": [], "edits": []},
        "gate": None,
        "reviews": [],
        "replay": None,
        "candidate": None,
        "archive": [],
    }


def _add_candidate(
    target,
    slot: str,
    *,
    image: str,
    recipe_file: str | None = None,
    output_ref: str | None = None,
    runs: list[str] | None = None,
    seeds: list[int] | None = None,
    edits: list[str] | None = None,
    gate=None,
    gate_key: str | None = None,
    reviews: list | None = None,
    group: str | None = None,
    label: str | None = None,
    note: str | None = None,
    checkout: Path | None = None,
    home: Path | None = None,
    validate_fn=None,
    now=None,
) -> dict:
    slot_id = _check_slot_id(slot)
    reg_dir, reg_file, doc = load(target)
    checkout = (checkout or reg_dir).resolve()
    home = (home or reg_dir).resolve()

    src_img = Path(image).expanduser().resolve()
    size = _image_size(src_img)
    digest = sha256_file(src_img)

    slots = doc["slots"]
    if slot_id not in slots:
        slots[slot_id] = _new_slot(slot_id, _check_group(group), label)
    entry = slots[slot_id]
    if group is not None:
        entry["group"] = _check_group(group)
    if label is not None:
        entry["label"] = label

    # Plan the post-archive number without retiring the live pair. Both
    # destinations must be free before even the first archive copy is made.
    old = entry.get("candidate")
    seq = _next_seq(entry) + int(old is not None)
    ext = src_img.suffix.lower()
    cand_img_rel = f"candidates/{slot_id}/{seq:04d}-{digest[:12]}{ext}"
    rec_rel = f"candidates/{slot_id}/{seq:04d}-{digest[:12]}.recipe.json" if recipe_file else None
    unused(destination(reg_dir, cand_img_rel))
    if rec_rel:
        unused(destination(reg_dir, rec_rel))

    parsed_gate = parse_gate(gate, slot_id, gate_key) if gate is not None else None
    parsed_reviews = [parse_review(r) for r in (reviews or ())]
    if parsed_gate is not None and not parsed_gate["passed"] and any(r["blind"] for r in parsed_reviews):
        raise ValueError(f"Cannot attach blind reviews to a gate failure on {slot_id}")

    retire = _check_candidate_paths(reg_dir, slot_id, old) if old else {}
    with _slot_change(reg_file, doc, retire=retire, image=src_img, recipe_file=recipe_file) as stage:
        if old is not None:
            _archive_record(reg_dir, slot_id, entry, old, reason="superseded_candidate", status="candidate", now=now, stage=stage)
        cand_img_dest = stage / cand_img_rel
        cand_img_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_img, cand_img_dest)

        recipe_valid = False
        recipe_err = None
        auto_seeds = []
        if recipe_file:
            _, recipe_valid, recipe_err, auto_seeds = _bundle_recipe_file(
                Path(recipe_file),
                dest_rel=rec_rel, stage=stage,
                reg_dir=reg_dir,
                checkout=checkout,
                home=home,
                validate_fn=validate_fn,
                output_ref=output_ref,
            )

        chosen_seeds = [int(s) for s in (seeds if seeds else auto_seeds)]
        recipe_obj = {
            "file": rec_rel,
            "output": output_ref,
            "runs": [str(r) for r in (runs or ()) if str(r).strip()],
            "seeds": chosen_seeds,
            "edits": [str(e) for e in (edits or ()) if str(e).strip()],
        }
        if recipe_err:
            recipe_obj["validation_error"] = recipe_err

        cand = {
            "created_at": now_iso(now),
            "image": cand_img_rel,
            "sha256": digest,
            "recipe_sha256": sha256_file(stage / rec_rel) if rec_rel else None,
            "size": size,
            "rebuildable": bool(rec_rel and recipe_valid),
            "recipe": recipe_obj,
            "gate": parsed_gate,
            "reviews": parsed_reviews,
            "note": (note or "").strip(),
        }
        entry["candidate"] = cand
        if entry.get("image") is None:
            entry["status"] = "candidate"
            entry["status_detail"] = "candidate"
            entry["rebuildable"] = cand["rebuildable"]
            entry["recipe"] = copy.deepcopy(recipe_obj)
            entry["gate"] = copy.deepcopy(parsed_gate)
            entry["reviews"] = copy.deepcopy(parsed_reviews)
            if note is not None:
                entry["note"] = cand["note"]

        doc["updated_at"] = now_iso(now)
    return {
        "ok": True,
        "slot": slot_id,
        "status": entry["status"],
        "candidate_image": cand_img_rel,
        "recipe_file": rec_rel,
        "recipe_valid": recipe_valid,
        **({"recipe_error": recipe_err} if recipe_err else {}),
    }


add_candidate = _registry_writer(_add_candidate)


@_registry_writer
def add_review(
    target,
    slot: str,
    *,
    reviewer: str,
    review_type: str,
    score: float,
    blind: bool | None = None,
    control_score: float | None = None,
    note: str | None = None,
    on_accepted: bool = False,
    now=None,
) -> dict:
    slot_id = _check_slot_id(slot)
    reg_dir, reg_file, doc = load(target)
    if slot_id not in doc["slots"]:
        raise KeyError(f"Unknown slot: {slot_id}")
    entry = doc["slots"][slot_id]

    payload = {"reviewer": reviewer, "type": review_type, "score": score}
    if blind is not None:
        payload["blind"] = blind
    if control_score is not None:
        payload["control_score"] = control_score
    if note:
        payload["note"] = note
    rec = parse_review(payload)

    if not on_accepted and entry.get("candidate") is not None:
        cand = entry["candidate"]
        if cand.get("gate") is not None and not cand["gate"].get("passed") and rec["blind"]:
            raise ValueError(f"Policy forbids reviewing a gate fail on {slot_id}")
        cand.setdefault("reviews", []).append(rec)
        if entry.get("image") is None:
            entry["reviews"] = copy.deepcopy(cand["reviews"])
    elif entry.get("image") is not None:
        entry.setdefault("reviews", []).append(rec)
    else:
        raise ValueError(f"Slot {slot_id} has no candidate or accepted image to review")

    doc["updated_at"] = now_iso(now)
    _write_json(reg_file, doc)
    return {"ok": True, "slot": slot_id, "review": rec}


def _check_accept_policy(slot_id: str, cand: dict, policy: dict, *, reg_dir: Path, checkout: Path, home: Path, validate_fn,
                         stage=None) -> None:
    # A rerunnable recipe, a passing gate and blind reviews are always required; registry.json cannot
    # switch them off (require_recipe and require_gate are recorded but not optional).
    rec_file = (cand.get("recipe") or {}).get("file")
    if not rec_file:
        err = ValueError(f"Cannot accept {slot_id}: missing recipe file")
        err.code = "policy_refused"
        raise err
    rec_path = contained(stage or reg_dir, rec_file)
    if not rec_path.is_file():
        err = ValueError(f"Cannot accept {slot_id}: recipe file {rec_file} does not exist")
        err.code = "policy_refused"
        raise err
    raw_doc = _read_json(rec_path)
    ok, why, _ = _stage_and_validate_job(
        raw_doc,
        reg_dir=reg_dir, stage=stage,
        checkout=checkout,
        home=home,
        validate_fn=validate_fn,
        output_ref=(cand.get("recipe") or {}).get("output"),
    )
    if not ok:
        err = ValueError(f"Cannot accept {slot_id}: recipe is not rerunnable ({why})")
        err.code = "policy_refused"
        raise err

    gate = cand.get("gate")
    if not isinstance(gate, dict) or gate.get("passed") is not True:
        err = ValueError(f"Cannot accept {slot_id}: requires a passing gate result")
        err.code = "policy_refused"
        raise err

    min_reviews = max(1, int(policy.get("min_blind_reviews", 2)))
    min_score = float(policy.get("min_score", 8.0))
    reviews = cand.get("reviews") or []
    blind_reviews = [r for r in reviews if r.get("blind", r.get("type", "").lower() != "self")]
    if len(blind_reviews) < min_reviews:
        err = ValueError(
            f"Cannot accept {slot_id}: policy requires at least {min_reviews} blind reviews "
            f"(found {len(blind_reviews)}; self-reviews do not count)"
        )
        err.code = "policy_refused"
        raise err
    failing = [r for r in blind_reviews if float(r.get("score", 0.0)) < min_score]
    if failing:
        scores = [r["score"] for r in blind_reviews]
        err = ValueError(
            f"Cannot accept {slot_id}: all blind reviews must score >= {min_score} (got {scores})"
        )
        err.code = "policy_refused"
        raise err


@_registry_writer
def accept_candidate(
    target,
    slot: str,
    *,
    recipe_file: str | None = None,
    output_ref: str | None = None,
    gate=None,
    gate_key: str | None = None,
    reviews: list | None = None,
    note: str | None = None,
    checkout: Path | None = None,
    home: Path | None = None,
    validate_fn=None,
    now=None,
) -> dict:
    slot_id = _check_slot_id(slot)
    reg_dir, reg_file, doc = load(target)
    checkout = (checkout or reg_dir).resolve()
    home = (home or reg_dir).resolve()

    if slot_id not in doc["slots"] or doc["slots"][slot_id].get("candidate") is None:
        raise ValueError(f"Slot {slot_id} has no pending candidate to accept")
    entry = doc["slots"][slot_id]
    cand = copy.deepcopy(entry["candidate"])
    retire = _check_candidate_paths(reg_dir, slot_id, cand)

    if output_ref is not None:
        cand.setdefault("recipe", {})["output"] = output_ref
    if gate is not None:
        cand["gate"] = parse_gate(gate, slot_id, gate_key)
    if reviews:
        for raw in reviews:
            rec = parse_review(raw)
            if cand.get("gate") is not None and not cand["gate"].get("passed") and rec["blind"]:
                raise ValueError(f"Policy forbids reviewing a gate fail on {slot_id}")
            cand.setdefault("reviews", []).append(rec)
    if note is not None:
        cand["note"] = note.strip()

    ext = Path(cand["image"]).suffix.lower() or ".png"
    final_img_rel = f"images/{slot_id}{ext}"
    final_rec_rel = f"recipes/{slot_id}.json"
    replace = _final_files(reg_dir, slot_id, entry, ext, True)
    with _slot_change(reg_file, doc, retire=retire, replace=replace, recipe_file=recipe_file) as stage:
        if recipe_file is not None:
            _, ok, why, auto_seeds = _bundle_recipe_file(
                Path(recipe_file),
                dest_rel=final_rec_rel, stage=stage,
                reg_dir=reg_dir,
                checkout=checkout,
                home=home,
                validate_fn=validate_fn,
                output_ref=cand["recipe"].get("output"),
            )
            cand["recipe"]["file"] = final_rec_rel
            if not cand["recipe"].get("seeds") and auto_seeds:
                cand["recipe"]["seeds"] = auto_seeds
            if why:
                cand["recipe"]["validation_error"] = why
            else:
                cand["recipe"].pop("validation_error", None)
            cand["rebuildable"] = ok

        _check_accept_policy(
            slot_id, cand, doc.get("policy", DEFAULT_POLICY), reg_dir=reg_dir, checkout=checkout, home=home,
            validate_fn=validate_fn, stage=stage if recipe_file is not None else None
        )

        # Archive any previous accepted image on this slot; never delete it.
        if entry.get("image") is not None:
            _archive_record(reg_dir, slot_id, entry, entry, reason="replaced_accepted", status=entry["status"], now=now, stage=stage)

        (stage / "images").mkdir()
        shutil.copyfile(contained(reg_dir, cand["image"]), stage / final_img_rel)
        if recipe_file is None:
            (stage / "recipes").mkdir()
            shutil.copyfile(contained(reg_dir, cand["recipe"]["file"]), stage / final_rec_rel)

        cand["recipe"]["file"] = final_rec_rel
        cand["recipe"].pop("validation_error", None)

        entry.update(
            status="accepted",
            status_detail="accepted",
            rebuildable=True,
            image=final_img_rel,
            sha256=cand["sha256"],
            recipe_sha256=sha256_file(stage / final_rec_rel),
            size=cand["size"],
            accepted_at=now_iso(now),
            note=cand.get("note", ""),
            recipe=cand["recipe"],
            gate=cand["gate"],
            reviews=cand["reviews"],
            replay=None,
            candidate=None,
        )
        doc["updated_at"] = now_iso(now)
    return {"ok": True, "slot": slot_id, "status": "accepted", "rebuildable": True, "image": final_img_rel, "recipe": final_rec_rel}


@_registry_writer
def reject_candidate(target, slot: str, *, reason: str | None = None, now=None) -> dict:
    slot_id = _check_slot_id(slot)
    reg_dir, reg_file, doc = load(target)
    if slot_id not in doc["slots"] or doc["slots"][slot_id].get("candidate") is None:
        raise ValueError(f"Slot {slot_id} has no pending candidate to reject")
    entry = doc["slots"][slot_id]
    cand = entry["candidate"]
    if reason:
        cand["note"] = f"{cand.get('note', '')}; rejected: {reason}".lstrip("; ")
    retire = _check_candidate_paths(reg_dir, slot_id, cand)
    with _slot_change(reg_file, doc, retire=retire) as stage:
        _archive_record(reg_dir, slot_id, entry, cand, reason=reason or "rejected_candidate", status="rejected", now=now, stage=stage)
        entry["candidate"] = None
        if entry.get("image") is None:
            entry["status"] = "rejected"
            entry["status_detail"] = "rejected"
            entry["rebuildable"] = False
            if reason:
                entry["note"] = reason
        doc["updated_at"] = now_iso(now)
    return {"ok": True, "slot": slot_id, "status": entry["status"], "archived": len(entry["archive"])}


@_registry_writer
def import_slot(
    target,
    slot: str,
    *,
    image: str,
    status: str = "accepted",
    recipe_file: str | None = None,
    output_ref: str | None = None,
    not_rebuildable: bool = False,
    runs: list[str] | None = None,
    seeds: list[int] | None = None,
    edits: list[str] | None = None,
    gate=None,
    gate_key: str | None = None,
    reviews: list | None = None,
    group: str | None = None,
    label: str | None = None,
    report_source: str | None = None,
    defects: str | None = None,
    note: str | None = None,
    checkout: Path | None = None,
    home: Path | None = None,
    validate_fn=None,
    now=None,
) -> dict:
    """Import a pre-registry item with report provenance, marking items without a rerunnable recipe."""
    slot_id = _check_slot_id(slot)
    if status not in STATUSES:
        raise ValueError(f"Invalid status {status!r}; choose from {STATUSES}")
    if status == "candidate":
        return _add_candidate(  # Import already holds the registry lock.
            target,
            slot_id,
            image=image,
            recipe_file=recipe_file,
            output_ref=output_ref,
            runs=runs,
            seeds=seeds,
            edits=edits,
            gate=gate,
            gate_key=gate_key,
            reviews=reviews,
            group=group,
            label=label,
            note=note,
            checkout=checkout,
            home=home,
            validate_fn=validate_fn,
            now=now,
        )

    reg_dir, reg_file, doc = load(target)
    checkout = (checkout or reg_dir).resolve()
    home = (home or reg_dir).resolve()

    src_img = Path(image).expanduser().resolve()
    size = _image_size(src_img)
    digest = sha256_file(src_img)

    slots = doc["slots"]
    if slot_id not in slots:
        slots[slot_id] = _new_slot(slot_id, _check_group(group), label)
    entry = slots[slot_id]
    if group is not None:
        entry["group"] = _check_group(group)
    if label is not None:
        entry["label"] = label

    parsed_gate = parse_gate(gate, slot_id, gate_key) if gate is not None else None
    parsed_reviews = [parse_review(r) for r in (reviews or ())]

    if status == "rejected":
        rec_obj = {
            "file": None,
            "output": output_ref,
            "runs": [str(r) for r in (runs or ()) if str(r).strip()],
            "seeds": [int(s) for s in (seeds or ())],
            "edits": [str(e) for e in (edits or ()) if str(e).strip()],
        }
        rej = {
            "sha256": digest,
            "size": size,
            "rebuildable": False,
            "recipe": rec_obj,
            "gate": parsed_gate,
            "reviews": parsed_reviews,
            "note": (note or "").strip(),
            "defects": (defects or "").strip(),
            "report_source": (report_source or "").strip(),
        }
        with _slot_change(reg_file, doc) as stage:
            _archive_record(reg_dir, slot_id, entry, rej, reason="imported_rejected", status="rejected", now=now,
                            stage=stage, imported_image=src_img)
            if entry.get("image") is None:
                entry["status"] = "rejected"
                entry["status_detail"] = "rejected"
                entry["rebuildable"] = False
                entry["recipe"] = rec_obj
                entry["gate"] = parsed_gate
                entry["reviews"] = parsed_reviews
                entry["note"] = (note or "").strip()
                entry["defects"] = (defects or "").strip()
                entry["report_source"] = (report_source or "").strip()
            doc["updated_at"] = now_iso(now)
        return {"ok": True, "slot": slot_id, "status": entry["status"], "status_detail": entry["status_detail"], "rebuildable": False}

    # status == "accepted"
    replace = _final_files(reg_dir, slot_id, entry, src_img.suffix.lower(), recipe_file)
    with _slot_change(reg_file, doc, replace=replace, image=src_img, recipe_file=recipe_file) as stage:
        if entry.get("image") is not None:
            _archive_record(reg_dir, slot_id, entry, entry, reason="replaced_accepted", status=entry["status"], now=now, stage=stage)

        ext = src_img.suffix.lower()
        final_img_rel = f"images/{slot_id}{ext}"
        final_img_dest = stage / final_img_rel
        final_img_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_img, final_img_dest)

        rec_rel = None
        recipe_ok = False
        recipe_err = None
        auto_seeds = []
        if recipe_file:
            rec_rel = f"recipes/{slot_id}.json"
            _, recipe_ok, recipe_err, auto_seeds = _bundle_recipe_file(
                Path(recipe_file),
                dest_rel=rec_rel, stage=stage,
                reg_dir=reg_dir,
                checkout=checkout,
                home=home,
                validate_fn=validate_fn,
                output_ref=output_ref,
            )

        rebuildable = bool(rec_rel and recipe_ok and not not_rebuildable)
        chosen_seeds = [int(s) for s in (seeds if seeds else auto_seeds)]
        rec_obj = {
            "file": rec_rel,
            "output": output_ref,
            "runs": [str(r) for r in (runs or ()) if str(r).strip()],
            "seeds": chosen_seeds,
            "edits": [str(e) for e in (edits or ()) if str(e).strip()],
        }
        if recipe_err:
            rec_obj["validation_error"] = recipe_err

        detail = _status_detail("accepted", rebuildable)
        entry.update(
            status="accepted",
            status_detail=detail,
            rebuildable=rebuildable,
            image=final_img_rel,
            sha256=digest,
            recipe_sha256=sha256_file(stage / rec_rel) if rec_rel else None,
            size=size,
            accepted_at=now_iso(now),
            note=(note or "").strip(),
            defects=(defects or "").strip(),
            report_source=(report_source or "").strip(),
            recipe=rec_obj,
            gate=parsed_gate,
            reviews=parsed_reviews,
            replay=None,
        )
        doc["updated_at"] = now_iso(now)
    return {
        "ok": True,
        "slot": slot_id,
        "status": "accepted",
        "status_detail": detail,
        "rebuildable": rebuildable,
        "image": final_img_rel,
        "recipe": rec_rel,
        **({"recipe_error": recipe_err} if recipe_err else {}),
    }


def status_report(target, *, slot: str | None = None, group: str | None = None, status_filter: str | None = None) -> dict:
    reg_dir, reg_file, doc = load(target)
    slots = doc["slots"]
    if slot is not None:
        if slot not in slots:
            raise KeyError(f"Unknown slot: {slot}")
        return {"ok": True, "name": doc["name"], "path": str(reg_file), "slot": slots[slot]}

    counts = {
        "total": 0,
        "accepted": 0,
        "accepted_rebuildable": 0,
        "accepted_not_rebuildable": 0,
        "candidate": 0,
        "rejected": 0,
        "pending_candidates": 0,
        "archived": 0,
        "replay_verified": 0,
        "replay_failed": 0,
    }
    rows = []
    for sid, entry in slots.items():
        if group and entry.get("group") != group:
            continue
        if status_filter and entry.get("status") != status_filter and entry.get("status_detail") != status_filter:
            continue
        st = entry["status"]
        reb = bool(entry.get("rebuildable"))
        detail = _status_detail(st, reb)
        counts["total"] += 1
        counts[st] = counts.get(st, 0) + 1
        if st == "accepted":
            if reb:
                counts["accepted_rebuildable"] += 1
            else:
                counts["accepted_not_rebuildable"] += 1
        if entry.get("candidate") is not None:
            counts["pending_candidates"] += 1
        counts["archived"] += len(entry.get("archive") or ())
        rep = entry.get("replay")
        if isinstance(rep, dict):
            if rep.get("rebuilds"):
                counts["replay_verified"] += 1
            else:
                counts["replay_failed"] += 1
        blind = [r for r in (entry.get("reviews") or ()) if r.get("blind", r.get("type", "").lower() != "self")]
        mean_score = round(sum(r["score"] for r in blind) / len(blind), 3) if blind else None
        rows.append({
            "slot": sid,
            "group": entry.get("group", "default"),
            "label": entry.get("label", sid),
            "status": st,
            "status_detail": detail,
            "rebuildable": reb,
            "image": entry.get("image"),
            "recipe": (entry.get("recipe") or {}).get("file"),
            "runs": (entry.get("recipe") or {}).get("runs", []),
            "seeds": (entry.get("recipe") or {}).get("seeds", []),
            "gate_passed": (entry.get("gate") or {}).get("passed") if entry.get("gate") else None,
            "blind_reviews": len(blind),
            "mean_blind_score": mean_score,
            "has_candidate": entry.get("candidate") is not None,
            "archived": len(entry.get("archive") or ()),
            "replay": ({"rebuilds": rep.get("rebuilds"), "mae": rep.get("mae"), "exact_pixels": rep.get("exact_pixels")}
                       if isinstance(rep, dict) else None),
        })
    return {
        "ok": True,
        "name": doc["name"],
        "title": doc.get("title", doc["name"]),
        "path": str(reg_file),
        "policy": doc.get("policy", DEFAULT_POLICY),
        "counts": counts,
        "slots": rows,
    }


def compare_images(stored_path: Path, rebuilt_path: Path, *, max_mae: float = 8.0) -> dict:
    """Compare final RGBA pixels of stored_path and rebuilt_path."""
    from PIL import Image
    import numpy as np

    stored_sha = sha256_file(stored_path)
    rebuilt_sha = sha256_file(rebuilt_path)
    with Image.open(stored_path) as im_a, Image.open(rebuilt_path) as im_b:
        size_a = [im_a.width, im_a.height]
        size_b = [im_b.width, im_b.height]
        arr_a = np.asarray(im_a.convert("RGBA"), dtype=np.float64)
        size_match = size_a == size_b
        if size_match:
            arr_b = np.asarray(im_b.convert("RGBA"), dtype=np.float64)
        else:
            arr_b = np.asarray(im_b.convert("RGBA").resize((im_a.width, im_a.height), Image.LANCZOS), dtype=np.float64)

    diff = np.abs(arr_a - arr_b)
    mae = float(diff.mean())
    rmse = float(np.sqrt(((arr_a - arr_b) ** 2).mean()))
    max_diff = int(round(float(diff.max())))
    changed_frac = float((diff.max(axis=-1) > 2.0).mean())
    exact_pixels = bool(size_match and max_diff == 0)
    psnr = None if rmse == 0.0 else round(20.0 * math.log10(255.0 / rmse), 2)
    rebuilds = bool(size_match and mae <= float(max_mae))
    return {
        "ran": True,
        "rebuilds": rebuilds,
        "exact_sha256": stored_sha == rebuilt_sha,
        "exact_pixels": exact_pixels,
        "size_match": size_match,
        "stored_size": size_a,
        "rebuilt_size": size_b,
        "stored_sha256": stored_sha,
        "rebuilt_sha256": rebuilt_sha,
        "mae": round(mae, 4),
        "mae_norm": round(mae / 255.0, 6),
        "rmse": round(rmse, 4),
        "psnr_db": psnr,
        "max_diff": max_diff,
        "changed_fraction": round(changed_frac, 6),
        "max_mae": float(max_mae),
    }


def _replay_identity(subject):
    """Reviews can change during a render. The take, recipe and any newer replay must survive."""
    return tuple(subject.get(key) for key in (
        "image", "sha256", "recipe", "recipe_sha256", "rebuildable", "created_at", "accepted_at", "replay"
    ))


def replay_slot(
    target,
    slot: str,
    *,
    run_fn,
    checkout: Path,
    home: Path,
    priority: int = 0,
    timeout: int | None = None,
    max_mae: float = 8.0,
    use_candidate: bool = False,
    now=None,
) -> dict:
    """Rerun a slot's recipe and compare its produced pixels against the stored image."""
    slot_id = _check_slot_id(slot)
    reg_dir, reg_file = registry_paths(target)
    with ExitStack() as scratch:
        with _registry_lock(reg_dir):
            reg_dir, reg_file, doc = load(reg_file)
            if slot_id not in doc["slots"]:
                raise KeyError(f"Unknown slot: {slot_id}")
            entry = doc["slots"][slot_id]
            pending = bool(use_candidate and entry.get("candidate"))
            subject = entry["candidate"] if pending else entry

            img_rel = subject.get("image")
            if not img_rel:
                raise ValueError(f"Slot {slot_id} has no stored image to compare against")
            stored_img = contained(reg_dir, img_rel)
            if not stored_img.is_file():
                raise FileNotFoundError(f"Stored image missing: {stored_img}")

            rec_meta = subject.get("recipe") or {}
            rec_rel = rec_meta.get("file")
            if not rec_rel or not subject.get("rebuildable", True):
                record = {
                    "checked_at": now_iso(now),
                    "ran": False,
                    "rebuilds": False,
                    "error": "slot has no rerunnable recipe",
                }
                subject["replay"] = record
                doc["updated_at"] = now_iso(now)
                _write_json(reg_file, doc)
                return {"ok": True, "slot": slot_id, **record}

            rec_path = contained(reg_dir, rec_rel)
            if not rec_path.is_file():
                record = {
                    "checked_at": now_iso(now),
                    "ran": False,
                    "rebuilds": False,
                    "error": f"missing recipe file {rec_rel}",
                }
                subject["replay"] = record
                doc["updated_at"] = now_iso(now)
                _write_json(reg_file, doc)
                return {"ok": True, "slot": slot_id, **record}

            expected = _replay_identity(subject)
            raw_doc = _read_json(rec_path)
            expanded = steer.expand(copy.deepcopy(raw_doc))
            output_ref = rec_meta.get("output")
            allowed = [reg_dir.resolve(), home.resolve(), checkout.resolve()]
            tmp_root = contained(checkout, "data/artpipe/tmp")
            tmp_root.mkdir(parents=True, exist_ok=True)

            # Copies keep registry inputs unlinked while other commands can run.
            tmp_path = Path(scratch.enter_context(tempfile.TemporaryDirectory(dir=tmp_root, prefix="setreplay-")))
            counter = 0
            for step in expanded["steps"]:
                for owner, key in contract.paths(step):
                    val = owner[key]
                    if not isinstance(val, str) or val.startswith(("@", "$")):
                        continue
                    if Path(val).is_relative_to("output/artpipe") or Path(val).is_relative_to("output/review"):
                        continue
                    src = _resolve_input_source(val, [reg_dir, home, checkout])
                    if src is None or not any(src.is_relative_to(root) for root in allowed):
                        record = {
                            "checked_at": now_iso(now),
                            "ran": False,
                            "rebuilds": False,
                            "error": f"missing or disallowed input {val}",
                        }
                        subject["replay"] = record
                        doc["updated_at"] = now_iso(now)
                        _write_json(reg_file, doc)
                        return {"ok": True, "slot": slot_id, **record}
                    if src.is_relative_to(checkout.resolve()):
                        owner[key] = src.relative_to(checkout.resolve()).as_posix()
                    else:
                        counter += 1
                        staged = _stage_input(src, tmp_path, counter, link=False)
                        owner[key] = staged.relative_to(checkout.resolve()).as_posix()

        result = run_fn(expanded, priority=priority, timeout=timeout)

    # Merge into the latest registry, never the snapshot from before the job.
    with _registry_lock(reg_dir):
        _, _, doc = load(reg_file)
        entry = doc["slots"].get(slot_id, {})
        subject = entry.get("candidate") if pending else entry
        if not subject or _replay_identity(subject) != expected:
            raise ValueError(f"Slot {slot_id} changed during replay. Retry with the current slot.")

        if not result.get("ok"):
            record = {
                "checked_at": now_iso(now),
                "ran": False,
                "rebuilds": False,
                "manifest": result.get("manifest"),
                "error": result.get("error", "run failed"),
            }
            subject["replay"] = record
            doc["updated_at"] = now_iso(now)
            _write_json(reg_file, doc)
            return {"ok": True, "slot": slot_id, **record}

        store = Store(checkout, home)
        manifest_rel = result["manifest"]
        run_dir = store.local(manifest_rel).parent
        if output_ref:
            ref = output_ref[1:] if output_ref.startswith("@") else output_ref
            step_id, sep, leaf = ref.partition("/")
            rebuilt_img = contained(run_dir / step_id, leaf) if sep and leaf else store.local(result["results"][step_id])
        else:
            last_id = expanded["steps"][-1]["id"]
            rebuilt_img = store.local(result["results"][last_id])

        metrics = compare_images(stored_img, rebuilt_img, max_mae=max_mae)
        record = {
            "checked_at": now_iso(now),
            "manifest": manifest_rel,
            "output": store.relative(rebuilt_img),
            **metrics,
        }
        subject["replay"] = record
        doc["updated_at"] = now_iso(now)
        _write_json(reg_file, doc)
        return {"ok": True, "slot": slot_id, **record}


def _ascii(text: str) -> str:
    """Keep sheet labels and captions free of glyphs outside basic Latin so bitmap fonts render no tofu."""
    replacements = {
        "\u00b0": " deg",
        "\u00d7": "x",
        "\u2013": "-",
        "\u2014": "-",
        "\u2192": "->",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u0394": "d",
    }
    out = str(text or "")
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("ascii", "replace").decode("ascii")


def _cell_for_slot(entry: dict, *, include_candidates: bool = False) -> dict:
    label = _ascii(entry.get("label") or entry["slot"])
    st = entry["status"]
    reb = bool(entry.get("rebuildable"))
    detail = _status_detail(st, reb)

    show = entry
    showing_candidate = False
    if st != "accepted" and include_candidates and entry.get("candidate") and entry["candidate"].get("image"):
        show = entry["candidate"]
        showing_candidate = True

    if st != "accepted" and not showing_candidate:
        why_parts = [f"{label} [{detail}]"]
        cand = entry.get("candidate")
        gate = (cand or entry).get("gate")
        reviews = (cand or entry).get("reviews") or []
        if isinstance(gate, dict) and not gate.get("passed"):
            why_parts.append(_ascii(f"gate fail: {gate.get('summary', 'failed')}"))
        if reviews:
            blind = [r for r in reviews if r.get("blind", r.get("type", "").lower() != "self")]
            if blind:
                scores = ", ".join(f"{r['score']:g}" for r in blind[:4])
                why_parts.append(f"blind: {scores} ({len(blind)} rev)")
        if entry.get("note"):
            why_parts.append(_ascii(entry["note"][:90]))
        return {
            "empty": "\n".join(why_parts),
            "border": "#D02020" if st == "rejected" else "#2B6CB0",
        }

    lines = [f"{label} [{'candidate' if showing_candidate else detail}]"]
    rec = show.get("recipe") or {}
    meta_bits = []
    if rec.get("seeds"):
        meta_bits.append("seed " + ",".join(str(s) for s in rec["seeds"][:3]))
    if rec.get("runs"):
        meta_bits.append("run " + rec["runs"][-1][-8:])
    if rec.get("file"):
        meta_bits.append(Path(rec["file"]).name)
    if meta_bits:
        lines.append(_ascii(" | ".join(meta_bits)))

    rev_bits = []
    gate = show.get("gate")
    if isinstance(gate, dict):
        rev_bits.append("gate pass" if gate.get("passed") else "gate fail")
    reviews = show.get("reviews") or []
    blind = [r for r in reviews if r.get("blind", r.get("type", "").lower() != "self")]
    if blind:
        rtypes = sorted({r["type"] for r in blind})
        if len(blind) <= 3:
            s_txt = "/".join(f"{r['score']:g}" for r in blind)
        else:
            mean = sum(r["score"] for r in blind) / len(blind)
            s_txt = f"mean {mean:.2f} (n={len(blind)})"
        rev_bits.append(f"blind {s_txt} [{','.join(rtypes)}]")
    if rev_bits:
        lines.append(_ascii(" | ".join(rev_bits)))

    rep = show.get("replay")
    border = "#2B6CB0" if showing_candidate else ("#20A040" if reb else "#D9822B")
    if isinstance(rep, dict):
        if rep.get("rebuilds"):
            tag = "exact" if rep.get("exact_pixels") else f"mae={rep.get('mae')}"
            lines.append(_ascii(f"replay: PASS ({tag})"))
        else:
            lines.append(_ascii(f"replay: FAIL ({rep.get('error') or 'mae=' + str(rep.get('mae'))})"))
            border = "#D02020"

    return {
        "image": show["image"],
        "caption": "\n".join(lines),
        "border": border,
    }


def to_sheet_layout(
    doc: dict,
    registry_dir: Path,
    *,
    group: str | None = None,
    title: str | None = None,
    include_candidates: bool = False,
    max_cols: int = 8,
) -> dict:
    """Convert a set registry document into a tools/artpipe/sheet.py layout."""
    if not is_registry(doc):
        raise ValueError(f"Expected a {SCHEMA} document")
    reg_dir = Path(registry_dir).resolve()
    slots = [entry for entry in doc.get("slots", {}).values() if group is None or entry.get("group") == group]
    if not slots and not doc.get("source"):
        raise ValueError("Registry has no slots to render")

    grouped: dict[str, list[dict]] = {}
    for entry in slots:
        grouped.setdefault(entry.get("group", "default"), []).append(entry)

    rows = []
    if group is None and isinstance(doc.get("source"), dict) and doc["source"].get("image"):
        src = doc["source"]
        rows.append({
            "label": "Source reference",
            "cells": [{
                "image": src["image"],
                "caption": _ascii(src.get("caption") or "approved character source"),
            }],
        })

    best_marked = False
    max_width = 1
    for gname, entries in grouped.items():
        acc = sum(1 for e in entries if e["status"] == "accepted")
        reb = sum(1 for e in entries if e["status"] == "accepted" and e.get("rebuildable"))
        for chunk_idx in range(0, len(entries), max_cols):
            chunk = entries[chunk_idx:chunk_idx + max_cols]
            max_width = max(max_width, len(chunk))
            cells = [_cell_for_slot(e, include_candidates=include_candidates) for e in chunk]
            suffix = f" ({chunk_idx // max_cols + 1})" if len(entries) > max_cols else ""
            row_obj = {
                "label": _ascii(f"{gname}{suffix}\n{acc}/{len(entries)} accepted, {reb} rebuildable"),
                "cells": cells,
            }
            if not best_marked and any(c.get("image") for c in cells):
                row_obj["best"] = True
                best_marked = True
            rows.append(row_obj)

    total = len(slots)
    accepted = sum(1 for e in slots if e["status"] == "accepted")
    rebuildable = sum(1 for e in slots if e["status"] == "accepted" and e.get("rebuildable"))
    verified = sum(1 for e in slots if isinstance(e.get("replay"), dict) and e["replay"].get("rebuilds"))

    columns = [f"Slot {i + 1}" for i in range(max_width)]
    return {
        "title": _ascii(title or doc.get("title") or f"{doc.get('name', 'Character')} set registry"),
        "subtitle": _ascii(
            f"{accepted}/{total} accepted | {rebuildable} rebuildable | "
            f"{accepted - rebuildable} accepted, not rebuildable | {verified} replay-verified"
        ),
        "base": str(reg_dir),
        "columns": columns,
        "empty": "unused column",
        "flatten": True,
        "coordinates": True,
        "rows": rows,
    }


def add_parser(sub) -> None:
    cmd = sub.add_parser("set", help="manage per-character reference set registries")
    actions = cmd.add_subparsers(dest="set_action", required=True)

    p_init = actions.add_parser("init", help="create or update a set registry")
    p_init.add_argument("registry", help="registry folder or registry.json path")
    p_init.add_argument("--name", help="short set identifier")
    p_init.add_argument("--title", help="human title for review sheets")
    p_init.add_argument("--source", help="optional source reference image copied into inputs/")
    p_init.add_argument("--source-caption", help="caption for the source reference image")
    p_init.add_argument("--min-score", type=float, default=8.0, help="minimum blind review score (default 8.0)")
    p_init.add_argument("--min-reviews", type=int, default=2, help="minimum blind reviews required (at least 1, default 2)")

    p_add = actions.add_parser("add", help="stage a candidate image for a slot")
    p_add.add_argument("registry")
    p_add.add_argument("slot")
    p_add.add_argument("--image", required=True, help="candidate raster image copied into the registry")
    p_add.add_argument("--recipe", help="Artpipe job or brief JSON file")
    p_add.add_argument("--output", help="step output selector such as @step or @step/leaf.png")
    p_add.add_argument("--run", action="append", default=[], help="upstream Artpipe run ID (repeatable)")
    p_add.add_argument("--seed", action="append", type=int, default=[], help="pinned seed (repeatable)")
    p_add.add_argument("--edit", action="append", default=[], help="edit step note (repeatable)")
    p_add.add_argument("--gate", help="gate JSON object or gate.json path")
    p_add.add_argument("--gate-key", help="image key inside a multi-image gate.json")
    p_add.add_argument("--review", action="append", default=[], help="review JSON object (repeatable)")
    p_add.add_argument("--group", help="slot group such as views, poses, heads, hands, expressions")
    p_add.add_argument("--label", help="display label for review sheets")
    p_add.add_argument("--note", help="short provenance or defect note")

    p_rev = actions.add_parser("review", help="append a review to a slot's candidate")
    p_rev.add_argument("registry")
    p_rev.add_argument("slot")
    p_rev.add_argument("--reviewer", required=True)
    p_rev.add_argument("--type", required=True, dest="review_type", help="reviewer type, e.g. vlm, human, self")
    p_rev.add_argument("--score", required=True, type=float)
    p_rev.add_argument("--self", action="store_true", dest="is_self", help="mark as a non-blind self-review")
    p_rev.add_argument("--control-score", type=float, help="score assigned to the batch's known-bad control")
    p_rev.add_argument("--note", help="review verdict or defect notes")
    p_rev.add_argument("--accepted", action="store_true", help="attach to the accepted slot rather than a pending candidate")

    p_acc = actions.add_parser("accept", help="accept a slot's pending candidate if policy, gate and recipe pass")
    p_acc.add_argument("registry")
    p_acc.add_argument("slot")
    p_acc.add_argument("--recipe", help="Artpipe job or brief JSON file if not already attached")
    p_acc.add_argument("--output", help="step output selector such as @step or @step/leaf.png")
    p_acc.add_argument("--gate", help="gate JSON object or gate.json path")
    p_acc.add_argument("--gate-key", help="image key inside a multi-image gate.json")
    p_acc.add_argument("--review", action="append", default=[], help="additional review JSON object (repeatable)")
    p_acc.add_argument("--note", help="acceptance note")

    p_rej = actions.add_parser("reject", help="reject a pending candidate and move it to the archive")
    p_rej.add_argument("registry")
    p_rej.add_argument("slot")
    p_rej.add_argument("--reason", help="rejection reason")

    p_imp = actions.add_parser("import", help="import a pre-existing item with report provenance")
    p_imp.add_argument("registry")
    p_imp.add_argument("slot")
    p_imp.add_argument("--image", required=True)
    p_imp.add_argument("--status", choices=STATUSES, default="accepted")
    p_imp.add_argument("--recipe", help="Artpipe job or brief JSON file if available")
    p_imp.add_argument("--output", help="step output selector such as @step or @step/leaf.png")
    p_imp.add_argument("--not-rebuildable", action="store_true", help="mark accepted item as having unscripted/external edits")
    p_imp.add_argument("--run", action="append", default=[])
    p_imp.add_argument("--seed", action="append", type=int, default=[])
    p_imp.add_argument("--edit", action="append", default=[])
    p_imp.add_argument("--gate", help="gate JSON object or gate.json path")
    p_imp.add_argument("--gate-key", help="image key inside a multi-image gate.json")
    p_imp.add_argument("--review", action="append", default=[])
    p_imp.add_argument("--group")
    p_imp.add_argument("--label")
    p_imp.add_argument("--report-source", help="originating report path or section")
    p_imp.add_argument("--defects", help="known residual defects from the report")
    p_imp.add_argument("--note", help="provenance note")

    p_st = actions.add_parser("status", help="list slot counts and status")
    p_st.add_argument("registry")
    p_st.add_argument("--slot", help="show full JSON record for one slot")
    p_st.add_argument("--group", help="filter by group")
    p_st.add_argument("--status", dest="status_filter", help="filter by status or status_detail")

    p_sh = actions.add_parser("sheet", help="render a checkpoint review sheet from the registry")
    p_sh.add_argument("registry")
    p_sh.add_argument("--out", required=True, help="a .png path, or a folder for a stamped file plus latest.png and latest.jpg")
    p_sh.add_argument("--group", help="render only one group")
    p_sh.add_argument("--title", help="override sheet title")
    p_sh.add_argument("--include-candidates", action="store_true", help="show candidate images on unaccepted slots")
    p_sh.add_argument("--layout-out", help="optional path to write the generated sheet layout JSON")
    p_sh.add_argument("--strict", action="store_true")

    p_rep = actions.add_parser("replay", help="rerun a slot's recipe and measure pixel fidelity against the stored image")
    p_rep.add_argument("registry")
    p_rep.add_argument("slot")
    p_rep.add_argument("--priority", type=int, default=2, help="GPU queue priority (default 2)")
    p_rep.add_argument("--timeout", type=int, help="seconds to wait per prompt")
    p_rep.add_argument("--max-mae", type=float, default=8.0, help="maximum RGBA pixel MAE (0..255) to count as rebuilds=true (default 8.0)")
    p_rep.add_argument("--candidate", action="store_true", help="replay the pending candidate instead of the accepted slot")


def describe() -> dict:
    return {
        "ok": True,
        "schema": SCHEMA,
        "guide": "docs/artpipe/REFSET.md",
        "actions": {
            "init": "REGISTRY [--name NAME] [--title TITLE] [--source IMG] [--min-score 8.0] [--min-reviews 2]",
            "add": "REGISTRY SLOT --image IMG [--recipe FILE] [--output @STEP] [--run ID...] [--seed N...] [--edit TXT...] [--gate JSON] [--review JSON...]",
            "review": "REGISTRY SLOT --reviewer NAME --type TYPE --score NUM [--self] [--control-score NUM] [--note TXT]",
            "accept": "REGISTRY SLOT [--recipe FILE] [--output @STEP] [--gate JSON] [--review JSON...]",
            "reject": "REGISTRY SLOT [--reason TXT]",
            "import": "REGISTRY SLOT --image IMG [--status accepted|candidate|rejected] [--recipe FILE] [--not-rebuildable] ...",
            "status": "REGISTRY [--slot SLOT] [--group GROUP] [--status STATUS]",
            "sheet": "REGISTRY --out PATH|DIR [--group GROUP] [--include-candidates] [--layout-out FILE]",
            "replay": "REGISTRY SLOT [--priority INT] [--timeout INT] [--max-mae FLOAT] [--candidate]",
        },
        "statuses": list(STATUSES),
        "default_policy": dict(DEFAULT_POLICY),
    }


def dispatch(args, *, checkout: Path, home: Path, validate_fn, run_fn, resolve_run_ref=None) -> dict:
    act = args.set_action
    if act == "init":
        return init(
            args.registry,
            name=args.name,
            title=args.title,
            source_image=args.source,
            source_caption=args.source_caption,
            min_score=args.min_score,
            min_blind_reviews=args.min_reviews,
        )
    if act == "add":
        return add_candidate(
            args.registry,
            args.slot,
            image=args.image,
            recipe_file=args.recipe,
            output_ref=args.output,
            runs=args.run,
            seeds=args.seed,
            edits=args.edit,
            gate=args.gate,
            gate_key=args.gate_key,
            reviews=args.review,
            group=args.group,
            label=args.label,
            note=args.note,
            checkout=checkout,
            home=home,
            validate_fn=validate_fn,
        )
    if act == "review":
        return add_review(
            args.registry,
            args.slot,
            reviewer=args.reviewer,
            review_type=args.review_type,
            score=args.score,
            blind=False if args.is_self else None,
            control_score=args.control_score,
            note=args.note,
            on_accepted=args.accepted,
        )
    if act == "accept":
        return accept_candidate(
            args.registry,
            args.slot,
            recipe_file=args.recipe,
            output_ref=args.output,
            gate=args.gate,
            gate_key=args.gate_key,
            reviews=args.review,
            note=args.note,
            checkout=checkout,
            home=home,
            validate_fn=validate_fn,
        )
    if act == "reject":
        return reject_candidate(args.registry, args.slot, reason=args.reason)
    if act == "import":
        return import_slot(
            args.registry,
            args.slot,
            image=args.image,
            status=args.status,
            recipe_file=args.recipe,
            output_ref=args.output,
            not_rebuildable=args.not_rebuildable,
            runs=args.run,
            seeds=args.seed,
            edits=args.edit,
            gate=args.gate,
            gate_key=args.gate_key,
            reviews=args.review,
            group=args.group,
            label=args.label,
            report_source=args.report_source,
            defects=args.defects,
            note=args.note,
            checkout=checkout,
            home=home,
            validate_fn=validate_fn,
        )
    if act == "status":
        return status_report(args.registry, slot=args.slot, group=args.group, status_filter=args.status_filter)
    if act == "sheet":
        import sheet
        reg_dir, _, doc = load(args.registry)
        layout = to_sheet_layout(
            doc,
            reg_dir,
            group=args.group,
            title=args.title,
            include_candidates=args.include_candidates,
        )
        if args.layout_out:
            layout_path = Path(args.layout_out).expanduser()
            unused(layout_path)
            _write_json(layout_path, layout)
        out_path = Path(args.out).expanduser()
        if not out_path.is_absolute():
            out_path = home / out_path
        roots = list({reg_dir.resolve(), home.resolve(), checkout.resolve(), out_path.resolve().parent})
        return sheet.build(layout, out_path, home, resolve=resolve_run_ref, strict=args.strict, roots=roots)
    if act == "replay":
        return replay_slot(
            args.registry,
            args.slot,
            run_fn=run_fn,
            checkout=checkout,
            home=home,
            priority=args.priority,
            timeout=args.timeout,
            max_mae=args.max_mae,
            use_candidate=args.candidate,
        )
    raise ValueError(f"Unknown set action: {act}")
