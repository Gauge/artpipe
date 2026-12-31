"""Read model facts and derive profile, install and rights indexes."""

from copy import deepcopy
from functools import cache
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from paths import publish_new, code_root, contained, runtime_home

SCHEMA = "artpipe.model/1"
STORE = code_root / "workflows/artpipe/models"
LOCAL = "data/artpipe/models/records"
LEGACY_PROFILES = "data/artpipe/models/profiles"
LEGACY_FETCHED = "data/artpipe/models/fetched.json"
TUNED = Path("data/artpipe/models/tuned")
NAME = re.compile(r"[a-z][a-z0-9_-]{0,62}")
_PIN_FIELDS = ("path", "sha256", "bytes")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_record(path, kind):
    return _checked(_read(path), path, kind)


def _checked(record, path, kind):
    if (not isinstance(record, dict) or record.get("schema") != SCHEMA
            or record.get("record") != kind or record.get("id") != path.stem):
        raise ValueError(f"Invalid {kind} record {path.name}")
    return record


def _legacy_profile(doc):
    return (isinstance(doc, dict) and "schema" not in doc and isinstance(doc.get("files"), dict)
            and all(isinstance(v, str) for v in doc["files"].values()))


@cache
def _store(root):
    # Older `./art register` wrote plain profiles into this store. They stay readable as local profiles.
    records, legacy = {}, {}
    for path in sorted((root / STORE.relative_to(code_root)).glob("*.json")):
        if path.name in {"base.json", "terms.json"}:
            continue
        doc = _read(path)
        if _legacy_profile(doc):
            legacy[path.stem] = path
        else:
            records[path.stem] = _checked(doc, path, "model")
    return records, legacy


def shipped(root=code_root):
    return _store(root)[0]


def vram_baselines(root=code_root):
    """The reference measurement from each shipped model's requirements."""
    return {name: rows[0] for name, record in shipped(root).items()
            if (rows := record.get("requires", {}).get("vram_mib"))}


def default_size(step):
    """True when a step draws no more than a default run: canvas, frames, seconds, detail and batch. Only such a step
    is covered by a `ran_on` row."""
    import model_profiles as profiles
    import video

    kind = step["kind"]
    if kind == "loratrain":     # training holds far more than a drawing with the same model
        return False
    if step.get("batch_size", 1) > 1 or len(step.get("references") or ()) > 1:
        return False
    if kind in profiles.AUDIO:
        most = profiles.AUDIO_SECONDS.get(profiles.audio_mode(step))
        return "seconds" not in step or (most is not None and step["seconds"] <= most)
    if kind in ("video", "guidedvideo"):
        usual = video.DEFAULTS["frames"] if kind == "video" else 33      # guidedvideo ran on 8 GB at its own default
        return step.get("frames", usual) <= usual and step.get("width", 0) * step.get("height", 0) <= video.WORK_PIXELS
    if kind == "mesh":
        rows = shipped().get("pixal3d", {}).get("requires", {}).get("ran_on", ()) if step.keys() & {"left", "back", "right"} else ()
        most = max((row.get("resolution", 512) for row in rows), default=512)       # several views go to another model, whose run was a finer one
        return step.get("resolution", 512) <= most and step.get("texture_size", 1024) <= 1024
    square = 1024 * 1024
    if kind in (*profiles.DRAW, "pose"):
        usual = (832, 1216) if kind == "pose" else None
        width, height = profiles.canvas_size(step, usual)
        base = profiles.canvas_size({"kind": kind}, usual)
        return width * height <= max(square, base[0] * base[1])
    size = step.get("size", 0)
    width, height = size if isinstance(size, (list, tuple)) else (size, size) if type(size) is int else (0, 0)
    width, height = step.get("width", width), step.get("height", height)
    return max(width * (height or width), (width or height) * height, step.get("work_pixels") or 0) <= square


def small_card(names, total_mib, root=code_root):
    """The largest shipped `ran_on` row that covers this card for every named model, or None. Ask `default_size` too.

    ComfyUI keeps in system memory what a card cannot hold, so such a run proves more than the declared need."""
    found = []
    for name in names:
        rows = [row for row in shipped(root).get(name, {}).get("requires", {}).get("ran_on", ())
                if row["vram_gib"] <= round((total_mib or 0) / 1024)]
        if not rows:
            return None
        found.append(max(rows, key=lambda row: row["vram_gib"]))
    return max(found, key=lambda row: row["vram_gib"]) if found else None


def video_ran_on(step, root=code_root):
    """Shipped `ran_on` rows covering a video or guidedvideo step's engine, canvas and frame count."""
    import video

    if step["kind"] not in ("video", "guidedvideo") or step.get("batch_size", 1) > 1:
        return []
    if step.keys() & {"offload", "variant"} or step.get("weight_dtype", "default") != "default":
        return []
    engine = step.get("engine", "ti2v")
    trained_area = video.WORK_PIXELS if engine == "ti2v" else video.WORK_PIXELS_480P
    area = max((step.get("width") or 0) * (step.get("height") or 0), step.get("work_pixels") or 0)
    if area > trained_area:
        return []
    usual = video.DEFAULTS["frames"] if step["kind"] == "video" else 33
    frames = step.get("frames", usual)
    if type(frames) is not int:
        return []
    rows = shipped(root).get(engine, {}).get("requires", {}).get("ran_on", ())
    return [row for row in rows if row.get("min_frames", 1) <= frames <= row.get("max_frames", usual)]


def video_measurement(step, total_mib=None, root=code_root):
    """(row, proven_on_this_card) from `video_ran_on`, or (None, False)."""
    rows = video_ran_on(step, root=root)
    if not rows:
        return None, False
    if total_mib is not None:
        fits = [row for row in rows if row["vram_gib"] <= round(total_mib / 1024)]
        if fits:
            return max(fits, key=lambda row: (row["vram_gib"], row["peak_mib"])), True
    larger = [row for row in rows if row["vram_gib"] >= 16 or total_mib is None]
    return (min(larger, key=lambda row: (row["vram_gib"], row["peak_mib"])), False) if larger else (None, False)


def fits_card(name, need_mib, total_mib):
    """Whether a model runs on a card of this size at its default settings: by its need, or because it ran on one so small."""
    return need_mib <= total_mib or small_card([name], total_mib) is not None


def _legacy_store(name, root=code_root):
    return _store(root)[1].get(name)


@cache
def components(root=code_root):
    store = root / STORE.relative_to(code_root) / "components"
    return {p.stem: _read_record(p, "component") for p in sorted(store.glob("*.json"))}


def bases():
    return sorted((r for r in shipped().values() if r["origin"] == "base"),
                  key=lambda r: r["base_order"])


def families():
    capabilities = {}
    for record in shipped().values():
        for kind, order in record.get("capabilities", {}).items():
            capabilities.setdefault(kind, []).append((order, record["id"]))
    return {kind: tuple(name for _, name in sorted(rows)) for kind, rows in capabilities.items()}


def graph_defaults(name):
    return shipped()[name]["graph_defaults"].copy()


def component_filename(name):
    return Path(components()[name]["path"]).name


def component_terms(record, root=code_root):
    terms = record.get("terms", {})
    term_id = terms.get("id")
    return {**(_terms_catalog(root)["terms"][term_id] if term_id else {}), **terms}


def civitai_families(root=code_root):
    return {name: r["links"]["civitai_family"] for name, r in shipped(root).items()
            if "civitai_family" in r.get("links", {})}

def _local_dir(home):
    return contained(home, LOCAL)


def _local_path(home, name):
    if not NAME.fullmatch(name) or name == "base":
        raise ValueError(f"Invalid model ID {name}")
    return contained(home, f"{LOCAL}/{name}.json")


def extension_components(home=None, *, cfg=None):
    """User component records in EXTENSIONS/components/, pinned like lock rows but outside the shipped indexes."""
    import art_config
    from user_extensions import component_row, directory

    cfg = cfg or art_config.load(None if home == runtime_home else home)
    try:
        store = contained(directory(cfg), "components")
    except (OSError, ValueError) as exc:
        return {}, [{"code": "model_record_invalid", "key": "components", "fact": str(exc),
                     "fix": "use a real directory for component records"}]
    shipped_rows = components()
    shipped_paths = {r["path"] for r in shipped_rows.values() if "path" in r}
    records, problems, paths = {}, [], set()
    for path in sorted(store.glob("*.json")):
        try:
            record = _read_record(contained(store, path.name), "component")
            json.dumps(record, allow_nan=False)
            if record.get("origin") != "local":
                raise ValueError("origin must be local")
            row = component_row(record)
            if path.stem in shipped_rows:
                raise ValueError("a component ID cannot replace a shipped component")
            if row["path"] in shipped_paths or row["path"] in paths:
                raise ValueError(f"install path {row['path']} is already pinned")
            paths.add(row["path"])
            records[path.stem] = record
        except (KeyError, TypeError, ValueError, OSError) as exc:
            problems.append({"code": "model_record_invalid", "key": f"components.{path.stem}",
                             "fact": str(exc), "fix": f"fix {path.name} in the components extension folder"})
    return records, problems


def profile_names(home=runtime_home, *, local=True, root=code_root):
    shipped_names = {name for name, r in shipped(root).items() if r["origin"] == "shipped"}
    if not local:
        return sorted(shipped_names)
    legacy_names = {p.stem for p in (home / LEGACY_PROFILES).glob("*.json") if p.stem != "base"}
    legacy_names.update(_store(root)[1])
    local_names = {p.stem for p in _local_dir(home).glob("*.json")
                   if not p.is_symlink() and _read_record(p, "model").get("family")}
    return sorted(shipped_names | legacy_names | local_names)


def has_profile(name, home=runtime_home):
    record = shipped().get(name, {})
    if record.get("family"):
        return True
    if not NAME.fullmatch(name) or name == "base":
        return False
    path = _local_path(home, name)
    if path.is_file():
        return bool(_read_record(path, "model").get("family"))
    return bool(_legacy_store(name)) or (home / LEGACY_PROFILES / f"{name}.json").is_file()


def registered_names(home=runtime_home):
    names = [p.stem for p in sorted(_local_dir(home).glob("*.json")) if not p.is_symlink()
             and (record := _read_record(p, "model"))["origin"] == "local"
             and record.get("family") and "fetched" not in record]
    return list(dict.fromkeys([*names, *_store(code_root)[1]]))


def profile_record(name, profile, relative_file):
    """Convert a validated local profile to a record, linking its installed components."""
    files = {}
    by_path = {r["path"]: r for r in components().values() if "path" in r}
    pins = profile.get("pins", {})
    for slot, filename in profile["files"].items():
        entry = {"file": filename}
        if slot in profile.get("precision", {}):
            entry["precision"] = profile["precision"][slot]
        if slot in pins:
            entry["pin"] = pins[slot]
        component = by_path.get(relative_file(slot, filename, profile["family"]))
        if component:
            component_pin = {k: component[k] for k in ("bytes", "sha256")}
            if slot not in pins or pins[slot] == component_pin:
                entry["component"] = component["id"]
            if pins.get(slot) == component_pin:
                entry.pop("pin")
                entry["pin_from_component"] = True
        files[slot] = entry
    record = {"schema": SCHEMA, "record": "model", "id": name, "origin": "local",
              "family": profile["family"], "files": files}
    if "source" in profile:
        record["source"] = {"url": profile["source"]}
    if "license" in profile:
        record["terms"] = {"license": profile["license"]}
    if "pins" in profile:
        record["pins_declared"] = True
    if "precision" not in profile:
        record["precision_omitted"] = True
    for key in ("variant_of", "sampling", "budget", "costs"):
        if key in profile:
            record[key] = profile[key]
    return record


def as_metadata(record, *, root=code_root):
    files = record["files"]
    profile = {"family": record["family"], "files": {s: f["file"] for s, f in files.items()}}
    for key in ("variant_of", "sampling", "budget", "costs"):
        if key in record:
            profile[key] = record[key]
    if not record.get("precision_omitted"):
        profile["precision"] = {s: f["precision"] for s, f in files.items() if "precision" in f}
    if "url" in record.get("source", {}):
        profile["source"] = record["source"]["url"]
    if "license" in record.get("terms", {}):
        profile["license"] = record["terms"]["license"]
    if record["origin"] == "base":
        direct = [components(root)[entry["component"]] for entry in files.values()]
        profile["license"] = " + ".join(dict.fromkeys(component_terms(c, root)["license"] for c in direct))
        if len(direct) == 1:
            profile["source"] = direct[0]["source"]["url"]
    if record.get("pins_declared"):
        pins = profile["pins"] = {}
        for slot, entry in files.items():
            if "pin" in entry:
                pins[slot] = entry["pin"]
            elif entry.get("pin_from_component"):
                component = components(root)[entry["component"]]
                pins[slot] = {k: component[k] for k in ("bytes", "sha256")}
    return deepcopy(profile)


def metadata(name, home=runtime_home, *, root=code_root, local=True):
    record = shipped(root).get(name, {})
    if record.get("family"):
        return as_metadata(record, root=root)
    if local:
        path = _local_path(home, name)
        if path.is_file():
            record = _read_record(path, "model")
            if record.get("family"):
                return as_metadata(record)
        elif legacy := _legacy_store(name, root):
            return _read(legacy)
        else:
            legacy = contained(home, f"{LEGACY_PROFILES}/{name}.json")
            if legacy.is_file():
                return _read(legacy)
    raise ValueError(f"Unknown model {name}. See ./art models")


def _fetched_view(record):
    fetched = deepcopy(record["fetched"])
    slot = record.get("fetched_slot")
    if slot:
        entry = record["files"][slot]
        pin = as_metadata(record)["pins"][slot]
        fetched.update(slot_file=entry["file"], precision=entry["precision"], **pin)
    if record.get("fetched_uses_profile_terms"):
        fetched["license"]["name"] = record["terms"]["license"]
    if record.get("fetched_uses_profile_source"):
        fetched["download_url"] = record["source"]["url"]
    return fetched


def fetched_records(home=runtime_home):
    # A record takes precedence over its old index entry. Old installations can be
    # read in place and do not require a bulk rewrite.
    result = {}
    try:
        legacy = _read(contained(home, LEGACY_FETCHED))
        if isinstance(legacy, dict) and isinstance(legacy.get("models"), dict):
            result.update({k: v for k, v in legacy["models"].items() if isinstance(v, dict)})
    except (OSError, ValueError):
        pass
    for path in sorted(_local_dir(home).glob("*.json")):
        if path.is_symlink():
            continue
        record = _read_record(path, "model")
        if "fetched" in record:
            result[path.stem] = _fetched_view(record)
    return result


def with_fetch(record, fetched):
    """Add download provenance, sharing fields with the profile when they describe the same file."""
    data = deepcopy(fetched)
    record["fetched"] = data
    for slot, entry in record.get("files", {}).items():
        pin = entry.get("pin", {})
        if (pin and pin == {k: data.get(k) for k in pin}
                and entry["file"] == data.get("slot_file") and "precision" in entry
                and entry["precision"] == data.get("precision")):
            record["fetched_slot"] = slot
            for key in (*pin, "slot_file", "precision"):
                data.pop(key)
            break
    license_name = record.get("terms", {}).get("license")
    if license_name and isinstance(data.get("license"), dict) and data["license"].get("name") == license_name:
        record["fetched_uses_profile_terms"] = True
        data["license"].pop("name")
    if data.get("download_url") and data["download_url"] == record.get("source", {}).get("url"):
        record["fetched_uses_profile_source"] = True
        data.pop("download_url")
    return record


def save(home, record, *, migrating=False):
    """Publish complete records atomically. Registration never overwrites a winning writer."""
    name = record["id"]
    path = _local_path(home, name)
    if (shipped().get(name, {}).get("family") or _legacy_store(name) or not migrating and
            ((home / LEGACY_PROFILES / f"{name}.json").exists() or name in fetched_records(home))):
        raise ValueError("Choose a new model ID. Existing profiles are preserved")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(_json(record))
        publish_new(tmp_path, path)
    except FileExistsError:
        raise ValueError("Choose a new model ID. Existing profiles are preserved") from None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return path.relative_to(home).as_posix()


def migrate_local(home):
    """Import legacy local facts once, preserving old files for older checkouts."""
    import model_fetch
    import model_profiles

    fetched = model_fetch.fetched_records(home)
    profiles = {p.stem: p for p in (home / LEGACY_PROFILES).glob("*.json") if not p.is_symlink()}
    result = {"ok": True, "written": [], "skipped": [], "errors": {}}
    for name in sorted(profiles.keys() | fetched.keys()):
        try:
            if _local_path(home, name).exists() or shipped().get(name, {}).get("family"):
                result["skipped"].append(name)
                continue
            if name in profiles:
                data = model_profiles._validate(_read(profiles[name]))
                record = profile_record(name, data, model_profiles.relative_file)
                record["origin"] = "legacy"
            else:
                record = {"schema": SCHEMA, "record": "model", "id": name, "origin": "fetched"}
            if name in fetched:
                with_fetch(record, fetched[name])
            result["written"].append(save(home, record, migrating=True))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result["errors"][name] = str(exc)
    result["ok"] = not result["errors"]
    return result


def _json(doc):
    return json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


@cache
def _indexes(root):
    rows = {}
    for component in components(root).values():
        for index, item in component.get("indexes", {}).items():
            fields = item["fields"].copy()
            if fields.pop("component_license", False):
                fields["license"] = component_terms(component, root)["license"]
            for key in fields.pop("component_source", ()):
                fields[key] = component["source"]["url"]
            fields.update({k: component[k] for k in _PIN_FIELDS})
            rows.setdefault(index, []).append((item["order"], fields))
    return {index: [row for _, row in sorted(items, key=lambda pair: pair[0])]
            for index, items in rows.items()}


def lock_rows(index, *, root=code_root, install_ids=False):
    rows = deepcopy(_indexes(root)[str(index)])
    if not install_ids:
        for row in rows:
            row.pop("install_id", None)
    return rows


def install_indexes(root=code_root):
    return sorted(_indexes(root))


def recipe(name):
    return deepcopy(shipped()[name]["installer"]["recipe"])


@cache
def _terms_catalog(root):
    return _read(root / STORE.relative_to(code_root) / "terms.json")


@cache
def _terms_ledger(root):
    entries = {}
    for record in components(root).values():
        if review := record.get("review"):
            entries[review["id"]] = {"sha256": record["sha256"], **{k: v for k, v in review.items() if k != "id"}}
    return {**_terms_catalog(root), "components": entries}


def terms_ledger(root=code_root):
    return deepcopy(_terms_ledger(root))


def sync_indexes(*, write=False):
    """Verify or regenerate checked-in compatibility indexes, including the terms projection."""
    indexes = {name: lock_rows(name) for name in install_indexes()}
    for record in shipped().values():
        if installer := record.get("installer"):
            indexes[installer["index"]] = installer["recipe"]
    indexes["workflows/artpipe/model-terms.lock.json"] = terms_ledger()
    indexes["workflows/artpipe/models/base.json"] = {r["id"]: as_metadata(r)["files"] for r in bases()}
    stale = []
    for name, value in indexes.items():
        path = contained(code_root, name)
        if not path.is_file() or _read(path) != value:
            stale.append(name)
            if write:
                path.write_text(_json(value), encoding="utf-8")
    return {"ok": write or not stale, "indexes": len(indexes), "changed" if write else "stale": sorted(stale)}


def cli():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=lambda s: Path(s).expanduser().resolve(), default=runtime_home)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show", metavar="ID")
    mode.add_argument("--write-indexes", action="store_true")
    mode.add_argument("--migrate-local", action="store_true")
    args = parser.parse_args()
    try:
        if args.migrate_local:
            value = migrate_local(args.home)
        elif args.show:
            path = _local_path(args.home, args.show) if NAME.fullmatch(args.show) and args.show != "base" else None
            value = (_read_record(path, "model") if path and path.is_file() else
                     shipped().get(args.show) or components().get(args.show)
                     or {"ok": False, "error": f"Unknown model {args.show}"})
        else:
            value = sync_indexes(write=args.write_indexes)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        value = {"ok": False, "error": str(exc)}
    print(_json(value), end="")
    return 0 if value.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(cli())
