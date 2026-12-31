"""Execute animmeta: attach, project and round-trip animation metadata across sheet edits."""
import copy
from pathlib import Path

from capabilities.animmeta import core


def run(step, dest, resolve, render):
    dest = Path(dest)
    src_path = Path(resolve(step["input"]))
    source = core.load_sheet(src_path, resolve=resolve, explicit_image=step.get("image") if "target" not in step else None)

    if "metadata" in step:
        meta_doc = core.read_json(Path(resolve(step["metadata"])))
        count = len(source["frames"])
        if meta_doc.get("pixels_per_unit") is not None:
            source["pixels_per_unit"] = meta_doc["pixels_per_unit"]
        for key in ("frameTags", "events", "sockets", "hitboxes", "root_motion", "directions"):
            if key in meta_doc and meta_doc[key]:
                source[key] = copy.deepcopy(meta_doc[key])
        if "timeline" in meta_doc and len(meta_doc["timeline"].get("durations_ms", [])) == count:
            source["durations_ms"] = list(meta_doc["timeline"]["durations_ms"])
            source["timeline"] = core._timeline(source["durations_ms"], meta_doc["timeline"].get("fps"))

    frame_map = None
    if "target" in step:
        tgt_path = Path(resolve(step["target"]))
        target = core.load_sheet(tgt_path, resolve=resolve, explicit_image=step.get("image"))
        result, frame_map = core.project_metadata(
            source, target,
            frame_map=step.get("frame_map"),
            keep_target_durations=bool(step.get("keep_target_durations", False)),
        )
    elif "frame_map" in step:
        result, frame_map = core.project_metadata(
            source, source,
            frame_map=step["frame_map"],
            keep_target_durations=bool(step.get("keep_target_durations", False)),
        )
    else:
        result = copy.deepcopy(source)

    result = core.apply_overrides(result, step)

    result["pages"] = core.copy_pages(result, dest, "sheet.png")

    atlas_doc = core.emit_atlas(result, image_name="sheet.png")
    fb_doc = core.emit_flipbook(atlas_doc, result)
    ae_doc = core.emit_animexport(result, image_name="sheet.png")

    core.write_json(dest / "atlas.json", atlas_doc)
    core.write_json(dest / "flipbook.json", fb_doc)
    core.write_json(dest / "animexport.json", ae_doc)

    record = {
        "schema": core.SCHEMA,
        "name": result["name"],
        "source_schema": source.get("source_schema"),
        "target_schema": result.get("source_schema") if "target" in step else None,
        "image": "sheet.png",
        "pages": result["pages"],
        "size": list(result["size"]),
        "origin": "top-left",
        "alpha": result["alpha"],
        "blend": result["blend"],
        "loop": bool(result["loop"]),
        "padding": int(result["padding"]),
        "pixels_per_unit": result.get("pixels_per_unit"),
        "frames": result["frames"],
        "timeline": result["timeline"],
        "frameTags": result["frameTags"],
        "events": result["events"],
        "sockets": result["sockets"],
        "hitboxes": result["hitboxes"],
        "root_motion": result["root_motion"],
        "directions": result.get("directions", []),
        "companions": {
            "atlas": "atlas.json",
            "flipbook": "flipbook.json",
            "animexport": "animexport.json",
            "asset25d": "25d.json",
        },
    }
    if "indexed" in step:
        import indexed
        indexed.sheet(step, dest, record)
    if frame_map is not None:
        record["frame_map"] = frame_map
    out = dest / "animmeta.json"
    core.write_json(out, record)
    return out


def measure(step, path):
    path = Path(path)
    doc = core.read_json(path)
    n = len(doc["frames"])
    durations = doc["timeline"]["durations_ms"]
    valid = (
        n > 0
        and len(durations) == n
        and sum(durations) == doc["timeline"]["duration_ms"]
        and len(doc["root_motion"]) == n
        and all(len(v) == n for v in doc["sockets"].values())
        and all(len(v) == n for v in doc["hitboxes"].values())
        and all(0 <= t["from"] <= t["to"] < n for t in doc["frameTags"])
        and all(0 <= e["frame"] < n for e in doc["events"])
    )
    # Round-trip check: reload every emitted companion and verify core metadata survived.
    preserved = valid
    for companion in ("atlas.json", "flipbook.json", "animexport.json"):
        reloaded = core.load_sheet(path.with_name(companion))
        if (len(reloaded["frames"]) != n
                or reloaded["timeline"]["durations_ms"] != doc["timeline"]["durations_ms"]
                or reloaded["timeline"]["fps"] != doc["timeline"]["fps"]
                or (doc["pixels_per_unit"] is not None and reloaded["pixels_per_unit"] != doc["pixels_per_unit"])
                or len(reloaded["events"]) != len(doc["events"])
                or reloaded["sockets"] != doc["sockets"]
                or any(a.get(field, 0) != b.get(field, 0)
                       for a, b in zip(reloaded["frames"], doc["frames"])
                       for field in ("page", "rect", "source_size", "pivot", "trimmed", "rotated", "offset"))
                or set(reloaded["hitboxes"]) != set(doc["hitboxes"])):
            preserved = False
            break
    return {"metadata_valid": valid, "roundtrip_preserved": preserved}


def asset(step, path, provenance):
    doc = core.load_sheet(Path(path))
    return core.build_asset25d(
        doc,
        provenance,
        image_name="sheet.png",
        attachments={
            "animmeta": "animmeta.json",
            "atlas": "atlas.json",
            "flipbook": "flipbook.json",
            "animexport": "animexport.json",
        },
    )
