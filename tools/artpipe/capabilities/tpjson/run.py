"""Emit TexturePacker JSON Hash and/or JSON Array from Artpipe atlas/animation JSON."""

import json
from pathlib import Path

import webformats


def run(step, dest, resolve, render):
    del render
    src = Path(resolve(step["input"]))
    doc = json.loads(src.read_text(encoding="utf-8-sig"), parse_constant=webformats._reject_nonfinite)
    if "atlas" in doc and "frames" not in doc and isinstance(doc.get("atlas"), str):
        atlas_ref = src.parent / doc["atlas"]
        resolve(atlas_ref)
    written = webformats.write_texturepacker(
        doc,
        Path(dest),
        primary_name="texturepacker.json",
        array_name="texturepacker-array.json",
        layout=step.get("layout", "hash"),
        image_override=step.get("image"),
        clip_name=step.get("name"),
        source_dir=src.parent,
    )
    return written[0]


def extra_outputs(step, path):
    """Return companion multi-page TexturePacker JSON filenames written beside primary."""
    layout = step.get("layout", "hash")
    primary_path = Path(path)
    primary = json.loads(primary_path.read_text(encoding="utf-8"), parse_constant=webformats._reject_nonfinite)
    extras = list(primary.get("meta", {}).get("related_multi_packs", []))
    if layout == "both":
        arr_path = primary_path.with_name("texturepacker-array.json")
        if arr_path.is_file():
            arr_doc = json.loads(arr_path.read_text(encoding="utf-8"), parse_constant=webformats._reject_nonfinite)
            extras.extend(arr_doc.get("meta", {}).get("related_multi_packs", []))
    return extras


def measure(step, path):
    layout = step.get("layout", "hash")
    primary_path = Path(path)
    expected = "hash" if layout in ("hash", "both") else "array"
    primary_info = webformats.validate_texturepacker_set(primary_path, layout=expected)
    if layout == "both":
        arr_path = primary_path.with_name("texturepacker-array.json")
        arr_info = webformats.validate_texturepacker_set(arr_path, layout="array")
        if arr_info["pages"] != primary_info["pages"]:
            raise ValueError(
                f"texturepacker-array page count ({arr_info['pages']}) does not match primary ({primary_info['pages']})"
            )
    return {"valid_spec": True}
