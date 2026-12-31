"""Runtime execution for the CPU recolour building block."""

import json
import numpy as np
from PIL import Image

import asset25d
import recolour


def _load_mask(step, key, resolve, size):
    if key not in step:
        return None
    with Image.open(resolve(step[key])) as im:
        values = im.convert("L")
    if values.size != size:
        raise ValueError(f"{key} size {list(values.size)} must match input {list(size)}")
    return np.asarray(values, dtype=np.uint8)


def run(step, dest, resolve, render):
    del render
    with Image.open(resolve(step["input"])) as im:
        source_rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    size = (source_rgba.shape[1], source_rgba.shape[0])
    mask_u8 = _load_mask(step, "mask", resolve, size)
    protect_u8 = _load_mask(step, "protect", resolve, size)

    weights_mask = None
    if "weights_mask" in step:
        with Image.open(resolve(step["weights_mask"])) as raw:
            if raw.size != size:
                raise ValueError("weights_mask must match input size")
            if raw.mode in ("1", "L"):
                blank = Image.new("L", raw.size)
                weights_mask = Image.merge("RGB", [raw.convert("L"), blank, blank])
            else:
                weights_mask = raw.convert("RGB")

    match_pixels = None
    if "match_image" in step:
        with Image.open(resolve(step["match_image"])) as mim:
            m_rgb = np.asarray(mim.convert("RGB"), dtype=np.uint8)
            m_a = np.asarray(mim.convert("RGBA"), dtype=np.uint8)[..., 3]
        if "match_mask" in step:
            with Image.open(resolve(step["match_mask"])) as mm:
                sel = np.asarray(mm.convert("L"), dtype=np.uint8)
            if sel.shape != m_rgb.shape[:2] or not np.any(sel > 127):
                raise ValueError("match_mask must match match_image and select at least one pixel")
            match_pixels = m_rgb[sel > 127]
        else:
            match_pixels = m_rgb[m_a > 0] if np.any(m_a > 0) else m_rgb.reshape(-1, 3)

    key_rgba = key_ink_rgba = key_paint_rgba = None
    if "key" in step:
        with Image.open(resolve(step["key"])) as kim:
            key_rgba = np.asarray(kim.convert("RGBA"), dtype=np.uint8)
    if "key_ink" in step and "key_paint" in step:
        with Image.open(resolve(step["key_ink"])) as iim, Image.open(resolve(step["key_paint"])) as pim:
            key_ink_rgba = np.asarray(iim.convert("RGBA"), dtype=np.uint8)
            key_paint_rgba = np.asarray(pim.convert("RGBA"), dtype=np.uint8)

    out_rgba, report = recolour.recolour_array(
        source_rgba,
        mode=step["mode"],
        mask=mask_u8,
        protect_mask=protect_u8,
        space=step.get("space"),
        keep_shading=step.get("keep_shading", True),
        edge_unmix=step.get("edge_unmix", True),
        shift=step.get("shift"),
        hue=step.get("hue", 0.0),
        chroma=step.get("chroma", 0.0),
        chroma_scale=step.get("chroma_scale", 1.0),
        lightness=step.get("lightness", 0.0),
        protect_dark_lines=step.get("protect_dark_lines"),
        color=step.get("color"),
        palette=step.get("palette"),
        source_palette=step.get("source_palette"),
        colors=step.get("colors"),
        dither=step.get("dither", "none"),
        alpha_threshold=step.get("alpha_threshold"),
        defringe=step.get("defringe", False),
        seed=step.get("seed", 42),
        tint=step.get("tint"),
        match_pixels=match_pixels,
        weights_mask=weights_mask,
        key_rgba=key_rgba,
        key_ink_rgba=key_ink_rgba,
        key_paint_rgba=key_paint_rgba,
        paper=step.get("paper", [255, 255, 255]),
        paper_tolerance=step.get("paper_tolerance", 16),
        align=step.get("align", "bounds"),
        min_overlap=step.get("min_overlap") or 0.0,
        extract_config=step.get("extract"),
    )

    key_artifacts = report.pop("_key_artifacts", None)
    if key_artifacts is not None:
        key_info, ids, holes, _lines, _fill = key_artifacts
        Image.fromarray(ids).save(dest / "ids.png")
        Image.fromarray(holes).save(dest / "holes.png")
        (dest / "paint.json").write_text(json.dumps(key_info, indent=2) + "\n", encoding="utf-8")

    out_path = dest / "recoloured.png"
    Image.fromarray(out_rgba, "RGBA").save(out_path)

    if step.get("indexed"):
        idx_meta = recolour.export_indexed_png(
            dest / "indexed.png",
            out_rgba,
            palette_rgb=report.get("palette"),
        )
        report["indexed"] = idx_meta

    (dest / "palette.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out_path


def measure(step, path):
    del step
    report = json.loads((path.parent / "palette.json").read_text(encoding="utf-8"))
    return {
        "outside_unchanged": report["outside_changed"] == 0 and report["outside_max"] == 0,
        "alpha_preserved": bool(report.get("alpha_preserved", report["alpha_changed"] == 0)),
        "out_of_palette_pixels": int(report.get("out_of_palette_pixels", 0)),
    }


def asset(step, path, provenance):
    report = json.loads((path.parent / "palette.json").read_text(encoding="utf-8"))
    size = report["size"]
    attachments = {"palette": "palette.json"}
    if step.get("indexed"):
        attachments["indexed"] = "indexed.png"
    if step.get("mode") == "key":
        attachments["paint"] = "paint.json"
    return {
        "schema": asset25d.VERSION,
        "pages": [{"image": path.name, "alpha": "straight", "size": size, "maps": {}}],
        "frames": [{"page": 0, "rect": [0, 0, *size]}],
        "directions": [],
        "clips": [],
        "pixels_per_unit": None,
        "pivot": None,
        "provenance": provenance,
        "attachments": attachments,
    }
