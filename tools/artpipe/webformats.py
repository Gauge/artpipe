"""Standard web-friendly delivery formats: TexturePacker JSON, KTX2, gltfpack, WebP/AVIF.

Planning and structural checks use only the Python standard library; Pillow,
NumPy, KTX-Software (`ktx`), and meshoptimizer (`gltfpack`) load lazily at run time.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from paths import find_command

KTX2_MAGIC = b"\xabKTX 20\xbb\r\n\x1a\n"
KTX2_SUPERCOMPRESSION = {0: "none", 1: "basis-lz", 2: "zstd", 3: "zlib"}
TP_LAYOUTS = ("hash", "array", "both")
KTX2_CODECS = ("etc1s", "uastc")
IMAGE_FORMATS = ("webp", "avif")
GLBPACK_MODES = ("quant", "meshopt")


def write_json(path: Path, obj: dict) -> Path:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)
    return path


def _reject_nonfinite(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _is_int(value) -> bool:
    return type(value) is int


def _pos_int(value, label: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _num(value, label: str, minimum: float | None = None, maximum: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    val = float(value)
    if minimum is not None and val < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    if maximum is not None and val > maximum:
        raise ValueError(f"{label} must be <= {maximum}")
    return val


# ---------------------------------------------------------------------------
# 1. TexturePacker JSON (JSON Hash and JSON Array)
# ---------------------------------------------------------------------------


_IMAGE_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".avif", ".gif", ".bmp", ".tif", ".tiff", ".ktx2", ".tga",
})


def _unique_name(base: str, used: set[str], index: int) -> str:
    name = base if isinstance(base, str) and base.strip() else f"frame_{index:04d}.png"
    if name not in used:
        used.add(name)
        return name
    raw_suffix = Path(name).suffix
    if raw_suffix.lower() in _IMAGE_EXTS:
        stem = name[: -len(raw_suffix)]
        suffix = raw_suffix
    else:
        stem = name
        suffix = ""
    n = 1
    while True:
        candidate = f"{stem}_{n:04d}{suffix}"
        if candidate not in used:
            used.add(candidate)
            return candidate
        n += 1


def _extract_animations(
    doc: dict,
    norm_frames: list[dict],
    *,
    default_name: str,
    meta: dict | None = None,
) -> dict[str, list[str]]:
    """Build ordered animation frame-name sequences from frameTags or clips."""
    animations: dict[str, list[str]] = {}
    tags = meta.get("frameTags") if isinstance(meta, dict) and "frameTags" in meta else doc.get("frameTags")
    if isinstance(tags, list) and tags:
        for tag in tags:
            if not isinstance(tag, dict) or "name" not in tag:
                continue
            start = _pos_int(tag.get("from", 0), "frameTag.from", 0)
            end = _pos_int(tag.get("to", len(norm_frames) - 1), "frameTag.to", start)
            if end >= len(norm_frames):
                raise ValueError(f"frameTag {tag['name']!r} range {start}..{end} exceeds frame count")
            animations[str(tag["name"])] = [norm_frames[i]["filename"] for i in range(start, end + 1)]
    if not animations:
        clips = doc.get("clips")
        if isinstance(clips, list):
            for clip in clips:
                if not isinstance(clip, dict):
                    continue
                cname = clip.get("name", default_name)
                if clip.get("direction"):
                    cname = f"{cname}_{clip['direction']}"
                indices = clip.get("frames") or [k["frame"] for k in clip.get("keys", [])]
                if indices:
                    animations[str(cname)] = [norm_frames[i]["filename"] for i in indices]
        elif isinstance(clips, dict):
            for cname, clip in clips.items():
                indices = clip if isinstance(clip, list) else clip.get("frames", [])
                if indices:
                    animations[str(cname)] = [norm_frames[i]["filename"] for i in indices]
    if not animations:
        animations[default_name] = [f["filename"] for f in norm_frames]
    return animations


def _extract_source_pages(doc: dict, *, source_dir: Path | None = None, clip_name: str | None = None):
    """Normalize Artpipe atlas, flipbook, dirsprite, animexport or 25d records into page data."""
    if not isinstance(doc, dict):
        raise ValueError("atlas metadata must be a JSON object")

    schema = doc.get("schema")

    # Case A: dirsprite.json -> load sibling atlas.json + preserve directional tags
    if "atlas" in doc and "frames" not in doc and isinstance(doc.get("atlas"), str):
        if source_dir is None:
            raise ValueError("dirsprite.json requires source_dir to load sibling atlas.json")
        atlas_rel = doc["atlas"]
        atlas_path = (source_dir / atlas_rel).resolve()
        if not atlas_path.is_relative_to(source_dir.resolve()) or not atlas_path.is_file():
            raise ValueError(f"missing sibling atlas referenced by dirsprite.json: {atlas_rel}")
        atlas_doc = json.loads(atlas_path.read_text(encoding="utf-8-sig"), parse_constant=_reject_nonfinite)
        return _extract_source_pages(atlas_doc, source_dir=atlas_path.parent, clip_name=clip_name)

    # Case B: Artpipe 25d.json (schema: "artpipe.25d.v1")
    if schema == "artpipe.25d.v1":
        pages_raw = doc.get("pages")
        frames_raw = doc.get("frames")
        if not isinstance(pages_raw, list) or not pages_raw:
            raise ValueError("25d.json requires non-empty pages")
        if not isinstance(frames_raw, list) or not frames_raw:
            raise ValueError("25d.json requires non-empty frames")
        default_pivot = doc.get("pivot") or [0.5, 0.5]
        pages = [
            {"page": i, "image": p["image"], "w": _pos_int(p["size"][0], "page.w"), "h": _pos_int(p["size"][1], "page.h")}
            for i, p in enumerate(pages_raw)
        ]
        used: set[str] = set()
        norm_frames = []
        for idx, fr in enumerate(frames_raw):
            page_idx = _pos_int(fr["page"], f"frames[{idx}].page", 0)
            if page_idx >= len(pages):
                raise ValueError(f"frames[{idx}].page out of range")
            rx, ry, rw, rh = [int(v) for v in fr["rect"]]
            rotated = bool(fr.get("rotated", False))
            # In 25d.json, rect is packed on-atlas [x, y, pw, ph]. TexturePacker expects unrotated trimmed [tw, th].
            tw, th = (rh, rw) if rotated else (rw, rh)
            ss = fr.get("source_size", [tw, th])
            sw, sh = _pos_int(ss[0], "source_size.w"), _pos_int(ss[1], "source_size.h")
            off = fr.get("offset", [0, 0])
            ox, oy = _pos_int(off[0], "offset.x", 0), _pos_int(off[1], "offset.y", 0)
            trimmed = ox != 0 or oy != 0 or tw != sw or th != sh
            piv = fr.get("pivot") or default_pivot
            fname = _unique_name(f"frame_{idx:04d}.png", used, idx)
            norm_frames.append({
                "filename": fname,
                "page": page_idx,
                "x": rx,
                "y": ry,
                "tw": tw,
                "th": th,
                "ox": ox,
                "oy": oy,
                "sw": sw,
                "sh": sh,
                "rotated": rotated,
                "trimmed": trimmed,
                "pivot": [float(piv[0]), float(piv[1])],
            })
        animations: dict[str, list[str]] = {}
        for clip in doc.get("clips", []):
            cname = clip["name"]
            if clip.get("direction"):
                cname = f"{cname}_{clip['direction']}"
            animations[cname] = [norm_frames[k["frame"]]["filename"] for k in clip["keys"]]
        if not animations:
            animations[clip_name or "default"] = [f["filename"] for f in norm_frames]
        return pages, norm_frames, animations, "RGBA8888"

    # Case C: Artpipe flipbook.json (schema: "artpipe.flipbook.v1")
    if schema == "artpipe.flipbook.v1":
        atlas_size = doc.get("atlas_size")
        uvs = doc.get("uvs")
        if not isinstance(atlas_size, list) or len(atlas_size) != 2 or not isinstance(uvs, list) or not uvs:
            raise ValueError("flipbook.json missing atlas_size or uvs")
        _pos_int(atlas_size[0], "atlas_size[0]")
        _pos_int(atlas_size[1], "atlas_size[1]")

        import flipbook

        source_pages, decoded_frames = flipbook.decode_sheet(doc)
        pages = [
            {
                "page": i,
                "image": page.get("image", doc.get("image")),
                "w": _pos_int(page["size"][0], f"pages[{i}].size[0]"),
                "h": _pos_int(page["size"][1], f"pages[{i}].size[1]"),
            }
            for i, page in enumerate(source_pages)
        ]
        base_name = clip_name or doc.get("name") or "flipbook"
        raw_names = doc.get("frame_names")
        use_raw_names = isinstance(raw_names, list) and len(raw_names) == len(decoded_frames)
        used = set()
        norm_frames = []
        for idx, frame in enumerate(decoded_frames):
            x, y, w, h = frame["rect"]
            rotated = frame["rotated"]
            tw, th = (h, w) if rotated else (w, h)
            sw, sh = frame["source_size"]
            ox, oy = frame["offset"]
            candidate = raw_names[idx] if use_raw_names and isinstance(raw_names[idx], str) and raw_names[idx].strip() else f"{base_name}_{idx:04d}.png"
            fname = _unique_name(candidate, used, idx)
            norm_frames.append({
                "filename": fname,
                "page": frame["page"],
                "x": x,
                "y": y,
                "tw": tw,
                "th": th,
                "ox": ox,
                "oy": oy,
                "sw": sw,
                "sh": sh,
                "rotated": rotated,
                "trimmed": frame["trimmed"],
                "pivot": frame["pivot"],
            })
        animations = _extract_animations(doc, norm_frames, default_name=base_name)
        return pages, norm_frames, animations, "RGBA8888"

    # Case D: animexport.json (frames with rect + pivot, clips mapping)
    if "clips" in doc and "frames" in doc and "meta" not in doc and isinstance(doc.get("frames"), list):
        image = doc.get("image") or "atlas.png"
        size = doc.get("size") or doc.get("atlas_size")
        if isinstance(size, dict):
            sheet_w, sheet_h = _pos_int(size.get("w"), "size.w"), _pos_int(size.get("h"), "size.h")
        elif isinstance(size, list) and len(size) == 2:
            sheet_w, sheet_h = _pos_int(size[0], "size[0]"), _pos_int(size[1], "size[1]")
        else:
            # Infer sheet bounds from frames or sibling image if available
            sheet_w = max(int(f["rect"][0]) + int(f["rect"][2]) for f in doc["frames"])
            sheet_h = max(int(f["rect"][1]) + int(f["rect"][3]) for f in doc["frames"])
            if source_dir is not None and (source_dir / image).is_file():
                from PIL import Image
                with Image.open(source_dir / image) as im:
                    sheet_w, sheet_h = im.size
        pages = [{"page": 0, "image": image, "w": sheet_w, "h": sheet_h}]
        used = set()
        base_name = clip_name or doc.get("name") or "anim"
        norm_frames = []
        raw_names = doc.get("frame_names") if doc.get("use_frame_names_for_texturepacker") else None
        use_raw_names = isinstance(raw_names, list) and len(raw_names) == len(doc["frames"])
        for idx, fr in enumerate(doc["frames"]):
            rx, ry, rw, rh = [int(v) for v in fr["rect"]]
            piv = fr.get("pivot", [0.5, 0.5])
            preferred = raw_names[idx] if use_raw_names else fr.get("filename")
            fname = _unique_name(preferred or f"{base_name}_{idx:04d}.png", used, idx)
            norm_frames.append({
                "filename": fname,
                "page": 0,
                "x": rx,
                "y": ry,
                "tw": rw,
                "th": rh,
                "ox": 0,
                "oy": 0,
                "sw": rw,
                "sh": rh,
                "rotated": False,
                "trimmed": False,
                "pivot": [float(piv[0]), float(piv[1])],
            })
        animations = {}
        clips = doc.get("clips", [])
        if isinstance(clips, list):
            for clip in clips:
                cname = clip.get("name", base_name)
                if clip.get("direction"):
                    cname = f"{cname}_{clip['direction']}"
                indices = clip.get("frames") or [k["frame"] for k in clip.get("keys", [])]
                if indices:
                    animations[cname] = [norm_frames[i]["filename"] for i in indices]
        elif isinstance(clips, dict):
            for cname, clip in clips.items():
                indices = clip if isinstance(clip, list) else clip.get("frames", [])
                if indices:
                    animations[cname] = [norm_frames[i]["filename"] for i in indices]
        if not animations:
            animations[base_name] = [f["filename"] for f in norm_frames]
        return pages, norm_frames, animations, "RGBA8888"

    # Case E: Artpipe atlas.json (atlas, animate, particles, atlaspack, dirsprite)
    frames_raw = doc.get("frames")
    meta = doc.get("meta")
    if not isinstance(frames_raw, list) or not frames_raw or not isinstance(meta, dict):
        raise ValueError("expected Artpipe atlas.json, flipbook.json, dirsprite.json, animexport.json, or 25d.json")

    fmt = meta.get("format", "RGBA8888")
    if isinstance(meta.get("pages"), list) and meta["pages"]:
        pages = [
            {
                "page": _pos_int(p.get("page", i), f"meta.pages[{i}].page", 0),
                "image": p["image"],
                "w": _pos_int(p["size"]["w"], f"meta.pages[{i}].size.w"),
                "h": _pos_int(p["size"]["h"], f"meta.pages[{i}].size.h"),
            }
            for i, p in enumerate(meta["pages"])
        ]
    else:
        size = meta.get("size")
        if not isinstance(size, dict):
            raise ValueError("meta.size must be an object with w and h")
        pages = [{
            "page": 0,
            "image": meta["image"],
            "w": _pos_int(size.get("w"), "meta.size.w"),
            "h": _pos_int(size.get("h"), "meta.size.h"),
        }]

    used = set()
    norm_frames = []
    for idx, entry in enumerate(frames_raw):
        if not isinstance(entry, dict) or not isinstance(entry.get("frame"), dict):
            raise ValueError(f"frames[{idx}] must be an object with frame rect")
        page_idx = _pos_int(entry.get("page", 0), f"frames[{idx}].page", 0)
        if page_idx >= len(pages):
            raise ValueError(f"frames[{idx}].page {page_idx} out of range")
        rect = entry["frame"]
        rx = _pos_int(rect.get("x"), f"frames[{idx}].frame.x", 0)
        ry = _pos_int(rect.get("y"), f"frames[{idx}].frame.y", 0)
        rw = _pos_int(rect.get("w"), f"frames[{idx}].frame.w", 1)
        rh = _pos_int(rect.get("h"), f"frames[{idx}].frame.h", 1)
        rotated = bool(entry.get("rotated", False))
        if type(entry.get("rotated", False)) is not bool:
            raise ValueError(f"frames[{idx}].rotated must be boolean")
        trimmed = bool(entry.get("trimmed", False))
        if type(entry.get("trimmed", False)) is not bool:
            raise ValueError(f"frames[{idx}].trimmed must be boolean")

        if isinstance(entry.get("spriteSourceSize"), dict):
            sss = entry["spriteSourceSize"]
            ox = _pos_int(sss.get("x"), f"frames[{idx}].spriteSourceSize.x", 0)
            oy = _pos_int(sss.get("y"), f"frames[{idx}].spriteSourceSize.y", 0)
            tw = _pos_int(sss.get("w"), f"frames[{idx}].spriteSourceSize.w", 1)
            th = _pos_int(sss.get("h"), f"frames[{idx}].spriteSourceSize.h", 1)
        else:
            # Artpipe atlaspack stores packed atlas rect (fh=tw, fw=th when rotated) in frame;
            # plain atlas stores unrotated cell dims in frame with sourceOffset.
            tw, th = (rh, rw) if rotated else (rw, rh)
            off = entry.get("sourceOffset") or {"x": 0, "y": 0}
            ox = _pos_int(off.get("x", 0), f"frames[{idx}].sourceOffset.x", 0)
            oy = _pos_int(off.get("y", 0), f"frames[{idx}].sourceOffset.y", 0)

        ss = entry.get("sourceSize")
        if isinstance(ss, dict):
            sw = _pos_int(ss.get("w"), f"frames[{idx}].sourceSize.w", 1)
            sh = _pos_int(ss.get("h"), f"frames[{idx}].sourceSize.h", 1)
        else:
            sw, sh = tw + ox, th + oy

        # Keep trimmed consistent with spriteSourceSize vs sourceSize
        if ox != 0 or oy != 0 or tw != sw or th != sh:
            trimmed = True

        piv_raw = entry.get("pivot", {"x": 0.5, "y": 0.5})
        if isinstance(piv_raw, dict):
            px = _num(piv_raw.get("x", 0.5), f"frames[{idx}].pivot.x", 0.0, 1.0)
            py = _num(piv_raw.get("y", 0.5), f"frames[{idx}].pivot.y", 0.0, 1.0)
        elif isinstance(piv_raw, list) and len(piv_raw) == 2:
            px = _num(piv_raw[0], f"frames[{idx}].pivot[0]", 0.0, 1.0)
            py = _num(piv_raw[1], f"frames[{idx}].pivot[1]", 0.0, 1.0)
        else:
            raise ValueError(f"frames[{idx}].pivot must be {{x, y}} or [x, y]")

        fname = _unique_name(entry.get("filename") or f"{idx:04d}.png", used, idx)
        norm_frames.append({
            "filename": fname,
            "page": page_idx,
            "x": rx,
            "y": ry,
            "tw": tw,
            "th": th,
            "ox": ox,
            "oy": oy,
            "sw": sw,
            "sh": sh,
            "rotated": rotated,
            "trimmed": trimmed,
            "pivot": [px, py],
        })

    animations = _extract_animations(doc, norm_frames, default_name=clip_name or "default", meta=meta)

    return pages, norm_frames, animations, fmt


def to_texturepacker_pages(
    doc: dict,
    *,
    layout: str = "hash",
    image_override: str | None = None,
    clip_name: str | None = None,
    source_dir: Path | None = None,
    scale: str = "1",
    page_json_names: list[str] | None = None,
) -> list[dict]:
    """Convert an Artpipe atlas/animation document into per-page TexturePacker JSON objects.

    Follows the de facto TexturePacker JSON Hash / JSON Array convention read by
    PixiJS, Phaser, and other 2D frameworks:
    - `frame` holds top-left atlas position (x, y) and UNROTATED trimmed dimensions (w, h),
      matching PixiJS `Spritesheet.ts` (which swaps frame.h/frame.w on the sheet when rotated=true).
    - `rotated: true` denotes a 90-degree clockwise rotation on the atlas page.
    - `spriteSourceSize` holds trimmed offset and dimensions within `sourceSize`.
    - `animations` maps animation names to ordered lists of frame keys present on the page.
    """
    if layout not in ("hash", "array"):
        raise ValueError("layout must be 'hash' or 'array'")
    pages, norm_frames, animations, fmt = _extract_source_pages(
        doc, source_dir=source_dir, clip_name=clip_name
    )
    if image_override is not None and len(pages) > 1:
        raise ValueError("image override is only supported for single-page atlases")

    if len(pages) > 1 and not page_json_names:
        page_json_names = ["texturepacker.json"] + [f"texturepacker-{i}.json" for i in range(1, len(pages))]
    all_frame_keys = {fr["filename"] for fr in norm_frames}
    full_anims = {name: list(seq) for name, seq in animations.items() if seq}

    results = []
    for page_idx, page in enumerate(pages):
        page_frames = [f for f in norm_frames if f["page"] == page_idx]
        if layout == "hash":
            frames_field: dict | list = {}
            for fr in page_frames:
                frames_field[fr["filename"]] = {
                    "frame": {"x": fr["x"], "y": fr["y"], "w": fr["tw"], "h": fr["th"]},
                    "rotated": fr["rotated"],
                    "trimmed": fr["trimmed"],
                    "spriteSourceSize": {"x": fr["ox"], "y": fr["oy"], "w": fr["tw"], "h": fr["th"]},
                    "sourceSize": {"w": fr["sw"], "h": fr["sh"]},
                    "pivot": {"x": fr["pivot"][0], "y": fr["pivot"][1]},
                }
        else:
            frames_field = [
                {
                    "filename": fr["filename"],
                    "frame": {"x": fr["x"], "y": fr["y"], "w": fr["tw"], "h": fr["th"]},
                    "rotated": fr["rotated"],
                    "trimmed": fr["trimmed"],
                    "spriteSourceSize": {"x": fr["ox"], "y": fr["oy"], "w": fr["tw"], "h": fr["th"]},
                    "sourceSize": {"w": fr["sw"], "h": fr["sh"]},
                    "pivot": {"x": fr["pivot"][0], "y": fr["pivot"][1]},
                }
                for fr in page_frames
            ]

        meta = {
            "app": "artpipe",
            "version": "1.0",
            "image": image_override if image_override is not None else page["image"],
            "format": fmt,
            "size": {"w": page["w"], "h": page["h"]},
            "scale": str(scale),
        }
        if len(pages) > 1 and page_json_names:
            meta["related_multi_packs"] = [
                name for j, name in enumerate(page_json_names) if j != page_idx
            ]

        tp_doc = {"frames": frames_field, "meta": meta}
        if full_anims:
            tp_doc["animations"] = {name: list(seq) for name, seq in full_anims.items()}
        validate_texturepacker(
            tp_doc,
            image_size=(page["w"], page["h"]),
            layout=layout,
            allowed_animation_keys=all_frame_keys if len(pages) > 1 else None,
        )
        results.append(tp_doc)
    return results


def to_texturepacker(
    doc: dict,
    *,
    layout: str = "hash",
    image_override: str | None = None,
    clip_name: str | None = None,
    source_dir: Path | None = None,
    scale: str = "1",
) -> dict:
    """Convert a single-page atlas/animation document into one TexturePacker JSON object."""
    pages = to_texturepacker_pages(
        doc,
        layout=layout,
        image_override=image_override,
        clip_name=clip_name,
        source_dir=source_dir,
        scale=scale,
    )
    if len(pages) != 1:
        raise ValueError(f"expected single-page atlas, found {len(pages)} pages; use to_texturepacker_pages")
    return pages[0]


def write_texturepacker(
    doc: dict,
    dest_dir: Path,
    *,
    primary_name: str = "texturepacker.json",
    array_name: str = "texturepacker-array.json",
    layout: str = "hash",
    image_override: str | None = None,
    clip_name: str | None = None,
    source_dir: Path | None = None,
) -> list[Path]:
    """Write TexturePacker JSON file(s) for hash, array, or both layouts."""
    if layout not in TP_LAYOUTS:
        raise ValueError(f"texturepacker layout must be one of {TP_LAYOUTS}")
    written: list[Path] = []
    modes = [("hash", primary_name), ("array", array_name)] if layout == "both" else [(layout, primary_name)]
    for mode, filename in modes:
        pages, _, _, _ = _extract_source_pages(doc, source_dir=source_dir, clip_name=clip_name)
        stem = Path(filename).stem
        suffix = Path(filename).suffix
        page_names = (
            [filename]
            if len(pages) == 1
            else [filename] + [f"{stem}-{i}{suffix}" for i in range(1, len(pages))]
        )
        tp_pages = to_texturepacker_pages(
            doc,
            layout=mode,
            image_override=image_override,
            clip_name=clip_name,
            source_dir=source_dir,
            page_json_names=page_names,
        )
        for name, tp_doc in zip(page_names, tp_pages):
            written.append(write_json(dest_dir / name, tp_doc))
    return written


def validate_texturepacker(
    doc: dict,
    *,
    image_size: tuple[int, int] | None = None,
    layout: str | None = None,
    allowed_animation_keys: set[str] | None = None,
) -> dict:
    """Validate a TexturePacker JSON Hash or Array document against the de facto spec."""
    if not isinstance(doc, dict):
        raise ValueError("TexturePacker document must be a JSON object")
    meta = doc.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("TexturePacker document missing meta object")
    image = meta.get("image")
    if not isinstance(image, str) or not image.strip() or "/" in image or "\\" in image or ".." in image:
        raise ValueError("meta.image must be a sibling filename")
    size = meta.get("size")
    if not isinstance(size, dict):
        raise ValueError("meta.size must be an object with w and h")
    sheet_w = _pos_int(size.get("w"), "meta.size.w")
    sheet_h = _pos_int(size.get("h"), "meta.size.h")
    if image_size is not None and tuple(image_size) != (sheet_w, sheet_h):
        raise ValueError(f"atlas image size {image_size} does not match meta.size {(sheet_w, sheet_h)}")
    if "scale" in meta and (not isinstance(meta["scale"], (str, int, float)) or isinstance(meta["scale"], bool)):
        raise ValueError("meta.scale must be a string or number")
    related = meta.get("related_multi_packs")
    if related is not None:
        if not isinstance(related, list) or not related:
            raise ValueError("meta.related_multi_packs must be a non-empty list of sibling filenames")
        seen_rel: set[str] = set()
        for rel in related:
            if not isinstance(rel, str) or not rel.strip() or "/" in rel or "\\" in rel or ".." in rel:
                raise ValueError(f"meta.related_multi_packs entry {rel!r} must be a sibling filename")
            if rel in seen_rel:
                raise ValueError(f"duplicate meta.related_multi_packs entry {rel!r}")
            seen_rel.add(rel)

    frames = doc.get("frames")
    if isinstance(frames, dict):
        detected = "hash"
        items = list(frames.items())
    elif isinstance(frames, list):
        detected = "array"
        items = []
        seen: set[str] = set()
        for idx, entry in enumerate(frames):
            if not isinstance(entry, dict):
                raise ValueError(f"frames[{idx}] must be an object")
            fname = entry.get("filename")
            if not isinstance(fname, str) or not fname.strip():
                raise ValueError(f"frames[{idx}].filename must be a non-empty string")
            if fname in seen:
                raise ValueError(f"duplicate frame filename {fname!r}")
            seen.add(fname)
            items.append((fname, entry))
    else:
        raise ValueError("frames must be a JSON object (hash) or array")

    if layout is not None and detected != layout:
        raise ValueError(f"expected TexturePacker {layout} layout, got {detected}")
    if not items:
        raise ValueError("TexturePacker frames must not be empty")

    keys: set[str] = set()
    rotated_count = 0
    trimmed_count = 0
    for name, entry in items:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("frame key must be a non-empty string")
        keys.add(name)
        if not isinstance(entry, dict):
            raise ValueError(f"frame {name!r} must be an object")
        for req in ("frame", "rotated", "trimmed", "spriteSourceSize", "sourceSize"):
            if req not in entry:
                raise ValueError(f"frame {name!r} missing required field {req!r}")
        if type(entry["rotated"]) is not bool or type(entry["trimmed"]) is not bool:
            raise ValueError(f"frame {name!r} rotated/trimmed must be booleans")
        rotated = entry["rotated"]
        trimmed = entry["trimmed"]
        if rotated:
            rotated_count += 1
        if trimmed:
            trimmed_count += 1

        fr = entry["frame"]
        sss = entry["spriteSourceSize"]
        ss = entry["sourceSize"]
        if not (isinstance(fr, dict) and isinstance(sss, dict) and isinstance(ss, dict)):
            raise ValueError(f"frame {name!r} geometry fields must be objects")
        fx = _pos_int(fr.get("x"), f"{name}.frame.x", 0)
        fy = _pos_int(fr.get("y"), f"{name}.frame.y", 0)
        fw = _pos_int(fr.get("w"), f"{name}.frame.w", 1)
        fh = _pos_int(fr.get("h"), f"{name}.frame.h", 1)
        atlas_w, atlas_h = (fh, fw) if rotated else (fw, fh)
        if fx + atlas_w > sheet_w or fy + atlas_h > sheet_h:
            raise ValueError(
                f"frame {name!r} rect ({fx},{fy},{atlas_w}x{atlas_h}) exceeds sheet {sheet_w}x{sheet_h}"
            )
        sx = _pos_int(sss.get("x"), f"{name}.spriteSourceSize.x", 0)
        sy = _pos_int(sss.get("y"), f"{name}.spriteSourceSize.y", 0)
        sw = _pos_int(sss.get("w"), f"{name}.spriteSourceSize.w", 1)
        sh = _pos_int(sss.get("h"), f"{name}.spriteSourceSize.h", 1)
        ow = _pos_int(ss.get("w"), f"{name}.sourceSize.w", 1)
        oh = _pos_int(ss.get("h"), f"{name}.sourceSize.h", 1)
        if (sw, sh) != (fw, fh):
            raise ValueError(f"frame {name!r} spriteSourceSize ({sw}x{sh}) must match unrotated frame ({fw}x{fh})")
        if sx + sw > ow or sy + sh > oh:
            raise ValueError(f"frame {name!r} spriteSourceSize exceeds sourceSize ({ow}x{oh})")
        if "pivot" in entry:
            piv = entry["pivot"]
            if not isinstance(piv, dict):
                raise ValueError(f"frame {name!r} pivot must be an object")
            _num(piv.get("x"), f"{name}.pivot.x", 0.0, 1.0)
            _num(piv.get("y"), f"{name}.pivot.y", 0.0, 1.0)

    anims = doc.get("animations")
    anim_count = 0
    if anims is not None:
        if not isinstance(anims, dict):
            raise ValueError("animations must be an object mapping clip names to frame lists")
        valid_keys = allowed_animation_keys if allowed_animation_keys is not None else (None if related is not None else keys)
        for cname, seq in anims.items():
            if not isinstance(cname, str) or not cname.strip() or not isinstance(seq, list) or not seq:
                raise ValueError(f"animation {cname!r} must map to a non-empty list of frame keys")
            for k in seq:
                if not isinstance(k, str) or not k.strip():
                    raise ValueError(f"animation {cname!r} contains invalid frame key {k!r}")
                if valid_keys is not None and k not in valid_keys:
                    raise ValueError(f"animation {cname!r} references unknown frame {k!r}")
        anim_count = len(anims)

    return {
        "layout": detected,
        "frames": len(items),
        "rotated": rotated_count,
        "trimmed": trimmed_count,
        "animations": anim_count,
        "size": [sheet_w, sheet_h],
    }


def _tp_frame_keys(doc: dict) -> set[str]:
    frames = doc.get("frames")
    if isinstance(frames, dict):
        return set(frames.keys())
    if isinstance(frames, list):
        return {entry["filename"] for entry in frames}
    return set()


def validate_texturepacker_set(primary_path: Path, *, layout: str | None = None) -> dict:
    """Validate a primary TexturePacker JSON file and every companion page in its multi-pack set."""
    primary_path = Path(primary_path)
    if not primary_path.is_file():
        raise ValueError(f"missing TexturePacker file {primary_path.name}")
    primary = json.loads(primary_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    summary = validate_texturepacker(primary, layout=layout)
    related = primary["meta"].get("related_multi_packs")
    if related is None:
        return {**summary, "pages": 1}

    if primary_path.name in related:
        raise ValueError(f"meta.related_multi_packs must not reference itself ({primary_path.name})")
    all_page_names = [primary_path.name, *related]
    expected_set = set(all_page_names)
    page_docs = [(primary_path.name, primary)]
    all_keys = _tp_frame_keys(primary)
    total_frames = summary["frames"]
    total_rotated = summary["rotated"]
    total_trimmed = summary["trimmed"]

    for rel in related:
        comp_path = primary_path.parent / rel
        if not comp_path.is_file():
            raise ValueError(f"missing companion TexturePacker page {rel}")
        try:
            comp_doc = json.loads(comp_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"failed to parse companion TexturePacker page {rel}: {exc}") from exc
        comp_summary = validate_texturepacker(comp_doc, layout=summary["layout"])
        comp_related = comp_doc["meta"].get("related_multi_packs")
        if comp_related is None or rel in comp_related or set([rel, *comp_related]) != expected_set:
            raise ValueError(f"companion page {rel} meta.related_multi_packs does not match multi-pack set")
        comp_keys = _tp_frame_keys(comp_doc)
        overlap = all_keys & comp_keys
        if overlap:
            raise ValueError(f"companion page {rel} duplicates frame keys {sorted(overlap)}")
        all_keys |= comp_keys
        total_frames += comp_summary["frames"]
        total_rotated += comp_summary["rotated"]
        total_trimmed += comp_summary["trimmed"]
        page_docs.append((rel, comp_doc))

    primary_anims = primary.get("animations")
    for name, pdoc in page_docs:
        validate_texturepacker(pdoc, layout=summary["layout"], allowed_animation_keys=all_keys)
        if pdoc.get("animations") != primary_anims:
            raise ValueError(f"companion page {name} animations do not match primary page")

    return {
        "layout": summary["layout"],
        "pages": len(page_docs),
        "frames": total_frames,
        "rotated": total_rotated,
        "trimmed": total_trimmed,
        "animations": summary["animations"],
        "size": summary["size"],
    }


def reconstruct_texturepacker_frames(doc: dict, image_path: Path) -> dict[str, "Image.Image"]:
    """Decode every frame from an atlas image using ONLY TexturePacker JSON (for round-trip QA)."""
    from PIL import Image

    with Image.open(image_path) as im:
        sheet = im.convert("RGBA")
    validate_texturepacker(doc, image_size=sheet.size)
    frames = doc["frames"]
    entries = frames.items() if isinstance(frames, dict) else ((f["filename"], f) for f in frames)
    decoded = {}
    for name, entry in entries:
        fr = entry["frame"]
        sss = entry["spriteSourceSize"]
        ss = entry["sourceSize"]
        fx, fy, fw, fh = fr["x"], fr["y"], fr["w"], fr["h"]
        if entry["rotated"]:
            crop = sheet.crop((fx, fy, fx + fh, fy + fw))
            crop = crop.transpose(Image.Transpose.ROTATE_90)
        else:
            crop = sheet.crop((fx, fy, fx + fw, fy + fh))
        canvas = Image.new("RGBA", (ss["w"], ss["h"]), (0, 0, 0, 0))
        canvas.paste(crop, (sss["x"], sss["y"]))
        decoded[name] = canvas
    return decoded


def reconstruct_atlas_frames(path: Path, doc: dict, resolve, image: Path | None = None, verify=None):
    """Verify every source page and stream frames reconstructed on sourceSize.

    ``_extract_source_pages`` delegates flipbooks to ``flipbook.decode_sheet``;
    the normalized frames then use the established TexturePacker/atlas decoder.
    An explicit image is only meaningful for a detached single-page flipbook.
    ``verify`` can supply a stdlib header preflight; the default verifies PNGs.
    """
    import flipbook
    import health_media

    path = Path(path)
    pages, frames, _, _ = _extract_source_pages(doc)
    if image is None:
        page_paths = [flipbook.resolve_image(path, page["image"], resolve) for page in pages]
    else:
        if len(pages) != 1:
            raise ValueError("image override is only supported for single-page atlases")
        page_paths = [Path(image)]
    for page, page_path in zip(pages, page_paths):
        expected = (page["w"], page["h"])
        if verify is None:
            flipbook.verify_png(page_path, expected)
        else:
            verify(page_path, expected)
    return health_media._atlas_images(
        path.parent.resolve(), pages, frames, None, page_paths=page_paths,
    )


# ---------------------------------------------------------------------------
# 2. Compressed GPU Textures: KTX2 with Basis Universal (ETC1S & UASTC)
# ---------------------------------------------------------------------------


def inspect_ktx2_header(path: Path) -> dict:
    """Validate a KTX2 binary file header and level index against the KTX 2.0 specification (stdlib)."""
    raw = Path(path).read_bytes()
    size = len(raw)
    if size < 80:
        raise ValueError(f"KTX2 file truncated ({size} bytes < 80-byte header)")
    if raw[:12] != KTX2_MAGIC:
        raise ValueError("Invalid KTX2 file identifier magic")
    (
        vk_format,
        type_size,
        pixel_width,
        pixel_height,
        pixel_depth,
        layer_count,
        face_count,
        level_count,
        supercompression,
        dfd_offset,
        dfd_length,
        kvd_offset,
        kvd_length,
        sgd_offset,
        sgd_length,
    ) = struct.unpack_from("<13I2Q", raw, 12)

    if pixel_width == 0 or pixel_height == 0:
        raise ValueError(f"KTX2 invalid dimensions {pixel_width}x{pixel_height}")
    if face_count not in (1, 6):
        raise ValueError(f"KTX2 invalid faceCount {face_count}")
    if supercompression not in KTX2_SUPERCOMPRESSION:
        raise ValueError(f"KTX2 unknown supercompressionScheme {supercompression}")
    levels = max(level_count, 1)
    level_index_end = 80 + levels * 24
    if level_index_end > size:
        raise ValueError("KTX2 level index extends past end of file")

    for label, off, length in (("DFD", dfd_offset, dfd_length), ("KVD", kvd_offset, kvd_length), ("SGD", sgd_offset, sgd_length)):
        if length and (off < level_index_end or off + length > size):
            raise ValueError(f"KTX2 {label} range [{off}, {off + length}) out of bounds ({size})")
    if dfd_length < 28:
        raise ValueError("KTX2 missing Data Format Descriptor (DFD)")
    dfd_total_size = struct.unpack_from("<I", raw, dfd_offset)[0]
    if dfd_total_size != dfd_length:
        raise ValueError(f"KTX2 DFD totalSize ({dfd_total_size}) != dfdByteLength ({dfd_length})")

    level_bytes = []
    for i in range(levels):
        byte_off, byte_len, uncomp_len = struct.unpack_from("<3Q", raw, 80 + i * 24)
        if byte_len == 0 or byte_off + byte_len > size:
            raise ValueError(f"KTX2 level {i} range [{byte_off}, {byte_off + byte_len}) invalid for file size {size}")
        level_bytes.append({"level": i, "offset": byte_off, "bytes": byte_len, "uncompressed_bytes": uncomp_len})

    # Inspect colorModel in DFD basic block (offset + 4 header + 4 vendor/desc/version/size -> byte +12)
    color_model = raw[dfd_offset + 12] if dfd_offset + 16 <= size else 0
    return {
        "vk_format": vk_format,
        "type_size": type_size,
        "width": pixel_width,
        "height": pixel_height,
        "depth": pixel_depth,
        "layers": layer_count,
        "faces": face_count,
        "levels": levels,
        "supercompression": KTX2_SUPERCOMPRESSION[supercompression],
        "color_model": color_model,  # 163 = ETC1S, 166 = UASTC
        "file_bytes": size,
        "level_index": level_bytes,
    }


def _ktx_binary() -> str:
    exe = find_command("ktx")
    if not exe:
        raise FileNotFoundError("KTX-Software 'ktx' binary missing; run ./art setup --tools ktx2")
    return exe


def encode_ktx2(
    src: Path,
    dest: Path,
    *,
    codec: str = "etc1s",
    color_space: str = "srgb",
    mipmaps: bool = False,
    zstd: int = 9,
    clevel: int = 1,
    qlevel: int = 128,
    uastc_quality: int = 1,
    uastc_rdo: bool = False,
    uastc_rdo_l: float = 1.0,
    normal_mode: bool = False,
    premultiply_alpha: bool = False,
    validate: bool = True,
    verify_mips: bool = False,
) -> dict:
    """Encode a raster texture or sprite atlas into KTX2 (Basis Universal ETC1S or UASTC)."""
    from PIL import Image
    import numpy as np

    if codec not in KTX2_CODECS:
        raise ValueError(f"ktx2 codec must be one of {KTX2_CODECS}")
    if color_space not in ("srgb", "linear"):
        raise ValueError("color_space must be 'srgb' or 'linear'")
    if normal_mode and color_space != "linear":
        raise ValueError("normal_mode requires color_space='linear'")

    ktx_bin = _ktx_binary()
    src = Path(src)
    dest = Path(dest)

    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "input.png"
        with Image.open(src) as im:
            has_alpha = "A" in im.getbands() or "transparency" in im.info
            if has_alpha and not normal_mode:
                rgba = im.convert("RGBA")
                if premultiply_alpha:
                    arr = np.asarray(rgba, dtype=np.float32)
                    a = arr[..., 3:4] / 255.0
                    arr[..., :3] = np.rint(arr[..., :3] * a)
                    rgba = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
                rgba.save(staged, format="PNG")
                vk_fmt = "R8G8B8A8_SRGB" if color_space == "srgb" else "R8G8B8A8_UNORM"
            else:
                rgb = im.convert("RGB")
                rgb.save(staged, format="PNG")
                vk_fmt = "R8G8B8_SRGB" if color_space == "srgb" else "R8G8B8_UNORM"
            src_size = [im.width, im.height]

        cmd = [
            ktx_bin,
            "create",
            "--testrun",
            "--format",
            vk_fmt,
            "--assign-tf",
            "srgb" if color_space == "srgb" else "linear",
            "--assign-primaries",
            "srgb" if color_space == "srgb" else "none",
        ]
        if mipmaps:
            cmd.append("--generate-mipmap")
        reference_cmd = cmd.copy()
        if normal_mode:
            cmd.append("--normal-mode")
        if codec == "etc1s":
            cmd.extend(["--encode", "basis-lz", "--clevel", str(int(clevel)), "--qlevel", str(int(qlevel))])
        else:
            cmd.extend(["--encode", "uastc", "--uastc-quality", str(int(uastc_quality))])
            if uastc_rdo:
                cmd.extend(["--uastc-rdo", "--uastc-rdo-l", str(float(uastc_rdo_l)), "--uastc-rdo-m"])
            if zstd and int(zstd) > 0:
                cmd.extend(["--zstd", str(int(zstd))])
        cmd.extend([str(staged), str(dest)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"ktx create failed ({proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}")

        if verify_mips:
            reference = Path(tmp) / "reference.ktx2"
            decoded = Path(tmp) / "decoded.ktx2"
            subprocess.run([*reference_cmd, str(staged), str(reference)], capture_output=True, check=True, timeout=180)
            subprocess.run([ktx_bin, "transcode", "--target", "rgba8", str(dest), str(decoded)],
                           capture_output=True, check=True, timeout=180)
            comparison = compare_levels(dest, reference, decoded, normal_mode)

    if validate:
        val = subprocess.run([ktx_bin, "validate", str(dest)], capture_output=True, text=True, timeout=60)
        if val.returncode != 0:
            raise RuntimeError(f"ktx validate failed: {(val.stderr or val.stdout).strip()[:400]}")

    header = inspect_ktx2_header(dest)
    src_bytes = src.stat().st_size
    out_bytes = dest.stat().st_size
    return {
        "codec": codec,
        "color_space": color_space,
        "mipmaps": bool(mipmaps),
        "normal_mode": bool(normal_mode),
        "premultiply_alpha": bool(premultiply_alpha),
        "source_size": src_size,
        "source_bytes": src_bytes,
        "output_bytes": out_bytes,
        "size_ratio": round(out_bytes / max(src_bytes, 1), 4),
        "header": header,
        "validated": bool(validate),
        **({"decoded_levels": comparison} if verify_mips else {}),
    }


def compare_levels(encoded, reference, decoded, normals):
    """Use the encoder's own uncompressed filter chain to isolate codec error."""
    from PIL import Image
    import numpy as np

    def read(path, header, level, w, h):
        channels = {23: 3, 29: 3, 37: 4, 43: 4}.get(header["vk_format"])
        if not channels or level["bytes"] != w*h*channels:
            raise ValueError("Expected tightly packed RGB8 or RGBA8 mip")
        data = np.fromfile(path, np.uint8, count=level["bytes"], offset=level["offset"])
        return data.reshape(h, w, channels).astype(np.float32) / 255

    def unit(a):
        return a / np.maximum(1e-8, np.linalg.norm(a, axis=-1, keepdims=True))

    src, ref, out = map(inspect_ktx2_header, (encoded, reference, decoded))
    if any(src[k] != ref[k] or src[k] != out[k] for k in ("levels", "width", "height")):
        raise ValueError("KTX mip dimensions or count differ")
    rows = []
    folder = encoded.parent / "decoded"
    folder.mkdir(exist_ok=True)
    for i, level in enumerate(src["level_index"]):
        w, h = (max(1, src[k] >> i) for k in ("width", "height"))
        expected = read(reference, ref, ref["level_index"][i], w, h)
        actual = read(decoded, out, out["level_index"][i], w, h)
        row = dict(level=i, size=[w, h], bytes=level["bytes"])
        if normals:
            # Pinned ktx transcode --target rgba8 expands both Basis codecs to RG01.
            xy = actual[..., :2] * 2 - 1
            xyz = unit(np.dstack((xy, np.sqrt(np.maximum(0, 1 - (xy**2).sum(-1))))))
            dot = (unit(expected * 2 - 1) * xyz).sum(-1)
            degrees = np.degrees(np.arccos(dot.clip(-1, 1)))
            row.update(mean_degrees=float(degrees.mean()), max_degrees=float(degrees.max()))
            actual = xyz * .5 + .5
        else:
            if expected.shape[-1] == 3:
                expected = np.dstack((expected, np.ones((h, w), np.float32)))
            row.update(coverage=float((actual[..., 3] >= .5).mean()),
                       reference_coverage=float((expected[..., 3] >= .5).mean()))
        row["channel_mae"] = abs(expected - actual).mean(axis=(0, 1), dtype=np.float64).tolist()
        Image.fromarray(np.rint(actual * 255).astype("uint8")).save(folder / f"{i}.png")
        rows.append(row)
    return rows


def decode_ktx2(ktx2_path: Path, dest_png: Path) -> Path:
    """Transcode a Basis Universal KTX2 texture to RGBA8 and extract level 0 as PNG."""
    ktx_bin = _ktx_binary()
    ktx2_path = Path(ktx2_path)
    dest_png = Path(dest_png)
    with tempfile.TemporaryDirectory(dir=dest_png.parent) as tmp:
        transcoded = Path(tmp) / "rgba8.ktx2"
        p1 = subprocess.run(
            [ktx_bin, "transcode", "--target", "rgba8", str(ktx2_path), str(transcoded)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if p1.returncode != 0:
            raise RuntimeError(f"ktx transcode failed: {(p1.stderr or p1.stdout).strip()[:400]}")
        p2 = subprocess.run(
            [ktx_bin, "extract", str(transcoded), str(dest_png)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if p2.returncode != 0:
            raise RuntimeError(f"ktx extract failed: {(p2.stderr or p2.stdout).strip()[:400]}")
    return dest_png


# ---------------------------------------------------------------------------
# 3. Compressed glTF: meshopt + quantization via gltfpack (meshoptimizer)
# ---------------------------------------------------------------------------


def _gltfpack_binary() -> str:
    exe = find_command("gltfpack")
    if not exe:
        raise FileNotFoundError("meshoptimizer 'gltfpack' binary missing; run ./art setup --tools glbpack")
    return exe


def encode_glbpack(
    src: Path,
    dest: Path,
    *,
    compression: str = "meshopt",
    level: str = "high",
    quantize: bool = True,
    pos_bits: int = 14,
    tex_bits: int = 12,
    nrm_bits: int = 8,
    col_bits: int = 8,
    simplify_ratio: float | None = None,
    simplify_error: float = 0.01,
    keep_nodes: bool = False,
    keep_materials: bool = False,
    keep_extras: bool = False,
    allow_open: bool = False,
    max_triangles: int | None = None,
) -> tuple[dict, dict]:
    """Optimize/compress a GLB with gltfpack and validate the result with glbcheck."""
    import glbcheck

    if compression not in ("meshopt", "none"):
        raise ValueError("compression must be 'meshopt' or 'none'")
    if level not in ("normal", "high"):
        raise ValueError("level must be 'normal' or 'high'")
    if not quantize and compression == "meshopt":
        raise ValueError("meshopt compression in gltfpack requires quantization (quantize=true)")

    gp_bin = _gltfpack_binary()
    src = Path(src)
    dest = Path(dest)
    cmd = [gp_bin, "-i", str(src), "-o", str(dest)]
    if compression == "meshopt":
        cmd.append("-cc" if level == "high" else "-c")
    if not quantize:
        cmd.append("-noq")
    else:
        cmd.extend([
            "-vp", str(int(pos_bits)),
            "-vt", str(int(tex_bits)),
            "-vn", str(int(nrm_bits)),
            "-vc", str(int(col_bits)),
        ])
    if simplify_ratio is not None:
        cmd.extend(["-si", str(float(simplify_ratio)), "-se", str(float(simplify_error))])
    if keep_nodes:
        cmd.append("-kn")
    if keep_materials:
        cmd.append("-km")
    if keep_extras:
        cmd.append("-ke")

    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        if src.suffix.lower() != ".glb":
            # gltfpack reads by extension. A .vrm is a GLB.
            alias = Path(scratch) / "source.glb"
            original = src.resolve()
            try:
                alias.symlink_to(original)
            except OSError:
                try:
                    alias.hardlink_to(original)
                except OSError:
                    shutil.copyfile(original, alias)
            cmd[2] = str(alias)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"gltfpack failed ({proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}")

    restored = restore_extensions(src, dest)
    # A model that was open before, such as a bust or a cloth, is not torn by packing it.
    report, errors, kept_flaws = glbcheck.inspect_kept(dest, [src], max_triangles=max_triangles, allow_open=allow_open)
    if errors:
        raise ValueError("glbcheck rejected packed GLB: " + "; ".join(errors))

    src_bytes = src.stat().st_size
    out_bytes = dest.stat().st_size
    summary = {
        "flaws_from_source": kept_flaws,
        "compression": compression,
        "level": level if compression == "meshopt" else "none",
        "quantize": bool(quantize),
        "bits": {"position": int(pos_bits), "texcoord": int(tex_bits), "normal": int(nrm_bits), "color": int(col_bits)},
        "source_bytes": src_bytes,
        "output_bytes": out_bytes,
        "size_ratio": round(out_bytes / max(src_bytes, 1), 4),
        "extensions_used": report["extensions"]["used"],
        "extensions_required": report["extensions"]["required"],
        "triangles": report["geometry"]["triangles"],
        "bounds": report["bounds"],
        "restored_extensions": restored,
    }
    return summary, report


# gltfpack drops extensions it does not know. These carry character data.
RESTORED_MATERIAL_EXTENSIONS = ("VRMC_materials_mtoon",)
RESTORED_ROOT_EXTENSIONS = ("VRMC_vrm", "VRMC_springBone")


def _rewrite_glb_json(path: Path, doc: dict) -> None:
    import struct

    raw = path.read_bytes()
    length, = struct.unpack_from("<I", raw, 12)
    rest = raw[20 + length:]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + rest
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


def restore_extensions(src: Path, dest: Path) -> list[str]:
    """Copy MToon and VRM extensions that gltfpack removed, remapping indices by name.

    Materials and nodes are matched by unique name and textures by image bytes.
    A VRM whose bindings cannot be matched (pack without keep_nodes and
    keep_materials) is rejected rather than delivered without its metadata."""
    import hashlib
    import glbcheck

    source, src_bin, _ = glbcheck._parse_glb_container(src)
    packed, out_bin, _ = glbcheck._parse_glb_container(dest)
    wanted = [n for n in RESTORED_ROOT_EXTENSIONS if n in source.get("extensions", {})]
    wanted += [n for n in RESTORED_MATERIAL_EXTENSIONS
               if any(n in m.get("extensions", {}) for m in source.get("materials", []))]
    if not wanted:
        return []

    def by_name(items):
        names = [item.get("name") for item in items]
        return {n: i for i, n in enumerate(names) if n and names.count(n) == 1}

    def image_keys(doc, blob):
        keys = []
        for tex in doc.get("textures", []):
            image = doc.get("images", [{}])[tex["source"]] if "source" in tex else {}
            view = doc["bufferViews"][image["bufferView"]] if "bufferView" in image else None
            data = blob[view.get("byteOffset", 0):view.get("byteOffset", 0) + view["byteLength"]] if view else b""
            keys.append(hashlib.sha256(data).hexdigest() if data else None)
        return keys

    def mapping(old_items, new_items):
        old, new = by_name(old_items), by_name(new_items)
        return {i: new[n] for n, i in old.items() if n in new}

    materials = mapping(source.get("materials", []), packed.get("materials", []))
    nodes = mapping(source.get("nodes", []), packed.get("nodes", []))
    # Quantization moves a mesh onto an unnamed child carrying the dequantization
    # transform, leaving the named node empty. Expression and first-person
    # bindings must point at the node that holds the mesh.
    packed_nodes = packed.get("nodes", [])
    for old, new in list(nodes.items()):
        if "mesh" not in source["nodes"][old] or "mesh" in packed_nodes[new]:
            continue
        holders, stack = [], list(packed_nodes[new].get("children", []))
        while stack:
            child = stack.pop()
            if "mesh" in packed_nodes[child]:
                holders.append(child)
            else:
                stack.extend(packed_nodes[child].get("children", []))
        if len(holders) == 1:
            nodes[old] = holders[0]
        else:
            del nodes[old]  # Any binding to it then fails with the keep_nodes hint.
    new_textures = {k: i for i, k in enumerate(image_keys(packed, out_bin)) if k}
    textures = {i: new_textures[k] for i, k in enumerate(image_keys(source, src_bin)) if k in new_textures}

    def remap(value, key=None):
        if isinstance(value, list):
            return [remap(v, key) for v in value]
        if not isinstance(value, dict):
            return value
        out = {}
        for k, v in value.items():
            table = {"node": nodes, "material": materials}.get(k)
            if table is not None and type(v) is int:
                if v not in table:
                    raise ValueError(f"Packing lost {k} {v} used by {key}. Use keep_nodes and keep_materials")
                out[k] = table[v]
            elif k == "index" and type(v) is int and key in RESTORED_MATERIAL_EXTENSIONS:
                if v not in textures:
                    raise ValueError(f"Packing lost texture {v} used by {key}")
                out[k] = textures[v]
            else:
                out[k] = remap(v, key)
        return out

    restored = []
    for name in wanted:
        if name in RESTORED_ROOT_EXTENSIONS:
            packed.setdefault("extensions", {})[name] = remap(source["extensions"][name], name)
        else:
            missed = 0
            for old, material in enumerate(source.get("materials", [])):
                if name not in material.get("extensions", {}):
                    continue
                if old not in materials:
                    missed += 1  # Merged or renamed by gltfpack. Use keep_materials to keep all.
                    continue
                target = packed["materials"][materials[old]].setdefault("extensions", {})
                target[name] = remap(material["extensions"][name], name)
            if missed:
                name = f"{name} (missing on {missed} merged materials, use keep_materials)"
        used = packed.setdefault("extensionsUsed", [])
        if name.split(" ")[0] not in used:
            used.append(name.split(" ")[0])
        restored.append(name)
    _rewrite_glb_json(dest, packed)
    return restored


def decode_glb_vertices(glb_path: Path):
    """Extract world-space triangle vertices from a GLB (decoding meshopt/quantized GLBs via gltfpack)."""
    import numpy as np
    import glbcheck

    glb_path = Path(glb_path)
    doc, bin_bytes, _ = glbcheck._parse_glb_container(glb_path)
    exts = set(doc.get("extensionsUsed", []))
    if "EXT_meshopt_compression" in exts or "KHR_mesh_quantization" in exts:
        gp_bin = _gltfpack_binary()
        with tempfile.TemporaryDirectory(dir=glb_path.parent) as tmp:
            unpacked = Path(tmp) / "unpacked.glb"
            proc = subprocess.run(
                [gp_bin, "-noq", "-vpf", "-vtf", "-vnf", "-i", str(glb_path), "-o", str(unpacked)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"gltfpack decode failed: {(proc.stderr or proc.stdout).strip()[:400]}")
            doc, bin_bytes, _ = glbcheck._parse_glb_container(unpacked)

    buffers = doc.get("buffers", [])
    buffer_views = doc.get("bufferViews", [])
    accessors = doc.get("accessors", [])
    meshes = doc.get("meshes", [])
    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes", [])
    buf_data = [bin_bytes[: buffers[0]["byteLength"]] if buffers and bin_bytes is not None else None]

    errors: list[str] = []
    node_mats = [glbcheck._node_local_matrix(n, i, errors) for i, n in enumerate(nodes)]
    parent_map = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent_map[c] = i
    roots = scenes[doc.get("scene", 0)].get("nodes", []) if scenes else [i for i in range(len(nodes)) if i not in parent_map]

    world_pts = []

    def walk(idx, parent_world):
        world = parent_world @ node_mats[idx]
        m_idx = nodes[idx].get("mesh")
        if m_idx is not None:
            rot_scale = world[:3, :3].T
            trans = world[:3, 3]
            for prim in meshes[m_idx].get("primitives", []):
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is None:
                    continue
                arr = glbcheck._read_accessor_array(pos_idx, accessors, buffer_views, buf_data)
                if arr is not None:
                    world_pts.append(arr.astype(np.float64) @ rot_scale + trans)
        for c in nodes[idx].get("children", []):
            walk(c, world)

    eye = np.eye(4, dtype=np.float64)
    for r in roots:
        walk(r, eye)
    return np.concatenate(world_pts, axis=0) if world_pts else np.empty((0, 3), dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. Web Images: Lossless WebP and Optional AVIF (Pillow)
# ---------------------------------------------------------------------------


def transparent(image) -> bool:
    """An alpha channel that says something: encoders drop one that is opaque everywhere."""
    return "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 255


def encode_web_image(
    src: Path,
    dest: Path,
    *,
    fmt: str = "webp",
    lossless: bool = True,
    quality: int = 80,
    method: int = 4,
    speed: int = 6,
) -> dict:
    """Encode an image to lossless/lossy WebP or AVIF via Pillow and verify decode."""
    import depth_map
    from PIL import Image, ImageOps, features

    if fmt not in IMAGE_FORMATS:
        raise ValueError(f"web image format must be one of {IMAGE_FORMATS}")
    if fmt == "webp" and not features.check("webp"):
        raise RuntimeError("Pillow was built without WebP support")
    if fmt == "avif" and not features.check("avif"):
        raise RuntimeError("Pillow was built without AVIF support")

    src = Path(src)
    dest = Path(dest)
    with Image.open(src) as source:
        im = ImageOps.exif_transpose(source)
        src_size = [im.width, im.height]
        has_alpha = "A" in im.getbands() or "transparency" in im.info
        prepared = depth_map.eight_bit(im).convert("RGBA" if has_alpha else "RGB")
        has_alpha = transparent(prepared)
        if fmt == "webp":
            save_kwargs = {"format": "WEBP", "lossless": bool(lossless), "method": int(method)}
            if lossless:
                save_kwargs["exact"] = True
                save_kwargs["quality"] = int(quality)
            else:
                save_kwargs["quality"] = int(quality)
            prepared.save(dest, **save_kwargs)
            expected_fmt = "WEBP"
        else:
            # AVIF uses YUV internally; lossless=True requests quality=100 + 4:4:4 chroma
            save_kwargs = {
                "format": "AVIF",
                "quality": 100 if lossless else int(quality),
                "speed": int(speed),
            }
            if lossless:
                save_kwargs["subsampling"] = "4:4:4"
            prepared.save(dest, **save_kwargs)
            expected_fmt = "AVIF"

    # Verify decoded output matches expected format, dimensions and alpha presence
    with Image.open(dest) as check:
        if check.format != expected_fmt:
            raise ValueError(f"decoded format {check.format!r} != {expected_fmt!r}")
        check.load()
        if list(check.size) != src_size:
            raise ValueError(f"decoded size {list(check.size)} != source size {src_size}")
        if has_alpha and "A" not in check.getbands():
            raise ValueError(f"the encoded {expected_fmt} lost the alpha of its source")
        out_mode = check.mode

    src_bytes = src.stat().st_size
    out_bytes = dest.stat().st_size
    return {
        "format": fmt,
        "lossless": fmt == "webp" and bool(lossless),
        "quality": 100 if (fmt == "avif" and lossless) else int(quality),
        "size": src_size,
        "mode": out_mode,
        "alpha": has_alpha,
        "source_bytes": src_bytes,
        "output_bytes": out_bytes,
        "size_ratio": round(out_bytes / max(src_bytes, 1), 4),
    }


def validate_delivery_options(job: dict) -> None:
    """Validate optional delivery format flags shared across legacy steps."""
    if "texturepacker" in job:
        val = job["texturepacker"]
        if type(val) is not str or val not in TP_LAYOUTS:
            raise ValueError(f"texturepacker must be one of {list(TP_LAYOUTS)}")
    if "ktx2" in job:
        val = job["ktx2"]
        if type(val) is not str or val not in KTX2_CODECS:
            raise ValueError(f"ktx2 must be one of {list(KTX2_CODECS)}")
    if "image_formats" in job:
        fmts = job["image_formats"]
        if (
            not isinstance(fmts, list)
            or not fmts
            or any(type(f) is not str or f not in IMAGE_FORMATS for f in fmts)
            or len(set(fmts)) != len(fmts)
        ):
            raise ValueError(f"image_formats must be a non-empty list of unique {list(IMAGE_FORMATS)} entries")
    if "glbpack" in job:
        val = job["glbpack"]
        if type(val) is not str or val not in GLBPACK_MODES:
            raise ValueError(f"glbpack must be one of {list(GLBPACK_MODES)}")


def emit_image_companions(
    job: dict,
    primary_png: Path,
    *,
    color_space: str = "srgb",
    normal_mode: bool = False,
) -> list[Path]:
    """Emit optional KTX2 and WebP/AVIF companions beside an image/atlas PNG when requested."""
    written: list[Path] = []
    if "ktx2" in job:
        out = primary_png.with_suffix(".ktx2")
        encode_ktx2(
            primary_png,
            out,
            codec=job["ktx2"],
            color_space=color_space,
            normal_mode=normal_mode,
        )
        written.append(out)
    for fmt in job.get("image_formats", ()):
        out = primary_png.with_suffix("." + fmt)
        encode_web_image(primary_png, out, fmt=fmt, lossless=(fmt == "webp"))
        written.append(out)
    return written
