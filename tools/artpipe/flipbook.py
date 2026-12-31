"""Compact engine-neutral flipbook metadata from an Artpipe atlas.json."""

import bisect
import json
import math
from pathlib import Path


FIELDS = "input origin blend loop name texturepacker"
REQUIRED = "input"

SCHEMA = "artpipe.flipbook.v1"
ORIGINS = ("top-left", "bottom-left")
BLENDS = ("normal", "additive-src-alpha", "additive", "premultiplied", "multiply", "screen")
ALPHAS = ("straight", "premultiplied")
_KNOWN_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}


def _reject_nonfinite(token: str):
    raise ValueError(f"non-finite JSON constant: {token}")


def _int(value, label: str, minimum: int = 0) -> int:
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


def _write_json(path: Path, obj: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def _check_image_name(image_name) -> str:
    if (
        type(image_name) is not str
        or not image_name
        or image_name.strip() != image_name
        or "/" in image_name
        or "\\" in image_name
        or image_name in (".", "..")
        or image_name.startswith(("@", "~"))
    ):
        raise ValueError(f"meta.image must be a sibling PNG filename, found {image_name!r}")
    rel_img = Path(image_name)
    if rel_img.is_absolute() or rel_img.parts != (image_name,) or rel_img.suffix.lower() != ".png":
        raise ValueError("meta.image must be a sibling PNG filename")
    return image_name


def resolve_image(atlas_path: Path, image_name, resolve) -> Path:
    name = _check_image_name(image_name)
    parent = atlas_path.parent.resolve()
    image_path = Path(resolve(parent / name))
    resolved = image_path.resolve()
    if not resolved.is_relative_to(parent) or resolved.parent != parent:
        raise ValueError(f"atlas image escapes atlas directory: {name}")
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    if not resolved.is_file():
        raise ValueError(f"atlas image is not a file: {name}")
    return resolved


def verify_png(image_path: Path, expected_size: tuple[int, int]) -> tuple[int, int]:
    from PIL import Image
    try:
        with Image.open(image_path) as img:
            if img.format != "PNG":
                raise ValueError(f"sibling atlas must be a PNG, got {img.format}")
            actual = img.size
            img.verify()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"invalid sibling atlas PNG {image_path.name}: {exc}") from exc
    if actual != expected_size:
        raise ValueError(
            f"atlas PNG dimensions {actual[0]}x{actual[1]} do not match meta.size "
            f"{expected_size[0]}x{expected_size[1]}"
        )
    return actual


def validate(job: dict) -> None:
    """Lightweight preflight validation for flipbook step parameters."""
    if not isinstance(job, dict):
        raise ValueError("flipbook job must be an object")
    extras = set(job) - _KNOWN_KEYS
    if extras:
        raise ValueError(f"unsupported flipbook keys: {sorted(extras)}")
    if "input" in job and (type(job["input"]) is not str or not job["input"].strip()):
        raise ValueError("flipbook input must be a non-empty path string")
    if "origin" in job:
        origin = job["origin"]
        if type(origin) is not str or origin not in ORIGINS:
            raise ValueError(f"origin must be one of {', '.join(ORIGINS)}")
    if "blend" in job:
        blend = job["blend"]
        if type(blend) is not str or blend not in BLENDS:
            raise ValueError(f"blend must be one of {', '.join(BLENDS)}")
    if "loop" in job and type(job["loop"]) is not bool:
        raise ValueError("loop must be a boolean")
    if "name" in job and (type(job["name"]) is not str or not job["name"].strip()):
        raise ValueError("name must be a non-empty string")
    if "texturepacker" in job:
        tp = job["texturepacker"]
        if type(tp) is not str or tp not in ("hash", "array", "both"):
            raise ValueError("texturepacker must be one of ['hash', 'array', 'both']")


def _parse_pages(meta: dict) -> list[tuple[str, int, int]] | None:
    if "pages" not in meta:
        return None
    raw_pages = meta["pages"]
    if not isinstance(raw_pages, list) or not raw_pages:
        raise ValueError("meta.pages must be a non-empty array")
    pages: list[tuple[str, int, int]] = []
    seen_images: set[str] = set()
    for idx, page in enumerate(raw_pages):
        if not isinstance(page, dict):
            raise ValueError(f"meta.pages[{idx}] must be an object")
        if "page" in page and _int(page["page"], f"meta.pages[{idx}].page", 0) != idx:
            raise ValueError(f"meta.pages[{idx}].page must equal {idx}")
        img = _check_image_name(page.get("image"))
        if img in seen_images:
            raise ValueError(f"duplicate page image in meta.pages: {img}")
        seen_images.add(img)
        psize = page.get("size")
        if not isinstance(psize, dict):
            raise ValueError(f"meta.pages[{idx}].size must be an object with w and h")
        pw = _int(psize.get("w"), f"meta.pages[{idx}].size.w", 1)
        ph = _int(psize.get("h"), f"meta.pages[{idx}].size.h", 1)
        pages.append((img, pw, ph))
    return pages


def decode_sheet(doc: dict) -> tuple[list[dict], list[dict]]:
    """Decode flipbook pages and frames into canonical top-left coordinates."""
    size = doc.get("atlas_size")
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError("atlas_size must contain width and height")
    w, h = (_int(value, "atlas_size dimension", 1) for value in size)
    uvs = doc.get("uvs")
    if not isinstance(uvs, list) or not uvs:
        raise ValueError("uvs must be a non-empty array")
    count = len(uvs)

    def frame_list(field, default=None):
        if field not in doc:
            return default
        vals = doc[field]
        if not isinstance(vals, list):
            raise ValueError(f"{field} must be an array")
        if len(vals) != count:
            raise ValueError(f"{field} length ({len(vals)}) must match uvs length ({count})")
        return vals

    pivots = frame_list("pivots", [doc.get("pivot", [0.5, 0.5])] * count)
    indices = frame_list("page_indices", [0] * count)
    rotated = frame_list("rotated", [False] * count)
    trimmed = frame_list("trimmed", [False] * count)
    source_sizes = frame_list("source_sizes")
    source_offsets = frame_list("source_offsets")
    frame_list("frame_names")

    origin = doc.get("origin", "top-left")
    if origin not in ORIGINS:
        raise ValueError("origin must be top-left or bottom-left")
    if "pages" in doc:
        pages = doc["pages"]
        if not isinstance(pages, list) or not pages:
            raise ValueError("pages must be a non-empty array")
    else:
        if "image" not in doc:
            raise ValueError("image is required when pages are omitted")
        pages = [{"image": doc["image"], "size": [w, h]}]
    for i, page in enumerate(pages):
        if not isinstance(page, dict):
            raise ValueError(f"pages[{i}] must be an object")
        size = page.get("size")
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError(f"pages[{i}].size must contain w and h")
        _int(size[0], f"pages[{i}].size[0]", 1)
        _int(size[1], f"pages[{i}].size[1]", 1)
        _check_image_name(page.get("image", doc.get("image")))

    frames = []
    for i in range(count):
        uv, piv = uvs[i], pivots[i]
        if type(indices[i]) is not int or not 0 <= indices[i] < len(pages):
            raise ValueError(f"Invalid page index in frame {i}")
        pw, ph = pages[indices[i]]["size"]
        if not isinstance(uv, list) or len(uv) != 4:
            raise ValueError(f"uvs[{i}] must have four coordinates")
        u0, v0, u1, v1 = (_num(n, f"uvs[{i}]") for n in uv)
        if not (0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1):
            raise ValueError(f"uvs[{i}] must describe a positive rectangle inside the page")
        if not isinstance(piv, list) or len(piv) != 2:
            raise ValueError(f"pivots[{i}] must have two coordinates")
        px, py = (_num(n, f"pivots[{i}]") for n in piv)
        if type(rotated[i]) is not bool or type(trimmed[i]) is not bool:
            raise ValueError(f"rotated and trimmed flags must be Boolean in frame {i}")
        if origin == "bottom-left":
            top, bottom, py = 1.0 - v1, 1.0 - v0, 1.0 - py
        else:
            top, bottom = v0, v1
        x, y = round(u0 * pw), round(top * ph)
        x2, y2 = round(u1 * pw), round(bottom * ph)
        frame_w, frame_h = x2 - x, y2 - y
        if frame_w <= 0 or frame_h <= 0:
            raise ValueError(f"uvs[{i}] rounds to an empty pixel rectangle")
        crop = [frame_w, frame_h]
        if rotated[i]:
            crop.reverse()
        size = source_sizes[i] if source_sizes is not None else crop
        if not isinstance(size, list) or len(size) != 2:
            raise ValueError(f"source_sizes[{i}] must have width and height")
        size = [_int(n, f"source_sizes[{i}]", 1) for n in size]
        offset = source_offsets[i] if source_offsets is not None else [0, 0]
        if not isinstance(offset, list) or len(offset) != 2:
            raise ValueError(f"source_offsets[{i}] must have two coordinates")
        ox, oy = (_int(n, f"source_offsets[{i}]") for n in offset)
        if ox + crop[0] > size[0] or oy + crop[1] > size[1]:
            raise ValueError(f"source_offsets[{i}] and crop exceed source_sizes[{i}]")
        if origin == "bottom-left":
            oy = size[1] - oy - crop[1]
        frames.append({
            "page": indices[i],
            "filename": f"{i:04d}.png",
            "rect": [x, y, frame_w, frame_h],
            "pivot": [float(px), float(py)],
            "source_size": size,
            "offset": [ox, oy],
            "rotated": rotated[i],
            "trimmed": trimmed[i],
        })
    return pages, frames


def convert(
    doc: dict,
    *,
    origin: str = "top-left",
    blend: str | None = None,
    loop: bool | None = None,
    name: str = "flipbook",
    actual_size: tuple[int, int] | None = None,
    actual_page_sizes: list[tuple[int, int]] | None = None,
) -> dict:
    """Validate an Artpipe atlas document and convert it to compact flipbook metadata."""
    if type(origin) is not str or origin not in ORIGINS:
        raise ValueError(f"origin must be one of {', '.join(ORIGINS)}")
    if blend is not None and (type(blend) is not str or blend not in BLENDS):
        raise ValueError(f"blend must be one of {', '.join(BLENDS)}")
    if loop is not None and type(loop) is not bool:
        raise ValueError("loop must be a boolean")
    if type(name) is not str or not name.strip():
        raise ValueError("name must be a non-empty string")

    if not isinstance(doc, dict):
        raise ValueError("atlas.json must be a JSON object")
    frames = doc.get("frames")
    meta = doc.get("meta")
    if not isinstance(frames, list) or not frames:
        raise ValueError("atlas.json must contain a non-empty frames array")
    if not isinstance(meta, dict):
        raise ValueError("atlas.json must contain a meta object")

    parsed_pages = _parse_pages(meta)
    is_packed = ("packer" in meta) or (parsed_pages is not None)

    if parsed_pages is not None:
        image_name, sheet_w, sheet_h = parsed_pages[0]
        if "image" in meta and _check_image_name(meta["image"]) != image_name:
            raise ValueError("meta.image must match meta.pages[0].image")
        if "size" in meta:
            size = meta["size"]
            if not isinstance(size, dict):
                raise ValueError("meta.size must be an object with w and h")
            if (_int(size.get("w"), "meta.size.w", 1), _int(size.get("h"), "meta.size.h", 1)) != (sheet_w, sheet_h):
                raise ValueError("meta.size must match meta.pages[0].size")
        if actual_page_sizes is not None:
            if len(actual_page_sizes) != len(parsed_pages):
                raise ValueError("verified page count does not match meta.pages")
            for idx, ((img, pw, ph), actual) in enumerate(zip(parsed_pages, actual_page_sizes)):
                if actual != (pw, ph):
                    raise ValueError(
                        f"atlas PNG {img} dimensions {actual[0]}x{actual[1]} do not match "
                        f"meta.pages[{idx}].size {pw}x{ph}"
                    )
        elif actual_size is not None and actual_size != (sheet_w, sheet_h):
            raise ValueError(
                f"atlas PNG dimensions {actual_size[0]}x{actual_size[1]} do not match meta.size "
                f"{sheet_w}x{sheet_h}"
            )
        pages_info = parsed_pages
    else:
        image_name = _check_image_name(meta.get("image"))
        size = meta.get("size")
        if not isinstance(size, dict):
            raise ValueError("meta.size must be an object with w and h")
        sheet_w = _int(size.get("w"), "meta.size.w", 1)
        sheet_h = _int(size.get("h"), "meta.size.h", 1)
        if actual_size is not None and actual_size != (sheet_w, sheet_h):
            raise ValueError(
                f"atlas PNG dimensions {actual_size[0]}x{actual_size[1]} do not match meta.size "
                f"{sheet_w}x{sheet_h}"
            )
        pages_info = [(image_name, sheet_w, sheet_h)]

    src_origin = meta.get("origin", "top-left")
    if type(src_origin) is not str or src_origin not in ORIGINS:
        raise ValueError(f"meta.origin must be one of {', '.join(ORIGINS)}")

    duration_unit = meta.get("durationUnit", "ms")
    if duration_unit != "ms":
        raise ValueError(f"unsupported meta.durationUnit: {duration_unit}")

    alpha = meta.get("alpha", "straight")
    if type(alpha) is not str or alpha not in ALPHAS:
        raise ValueError(f"meta.alpha must be one of {', '.join(ALPHAS)}")

    meta_blend = meta.get("blend", "normal")
    if type(meta_blend) is not str or meta_blend not in BLENDS:
        raise ValueError(f"meta.blend must be one of {', '.join(BLENDS)}")

    meta_loop = meta.get("loop", True)
    if type(meta_loop) is not bool:
        raise ValueError("meta.loop must be a boolean")

    padding = _int(meta.get("padding", 0), "meta.padding", 0)
    extrude = _int(meta["extrude"], "meta.extrude", 0) if "extrude" in meta else None

    cols = _int(meta["columns"], "meta.columns", 1) if "columns" in meta else None
    rows = _int(meta["rows"], "meta.rows", 1) if "rows" in meta else None
    if cols is not None and rows is not None and cols * rows < len(frames):
        raise ValueError("meta.columns * meta.rows is smaller than frame count")

    meta_fps = None
    if "fps" in meta:
        meta_fps = _num(meta["fps"], "meta.fps")
        if meta_fps <= 0:
            raise ValueError("meta.fps must be positive")

    flip_y = src_origin != origin
    uvs: list[list[float]] = []
    pivots: list[list[float]] = []
    sizes: list[tuple[int, int]] = []
    page_indices: list[int] = []
    source_sizes: list[list[int]] = []
    source_offsets: list[list[int]] = []
    rotated_flags: list[bool] = []
    trimmed_flags: list[bool] = []
    durations: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    cursor_ms = 0

    for idx, entry in enumerate(frames):
        if not isinstance(entry, dict):
            raise ValueError(f"frames[{idx}] must be an object")
        if "filename" in entry and (type(entry["filename"]) is not str or not entry["filename"]):
            raise ValueError(f"frames[{idx}].filename must be a non-empty string")

        is_rotated = False
        if "rotated" in entry:
            if type(entry["rotated"]) is not bool:
                raise ValueError(f"frames[{idx}].rotated must be a boolean")
            is_rotated = entry["rotated"]
            if is_rotated and not is_packed:
                raise ValueError(f"frames[{idx}]: rotated atlas frames are not supported")

        is_trimmed = False
        if "trimmed" in entry:
            if type(entry["trimmed"]) is not bool:
                raise ValueError(f"frames[{idx}].trimmed must be a boolean")
            is_trimmed = entry["trimmed"]
            if is_trimmed and not is_packed:
                raise ValueError(f"frames[{idx}]: trimmed atlas frames are not supported")

        if "page" in entry:
            page_idx = _int(entry["page"], f"frames[{idx}].page", 0)
            if page_idx >= len(pages_info):
                raise ValueError(f"frames[{idx}].page {page_idx} out of range for {len(pages_info)} pages")
        else:
            page_idx = 0
        _, page_w, page_h = pages_info[page_idx]

        rect = entry.get("frame")
        if not isinstance(rect, dict):
            raise ValueError(f"frames[{idx}].frame must be an object")
        x = _int(rect.get("x"), f"frames[{idx}].frame.x", 0)
        y = _int(rect.get("y"), f"frames[{idx}].frame.y", 0)
        w = _int(rect.get("w"), f"frames[{idx}].frame.w", 1)
        h = _int(rect.get("h"), f"frames[{idx}].frame.h", 1)
        if x + w > page_w or y + h > page_h:
            raise ValueError(
                f"frames[{idx}].frame ({x}, {y}, {w}, {h}) exceeds atlas {page_w}x{page_h}"
            )

        trim_w, trim_h = (h, w) if is_rotated else (w, h)
        if "sourceSize" in entry:
            ss = entry["sourceSize"]
            if not isinstance(ss, dict):
                raise ValueError(f"frames[{idx}].sourceSize must be an object")
            sw = _int(ss.get("w"), f"frames[{idx}].sourceSize.w", 1)
            sh = _int(ss.get("h"), f"frames[{idx}].sourceSize.h", 1)
        else:
            sw, sh = trim_w, trim_h
        if "sourceOffset" in entry:
            so = entry["sourceOffset"]
            if not isinstance(so, dict):
                raise ValueError(f"frames[{idx}].sourceOffset must be an object")
            ox = _int(so.get("x"), f"frames[{idx}].sourceOffset.x", 0)
            oy = _int(so.get("y"), f"frames[{idx}].sourceOffset.y", 0)
            if ox > sw or oy > sh:
                raise ValueError(f"frames[{idx}].sourceOffset exceeds sourceSize")
        else:
            ox, oy = 0, 0
        if is_packed and (ox + trim_w > sw or oy + trim_h > sh):
            raise ValueError(f"frames[{idx}]: trimmed frame ({ox}, {oy}, {trim_w}, {trim_h}) exceeds sourceSize {sw}x{sh}")
        if "spriteSourceSize" in entry:
            sss = entry["spriteSourceSize"]
            if not isinstance(sss, dict):
                raise ValueError(f"frames[{idx}].spriteSourceSize must be an object")
            sx = _int(sss.get("x"), f"frames[{idx}].spriteSourceSize.x", 0)
            sy = _int(sss.get("y"), f"frames[{idx}].spriteSourceSize.y", 0)
            ssw = _int(sss.get("w"), f"frames[{idx}].spriteSourceSize.w", 1)
            ssh = _int(sss.get("h"), f"frames[{idx}].spriteSourceSize.h", 1)
            if (sx, sy) != (ox, oy) or (ssw, ssh) != (trim_w, trim_h):
                raise ValueError(f"frames[{idx}].spriteSourceSize does not match frame and sourceOffset")

        dur = _int(entry.get("duration"), f"frames[{idx}].duration", 1)

        piv = entry.get("pivot")
        if not isinstance(piv, dict):
            raise ValueError(f"frames[{idx}].pivot must be an object with x and y")
        px = _num(piv.get("x"), f"frames[{idx}].pivot.x", 0.0, 1.0)
        py = _num(piv.get("y"), f"frames[{idx}].pivot.y", 0.0, 1.0)

        u0 = x / page_w
        u1 = (x + w) / page_w
        if flip_y:
            v0 = (page_h - (y + h)) / page_h
            v1 = (page_h - y) / page_h
            py_out = 1.0 - py
            oy_out = sh - (oy + trim_h)
        else:
            v0 = y / page_h
            v1 = (y + h) / page_h
            py_out = py
            oy_out = oy

        uvs.append([u0, v0, u1, v1])
        pivots.append([px, py_out])
        sizes.append((trim_w, trim_h))
        page_indices.append(page_idx)
        source_sizes.append([sw, sh])
        source_offsets.append([ox, oy_out])
        rotated_flags.append(is_rotated)
        trimmed_flags.append(is_trimmed)
        starts.append(cursor_ms)
        cursor_ms += dur
        ends.append(cursor_ms)
        durations.append(dur)

    fps = meta_fps if meta_fps is not None else len(frames) * 1000.0 / cursor_ms
    out = {
        "schema": SCHEMA,
        "name": name.strip(),
        "image": image_name,
        "atlas_size": [sheet_w, sheet_h],
        "frame_size": [max(w for w, _ in sizes), max(h for _, h in sizes)],
        "origin": origin,
        "alpha": alpha,
        "blend": meta_blend if blend is None else blend,
        "loop": meta_loop if loop is None else loop,
        "pivot": pivots[0],
        "padding": padding,
        "uvs": uvs,
        "timeline": {
            "unit": "ms",
            "count": len(frames),
            "fps": fps,
            "duration_ms": cursor_ms,
            "duration_s": cursor_ms / 1000.0,
            "uniform": len(set(durations)) == 1,
            "durations_ms": durations,
            "starts_ms": starts,
            "ends_ms": ends,
        },
    }
    if len({(p[0], p[1]) for p in pivots}) > 1:
        out["pivots"] = pivots
    if len(set(sizes)) > 1:
        out["frame_sizes"] = [[w, h] for w, h in sizes]
    raw_names = [f.get("filename") for f in frames]
    if any(isinstance(fn, str) and fn.strip() for fn in raw_names):
        import sprites
        out["frame_names"] = sprites.unique_frame_names(raw_names, fallback=name.strip() or "frame")
    if is_packed:
        if extrude is not None:
            out["extrude"] = extrude
        if parsed_pages is not None:
            out["pages"] = [{"image": img, "size": [pw, ph]} for img, pw, ph in pages_info]
            out["page_indices"] = page_indices
        if any(trimmed_flags) or any(o != [0, 0] for o in source_offsets) or any(
            (s[0], s[1]) != sz for s, sz in zip(source_sizes, sizes)
        ):
            out["source_sizes"] = source_sizes
            out["source_offsets"] = source_offsets
            out["trimmed"] = trimmed_flags
        if any(rotated_flags):
            out["rotated"] = rotated_flags
            out["rotation"] = meta.get("rotation", "cw90")
    # Keep animation annotations available to consumers of a detached flipbook.
    for key in ("frameTags", "events", "root_motion", "directions", "clips", "pixels_per_unit", "sockets"):
        if key in doc or key in meta:
            out[key] = doc.get(key, meta.get(key))
    notes = [{k: f[k] for k in ("tags", "events", "root_motion") if k in f} for f in frames]
    if any(notes):
        out["annotations"] = notes
    return out


def sample(data: dict, time_ms: float) -> tuple[int, list[float]]:
    """Return (frame_index, uv_rect) for a playback timestamp in milliseconds."""
    t_in = _num(time_ms, "time_ms")
    timeline = data["timeline"]
    ends = timeline["ends_ms"]
    total = timeline["duration_ms"]
    count = timeline["count"]
    if data["loop"]:
        t = t_in % total
    else:
        t = min(max(t_in, 0.0), float(total))
    idx = min(bisect.bisect_right(ends, t), count - 1)
    return idx, data["uvs"][idx]


def flipbook(job: dict, dest: Path, resolve, render) -> Path:
    """Convert an existing Artpipe atlas.json and sibling PNG into flipbook.json."""
    validate(job)
    if not job.get("input"):
        raise ValueError("flipbook requires input")
    dest_dir = Path(dest)
    atlas_path = Path(resolve(job["input"]))
    if not atlas_path.is_file() or atlas_path.suffix.lower() != ".json":
        raise ValueError("flipbook input must be an existing atlas.json file")
    try:
        doc = json.loads(
            atlas_path.read_text(encoding="utf-8-sig"),
            parse_constant=_reject_nonfinite,
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"failed to parse atlas JSON {atlas_path.name}: {exc}") from exc

    if not isinstance(doc, dict) or not isinstance(doc.get("meta"), dict):
        raise ValueError("atlas.json must contain a meta object")
    meta = doc["meta"]
    parsed_pages = _parse_pages(meta)
    pngs = []
    if parsed_pages is not None:
        actual_page_sizes = []
        for img_name, pw, ph in parsed_pages:
            page_path = resolve_image(atlas_path, img_name, resolve)
            actual_page_sizes.append(verify_png(page_path, (pw, ph)))
            pngs.append((img_name, page_path))
        result = convert(
            doc,
            origin=job.get("origin", "top-left"),
            blend=job.get("blend"),
            loop=job.get("loop"),
            name=job.get("name", atlas_path.parent.name),
            actual_page_sizes=actual_page_sizes,
        )
    else:
        size = meta.get("size")
        if not isinstance(size, dict):
            raise ValueError("meta.size must be an object with w and h")
        expected_size = (_int(size.get("w"), "meta.size.w", 1), _int(size.get("h"), "meta.size.h", 1))

        image_path = resolve_image(atlas_path, meta.get("image"), resolve)
        actual_size = verify_png(image_path, expected_size)
        pngs.append((meta["image"], image_path))

        result = convert(
            doc,
            origin=job.get("origin", "top-left"),
            blend=job.get("blend"),
            loop=job.get("loop"),
            name=job.get("name", atlas_path.parent.name),
            actual_size=actual_size,
        )
    import shutil

    for name, source in pngs:
        target = dest_dir / name
        if target.resolve() != source:
            shutil.copyfile(source, target)
    target = dest_dir / "flipbook.json"
    _write_json(target, result)
    if "texturepacker" in job:
        import webformats
        webformats.write_texturepacker(
            doc,
            dest_dir,
            primary_name="flipbook.tp.json",
            array_name="flipbook.tp-array.json",
            layout=job["texturepacker"],
            clip_name=job.get("name", atlas_path.parent.name),
            source_dir=atlas_path.parent,
        )
    return target
