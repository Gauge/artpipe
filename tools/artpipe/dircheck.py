"""Cross-direction consistency QA for 2.5D directional sprite sheets and reference sets.

When `input` is an element inventory (artpipe.char3d.inventory/1: views plus named elements
with a mask per view) it measures the multi-view character reference set element by element
(refcheck.py) and, with `fix_passes`, writes deterministic fix passes into its own output
folder. Inputs are never modified.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

DEFAULTS = {
    "layout": "direction-major",
    "anchor": "bottom-center",
    "alpha_threshold": 128,
    "max_height_drift_ratio": None,
    "max_pivot_drift_px": None,
    "min_mirror_iou": None,
    "max_palette_drift": None,
    "normal_unit_tol": 0.15,
    "max_bad_normal_ratio": 0.02,
    "max_timing_drift_ms": 1.0,
    "identity_check": False,
    "min_identity_similarity": 0.6,
    "identity_device": "auto",
    "strict": False,
    "fix_passes": 0,
}
# A long animal is taller seen from the front and a lopsided thing is no mirror image. Such drift is described from
# these values on and only fails where the caller sets the limit. dir_agree holds the rules that every shape keeps.
SHAPE_LIMITS = {"height_drift": ("max_height_drift_ratio", 0.08), "pivot_drift": ("max_pivot_drift_px", 4.0),
                "mirror_iou": ("min_mirror_iou", 0.8)}

FIELDS = (
    "input normals directions layout columns rows anchor alpha_threshold "
    "mirror_pairs max_height_drift_ratio max_pivot_drift_px min_mirror_iou "
    "max_palette_drift normal_unit_tol max_bad_normal_ratio max_timing_drift_ms "
    "identity_check min_identity_similarity identity_device strict "
    "fix_passes checks tolerances accept removal masks mask_threshold mask_min_threshold"
)
REQUIRED = "input"

LAYOUTS = ("direction-major", "frame-major")
ANCHORS = ("bottom-center", "centroid", "bbox-center")
IDENTITY_DEVICES = ("auto", "cpu", "cuda")
RASTER_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
_ALLOWED_KEYS = frozenset(FIELDS.split()) | {"id", "kind", "seed"}
_NATURAL_RE = re.compile(r"(\d+)")
_DIR_PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*?)[_-](\d+)$")
_ANGLE_RE = re.compile(r"^(?:dir_?|deg_?|angle_?)?(\d+(?:\.\d+)?)(?:deg)?$", re.IGNORECASE)

_MIRROR_NAME_PAIRS = (
    ("e", "w"),
    ("east", "west"),
    ("ne", "nw"),
    ("se", "sw"),
    ("northeast", "northwest"),
    ("southeast", "southwest"),
    ("nne", "nnw"),
    ("ene", "wnw"),
    ("ese", "wsw"),
    ("sse", "ssw"),
    ("right", "left"),
    ("front_right", "front_left"),
    ("back_right", "back_left"),
    ("side_right", "side_left"),
    ("diag_front_right", "diag_front_left"),
    ("diag_back_right", "diag_back_left"),
    ("r", "l"),
    ("fr", "fl"),
    ("br", "bl"),
)

_KNOWN_DIR_TOKENS = frozenset(
    {
        "n", "ne", "e", "se", "s", "sw", "w", "nw",
        "nne", "ene", "ese", "sse", "ssw", "wsw", "wnw", "nnw",
        "north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest",
        "front", "back", "left", "right",
        "front_left", "front_right", "back_left", "back_right",
        "side_left", "side_right", "up", "down",
        "f", "b", "l", "r", "fl", "fr", "bl", "br",
    }
)


def _natural_key(name: str) -> list[tuple[int, int | str]]:
    parts = _NATURAL_RE.split(name)
    return [(0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts if p]


def _is_int(value) -> bool:
    return type(value) is int


def _is_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _parse(job: dict) -> dict:
    if not isinstance(job, dict):
        raise ValueError("dircheck job must be a JSON object")
    extras = sorted(set(job) - _ALLOWED_KEYS)
    if extras:
        raise ValueError(f"unsupported dircheck keys {extras}")

    if "input" in job and (not isinstance(job["input"], str) or not job["input"].strip()):
        raise ValueError("input must be a non-empty path or @step reference")
    if "normals" in job and job["normals"] is not None:
        if not isinstance(job["normals"], str) or not job["normals"].strip():
            raise ValueError("normals must be a non-empty path or @step reference")

    directions = job.get("directions")
    if directions is not None:
        if _is_int(directions):
            if not 2 <= directions <= 64:
                raise ValueError("directions integer must be in 2..64")
        elif isinstance(directions, list) and len(directions) >= 2:
            if not all(isinstance(d, str) and d.strip() for d in directions):
                raise ValueError("directions list entries must be non-empty strings")
            if len(set(directions)) != len(directions):
                raise ValueError("directions list entries must be unique")
        else:
            raise ValueError("directions must be an integer in 2..64 or a list of >=2 unique names")

    layout = job.get("layout", DEFAULTS["layout"])
    if not isinstance(layout, str) or layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {list(LAYOUTS)}")

    columns = job.get("columns")
    if columns is not None and (not _is_int(columns) or columns <= 0):
        raise ValueError("columns must be a positive integer")
    rows = job.get("rows")
    if rows is not None and (not _is_int(rows) or rows <= 0):
        raise ValueError("rows must be a positive integer")

    anchor = job.get("anchor", DEFAULTS["anchor"])
    if not isinstance(anchor, str) or anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {list(ANCHORS)}")

    alpha_threshold = job.get("alpha_threshold", DEFAULTS["alpha_threshold"])
    if not _is_int(alpha_threshold) or not 1 <= alpha_threshold <= 255:
        raise ValueError("alpha_threshold must be an integer in 1..255")

    mirror_pairs = job.get("mirror_pairs")
    if mirror_pairs is not None:
        if not isinstance(mirror_pairs, list):
            raise ValueError("mirror_pairs must be a list of [left, right] pairs")
        for pair in mirror_pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("each mirror_pairs entry must be a 2-element [left, right] list")
            a, b = pair
            valid_str = isinstance(a, str) and isinstance(b, str) and a.strip() and b.strip()
            valid_int = _is_int(a) and _is_int(b) and a >= 0 and b >= 0
            if not (valid_str or valid_int) or a == b:
                raise ValueError("mirror_pairs entries must be two distinct direction names or indices")

    def _float_range(key: str, low: float, high: float | None = None, *, low_inc: bool = True) -> float:
        raw = job.get(key, DEFAULTS[key])
        if not _is_number(raw):
            raise ValueError(f"{key} must be a finite number")
        val = float(raw)
        if (val < low if low_inc else val <= low) or (high is not None and val > high):
            bound = f"[{low}, {high}]" if high is not None else f">= {low}"
            if not low_inc and high is not None:
                bound = f"({low}, {high}]"
            raise ValueError(f"{key} must be in {bound}")
        return val

    max_height_drift_ratio = _float_range("max_height_drift_ratio", 0.0, 1.0) if "max_height_drift_ratio" in job else None
    max_pivot_drift_px = _float_range("max_pivot_drift_px", 0.0) if "max_pivot_drift_px" in job else None
    min_mirror_iou = _float_range("min_mirror_iou", 0.0, 1.0) if "min_mirror_iou" in job else None
    max_palette_drift = _float_range("max_palette_drift", 0.0) if "max_palette_drift" in job else None
    normal_unit_tol = _float_range("normal_unit_tol", 0.0, 1.0, low_inc=False)
    max_bad_normal_ratio = _float_range("max_bad_normal_ratio", 0.0, 1.0)
    max_timing_drift_ms = _float_range("max_timing_drift_ms", 0.0)
    min_identity_similarity = _float_range("min_identity_similarity", -1.0, 1.0)

    identity_check = job.get("identity_check", DEFAULTS["identity_check"])
    if type(identity_check) is not bool:
        raise ValueError("identity_check must be a boolean")

    identity_device = job.get("identity_device", DEFAULTS["identity_device"])
    if not isinstance(identity_device, str) or identity_device not in IDENTITY_DEVICES:
        raise ValueError(f"identity_device must be one of {list(IDENTITY_DEVICES)}")

    strict = job.get("strict", DEFAULTS["strict"])
    if type(strict) is not bool:
        raise ValueError("strict must be a boolean")

    fix_passes = job.get("fix_passes", DEFAULTS["fix_passes"])
    if not _is_int(fix_passes) or not 0 <= fix_passes <= 8:
        raise ValueError("fix_passes must be an integer in 0..8")
    checks = job.get("checks")
    if checks is not None:
        from refcheck import CHECKS
        if not isinstance(checks, list) or not checks or any(c not in CHECKS for c in checks) or len(set(checks)) != len(checks):
            raise ValueError(f"checks must be a list of distinct names from {list(CHECKS)}")
    tolerances = job.get("tolerances")
    if tolerances is not None:
        from refcheck import tolerances as _tol
        if not isinstance(tolerances, dict):
            raise ValueError("tolerances must be an object of limits")
        _tol(tolerances)
    accept = job.get("accept")
    if accept is not None and (not isinstance(accept, list) or not all(
            isinstance(a, str) and a.count(":") >= 2 for a in accept)):
        raise ValueError("accept must be a list of ELEMENT:CHECK:VIEW keys")
    removal = job.get("removal")
    if removal is not None and (not isinstance(removal, str) or "{element}" not in removal):
        raise ValueError("removal must be a path pattern containing {element} (and usually {view})")
    masks = job.get("masks")
    if masks is not None:
        from element_masks import INVENTORY_BACKENDS
        if not isinstance(masks, str) or masks not in INVENTORY_BACKENDS:
            raise ValueError(f"masks must be one of {list(INVENTORY_BACKENDS)}")
    mask_threshold = job.get("mask_threshold")
    if mask_threshold is not None:
        if not _is_number(mask_threshold) or not (0.0 < float(mask_threshold) <= 1.0):
            raise ValueError("mask_threshold must be in (0.0, 1.0]")
        mask_threshold = float(mask_threshold)
    mask_min_threshold = job.get("mask_min_threshold")
    if mask_min_threshold is not None:
        hi = mask_threshold if mask_threshold is not None else 0.5
        if not _is_number(mask_min_threshold) or not (0.0 <= float(mask_min_threshold) <= hi):
            raise ValueError(f"mask_min_threshold must be in [0.0, {hi}]")
        mask_min_threshold = float(mask_min_threshold)

    return {
        "normals": job.get("normals"),
        "directions": directions,
        "layout": layout,
        "columns": columns,
        "rows": rows,
        "anchor": anchor,
        "alpha_threshold": alpha_threshold,
        "mirror_pairs": mirror_pairs,
        "max_height_drift_ratio": max_height_drift_ratio,
        "max_pivot_drift_px": max_pivot_drift_px,
        "min_mirror_iou": min_mirror_iou,
        "max_palette_drift": max_palette_drift,
        "normal_unit_tol": normal_unit_tol,
        "max_bad_normal_ratio": max_bad_normal_ratio,
        "max_timing_drift_ms": max_timing_drift_ms,
        "identity_check": identity_check,
        "min_identity_similarity": min_identity_similarity,
        "identity_device": identity_device,
        "strict": strict,
        "fix_passes": fix_passes,
        "checks": checks,
        "tolerances": tolerances,
        "accept": accept,
        "removal": removal,
        "masks": masks,
        "mask_threshold": mask_threshold,
        "mask_min_threshold": mask_min_threshold,
    }


def validate(job: dict) -> None:
    """Stdlib-only preflight parameter validation; paths and refs are checked by core."""
    _parse(job)


def _dir_has_pngs(folder: Path) -> bool:
    return any(p.is_file() and p.suffix.lower() == ".png" for p in folder.iterdir())


def check_path(path: Path, *, inspect_media: bool = False, image_header=None) -> None:
    """Stdlib-safe preflight check for local dircheck input or normals paths."""
    src = Path(path)
    if src.is_dir():
        if _dir_has_pngs(src):
            return
        for manifest_name in ("directions.json", "atlas.json", "frames.json"):
            if (src / manifest_name).is_file():
                return
        subdirs = [d for d in src.iterdir() if d.is_dir() and d.name.lower() != "normals"]
        if any(_dir_has_pngs(d) or (d / "atlas.json").is_file() for d in subdirs):
            return
        raise ValueError(f"{src.name} needs PNG frames, direction subdirectories, or a manifest JSON")
    if not src.is_file():
        raise ValueError(f"{src} must be a file or directory")
    ext = src.suffix.lower()
    if ext == ".json":
        try:
            doc = json.loads(src.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSON in {src.name}: {exc}") from exc
        if not isinstance(doc, dict) or not ({"frames", "directions"} & doc.keys() or {"views", "elements"} <= doc.keys()):
            raise ValueError(f"{src.name} needs 'frames' or 'directions' metadata, or 'views' and 'elements' (an element inventory)")
        return
    if ext in RASTER_EXTS:
        if inspect_media:
            from PIL import Image

            with Image.open(src) as im:
                if min(im.size) <= 0:
                    raise ValueError(f"invalid image dimensions in {src.name}")
        elif image_header is not None:
            image_header(src)
        return
    raise ValueError(f"{src.name} needs a manifest/atlas JSON, PNG directory, or raster sprite sheet")


# ---------------------------------------------------------------------------
# Color and normal math (lazy NumPy/PIL)
# ---------------------------------------------------------------------------

def srgb_to_oklab(rgb):
    """Convert uint8 or float [0, 255] sRGB (..., 3) to Oklab (..., 3) float64."""
    from checks import colour

    return colour.srgb_to_oklab(rgb, scale="byte")


def _read_rgba(path: Path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGBA"), dtype=np.uint8)


def _read_normal_image(path: Path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        im = ImageOps.exif_transpose(img)
        if "A" in im.getbands():
            return np.asarray(im.convert("RGBA"), dtype=np.uint8)
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Input loading (atlas.json, direction manifest JSON, directory, grid PNG)
# ---------------------------------------------------------------------------

def _resolve_relative(base: Path, raw_path: str, resolve_fn=None) -> Path:
    p = Path(raw_path)
    if not p.is_absolute():
        cand = (base / p).resolve()
        if cand.exists():
            if not cand.is_relative_to(base.resolve()):
                if resolve_fn is not None:
                    return Path(resolve_fn(raw_path))
                raise ValueError(f"path escapes manifest directory: {raw_path}")
            return cand
    if resolve_fn is not None:
        return Path(resolve_fn(raw_path))
    resolved = (base / p).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"missing referenced file: {raw_path}")
    return resolved


def _png_list(folder: Path) -> list[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    return sorted(files, key=lambda p: _natural_key(p.name))


def _load_atlas_frames(atlas_path: Path, *, normal: bool = False) -> tuple[list, list[float] | None, float | None, list[str | None], dict]:
    doc = json.loads(atlas_path.read_text(encoding="utf-8-sig"))
    meta = doc.get("meta", {}) if isinstance(doc.get("meta"), dict) else {}
    image_name = meta.get("image", "atlas.png")
    img_path = _resolve_relative(atlas_path.parent, str(image_name))
    sheet = _read_normal_image(img_path) if normal else _read_rgba(img_path)
    h_img, w_img = sheet.shape[:2]

    raw_frames = doc.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"{atlas_path.name} has no frames")

    frames = []
    durations: list[float] = []
    has_dur = True
    dir_tags: list[str | None] = []
    for i, entry in enumerate(raw_frames):
        if not isinstance(entry, dict) or not isinstance(entry.get("frame"), dict):
            raise ValueError(f"{atlas_path.name}: frame[{i}] missing rect")
        rect = entry["frame"]
        x, y, w, h = int(rect["x"]), int(rect["y"]), int(rect["w"]), int(rect["h"])
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > w_img or y + h > h_img:
            raise ValueError(f"{atlas_path.name}: frame[{i}] rect out of bounds")
        frames.append(sheet[y : y + h, x : x + w].copy())
        if "duration" in entry and _is_number(entry["duration"]):
            durations.append(float(entry["duration"]))
        else:
            has_dur = False
        tag = entry.get("direction")
        dir_tags.append(str(tag) if isinstance(tag, str) and tag.strip() else None)

    fps = float(meta["fps"]) if _is_number(meta.get("fps")) else None
    return frames, (durations if has_dur else None), fps, dir_tags, meta


def _group_flat_frames(
    frames: list,
    *,
    durations: list[float] | None = None,
    fps: float | None = None,
    dir_tags: list[str | None] | None = None,
    names_hint: list[str] | None = None,
    directions=None,
    layout: str = "direction-major",
) -> list[dict]:
    n = len(frames)
    if n < 2:
        raise ValueError(f"dircheck needs at least 2 directions, got {n} frame(s)")

    # Explicit per-frame direction tags in atlas/manifest preserve mismatched frame counts.
    if dir_tags and all(t is not None for t in dir_tags):
        order: list[str] = []
        grouped: dict[str, list[int]] = {}
        for idx, tag in enumerate(dir_tags):
            assert tag is not None
            if tag not in grouped:
                order.append(tag)
                grouped[tag] = []
            grouped[tag].append(idx)
        if isinstance(directions, list):
            if set(directions) != set(order):
                raise ValueError(f"directions option {directions} does not match tagged directions {order}")
            order = list(directions)
        elif _is_int(directions) and len(order) != directions:
            raise ValueError(f"expected {directions} directions, found {len(order)} tagged directions")
        entries = []
        for idx, name in enumerate(order):
            idxs = grouped[name]
            durs = [durations[k] for k in idxs] if durations is not None else None
            entries.append({
                "name": name,
                "index": idx,
                "frames": [frames[k] for k in idxs],
                "normals": None,
                "fps": fps,
                "durations_ms": durs,
            })
        return entries

    # Filename prefix grouping (e.g., N_0000.png, N_0001.png, E_0000.png...) when directions not forced.
    if directions is None and names_hint and len(names_hint) == n:
        parsed = []
        for stem in names_hint:
            m = _DIR_PREFIX_RE.fullmatch(stem)
            if m and m.group(1).lower().replace("-", "_") in _KNOWN_DIR_TOKENS:
                parsed.append((m.group(1), int(m.group(2))))
            else:
                parsed = []
                break
        if parsed:
            order = []
            grouped_idx: dict[str, list[tuple[int, int]]] = {}
            for i, (prefix, fnum) in enumerate(parsed):
                if prefix not in grouped_idx:
                    order.append(prefix)
                    grouped_idx[prefix] = []
                grouped_idx[prefix].append((fnum, i))
            if len(order) >= 2:
                entries = []
                for idx, name in enumerate(order):
                    idxs = [i for _, i in sorted(grouped_idx[name])]
                    durs = [durations[k] for k in idxs] if durations is not None else None
                    entries.append({
                        "name": name,
                        "index": idx,
                        "frames": [frames[k] for k in idxs],
                        "normals": None,
                        "fps": fps,
                        "durations_ms": durs,
                    })
                return entries

    if directions is None:
        num_dirs = n
        dir_names = None
    elif _is_int(directions):
        num_dirs = directions
        dir_names = None
    else:
        num_dirs = len(directions)
        dir_names = list(directions)

    if n % num_dirs != 0:
        raise ValueError(
            f"{n} frame(s) cannot be split evenly across {num_dirs} directions"
        )
    fpd = n // num_dirs

    if dir_names is None:
        if fpd == 1 and names_hint and len(names_hint) == num_dirs:
            # Use clean stem names when non-pure-numeric (e.g. S, SW, W), else dir_00..
            if not all(s.isdigit() for s in names_hint) and len(set(names_hint)) == num_dirs:
                dir_names = list(names_hint)
            else:
                dir_names = [f"dir_{i:02d}" for i in range(num_dirs)]
        else:
            dir_names = [f"dir_{i:02d}" for i in range(num_dirs)]

    entries = []
    for d in range(num_dirs):
        if layout == "direction-major":
            idxs = [d * fpd + f for f in range(fpd)]
        else:
            idxs = [f * num_dirs + d for f in range(fpd)]
        durs = [durations[k] for k in idxs] if durations is not None else None
        entries.append({
            "name": dir_names[d],
            "index": d,
            "frames": [frames[k] for k in idxs],
            "normals": None,
            "fps": fps,
            "durations_ms": durs,
        })
    return entries


def _load_single_direction_images(spec, base: Path, *, normal: bool = False, resolve_fn=None) -> tuple[list, list[float] | None, float | None]:
    reader = _read_normal_image if normal else _read_rgba
    if isinstance(spec, str):
        p = _resolve_relative(base, spec, resolve_fn)
        if p.is_dir():
            if (p / "atlas.json").is_file() and not _dir_has_pngs(p):
                fr, durs, fps, _, _ = _load_atlas_frames(p / "atlas.json", normal=normal)
                return fr, durs, fps
            pngs = _png_list(p)
            if not pngs:
                raise ValueError(f"no PNG frames in {p}")
            return [reader(f) for f in pngs], None, None
        if p.suffix.lower() == ".json":
            fr, durs, fps, _, _ = _load_atlas_frames(p, normal=normal)
            return fr, durs, fps
        return [reader(p)], None, None
    if isinstance(spec, list):
        if not spec:
            raise ValueError("direction frame list cannot be empty")
        return [reader(_resolve_relative(base, str(item), resolve_fn)) for item in spec], None, None
    raise ValueError(f"unsupported direction frame specification: {type(spec).__name__}")


def _load_direction_manifest(
    path: Path,
    *,
    directions=None,
    layout: str = "direction-major",
    normal: bool = False,
    resolve_fn=None,
) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict):
        raise ValueError(f"{path.name} must contain a JSON object")

    base = path.parent
    top_fps = float(doc["fps"]) if _is_number(doc.get("fps")) else None
    top_durations = (
        [float(v) for v in doc["durations_ms"]]
        if isinstance(doc.get("durations_ms"), list) and all(_is_number(v) for v in doc["durations_ms"])
        else None
    )

    if "directions" in doc:
        raw_dirs = doc["directions"]
        items: list[tuple[str, object]] = []
        if isinstance(raw_dirs, dict):
            items = [(str(k), v) for k, v in raw_dirs.items()]
        elif isinstance(raw_dirs, list):
            for idx, entry in enumerate(raw_dirs):
                if isinstance(entry, dict):
                    name = str(entry.get("name", f"dir_{idx:02d}"))
                    items.append((name, entry))
                else:
                    items.append((f"dir_{idx:02d}", entry))
        else:
            raise ValueError(f"{path.name}: 'directions' must be an object or list")

        if isinstance(directions, list):
            by_name = dict(items)
            missing = [d for d in directions if d not in by_name]
            if missing:
                raise ValueError(f"{path.name}: missing directions {missing}")
            items = [(d, by_name[d]) for d in directions]
        elif _is_int(directions) and len(items) != directions:
            raise ValueError(f"{path.name}: expected {directions} directions, found {len(items)}")

        entries = []
        for idx, (name, spec) in enumerate(items):
            d_fps = top_fps
            d_durs = top_durations
            d_normals = None
            if isinstance(spec, dict):
                if _is_number(spec.get("fps")):
                    d_fps = float(spec["fps"])
                if isinstance(spec.get("durations_ms"), list) and all(_is_number(v) for v in spec["durations_ms"]):
                    d_durs = [float(v) for v in spec["durations_ms"]]
                if "atlas" in spec:
                    frames, a_durs, a_fps, _, _ = _load_atlas_frames(
                        _resolve_relative(base, str(spec["atlas"]), resolve_fn), normal=normal
                    )
                    if d_durs is None:
                        d_durs = a_durs
                    if d_fps is None:
                        d_fps = a_fps
                elif "frames" in spec:
                    frames, a_durs, a_fps = _load_single_direction_images(
                        spec["frames"], base, normal=normal, resolve_fn=resolve_fn
                    )
                    if d_durs is None:
                        d_durs = a_durs
                    if d_fps is None:
                        d_fps = a_fps
                elif "image" in spec:
                    frames, _, _ = _load_single_direction_images(
                        spec["image"], base, normal=normal, resolve_fn=resolve_fn
                    )
                else:
                    raise ValueError(f"{path.name}: direction {name!r} needs 'frames', 'atlas', or 'image'")
                if not normal:
                    raw_norm = spec.get("normals", spec.get("normal"))
                    if raw_norm is not None:
                        d_normals, _, _ = _load_single_direction_images(
                            raw_norm, base, normal=True, resolve_fn=resolve_fn
                        )
            else:
                frames, a_durs, a_fps = _load_single_direction_images(
                    spec, base, normal=normal, resolve_fn=resolve_fn
                )
                if d_durs is None:
                    d_durs = a_durs
                if d_fps is None:
                    d_fps = a_fps

            entries.append({
                "name": name,
                "index": idx,
                "frames": frames,
                "normals": d_normals,
                "fps": d_fps,
                "durations_ms": d_durs,
            })
        return entries

    # Atlas JSON (frames are dicts with frame rects) vs vid2sheet frames.json (frames are strings)
    raw_frames = doc.get("frames")
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"{path.name} needs non-empty 'frames' or 'directions'")

    if isinstance(raw_frames[0], dict) and "frame" in raw_frames[0]:
        frames, durs, fps, dir_tags, meta = _load_atlas_frames(path, normal=normal)
        eff_dirs = directions
        if eff_dirs is None and "directions" in meta:
            m_dirs = meta["directions"]
            if _is_int(m_dirs) or isinstance(m_dirs, list):
                eff_dirs = m_dirs
        names_hint = [
            Path(str(entry.get("filename", f"dir_{i:02d}"))).stem
            for i, entry in enumerate(raw_frames)
        ]
        entries = _group_flat_frames(
            frames,
            durations=durs,
            fps=fps,
            dir_tags=dir_tags,
            names_hint=names_hint,
            directions=eff_dirs,
            layout=layout,
        )
        if not normal and isinstance(meta.get("normals"), str):
            norm_path = _resolve_relative(base, meta["normals"], resolve_fn)
            norm_entries = load_source(
                norm_path,
                directions=eff_dirs,
                layout=layout,
                normal=True,
                resolve_fn=resolve_fn,
            )
            _attach_normals(entries, norm_entries)
        return entries

    # Sequence JSON (list of relative frame paths)
    reader = _read_normal_image if normal else _read_rgba
    paths = [_resolve_relative(base, str(p), resolve_fn) for p in raw_frames]
    frames = [reader(p) for p in paths]
    names_hint = [p.stem for p in paths]
    return _group_flat_frames(
        frames,
        durations=top_durations,
        fps=top_fps,
        names_hint=names_hint,
        directions=directions,
        layout=layout,
    )


def _attach_normals(entries: list[dict], norm_entries: list[dict]) -> None:
    by_name = {e["name"]: e["frames"] for e in norm_entries}
    if all(e["name"] in by_name for e in entries):
        for e in entries:
            e["normals"] = by_name[e["name"]]
        return
    if len(norm_entries) == len(entries):
        for e, ne in zip(entries, norm_entries):
            e["normals"] = ne["frames"]
        return
    raise ValueError(
        f"normals direction count ({len(norm_entries)}) does not match color direction count ({len(entries)})"
    )


def load_source(
    source: Path,
    *,
    directions=None,
    layout: str = "direction-major",
    columns: int | None = None,
    rows: int | None = None,
    normal: bool = False,
    resolve_fn=None,
) -> list[dict]:
    """Load directional frames from JSON manifest/atlas, directory, or grid raster sheet."""
    src = Path(source)
    reader = _read_normal_image if normal else _read_rgba

    if src.is_file() and src.suffix.lower() == ".json":
        return _load_direction_manifest(
            src, directions=directions, layout=layout, normal=normal, resolve_fn=resolve_fn
        )

    if src.is_dir():
        subdirs = sorted(
            [d for d in src.iterdir() if d.is_dir() and d.name.lower() != "normals"],
            key=lambda p: _natural_key(p.name),
        )
        valid_subdirs = [d for d in subdirs if _dir_has_pngs(d) or (d / "atlas.json").is_file()]
        if valid_subdirs:
            if isinstance(directions, list):
                by_name = {d.name: d for d in valid_subdirs}
                missing = [n for n in directions if n not in by_name]
                if missing:
                    raise ValueError(f"missing direction subdirectories {missing}")
                valid_subdirs = [by_name[n] for n in directions]
            elif _is_int(directions) and len(valid_subdirs) != directions:
                raise ValueError(
                    f"expected {directions} direction subdirectories, found {len(valid_subdirs)}"
                )
            entries = []
            for idx, d in enumerate(valid_subdirs):
                if (d / "atlas.json").is_file() and not _dir_has_pngs(d):
                    fr, durs, fps, _, _ = _load_atlas_frames(d / "atlas.json", normal=normal)
                else:
                    pngs = _png_list(d)
                    fr = [reader(p) for p in pngs]
                    durs, fps = None, None
                entries.append({
                    "name": d.name,
                    "index": idx,
                    "frames": fr,
                    "normals": None,
                    "fps": fps,
                    "durations_ms": durs,
                })
            norm_dir = src / "normals"
            if not normal and norm_dir.is_dir():
                norm_entries = load_source(
                    norm_dir, directions=directions, layout=layout, normal=True, resolve_fn=resolve_fn
                )
                _attach_normals(entries, norm_entries)
            return entries

        pngs = _png_list(src)
        if pngs:
            frames = [reader(p) for p in pngs]
            entries = _group_flat_frames(
                frames,
                names_hint=[p.stem for p in pngs],
                directions=directions,
                layout=layout,
            )
            norm_dir = src / "normals"
            if not normal and norm_dir.is_dir():
                norm_entries = load_source(
                    norm_dir, directions=directions, layout=layout, normal=True, resolve_fn=resolve_fn
                )
                _attach_normals(entries, norm_entries)
            return entries

        for manifest_name in ("directions.json", "atlas.json", "frames.json"):
            cand = src / manifest_name
            if cand.is_file():
                return _load_direction_manifest(
                    cand, directions=directions, layout=layout, normal=normal, resolve_fn=resolve_fn
                )
        raise ValueError(f"no PNG frames or manifest found in {src}")

    if src.is_file() and src.suffix.lower() in RASTER_EXTS:
        sheet = reader(src)
        h_img, w_img = sheet.shape[:2]
        n_dirs = len(directions) if isinstance(directions, list) else directions
        cols = columns
        rws = rows
        if cols is None and rws is None:
            if n_dirs is None:
                raise ValueError(
                    "slicing a raster sheet requires 'directions' or 'columns' (or pass atlas.json / frames dir)"
                )
            cols = n_dirs
            rws = 1
        elif cols is not None and rws is None:
            if n_dirs is not None:
                rws = math.ceil(n_dirs / cols)
            else:
                rws = 1
        elif cols is None and rws is not None:
            if n_dirs is not None:
                cols = math.ceil(n_dirs / rws)
            else:
                raise ValueError("specify 'columns' or 'directions' along with 'rows'")
        if w_img % cols != 0 or h_img % rws != 0:
            raise ValueError(
                f"sheet {w_img}x{h_img} is not evenly divisible by {cols}x{rws} grid"
            )
        cw, ch = w_img // cols, h_img // rws
        cells = []
        for r in range(rws):
            for c in range(cols):
                cells.append(sheet[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw].copy())
        if n_dirs is not None and len(cells) > n_dirs and len(cells) % n_dirs != 0:
            cells = cells[:n_dirs]
        return _group_flat_frames(cells, directions=directions, layout=layout)

    raise ValueError(f"unsupported dircheck input: {src}")


# ---------------------------------------------------------------------------
# Mirror-pair resolution and geometric / palette / normal metrics
# ---------------------------------------------------------------------------

def _norm_token(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _parse_angle_deg(name: str) -> float | None:
    m = _ANGLE_RE.fullmatch(name.strip())
    if not m:
        return None
    val = float(m.group(1)) % 360.0
    return val


def resolve_mirror_pairs(names: list[str], explicit_pairs) -> list[tuple[int, int]]:
    n = len(names)
    if explicit_pairs is not None:
        by_name = {name: i for i, name in enumerate(names)}
        by_lower = {_norm_token(name): i for i, name in enumerate(names)}
        out: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for a, b in explicit_pairs:
            if _is_int(a) and _is_int(b):
                if not (0 <= a < n and 0 <= b < n):
                    raise ValueError(f"mirror_pairs index out of range for {n} directions: [{a}, {b}]")
                ia, ib = a, b
            else:
                ia = by_name.get(a, by_lower.get(_norm_token(str(a))))
                ib = by_name.get(b, by_lower.get(_norm_token(str(b))))
                if ia is None or ib is None:
                    raise ValueError(f"mirror_pairs entry [{a!r}, {b!r}] not found in directions {names}")
            key = (min(ia, ib), max(ia, ib))
            if key not in seen:
                seen.add(key)
                out.append((ia, ib))
        return out

    # 1. Try canonical named horizontal mirror pairs.
    by_token = {_norm_token(name): i for i, name in enumerate(names)}
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for left_tok, right_tok in _MIRROR_NAME_PAIRS:
        if left_tok in by_token and right_tok in by_token:
            ia, ib = by_token[left_tok], by_token[right_tok]
            if ia != ib and ia not in used and ib not in used:
                pairs.append((ia, ib))
                used.update((ia, ib))
    if pairs:
        return pairs

    # 2. Try angle-named directions (e.g. 0, 45, 90, ..., 315).
    angles = [_parse_angle_deg(name) for name in names]
    if all(a is not None for a in angles):
        for i, ang in enumerate(angles):
            assert ang is not None
            if i in used or ang <= 0.0 or ang >= 180.0:
                continue
            target = (360.0 - ang) % 360.0
            for j, other in enumerate(angles):
                assert other is not None
                if j != i and j not in used and abs(other - target) < 1e-3:
                    pairs.append((i, j))
                    used.update((i, j))
                    break
        if pairs:
            return pairs

    # 3. Default cyclic turntable pairing for even N >= 4 (index i mirrors N - i).
    if n >= 4 and n % 2 == 0:
        return [(i, n - i) for i in range(1, n // 2)]
    return []


def _silhouette_stats(rgba, alpha_threshold: int, anchor: str) -> dict:
    import numpy as np

    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    mask = alpha >= alpha_threshold
    fg_count = int(mask.sum())
    if fg_count == 0:
        return {
            "empty": True,
            "mask": mask,
            "size": [int(w), int(h)],
            "foreground_pixels": 0,
            "bbox": None,
            "width": 0.0,
            "height": 0.0,
            "pivot": None,
            "touches_edge": False,
        }

    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw = float(x1 - x0)
    bh = float(y1 - y0)

    if anchor == "bottom-center":
        px = 0.5 * (x0 + x1)
        py = float(y1)
    elif anchor == "bbox-center":
        px = 0.5 * (x0 + x1)
        py = 0.5 * (y0 + y1)
    else:  # centroid
        weights = alpha[mask].astype(np.float64)
        total_w = float(weights.sum())
        px = float((xs.astype(np.float64) + 0.5).dot(weights) / total_w)
        py = float((ys.astype(np.float64) + 0.5).dot(weights) / total_w)

    touches_edge = (x0 == 0 or y0 == 0 or x1 == w or y1 == h)
    return {
        "empty": False,
        "mask": mask,
        "size": [int(w), int(h)],
        "foreground_pixels": fg_count,
        "bbox": [x0, y0, x1, y1],
        "width": bw,
        "height": bh,
        "pivot": (px, py),
        "touches_edge": bool(touches_edge),
    }


def _flip_mask_about_x(mask, axis_x: float):
    """Horizontally reflect a 2D boolean mask around pixel coordinate axis_x."""
    import numpy as np

    h, w = mask.shape
    flipped = np.fliplr(mask)
    # Standard fliplr reflects x -> (w - 1) - x, i.e., axis = w / 2.0 (pixel centers).
    shift = int(round(2.0 * axis_x - w))
    if shift == 0:
        return flipped
    out = np.zeros_like(flipped)
    if shift > 0:
        if shift < w:
            out[:, shift:] = flipped[:, : w - shift]
    else:
        s = -shift
        if s < w:
            out[:, : w - s] = flipped[:, s:]
    return out


def _shift_mask(mask, dx: int, dy: int):
    import numpy as np

    h, w = mask.shape
    if dx == 0 and dy == 0:
        return mask
    out = np.zeros_like(mask)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return out


def _mask_iou(a, b) -> float:
    import numpy as np

    if a.shape != b.shape:
        h = max(a.shape[0], b.shape[0])
        w = max(a.shape[1], b.shape[1])
        pa = np.zeros((h, w), dtype=bool)
        pb = np.zeros((h, w), dtype=bool)
        pa[: a.shape[0], : a.shape[1]] = a
        pb[: b.shape[0], : b.shape[1]] = b
        a, b = pa, pb
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    inter = int(np.logical_and(a, b).sum())
    return float(inter / union)


def _check_normal_frames(
    color_frames: list,
    normal_frames: list,
    *,
    alpha_threshold: int,
    normal_unit_tol: float,
    max_bad_normal_ratio: float,
) -> dict:
    import numpy as np

    count_match = len(normal_frames) == len(color_frames)
    n_check = min(len(normal_frames), len(color_frames))
    size_mismatches = 0
    total_fg = 0
    bad_unit_count = 0
    nonpos_nz_count = 0
    length_sum = 0.0
    unit_err_sum = 0.0
    min_nz = 1.0
    max_unit_err = 0.0
    alpha_ious: list[float] = []

    for i in range(n_check):
        c_arr = color_frames[i]
        n_arr = normal_frames[i]
        if n_arr.shape[:2] != c_arr.shape[:2]:
            size_mismatches += 1
            continue
        c_mask = c_arr[:, :, 3] >= alpha_threshold
        if n_arr.shape[2] == 4:
            n_mask = n_arr[:, :, 3] >= alpha_threshold
            alpha_ious.append(_mask_iou(c_mask, n_mask))
            fg = c_mask if int(c_mask.sum()) > 0 else n_mask
        else:
            fg = c_mask
        fg_count = int(fg.sum())
        if fg_count == 0:
            continue
        rgb = n_arr[:, :, :3][fg].astype(np.float64)
        vec = rgb / 127.5 - 1.0
        lengths = np.linalg.norm(vec, axis=1)
        unit_err = np.abs(lengths - 1.0)
        nz = vec[:, 2]

        total_fg += fg_count
        bad_unit_count += int((unit_err > normal_unit_tol).sum())
        nonpos_nz_count += int((nz <= 0.0).sum())
        length_sum += float(lengths.sum())
        unit_err_sum += float(unit_err.sum())
        min_nz = min(min_nz, float(nz.min()))
        max_unit_err = max(max_unit_err, float(unit_err.max()))

    if total_fg > 0:
        bad_unit_ratio = bad_unit_count / total_fg
        nonpos_nz_ratio = nonpos_nz_count / total_fg
        mean_length = length_sum / total_fg
        mean_unit_err = unit_err_sum / total_fg
    else:
        bad_unit_ratio = 0.0
        nonpos_nz_ratio = 0.0
        mean_length = 0.0
        mean_unit_err = 0.0
        min_nz = 0.0

    unit_ok = (bad_unit_ratio <= max_bad_normal_ratio) and (total_fg > 0)
    nz_ok = (nonpos_nz_ratio <= max_bad_normal_ratio) and (total_fg > 0)
    return {
        "frame_count": len(normal_frames),
        "count_match": count_match,
        "size_mismatches": size_mismatches,
        "foreground_pixels": total_fg,
        "mean_length": round(mean_length, 4),
        "mean_unit_error": round(mean_unit_err, 4),
        "max_unit_error": round(max_unit_err, 4),
        "bad_unit_ratio": round(bad_unit_ratio, 6),
        "min_nz": round(min_nz, 4),
        "nonpositive_nz_ratio": round(nonpos_nz_ratio, 6),
        "alpha_mask_iou": round(float(sum(alpha_ious) / len(alpha_ious)), 4) if alpha_ious else None,
        "unit_ok": bool(unit_ok),
        "nz_ok": bool(nz_ok),
    }


# ---------------------------------------------------------------------------
# Optional DINOv3 ViT-L/16 identity similarity (read-only weights, pure PyTorch)
# ---------------------------------------------------------------------------

# Identity and tuning reserved up to 746 MiB for 16 images at 224px on the
# tested devices. Allow another 654 MiB for CUDA context and headroom.
DINOV3_GPU_BUDGET_MIB = 746 + 654


def find_dinov3_weights(root: Path | None = None) -> Path | None:
    """Read only from the requested runtime or its shared model store."""
    from paths import runtime_path

    relatives = (
        Path("comfyui/models/clip_vision/dino_v3_vit_l.safetensors"),
        Path("models/clip_vision/dino_v3_vit_l.safetensors"),
    )
    if root is None:
        for relative in relatives:
            path = runtime_path(relative)
            if path.is_file():
                return path
        return None
    root = Path(root).resolve()
    for relative in relatives:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("DINOv3 weights must be within the selected root")
        if path.is_file():
            return path
    return None


def embedding_view(rgba):
    """What the embedding model sees of a picture: centred on a mid-gray square of 224 pixels, as opaque RGBA.

    A view of a view is the same view, so callers can shrink large crops before they load the model."""
    import numpy as np
    from PIL import Image
    from checks.colour import by_rows

    def on_gray(band):
        a_f = band[:, :, 3:4].astype(np.float32) / 255.0
        return np.rint(band[:, :, :3].astype(np.float32) * a_f + 128.0 * (1.0 - a_f)).clip(0, 255).astype(np.uint8)

    pil_im = Image.fromarray(by_rows(on_gray, rgba))
    w, h = pil_im.size
    if w != h:
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (128, 128, 128))
        canvas.paste(pil_im, ((side - w) // 2, (side - h) // 2))
        pil_im = canvas
    return np.asarray(pil_im.resize((224, 224), Image.Resampling.BICUBIC).convert("RGBA"))


def _compute_dinov3_embeddings(images_rgba: list, weights_path: Path, device_pref: str = "auto"):
    """Extract L2-normalized CLS embeddings from DINOv3 ViT-L/16 safetensors."""
    import contextlib
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file

    def _rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _apply_rope(q, k, cos, sin):
        num_patches = sin.shape[-2]
        prefix = q.shape[-2] - num_patches
        qp, qx = q.split((prefix, num_patches), dim=-2)
        kp, kx = k.split((prefix, num_patches), dim=-2)
        qx = (qx * cos) + (_rotate_half(qx) * sin)
        kx = (kx * cos) + (_rotate_half(kx) * sin)
        return torch.cat((qp, qx), dim=-2), torch.cat((kp, kx), dim=-2)

    class _LayerScale(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.lambda1 = nn.Parameter(torch.empty(dim))

        def forward(self, x):
            return x * self.lambda1

    class _Attention(nn.Module):
        def __init__(self, dim: int, heads: int):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.q_proj = nn.Linear(dim, dim, bias=True)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=True)
            self.o_proj = nn.Linear(dim, dim, bias=True)

        def forward(self, x, cos, sin):
            b, n, _ = x.shape
            q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2).reshape(b, n, -1)
            return self.o_proj(out)

    class _MLP(nn.Module):
        def __init__(self, dim: int, inter: int):
            super().__init__()
            self.up_proj = nn.Linear(dim, inter, bias=True)
            self.down_proj = nn.Linear(inter, dim, bias=True)

        def forward(self, x):
            return self.down_proj(F.gelu(self.up_proj(x)))

    class _Block(nn.Module):
        def __init__(self, dim: int, heads: int, inter: int, eps: float):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=eps)
            self.attention = _Attention(dim, heads)
            self.layer_scale1 = _LayerScale(dim)
            self.norm2 = nn.LayerNorm(dim, eps=eps)
            self.mlp = _MLP(dim, inter)
            self.layer_scale2 = _LayerScale(dim)

        def forward(self, x, cos, sin):
            x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
            x = x + self.layer_scale2(self.mlp(self.norm2(x)))
            return x

    class _Embeddings(nn.Module):
        def __init__(self, dim: int, registers: int, patch: int):
            super().__init__()
            self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
            self.mask_token = nn.Parameter(torch.empty(1, 1, dim))
            self.register_tokens = nn.Parameter(torch.empty(1, registers, dim))
            self.patch_embeddings = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

        def forward(self, pixels):
            b = pixels.shape[0]
            patches = self.patch_embeddings(pixels).flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(b, -1, -1)
            reg = self.register_tokens.expand(b, -1, -1)
            return torch.cat((cls, reg, patches), dim=1)

    class _DINOv3ViTL(nn.Module):
        def __init__(self):
            super().__init__()
            dim, heads, inter, layers, registers, patch, eps = 1024, 16, 4096, 24, 4, 16, 1e-5
            self.patch_size = patch
            self.head_dim = dim // heads
            self.embeddings = _Embeddings(dim, registers, patch)
            self.layer = nn.ModuleList([_Block(dim, heads, inter, eps) for _ in range(layers)])
            self.norm = nn.LayerNorm(dim, eps=eps)
            inv_freq = 1.0 / (100.0 ** torch.arange(0, 1, 4 / self.head_dim, dtype=torch.float32, device="cpu"))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        def _rope(self, h: int, w: int, device, dtype):
            ph, pw = h // self.patch_size, w // self.patch_size
            ch = (torch.arange(0.5, ph, dtype=torch.float32, device=device) / ph) * 2.0 - 1.0
            cw = (torch.arange(0.5, pw, dtype=torch.float32, device=device) / pw) * 2.0 - 1.0
            coords = torch.stack(torch.meshgrid(ch, cw, indexing="ij"), dim=-1).flatten(0, 1)
            angles = (2.0 * math.pi * coords[:, :, None] * self.inv_freq.to(device)[None, None, :])
            angles = angles.flatten(1, 2).tile(2)
            return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)

        def forward(self, pixels):
            x = self.embeddings(pixels)
            cos, sin = self._rope(pixels.shape[-2], pixels.shape[-1], pixels.device, pixels.dtype)
            for block in self.layer:
                x = block(x, cos, sin)
            x = self.norm(x)
            return F.normalize(x[:, 0, :].float(), dim=-1)

    # Preprocess RGBA frames onto neutral mid-gray 224x224 square.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    tensors = []
    for rgba in images_rgba:
        pil_im = Image.fromarray(embedding_view(rgba)[..., :3])
        arr = np.asarray(pil_im, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - mean) / std
        tensors.append(arr)
    batch = torch.from_numpy(np.stack(tensors, axis=0))

    import host_info
    import setup_settings

    raw_cnt = torch.cuda.device_count() if (torch.cuda.is_available() and hasattr(torch.cuda, "device_count")) else (1 if torch.cuda.is_available() else 0)
    cuda_cnt = raw_cnt if isinstance(raw_cnt, int) else (1 if torch.cuda.is_available() else 0)
    dev_str, ordinal = host_info.resolve_runtime_device(
        device_pref,
        cuda_count=cuda_cnt,
        configured=setup_settings.configured_gpu_device(),
    )
    device = torch.device(dev_str)
    if device.type == "cpu":
        torch.set_num_threads(min(8, max(1, torch.get_num_threads())))

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lock_ctx = contextlib.nullcontext()
    if device.type == "cuda":
        from render_lock import render_lock

        lock_ctx = render_lock(vram_mib=DINOV3_GPU_BUDGET_MIB, warm_weights=(weights_path,))

    model = None
    try:
        with lock_ctx:
            if device.type == "cuda":
                free_b, _ = torch.cuda.mem_get_info() if not ordinal else torch.cuda.mem_get_info(ordinal)
                free_mib = int(free_b) // 2**20
                if free_mib < DINOV3_GPU_BUDGET_MIB:
                    raise RuntimeError(
                        f"DINOv3 identity embeddings on {dev_str} require {DINOV3_GPU_BUDGET_MIB} MiB free VRAM "
                        f"({free_mib} MiB free); "
                        "pass device='cpu' (or identity_device='cpu') or free GPU memory."
                    )
            sd = load_file(str(weights_path), device="cpu")
            with torch.device("meta"):   # no memory for weights that are replaced on the next line
                model = _DINOv3ViTL()
            model.load_state_dict(sd, strict=True, assign=True)   # mapped from the file, not copied
            del sd
            try:
                model.eval().to(device=device, dtype=dtype)
                with torch.inference_mode():
                    emb = model(batch.to(device=device, dtype=dtype)).cpu().numpy()
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA out of memory while computing DINOv3 embeddings on {dev_str}; "
                    "pass device='cpu' (or identity_device='cpu') or free GPU memory."
                ) from exc
            return emb, str(device)
    finally:
        if model is not None:
            del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Main inspection logic
# ---------------------------------------------------------------------------

def inspect_directions(
    source: str | Path,
    *,
    normals: str | Path | None = None,
    directions=None,
    layout: str = DEFAULTS["layout"],
    columns: int | None = None,
    rows: int | None = None,
    anchor: str = DEFAULTS["anchor"],
    alpha_threshold: int = DEFAULTS["alpha_threshold"],
    mirror_pairs=None,
    max_height_drift_ratio: float | None = None,
    max_pivot_drift_px: float | None = None,
    min_mirror_iou: float | None = None,
    max_palette_drift: float | None = DEFAULTS["max_palette_drift"],
    normal_unit_tol: float = DEFAULTS["normal_unit_tol"],
    max_bad_normal_ratio: float = DEFAULTS["max_bad_normal_ratio"],
    max_timing_drift_ms: float = DEFAULTS["max_timing_drift_ms"],
    identity_check: bool = DEFAULTS["identity_check"],
    min_identity_similarity: float = DEFAULTS["min_identity_similarity"],
    identity_device: str = DEFAULTS["identity_device"],
    resolve_fn=None,
    weights_path: Path | None = None,
) -> dict:
    """Inspect a directional sprite sheet and return a structured QA report without modifying files."""
    import numpy as np

    cfg = _parse({
        "input": str(source),
        **({"normals": str(normals)} if normals is not None else {}),
        **({"directions": directions} if directions is not None else {}),
        "layout": layout,
        **({"columns": columns} if columns is not None else {}),
        **({"rows": rows} if rows is not None else {}),
        "anchor": anchor,
        "alpha_threshold": alpha_threshold,
        **({"mirror_pairs": mirror_pairs} if mirror_pairs is not None else {}),
        **({"max_height_drift_ratio": max_height_drift_ratio} if max_height_drift_ratio is not None else {}),
        **({"max_pivot_drift_px": max_pivot_drift_px} if max_pivot_drift_px is not None else {}),
        **({"min_mirror_iou": min_mirror_iou} if min_mirror_iou is not None else {}),
        **({"max_palette_drift": max_palette_drift} if max_palette_drift is not None else {}),
        "normal_unit_tol": normal_unit_tol,
        "max_bad_normal_ratio": max_bad_normal_ratio,
        "max_timing_drift_ms": max_timing_drift_ms,
        "identity_check": identity_check,
        "min_identity_similarity": min_identity_similarity,
        "identity_device": identity_device,
    })

    src_path = Path(source)
    entries = load_source(
        src_path,
        directions=cfg["directions"],
        layout=cfg["layout"],
        columns=cfg["columns"],
        rows=cfg["rows"],
        normal=False,
        resolve_fn=resolve_fn,
    )
    if len(entries) < 2:
        raise ValueError(f"dircheck requires at least 2 directions, found {len(entries)}")

    if normals is not None:
        norm_entries = load_source(
            Path(normals),
            directions=cfg["directions"],
            layout=cfg["layout"],
            columns=cfg["columns"],
            rows=cfg["rows"],
            normal=True,
            resolve_fn=resolve_fn,
        )
        _attach_normals(entries, norm_entries)

    names = [e["name"] for e in entries]
    hard_failures: list[dict] = []
    warnings: list[str] = []
    dir_failures: dict[str, list[str]] = {name: [] for name in names}

    described = {code for code, (option, _) in SHAPE_LIMITS.items() if cfg[option] is None}
    limits = {option: value if cfg[option] is None else cfg[option] for option, value in SHAPE_LIMITS.values()}
    notes: list[str] = []

    def add_failure(code: str, direction: str | None, value, threshold, message: str) -> None:
        if code in described:
            notes.append(message)
            return
        hard_failures.append({
            "code": code,
            "direction": direction,
            "value": value,
            "threshold": threshold,
            "message": message,
        })
        if direction is not None and direction in dir_failures and code not in dir_failures[direction]:
            dir_failures[direction].append(code)

    # 1. Per-direction silhouette & palette extraction
    per_dir_stats: list[dict] = []
    per_dir_masks: list[list] = []
    per_dir_pivots: list[list[tuple[float, float] | None]] = []

    for entry in entries:
        name = entry["name"]
        frames = entry["frames"]
        f_stats = [_silhouette_stats(fr, cfg["alpha_threshold"], cfg["anchor"]) for fr in frames]
        per_dir_masks.append([s["mask"] for s in f_stats])
        per_dir_pivots.append([s["pivot"] for s in f_stats])

        non_empty = [s for s in f_stats if not s["empty"]]
        if len(non_empty) < len(f_stats):
            empty_count = len(f_stats) - len(non_empty)
            add_failure(
                "empty_silhouette",
                name,
                empty_count,
                0,
                f"{name}: {empty_count}/{len(f_stats)} frame(s) have empty silhouette at alpha>={cfg['alpha_threshold']}",
            )

        if non_empty:
            heights = [s["height"] for s in non_empty]
            widths = [s["width"] for s in non_empty]
            pxs = [s["pivot"][0] for s in non_empty]
            pys = [s["pivot"][1] for s in non_empty]
            med_h = float(np.median(heights))
            med_w = float(np.median(widths))
            med_px = float(np.median(pxs))
            med_py = float(np.median(pys))
            x0 = min(s["bbox"][0] for s in non_empty)
            y0 = min(s["bbox"][1] for s in non_empty)
            x1 = max(s["bbox"][2] for s in non_empty)
            y1 = max(s["bbox"][3] for s in non_empty)
            bbox = [x0, y0, x1, y1]
            fg_total = sum(s["foreground_pixels"] for s in non_empty)
            touches_edge = any(s["touches_edge"] for s in non_empty)
            if touches_edge:
                warnings.append(f"{name}: silhouette touches canvas edge, inspect for clipping")

            # Collect foreground RGB pixels across frames for Oklab palette summary.
            fg_rgb_chunks = [
                fr[:, :, :3][s["mask"]]
                for fr, s in zip(frames, f_stats)
                if not s["empty"]
            ]
            fg_rgb = np.concatenate(fg_rgb_chunks, axis=0)
            oklab = srgb_to_oklab(fg_rgb)
            oklab_mean = oklab.mean(axis=0)
        else:
            med_h = 0.0
            med_w = 0.0
            med_px = None
            med_py = None
            bbox = None
            fg_total = 0
            touches_edge = False
            oklab_mean = None

        per_dir_stats.append({
            "name": name,
            "index": entry["index"],
            "frame_count": len(frames),
            "size": [int(frames[0].shape[1]), int(frames[0].shape[0])],
            "fps": entry["fps"],
            "durations_ms": entry["durations_ms"],
            "foreground_pixels": fg_total,
            "bbox": bbox,
            "width": med_w,
            "height": med_h,
            "centre": float(np.median([(s["bbox"][0] + s["bbox"][2]) / 2 for s in non_empty])) if non_empty else 0.0,
            "bottom": float(np.median([s["bbox"][3] for s in non_empty])) if non_empty else 0.0,
            "pivot": (med_px, med_py) if med_px is not None else None,
            "touches_edge": touches_edge,
            "oklab_mean": oklab_mean,
            "normals": None,
        })

    # 2. Cross-direction silhouette height and pivot drift
    valid_heights = [s["height"] for s in per_dir_stats if s["height"] > 0]
    valid_pivots = [s["pivot"] for s in per_dir_stats if s["pivot"] is not None]

    median_height = float(np.median(valid_heights)) if valid_heights else 0.0
    min_height = float(min(valid_heights)) if valid_heights else 0.0
    max_height = float(max(valid_heights)) if valid_heights else 0.0
    median_pivot = (
        (float(np.median([p[0] for p in valid_pivots])), float(np.median([p[1] for p in valid_pivots])))
        if valid_pivots
        else (0.0, 0.0)
    )

    max_obs_height_drift = 0.0
    max_obs_pivot_drift = 0.0
    height_failed = False
    pivot_failed = False

    for s in per_dir_stats:
        name = s["name"]
        if median_height > 0 and s["height"] > 0:
            h_drift = abs(s["height"] - median_height) / median_height
        else:
            h_drift = 0.0
        s["height_drift_ratio"] = h_drift
        max_obs_height_drift = max(max_obs_height_drift, h_drift)
        if h_drift > limits["max_height_drift_ratio"]:
            height_failed = True
            add_failure(
                "height_drift",
                name,
                round(h_drift, 4),
                limits["max_height_drift_ratio"],
                f"{name}: silhouette height {s['height']:.1f} px deviates {h_drift * 100:.1f}% from median {median_height:.1f} px (limit {limits['max_height_drift_ratio'] * 100:.1f}%)",
            )

        if s["pivot"] is not None:
            dx = s["pivot"][0] - median_pivot[0]
            dy = s["pivot"][1] - median_pivot[1]
            p_drift = math.hypot(dx, dy)
        else:
            dx = dy = p_drift = 0.0
        s["pivot_dx_px"] = dx
        s["pivot_dy_px"] = dy
        s["pivot_drift_px"] = p_drift
        max_obs_pivot_drift = max(max_obs_pivot_drift, p_drift)
        if p_drift > limits["max_pivot_drift_px"]:
            pivot_failed = True
            add_failure(
                "pivot_drift",
                name,
                round(p_drift, 3),
                limits["max_pivot_drift_px"],
                f"{name}: pivot drift {p_drift:.2f} px exceeds {limits['max_pivot_drift_px']:.2f} px (dx={dx:+.2f}, dy={dy:+.2f})",
            )

    # 3. Mirror-pair IoU for symmetric pairs
    pairs = resolve_mirror_pairs(names, cfg["mirror_pairs"])
    mirror_pair_reports: list[dict] = []
    mirror_failed = False

    for ia, ib in pairs:
        na, nb = names[ia], names[ib]
        masks_a, masks_b = per_dir_masks[ia], per_dir_masks[ib]
        pivs_a, pivs_b = per_dir_pivots[ia], per_dir_pivots[ib]
        n_shared = min(len(masks_a), len(masks_b))
        frame_ious: list[float] = []
        aligned_ious: list[float] = []
        for f_idx in range(n_shared):
            ma, mb = masks_a[f_idx], masks_b[f_idx]
            mb_flip = _flip_mask_about_x(mb, median_pivot[0])
            frame_ious.append(_mask_iou(ma, mb_flip))

            # Shape-only IoU aligning both silhouettes to their own pivots before reflection.
            pa, pb = pivs_a[f_idx], pivs_b[f_idx]
            if pa is not None and pb is not None:
                mb_self = _flip_mask_about_x(mb, pb[0])
                dx_align = int(round(pa[0] - pb[0]))
                dy_align = int(round(pa[1] - pb[1]))
                mb_aligned = _shift_mask(mb_self, dx_align, dy_align)
                aligned_ious.append(_mask_iou(ma, mb_aligned))
            else:
                aligned_ious.append(0.0)
        iou = float(sum(frame_ious) / len(frame_ious)) if frame_ious else 0.0
        aligned_iou = float(sum(aligned_ious) / len(aligned_ious)) if aligned_ious else 0.0
        # Where the figure stands is judged by pivot_drift. Here only its shape counts.
        passed = max(iou, aligned_iou) >= limits["min_mirror_iou"]
        mirror_pair_reports.append({
            "left": na,
            "right": nb,
            "iou": round(iou, 4),
            "pivot_aligned_iou": round(aligned_iou, 4),
            "passed": passed,
        })
        if not passed:
            mirror_failed = True
            pair_label = f"{na}<->{nb}"
            add_failure(
                "mirror_iou",
                na,
                round(max(iou, aligned_iou), 4),
                limits["min_mirror_iou"],
                f"mirror pair {pair_label}: horizontal-flip IoU {max(iou, aligned_iou):.4f} below {limits['min_mirror_iou']:.4f}",
            )
            if "mirror_iou" not in described and "mirror_iou" not in dir_failures[nb]:
                dir_failures[nb].append("mirror_iou")

    # What holds for every shape: opposite views agree, no view stands alone, no picture is used twice.
    import dir_agree
    agree = dir_agree.problems(names, [{"width": s["width"], "height": s["height"],
                                        "x": s["centre"], "bottom": s["bottom"]} for s in per_dir_stats],
                               [entry["frames"][0] for entry in entries])
    for code, members, value, limit, message in agree:
        add_failure(code, names[members[0]], round(value, 4), limit, message)
        for other in members[1:]:
            if code not in dir_failures[names[other]]:
                dir_failures[names[other]].append(code)

    # 4. Oklab palette drift
    valid_oklab = [s["oklab_mean"] for s in per_dir_stats if s["oklab_mean"] is not None]
    ref_oklab = np.median(np.stack(valid_oklab, axis=0), axis=0) if valid_oklab else np.zeros(3)
    palette_deltas: list[float] = []
    palette_failed = False

    for s in per_dir_stats:
        name = s["name"]
        if s["oklab_mean"] is not None:
            diff = s["oklab_mean"] - ref_oklab
            delta_e = float(np.linalg.norm(diff))
            delta_l = float(abs(diff[0]))
            delta_chroma = float(math.hypot(float(diff[1]), float(diff[2])))
        else:
            delta_e = delta_l = delta_chroma = 0.0
        s["palette_drift"] = delta_e
        s["palette_delta_l"] = delta_l
        s["palette_delta_chroma"] = delta_chroma
        palette_deltas.append(delta_e)
        if cfg["max_palette_drift"] is not None and delta_e > cfg["max_palette_drift"]:
            palette_failed = True
            add_failure(
                "palette_drift",
                name,
                round(delta_e, 4),
                cfg["max_palette_drift"],
                f"{name}: Oklab palette drift {delta_e:.4f} exceeds {cfg['max_palette_drift']:.4f} (dL={delta_l:.4f}, dChroma={delta_chroma:.4f})",
            )

    # 5. Normal-map sanity (when normals exist)
    any_normals = any(e["normals"] is not None for e in entries)
    normals_failed = False
    normal_max_bad_unit = 0.0
    normal_max_nonpos_nz = 0.0
    normal_min_nz = 1.0

    if any_normals:
        for entry, s in zip(entries, per_dir_stats):
            name = entry["name"]
            if entry["normals"] is None:
                normals_failed = True
                add_failure(
                    "normal_count_mismatch",
                    name,
                    0,
                    len(entry["frames"]),
                    f"{name}: missing normal maps while other directions provide normals",
                )
                continue
            n_rep = _check_normal_frames(
                entry["frames"],
                entry["normals"],
                alpha_threshold=cfg["alpha_threshold"],
                normal_unit_tol=cfg["normal_unit_tol"],
                max_bad_normal_ratio=cfg["max_bad_normal_ratio"],
            )
            s["normals"] = n_rep
            normal_max_bad_unit = max(normal_max_bad_unit, n_rep["bad_unit_ratio"])
            normal_max_nonpos_nz = max(normal_max_nonpos_nz, n_rep["nonpositive_nz_ratio"])
            normal_min_nz = min(normal_min_nz, n_rep["min_nz"])

            if not n_rep["count_match"]:
                normals_failed = True
                add_failure(
                    "normal_count_mismatch",
                    name,
                    n_rep["frame_count"],
                    len(entry["frames"]),
                    f"{name}: normal frame count {n_rep['frame_count']} != color frame count {len(entry['frames'])}",
                )
            if n_rep["size_mismatches"] > 0:
                normals_failed = True
                add_failure(
                    "normal_size_mismatch",
                    name,
                    n_rep["size_mismatches"],
                    0,
                    f"{name}: {n_rep['size_mismatches']} normal frame(s) do not match color dimensions",
                )
            if not n_rep["unit_ok"]:
                normals_failed = True
                add_failure(
                    "normal_unit_length",
                    name,
                    n_rep["bad_unit_ratio"],
                    cfg["max_bad_normal_ratio"],
                    f"{name}: {n_rep['bad_unit_ratio'] * 100:.2f}% normal pixels violate unit length (tol={cfg['normal_unit_tol']}, limit={cfg['max_bad_normal_ratio'] * 100:.2f}%)",
                )
            if not n_rep["nz_ok"]:
                normals_failed = True
                add_failure(
                    "normal_nz_positive",
                    name,
                    n_rep["nonpositive_nz_ratio"],
                    cfg["max_bad_normal_ratio"],
                    f"{name}: {n_rep['nonpositive_nz_ratio'] * 100:.2f}% normal pixels have nz<=0 (min_nz={n_rep['min_nz']}, limit={cfg['max_bad_normal_ratio'] * 100:.2f}%)",
                )

    # 6. Frame-count and timing consistency across directions
    frame_counts = [s["frame_count"] for s in per_dir_stats]
    # Mode frame count (tie-broken by first occurrence)
    expected_frame_count = max(dict.fromkeys(frame_counts), key=frame_counts.count)
    frame_counts_match = all(c == expected_frame_count for c in frame_counts)
    timing_failed = False

    if not frame_counts_match:
        timing_failed = True
        for s in per_dir_stats:
            if s["frame_count"] != expected_frame_count:
                add_failure(
                    "frame_count_mismatch",
                    s["name"],
                    s["frame_count"],
                    expected_frame_count,
                    f"{s['name']}: frame count {s['frame_count']} differs from expected {expected_frame_count}",
                )

    # Build per-direction effective durations_ms when durations_ms or fps exist.
    effective_durations: list[list[float] | None] = []
    for s in per_dir_stats:
        durs = s["durations_ms"]
        if durs is not None:
            if len(durs) != s["frame_count"]:
                timing_failed = True
                add_failure(
                    "timing_mismatch",
                    s["name"],
                    len(durs),
                    s["frame_count"],
                    f"{s['name']}: durations_ms length {len(durs)} != frame count {s['frame_count']}",
                )
                effective_durations.append(None)
            else:
                effective_durations.append(durs)
        elif s["fps"] is not None and s["fps"] > 0:
            step_ms = 1000.0 / s["fps"]
            effective_durations.append([step_ms] * s["frame_count"])
        else:
            effective_durations.append(None)

    has_timing = any(d is not None for d in effective_durations)
    max_obs_timing_drift = 0.0
    ref_durations: list[float] | None = None
    ref_fps: float | None = None

    if has_timing:
        valid_fps = [s["fps"] for s in per_dir_stats if s["fps"] is not None]
        if valid_fps:
            ref_fps = float(np.median(valid_fps))
        matching_durs = [
            d for d in effective_durations if d is not None and len(d) == expected_frame_count
        ]
        if matching_durs:
            ref_durations = [
                float(np.median([d[k] for d in matching_durs])) for k in range(expected_frame_count)
            ]
            ref_total = sum(ref_durations)
            for s, durs in zip(per_dir_stats, effective_durations):
                if durs is None:
                    timing_failed = True
                    add_failure(
                        "timing_mismatch",
                        s["name"],
                        None,
                        cfg["max_timing_drift_ms"],
                        f"{s['name']}: missing timing metadata while other directions specify timing",
                    )
                    continue
                if len(durs) != len(ref_durations):
                    continue
                per_frame_diff = max(abs(a - b) for a, b in zip(durs, ref_durations))
                total_diff = abs(sum(durs) - ref_total)
                drift = max(per_frame_diff, total_diff)
                max_obs_timing_drift = max(max_obs_timing_drift, drift)
                if drift > cfg["max_timing_drift_ms"]:
                    timing_failed = True
                    add_failure(
                        "timing_mismatch",
                        s["name"],
                        round(drift, 3),
                        cfg["max_timing_drift_ms"],
                        f"{s['name']}: timing drift {drift:.2f} ms exceeds {cfg['max_timing_drift_ms']:.2f} ms",
                    )

    # 7. Optional DINOv3 identity similarity across views
    identity_report: dict = {"checked": False, "model": None}
    identity_failed = False

    if cfg["identity_check"]:
        model_path = Path(weights_path) if weights_path is not None else find_dinov3_weights()
        if model_path is None or not model_path.is_file():
            raise FileNotFoundError(
                "identity_check=true requires comfyui/models/clip_vision/dino_v3_vit_l.safetensors "
                "or models/clip_vision/dino_v3_vit_l.safetensors in the shared model store"
            )
        rep_frames = [entry["frames"][len(entry["frames"]) // 2] for entry in entries]
        embeddings, device_used = _compute_dinov3_embeddings(
            rep_frames, model_path, device_pref=cfg["identity_device"]
        )
        sim_matrix = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
        n_dirs = len(entries)
        off_diag_mask = ~np.eye(n_dirs, dtype=bool)
        off_diag = sim_matrix[off_diag_mask]
        adj_sims = [float(sim_matrix[i, (i + 1) % n_dirs]) for i in range(n_dirs)]

        for i, s in enumerate(per_dir_stats):
            others = [float(sim_matrix[i, j]) for j in range(n_dirs) if j != i]
            mean_sim = float(sum(others) / len(others))
            min_sim = float(min(others))
            s["identity_mean_similarity"] = round(mean_sim, 4)
            s["identity_min_similarity"] = round(min_sim, 4)
            if mean_sim < cfg["min_identity_similarity"]:
                identity_failed = True
                add_failure(
                    "identity_drift",
                    s["name"],
                    round(mean_sim, 4),
                    cfg["min_identity_similarity"],
                    f"{s['name']}: DINOv3 mean cross-view similarity {mean_sim:.4f} below {cfg['min_identity_similarity']:.4f}",
                )

        identity_report = {
            "checked": True,
            "model": model_path.name,
            "device": device_used,
            "mean_pairwise_similarity": round(float(off_diag.mean()), 4),
            "min_pairwise_similarity": round(float(off_diag.min()), 4),
            "adjacent_mean_similarity": round(float(sum(adj_sims) / len(adj_sims)), 4),
            "similarity_matrix": [
                [round(float(v), 4) for v in row] for row in sim_matrix.tolist()
            ],
        }
    else:
        for s in per_dir_stats:
            s["identity_mean_similarity"] = None
            s["identity_min_similarity"] = None

    # Summarize check categories
    passed_checks: list[str] = []
    failed_checks: list[str] = []
    skipped_checks: list[str] = []

    def _record_check(label: str, *, ran: bool, failed: bool) -> None:
        if not ran:
            skipped_checks.append(label)
        elif failed:
            failed_checks.append(label)
        else:
            passed_checks.append(label)

    _record_check("silhouette_height", ran="height_drift" not in described, failed=height_failed)
    _record_check("pivot_drift", ran="pivot_drift" not in described, failed=pivot_failed)
    _record_check("views_agree", ran=len(entries) > 2, failed=bool(agree))
    _record_check("mirror_iou", ran=bool(pairs) and "mirror_iou" not in described, failed=mirror_failed)
    _record_check("palette_drift", ran=cfg["max_palette_drift"] is not None, failed=palette_failed)
    _record_check("normals", ran=any_normals, failed=normals_failed)
    _record_check("timing", ran=True, failed=timing_failed)
    _record_check("identity", ran=cfg["identity_check"], failed=identity_failed)

    directions_report = {}
    for s, durs in zip(per_dir_stats, effective_durations):
        directions_report[s["name"]] = {
            "index": s["index"],
            "frame_count": s["frame_count"],
            "size": s["size"],
            "fps": round(s["fps"], 4) if s["fps"] is not None else None,
            "durations_ms": [round(v, 3) for v in durs] if durs is not None else None,
            "total_duration_ms": round(sum(durs), 3) if durs is not None else None,
            "foreground_pixels": s["foreground_pixels"],
            "bbox": s["bbox"],
            "silhouette_width_px": round(s["width"], 2),
            "silhouette_height_px": round(s["height"], 2),
            "height_drift_ratio": round(s["height_drift_ratio"], 4),
            "pivot_px": [round(s["pivot"][0], 2), round(s["pivot"][1], 2)] if s["pivot"] is not None else None,
            "pivot_dx_px": round(s["pivot_dx_px"], 2),
            "pivot_dy_px": round(s["pivot_dy_px"], 2),
            "pivot_drift_px": round(s["pivot_drift_px"], 2),
            "touches_edge": s["touches_edge"],
            "oklab_mean": [round(float(v), 4) for v in s["oklab_mean"].tolist()] if s["oklab_mean"] is not None else None,
            "palette_drift": round(s["palette_drift"], 4),
            "palette_delta_l": round(s["palette_delta_l"], 4),
            "palette_delta_chroma": round(s["palette_delta_chroma"], 4),
            "normals": s["normals"],
            "identity_mean_similarity": s["identity_mean_similarity"],
            "identity_min_similarity": s["identity_min_similarity"],
            "failures": dir_failures[s["name"]],
        }

    normals_summary = (
        {
            "present": True,
            "checked": True,
            "max_bad_unit_ratio": round(normal_max_bad_unit, 6),
            "max_nonpositive_nz_ratio": round(normal_max_nonpos_nz, 6),
            "min_nz": round(normal_min_nz, 4),
        }
        if any_normals
        else {"present": False, "checked": False}
    )

    mirror_summary = (
        {
            "checked": True,
            "pair_count": len(mirror_pair_reports),
            "min_iou": round(min(p["iou"] for p in mirror_pair_reports), 4),
            "mean_iou": round(
                sum(p["iou"] for p in mirror_pair_reports) / len(mirror_pair_reports), 4
            ),
            "pairs": mirror_pair_reports,
        }
        if mirror_pair_reports
        else {"checked": False, "pair_count": 0, "pairs": []}
    )

    return {
        "ok": len(hard_failures) == 0,
        "kind": "dircheck",
        "source": str(src_path),
        "direction_count": len(entries),
        "direction_names": names,
        "anchor": cfg["anchor"],
        "thresholds": {
            "alpha_threshold": cfg["alpha_threshold"],
            "max_height_drift_ratio": cfg["max_height_drift_ratio"],
            "max_pivot_drift_px": cfg["max_pivot_drift_px"],
            "min_mirror_iou": cfg["min_mirror_iou"],
            "max_palette_drift": cfg["max_palette_drift"],
            "normal_unit_tol": cfg["normal_unit_tol"],
            "max_bad_normal_ratio": cfg["max_bad_normal_ratio"],
            "max_timing_drift_ms": cfg["max_timing_drift_ms"],
            "identity_check": cfg["identity_check"],
            "min_identity_similarity": cfg["min_identity_similarity"],
        },
        "summary": {
            "passed_checks": passed_checks,
            "failed_checks": failed_checks,
            "skipped_checks": skipped_checks,
            "hard_failure_count": len(hard_failures),
            "warning_count": len(warnings),
        },
        "hard_failures": hard_failures,
        "warnings": warnings,
        "notes": notes,
        "metrics": {
            "silhouette": {
                "median_height_px": round(median_height, 2),
                "min_height_px": round(min_height, 2),
                "max_height_px": round(max_height, 2),
                "max_height_drift_ratio": round(max_obs_height_drift, 4),
                "median_pivot_px": [round(median_pivot[0], 2), round(median_pivot[1], 2)],
                "max_pivot_drift_px": round(max_obs_pivot_drift, 2),
            },
            "mirror": mirror_summary,
            "palette": {
                "space": "oklab",
                "reference_oklab": [round(float(v), 4) for v in ref_oklab.tolist()],
                "max_delta_e": round(max(palette_deltas), 4) if palette_deltas else 0.0,
                "mean_delta_e": round(sum(palette_deltas) / len(palette_deltas), 4) if palette_deltas else 0.0,
            },
            "normals": normals_summary,
            "timing": {
                "consistent": not timing_failed,
                "expected_frame_count": expected_frame_count,
                "frame_counts_match": frame_counts_match,
                "has_timing": has_timing,
                "reference_fps": round(ref_fps, 4) if ref_fps is not None else None,
                "reference_durations_ms": [round(v, 3) for v in ref_durations] if ref_durations is not None else None,
                "max_timing_drift_ms": round(max_obs_timing_drift, 3),
            },
            "identity": identity_report,
        },
        "directions": directions_report,
    }


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


REFERENCE_ONLY = ("fix_passes", "checks", "tolerances", "accept", "removal", "masks", "mask_threshold", "mask_min_threshold")


def warnings(dest: Path) -> list[str]:
    """The verdict in words, so that a caller hears it without opening the report."""
    report = json.loads((Path(dest) / "dircheck.json").read_text(encoding="utf-8"))
    said = [f["message"] for f in report.get("hard_failures", []) if "message" in f]
    more = f" and {len(said) - 4} more in dircheck.json" if len(said) > 4 else ""
    return [f"The directions do not match: {'; '.join(said[:4])}{more}."] if said else []


def is_inventory(path: Path) -> bool:
    """True for an element inventory JSON (views plus elements)."""
    if not path.is_file() or path.suffix.lower() != ".json":
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(doc, dict) and isinstance(doc.get("elements"), list) and isinstance(doc.get("views"), list)


def _reference(job: dict, cfg: dict, dest: Path, resolve) -> Path:
    """Element-level reference set checks and fix passes (see refcheck.py)."""
    import refcheck
    from qacheck import rank_takes

    rs = refcheck.load_inventory(
        Path(resolve(job["input"])),
        resolve=resolve,
        removal=cfg["removal"],
        masks=cfg["masks"],
        mask_threshold=0.5 if cfg["mask_threshold"] is None else cfg["mask_threshold"],
        mask_min_threshold=0.15 if cfg["mask_min_threshold"] is None else cfg["mask_min_threshold"],
        mask_out=dest / "generated_masks",
        device=cfg["identity_device"],
    )
    result = refcheck.run(rs, dest / "refcheck", tol=cfg["tolerances"], passes=cfg["fix_passes"],
                          checks=tuple(cfg["checks"] or refcheck.CHECKS), accept=cfg["accept"] or ())
    final = json.loads((Path(result["final"]) / "report.json").read_text())
    bad = refcheck.failing(final["findings"])
    checks = {"hard_failure_count": {"max": 0, "hard": True}}
    key = job.get("id", "reference")
    ranked = rank_takes({key: {"input": job["input"], "metrics": {"hard_failure_count": len(bad)}}}, checks)
    report = {
        "ok": result["ok"], "media": "reference", "input": job["input"],
        "masks_backend": getattr(rs, "masks_backend", "inventory"),
        "views": final["views"], "elements": final["elements"], "summary": final["summary"],
        "passes": [{k: p[k] for k in ("pass", "ok", "failing", "summary", "actions", "sheet")} for p in result["passes"]],
        "final": str(Path(result["final"]).relative_to(dest)),
        "failing": result["passes"][-1]["cells"], "repairs": result["passes"][-1].get("repairs", []),
        "hard_failures": [{"check": f["check"], "view": f["view"], "element": f["element"], "metric": f["metric"],
                           "value": f["value"], "limit": f["limit"],
                           "message": f"{f['check']} {f['view']} {f['element'] or 'figure'} {f['metric']}={f['value']} (limit {f['limit']})"}
                          for f in bad],
        "options": final["tolerances"], "checks": checks, "takes": ranked["takes"], "ranking": ranked["ranking"],
    }
    out = dest / "dircheck.json"
    _write_json(out, report)
    if cfg["strict"] and not report["ok"]:
        raise ValueError(f"dircheck failed: {len(bad)} failing measures; see {out}")
    return out


def dircheck(job: dict, dest: Path, resolve, render) -> Path:
    """Artpipe step entrypoint: read-only cross-direction QA writing dircheck.json."""
    del render  # Local QA; never submits ComfyUI renders or mutates inputs.
    cfg = _parse(job)
    if not job.get("input"):
        raise ValueError("dircheck requires 'input'")
    if is_inventory(Path(resolve(job["input"]))):
        return _reference(job, cfg, Path(dest), resolve)
    if any(job.get(k) not in (None, DEFAULTS.get(k)) for k in REFERENCE_ONLY):
        raise ValueError(f"{', '.join(REFERENCE_ONLY)} need an element inventory as input")
    source = Path(resolve(job["input"]))
    normals = Path(resolve(cfg["normals"])) if cfg["normals"] is not None else None

    report = inspect_directions(
        source,
        normals=normals,
        directions=cfg["directions"],
        layout=cfg["layout"],
        columns=cfg["columns"],
        rows=cfg["rows"],
        anchor=cfg["anchor"],
        alpha_threshold=cfg["alpha_threshold"],
        mirror_pairs=cfg["mirror_pairs"],
        max_height_drift_ratio=cfg["max_height_drift_ratio"],
        max_pivot_drift_px=cfg["max_pivot_drift_px"],
        min_mirror_iou=cfg["min_mirror_iou"],
        max_palette_drift=cfg["max_palette_drift"],
        normal_unit_tol=cfg["normal_unit_tol"],
        max_bad_normal_ratio=cfg["max_bad_normal_ratio"],
        max_timing_drift_ms=cfg["max_timing_drift_ms"],
        identity_check=cfg["identity_check"],
        min_identity_similarity=cfg["min_identity_similarity"],
        identity_device=cfg["identity_device"],
        resolve_fn=resolve,
    )
    # The directions form a single take. Preserve detailed diagnostics for review,
    # and pass their unrounded verdict through the shared ranking implementation.
    from qacheck import rank_takes
    checks = {"hard_failure_count": {"max": 0, "hard": True}}
    key = job.get("id", "directions")
    row = {"input": job["input"], "metrics": {"hard_failure_count": len(report["hard_failures"])}}
    ranked = rank_takes({key: row}, checks)
    report.update(media="directions", options=report["thresholds"], checks=checks,
                  takes=ranked["takes"], ranking=ranked["ranking"])
    out = Path(dest) / "dircheck.json"
    _write_json(out, report)
    if cfg["strict"] and not report["ok"]:
        summary = "; ".join(f["message"] for f in report["hard_failures"])
        raise ValueError(f"dircheck failed: {summary}")
    return out
