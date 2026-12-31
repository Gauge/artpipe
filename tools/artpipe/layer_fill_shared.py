"""One shared fill for what lies behind a foreground thing across the layer line and whole-picture edits.

Stdlib-only at import time so `./art check` and CLI discovery load zero heavy libraries.

Shared join step:
- Uses `draft_join.join` unchanged (similarity registration,
  smooth tone matching, min-cut border where source and draft differ least, frequency-separated blend, and
  byte-exact restoration where both agree). No second or third copy of the join lives here.
- Includes `check_old_thing_gone` for checking whether a marked target still matches the source.

Main entry point:
- `fill_behind(...)`: runs whole-picture unmasked edit and ~1 MP tight-cut unmasked edit (two seeds each =
  4 candidates), joins every candidate through `draft_join.join`, checks every candidate (thing gone —
  including per-part checks — leftovers, anything new, pattern continuation, visible band in smooth areas,
  and unwanted changes outside the marked place), and returns all candidates with findings plus a proposal
  — or `status="not_done"` with the reason if none pass. Works repeatedly on its own output without
  shifting or softening untouched pixels, and uses the picture's own model/LoRAs when a source recipe is known.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import layer_signs
from mask_distance import precise_distance
DEFAULT_SEEDS = (17, 18)
DEFAULT_EDIT_MODEL = "klein-4b"
REMOVAL_JOIN_REVISION = 1
OLDER_REMOVAL_REJOIN = "The removal join has changed since this run, so the saved draft may look different."
DRAWN = ("ok", "not looked at")     # a result with a picture: chosen by an eye, or the best draft taken without one
SUPPORTED_EDIT_MODELS = (
    "klein-4b",
    "klein",
    "klein-base-4b",
    "klein-4b-bf16-denoiser",
    "klein-9b",
    "klein-9b-fp8-denoiser",
    "flux3-klein",
    "qwenedit",
    "qwenedit-lightning8",
)
KNOWN_RECIPE_MODE = "klein_then_own"  # use the shared fill
OWN_REFINE_DENOISE = 0.35
TIGHT_TARGET_PIXELS = 1_000_000
TIGHT_MARGIN_FRAC = 0.65
TIGHT_MIN_MARGIN_PX = 128
TIGHT_MIN_SPAN_FRAC = 0.55
LOCAL_WORK_MAX_DIM = 1536
MAX_SHIFT_PX = 12.0
OUTSIDE_CHANGE_SHARE = 0.06
OUTSIDE_BLOB_SHARE = 0.012


# -- image loading helpers ---------------------------------------------------------------------------

def _as_rgb_u8(picture):
    """Accept an (H, W, 3|4) numpy array, PIL Image, or file path and return contiguous RGB uint8."""
    import numpy as np
    from PIL import Image, ImageOps

    if isinstance(picture, (str, Path)):
        with Image.open(picture) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    if isinstance(picture, Image.Image):
        return np.asarray(picture.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(picture)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("picture must be an (H, W, 3|4) image")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3])


def _source_alpha(picture):
    """Read alpha without changing the RGB used by the join."""
    import numpy as np
    from PIL import Image, ImageOps

    if isinstance(picture, (str, Path)):
        with Image.open(picture) as im:
            return _source_alpha(ImageOps.exif_transpose(im))
    if isinstance(picture, Image.Image):
        if "A" not in picture.getbands() and "transparency" not in picture.info:
            return None
        alpha = np.asarray(picture.convert("RGBA").getchannel("A"))
    else:
        arr = np.asarray(picture)
        if arr.ndim != 3 or arr.shape[2] < 4:
            return None
        alpha = np.clip(np.rint(arr[..., 3]), 0, 255).astype(np.uint8)
    return alpha if np.any(alpha < 255) else None


def _save_source_alpha(path, alpha):
    """Carry the original opacity into a later rejoin of the saved RGB."""
    from PIL import Image

    if alpha is None:
        path.unlink(missing_ok=True)
    else:
        Image.fromarray(alpha).save(path)


def _as_mask_bool(mask, shape: tuple[int, int]):
    """Accept a bool/float/uint8 array, PIL Image, or path and return bool (H, W) matching `shape`."""
    import numpy as np
    from PIL import Image

    h, w = shape
    if isinstance(mask, (str, Path)):
        with Image.open(mask) as im:
            g = im.convert("L")
            if g.size != (w, h):
                g = g.resize((w, h), Image.Resampling.NEAREST)
            return np.asarray(g, dtype=np.uint8) >= 128
    if isinstance(mask, Image.Image):
        g = mask.convert("L")
        if g.size != (w, h):
            g = g.resize((w, h), Image.Resampling.NEAREST)
        return np.asarray(g, dtype=np.uint8) >= 128
    arr = np.asarray(mask)
    if arr.shape[:2] != (h, w):
        pil = Image.fromarray((arr > 0.5).astype(np.uint8) * 255 if arr.dtype != np.uint8 else arr)
        arr = np.asarray(pil.resize((w, h), Image.Resampling.NEAREST))
    if arr.dtype == bool:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.floating):
        return arr >= 0.5
    return arr >= 128


def _as_mask_alpha(mask, shape: tuple[int, int]):
    """Accept a bool/float/uint8 array, PIL Image, or path and return float32 (H, W) in [0, 1]."""
    import numpy as np
    from PIL import Image

    h, w = shape
    if isinstance(mask, (str, Path)):
        with Image.open(mask) as im:
            g = im.convert("L")
            if g.size != (w, h):
                g = g.resize((w, h), Image.Resampling.BILINEAR)
            return np.asarray(g, dtype=np.float32) / 255.0
    if isinstance(mask, Image.Image):
        g = mask.convert("L")
        if g.size != (w, h):
            g = g.resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(g, dtype=np.float32) / 255.0
    arr = np.asarray(mask)
    if arr.dtype == bool:
        out = arr.astype(np.float32)
    elif np.issubdtype(arr.dtype, np.floating):
        out = np.clip(arr.astype(np.float32), 0.0, 1.0)
    else:
        out = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    if out.shape[:2] != (h, w):
        pil = Image.fromarray(np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8))
        out = np.asarray(pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return out


def _is_box_spec(val) -> bool:
    return (
        isinstance(val, (list, tuple))
        and len(val) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in val)
    )


def _box_to_alpha(box, shape: tuple[int, int]):
    import numpy as np

    h, w = shape
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, y0 = max(0, min(w, x0)), max(0, min(h, y0))
    x1, y1 = max(0, min(w, x1)), max(0, min(h, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {list(box)} is empty on {w}x{h} canvas")
    out = np.zeros((h, w), dtype=np.float32)
    out[y0:y1, x0:x1] = 1.0
    return out


def _norm_label(name: str) -> str:
    return " ".join(str(name).casefold().replace("_", " ").split())


def _clean_prompt_phrases(items) -> list[str]:
    """The names as they go into a prompt, each once."""
    raw = [items] if isinstance(items, str) else list(items or ())
    clean = (" ".join(str(it or "").replace("_", " ").split()).rstrip(" .") for it in raw)
    return list({phrase.casefold(): phrase for phrase in reversed(list(clean)) if phrase}.values())[::-1]


def _merge_boxes(*lists) -> list[dict]:
    """The boxes of all lists, each place once."""
    rows = {}
    for row in (row for rows_ in lists for row in rows_ or () if isinstance(row, dict) and _is_box_spec(row.get("box"))):
        rows.setdefault(tuple(int(v) for v in row["box"]), row)
    return list(rows.values())


def _merge_stay_specs(stays, neighbours):
    """Combine `stays` and `neighbours` caller inputs into one flat list (or None)."""
    items = []
    for raw in (stays, neighbours):
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)) and not _is_box_spec(raw):
            items.extend(raw)
        else:
            items.append(raw)
    return items if items else None


def _label(name, number, taken):
    label = f"{name} #{number}" if number is not None else name
    again = 2
    while label in taken:
        label, again = f"{name} ({again})", again + 1
    return label


def _resolve_region_specs(
    specs,
    shape: tuple[int, int],
    *,
    elements=None,
    resolve_path=None,
    resolve_element=None,
    role: str = "region",
    return_items: bool = False,
    return_boxes: bool = False,
    allow_box_pixels: bool | None = None,
):
    """Resolve mask(s), box(es), named row(s) of `elements`, or `{name, mask|box|element}` dicts.

    A mask says what; a box says where. For `stays`/`neighbours`, a raw box never locks pixels on its
    own (if nothing was found in a box, it locks nothing and adds a note). For `goes_too`, when
    `return_boxes=True`, raw boxes travel separately in `box_items` (never rasterized as filled masks).

    `names` are the caller's words, for the prompt. A spec with `auto` has a name the tool made up, which stays out of them.
    Every item has a label of its own (`tuba #2` where the outline has a number), so two of one name are two.
    """
    import numpy as np
    from PIL import Image

    if allow_box_pixels is None:
        allow_box_pixels = (role not in ("neighbours", "stays")) and not return_boxes

    def _pack(m, a, ns, itms, bxs, nts):
        if return_boxes:
            return (m, a, ns, itms, bxs, nts)
        if return_items:
            return (m, a, ns, itms, nts)
        return (m, a, ns)

    if specs is None:
        return _pack(None, None, [], [], [], [])
    h, w = shape
    if (
        isinstance(specs, (str, Path, Image.Image, dict, np.ndarray))
        or _is_box_spec(specs)
    ):
        items = [specs]
    elif isinstance(specs, (list, tuple)):
        items = list(specs)
    else:
        items = [specs]

    if not items:
        return _pack(None, None, [], [], [], [])

    acc = np.zeros((h, w), dtype=np.float32)
    names: list[str] = []
    resolved_items: list[tuple[str, np.ndarray]] = []
    box_items: list[dict] = []
    notes: list[str] = []

    def _add_name(n):
        clean = " ".join(str(n or "").replace("_", " ").split())
        if clean and clean not in names:
            names.append(clean)
        return clean

    def _record_item(name: str, part_alpha: np.ndarray, number=None):
        if part_alpha is None or float(part_alpha.max()) <= 0.0:
            return
        nonlocal acc
        acc = np.maximum(acc, part_alpha)
        name = name or f"{role}_{len(resolved_items) + 1}"
        resolved_items.append((_label(name, number, {n for n, _ in resolved_items}), part_alpha >= 0.5))

    def _record_box(name: str, raw_box, number=None):
        bx0, by0, bx1, by1 = (int(round(float(v))) for v in raw_box)
        bx0, by0 = max(0, min(w, bx0)), max(0, min(h, by0))
        bx1, by1 = max(0, min(w, bx1)), max(0, min(h, by1))
        if bx1 <= bx0 or by1 <= by0:
            raise ValueError(f"box {list(raw_box)} is empty on {w}x{h} canvas")
        label = _label(name, number, {b["name"] for b in box_items}) if name else ""
        box_items.append({"name": label, "box": [bx0, by0, bx1, by1]})

    def _lookup_element(name_str: str):
        if elements:
            wanted = _norm_label(name_str)
            matched_rows = [
                row for row in elements
                if _norm_label(row.get("name", "")) == wanted
            ]
            if matched_rows:
                part = np.zeros((h, w), dtype=np.float32)
                for row in matched_rows:
                    if row.get("mask") is not None:
                        part = np.maximum(part, _as_mask_alpha(row["mask"], (h, w)))
                    elif row.get("box") is not None:
                        if allow_box_pixels:
                            part = np.maximum(part, _box_to_alpha(row["box"], (h, w)))
                        elif return_boxes and role == "goes_too":
                            _record_box(_add_name(row.get("name") or name_str), row["box"])
                if part.max() > 0:
                    disp = matched_rows[0].get("name") or name_str
                    _add_name(disp)
                    return disp, part
                if return_boxes and role == "goes_too" and box_items:
                    return matched_rows[0].get("name") or name_str, np.zeros((h, w), dtype=np.float32)
                if any(row.get("box") is not None for row in matched_rows):
                    notes.append(f"{role}: layer row {name_str!r} has only a box without an outline; box locks nothing")
                    return name_str, np.zeros((h, w), dtype=np.float32)
                raise ValueError(f"{role}: layer row {name_str!r} has neither mask nor box")
        if resolve_element is not None:
            m = resolve_element(name_str)
            if m is not None:
                _add_name(name_str)
                return name_str, _as_mask_alpha(m, (h, w))
        avail = [str(r.get("name")) for r in (elements or ()) if r.get("name")]
        hint = f" (available: {avail})" if avail else ""
        raise ValueError(f"{role}: could not resolve {name_str!r} as a mask file or layer row{hint}")

    for item in items:
        if item is None:
            continue
        if isinstance(item, dict):
            number = item.get("number")
            disp = "" if item.get("auto") else _add_name(item.get("say") or item.get("name") or item.get("element") or "")
            if item.get("note"):
                notes.append(str(item["note"]))
            if item.get("mask") is not None:
                m_val = item["mask"]
                if isinstance(m_val, str) and resolve_path is not None:
                    m_val = resolve_path(m_val)
                _record_item(disp, _as_mask_alpha(m_val, (h, w)), number)
            elif item.get("not_found"):
                # Pre-resolved box or word search found nothing: keep name for prompt/notes, lock 0 pixels.
                if not item.get("note"):
                    btxt = f" in box {item['box']}" if item.get("box") is not None else ""
                    notes.append(f"nothing found{btxt} for {disp or role}; locks nothing")
            elif item.get("box") is not None:
                if not _is_box_spec(item["box"]):
                    raise ValueError(f"{role}: box must be [x0, y0, x1, y1]")
                if return_boxes and role == "goes_too":
                    _record_box(disp, item["box"], number)
                elif allow_box_pixels:
                    _record_item(disp, _box_to_alpha(item["box"], (h, w)))
                else:
                    notes.append(f"nothing found in box {list(item['box'])} for {disp or role}; box locks nothing")
            elif item.get("element") is not None:
                el_name, el_part = _lookup_element(str(item["element"]))
                _record_item(disp or el_name, el_part)
            else:
                raise ValueError(f"{role}: dict entry must set mask, box, or element")
        elif _is_box_spec(item):
            if return_boxes and role == "goes_too":
                _record_box("", item)
            elif allow_box_pixels:
                _record_item("", _box_to_alpha(item, (h, w)))
            else:
                notes.append(f"nothing found in box {list(item)} for {role}; box locks nothing")
        elif isinstance(item, (Image.Image, np.ndarray)):
            _record_item("", _as_mask_alpha(item, (h, w)))
        elif isinstance(item, Path):
            _record_item(_add_name(item.stem), _as_mask_alpha(item, (h, w)))
        elif isinstance(item, str):
            resolved = None
            if resolve_path is not None:
                try:
                    cand = Path(resolve_path(item))
                    if cand.is_file():
                        resolved = cand
                except Exception:  # noqa: BLE001
                    resolved = None
            if resolved is None and Path(item).is_file():
                resolved = Path(item)
            if resolved is not None:
                _record_item(_add_name(resolved.stem), _as_mask_alpha(resolved, (h, w)))
            else:
                el_name, el_part = _lookup_element(item)
                _record_item(el_name, el_part)
        else:
            _record_item("", _as_mask_alpha(item, (h, w)))

    if acc.max() <= 0.0:
        return _pack(None, None, names, resolved_items, box_items, notes)
    return _pack(acc >= 0.5, acc, names, resolved_items, box_items, notes)


def _local_work_box(
    thing_mask,
    shape: tuple[int, int],
    *,
    max_dim: int = LOCAL_WORK_MAX_DIM,
    include_mask=None,
) -> tuple[int, int, int, int]:
    """Bounded local window around `thing_mask` (and `include_mask`) so 4000x4000 pictures stay inside 8 GB RAM."""
    import numpy as np

    h, w = shape
    if max(h, w) <= max_dim:
        return (0, 0, w, h)
    union = np.asarray(thing_mask, dtype=bool)
    if include_mask is not None:
        inc = np.asarray(include_mask, dtype=bool)
        if inc.shape == (h, w) and inc.any():
            union = union | inc
    ys, xs = np.nonzero(union)
    if len(ys) == 0:
        return (0, 0, min(w, max_dim), min(h, max_dim))
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    pad_x = max(192, int(round(0.85 * bw)))
    pad_y = max(192, int(round(0.85 * bh)))
    nx0, ny0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    nx1, ny1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
    # Clamp window to max_dim (or tight cover of union if union itself exceeds max_dim)
    lim_x = max(max_dim, min(w, bw + 64))
    lim_y = max(max_dim, min(h, bh + 64))
    if nx1 - nx0 > lim_x:
        cx = (x0 + x1) // 2
        nx0 = max(0, min(w - lim_x, cx - lim_x // 2))
        nx1 = min(w, nx0 + lim_x)
    if ny1 - ny0 > lim_y:
        cy = (y0 + y1) // 2
        ny0 = max(0, min(h - lim_y, cy - lim_y // 2))
        ny1 = min(h, ny0 + lim_y)
    return (nx0, ny0, nx1, ny1)


def _materialize_patch(src_rgb, patch_rgb, patch_mask_u8, patch_box: tuple[int, int, int, int]):
    """Build full-size `(image, mask)` from a compact local patch ONLY when a candidate is chosen."""
    import numpy as np

    h, w = src_rgb.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in patch_box)
    if (x0, y0, x1, y1) == (0, 0, w, h) and patch_rgb.shape[:2] == (h, w):
        return patch_rgb.copy(), patch_mask_u8.copy()
    full_im = src_rgb.copy()
    full_im[y0:y1, x0:x1] = patch_rgb
    full_mk = np.zeros((h, w), dtype=np.uint8)
    full_mk[y0:y1, x0:x1] = patch_mask_u8
    return full_im, full_mk


def _check_neighbours_lost(
    src_rgb,
    matched_draft_rgb,
    thing_mask,
    neighbour_items: list[tuple[str, object]] | None,
    *,
    output_rgb=None,
    work_box: tuple[int, int, int, int] | None = None,
    _step_cache: dict | None = None,
) -> tuple[list[str], list[dict]]:
    """Compare aligned/tone-matched draft (and joined output when supplied) against source on each neighbour's outline.

    Returns `(lost_names, per_neighbour_rows)`; `item` in a row is its place in `neighbour_items`. Each row separates `gone_in_draft` from `gone_in_output`
    and sets `kept_from_source=True` when the raw draft erased the neighbour but `stays` kept it intact
    in the joined output (so the sheet never claims somebody 'is gone as well' while showing them unchanged).
    """
    import numpy as np
    from scipy import ndimage
    import layer_fill_check as lfc

    if not neighbour_items:
        return [], []
    src = _as_rgb_u8(src_rgb)
    drf = _as_rgb_u8(matched_draft_rgb)
    out = _as_rgb_u8(output_rgb) if output_rgb is not None else None
    ch, cw = src.shape[:2]
    if drf.shape[:2] != (ch, cw):
        return [], []
    if out is not None and out.shape[:2] != (ch, cw):
        out = None
    th = np.asarray(thing_mask, dtype=bool)
    if work_box is not None and th.shape != (ch, cw):
        x0, y0, x1, y1 = work_box
        th = th[y0:y1, x0:x1]
    if th.shape != (ch, cw):
        return [], []

    pad = max(8, int(round(0.015 * min(ch, cw))))
    cache_box = work_box if work_box is not None else (0, 0, cw, ch)
    src_lab = None
    if _step_cache is not None:
        from checks import colour
        skey = ("src_lab", cache_box)
        src_lab = _step_cache.get(skey)
        if src_lab is None:
            src_lab = colour.srgb_to_lab(src, scale="byte", dtype=np.float32)
            _step_cache[skey] = src_lab
    if _step_cache is not None and ("nb_near", cache_box) in _step_cache:
        near_thing = _step_cache[("nb_near", cache_box)]
    else:
        near_thing = ndimage.binary_dilation(th, iterations=pad)
        if _step_cache is not None:
            _step_cache[("nb_near", cache_box)] = near_thing
    lost: list[str] = []
    rows: list[dict] = []
    drf_lab = None
    for index, (nb_name, nb_m) in enumerate(neighbour_items):
        nb = np.asarray(nb_m, dtype=bool)
        if work_box is not None and nb.shape != (ch, cw):
            x0, y0, x1, y1 = work_box
            nb = nb[y0:y1, x0:x1]
        if nb.shape != (ch, cw):
            continue
        away_key = ("nb_away", cache_box, index)
        if _step_cache is not None and away_key in _step_cache:
            away, n_away, prep_old = _step_cache[away_key]
        else:
            away = nb & ~near_thing
            n_away = int(away.sum())
            prep_old = _prepare_old_thing(src, away, _src_lab=src_lab) if n_away >= 64 else None
            if _step_cache is not None:
                _step_cache[away_key] = (away, n_away, prep_old)
        if n_away < 64:
            continue
        diff_l2 = np.linalg.norm(
            src[away].astype(np.float32) - drf[away].astype(np.float32), axis=-1
        )
        changed_share = float((diff_l2 > 32.0).mean())
        med_d = float(np.median(diff_l2))
        kept_share = float(lfc.kept(drf, src, away))
        if drf_lab is None and _step_cache is not None:
            from checks import colour
            drf_lab = colour.srgb_to_lab(drf, scale="byte", dtype=np.float32)
        old_chk = check_old_thing_gone(src, drf, away, target_label=nb_name, op="remove", _prepared=prep_old, _out_lab=drf_lab)
        is_gone_draft = bool(
            (old_chk.get("gone", False) and changed_share >= 0.50 and med_d >= 28.0 and kept_share <= 0.08)
            or (changed_share >= 0.72 and med_d >= 45.0 and kept_share <= 0.05)
        )
        is_gone_out = is_gone_draft
        if is_gone_draft and out is not None:
            out_diff = np.linalg.norm(
                src[away].astype(np.float32) - out[away].astype(np.float32), axis=-1
            )
            out_changed = float((out_diff > 32.0).mean())
            out_med = float(np.median(out_diff))
            is_gone_out = bool(out_changed >= 0.40 and out_med >= 24.0)
        kept_from_src = bool(is_gone_draft and not is_gone_out)
        rows.append({
            "name": nb_name,
            "item": index,
            "gone": is_gone_draft,
            "gone_in_draft": is_gone_draft,
            "gone_in_output": is_gone_out,
            "kept_from_source": kept_from_src,
            "away_pixels": n_away,
            "changed_share": round(changed_share, 4),
            "median_diff": round(med_d, 2),
            "kept": round(kept_share, 4),
            "remaining_share": round(float(old_chk.get("remaining_share") or 0.0), 4),
        })
        if is_gone_draft:
            lost.append(nb_name)
    return lost, rows


# -- Part A: shared join (style-routed: pixel_art / unchanged `draft_join.join`) ---------------------

def _shift_boxes(boxes, dx: int, dy: int, cw: int, ch: int) -> list[dict]:
    out = []
    for item in (boxes or ()):
        b = item.get("box") if isinstance(item, dict) else item
        if isinstance(b, (list, tuple)) and len(b) == 4:
            x0, y0 = max(0, min(cw, int(b[0]) - dx)), max(0, min(ch, int(b[1]) - dy))
            x1, y1 = max(0, min(cw, int(b[2]) - dx)), max(0, min(ch, int(b[3]) - dy))
            if x1 > x0 and y1 > y0:
                out.append({"name": item.get("name", "") if isinstance(item, dict) else "", "box": [x0, y0, x1, y1]})
    return out


FRINGE = 3      # px on the small picture beside a named mask: registration and antialiasing, not read by itself
_ALSO_GONE_NOTE = "also gone in this draft: P"
_PASTED_BACK_NOTE = "stays pasted back over draft change: B"


class _Compared:
    """Source and draft on one small canvas, in Lab, with the draft's tone brought to the source where `valid`."""

    def __init__(self, source, draft):
        self.before, self.after = _as_rgb_u8(source), _as_rgb_u8(draft)
        self.h, self.w = self.before.shape[:2]
        factor = min(1.0, 960.0 / max(self.h, self.w))
        self.size = (max(1, round(self.w * factor)), max(1, round(self.h * factor)))
        self.scale = (self.w / self.size[0], self.h / self.size[1])
        self.least = max(12, LEAST / (self.scale[0] * self.scale[1]))
        self.before, self.after = self.small(self.before), self.small(self.after)

    def small(self, image):
        import cv2 as cv

        return cv.resize(image, self.size, interpolation=cv.INTER_AREA) if self.size != (self.w, self.h) else image

    def mask(self, mask, share=.5):
        import numpy as np

        return self.small(np.asarray(mask, dtype=np.float32)) >= share

    def tone(self, valid):
        self.after = _match_loss_tone(self.before, self.after, valid)
        return self.lab(self.before), self.lab(self.after)

    @staticmethod
    def lab(image):
        import cv2 as cv
        import numpy as np

        return cv.cvtColor(image.astype(np.float32) / 255, cv.COLOR_RGB2LAB)

    def box(self, x, y, width, height, origin):
        (sx, sy), (x0, y0) = self.scale, origin
        return [x0 + round(x * sx), y0 + round(y * sy), x0 + round((x + width) * sx), y0 + round((y + height) * sy)]

    def outline(self, part, box, origin):
        """`part`, a mask on the small canvas, as the pixels of `box` on the full one."""
        import numpy as np

        rows, columns = (((np.arange(box[k + 1], box[k + 3]) - origin[k + 1] + .5) / self.scale[k + 1]).astype(int) for k in (0, -1))
        return part[np.ix_(rows.clip(0, self.size[1] - 1), columns.clip(0, self.size[0] - 1))]


def pasted_back_stays(
    source,
    draft,
    output,
    stays,
    target,
    *,
    neighbour_items=None,
    lost_items=(),
    taken=None,
    work_box: tuple[int, int, int, int] | None = None,
    origin=(0, 0),
    masks=False,
    held=None,
) -> list[dict]:
    """Find local places inside `stays` where `stays` pasted source back
    over a draft that had cleanly changed that part (such as a touching hand or raised arm).

    `lost_items` are the places in `neighbour_items` that the draft erased. A whole neighbour among them has its own note;
    an arm given as its own stay lies on a kept one at least twice its size and is marked like any other arm.
    """
    import cv2 as cv
    import numpy as np

    if stays is None:
        return []
    h, w = np.shape(source)[:2]
    if np.shape(draft)[:2] != (h, w) or np.shape(output)[:2] != (h, w):
        return []
    nb = _as_mask_alpha(stays, (h, w)) >= 0.5
    tgt = _as_mask_bool(target, (h, w))
    if not nb.any() or not tgt.any():
        return []

    items = {}
    for index, (name, mask) in enumerate(neighbour_items or ()):
        mask = np.asarray(mask, dtype=bool)
        if work_box is not None and mask.shape != (h, w):
            wx0, wy0, wx1, wy1 = work_box
            mask = mask[wy0:wy1, wx0:wx1]
        if mask.shape == (h, w) and mask.any():
            items[index] = (name, mask)
    look = nb.copy()
    for index in set(lost_items) & items.keys():
        mask = items[index][1]
        near = cv.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        if not any((near & other).any() and other.sum() >= 2 * mask.sum()
                   for key, (_, other) in items.items() if key not in lost_items):
            look &= ~mask
    pair = _Compared(source, draft)
    if not look.any() or np.array_equal(pair.before, pair.after):
        return []
    tgt_d = pair.mask(tgt)
    valid = ~(tgt_d | pair.mask(nb))
    if taken is not None:
        valid &= ~pair.mask(_as_mask_bool(taken, (h, w)))
    if not valid.any():
        valid = ~tgt_d
    lab_s, lab_m = pair.tone(valid)
    d_raw = np.linalg.norm(cv.GaussianBlur(lab_s, (0, 0), 1) - cv.GaussianBlur(lab_m, (0, 0), 1), axis=2)
    d_out = np.linalg.norm(lab_s - pair.lab(pair.small(_as_rgb_u8(output))), axis=2)
    floor = max(14.0, 3.0 * (float(np.median(d_raw[valid])) if valid.any() else 3.0))
    pasted = pair.mask(look) & (d_out < 6.0) & (d_raw > floor)
    back = look & (np.abs(_as_rgb_u8(source).astype(np.int16) - _as_rgb_u8(output)).max(axis=2) <= 4)

    size = pair.size
    open_r = 5 if min(size) >= 300 else 3
    pasted = cv.morphologyEx(pasted.astype(np.uint8), cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (open_r, open_r)))
    _, lbl, stats, _ = cv.connectedComponentsWithStats(pasted, connectivity=8)
    pad_px = 6 if max(h, w) >= 400 else 2
    findings: list[dict] = []
    for index in np.argsort(-stats[1:, cv.CC_STAT_AREA], kind="stable") + 1:
        cx, cy, bw, bh, pixels = stats[index].tolist()
        if pixels < pair.least:
            break
        bx0, by0, bx1, by1 = pair.box(cx, cy, bw, bh, (0, 0))
        bx0, by0, bx1, by1 = max(0, bx0 - pad_px), max(0, by0 - pad_px), min(w, bx1 + pad_px), min(h, by1 + pad_px)
        name, inside = max(((name, int(mask[by0:by1, bx0:bx1].sum())) for name, mask in items.values()),
                           key=lambda row: row[1], default=(None, 0))
        box = [origin[0] + bx0, origin[1] + by0, origin[0] + bx1, origin[1] + by1]
        number = len(findings) + 1
        findings.append({
            "number": number,
            "box": box,
            "pixels": round(pixels * pair.scale[0] * pair.scale[1]),
            **({"stay": name} if inside else {}),
            "say": f"{_PASTED_BACK_NOTE}{number} {box}",
            **({"mask": pair.outline(lbl == index, box, origin) & back[by0:by1, bx0:bx1]} if masks else {}),
        })
    if held is not None and held.any():
        seen = np.zeros((h, w), bool)
        for row in findings:
            x0, y0, x1, y1 = (v - origin[k % 2] for k, v in enumerate(row["box"]))
            seen[y0:y1, x0:x1] = True
        _, ids, stats, _ = cv.connectedComponentsWithStats((held & nb).astype(np.uint8), connectivity=8)
        for index, (x, y, bw, bh, pixels) in enumerate(stats[1:].tolist(), 1):
            own = ids[y:y+bh, x:x+bw] == index
            if max(bw, bh) < max(24, .025 * min(h, w)) or np.count_nonzero(own & seen[y:y+bh, x:x+bw]) * 2 > pixels:
                continue
            name, inside = max(((name, int((own & mask[y:y+bh, x:x+bw]).sum())) for name, mask in items.values()), key=lambda row: row[1], default=(None, 0))
            box, number = [origin[0] + x, origin[1] + y, origin[0] + x + bw, origin[1] + y + bh], len(findings) + 1
            findings.append({"number": number, "box": box, "pixels": pixels, **({"stay": name} if inside else {}),
                             "say": f"{_PASTED_BACK_NOTE}{number} {box}", **({"mask": own} if masks else {})})
    return findings


def _match_loss_tone(source, draft, valid):
    """Robustly fit source = gain * draft + offset, per RGB channel."""
    import numpy as np

    # Spread the samples across the canvas. Omit the edit and transparent paint.
    stride = max(1, round(np.sqrt(valid.size / 12000)))
    sample = valid[::stride, ::stride]
    src, dst = [im[::stride, ::stride][sample].astype(np.float32) for im in (source, draft)]
    if not len(src):
        return draft
    result = draft.astype(np.float32)
    for ch in range(3):
        x, y = dst[:, ch], src[:, ch]
        keep = np.ones(len(x), dtype=bool)
        gain, offset = 1., 0.
        for _ in range(3):
            xx, yy = x[keep], y[keep]
            mean = xx.mean()
            var = np.mean((xx - mean)**2)
            gain = float(np.clip(np.mean((xx - mean) * (yy - yy.mean())) / var, .25, 4.)) if var > 4 else 1.
            offset = float(np.median(yy - gain * xx))
            error = np.abs(y - (gain * x + offset))
            keep = error <= max(5., 3. * float(np.median(error)))
        result[..., ch] = result[..., ch] * gain + offset
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def also_gone(source, draft, target, *, excluded=None, answered=None, taken=None, origin=(0, 0), masks=False) -> list[dict]:
    """Number source paint that may be missing from a registered draft.

    Boxes are clues for outlining, not masks. A candidate needs a coherent
    paint change and a source edge that the draft does not carry nearby.
    `answered` holds the masks and boxes of `goes_too`; what lies beside them is a place of its own.
    `dark` marks one that dims the ground: a black thing or a shadow, and no measure tells them apart.
    `lit` marks ground that lies in the light and in the draft in shade: nothing is gone there.
    `masks` adds the outline of each within its box.
    """
    import cv2 as cv
    import numpy as np
    import layer_shadow

    alpha = _source_alpha(source)
    h, w = np.shape(source)[:2]
    if np.shape(draft)[:2] != (h, w):
        raise ValueError("The draft and source must be registered on the same canvas.")
    pair = _Compared(source, draft)
    down = pair.small
    named = _as_mask_bool(target, (h, w))
    if excluded is not None:
        named = named | _as_mask_bool(excluded, (h, w))
    if alpha is not None:
        named = named | (alpha < 255)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
    if answered is not None:
        named = named | _as_mask_bool(answered, (h, w))
    # Do not interpret the registration and antialiasing fringe of a named mask.
    aside = down(named.astype(np.float32)) > .05
    blocked = cv.dilate(aside.astype(np.uint8), kernel, iterations=FRINGE) > 0
    if blocked.all() or (taken is not None and not np.any(taken & ~named)):
        return []
    if np.array_equal(pair.before, pair.after):
        return []
    old, new = (cv.GaussianBlur(lab, (0, 0), 1) for lab in pair.tone(~blocked))
    delta = old - new
    distance = np.linalg.norm(delta, axis=2)
    # Measure structural loss above the typical difference across the plate.
    floor = max(11., 2.5 * float(np.median(distance[~blocked])))
    changed = (distance > floor) & ~blocked
    if not changed.any():
        return []
    # What reaches out of the fringe counts with its part in there; what lies only in the fringe stays unread.
    fringe = (distance > floor) & blocked & ~aside
    shade, _ = layer_shadow.shadow_evidence(pair.before, pair.after, changed)
    dimmed, _ = layer_shadow.shadow_evidence(pair.after, pair.before, changed)      # the same paint, but the draft has it in shade

    def gradient(image):
        x = np.linalg.norm(cv.Sobel(image, cv.CV_32F, 1, 0, scale=.125), axis=2)
        y = np.linalg.norm(cv.Sobel(image, cv.CV_32F, 0, 1, scale=.125), axis=2)
        return np.hypot(x, y)

    before_edge, after_edge = gradient(old), gradient(new)
    missing_edge = (before_edge > np.minimum(3.5, .2 * distance)) & (before_edge > 1.15 * cv.dilate(after_edge, kernel) + .75)
    taken = pair.mask(taken) if taken is not None else None
    findings = []
    found = [(int(stats[index, cv.CC_STAT_AREA]), labels, stats[index], index, dark) for dark, part in ((False, changed & ~shade), (True, changed & shade))
             for _, labels, stats, _ in [cv.connectedComponentsWithStats(cv.morphologyEx(part.astype(np.uint8), cv.MORPH_OPEN, kernel), connectivity=8)]
             for index in range(1, len(stats))]
    for _, labels, row, index, dark in sorted(found, key=lambda one: (one[4], -one[0])):
        x, y, width, height, pixels = row.tolist()
        wide = FRINGE + 2
        window = np.s_[max(0, y-wide):y+height+wide, max(0, x-wide):x+width+wide]
        part = labels[window] == index
        whole = part.astype(np.uint8)
        for _ in range(FRINGE + 1):
            whole |= cv.dilate(whole, kernel) & fringe[window]
        whole = whole > 0
        if (pixels := int(np.count_nonzero(whole))) < pair.least:
            continue
        partly = taken is not None and np.count_nonzero(part & taken[window]) * 2 < np.count_nonzero(part)       # a join always takes the fringe
        if partly and np.count_nonzero(cv.morphologyEx((part & taken[window]).astype(np.uint8), cv.MORPH_OPEN, kernel, iterations=FRINGE)) < pair.least:
            continue                    # nothing, or a strip along the outline
        rim = cv.morphologyEx(part.astype(np.uint8), cv.MORPH_GRADIENT, kernel) > 0
        rim &= ~blocked[window]
        if not rim.any() or np.count_nonzero(missing_edge[window] & rim) * 2 < np.count_nonzero(rim):
            continue
        lost = np.median(delta[window][part], axis=0)
        if np.linalg.norm(lost) < .9 * floor:
            continue
        dark = dark or lost[0] < 0 and np.hypot(*lost[1:]) <= max(12., -.8 * lost[0])
        if partly:                      # a bite out of it is a loss too, however large the rest is
            whole &= taken[window]
            pixels = int(np.count_nonzero(whole))
        ys, xs = np.nonzero(whole)
        y, x = window[0].start + int(ys.min()), window[1].start + int(xs.min())
        box = pair.box(x, y, int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1, origin)
        number = len(findings) + 1
        findings.append({"number": number, "box": box, "pixels": round(pixels * pair.scale[0] * pair.scale[1]),
                         "say": f"{_ALSO_GONE_NOTE}{number} {box}", **({"dark": True} if dark else {}),
                         **({"lit": True} if np.count_nonzero(dimmed[window] & part) * 2 > np.count_nonzero(part) else {}), **({"partly": True} if partly else {})})
        if masks:
            shown = np.zeros(blocked.shape, bool)
            shown[window] = whole
            findings[-1]["mask"] = pair.outline(shown, box, origin)
    return findings


def _find_losses(stats, src, matched, out, thing, taken, *, stays, fixed, goes, boxes, items, work_box=None, origin=(0, 0), masks=False, held=None):
    """What the draft lost beside the thing, and what `stays` pasted back over it, into `stats`. `held`: paint of `stays` that the join
    kept because it is no rim (`stay_rim`); a strap or a line in it is too thin for the other search."""
    gone = _loss_exclusions(thing.shape, goes, boxes=boxes)
    if missing := also_gone(src, matched, thing, excluded=_loss_exclusions(thing.shape, stays, *fixed),
                            answered=gone if gone.any() else None, taken=taken, origin=origin, masks=masks):
        stats["also_gone"] = missing
    erased = {row["item"] for row in stats.get("neighbour_checks") or () if row["gone_in_draft"]}
    if pasted := pasted_back_stays(src, matched, out, stays, thing, neighbour_items=items, lost_items=erased,
                                   taken=taken, work_box=work_box, origin=origin, masks=masks, held=held):
        stats["pasted_back"] = pasted


def _loss_exclusions(shape, *masks, boxes=()):
    import numpy as np

    excluded = np.zeros(shape, bool)
    for mask in masks:
        if mask is not None:
            excluded |= mask > 0
    for item in boxes:
        x, y, x1, y1 = item["box"]
        excluded[y:y1, x:x1] = True
    return excluded


def _composite_wide_soft(
    src_rgb,
    edited_rgb,
    thing_mask,
    *,
    crop_box: tuple[int, int, int, int] | None = None,
    protect=None,
    neighbours=None,
    neighbour_items=None,
    goes_too=None,
    goes_too_boxes=None,
    follow_connected: bool = False,
    pixel_art: bool | None = None,
    feather: float | None = None,
    max_shift: float = MAX_SHIFT_PX,
    allow_growth: bool = True,
    style_info: dict | None = None,
    return_patch_only: bool = False,
    confirmed_remove: bool = False,
    painted_hole: bool = False,
    source_alpha=None,
    firm=None,
    kept_shade=None,
    taken_shade=None,
    _step_cache: dict | None = None,
):
    """Join a whole or tight-cut draft onto `src_rgb` using the measured style join.

    - `pixel_art`: exact grid & palette join (`layer_fill_flat_pixel.pixel_art_join`), zero soft border.
    - `general`: delegates to `draft_join.join`, scoped to a local window on large canvases
      (>1536 px) so 4000x4000 pictures stay well inside 8 GB RAM.

    When `return_patch_only=True`, returns `(patch_rgb_u8, patch_mask_u8, patch_box, stats_dict)` without
    allocating full-size arrays. Otherwise returns `(out_rgb_u8, edit_mask_u8, stats_dict)`.
    """
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    import draft_join
    import layer_fill_flat_pixel as lffp

    if source_alpha is None:
        source_alpha = _source_alpha(src_rgb)
    nonopaque = source_alpha < 255 if source_alpha is not None else None
    src = _as_rgb_u8(src_rgb)
    h, w = src.shape[:2]
    edt = _as_rgb_u8(edited_rgb)
    thing = _as_mask_bool(thing_mask, (h, w))
    prot_full = _as_mask_bool(protect, (h, w)) if protect is not None else None
    nb_alpha = _as_mask_alpha(neighbours, (h, w)) if neighbours is not None else None
    nb_bool = (nb_alpha >= 0.5) if nb_alpha is not None else None
    go_full = _as_mask_bool(goes_too, (h, w)) if goes_too is not None else None
    go_boxes = list(goes_too_boxes or ())

    style_mode = (style_info or {}).get("style_mode", "general")
    if style_mode == "pixel_art":
        out_u8, edit_mask_u8, stats = lffp.pixel_art_join(
            src, edt, thing, style_info,
            protect=prot_full, neighbours=nb_alpha if confirmed_remove else nb_bool,
            goes_too=go_full, goes_too_boxes=go_boxes,
            shared_cut=("under" if follow_connected else "tight") if confirmed_remove else None,
            return_removed_mask=True,
        )
        excl_for_nb = (thing | go_full) if go_full is not None else thing
        matched = stats.get("matched_draft", out_u8)
        lost_nbs, nb_rows = _check_neighbours_lost(
            src, matched, excl_for_nb, neighbour_items, output_rgb=out_u8,
            _step_cache=_step_cache,
        )
        stats["lost_neighbours"] = lost_nbs
        if nb_rows:
            stats["neighbour_checks"] = nb_rows
        _find_losses(stats, src, matched, out_u8, thing, edit_mask_u8 >= 128, stays=nb_alpha, fixed=(prot_full, nonopaque),
                     goes=go_full, boxes=_shift_boxes(go_boxes, 0, 0, w, h), items=neighbour_items, masks=return_patch_only)
        p_rem = stats.pop("_removed_mask", None)
        if p_rem is None:
            p_rem = edit_mask_u8.copy()
        if return_patch_only:
            stats.pop("matched_draft", None)
            stats["_patch_removed"] = p_rem
            return out_u8, edit_mask_u8, (0, 0, w, h), stats
        stats["_removed_mask"] = p_rem
        return out_u8, edit_mask_u8, stats

    # General continuous-tone path via extended `draft_join.join`
    work_box = crop_box
    if work_box is None and max(h, w) > LOCAL_WORK_MAX_DIM:
        inc_m = go_full.copy() if go_full is not None else np.zeros((h, w), dtype=bool)
        for item in go_boxes:
            b = item.get("box") if isinstance(item, dict) else item
            if isinstance(b, (list, tuple)) and len(b) == 4:
                inc_m[max(0, int(b[1])):min(h, int(b[3])), max(0, int(b[0])):min(w, int(b[2]))] = True
        work_box = _local_work_box(thing, (h, w), include_mask=inc_m if inc_m.any() else None)

    if work_box is not None:
        x0, y0, x1, y1 = (int(v) for v in work_box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        src_crop = src[y0:y1, x0:x1]
        if edt.shape[:2] == (h, w):
            edt_crop = edt[y0:y1, x0:x1]
        else:
            edt_crop = edt
        excl_crop = thing[y0:y1, x0:x1]
        prot_crop = prot_full[y0:y1, x0:x1] if prot_full is not None else None
        nb_crop = nb_alpha[y0:y1, x0:x1] if nb_alpha is not None else None
        go_crop = go_full[y0:y1, x0:x1] if go_full is not None else None
        part = lambda mask: mask[y0:y1, x0:x1] if mask is not None else None  # noqa: E731
        go_boxes_crop = _shift_boxes(go_boxes, x0, y0, x1 - x0, y1 - y0) if go_boxes else None
        joined_pil, matched_pil, sw_pil, facts = draft_join.join(
            Image.fromarray(src_crop, "RGB"),
            Image.fromarray(edt_crop, "RGB"),
            exclude=excl_crop,
            old_target=excl_crop if confirmed_remove else None,
            protect=prot_crop,
            neighbours=nb_crop,
            goes_too=go_crop,
            goes_too_boxes=go_boxes_crop,
            follow_connected=follow_connected, painted_hole=painted_hole and not confirmed_remove,
            confirmed_remove=confirmed_remove,
            full_canvas=(x0, y0, x1, y1) == (0, 0, w, h),
            pixel_art=pixel_art, firm=part(firm), kept_shade=part(kept_shade), taken_shade=part(taken_shade), stay_items=[part(np.asarray(mask) > 0) for _, mask in neighbour_items or ()],
            return_removed_mask=True,
        )
        p_out = np.asarray(joined_pil.convert("RGB"), dtype=np.uint8)
        p_matched = np.asarray(matched_pil.convert("RGB"), dtype=np.uint8)
        p_sw = np.asarray(sw_pil.convert("L"), dtype=np.uint8)
        p_edit = (255 - p_sw).astype(np.uint8)
        p_box = (x0, y0, x1, y1)
    else:
        joined_pil, matched_pil, sw_pil, facts = draft_join.join(
            Image.fromarray(src, "RGB"),
            Image.fromarray(edt, "RGB"),
            exclude=thing,
            old_target=thing if confirmed_remove else None,
            protect=prot_full,
            neighbours=nb_alpha,
            goes_too=go_full,
            goes_too_boxes=go_boxes or None,
            follow_connected=follow_connected, painted_hole=painted_hole and not confirmed_remove,
            confirmed_remove=confirmed_remove,
            pixel_art=pixel_art, firm=firm, kept_shade=kept_shade, taken_shade=taken_shade, stay_items=[np.asarray(mask) > 0 for _, mask in neighbour_items or ()],
            return_removed_mask=True,
        )
        p_out = np.asarray(joined_pil.convert("RGB"), dtype=np.uint8)
        p_matched = np.asarray(matched_pil.convert("RGB"), dtype=np.uint8)
        p_sw = np.asarray(sw_pil.convert("L"), dtype=np.uint8)
        p_edit = (255 - p_sw).astype(np.uint8)
        p_box = (0, 0, w, h)
        src_crop = src

    dx, dy = (float(v) for v in facts["whole_draft_shift_xy_px"]) if facts["registration_used"] else (0.0, 0.0)
    shift_px = round(float(math.hypot(dx, dy)), 2)
    outside_cut_changed = int(facts.get("outside_cut_changed", np.count_nonzero((p_edit == 0) & np.any(p_out != src_crop, axis=-1))))
    outside_changed = int(facts.get("outside_changed", outside_cut_changed))
    ring = (p_edit == 0) & (ndimage.binary_dilation(p_edit > 0, iterations=12))
    ring_mad = float(np.mean(np.abs(p_matched[ring].astype(np.int16) - src_crop[ring]))) if ring.any() else 0.0
    excl_for_nb = thing[p_box[1]:p_box[3], p_box[0]:p_box[2]] if p_box != (0, 0, w, h) else thing
    if go_full is not None:
        go_sub = go_full[p_box[1]:p_box[3], p_box[0]:p_box[2]] if p_box != (0, 0, w, h) else go_full
        excl_for_nb = excl_for_nb | go_sub
    lost_nbs, nb_rows = _check_neighbours_lost(
        src_crop, p_matched, excl_for_nb, neighbour_items,
        output_rgb=p_out,
        work_box=p_box if p_box != (0, 0, w, h) else None,
        _step_cache=_step_cache,
    )

    seam = facts.get("seam")
    if seam and p_box[:2] != (0, 0):
        for key, field in (("tone_step_note", "box"), ("shadow_note", "boxes"),
                           ("taken_shade_note", "boxes"), ("taken_moved_note", "boxes")):
            note = seam.get(key) or {}
            if field not in note:
                continue
            original = note[field]
            boxes = [original] if field == "box" else original
            moved = [[value + p_box[i % 2] for i, value in enumerate(box)] for box in boxes]
            shifted = moved[0] if field == "box" else moved
            seam[key] = note | {field: shifted, "say": note["say"].replace(str(original), str(shifted))}
    stats = {
        "join": "draft_join",
        "style_mode": "general",
        "work_box": list(p_box),
        "lost_neighbours": lost_nbs,
        **({"neighbour_checks": nb_rows} if nb_rows else {}),
        "dx": round(dx, 3),
        "dy": round(dy, 3),
        "shift_px": shift_px,
        "registration_used": bool(facts.get("registration_used")),
        "tone_offset": facts.get("tone_offset", [0.0, 0.0, 0.0]),
        "wide_frac": round(float((p_edit >= 128).sum()) / max(1, h * w), 4),
        "thing_frac": round(float(thing.mean()), 4),
        "ring_mad": round(ring_mad, 3),
        "source_pixels": int(facts.get("source_pixels", 0)),
        "changed_pixels_from_source": int(facts.get("changed_pixels_from_source", 0)),
        "outside_changed": outside_changed,
        "outside_cut_changed": outside_cut_changed,
        "changed_outside_authorized_pixels": int(facts.get("changed_outside_authorized_pixels", outside_changed)),
        "wide_change_taken": bool(facts.get("wide_change_taken", False)),
        "wide_change_share": float(facts.get("wide_change_share", 0.0)),
        "protected_conflicts": facts.get("protected_conflicts", []),
        "neighbours_pixels": int(facts.get("neighbours_pixels", 0)),
        "neighbour_weight_used": facts.get("neighbour_weight_used"),
        "goes_too_pixels": int(facts.get("goes_too_pixels", 0)),
        "follow_connected": bool(facts.get("follow_connected", follow_connected)),
        "pixel_art_protected": bool(facts.get("pixel_art_protected", False)),
        "far_change_taken": bool(facts.get("far_change_taken", False)),
        "far_change_pixels": int(facts.get("far_change_pixels", 0)),
        "far_change_boxes": facts.get("far_change_boxes", []),
        "fits": bool(facts.get("fits", True)),
        "left_out": facts.get("left_out", []),
        "left_out_pixels": int(facts.get("left_out_pixels", 0)),
        "band_width_px": facts.get("band_width_px"),
        "seam": seam,
        "seam_structure_p90": facts.get("seam_structure_p90"),
        "seam_tone_p90": facts.get("seam_tone_p90"),
        "crosses_invention": bool(facts.get("crosses_invention", False)),
        "line_border_fits": bool(facts.get("line_border_fits", True)),
        "line_border_error_px": facts.get("line_border_error_px"),
        "border_line_step_px": facts.get("border_line_step_px", "not measured"),
        "whole_draft_aligned": bool(facts.get("whole_draft_aligned", False)),
        "draft_scale_x": float(facts.get("draft_scale_x", 1.0)),
        "draft_scale_y": float(facts.get("draft_scale_y", 1.0)),
        "border_bend_used": bool(facts.get("border_bend_used", False)),
        "border_bend_local_used": bool(facts.get("border_bend_local_used", False)),
        "border_bend_p90_px": float(facts.get("border_bend_p90_px", 0.0)),
        "border_bend_max_px": float(facts.get("border_bend_max_px", 0.0)),
        "border_bend_edge_before_px": facts.get("border_bend_edge_before_px", "not measured"),
        "border_bend_edge_after_px": facts.get("border_bend_edge_after_px", "not measured"),
        "border_bend_jacobian_min": float(facts.get("border_bend_jacobian_min", 1.0)),
        "ring_nothing_in_common": bool(facts.get("ring_nothing_in_common", False)),
        "draft_only_edges": int(facts.get("draft_only_edges", 0)),
        "invented_edge_cut_pixels": int(facts.get("invented_edge_cut_pixels", 0)),
    }
    ax, ay, bx, by = p_box
    area = np.s_[ay:by, ax:bx]
    part = lambda mask: mask[area] if mask is not None else None  # noqa: E731
    _find_losses(stats, src_crop, p_matched, p_out, thing[area], p_edit >= 128, stays=part(nb_alpha),
                 fixed=(part(prot_full), part(nonopaque)), goes=part(go_full),
                 boxes=_shift_boxes(go_boxes, ax, ay, bx - ax, by - ay), items=neighbour_items,
                 work_box=p_box if p_box != (0, 0, w, h) else None, origin=(ax, ay), masks=return_patch_only, held=facts.pop("_held", None))
    p_rem = facts.pop("_removed_mask", None)
    if p_rem is None:
        p_rem = (p_edit >= 128).astype(np.uint8) * 255
    if return_patch_only:
        return p_out, p_edit, p_box, {**stats, "matched_patch": p_matched, "_patch_removed": p_rem}

    out_u8, edit_mask_u8 = _materialize_patch(src, p_out, p_edit, p_box)
    if p_box == (0, 0, w, h):
        matched_full = p_matched
        removed_full = p_rem
    else:
        matched_full = src.copy()
        matched_full[p_box[1]:p_box[3], p_box[0]:p_box[2]] = p_matched
        removed_full = np.zeros((h, w), dtype=np.uint8)
        removed_full[p_box[1]:p_box[3], p_box[0]:p_box[2]] = p_rem
    stats["matched_draft"] = matched_full
    stats["_removed_mask"] = removed_full
    return out_u8, edit_mask_u8, stats


# -- Part B: candidate checks (taken over from whole_edit + all 5 fill checks) -----------------------

def _ground_colour(src_rgb, target, lab):
    """Where `lab` has one of the usual colours of the ground close around `target` in the source."""
    import cv2
    import numpy as np
    from scipy import spatial
    from checks import colour

    reach = max(8, int(round(0.25 * np.sqrt(np.count_nonzero(target)))))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    wide, edge = (cv2.dilate(target.astype(np.uint8), k) > 0 for k in (disc, np.ones((7, 7), np.uint8)))
    ring = src_rgb[wide & ~edge]
    if len(ring) < 64:
        return np.zeros(lab.shape[:2], bool)
    bins, count = np.unique(np.rint(colour.srgb_to_lab(ring[None], scale="byte", dtype=np.float32)[0] / 3), axis=0, return_counts=True)
    usual = bins[count >= .01 * len(ring)] * 3
    if not len(usual):
        return np.zeros(lab.shape[:2], bool)
    return (spatial.cKDTree(usual).query(lab.reshape(-1, 3), distance_upper_bound=4.5)[0] < 4.5).reshape(lab.shape[:2])



def composite_wide_soft(src_rgb, edited_rgb, thing_mask, **options):
    """Join a whole or tight drawing, keeping the measured result within a saved round."""
    import layer_saves

    saves = layer_saves.CURRENT.get()
    if saves is None:
        return _composite_wide_soft(src_rgb, edited_rgb, thing_mask, **options)
    args = [src_rgb, edited_rgb, thing_mask, {k: v for k, v in options.items() if k != "_step_cache"}]
    return saves.measure("join", args, lambda: _composite_wide_soft(src_rgb, edited_rgb, thing_mask, **options))

def _prepare_old_thing(src_rgb, target_mask, *, _src_lab=None) -> dict:
    """Precompute source- and outline-only arrays for `check_old_thing_gone` on the tight box."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    tmask = np.asarray(target_mask, dtype=bool)
    if not tmask.any():
        return {"tmask": tmask, "any": False, "n_t": 0}
    h, w = tmask.shape[:2]
    ty, tx = np.nonzero(tmask)
    ty0, ty1 = int(ty.min()), int(ty.max()) + 1
    tx0, tx1 = int(tx.min()), int(tx.max()) + 1
    t_win = np.s_[ty0:ty1, tx0:tx1]
    t_sub = tmask[t_win]

    # Erosion uses border_value=0, so cropping by 2 px around tmask's bbox is exact.
    ey0, ey1 = max(0, ty0 - 2), min(h, ty1 + 2)
    ex0, ex1 = max(0, tx0 - 2), min(w, tx1 + 2)
    inner_crop = ndi.binary_erosion(tmask[ey0:ey1, ex0:ex1], iterations=2)
    n_inner = int(inner_crop.sum())
    if n_inner >= 64:
        iy, ix = np.nonzero(inner_crop)
        y_min, y_max = ey0 + int(iy.min()), ey0 + int(iy.max())
        x_min, x_max = ex0 + int(ix.min()), ex0 + int(ix.max())
        n_t = n_inner
        use_eroded = True
    else:
        y_min, y_max, x_min, x_max = ty0, ty1 - 1, tx0, tx1 - 1
        n_t = int(t_sub.sum())
        use_eroded = False

    if n_t < 32:
        return {"tmask": tmask, "any": True, "t_win": t_win, "t_sub": t_sub, "src_t": src_rgb[t_win][t_sub], "n_t": n_t}

    y0, x0 = max(0, y_min - 3), max(0, x_min - 3)
    y1, x1 = min(h, y_max + 4), min(w, x_max + 4)
    win = np.s_[y0:y1, x0:x1]
    if use_eroded:
        inner_w = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        oy0, oy1 = max(y0, ey0), min(y1, ey1)
        ox0, ox1 = max(x0, ex0), min(x1, ex1)
        inner_w[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] = inner_crop[oy0 - ey0:oy1 - ey0, ox0 - ex0:ox1 - ex0]
    else:
        inner_w = tmask[win]
    src_w = src_rgb[win]
    lab_s = _src_lab[win] if _src_lab is not None else colour.srgb_to_lab(src_w, scale="byte", dtype=np.float32)
    gs = cv2.cvtColor(src_w, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.ones((7, 7), np.float32) / 49.0
    ms = cv2.filter2D(gs, -1, k)
    vs = np.maximum(cv2.filter2D(gs * gs, -1, k) - ms * ms, 1.0)
    return {
        "tmask": tmask,
        "any": True,
        "t_win": t_win,
        "t_sub": t_sub,
        "src_t": src_rgb[t_win][t_sub],
        "n_t": n_t,
        "y0": y0,
        "x0": x0,
        "win": win,
        "inner_w": inner_w,
        "lab_s": lab_s,
        "gs": gs,
        "ms": ms,
        "vs": vs,
    }


def check_old_thing_gone(
    src_rgb,
    out_rgb,
    target_mask,
    *,
    target_label: str | None = None,
    op: str = "remove",
    _prepared: dict | None = None,
    _out_lab=None,
) -> dict:
    """Check whether the marked old thing (or a chunk of it) still matches the source."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    prep = _prepared if _prepared is not None else _prepare_old_thing(src_rgb, target_mask)
    label = target_label or "old object"
    if prep["any"] and np.array_equal(prep["src_t"], out_rgb[prep["t_win"]][prep["t_sub"]]):
        return {"checked": True, "gone": False, "label": label, "remaining_share": 1.0, "largest_blob_share": 1.0,
                "warning": f"The pixels marked for '{label}' stayed unchanged. Check the selection and try another take."}
    n_t = prep["n_t"]
    if n_t < 32:
        return {"checked": False, "gone": None, "remaining_share": 0.0, "largest_blob_share": 0.0,
                "warning": "The target is too small for the old-thing check; inspect it at full size."}

    win = prep["win"]
    y0, x0 = prep["y0"], prep["x0"]
    inner = prep["inner_w"]
    out_w = out_rgb[win]
    lab_s = prep["lab_s"]
    lab_o = _out_lab[win] if _out_lab is not None else colour.srgb_to_lab(out_w, scale="byte", dtype=np.float32)
    d_raw = np.linalg.norm(lab_o - lab_s, axis=-1)

    gs, ms, vs = prep["gs"], prep["ms"], prep["vs"]
    go = cv2.cvtColor(out_w, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.ones((7, 7), np.float32) / 49.0
    mo = cv2.filter2D(go, -1, k)
    vo = np.maximum(cv2.filter2D(go * go, -1, k) - mo * mo, 1.0)
    ncc = (cv2.filter2D(gs * go, -1, k) - ms * mo) / np.sqrt(vs * vo)

    # A plain place in the colour of the ground beside the thing is that ground: a white cup gone from white paper.
    pattern = ncc > 0.62
    plain = (d_raw < 4.5) & ~pattern
    if (inner & plain).any():
        plain &= ~_ground_colour(src_rgb, prep["tmask"], lab_o)
    still = inner & (d_raw < 9.5) & (pattern | plain)
    still_clean = ndi.binary_opening(still, structure=ndi.generate_binary_structure(2, 1))
    rem_px = int(still_clean.sum())
    rem_share = rem_px / max(1, n_t)

    blob_px = 0
    blob_box = None
    if rem_px > 0:
        lbl, _ = ndi.label(still_clean)
        sz = np.bincount(lbl.ravel())
        sz[0] = 0
        best_c = int(np.argmax(sz))
        blob_px = int(sz[best_c])
        ys, xs = np.nonzero(lbl == best_c)
        blob_box = [x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]
    blob_share = blob_px / max(1, n_t)
    gone = not (rem_share >= 0.20 or blob_share >= 0.15)
    warning = None
    if not gone:
        loc = f" (largest leftover at {blob_box})" if blob_box else ""
        warning = (f"Part of '{label}' ({rem_share:.0%} of its area{loc}) still matches the source and may have "
                   "been left behind. Name what should be there instead or try another seed.")
    return {
        "checked": True,
        "advisory": True,
        "gone": gone,
        "label": label,
        "target_pixels": n_t,
        "remaining_pixels": rem_px,
        "remaining_share": round(rem_share, 4),
        "largest_blob_share": round(blob_share, 4),
        **({"largest_blob_box": blob_box} if blob_box else {}),
        **({"warning": warning} if warning else {}),
    }


def _check_smooth_band(src_rgb, comp_rgb, soft_mask_u8, *, ignore_mask=None, _src_lab=None, _comp_lab=None) -> dict:
    """Detect a visible tone cut along the join's own border (connected or tight).

    Samples smoothed Lab colours across the join's alpha=0.5 border normal (`p_in` inside the join vs
    `p_out` and `p_out2` outside in untouched source), skipping any border touching staying/protected
    foreground (`ignore_mask`). Flags only a contiguous border arc where `comp` introduces a new tone step
    well above both the source's own step across that line and the source's natural outer variation.
    """
    import cv2
    import numpy as np
    from scipy import ndimage
    from checks import colour

    h, w = src_rgb.shape[:2]
    soft_arr = np.asarray(soft_mask_u8)
    soft_band = (soft_arr > 10) & (soft_arr < 245)
    empty = {
        "ok": True,
        "smooth_share": 0.0,
        "band_de": 0.0,
        "step_de": 0.0,
        "smooth_base": 0.0,
        "band_ratio": 0.0,
        "arc_span": 0.0,
        "arc_pixels": 0,
    }
    if int(soft_band.sum()) < 32:
        return empty

    inside_bin = (soft_arr.astype(np.float32) / 255.0) >= 0.5
    if not inside_bin.any() or inside_bin.all():
        return empty

    # Crop signed-distance, normal and border checks to the active box padded for Gaussian(2.5) + Sobel(3).
    active = inside_bin | soft_band
    ay, ax = np.nonzero(active)
    pad_s = 14
    wy0, wy1 = max(0, int(ay.min()) - pad_s), min(h, int(ay.max()) + 1 + pad_s)
    wx0, wx1 = max(0, int(ax.min()) - pad_s), min(w, int(ax.max()) + 1 + pad_s)
    inside_w = inside_bin[wy0:wy1, wx0:wx1]
    soft_w = soft_band[wy0:wy1, wx0:wx1]

    dist_out = precise_distance(inside_w)
    dist_in = precise_distance(~inside_w)
    signed = dist_out - dist_in
    border = np.abs(signed) <= 1.2

    s_blur = cv2.GaussianBlur(signed, (0, 0), 2.5)
    nx = cv2.Sobel(s_blur, cv2.CV_32F, 1, 0, ksize=3)
    ny = cv2.Sobel(s_blur, cv2.CV_32F, 0, 1, ksize=3)
    nmag = np.maximum(np.hypot(nx, ny), 1e-6)
    nx /= nmag
    ny /= nmag

    band_hw = max(4.0, min(18.0, float(np.percentile(np.abs(signed[soft_w]), 85)) + 3.0))
    d = max(6.0, min(20.0, band_hw + 3.0))
    if ignore_mask is not None and np.any(ignore_mask):
        ign_bool = np.asarray(ignore_mask, dtype=bool)
        iters = max(4, int(round(d)) + 2)
        iy0, iy1 = max(0, wy0 - iters), min(h, wy1 + iters)
        ix0, ix1 = max(0, wx0 - iters), min(w, wx1 + iters)
        ign_sub = ndimage.binary_dilation(ign_bool[iy0:iy1, ix0:ix1], iterations=iters)
        border = border & ~ign_sub[wy0 - iy0:wy1 - iy0, wx0 - ix0:wx1 - ix0]

    by_w, bx_w = np.nonzero(border)
    if by_w.size < 24:
        return empty

    ux, uy = nx[by_w, bx_w], ny[by_w, bx_w]
    ys, xs = by_w + wy0, bx_w + wx0
    xin_f = xs - d * ux
    yin_f = ys - d * uy
    xout_f = xs + d * ux
    yout_f = ys + d * uy
    xout2_f = xs + 2.0 * d * ux
    yout2_f = ys + 2.0 * d * uy

    in_bounds = (
        (xin_f >= 0) & (xin_f <= w - 1) & (yin_f >= 0) & (yin_f <= h - 1)
        & (xout_f >= 0) & (xout_f <= w - 1) & (yout_f >= 0) & (yout_f <= h - 1)
    )
    if int(in_bounds.sum()) < 24:
        return empty

    ys, xs = ys[in_bounds], xs[in_bounds]
    xin = np.rint(xin_f[in_bounds]).astype(np.int32)
    yin = np.rint(yin_f[in_bounds]).astype(np.int32)
    xout = np.rint(xout_f[in_bounds]).astype(np.int32)
    yout = np.rint(yout_f[in_bounds]).astype(np.int32)
    xout2 = np.clip(np.rint(xout2_f[in_bounds]).astype(np.int32), 0, w - 1)
    yout2 = np.clip(np.rint(yout2_f[in_bounds]).astype(np.int32), 0, h - 1)

    valid = (soft_arr[yin, xin].astype(np.float32) / 255.0 >= 0.85) & (soft_arr[yout, xout].astype(np.float32) / 255.0 <= 0.10)
    if int(valid.sum()) < 24:
        return empty

    ys, xs = ys[valid], xs[valid]
    xin, yin, xout, yout, xout2, yout2 = (
        xin[valid], yin[valid], xout[valid], yout[valid], xout2[valid], yout2[valid],
    )

    sig = max(2.5, min(6.0, band_hw * 0.45))
    r_sig = int(round(sig * 4.0)) + 2
    sy0 = int(min(yin.min(), yout.min(), yout2.min()))
    sy1 = int(max(yin.max(), yout.max(), yout2.max())) + 1
    sx0 = int(min(xin.min(), xout.min(), xout2.min()))
    sx1 = int(max(xin.max(), xout.max(), xout2.max())) + 1
    ly0, ly1 = max(0, sy0 - r_sig), min(h, sy1 + r_sig)
    lx0, lx1 = max(0, sx0 - r_sig), min(w, sx1 + r_sig)
    src_lab_w = _src_lab[ly0:ly1, lx0:lx1] if _src_lab is not None else colour.srgb_to_lab(src_rgb[ly0:ly1, lx0:lx1], scale="byte", dtype=np.float32)
    comp_lab_w = _comp_lab[ly0:ly1, lx0:lx1] if _comp_lab is not None else colour.srgb_to_lab(comp_rgb[ly0:ly1, lx0:lx1], scale="byte", dtype=np.float32)
    lab_s = cv2.GaussianBlur(src_lab_w, (0, 0), sig)
    lab_c = cv2.GaussianBlur(comp_lab_w, (0, 0), sig)

    yin_l, xin_l = yin - ly0, xin - lx0
    yout_l, xout_l = yout - ly0, xout - lx0
    yout2_l, xout2_l = yout2 - ly0, xout2 - lx0
    d_comp = np.linalg.norm(lab_c[yin_l, xin_l] - lab_c[yout_l, xout_l], axis=-1)
    d_src = np.linalg.norm(lab_s[yin_l, xin_l] - lab_s[yout_l, xout_l], axis=-1)
    d_chg = np.linalg.norm(lab_c[yin_l, xin_l] - lab_s[yin_l, xin_l], axis=-1)
    d_out = np.linalg.norm(lab_s[yout_l, xout_l] - lab_s[yout2_l, xout2_l], axis=-1)

    excess = np.maximum(0.0, d_comp - d_src)
    step_val = np.minimum(d_comp, d_chg)
    ratio_out = step_val / np.maximum(d_out, 1.5)
    smooth_share = round(float(np.mean(d_out < 6.0)), 3)

    hot_1d = (step_val >= 8.0) & (excess >= 4.0) & (ratio_out >= 2.2)
    if not hot_1d.any():
        return {**empty, "smooth_share": smooth_share, "smooth_base": round(float(np.median(d_out)), 2)}

    hy0, hy1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    hx0, hx1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
    hh, hw = hy1 - hy0, hx1 - hx0
    ry, rx = ys - hy0, xs - hx0
    smap = np.zeros((hh, hw), dtype=np.float32)
    rmap = np.zeros((hh, hw), dtype=np.float32)
    emap = np.zeros((hh, hw), dtype=np.float32)
    dcmap = np.zeros((hh, hw), dtype=np.float32)
    domap = np.zeros((hh, hw), dtype=np.float32)
    smap[ry, rx] = step_val
    rmap[ry, rx] = ratio_out
    emap[ry, rx] = excess
    dcmap[ry, rx] = d_comp
    domap[ry, rx] = d_out

    hot = (smap >= 8.0) & (emap >= 4.0) & (rmap >= 2.2)
    hot_c = ndimage.binary_dilation(hot, iterations=2)
    lbl, n = ndimage.label(hot_c)
    min_span = min(32.0, max(16.0, 0.12 * min(h, w)))
    min_cnt = min(40, max(20, int(round(min_span * 1.25))))
    best = None
    for cid in range(1, n + 1):
        pts = hot & (lbl == cid)
        cnt = int(pts.sum())
        if cnt < 16:
            continue
        py, px = np.nonzero(pts)
        span = float(np.hypot(px.max() - px.min(), py.max() - py.min()))
        me = float(np.median(emap[pts]))
        mr = float(np.median(rmap[pts]))
        mdc = float(np.median(dcmap[pts]))
        mdo = float(np.median(domap[pts]))
        score = span * me
        if best is None or score > best[0]:
            best = (
                score, span, cnt, me, mr, mdc, mdo,
                [hx0 + int(px.min()), hy0 + int(py.min()), hx0 + int(px.max()) + 1, hy0 + int(py.max()) + 1],
            )
    if best is None:
        return {**empty, "smooth_share": smooth_share, "smooth_base": round(float(np.median(d_out)), 2)}

    _, span, cnt, me, mr, mdc, mdo, abox = best
    ok = not (span >= min_span and cnt >= min_cnt and me >= 5.5 and mr >= 2.5)
    return {
        "ok": ok,
        "smooth_share": smooth_share,
        "band_de": round(me, 2),
        "step_de": round(mdc, 2),
        "smooth_base": round(mdo, 2),
        "band_ratio": round(mr, 2),
        "arc_span": round(span, 1),
        "arc_pixels": cnt,
        "arc_box": abox,
    }


def _check_outside_changes(src_rgb, raw_aligned_rgb, thing_mask, *, valid_mask=None, expected=None, _step_cache=None) -> dict:
    """Detect whether a whole/raw edit altered unrelated objects far outside the marked thing.

    In behind2 pic 02, the whole edit reshaped the double bass outside the crate; measuring
    significant raw changes outside a generous halo around the thing lets the ranker flag
    unwanted edits outside and prefer the tight cut.
    """
    import cv2
    import layer_shadow
    import numpy as np
    from scipy import ndimage
    from checks import colour
    from call_memory import content_key

    old_h, old_w = src_rgb.shape[:2]
    scale = min(1., 1024 / max(old_h, old_w))
    size = (max(1, round(old_w * scale)), max(1, round(old_h * scale)))

    okey = ("outside_src", content_key(src_rgb, thing_mask, valid_mask)) if _step_cache is not None else None
    prep = _step_cache.get(okey) if okey is not None else None
    if prep is None:
        src_s = cv2.resize(src_rgb, size, interpolation=cv2.INTER_AREA) if scale < 1 else src_rgb

        def small_mask(mask):
            return cv2.resize(np.asarray(mask, dtype=np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

        h, w = src_s.shape[:2]
        vm_s = small_mask(valid_mask) if valid_mask is not None else None
        tm_s = small_mask(thing_mask)
        min_dim = min(h, w)
        # Moderate halo around the thing (room for immediate edge/fringe, without hiding reshaped neighbours)
        halo_r = max(16, int(round(0.03 * min_dim)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
        near = cv2.dilate(np.asarray(tm_s, dtype=np.uint8), k) > 0
        outside = (~near) if vm_s is None else (np.asarray(vm_s, dtype=bool) & ~near)
        n_out = int(outside.sum())
        if n_out < 256:
            prep = (n_out, None)
        else:
            lab_s = colour.srgb_to_lab(cv2.GaussianBlur(src_s, (0, 0), 1.5), scale="byte", dtype=np.float32)
            far_r = max(32, int(round(0.10 * min_dim)))
            k_far = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * far_r + 1, 2 * far_r + 1))
            far_out = ~(cv2.dilate(np.asarray(tm_s, dtype=np.uint8), k_far) > 0)
            if vm_s is not None:
                far_out &= np.asarray(vm_s, dtype=bool)
            gs = cv2.cvtColor(src_s, cv2.COLOR_RGB2GRAY)
            prep = (n_out, (src_s, h, w, outside, lab_s, far_out, gs))
        if okey is not None:
            _step_cache[okey] = prep
    n_out, ready = prep
    if ready is None:
        return {"ok": True, "outside_share": 0.0, "largest_blob_share": 0.0}
    src_rgb, h, w, outside, lab_s, far_out, gs = ready
    if raw_aligned_rgb.shape[:2] != src_rgb.shape[:2]:
        raw_aligned_rgb = cv2.resize(raw_aligned_rgb, size, interpolation=cv2.INTER_AREA)

    lab_e = colour.srgb_to_lab(cv2.GaussianBlur(raw_aligned_rgb, (0, 0), 1.5), scale="byte", dtype=np.float32)
    de = np.linalg.norm(lab_e - lab_s, axis=-1)
    # Achromatic / chromaticity-preserving brightening where a cast shadow was removed (I_lit ≈ k * I_shadow, k > 1)
    # is expected and is NOT an outside change.
    dl = lab_e[..., 0] - lab_s[..., 0]
    chroma_de = np.hypot(lab_e[..., 1] - lab_s[..., 1], lab_e[..., 2] - lab_s[..., 2])
    achromatic_brightening, foreign = layer_shadow.shadow_evidence(src_rgb, raw_aligned_rgb, outside & (dl > 0))
    bg_p75 = float(np.percentile(de[outside], 75))
    thr = max(16.0, 3.0 * bg_p75 + 6.0)
    changed = (
        outside
        & ~achromatic_brightening
        & ((de > max(24.0, thr * 1.3)) | ((de > thr) & ((chroma_de > 8.0) | (dl < -8.0) | foreign)))
    )
    changed = ndimage.binary_opening(changed, iterations=2)
    out_share = float(changed.sum()) / max(1, n_out)
    blob_share = 0.0
    if changed.any():
        lbl, _ = ndimage.label(changed)
        sz = np.bincount(lbl.ravel())
        sz[0] = 0
        blob_share = float(sz.max()) / max(1, n_out)
    # Also measure whether far-away edges/features moved (e.g. a window or horizon shifting in a whole edit)
    moved_px = 0.0
    # Exclude expected achromatic brightening from optical flow too (removing a shadow edge is not object motion!)
    far_flow_mask = far_out & ~achromatic_brightening
    if int(far_flow_mask.sum()) >= 1024:
        ge = cv2.cvtColor(raw_aligned_rgb, cv2.COLOR_RGB2GRAY)
        far_diff = np.abs(gs.astype(np.int16) - ge.astype(np.int16))[far_flow_mask]
        if float(np.percentile(far_diff, 95)) >= 4.0:
            gs_eq = np.where(far_flow_mask, gs, ge)
            sw, sh = max(32, w // 2), max(32, h // 2)
            gs2 = cv2.resize(gs_eq, (sw, sh), interpolation=cv2.INTER_AREA)
            ge2 = cv2.resize(ge, (sw, sh), interpolation=cv2.INTER_AREA)
            fm2 = cv2.resize(far_flow_mask.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            flow = cv2.calcOpticalFlowFarneback(gs2, ge2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            fmag = np.hypot(flow[..., 0], flow[..., 1]) * 2.0
            moved_px = float(np.percentile(fmag[fm2], 95)) if fm2.any() else 0.0

    ok = not (out_share > OUTSIDE_CHANGE_SHARE or blob_share > OUTSIDE_BLOB_SHARE or moved_px > 4.5)
    return {
        "ok": ok,
        "outside_share": round(out_share, 4),
        "largest_blob_share": round(blob_share, 4),
        "outside_moved_px": round(moved_px, 2),
    }


def check_candidate(
    src_rgb,
    comp_rgb,
    thing_mask,
    soft_mask_u8,
    *,
    label: str = "object",
    look_found: list | None = None,
    sub_masks: list[tuple[str, object]] | None = None,
    raw_aligned_rgb=None,
    valid_mask=None,
    goes_too=None,
    goes_too_items: list[tuple[str, object]] | None = None,
    goes_too_boxes: list[dict] | None = None,
    ignore_border=None,
    _step_cache: dict | None = None,
    _cache_box: tuple[int, int, int, int] | None = None,
) -> dict:
    """Run dependable quality checks on one composited fill candidate.

    Checks:
    1. leftover: did a chunk, unchanged pixels, or silhouette outline stay behind?
    2. goes_too_gone: each named `goes_too` mask/box checked by itself; names any part that stayed.
    3. new_appeared: did new colours, sharp foreign detail, or detected objects appear?
    4. smooth_band: is there a visible step or halo band in smooth areas along the border?
    5. outside_unchanged: did the joined picture alter unrelated objects outside the marked place?
    """
    import numpy as np
    from scipy import ndimage
    from checks import colour
    import layer_fill_check as lfc

    src = _as_rgb_u8(src_rgb)
    comp = _as_rgb_u8(comp_rgb)
    h, w = src.shape[:2]
    thing = _as_mask_bool(thing_mask, (h, w))

    # Source- and outline-only precomputations shared across candidates of the same step.
    src_lab = None
    prep_thing = None
    if _step_cache is not None:
        cbox = _cache_box if _cache_box is not None else (0, 0, w, h)
        skey = ("src_lab", cbox)
        src_lab = _step_cache.get(skey)
        if src_lab is None:
            src_lab = colour.srgb_to_lab(src, scale="byte", dtype=np.float32)
            _step_cache[skey] = src_lab
        tkey = ("old_thing", cbox)
        prep_thing = _step_cache.get(tkey)
        if prep_thing is None:
            prep_thing = _prepare_old_thing(src, thing, _src_lab=src_lab)
            _step_cache[tkey] = prep_thing
    comp_lab = colour.srgb_to_lab(comp, scale="byte", dtype=np.float32)

    # 1. Leftover piece / unchanged pixels / outline
    old = check_old_thing_gone(src, comp, thing, target_label=label, op="remove", _prepared=prep_thing, _out_lab=comp_lab)
    kept_val = round(float(lfc.kept(comp, src, thing)), 4)
    rgba = np.dstack([comp, np.full((h, w), 255, dtype=np.uint8)])
    base_facts = lfc.measure(rgba, thing, src)
    outline_val = round(float(lfc.outline(comp, thing)), 3)
    rem_share = float(old.get("remaining_share") or 0.0)
    blob_share = float(old.get("largest_blob_share") or 0.0)
    edge_step = float(base_facts.get("edge_step") or 0.0)
    edge_usual = float(base_facts.get("edge_usual") or 0.0)

    exact_unchanged = bool(thing.any() and np.array_equal(src[thing], comp[thing]))
    leftover_piece = bool(
        exact_unchanged
        or rem_share >= 0.20
        or blob_share >= 0.15
        or (rem_share >= 0.05 and kept_val > 0.025)
        or (kept_val > 0.06 and rem_share >= 0.02)
    )
    leftover_outline = (outline_val > lfc.OUTLINE) or (
        edge_step > lfc.LIMITS["edge_step"] and edge_step > lfc.LIMITS["edge_ratio"] * max(edge_usual, 1.0)
    )
    leftover_ok = not (leftover_piece or leftover_outline)

    # 2. Check every named goes_too part by itself (shadow, reflection, load, etc.)
    goes_too_checks: list[dict] = []
    goes_stayed_notes: list[str] = []
    for gidx, (gname, graw) in enumerate(goes_too_items or ()):
        gm = _as_mask_bool(graw, (h, w))
        n_g = int(gm.sum())
        if n_g < 16:
            continue
        prep_g = None
        if _step_cache is not None:
            gkey = ("old_go", _cache_box if _cache_box is not None else (0, 0, w, h), gidx)
            prep_g = _step_cache.get(gkey)
            if prep_g is None:
                prep_g = _prepare_old_thing(src, gm, _src_lab=src_lab)
                _step_cache[gkey] = prep_g
        g_old = check_old_thing_gone(src, comp, gm, target_label=gname, op="remove", _prepared=prep_g, _out_lab=comp_lab)
        g_kept = round(float(lfc.kept(comp, src, gm)), 4)
        mean_diff = float(np.mean(np.linalg.norm(comp[gm].astype(np.float32) - src[gm].astype(np.float32), axis=-1)))
        g_rem = float(g_old.get("remaining_share") or 0.0)
        g_exact = bool(np.array_equal(src[gm], comp[gm]))
        g_gone = not (
            g_exact
            or g_kept >= 0.45
            or (g_old.get("checked") and not g_old.get("gone", True) and (g_kept >= 0.04 or mean_diff < 12.0))
            or (g_rem >= 0.35 and mean_diff < 10.0)
            or mean_diff < 4.0
        )
        goes_too_checks.append({
            "name": gname,
            "kind": "mask",
            "gone": g_gone,
            "pixels": n_g,
            "remaining_share": round(g_rem, 4),
            "kept": g_kept,
            "mean_diff": round(mean_diff, 2),
        })
        if not g_gone:
            msg = f"{gname} stayed"
            if msg not in goes_stayed_notes:
                goes_stayed_notes.append(msg)
    for item in (goes_too_boxes or ()):
        b = item.get("box") if isinstance(item, dict) else item
        gname = str((item.get("name") if isinstance(item, dict) else "") or "").strip()
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        bx0, by0 = max(0, min(w, int(b[0]))), max(0, min(h, int(b[1])))
        bx1, by1 = max(0, min(w, int(b[2]))), max(0, min(h, int(b[3])))
        if bx1 <= bx0 or by1 <= by0:
            continue
        s_b = src[by0:by1, bx0:bx1].astype(np.float32)
        c_b = comp[by0:by1, bx0:bx1].astype(np.float32)
        d_b = np.linalg.norm(c_b - s_b, axis=-1)
        chg_px = int((d_b > 14.0).sum())
        chg_share = chg_px / max(1, d_b.size)
        changed = chg_px >= 12 and chg_share >= 0.015
        goes_too_checks.append({
            "name": gname,
            "kind": "box",
            "box": [bx0, by0, bx1, by1],
            "gone": None,
            "changed": changed,
            "changed_pixels": chg_px,
            "changed_share": round(chg_share, 4),
        })
        if not changed:
            msg = (
                f"No clear change in the box for {gname}"
                if gname
                else f"No clear change in the box {[bx0, by0, bx1, by1]}"
            )
            if msg not in goes_stayed_notes:
                goes_stayed_notes.append(msg)

    # 3. Did anything new appear? (new colours, excessive detail vs local+global surround, SIFT points, optional SAM3)
    pts = int(lfc.points(comp, thing))
    new_colour = float(base_facts.get("new_colour") or 0.0)
    raw_detail = float(base_facts.get("detail") or 0.0)
    ring_r = max(18, int(round(0.05 * min(h, w))))
    if _step_cache is not None:
        rkey = ("local_ring", _cache_box if _cache_box is not None else (0, 0, w, h))
        ring_prep = _step_cache.get(rkey)
        if ring_prep is None:
            lr = ndimage.binary_dilation(thing, iterations=ring_r) & ~ndimage.binary_dilation(thing, iterations=3)
            ring_prep = (lr, int(lr.sum()), lfc._inner(thing, 6) if int(lr.sum()) >= 64 else None)
            _step_cache[rkey] = ring_prep
        local_ring, local_ring_n, inner_thing_6 = ring_prep
    else:
        local_ring = ndimage.binary_dilation(thing, iterations=ring_r) & ~ndimage.binary_dilation(thing, iterations=3)
        local_ring_n = int(local_ring.sum())
        inner_thing_6 = lfc._inner(thing, 6) if local_ring_n >= 64 else None
    if local_ring_n >= 64:
        edges_L = lfc._edges(lfc._lab(comp)[..., 0])
        ring_p90 = max(float(np.percentile(edges_L[local_ring], 90)), lfc.FLAT_EDGE)
        hole_p90 = float(np.percentile(edges_L[inner_thing_6], 90))
        local_detail = round(hole_p90 / ring_p90, 2)
        detail = min(raw_detail, local_detail)
    else:
        detail = raw_detail
    found = list(look_found or [])
    new_ok = (new_colour <= 0.30) and (detail <= 2.8) and (len(found) == 0)

    # 4. Is there a visible tone cut along the join's own border (excluding staying foreground edges)?
    band = _check_smooth_band(src, comp, soft_mask_u8, ignore_mask=ignore_border, _src_lab=src_lab, _comp_lab=comp_lab)

    # 5. Did the JOINED picture change unrelated objects far outside the marked place?
    expected_mask = thing | _as_mask_bool(goes_too, (h, w)) if goes_too is not None else thing.copy()
    for item in (goes_too_boxes or ()):
        b = item.get("box") if isinstance(item, dict) else item
        if isinstance(b, (list, tuple)) and len(b) == 4:
            expected_mask[max(0, int(b[1])):min(h, int(b[3])), max(0, int(b[0])):min(w, int(b[2]))] = True
    outside_chk = _check_outside_changes(src, comp, expected_mask, valid_mask=valid_mask, _step_cache=_step_cache)

    issues = []
    if leftover_piece:
        issues.append("leftover_piece")
    if leftover_outline:
        issues.append("leftover_outline")
    issues.extend(goes_stayed_notes)
    if new_colour > 0.30:
        issues.append("new_colours")
    if detail > 2.8:
        issues.append("new_object_detail")
    if found:
        issues.append("new_object_found")
    if not band["ok"]:
        issues.append("visible_band")
    if not outside_chk["ok"]:
        issues.append("changed_outside")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "points": pts,
        "findings": {
            "thing_gone": {
                "ok": not leftover_piece,
                "remaining_share": rem_share,
                "largest_blob_share": blob_share,
                "kept": kept_val,
            },
            "leftover": {
                "ok": leftover_ok,
                "leftover_piece": leftover_piece,
                "leftover_outline": leftover_outline,
                "outline": outline_val,
                "edge_step": edge_step,
                "edge_usual": edge_usual,
            },
            **({"goes_too_gone": goes_too_checks} if goes_too_checks else {}),
            "new_appeared": {
                "ok": new_ok,
                "new_colour": new_colour,
                "detail": detail,
                "points": pts,
                "busy": 1.0,
                "found": found,
            },
            "smooth_band": band,
            "outside_unchanged": outside_chk,
        },
    }


def _apply_cross_candidate_busy(candidates: list[dict]) -> None:
    """Compare SIFT feature point counts across candidates of the same place: a candidate far busier than a clean one added something."""
    import layer_fill_check as lfc

    clean_pts = [
        c["findings"]["new_appeared"]["points"]
        for c in candidates
        if c["findings"]["leftover"]["ok"]
        and c["findings"]["new_appeared"]["detail"] >= lfc.PLAIN
    ]
    if not clean_pts:
        return
    base = max(min(clean_pts), lfc.BUSY_FROM)
    for c in candidates:
        busy = round(c["findings"]["new_appeared"]["points"] / base, 2)
        c["findings"]["new_appeared"]["busy"] = busy
        if busy > lfc.BUSY:
            c["findings"]["new_appeared"]["ok"] = False
            if "added_things" not in c["issues"]:
                c["issues"].append("added_things")
            c["passed"] = False


# -- Part C: belongs proposal & positive replacement prompt (solves coat / garment case) -------------

def propose_belongs(thing_mask, thing_name: str, elements=None) -> list[str]:
    """Read parts and effects attributed to the target by the finder."""
    proposed: list[str] = []
    claimed = set()
    if elements:
        norm_name = " ".join(thing_name.casefold().replace("_", " ").split())
        for row in elements:
            role = str(row.get("role") or "")
            name = str(row.get("name") or "").replace("_", " ").strip()
            caster = " ".join(str(row.get("caster") or "").casefold().replace("_", " ").split())
            if caster == norm_name:
                if role in ("shadow", "reflection"):
                    claimed.add(role)
                    label = name or f"its {role}"
                    if label not in proposed:
                        proposed.append(label)
                elif role == "part" and name and name.casefold() != norm_name and name not in proposed:
                    proposed.append(name)
    if "shadow" not in claimed:
        proposed.append("its cast shadow")
    if "reflection" not in claimed:
        proposed.append("its reflection, if present")
    return proposed


_DETERMINERS = frozenset("the a an its his her their my our your all this that these those one two three some both every each "
                         "der die das den dem des ein eine einen einem einer eines le la les un une du el los las una unos unas il lo gli i".split())


def _with_article(phrase: str) -> str:
    """`phrase` with "the" before it, unless it has an article or is written in another script."""
    clean = " ".join(str(phrase or "").strip().split())
    first = clean.casefold().replace("’", "'").split(" ")[0]
    if not first or first[0] > "\u024f" or first in _DETERMINERS or first.startswith(("l'", "d'", "un'", "dell'", "all'")):
        return clean
    return f"the {clean}"


_SHADOW_WORDS = frozenset("the a its his her their own cast shadow on ground floor".split())


def _join_phrases(phrases: list[str]) -> str:
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return f"{', '.join(phrases[:-1])}, and {phrases[-1]}"


def build_fill_prompt(
    thing_name: str,
    belongs=None,
    behind: str | None = None,
    *,
    stands_on: str | None = None,
    extra_words: str | None = None,
    neighbours=None,
    goes_too=None,
    remove_belongs=None,
) -> str:
    """Name the whole thing and its shadow, what goes with it and what stays."""
    clean_thing = " ".join(str(thing_name or "marked thing").strip().split())
    raw_go = [*_clean_prompt_phrases(remove_belongs), *_clean_prompt_phrases(goes_too)]
    go_list: list[str] = []
    seen_go: set[str] = set()
    for g in raw_go:
        phrase = _with_article(g)
        norm_g = phrase.casefold().removeprefix("the ").removeprefix("a ").removeprefix("an ").strip()
        if "shadow" in norm_g.split() and _SHADOW_WORDS.issuperset(norm_g.split()):      # said already
            continue
        if norm_g and norm_g not in seen_go:
            seen_go.add(norm_g)
            go_list.append(phrase)
    nb_list = [_with_article(n) for n in _clean_prompt_phrases(neighbours)]

    head = _with_article(clean_thing)
    place = f" from {_with_article(stands_on)}" if stands_on and str(stands_on).strip() else ""
    behind_clean = " ".join(str(behind or "").split()).rstrip(".")
    reveal = (
        f", revealing and continuing {behind_clean} seamlessly with matching lighting, perspective, and surface texture"
        if behind_clean else ""
    )
    prompt = f"Remove {head} and its shadow{place}{reveal}."
    if go_list:
        prompt += f" Also remove {_join_phrases(go_list)}."
    if nb_list:
        if len(nb_list) == 1:
            prompt += (
                f" Keep {nb_list[0]} exactly as it is, and complete any part of it that was covered by {head}, "
                "including anything it holds or thin parts crossing the scene."
            )
        else:
            prompt += (
                f" Keep {_join_phrases(nb_list)} exactly as they are, and complete any parts of them that were covered by {head}, "
                "including anything they hold or thin parts crossing the scene."
            )
    if behind_clean or nb_list:
        prompt += " Keep the rest of the picture identical."
    if extra_words and str(extra_words).strip():
        prompt = f"{prompt} {str(extra_words).strip()}"
    return prompt


def _find_touching_stays(hole_mask, nb_items, nb_names) -> list[str]:
    """The caller's names of the staying items whose outline touches or borders `hole_mask`."""
    import numpy as np
    from scipy import ndimage

    if not nb_items or hole_mask is None or not np.any(hole_mask):
        return []
    near = ndimage.binary_dilation(hole_mask, iterations=4)
    labels = [label for label, mask in nb_items if (near & (np.asarray(mask) > 0)).any()]
    return [name for name in nb_names if any(label == name or label.startswith((f"{name} #", f"{name} (")) for label in labels)]


def paint_removal_hole(src_rgb, thing_mask, *, goes_mask=None, stays_mask=None, protect=None):
    """Mark each target separately, keeping stays and protection out of the mark."""
    import numpy as np
    from scipy import ndimage

    h, w = src_rgb.shape[:2]
    hole = np.zeros((h, w), dtype=bool)
    labels, _ = ndimage.label(thing_mask)
    for bounds in ndimage.find_objects(labels):
        y, x = bounds
        margin = max(4, min(14, round(0.12 * min(y.stop-y.start, x.stop-x.start))))
        hole[max(0, y.start-margin):y.stop+margin, max(0, x.start-margin):x.stop+margin] = True
    if goes_mask is not None:
        hole |= goes_mask
    locked = np.zeros_like(hole)
    if stays_mask is not None:
        locked |= np.asarray(stays_mask) > 0
    if protect is not None:
        locked |= protect
    hole &= ~locked
    marked = src_rgb.copy()
    labels, count = ndimage.label(hole)
    for component in range(1, count + 1):
        part = labels == component
        edge = ndimage.binary_dilation(part) & ~hole & ~locked
        known = edge if edge.any() else ~hole
        marked[part] = np.rint(src_rgb[known if known.any() else part].mean(axis=0)).astype(np.uint8)
    return marked, hole


PAINT = 150, 140        # HSV saturation and value of the marker as models repaint it; softer or darker may be of the scene
FULL = 200, 200         # the same of the marker at full strength
SEEN = 250              # px of a patch the eye sees at once in a picture of 1024 px, growing with its longer side
TINTED, TRACE = 50, 8   # brightest less darkest channel of a tint, not of a warm shadow; a joined patch of so many px counts
_HOLE_COLOURS = (
    ("bright magenta", (255, 0, 255)),
    ("bright cyan", (0, 255, 255)),
    ("bright lime green", (0, 255, 0)),
)


def _remaining_hole_colour(source, draft, hole, colour, picture=None):
    """Separate the marker from colours that could belong to the scene. A model repaints it a little off its colour, so a
    patch of its hue as strong as paint counts too. The strict note stands only where the whole source `picture` holds
    nearly nothing of the hue, pale or dark: otherwise the patch may be a thing of the scene."""
    import cv2
    import numpy as np
    from scipy import ndimage

    hue = int(cv2.cvtColor(np.array([[colour]], dtype=np.uint8), cv2.COLOR_RGB2HSV)[0, 0, 0])
    picture = source if picture is None else picture
    size = np.count_nonzero(hole)
    threshold = max(4, int(min(size * .01, SEEN * max(picture.shape[:2]) / 1024)))

    def of_hue(hsv, reach):
        distance = np.abs(hsv[..., 0].astype(np.int16) - hue)
        return np.minimum(distance, 180 - distance) <= reach

    def looks_marked(rgb, strong=50, bright=40):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        return of_hue(hsv, 15) & (hsv[..., 1] >= strong) & (hsv[..., 2] >= bright)

    def largest(region):
        labels, count = ndimage.label(region)
        return int(np.bincount(labels.ravel())[1:].max()) if count else 0

    found = largest(hole & looks_marked(draft, *PAINT))
    if found < threshold:
        found = np.count_nonzero(hole & looks_marked(draft, *FULL)) if size < 100 else 0
    if found and largest(of_hue(cv2.cvtColor(picture, cv2.COLOR_RGB2HSV), 20) & (np.ptp(picture, axis=2) >= TINTED)) < TRACE:
        return "hole_colour_remains", int(found)
    found = max(int(found), largest(hole & looks_marked(draft)))
    if found >= threshold or size < 100 and np.any(hole & looks_marked(draft, *FULL)):
        return "possible_hole_colour_remains", found
    return None, 0


def _colour_removal_hole(src, hole):
    """Use the least common of three saturated marking hues near the hole."""
    import numpy as np
    from scipy import ndimage

    edge = ndimage.binary_dilation(hole) & ~hole
    samples = src[edge].astype(np.int16)
    name, rgb = min(_HOLE_COLOURS, key=lambda entry: int(
        np.count_nonzero(np.max(np.abs(samples - entry[1]), axis=1) < 115)
    ))
    marked = src.copy()
    marked[hole] = rgb
    return marked, name



def _saved_hole_marker(src, target, goes_mask, goes_boxes, stays, protect):
    import numpy as np

    shape = src.shape[:2]
    goes = _as_mask_bool(goes_mask, shape) if goes_mask is not None else np.zeros(shape, bool)
    for item in goes_boxes:
        x0, y0, x1, y1 = item["box"]
        goes[y0:y1, x0:x1] = True
    _, painted = paint_removal_hole(src, target, goes_mask=goes, stays_mask=stays, protect=protect)
    return _colour_removal_hole(src, painted)[0], painted


def build_hole_fill_prompt(
    behind: str | None = None,
    *,
    stands_on: str | None = None,
    extra_words: str | None = None,
    neighbours=None,
    touching_stays=None,
    mark_colour=None,
) -> str:
    """Build a hole-fill prompt that fills with `<behind>` first, then names covered staying items to complete."""
    nb_list = [_with_article(n) for n in _clean_prompt_phrases(neighbours)]
    touch_list = [_with_article(n) for n in _clean_prompt_phrases(touching_stays)]

    behind_clean = " ".join(str(behind).strip().split()) if behind and str(behind).strip() else ""
    base_clean = " ".join(str(stands_on).strip().split()) if stands_on and str(stands_on).strip() else ""
    base_clause = f", restoring the surface at {base_clean}," if base_clean else ""
    fill_desc = behind_clean if behind_clean else "the uninterrupted background surface, pattern, and lighting"

    comp_clause = ""
    if touch_list:
        comp_clause = (
            f" Complete the covered edge and hidden part of {_join_phrases(touch_list)} where it meets the hole."
        )

    keep_clause = ""
    if nb_list:
        if len(nb_list) == 1:
            keep_clause = (
                f" Keep {nb_list[0]} exactly as it is, including anything it holds or thin parts crossing the hole."
            )
        else:
            keep_clause = (
                f" Keep {_join_phrases(nb_list)} exactly as they are, including anything they hold or thin parts crossing the hole."
            )

    if mark_colour:
        lead = f"The flat {mark_colour} area is a hole in the picture. Fill the whole {mark_colour} hole with"
        no_mark = f"No {mark_colour} is left anywhere."
    else:
        lead = "The flat solid painted-over area is a hole in the picture. Fill that whole flat blank hole with"
        no_mark = "No flat blank patch is left anywhere."
    prompt = (
        f"{lead} {fill_desc}{base_clause}, seamlessly matching the lighting, perspective, and surface texture "
        f"of the surrounding picture, with no new person or extra object added in the hole."
        f"{comp_clause}{keep_clause} {no_mark} Keep everything outside the hole identical."
    )
    if extra_words and str(extra_words).strip():
        prompt = f"{prompt} {str(extra_words).strip()}"
    return prompt


def tight_crop_box(
    mask,
    shape: tuple[int, int],
    *,
    margin_frac: float = TIGHT_MARGIN_FRAC,
    min_margin: int = TIGHT_MIN_MARGIN_PX,
    min_span_frac: float = TIGHT_MIN_SPAN_FRAC,
    target_pixels: int = TIGHT_TARGET_PIXELS,
    behind_mask=None,
    elements=None,
    goes_too=None,
    neighbour_masks=None,
    skip_large=False,
) -> tuple[tuple[int, int, int, int] | None, tuple[int, int] | None]:
    """Tight cut around `mask` (and `goes_too`) with enough surrounding context so the thing behind keeps its pattern & colours.

    Never ends a crop border through a neighbour's body or face: expands the border outside every
    bisected neighbour, or returns `(None, None)` (skip tight cut) when neighbours fill too much of the frame.
    """
    import numpy as np
    from scipy import ndimage

    h, w = shape
    tmask = np.asarray(mask, dtype=bool)
    if goes_too is not None:
        gmask = _as_mask_bool(goes_too, (h, w))
        if gmask.any():
            tmask = tmask | gmask
    ys, xs = np.nonzero(tmask)
    if len(ys) == 0:
        box = (0, 0, w, h)
    else:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        mx = max(min_margin, int(round(bw * margin_frac)))
        my = max(min_margin, int(round(bh * margin_frac)))

        # Desired span: at least thing + 2*margin AND at least min_span_frac of canvas so continuing objects are visible
        want_w = min(w, max(bw + 2 * mx, int(round(w * min_span_frac))))
        want_h = min(h, max(bh + 2 * my, int(round(h * min_span_frac))))

        # Center on thing, then shift inward if clamped against a canvas edge (never starve the inward side!)
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        cx0 = max(0, min(w - want_w, cx - want_w // 2))
        cy0 = max(0, min(h - want_h, cy - want_h // 2))
        cx1, cy1 = cx0 + want_w, cy0 + want_h

        # If a behind_mask or touching element is supplied, include enough of it to show its pattern/colours
        extra_masks = []
        if behind_mask is not None:
            bm = _as_mask_bool(behind_mask, (h, w))
            if bm.any():
                extra_masks.append(bm)
        elif elements:
            near = ndimage.binary_dilation(tmask, iterations=max(6, round(0.015 * min(h, w))))
            for row in elements:
                if row.get("role") in ("shadow", "reflection"):
                    continue
                rm = row.get("mask")
                if rm is None:
                    continue
                rb = np.asarray(rm) > 0.5
                if rb.shape == (h, w) and (rb & near).any() and float((rb & tmask).sum()) / max(1, int(rb.sum())) < 0.7:
                    extra_masks.append(rb)
        for bm in extra_masks:
            bys, bxs = np.nonzero(bm)
            if len(bys):
                # Include up to 60% of the touching behind element's span toward its center
                bx0, bx1 = int(bxs.min()), int(bxs.max()) + 1
                by0, by1 = int(bys.min()), int(bys.max()) + 1
                cx0 = min(cx0, max(0, int(round(0.65 * bx0 + 0.35 * x0))))
                cx1 = max(cx1, min(w, int(round(0.65 * bx1 + 0.35 * x1))))
                cy0 = min(cy0, max(0, int(round(0.65 * by0 + 0.35 * y0))))
                cy1 = max(cy1, min(h, int(round(0.65 * by1 + 0.35 * y1))))

        # Never slice across a neighbour's body or face: expand crop borders outside every bisected neighbour.
        nb_guard_masks = []
        for nm in (neighbour_masks or ()):
            nb = _as_mask_bool(nm, (h, w))
            if nb.any():
                nb_guard_masks.append(nb)
        if nb_guard_masks:
            nb_pad = max(16, int(round(0.02 * min(h, w))))
            expanded_for_nb = False
            for _ in range(len(nb_guard_masks) + 1):
                changed = False
                for nb in nb_guard_masks:
                    in_crop = nb[cy0:cy1, cx0:cx1]
                    n_in = int(in_crop.sum())
                    n_tot = int(nb.sum())
                    if n_in > 0 and n_in < n_tot:
                        nys, nxs = np.nonzero(nb)
                        nx0 = max(0, int(nxs.min()) - nb_pad)
                        nx1 = min(w, int(nxs.max()) + 1 + nb_pad)
                        ny0 = max(0, int(nys.min()) - nb_pad)
                        ny1 = min(h, int(nys.max()) + 1 + nb_pad)
                        if nx0 < cx0 or nx1 > cx1 or ny0 < cy0 or ny1 > cy1:
                            cx0, cx1 = min(cx0, nx0), max(cx1, nx1)
                            cy0, cy1 = min(cy0, ny0), max(cy1, ny1)
                            changed = True
                            expanded_for_nb = True
                if not changed:
                    break
        if nb_guard_masks or skip_large:
            area_frac = float((cx1 - cx0) * (cy1 - cy0)) / max(1.0, float(w * h))
            if area_frac >= 0.78 or ((cx1 - cx0) >= 0.88 * w and (cy1 - cy0) >= 0.88 * h):
                return None, None

        box = (int(cx0), int(cy0), int(cx1), int(cy1))

    cw, ch = box[2] - box[0], box[3] - box[1]
    scale = math.sqrt(float(target_pixels) / max(1.0, float(cw * ch)))
    scale = max(0.5, min(2.2, scale))
    ww = max(256, int(round(cw * scale / 16.0)) * 16)
    wh = max(256, int(round(ch * scale / 16.0)) * 16)
    return box, (ww, wh)


def _paste_crop(src_rgb, crop_rgb, box: tuple[int, int, int, int], *, pixel_art: bool = False):
    import numpy as np
    from PIL import Image

    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    resized = np.asarray(Image.fromarray(crop_rgb).resize((cw, ch), resample), dtype=np.uint8)
    full = src_rgb.copy()
    full[y0:y1, x0:x1] = resized
    return full


def _is_own_diffusion_recipe(recipe: dict | None) -> bool:
    """True when `recipe` names a known non-Klein checkpoint (e.g. SDXL / Flux) to use for fill."""
    if not isinstance(recipe, dict):
        return False
    family = str(recipe.get("family") or "").lower()
    return family in ("sdxl", "flux") and bool(recipe.get("checkpoint")) and not recipe.get("stand_in", False)


def _local_weight_bytes(home: Path, rel_path: str) -> int | None:
    import paths as art_paths

    try:
        p = art_paths.loader_path(home, f"comfyui/models/{rel_path}")
        if p.is_file():
            return int(p.stat().st_size)
    except (OSError, ValueError):
        pass
    return None


def own_followup_info(recipe: dict | None, *, home=None, locks=None) -> dict | None:
    """Memory and dependency facts for the optional own-model follow-up graph/step, or None if none applies."""
    if not _is_own_diffusion_recipe(recipe):
        return None
    import capacity
    import lease_ram
    import model_profiles as profiles
    import model_registry
    import paths as art_paths
    import residency
    import source_recipe
    import supplied_graph

    home_p = Path(home or art_paths.resolve_runtime_home())
    if locks is None:
        locks = model_registry.load_locks(art_paths.code_root / "workflows/artpipe")
    family = str(recipe.get("family") or "").lower()
    weights: dict[str, int] = {}
    problems: list[str] = []
    vram_mib: int | None = None
    ram_mib: int | None = None

    if family == "flux":
        graph = source_recipe.graph(
            recipe, positive="background", negative="", seed=0, size=(1024, 1024),
            image="in.png", denoise=OWN_REFINE_DENOISE,
        )
        models = supplied_graph.models(graph)
        rows, probs = supplied_graph.pinned(models, locks)
        problems.extend(probs)
        for row in rows:
            if row.get("bytes"):
                weights[residency.canonical(row["path"])] = int(row["bytes"])
        for item in models:
            name = item.get("file") or ""
            if not name or any(k.endswith("/" + name) for k in weights):
                continue
            for base in (home_p / "models", home_p / "comfyui/models"):
                if not base.is_dir():
                    continue
                found = next((p for p in base.glob("*/" + name) if p.is_file()), None)
                if found is not None:
                    rel = found.relative_to(base).as_posix()
                    weights[residency.canonical(f"comfyui/models/{rel}")] = int(found.stat().st_size)
                    break
        weights_mib = (sum(weights.values()) + 2**20 - 1) // 2**20 if weights else 0
        vram_mib = weights_mib or None
        ram_mib = lease_ram.reservation({"resources": {"vram_mib": vram_mib or 0}, "weights": weights})
    else:
        own_step: dict = {"id": "own", "kind": "repaint", "engine": "sdxl",
                          "input": "in.png", "mask": "mask.png", "prompt": "background"}
        if recipe.get("profile") and recipe["profile"] != "sdxl":
            own_step["model"] = recipe["profile"]
        elif recipe.get("checkpoint") and recipe["checkpoint"] != source_recipe.STOCK:
            own_step["checkpoint"] = recipe["checkpoint"]
        if recipe.get("loras"):
            own_step["loras"] = [{"file": x.get("file", x.get("name")), "weight": float(x.get("weight", 1.0))}
                                 for x in recipe["loras"]]
        selected = profiles.selected([own_step])
        for prof in selected.values():
            weights.update(residency.weights(prof, locks))
        if own_step.get("checkpoint"):
            if sz := _local_weight_bytes(home_p, f"checkpoints/{own_step['checkpoint']}"):
                weights[residency.canonical(f"comfyui/models/checkpoints/{own_step['checkpoint']}")] = sz
        for lora in own_step.get("loras") or ():
            if lora.get("file"):
                if sz := _local_weight_bytes(home_p, f"loras/{lora['file']}"):
                    weights[residency.canonical(f"comfyui/models/loras/{lora['file']}")] = sz
        costs = capacity.selections([own_step], locks, selected)
        for cost, budget in costs:
            nv = budget.get("min_vram_mib", cost.get("vram_mib"))
            nr = budget.get("min_ram_mib", cost.get("ram_mib"))
            if nv is not None:
                vram_mib = max(vram_mib or 0, int(nv))
            if nr is not None:
                ram_mib = max(ram_mib or 0, int(nr))
        weights_mib = (sum(weights.values()) + 2**20 - 1) // 2**20 if weights else 0
        if vram_mib is None and weights_mib:
            vram_mib = weights_mib
        if weights_mib:
            ram_mib = max(ram_mib or 0, weights_mib + 2048)
        if ram_mib is None:
            ram_mib = lease_ram.reservation({"resources": {"vram_mib": vram_mib or 0}, "weights": weights})

    ram_file_mib = lease_ram.file_mib({"weights": weights}, ram_mib) if ram_mib else 0
    return {
        "family": family,
        "checkpoint": recipe.get("checkpoint"),
        "vram_mib": vram_mib,
        "ram_mib": ram_mib,
        "ram_file_mib": ram_file_mib,
        "weights": weights,
        "drafts": 4,
        "problems": problems,
    }


def own_followup_fit(info: dict | None, *, host=None, home=None, peers=None, comfy_cache_mib=None) -> tuple[bool, str | None]:
    """Check whether the optional own-model follow-up fits on this machine at this moment."""
    if not info:
        return False, "no own-model follow-up"
    if info.get("problems"):
        parts = [f"{p.get('file')}: {p.get('cause')}" if isinstance(p, dict) else str(p) for p in info["problems"]]
        return False, "; ".join(parts)

    import broker
    import comfy_server
    import gpu_cards
    import host_info
    import paths as art_paths

    home_p = Path(home or art_paths.resolve_runtime_home())
    if host is not None:
        device = (host.get("device_resolution") or {}).get("device") or {}
        total_vram = device.get("vram_mib")
        ram_total = host.get("ram_mib")
        free_ram = host.get("ram_available_mib")
    else:
        total_vram = None
        ram_total = host_info._physical_ram_mib()
        free_ram = host_info._physical_ram_mib(available=True)

    reclaim_ram = 0
    if isinstance(comfy_cache_mib, dict):
        reclaim_ram = int(comfy_cache_mib.get("ram") or 0)
    elif comfy_cache_mib is None and host is None:
        try:
            reclaim_ram = int(comfy_server.releasable_ram_mib() or 0)
        except Exception:  # noqa: BLE001
            reclaim_ram = 0

    vram_mib = info.get("vram_mib")
    need_ram = info.get("ram_mib")
    if vram_mib and total_vram is not None and ram_total is not None and vram_mib > total_vram + ram_total:
        return False, f"needs {vram_mib} MiB of GPU plus main memory, only {total_vram + ram_total} MiB installed"
    if need_ram:
        if ram_total is not None and need_ram > ram_total:
            return False, f"needs {need_ram} MiB of main RAM, only {ram_total} MiB installed"
        if free_ram is not None and free_ram + reclaim_ram < need_ram:
            return False, f"needs {need_ram} MiB of main RAM, only {free_ram} MiB available"

    if peers is None and host is None:
        peers = broker.Broker.ram_peers(home_p)
    if peers and need_ram:
        card = broker.Broker._card(gpu_cards.folder(home_p))
        job = {"resources": {"ram_mib": need_ram, "vram_mib": vram_mib or 0,
                             "ram_file_mib": info.get("ram_file_mib", 0)},
               "weights": info.get("weights") or {}}
        if reason := broker.Broker.ram_wait(job, peers, card=card, home=home_p,
                                            releasable=lambda short: reclaim_ram >= short):
            return False, reason
    return True, None


def _own_model_prompt(recipe: dict, behind: str | None) -> tuple[str, str]:
    """Build positive/negative prompts for the picture's own checkpoint (style + behind, no removed subject)."""
    parts = recipe.get("parts") or {}
    style = [s for s in parts.get("style") or () if s]
    scene = [s for s in parts.get("scene") or () if s]
    chunks = []
    if behind and str(behind).strip():
        chunks.append(str(behind).strip())
    chunks.extend(scene)
    chunks.extend(style)
    if not chunks:
        chunks.append("seamless continuing background surface")
    pos = ", ".join(dict.fromkeys(chunks))
    neg = str(recipe.get("negative") or "blurry, watermark, text, artifacts, seams")
    return pos, neg


def _build_own_step(
    sid: str,
    rgb,
    hole_mask,
    recipe: dict,
    behind: str | None,
    seed: int,
    denoise: float,
    stage: Path,
    box: tuple[int, int, int, int] | None = None,
) -> dict:
    """Build a step using the picture's own checkpoint, LoRAs, sampler, and cfg.

    For SDXL-family recipes uses Artpipe's native `repaint` (`inpaint_latent="noise_mask"`) so both
    shipped checkpoints and fetched LoRAs work seamlessly without unpinned-graph rejections; for Flux
    recipes uses `source_recipe.graph` (`comfygraph`).
    """
    import numpy as np
    from PIL import Image
    import source_recipe

    h, w = rgb.shape[:2]
    pos, neg = _own_model_prompt(recipe, behind)
    family = str(recipe.get("family") or "").lower()

    if family == "sdxl":
        in_png = stage / f"{sid}_in.png"
        mk_png = stage / f"{sid}_mask.png"
        Image.fromarray(rgb).save(in_png)
        Image.fromarray(hole_mask.astype(np.uint8) * 255).save(mk_png)
        step = {
            "id": sid,
            "kind": "repaint",
            "engine": "sdxl",
            "input": str(in_png),
            "mask": str(mk_png),
            "prompt": pos,
            "negative": neg,
            "steps": int(recipe.get("steps") or 28),
            "cfg": float(recipe.get("cfg") or 6.0),
            "sampler": str(recipe.get("sampler") or "dpmpp_2m"),
            "scheduler": str(recipe.get("scheduler") or "karras"),
            "inpaint_latent": "noise_mask",
            "strength": float(denoise),
            "context": 4.0 if box is None else 0.5,
            "feather": 6,
            "differential": 0,
            "seed": int(seed),
        }
        if recipe.get("profile") and recipe["profile"] != "sdxl":
            step["model"] = recipe["profile"]
        elif recipe.get("checkpoint") and recipe["checkpoint"] != source_recipe.STOCK:
            step["checkpoint"] = recipe["checkpoint"]
        if recipe.get("loras"):
            step["loras"] = [{"file": x.get("file", x.get("name")), "weight": float(x.get("weight", 1.0))}
                             for x in recipe["loras"]]
        return step

    if family == "flux":
        in_png = stage / f"{sid}_in.png"
        mk_png = stage / f"{sid}_mask.png"
        Image.fromarray(rgb).save(in_png)
        Image.fromarray(hole_mask.astype(np.uint8) * 255).save(mk_png)
        step = {
            "id": sid,
            "kind": "repaint",
            "engine": "flux1",
            "input": str(in_png),
            "mask": str(mk_png),
            "prompt": pos,
            "steps": int(recipe.get("steps") or 28),
            "cfg": 1.0,
            "guidance": float(recipe.get("cfg") or 3.5),
            "sampler": str(recipe.get("sampler") or "euler"),
            "scheduler": str(recipe.get("scheduler") or "simple"),
            "inpaint_latent": "noise_mask",
            "strength": float(denoise),
            "context": 4.0 if box is None else 0.5,
            "feather": 6,
            "differential": 0,
            "seed": int(seed),
        }
        if recipe.get("checkpoint"):
            step["checkpoint"] = recipe["checkpoint"]
        if recipe.get("loras"):
            step["loras"] = [{"file": x.get("file", x.get("name")), "weight": float(x.get("weight", 1.0))}
                             for x in recipe["loras"]]
        return step

    x0, y0, x1, y1 = box or (0, 0, w, h)
    cw, ch = x1 - x0, y1 - y0
    scale = min(1.5, math.sqrt(float(TIGHT_TARGET_PIXELS) / max(1.0, float(cw * ch))))
    sw = max(256, int(round(cw * scale / 32.0)) * 32)
    sh = max(256, int(round(ch * scale / 32.0)) * 32)

    im = Image.fromarray(rgb[y0:y1, x0:x1]).resize((sw, sh), Image.Resampling.LANCZOS)
    alpha = Image.fromarray(255 - hole_mask[y0:y1, x0:x1].astype(np.uint8) * 255).resize(
        (sw, sh), Image.Resampling.BILINEAR
    )
    im.putalpha(alpha)
    png = stage / f"{sid}_in.png"
    doc = stage / f"{sid}_graph.json"
    im.save(png)

    graph = source_recipe.graph(recipe, positive=pos, negative=neg, seed=int(seed), size=(sw, sh),
                                image=png.name, denoise=float(denoise))
    doc.write_text(json.dumps(graph), encoding="utf-8")
    save_id = next(k for k, n in graph.items() if n.get("class_type") == "SaveImage")
    return {
        "id": sid,
        "kind": "comfygraph",
        "graph": str(doc),
        "files": [str(png)],
        "set": {"1.image": {"file": 0}},
        "save": {"layered.png": save_id},
        "seed": int(seed),
    }


def resolve_own_recipe(source_path, own_model=None) -> dict | None:
    """Resolve an SDXL/Flux own-model recipe from an explicit caller `own_model` or the picture's provenance.

    Returns `None` when `own_model is False` or when the picture's model is unknown and no caller model is named.
    """
    if own_model is False:
        return None
    if isinstance(own_model, dict):
        return own_model if _is_own_diffusion_recipe(own_model) else None
    if isinstance(own_model, str) and own_model.strip():
        name = own_model.strip()
        import model_profiles as profiles
        import source_recipe

        low = name.casefold()
        if low.endswith(".safetensors"):
            return {"family": "sdxl", "checkpoint": name, "steps": 28, "cfg": 6.0,
                    "sampler": "dpmpp_2m", "scheduler": "karras"}
        profs = profiles.profiles() if hasattr(profiles, "profiles") else {}
        if name in profs:
            prof = profs[name]
            fam = str(prof.get("engine") or prof.get("family") or "").lower()
            ckpt = prof.get("checkpoint") or (prof.get("weights") or {}).get("checkpoint") or source_recipe.STOCK
            if fam in ("sdxl", "flux") and ckpt:
                return {
                    "family": fam,
                    "profile": name,
                    "checkpoint": ckpt,
                    "steps": int(prof.get("steps") or 28),
                    "cfg": float(prof.get("cfg") or 6.0),
                    "sampler": str(prof.get("sampler") or "dpmpp_2m"),
                    "scheduler": str(prof.get("scheduler") or "karras"),
                }
        if low in ("sdxl", "pony", "illustrious", "noobai"):
            return {"family": "sdxl", "profile": low, "checkpoint": source_recipe.STOCK,
                    "steps": 28, "cfg": 6.0, "sampler": "dpmpp_2m", "scheduler": "karras"}
        raise ValueError(f"own_model '{name}' is not a known SDXL/Flux profile or .safetensors checkpoint")
    if source_path is None:
        return None
    import source_recipe

    recipe = source_recipe.from_image(source_path, online=False)
    return recipe if _is_own_diffusion_recipe(recipe) else None


def run_own_light_pass(
    joined_rgb,
    hole_mask,
    *,
    recipe: dict | None,
    prompt: str | None,
    seed: int,
    stage: Path,
    sid: str = "edit_own",
    box: tuple[int, int, int, int] | None = None,
    denoise: float = OWN_REFINE_DENOISE,
    runner=None,
    priority: int = 3,
) -> tuple[Any | None, dict]:
    """Run the shared own-model light pass (`_build_own_step`) for removal, replace, or add.

    Returns `(own_rgb_or_None, info_dict)`.
    """
    if not _is_own_diffusion_recipe(recipe):
        return None, {"used": False, "reason": "picture model not known"}
    if runner is None:
        try:
            info = own_followup_info(recipe)
            if info is not None:
                fits, why = own_followup_fit(info)
                if not fits:
                    return None, {
                        "used": False,
                        "skipped": True,
                        "checkpoint": recipe.get("checkpoint"),
                        "reason": why or "does not fit on this machine",
                    }
        except Exception as exc:  # noqa: BLE001
            return None, {
                "used": False,
                "skipped": True,
                "checkpoint": recipe.get("checkpoint"),
                "reason": str(exc)[:200],
            }
    import numpy as np
    from PIL import Image

    work = Path(stage)
    work.mkdir(parents=True, exist_ok=True)
    step = _build_own_step(
        sid, joined_rgb, hole_mask, recipe, prompt, int(seed), float(denoise), work, box=box,
    )
    run_fn = runner or (lambda steps, sd: _default_runner(steps, sd, priority=priority))
    try:
        rep, dirs = run_fn([step], int(seed))
    except Exception as exc:  # noqa: BLE001
        return None, {
            "used": False,
            "skipped": True,
            "checkpoint": recipe.get("checkpoint"),
            "reason": str(exc)[:200],
        }
    d = Path(dirs.get(sid, "/nonexistent"))
    png = d / "retouched.png"
    if not png.is_file():
        png = d / "layered.png"
    if rep.get(sid, {}).get("state") == "ok" and png.is_file():
        with Image.open(png) as im:
            out = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = joined_rgb.shape[:2]
        if box is not None and out.shape[:2] != (h, w):
            bx0, by0, bx1, by1 = box
            if out.shape[:2] != (by1 - by0, bx1 - bx0):
                out = np.asarray(Image.fromarray(out).resize((bx1 - bx0, by1 - by0), Image.Resampling.LANCZOS), dtype=np.uint8)
            full = joined_rgb.copy()
            full[by0:by1, bx0:bx1] = out
            out = full
        elif out.shape[:2] != (h, w):
            out = np.asarray(Image.fromarray(out).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        return out, {
            "used": True,
            "checkpoint": recipe.get("checkpoint"),
            "family": recipe.get("family"),
            "denoise": float(denoise),
            "raw_path": str(png),
        }
    return None, {
        "used": False,
        "skipped": True,
        "checkpoint": recipe.get("checkpoint"),
        "reason": str(rep.get(sid, {}).get("error") or "own-model light pass failed")[:200],
    }


def _default_runner(steps: list[dict], seed: int, *, priority: int = 3):
    """Run Artpipe steps through the shared queue via `leased_run`.

    A run ends at its first failed step. The steps of the model that failed then carry its error, and those of the other models run
    on their own, so one broken model costs only its own drafts. A cancelled or a waiting run is not carried on: what is drawn
    stays, and the reports of the rest say `stopped`, so that the caller sends nothing more either."""
    def model(step):
        return step["kind"], step.get("engine"), step.get("model")

    reports, dirs, left = {}, {}, list(steps)
    while left:
        try:
            found, folders, broken, error = _one_run(left, seed, priority)
        except Exception as exc:
            if not any(row.get("state") == "ok" for row in reports.values()):
                raise
            for s in left:                                  # what is drawn stays
                reports[s["id"]] = {"id": s["id"], "state": "failed", "error": str(exc)[:300], "stopped": True}
            break
        reports.update(found)
        dirs.update(folders)
        step = next((s for s in left if s["id"] == broken), None)
        if step is None:
            for s in left:
                if reports.get(s["id"], {}).get("state") != "ok":
                    reports[s["id"]] = {"state": "failed", "error": error, **reports.get(s["id"], {}), "id": s["id"], "stopped": True}
            break
        for s in left:
            if model(s) == model(step) and reports.get(s["id"], {}).get("state") != "ok":
                reports[s["id"]] = {**reports.get(s["id"], {}), "id": s["id"], "state": "failed", "error": error}
        left = [s for s in left if s["id"] not in reports]
    return reports, dirs


def _one_run(steps, seed, priority):
    """One inner run: ({id: report}, {id: folder}, the step to go on without or None, its error)."""
    import broker_runner
    import leased_run
    import main as art_main
    import paths as art_paths

    failure = None
    try:
        res = leased_run.run(art_main, {"seed": int(seed), "steps": steps}, priority=priority)
    except RuntimeError as exc:
        if not getattr(exc, "manifest", None):
            raise
        failure, res = exc, {"manifest": exc.manifest, "error": str(exc)}
    models = {(s["kind"], s.get("engine"), s.get("model")) for s in steps}
    if not (rel := res.get("manifest")):                    # refused before the first step
        row = next((row for row in res.get("errors") or () if isinstance(row, dict) and row.get("step")), None)
        error = str(row.get("message") if row else res.get("error") or res)[:300]
        if row is None or len(models) < 2:
            raise RuntimeError(f"shared fill run failed: {str(res.get('error') or res)[:300]}" + (f": {error}" if row else ""))
        return {}, {}, row["step"], error
    manifest = art_paths.runtime_home / rel
    if not manifest.is_file():
        manifest = art_paths.code_root / rel
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    reports = {st["id"]: st for st in doc.get("steps", [])}
    dirs = {name: manifest.parent / name for name in reports}
    error = str(doc.get("error") or res.get("error") or "render failed")[:300]
    broken = next((name for name, st in reports.items() if st.get("state") == "failed"), None)
    if broker_runner.cancelled(failure) or res.get("cancelled") or doc.get("cancelled"):
        broken = None
    if failure is not None and (broken is None or len(models) < 2) and not any(st.get("state") == "ok" for st in reports.values()):
        raise failure
    return reports, dirs, broken, error


def _plate_of(sid, reports, dirs):
    """(the drawn file or None, the error) of one step of a runner."""
    folder, report = Path(dirs.get(sid, "/nonexistent")), reports.get(sid, {})
    png = next((folder / name for name in ("pass-01.png", "retouched.png") if (folder / name).is_file()), None)
    if report.get("state") == "ok" and png is not None:
        return png, None
    return None, str(report.get("error") or "render failed")[:200]


def _keep_failed(rows, folders, work_dir):
    """`rows` with the picture that each ask is drawn on beside the new drafts, so that they can be drawn from there."""
    import shutil

    for row in rows:
        here = work_dir / row["input"]
        there = next((folder / row["input"] for folder in folders if (folder / row["input"]).is_file()), None)
        if not here.is_file() and there is not None:
            shutil.copyfile(there, here)
    return rows


def _draw_failed(rows, work_dir, run_fn):
    """Draw the failed asks again as they were asked, one load per model. Returns (the drawn entries, the rows that failed again)."""
    import removal_drafts

    order = list(dict.fromkeys(row["edit_model"] for row in rows))
    rows = sorted(rows, key=lambda row: order.index(row["edit_model"]))
    for row in rows:
        if not (work_dir / row["input"]).is_file():
            raise ValueError(f"The picture that {row['id']} is drawn on ({row['input']}) is gone from the saved drafts. Draw it in a new step.")
    steps = [_build_edit_step(row["id"], work_dir / row["input"], row["prompt"], row["seed"], row["edit_model"], work_dir,
                              width=row["size"][0], height=row["size"][1]) for row in rows]
    reports, dirs = run_fn(steps, rows[0]["seed"])
    drawn, left = [], []
    for row in rows:
        png, error = _plate_of(row["id"], reports, dirs)
        if png is None:
            left.append({**row, "error": error})
            continue
        drawn.append({
            "id": row["id"], "mode": row["mode"], "seed": row["seed"], "engine": row["edit_model"],
            "raw_path": str(removal_drafts.unframed(png, row["edit_model"], *row["size"])),
            "draft_box": tuple(row["draft_box"]) if row.get("draft_box") else None,
            "said": {k: row[k] for k in ("prompt", "own_words", "drawn_at") if row.get(k)},
        })
    return drawn, left


def _build_flux3_edit_graph(
    input_name: str, prompt: str, seed: int, width: int, height: int
) -> dict:
    """ComfyUI API graph for FLUX.3 Klein image editing via `ReferenceLatent` (15 steps, er_sde/simple)."""
    w16 = max(256, int(round(width / 16.0)) * 16)
    h16 = max(256, int(round(height / 16.0)) * 16)
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux3-image-klein-bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_4b_bf16.safetensors", "type": "flux3"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": input_name}},
        # The picture lies on the grid of the result, or what the model keeps comes back shifted or stretched.
        "14": {"class_type": "ImageScale", "inputs": {"image": ["4", 0], "width": w16, "height": h16,
                                                      "upscale_method": "lanczos", "crop": "disabled"}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["14", 0], "vae": ["3", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w16, "height": h16, "batch_size": 1}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "9": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["7", 0], "latent": ["5", 0]}},
        "10": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["8", 0], "latent": ["5", 0]}},
        "11": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["9", 0],
                "negative": ["10", 0],
                "latent_image": ["6", 0],
                "seed": int(seed),
                "steps": 15,
                "cfg": 1.0,
                "sampler_name": "er_sde",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "artpipe/flux3_edit"}},
    }


def _build_edit_step(
    sid: str,
    input_path: Path,
    prompt: str,
    seed: int,
    edit_model: str,
    work_dir: Path,
    *,
    width: int,
    height: int,
) -> dict:
    """Build one Artpipe edit step for the open `edit_model` setting (`klein-4b`, `klein-9b`, `flux3-klein`, `qwenedit`)."""
    m = str(edit_model or DEFAULT_EDIT_MODEL).strip().lower()
    if m in ("klein", "klein-4b"):
        return {
            "id": sid, "kind": "edit", "engine": "klein",
            "input": str(input_path), "prompt": prompt, "seed": int(seed),
            "steps": 4, "sampler": "euler", "scheduler": "flux2",
        }
    if m == "klein-base-4b":
        return {
            "id": sid, "kind": "edit", "engine": "klein", "model": "klein-base-4b",
            "input": str(input_path), "prompt": prompt, "seed": int(seed),
            "steps": 20, "cfg": 4.0, "sampler": "euler", "scheduler": "flux2",
        }
    if m == "klein-4b-bf16-denoiser":
        return {
            "id": sid, "kind": "edit", "engine": "klein", "model": "klein-4b-bf16-denoiser",
            "input": str(input_path), "prompt": prompt, "seed": int(seed),
            "steps": 4, "sampler": "euler", "scheduler": "flux2",
        }
    if m in ("klein-9b", "klein-9b-fp8-denoiser"):
        model_id = "klein-9b-fp8-denoiser" if m == "klein-9b-fp8-denoiser" else "klein-9b"
        return {
            "id": sid, "kind": "edit", "engine": "klein", "model": model_id,
            "input": str(input_path), "prompt": prompt, "seed": int(seed),
            "steps": 4, "sampler": "euler", "scheduler": "flux2",
        }
    if m in ("qwenedit", "qwenedit-lightning8"):
        step = {
            "id": sid, "kind": "edit", "engine": "qwenedit",
            "input": str(input_path), "prompt": prompt, "seed": int(seed),
            "steps": 8 if m == "qwenedit-lightning8" else 4,
        }
        if m == "qwenedit-lightning8":
            step["model"] = "qwenedit-lightning8"
        return step
    if m == "flux3-klein":
        import removal_drafts

        input_path, width, height = removal_drafts.framed(Path(input_path), m, width, height)
        graph = _build_flux3_edit_graph(input_path.name, prompt, int(seed), width, height)
        doc = work_dir / f"{sid}_flux3_graph.json"
        doc.write_text(json.dumps(graph), encoding="utf-8")
        return {
            "id": sid,
            "kind": "comfygraph",
            "graph": str(doc),
            "files": [str(input_path)],
            "set": {"4.image": {"file": 0}},
            "save": {"pass-01.png": "13"},
            "seed": int(seed),
        }
    raise ValueError(f"unsupported edit_model {edit_model!r}; expected one of {SUPPORTED_EDIT_MODELS}")


def resaid(step: dict, words: str) -> dict:
    """The same edit step with `words` as its instruction, also where the model is driven by a graph (an empty text there is the negative)."""
    if step.get("kind") != "comfygraph":
        return {**step, "prompt": words} if step.get("kind") == "edit" else step
    doc = Path(step["graph"])
    graph = json.loads(doc.read_text(encoding="utf-8"))
    texts = [n for n in graph.values() if n.get("class_type") == "CLIPTextEncode" and str(n["inputs"].get("text") or "").strip()]
    if len(texts) != 1:
        raise ValueError(f"{step['id']}: its graph has {len(texts)} instructions, so it is not clear which one is the instruction")
    texts[0]["inputs"]["text"] = words
    said = doc.with_name(f"{doc.stem}_said.json")
    said.write_text(json.dumps(graph), encoding="utf-8")
    return {**step, "graph": str(said)}


def _join_fit_cost(cand: dict) -> tuple[int, int, float, float]:
    """Order fitted candidates by join quality (preferring non-wide primary connected whole cuts for unattended mode)."""
    c = cand.get("composite") or {}
    seam_s = float(c.get("seam_structure_p90") or 0.0)
    seam_t = float(c.get("seam_tone_p90") or c.get("seam_flat_p90") or 0.0)
    ring_m = float(c.get("ring_mad") or 0.0)
    cid = str(cand.get("id", ""))
    is_tight_join = cand.get("join_variant") == "tight" or cid.endswith("_tight_join")
    if cand.get("mode") == "whole" and not cid.endswith("_own") and not is_tight_join:
        tier = 0
    elif cand.get("mode") == "whole" and not is_tight_join:
        tier = 1
    elif not is_tight_join:
        tier = 2
    else:
        tier = 3
    wide_pen = 1 if c.get("wide_change_taken") else 0
    return (wide_pen, tier, round(seam_s + seam_t + ring_m, 4), float(c.get("left_out_pixels") or 0))


_INFO_NOTES = frozenset({"far_change_taken", "possible_hole_colour_remains", "hole_colour_unverified"})
_WIDE_NOTES = frozenset({"wide_change_taken"})


def _is_tight_join(cand: dict) -> bool:
    return cand.get("join_variant") == "tight" or str(cand.get("id", "")).endswith("_tight_join")


def _candidate_notes(cand: dict) -> list[str]:
    notes = cand.get("notes")
    if notes is None:
        notes = cand.get("issues")
    return [
        str(n) for n in (notes or ())
        if str(n).strip()
        and not str(n).startswith(_ALSO_GONE_NOTE)
        and not str(n).startswith(_PASTED_BACK_NOTE)
    ]


_SHADE_STAYED = "the shade of the thing stayed"


def still_there(cand: dict) -> list[str]:
    """Notes of a draft that say the thing, a piece of it or something named to go with it still stands."""
    return [n for n in _candidate_notes(cand) if n in ("thing_stayed", "leftover_piece", "leftover_outline")
            or n.endswith(" stayed") or n.startswith("No clear change in the box")]


def _severe_notes(cand: dict) -> list[str]:
    return [n for n in _candidate_notes(cand)
            if n not in _INFO_NOTES and n not in _WIDE_NOTES
            and not n.startswith("Check ") and not n.startswith("Also took ")]       # a hint to look or named extra


def _faults(cand: dict) -> list[str]:
    """What makes a draft the last choice: such a one is taken only where every draft has one."""
    notes, left = _candidate_notes(cand), still_there(cand)
    return [say for say, has in (
        ("the outline of the thing may still show" if left == ["leftover_outline"] else "the thing or a part of it still stands", left),
        ("a staying neighbour is lost in the raw draft", cand.get("neighbour_lost")),
        ("colour of the hole is left", _hole_colour(cand)),
    ) if has]


def _outline_shown(cand: dict) -> float:
    """Share of the outline of the thing that the joined draft still shows as a step (`layer_fill_check.outline`)."""
    return float(((cand.get("findings") or {}).get("leftover") or {}).get("outline") or 0.0)


def _hole_colour(cand: dict) -> bool:
    """Whether the coloured mark of the hole is left; a prefix says where, and one that is only possible is no fault."""
    return any(n.endswith("hole_colour_remains") and not n.startswith("possible_") for n in _candidate_notes(cand))


def _candidate_sort_key(cand: dict) -> tuple:
    """The one order of the drafts, for the list and for the choice without an eye. An unfit wide one comes after its tight join."""
    import removal_drafts

    fits, notes = (cand.get("composite") or {}).get("fits", True), _candidate_notes(cand)
    return (
        _hole_colour(cand),
        not bool(cand.get("passed", True)),                                 # a draft with passed=False never stands before one with passed=True
        "possible_hole_colour_remains" in notes,                            # possible leftover hole marker never beats a clean draft
        any(n != _SHADE_STAYED for n in still_there(cand)),                 # the thing, a part of it or its ghost
        bool(cand.get("neighbour_lost") or cand.get("lost_beside")),        # something else is gone, and nobody said that it goes
        bool(cand.get("far_outside_redrawn")),                              # Source base visibly changed staying paint outside removed+places
        bool(_faults(cand)),                                                # shade is left
        not fits,
        bool(cand.get("moved_stays")),
        not fits and bool((cand.get("composite") or {}).get("wide_change_taken")),
        len(_severe_notes(cand)),
        cand.get("engine") in removal_drafts.ONLY_NAMED,        # way and engine count only among drafts that are equally clean
        cand.get("way") == "hole",
        _is_tight_join(cand),
        sum(n.startswith("Check ") for n in notes),
        round(_outline_shown(cand), 1),
        _join_fit_cost(cand),
    )


def unattended_decision(candidates: list[dict], *, show_target=None) -> dict:
    """The first draft of the one order. One with the coloured mark is never taken."""
    if show_target == "hole":
        candidates = [c for c in candidates if c.get("way") == "hole"]
    clear = [c for c in candidates if not _hole_colour(c)]
    if not clear or (show_target == "both" and all(c.get("way") == "hole" for c in clear)):
        return {
            "status": "no proposal",
            "review_state": "not looked at",
            "proposal": None,
            "chosen": None,
            "reason": ("no words drafts are available" if clear else
                       "every draft still contains the coloured mark" if candidates else "no drafts were rendered"),
        }
    chosen = min(clear, key=_candidate_sort_key)
    faults = _faults(chosen)
    fits = [(c.get("composite") or {}).get("fits", True) for c in (chosen, *clear)]
    if not fits[0]:
        faults.append("it did not join well" if any(fits) else f"none of the {len(clear)} drafts joined cleanly")
    return {
        "status": "not looked at",
        "review_state": "not looked at",
        "proposal": chosen["id"],
        "chosen": chosen,
        "reason": f"no draft is without a fault: {_join_phrases(faults)}" if faults else None,
    }


def pick_candidate(result: dict, choice: str | int, *, source=None) -> dict:
    """Second-call picker for `fill_behind`: materialize full-size `image` and `mask` ONLY for the chosen candidate.

    `choice` may be a candidate ID string (e.g. `"whole_1"`) or a 1-based sheet number (e.g. `1`).
    """
    import numpy as np

    import removal_drafts

    chosen = removal_drafts.pick_row(result.get("candidates") or [], choice, result.get("failed_drafts"))

    if chosen.get("image") is not None and chosen.get("mask") is not None:
        full_im, full_mk = chosen["image"], chosen["mask"]
        full_rem = chosen.get("removed_mask")
        if full_rem is None:
            full_rem = (np.asarray(full_mk) >= 128).astype(np.uint8) * 255
    else:
        src_ref = source if source is not None else result.get("_source_path")
        if src_ref is None:
            raise ValueError("source image required to materialize patch-backed candidate")
        src_rgb = _as_rgb_u8(src_ref)
        full_im, full_mk = _materialize_patch(src_rgb, chosen["patch"], chosen["patch_mask"], tuple(chosen["patch_box"]))
        if chosen.get("patch_removed") is not None:
            full_rem = np.zeros(src_rgb.shape[:2], dtype=np.uint8)
            px0, py0, px1, py1 = (int(v) for v in chosen["patch_box"])
            full_rem[py0:py1, px0:px1] = np.asarray(chosen["patch_removed"], dtype=np.uint8)
        else:
            full_rem = (full_mk >= 128).astype(np.uint8) * 255

    out = dict(result)
    out.update({
        "status": "ok",
        "reason": None,
        "proposal": chosen["id"],
        "image": full_im,
        "mask": full_mk,
        "removed_mask": full_rem,
        "engine": chosen.get("engine") or result.get("engine"),
        "looked_at": True,
        "review_state": "looked at",
    })
    return out


def _prepare_raw_plate(
    out,
    shape: tuple[int, int],
    *,
    style_mode: str,
    box: tuple[int, int, int, int] | None,
    local_box: tuple[int, int, int, int] | None,
):
    """Align a loaded raw draft array to the working box used by `composite_wide_soft`."""
    import numpy as np
    from PIL import Image

    h, w = shape
    if style_mode == "pixel_art":
        return out, None
    if box is not None:
        bx0, by0, bx1, by1 = box
        if local_box is not None and max(bx1 - bx0, by1 - by0) > LOCAL_WORK_MAX_DIM:
            lx0, ly0, lx1, ly1 = local_box
            ix0, iy0 = max(bx0, lx0), max(by0, ly0)
            ix1, iy1 = min(bx1, lx1), min(by1, ly1)
            sx = out.shape[1] / float(max(1, bx1 - bx0))
            sy = out.shape[0] / float(max(1, by1 - by0))
            sub = out[int(round((iy0 - by0) * sy)):int(round((iy1 - by0) * sy)),
                      int(round((ix0 - bx0) * sx)):int(round((ix1 - bx0) * sx))]
            out_l = np.asarray(Image.fromarray(sub).resize((ix1 - ix0, iy1 - iy0), Image.Resampling.LANCZOS), dtype=np.uint8)
            return out_l, (ix0, iy0, ix1, iy1)
        if out.shape[:2] != (by1 - by0, bx1 - bx0):
            out = np.asarray(Image.fromarray(out).resize((bx1 - bx0, by1 - by0), Image.Resampling.LANCZOS), dtype=np.uint8)
        return out, box
    if local_box is not None:
        lx0, ly0, lx1, ly1 = local_box
        if out.shape[:2] != (h, w):
            sx = out.shape[1] / float(w)
            sy = out.shape[0] / float(h)
            sub = out[int(round(ly0 * sy)):int(round(ly1 * sy)), int(round(lx0 * sx)):int(round(lx1 * sx))]
            out_l = np.asarray(Image.fromarray(sub).resize((lx1 - lx0, ly1 - ly0), Image.Resampling.LANCZOS), dtype=np.uint8)
        else:
            out_l = out[ly0:ly1, lx0:lx1]
        return out_l, local_box
    if out.shape[:2] != (h, w):
        out = np.asarray(Image.fromarray(out).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
    return out, None


def build_taken_overlay(src_rgb, thing_mask, edit_mask_u8):
    """Render the taken area in colour on top of `src_rgb`: target in magenta, extra taken area in cyan."""
    import cv2
    import numpy as np

    src = _as_rgb_u8(src_rgb)
    h, w = src.shape[:2]
    thing = _as_mask_bool(thing_mask, (h, w))
    taken = np.asarray(edit_mask_u8, dtype=np.uint8) >= 16
    if taken.shape != (h, w):
        taken = cv2.resize(taken.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    extra = taken & ~thing

    vis = (src.astype(np.float32) * 0.85).astype(np.float32)
    if thing.any():
        vis[thing] = vis[thing] * 0.55 + np.array([235.0, 45.0, 195.0], dtype=np.float32) * 0.45
    if extra.any():
        vis[extra] = vis[extra] * 0.50 + np.array([20.0, 215.0, 240.0], dtype=np.float32) * 0.50
    out = np.clip(np.rint(vis), 0, 255).astype(np.uint8)
    thick = max(1, int(round(max(h, w) / 480.0)))
    if taken.any():
        cnts, _ = cv2.findContours(taken.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (20, 230, 255), thick)
    if thing.any():
        cnts_t, _ = cv2.findContours(thing.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts_t, -1, (255, 40, 210), thick)
    return out


LEAST = 100     # px, everywhere: a smaller place is not worth a number. It decides what is said, never what is done
SAME_AROUND = .25       # of what lies round a place: with more of its own paint there it is a scrap of the ground, no thing
HARD_EDGE = 80          # levels a pixel at the rim of something dark: a thing, and no shadow
HALF = 6                # so many times the paint of a dark place may the shade beside it have that is counted to it
SPECK_BOX = 40          # px: a box so small in `goes_too` is meant for the speck under it
MARGIN = 4      # px by which the outline of what goes is widened (`remove_shared`); a box may give it twice that
OUTLINE_SIDE = 1280      # a staying thing longer than this is searched on a smaller picture
THIN, THIN_CELL = 13, 192     # px at full size: thinner than this is not (8 px and the margin of a finder); the side of one full-size search


def _fill_stay_interior_holes(mask_bool, *, exclude_mask=None, max_hole_frac: float = 0.35):
    """Fill enclosed interior holes inside a staying mask (e.g. white sheet music inside a wooden music stand)
    without filling holes that touch the canvas border, overlap `exclude_mask`, or span > `max_hole_frac`."""
    import cv2 as cv
    import numpy as np

    m = np.asarray(mask_bool, dtype=bool)
    area = int(m.sum())
    if area < 64 or m.all():
        return m
    _, lbl, stats, _ = cv.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    fill = stats[:, cv.CC_STAT_AREA] <= int(round(area * float(max_hole_frac)))
    fill[[0, *(k for side in (lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]) for k in np.unique(side))]] = False
    if exclude_mask is not None:
        fill[np.unique(lbl[np.asarray(exclude_mask, dtype=bool)])] = False
    return m | fill[lbl]


def _without(items, mask):
    """The (label, mask) items with `mask` taken out of each."""
    import numpy as np

    out = []
    for name, item in items or ():
        item = np.array(item, copy=True)
        item[mask] = 0
        out.append((name, item))
    return out


def _is_same(first, second) -> bool:
    """Whether two (label, mask) items mean one thing: they overlap, and share the label or most of the place."""
    import numpy as np

    (name, mask), (other_name, other) = first, second
    mask, other = np.asarray(mask) > 0, np.asarray(other) > 0
    both = int((mask & other).sum())
    return bool(both and (_norm_label(name) == _norm_label(other_name) or both >= 0.40 * int((mask | other).sum())))


def _cut_boxes(nb_alpha, nb_items, boxes, protect):
    """`stays` without the answered boxes, and what to say about it."""
    import numpy as np

    said = []
    for box in _merge_boxes(boxes):
        x0, y0, x1, y1 = box["box"]
        place = np.zeros(nb_alpha.shape, bool)
        place[y0:y1, x0:x1] = True
        if protect is not None:
            place &= ~protect
        if not (pixels := int((place & (nb_alpha > 0)).sum())):
            continue
        hit = [f"{int((place & (np.asarray(mask) > 0)).sum())} px of {name}" for name, mask in nb_items or ()
               if (place & (np.asarray(mask) > 0)).any()]
        said.append(f"The `goes_too` box {box['box']} takes {', '.join(hit) or f'{pixels} px'} out of `stays`: the draft counts there. "
                    "Rejoin with those in `stays` to keep the source.")
        nb_alpha, nb_items = np.where(place, 0, nb_alpha), _without(nb_items, place)
    return (nb_alpha if (nb_alpha > 0).any() else None), nb_items, " ".join(said) or None


def stay_outline(picture, stay, goes):
    """`_edge_of_stay`. The broad parts of a large thing are searched on a smaller picture, and only the band round the edge found
    there is settled at full size; where the thing or a gap in it is thin, all of it is done at full size."""
    import cv2 as cv
    import layer_matte as lm
    import numpy as np

    ys, xs = np.flatnonzero(stay.any(axis=1)), np.flatnonzero(stay.any(axis=0))
    pad = lm.band_radius(*stay.shape) + 24
    window = np.s_[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]
    out, found, wide, seen = np.zeros_like(stay), stay[window], goes[window], np.ascontiguousarray(picture[window])
    near = max(2, round(lm.OUTLINE_NEAR * math.hypot(*stay.shape)))
    if (factor := OUTLINE_SIDE / max(found.shape)) >= 1:
        out[window] = _edge_of_stay(seen, found, wide, near, MARGIN)
        return _fill_stay_interior_holes(out, exclude_mask=goes)
    size = max(1, round(found.shape[1] * factor)), max(1, round(found.shape[0] * factor))
    small = lambda a: cv.resize(a, size, interpolation=cv.INTER_AREA)  # noqa: E731
    grey = lambda mask: mask.astype(np.uint8) * 255  # noqa: E731
    half = lambda mask: small(grey(mask)) >= 128  # noqa: E731
    rough = _edge_of_stay(small(seen), half(found), half(wide), max(2, round(near * factor)), MARGIN * factor)
    rough = (cv.resize(grey(rough), found.shape[::-1], interpolation=cv.INTER_LINEAR) >= 128).astype(np.uint8)
    band = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * math.ceil(1.5 / factor) + 1,) * 2)
    inner, outer = cv.erode(rough, band), cv.dilate(rough, band)
    marks = (inner + 2 * (1 - outer)).astype(np.int32)
    cv.watershed(cv.GaussianBlur(seen, (0, 0), 1), marks)               # to the strongest edge inside the band
    edge = cv.GaussianBlur(grey(marks == 1), (0, 0), 1.5) >= 128
    for _ in range(2):          # each time by up to 2 px
        edge = _nearer_side(seen, edge)
    broad = np.where(rough > 0, cv.dilate(inner, band), 1 - cv.erode(outer, band)) > 0          # a thin part or gap has no inside to start from
    out[window] = np.where(broad | (inner == outer), edge, rough > 0)
    cells = _thin_cells(found, near + MARGIN + 24)
    if cells and cells[0][0] == np.s_[0:found.shape[0], 0:found.shape[1]]:
        print(f"The outline of what stays is thin nearly everywhere, so all {found.shape[1]} x {found.shape[0]} px are searched. "
              f"This takes about {max(1, round(found.size * 6.5e-6 / 10)) * 10} s.", file=sys.stderr, flush=True)
    for cell, around in cells:
        out[window][cell] = _edge_of_stay(seen[around], found[around], wide[around], near, MARGIN)[
            tuple(slice(c.start - a.start, c.stop - a.start) for c, a in zip(cell, around))]
    return _fill_stay_interior_holes(out, exclude_mask=goes)


def _nearer_side(seen, mask):
    """`mask` with each pixel beside its edge on the side whose colour it has: a watershed draws its line on one of the two."""
    import cv2 as cv
    import numpy as np

    square, inside = np.ones((3, 3), np.uint8), mask.astype(np.uint8)
    sure = cv.erode(inside, square, iterations=2), cv.erode(1 - inside, square, iterations=2)
    ys, xs = np.nonzero((sure[0] | sure[1]) == 0)
    if not len(ys):
        return mask
    colours = []
    for part in sure:
        count = cv.boxFilter(part.astype(np.float32), -1, (9, 9), normalize=False)[ys, xs]
        total = cv.boxFilter(seen * part[..., None], cv.CV_32F, (9, 9), normalize=False)[ys, xs]
        colours.append(np.where(count[:, None] >= 3, total / np.maximum(count, 1)[:, None], np.nan))
    paint = seen[ys, xs].astype(np.float32)
    own, other = (np.linalg.norm(paint - colour, axis=1) for colour in colours)
    out, told = inside.copy(), np.linalg.norm(colours[0] - colours[1], axis=1) >= 24            # nan: one side is too thin to say
    out[ys[told], xs[told]] = own[told] < other[told]
    return cv.medianBlur(out, 3) > 0


def _thin_cells(found, pad) -> list[tuple]:
    """[(cell, the same with `pad` pixels round it)] of the squares in which `found` or a gap in it is thinner than `THIN`."""
    import cv2 as cv
    import numpy as np

    h, w = found.shape
    disk, mask = cv.getStructuringElement(cv.MORPH_ELLIPSE, (THIN, THIN)), found.astype(np.uint8)
    thin = np.zeros((h, w), bool)
    for way in (cv.MORPH_OPEN, cv.MORPH_CLOSE):
        _, ids, stats, _ = cv.connectedComponentsWithStats(cv.morphologyEx(mask, way, disk) ^ mask, connectivity=8)
        thin |= ((stats[:, cv.CC_STAT_AREA] >= THIN * 4) & (np.arange(len(stats)) > 0))[ids]           # less is a corner
    square = lambda y, x, by: np.s_[max(0, y - by):min(h, y + THIN_CELL + by), max(0, x - by):min(w, x + THIN_CELL + by)]  # noqa: E731
    cells = [(square(y, x, 0), square(y, x, pad)) for y in range(0, h, THIN_CELL) for x in range(0, w, THIN_CELL) if thin[y:y + THIN_CELL, x:x + THIN_CELL].any()]
    whole = np.s_[0:h, 0:w]
    return cells if len(cells) * (THIN_CELL + 2 * pad) ** 2 < h * w else [(whole, whole)]          # thin all over


def _edge_of_stay(seen, found, wide, near, margin):
    """The finder's outline of a staying thing, ended at its own edge in the picture, as the layers do it (`outline_cut`).

    `wide` is what goes, widened by up to `margin`. Its edge is unsure where the two meet, and what lies between the two and
    belongs to neither (a black nose before dark trousers) is the staying one's."""
    import layer_matte as lm
    import numpy as np
    from scipy import ndimage as ndi

    square, rim = np.ones((3, 3)), max(1, round(margin))
    for again in (False, True):         # the second time only where what goes covers it: a bite there is deeper than one edge
        own, sure = (ndi.binary_erosion(wide, square, by, border_value=1) & ~found for by in (rim, rim + near))
        guide = lm.make_trimap(found, near)
        guide[sure] = 0
        cut = lm.outline_cut(seen, guide, found.astype(np.float32)) & ~sure
        if lm.edge_crispness(seen, cut) >= lm.CRISP:
            # What the cut leaves out stays where its own edge is one in the picture (a thin part), or hardly less than the new one.
            ids, n = ndi.label(found & ~cut, square)
            with np.errstate(invalid="ignore"):             # one that nothing of the cut touches has no new edge
                old, new = (np.nan_to_num(ndi.mean(lm.true_edges(seen, shape), at, range(1, n + 1))) for shape, at in (
                    (found, ids), (cut, np.where(cut, ndi.grey_dilation(ids, (3, 3)), 0))))
            kept = old >= .6 * np.maximum(new, .5)
            found = found | cut & wide if again else cut | np.isin(ids, 1 + np.flatnonzero(kept))
    for beside in (own, wide):          # what goes without its margin, and with it
        known = found | beside
        gaps = ndi.binary_fill_holes(ndi.binary_closing(known, square)) & ~known
        ids, n = ndi.label(gaps)
        depth, touches, edge = (np.asarray(of(what, ids, range(1, n + 1))) for of, what in (
            (ndi.maximum, ndi.distance_transform_edt(~known)), (ndi.maximum, ndi.binary_dilation(found, square)),
            (ndi.mean, lm.true_edges(seen, found | gaps))))
        found = found | np.isin(ids, 1 + np.flatnonzero((depth <= 2 * margin) & (touches > 0) & (edge >= .6)))
    return found


def overlaps(goes, stays) -> list[dict]:
    """Each connected piece that the outline of something that goes shares with a staying one, with the one that owns it.

    The pieces are the staying one's, unless half of what goes or more lies in them and that is the smaller of the two: it lies
    on the staying one. `asks`: the piece is more than the margin by which what goes was widened, so the caller has to see it."""
    import numpy as np
    from scipy import ndimage as ndi

    rows, square = [], np.ones((3, 3))
    for go, outline in goes:
        outline = np.asarray(outline, bool)
        core = ndi.binary_erosion(outline, square, MARGIN, border_value=1)
        own = core | outline & ~ndi.binary_dilation(core, square, MARGIN + 1)       # what is thinner than two margins is no margin
        for stay, other in stays:
            both, other = outline & (np.asarray(other) > 0), np.count_nonzero(other)
            ids, n = ndi.label(both, square)
            lies = 2 * np.count_nonzero(both) >= np.count_nonzero(outline) <= other
            for number, at in enumerate(ndi.find_objects(ids), 1):
                piece = ids == number
                rows.append({"go": go, "stay": stay, "piece": piece, "goes": lies, "asks": int(np.count_nonzero(piece & own)) >= LEAST,
                             "box": [at[1].start, at[0].start, at[1].stop, at[0].stop]})
    return rows


def _settle(thing, label, stays, goes, *, boxes, protect, places=()):
    """Settle `stays` = (alpha, items, names) against `goes` = (mask, items, names) and the thing itself, all as they were given.

    A first join and every later one come through here, so a later answer gives what all answers at once give. The numbered
    `places` are above every other word, and one that stays is above one that goes, whichever came first."""
    import numpy as np

    # What the join put back is paint of `stays`: the thing itself keeps its whole outline there.
    held = [(row["mark"], row["mask"] & ~thing if row["mark"][0] == "B" else row["mask"] | row.get("outline", False) & ~_inside(thing))
            for row in places if row.get("answer") == "stays" and row["mark"][0] in "PB#"]
    turned = [(row["name"], row["mask"]) for row in places if row.get("answer") == "goes" and row["mark"][0] == "#"]
    (nb_alpha, nb_items, nb_names), (go_mask, go_items, go_names) = stays, goes
    gone = _loss_exclusions(thing.shape, thing, go_mask, boxes=boxes)
    nb_items = [(name, _fill_stay_interior_holes(np.asarray(mask) > 0, exclude_mask=gone)) for name, mask in nb_items]
    for _, mask in nb_items:
        nb_alpha = np.maximum(0 if nb_alpha is None else nb_alpha, mask.astype(np.float32))
    for name, piece in turned:
        nb_alpha, nb_items = None if nb_alpha is None else np.where(piece, 0, nb_alpha), _without(nb_items, piece)
        go_mask, go_items = piece if go_mask is None else go_mask | piece, [*(go_items or ()), (name, piece)]
    go_mask, nb_alpha, nb_items, go_items, go_note = resolve_stay_go_overlap(
        go_mask, nb_alpha, nb_items=nb_items, go_items=go_items, nb_names=nb_names, go_names=go_names, boxes=boxes, protect=protect,
    )
    thing, nb_alpha, nb_items, _, note = resolve_stay_go_overlap(
        thing, nb_alpha, nb_items=nb_items, label_go=label, allow_refuse_same=False,
    )
    for mark, mask in held:
        thing, go_mask = thing & ~mask, None if go_mask is None else go_mask & ~mask
        go_items = go_items and _without(go_items, mask)
        nb_alpha = np.maximum(0 if nb_alpha is None else nb_alpha, mask.astype(np.float32))
        nb_items = [*(nb_items or ()), *([(mark, mask)] if mark[0] == "P" else ())]        # the others are pieces of what stays already
    return thing, nb_alpha, nb_items, go_mask, go_items, [n for n in (go_note, note) if n]


def _inside(outline):
    """`outline` without the margin by which it was widened."""
    from scipy import ndimage as ndi

    return ndi.binary_erosion(outline, iterations=MARGIN, border_value=1)


def resolve_stay_go_overlap(
    go_mask,
    nb_alpha,
    *,
    nb_items=None,
    go_items=None,
    nb_names: list[str] = (),
    go_names: list[str] = (),
    label_go: str = "goes_too",
    allow_refuse_same: bool = True,
    boxes=(),
    protect=None,
):
    """The one place that decides what lies in both what goes (`goes_too` or the thing) and `stays`, before queueing.

    - `boxes` are answers to places the caller saw: each is cut out of `stays` (not out of `protect`), so that the draft
      counts there.
    - One region in both `stays` and `goes_too` (same name, or mutual IoU >= 0.40) is refused when `allow_refuse_same`.
    - Else each connected piece goes to one side as a whole (`overlaps`).
    - What goes must not lie on `protect`.
    Returns `(new_go_mask, new_nb_alpha, new_nb_items, new_go_items, note_or_None)`: what `stays` loses is always in the note.
    """
    import numpy as np

    if protect is not None and go_mask is not None and (n_prot := int((protect & np.asarray(go_mask, dtype=bool)).sum())):
        raise ValueError(f"Contradictory stay and go masks: {n_prot} pixels overlap between protect and {label_go}. "
                         "Separate them before rendering.")
    notes = []
    if nb_alpha is not None and boxes:
        nb_alpha, nb_items, cut_note = _cut_boxes(nb_alpha, nb_items, boxes, protect)
        notes = [cut_note] if cut_note else []
    if go_mask is None or nb_alpha is None:
        return go_mask, nb_alpha, nb_items, go_items, " ".join(notes) or None
    go_b, stay_b = np.asarray(go_mask, dtype=bool), np.asarray(nb_alpha) > 0
    n_ov = int((go_b & stay_b).sum())
    if n_ov and allow_refuse_same:
        same = {_norm_label(n) for n in nb_names or () if str(n).strip()} & {_norm_label(n) for n in go_names or () if str(n).strip()}
        if (n_ov / int((go_b | stay_b).sum()) >= 0.40
                or any(_is_same(stay, go) for stay in nb_items or () for go in go_items or ())
                or same and not (nb_items and go_items)):
            twice = [(stay[0], go[0]) for stay in nb_items or () for go in go_items or () if _is_same(stay, go)]
            stay, go = twice[0] if twice else (_join_phrases([n for n, _ in nb_items or ()]) or "what stays", _join_phrases([n for n, _ in go_items or ()]) or label_go)
            raise ValueError(
                f"Contradictory stay and go masks: '{stay}' in `stays` and '{go}' in `{label_go}` are one place ({n_ov} pixels overlap). "
                f"Write it once: leave '{go}' out of `{label_go}` if it stays, or '{stay}' out of `stays` if it goes. "
                f"If only a part of it goes, leave it in `stays` and give that part as a box: \"goes_too\": [{{\"box\": [x0, y0, x1, y1], \"box_mode\": \"box\"}}]."
            )
    given = nb_items or [("stays", stay_b)]
    for row in overlaps(go_items or [(label_go, go_b)], given) if n_ov else ():
        if row["goes"]:
            given = [(name, np.asarray(mask) > 0 if name != row["stay"] else (np.asarray(mask) > 0) & ~row["piece"]) for name, mask in given]
            stay_b = stay_b & (~row["piece"] | np.logical_or.reduce([mask for _, mask in given]))
            nb_items = nb_items and given
            notes.append(f"{row['go']} lies on {row['stay']}, so it goes at {row['box']}, and the draft counts there.")
    go_items = go_items and [(name, np.asarray(mask, bool) & ~stay_b) for name, mask in go_items]
    return go_b & ~stay_b, np.where(stay_b, nb_alpha, 0).astype(np.float32), nb_items, go_items, " ".join(notes) or None


def _save_optional_mask(path: Path, arr, *, as_alpha: bool = False) -> str | None:
    import numpy as np
    from PIL import Image

    if arr is None:
        return None
    if as_alpha:
        if float(np.max(arr)) <= 0.0:
            return None
        u8 = np.clip(np.rint(np.asarray(arr, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    else:
        b = np.asarray(arr, dtype=bool)
        if not b.any():
            return None
        u8 = b.astype(np.uint8) * 255
    Image.fromarray(u8, mode="L").save(path)
    return str(path)


def _load_prior_mask_path(meta_doc, prev_dir, private_key: str, json_key: str, fallback_names: tuple[str, ...]):
    if meta_doc is not None:
        ref = meta_doc.get(private_key)
        if ref and Path(ref).is_file():
            return Path(ref)
        rel = meta_doc.get(json_key)
        if rel and prev_dir is not None and (prev_dir / rel).is_file():
            return prev_dir / rel
    if prev_dir is not None:
        for fn in fallback_names:
            cand = prev_dir / fn
            if cand.is_file():
                return cand
    return None


def _save_region_items(
    work_dir: Path,
    role: str,
    mask_items: list[tuple[str, object]] = (),
    box_items: list[dict] = (),
) -> str | None:
    """Persist named region masks and boxes separately so rejoin preserves per-name checks and box-vs-mask roles."""
    import re
    import numpy as np
    from PIL import Image

    rows = []
    items_dir = work_dir / "region_items"
    for idx, (name, mask_arr) in enumerate(mask_items or (), 1):
        b = np.asarray(mask_arr, dtype=bool)
        if not b.any():
            continue
        items_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "_", str(name or role).lower()).strip("_")[:32] or f"{role}_{idx}"
        fn = f"{role}_{idx:02d}_{slug}.png"
        Image.fromarray(b.astype(np.uint8) * 255, mode="L").save(items_dir / fn)
        rows.append({"name": str(name or f"{role}_{idx}"), "kind": "mask", "mask": f"region_items/{fn}"})
    for idx, item in enumerate(box_items or (), 1):
        b = item.get("box") if isinstance(item, dict) else item
        nm = str((item.get("name") if isinstance(item, dict) else "") or f"{role}_box_{idx}")
        if isinstance(b, (list, tuple)) and len(b) == 4:
            rows.append({"name": nm, "kind": "box", "box": [int(v) for v in b], **({"yields": True} if isinstance(item, dict) and item.get("yields") else {})})
    if not rows:
        return None
    out_json = work_dir / f"{role}_items.json"
    out_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return str(out_json)


def _load_region_items(meta_doc, prev_dir: Path | None, role: str, shape: tuple[int, int]):
    """Reload named masks and boxes saved by `_save_region_items`."""
    json_path = None
    if meta_doc is not None:
        ref = meta_doc.get(f"_{role}_items_path")
        if ref and Path(ref).is_file():
            json_path = Path(ref)
        elif meta_doc.get(f"{role}_items_file") and prev_dir is not None:
            cand = prev_dir / meta_doc[f"{role}_items_file"]
            if cand.is_file():
                json_path = cand
    if json_path is None and prev_dir is not None:
        for rel in (f"{role}_items.json", f"fill/{role}_items.json"):
            cand = prev_dir / rel
            if cand.is_file():
                json_path = cand
                break
    if json_path is None:
        return [], []
    base = json_path.parent
    mask_items: list[tuple[str, object]] = []
    box_items: list[dict] = []
    for row in json.loads(json_path.read_text(encoding="utf-8")):
        if not isinstance(row, dict):
            continue
        nm = str(row.get("name") or role)
        if row.get("kind") == "box" and row.get("box") is not None:
            box_items.append({"name": nm, "box": [int(v) for v in row["box"]], **({"yields": True} if row.get("yields") else {})})
        elif row.get("mask"):
            mp = Path(row["mask"])
            if not mp.is_absolute():
                mp = base / mp
            if mp.is_file():
                mask_items.append((nm, _as_mask_bool(mp, shape)))
    return mask_items, box_items


def _moved_stays(src, draft, box, thing, items):
    """The named staying things that this draft shows elsewhere (`stay_shift`)."""
    import numpy as np
    from PIL import Image
    import stay_shift

    if not items:
        return []
    h, w = src.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box) if box is not None else (0, 0, w, h)
    if draft.shape[:2] != (y1 - y0, x1 - x0):       # pixel art is drawn enlarged
        draft = np.asarray(Image.fromarray(draft).resize((x1 - x0, y1 - y0), Image.Resampling.BOX))
    inside = [(name, _as_mask_bool(mask, (h, w))[y0:y1, x0:x1]) for name, mask in items]
    rows = stay_shift.measure(src[y0:y1, x0:x1], draft, thing[y0:y1, x0:x1], inside)
    return stay_shift.moved(rows, max(h, w))


def _plates_on(src, raw_plates, pixel_art):
    """[(draft on the canvas of the source, bool (H, W) of what it shows)] for the drafts of one place."""
    import numpy as np
    from PIL import Image

    h, w = src.shape[:2]
    drafts = []
    for plate, box, _, _ in raw_plates.values():
        x0, y0, x1, y1 = box or (0, 0, w, h)
        if plate.shape[:2] != (y1 - y0, x1 - x0):
            plate = np.asarray(Image.fromarray(plate).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS))
        full, seen = src.copy(), np.zeros((h, w), bool)
        full[y0:y1, x0:x1], seen[y0:y1, x0:x1] = plate, True
        drafts.append((full, seen))
    return drafts


SHADE_MASKS = ("ground_shade", "ground_shade_unsure", "ground_shade_kept", "ground_shade_taken")


def _shade_mask(folder, name, shape):
    import numpy as np

    path = Path(folder) / f"{name}.png" if folder else None
    return _as_mask_bool(path, shape) if path is not None and path.is_file() else np.zeros(shape, bool)


def _measure_shade(src, thing, drafts, *, stays, standing=(), protect, goes_too, pixel_art, work_dir, answers=None, boxes=()):
    """`ground_shade.goes_with` for the drafts of one place: (gone, unsure). Only `gone & ~unsure` leaves. Both are kept beside the drafts.

    `answers`: (kept, taken), what the caller said about numbered parts."""
    import ground_shade
    import numpy as np
    from scipy import ndimage

    keep = [np.asarray(m) > 0 for m in (stays, protect) if m is not None]
    keep = np.any(keep, axis=0) if keep else None
    gone, unsure = ground_shade.goes_with(src, drafts, thing, keep, standing=standing, pixel_art=pixel_art)
    unsure &= ~_loss_exclusions(unsure.shape, goes_too, boxes=boxes)           # the caller settled that
    if unsure.any() and not pixel_art:                  # the soft rim of what goes is no shade
        rim = thing if goes_too is None else thing | goes_too
        soft = unsure & (ndimage.distance_transform_edt(~rim) <= max(2, round(.004 * max(rim.shape))))
        gone, unsure = gone & ~soft, unsure & ~soft
    kept = taken = None
    if answers is not None:
        kept, taken = (mask & ~thing for mask in answers)
        gone, unsure = gone | kept | taken, unsure & ~taken | kept
    unsure &= ~_beside_answer(unsure, _loss_exclusions(unsure.shape, taken, boxes=boxes), kept)
    # What is too small for a number can never be answered: kept, it is a dark scrap that nobody asks about. The join decides there.
    asks = np.any([row["mask"] for row in ground_shade.numbered(gone, unsure) if not row["goes"]] + [np.zeros_like(unsure) if kept is None else kept], axis=0)
    gone, unsure = gone & ~(unsure & ~asks), unsure & asks
    _save_shade(work_dir, gone, unsure)
    return gone, unsure


def _beside_answer(unsure, taken, kept):
    """The pieces of `unsure` that are the rest of a place answered with \"it goes\": smaller than it, and hard beside it."""
    import cv2 as cv
    import numpy as np

    if not taken.any() or not unsure.any():
        return np.zeros_like(unsure)
    r = max(1, round(.0075 * max(unsure.shape)))        # as far apart as two pieces of one number may lie (`ground_shade.numbered`)
    grown = cv.dilate(taken.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
    _, ids, stats, _ = cv.connectedComponentsWithStats(unsure.astype(np.uint8), connectivity=8)
    rest = np.isin(np.arange(len(stats)), ids[grown & unsure]) & (stats[:, cv.CC_STAT_AREA] < np.count_nonzero(taken))
    if kept is not None:
        rest[ids[kept]] = False
    rest[0] = False
    return rest[ids]


def _save_shade(work_dir, gone, unsure):
    for name, mask in zip(SHADE_MASKS, (gone, unsure)):
        _save_optional_mask(Path(work_dir) / f"{name}.png", mask)


def measured_shade(result, shape):
    """(gone, unsure), bool (H, W): the shade and reflection on the ground that this result's drafts showed to have gone with the thing.

    `unsure` is part of `gone` and stays in the picture until a caller says whose it is.
    Results without a shade measurement have two empty masks."""
    return tuple(_shade_mask(result.get("_stage_dir"), name, shape) for name in SHADE_MASKS[:2])


def _reaches_cut(shade, box):
    """Whether `shade` lies on an edge of the draft's `box` that is no edge of the picture: there it would end in a straight cut."""
    h, w = shade.shape
    x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
    k = max(2, round(max(h, w) / 480))                  # shade is measured in a small copy
    inside = shade[y0:y1, x0:x1]
    edges = (x0 > 0 and inside[:, :k].any(), x1 < w and inside[:, -k:].any(), y0 > 0 and inside[:k].any(), y1 < h and inside[-k:].any())
    return any(edges)


def place_mask(folder, mark, shape, more=""):
    """bool (H, W): the paint of the numbered place `mark`, saved beside the drafts."""
    return _shade_mask(folder, f"place_{mark.replace('#', 'N')}{more}", shape)


def _shade_places(folder, shape, old=(), *, boxes=(), dark=None) -> list[dict]:
    """The numbered parts (`ground_shade.numbered`) of the shade measured in `folder`: `old` as they were, and what none of them holds.

    What lies on an answered place or in one of the caller's `boxes` was answered with it. `dark`: what is gone there has a number already."""
    import numpy as np
    import ground_shade

    rows = [row for row in old if row["mark"][0] == "S"]
    number, rows = max((row["number"] for row in rows), default=0), [row for row in rows if not row.get("void")]
    answered = [row for row in old if row.get("answer") and not row.get("void")]
    named = _loss_exclusions(shape, *(row["mask"] for row in (*rows, *answered)), *(row["outline"] for row in answered if row.get("outline") is not None), boxes=boxes)
    gone, unsure = (_shade_mask(folder, name, shape) for name in SHADE_MASKS[:2])
    for row in rows:                                    # measured again, it may go now and stay then
        if (gone & row["mask"]).any():
            row["goes"] = bool(np.count_nonzero(unsure & row["mask"]) * 2 <= np.count_nonzero(gone & row["mask"]))
    for part in ground_shade.numbered(gone, unsure):
        if np.count_nonzero(part["mask"] & named) * 2 <= part["pixels"] and (dark is None or part["goes"] or np.count_nonzero(part["mask"] & dark) * 2 <= part["pixels"]):
            number += 1
            rows.append({"mark": f"S{number}", "number": number, "boxes": [part["box"]], **{k: part[k] for k in ("box", "pixels", "goes", "mask")}})
    for row in rows:
        mark, box = row["mark"], row["box"]
        row["say"] = (f"{mark} {box}: answered, it {row['answer']}." if row.get("answer") else
                      f'{mark} at {box} was taken as shade or reflection of the thing. On rejoin write "stays": ["{mark}"] to keep it.' if row["goes"] else
                      f'{mark} at {box} is gone in the drafts, but it may belong to something else, so it stays. On rejoin write "goes_too": ["{mark}"] to take it. '
                      "A shade that two share: name its number, and each draft shows what is left of it; take the draft that has the shadow of the one who stays.")
    return rows


def _numbers_given(places, old=()) -> dict:
    """{"P": 3, "B": 1}: the highest number of each kind on this sheet and the ones before it. No later sheet gives one of them again."""
    given: dict = {}
    for row in (*places, *old):
        if row["mark"][0] != "#":
            given[row["mark"][0]] = max(given.get(row["mark"][0], 0), row["number"])
    return given


def _old_places(meta, folders, shape) -> list[dict]:
    """The numbered places of the sheet that is joined again, each with its paint on the whole canvas (`mask`).

    A `void` row is a number that was given before and names nothing any more."""
    import numpy as np

    rows = [{"boxes": [row["box"]], **row} for row in meta.get("places") or ()]
    for row in rows:
        row["mask"], row["outline"] = (
            next((mask for mask in (place_mask(folder, row["mark"], shape, more) for folder in folders) if mask.any()), np.zeros(shape, bool))
            for more in ("", "_stays"))
        if not row["mask"].any():
            row["mask"] = _loss_exclusions(shape, boxes=[{"box": box} for box in row["boxes"]])
    shade = next((folder for folder in folders if (Path(folder) / f"{SHADE_MASKS[0]}.png").is_file()), None)
    if shade is not None and not any(row["mark"][0] == "S" for row in rows):        # an older sheet has its answers in two masks
        kept, taken = (_shade_mask(shade, name, shape) for name in SHADE_MASKS[2:])
        for row in _shade_places(shade, shape, dark=_loss_exclusions(shape, *(row["mask"] for row in rows if row.get("dark")))):
            said = next((way for way, mask in (("stays", kept), ("goes", taken)) if np.count_nonzero(row["mask"] & mask) * 2 > row["pixels"]), None)
            rows.append({**row, **({"answer": said} if said else {})})
    marks = {row["mark"] for row in rows}
    return rows + [{"mark": f"{kind}{number}", "number": number, "void": True}
                   for kind, number in (meta.get("numbers_given") or {}).items() if f"{kind}{number}" not in marks]


def _with_answers(places, answers, outlines, shape) -> list[dict]:
    """`places` with the new `answers`, {"P1": "goes", "S2": "stays"}; a later answer for a place replaces the older one.

    `outlines`: {mark: mask or path}, what a finder saw at a place that stays, or the shared piece that `#5` is."""
    import numpy as np

    rows, outlines = {row["mark"]: row for row in places}, outlines or {}
    for mark, said in (answers or {}).items():
        found = _as_mask_bool(outlines[mark], shape) if mark in outlines else None
        if mark[0] == "#" and found is not None:
            ys, xs = np.nonzero(found)
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            rows[mark] = {"mark": mark, "number": int(mark[1:]), "name": f"the shared piece {mark}", "box": box, "boxes": [box], "mask": found}
        elif rows.get(mark, {"void": True}).get("void"):
            known = [name for name, row in rows.items() if not row.get("void")]
            raise ValueError(f"The sheet of the run in `rejoin` has no {mark}; it has {', '.join(known) or 'no numbered places'}.")
        elif found is not None:
            rows[mark]["outline"] = found
        rows[mark]["answer"] = said
        rows[mark]["say"] = f"{mark} {rows[mark]['box']}: answered, it {said}."
    return list(rows.values())


def _answer_boxes(places) -> list[dict]:
    """The boxes in which the draft counts because of an answer: the pieces of each place that goes."""
    return [{"name": row["mark"], "box": list(box)} for row in places if row.get("answer") == "goes" and row["mark"][0] in "PB" and not row.get("alike") for box in row["boxes"]]


def _answer_shade(places, shape):
    """(kept, taken), bool (H, W), of the numbered shade; None without an answer."""
    kept, taken = (_loss_exclusions(shape, *(row["mask"] for row in places if row["mark"][0] == "S" and row.get("answer") == said)) for said in ("stays", "goes"))
    return (kept, taken) if kept.any() or taken.any() else None


def _answer_firm(places, shape):
    """bool (H, W): the numbered places that the caller said stay; None without one."""
    rows = [row for row in places if row.get("answer") == "stays" and row["mark"][0] in "PB#"]
    return _loss_exclusions(shape, *(mask for row in rows for mask in (row["mask"], row.get("outline")) if mask is not None)) if rows else None


def answered_paint(result, folders, shape):
    """(source, draft) masks for the explicit answers that survive a rejoin."""
    places = _old_places(result, folders, shape)
    shade = _answer_shade(places, shape)
    source = _loss_exclusions(shape, _answer_firm(places, shape), shade[0] if shade else None)
    draft = _loss_exclusions(shape, shade[1] if shade else None,
                             *(row["mask"] for row in places
                               if row.get("answer") == "goes" and (row["mark"].startswith("#") or row.get("alike"))),
                             boxes=_answer_boxes(places))
    return source, draft


def _join_plate_worker(task):
    """Evaluate one raw plate (connected join + optional tight join + checks) inside a worker process."""
    import numpy as np
    import stay_shift

    (
        sid, draft_arr, box, kind, sd, engine, raw_p, dbox, way, said_entry,
        conn_hit, tight_hit, retain_tight, ctx,
    ) = task
    (
        src, thing, thing_or_leaves, thing_name, style_info, style_mode, confirmed_remove,
        protect, neighbours_alpha, neighbour_items, goes_too_mask, named_go,
        go_items_list, go_boxes_list, feather, include_unfit, need_look,
        source_alpha, keep_matched, firm, unsure, leaves, taken_away, strongly, strong, mark,
    ) = ctx
    h, w = src.shape[:2]

    def _coverage_gaps(db):
        if db is None:
            return 0, 0
        cx0, cy0, cx1, cy1 = (int(v) for v in db)
        cx0, cy0 = max(0, cx0), max(0, cy0)
        cx1, cy1 = min(w, cx1), min(h, cy1)
        in_box = np.zeros((h, w), dtype=bool)
        if cx1 > cx0 and cy1 > cy0:
            in_box[cy0:cy1, cx0:cx1] = True
        uncov_go = int((named_go & ~in_box).sum()) if named_go is not None else 0
        for item in go_boxes_list:
            b = item.get("box") if isinstance(item, dict) else item
            if isinstance(b, (list, tuple)) and len(b) == 4:
                bx0, by0, bx1, by1 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
                if bx1 > bx0 and by1 > by0:
                    uncov_go += int((~in_box[by0:by1, bx0:bx1]).sum())
        uncov_th = int((thing & ~in_box).sum())
        return uncov_go, uncov_th

    moved = _moved_stays(src, draft_arr, box, thing, neighbour_items)
    step_cache: dict = {}
    records = []

    def eval_one(cid, follow_connected, cached_hit, compare_patch=None):
        if cached_hit[0]:
            p_out, p_mk, p_box, cstats_in = cached_hit[1]
            cstats = dict(cstats_in)
            fresh = None
        else:
            p_out, p_mk, p_box, cstats_raw = _composite_wide_soft(
                src, draft_arr, thing_or_leaves, crop_box=box, feather=feather,
                style_info=style_info, protect=protect, pixel_art=False,
                neighbours=neighbours_alpha, neighbour_items=neighbour_items,
                goes_too=named_go, goes_too_boxes=go_boxes_list,
                follow_connected=follow_connected,
                return_patch_only=True, confirmed_remove=confirmed_remove, painted_hole=(way == "hole"),
                source_alpha=source_alpha, firm=firm, kept_shade=unsure, taken_shade=leaves, _step_cache=step_cache,
            )
            fresh = (p_out, p_mk, p_box, dict(cstats_raw))
            cstats = dict(cstats_raw)
        matched = cstats.pop("matched_patch", None)
        if unsure.any() and cstats.get("pasted_back"):
            cstats["pasted_back"] = [
                row for row in cstats["pasted_back"]
                if 2 * np.count_nonzero(unsure[row["box"][1]:row["box"][3], row["box"][0]:row["box"][2]] & row["mask"]) < np.count_nonzero(row["mask"])
            ]
        if compare_patch is not None and compare_patch.shape == p_out.shape:
            diff_px = int(np.count_nonzero(np.max(np.abs(p_out.astype(np.int16) - compare_patch.astype(np.int16)), axis=-1) > 12))
            vis_min = max(32, int(0.0005 * p_out.shape[0] * p_out.shape[1]))
            if diff_px < vis_min:
                records.append((not follow_connected, fresh, None, None, None, None))
                return cstats, p_out
        px0, py0, px1, py1 = p_box
        go_patch = goes_too_mask[py0:py1, px0:px1] if goes_too_mask is not None else None
        go_items_patch = [(gn, _as_mask_bool(gm, (h, w))[py0:py1, px0:px1]) for gn, gm in go_items_list]
        go_boxes_patch = _shift_boxes(go_boxes_list, px0, py0, px1 - px0, py1 - py0)
        ign_patch = None
        if neighbours_alpha is not None:
            ign_patch = np.asarray(neighbours_alpha[py0:py1, px0:px1], dtype=np.float32) > 0.0
        if protect is not None:
            p_sub = np.asarray(protect[py0:py1, px0:px1], dtype=bool)
            ign_patch = p_sub if ign_patch is None else (ign_patch | p_sub)
        chk = check_candidate(
            src[py0:py1, px0:px1], p_out, thing[py0:py1, px0:px1], p_mk,
            label=thing_name, goes_too=go_patch,
            goes_too_items=go_items_patch, goes_too_boxes=go_boxes_patch,
            ignore_border=ign_patch, _step_cache=step_cache, _cache_box=p_box,
        )
        notes = list(chk["issues"])
        if mark is not None and sid.startswith("hole_colour_"):
            from PIL import Image

            marked, colour = mark
            window = np.s_[py0:py1, px0:px1]
            raw_rgb = draft_arr
            if box is None and raw_rgb.shape[:2] == (h, w):
                raw_rgb = raw_rgb[window]
            if raw_rgb.shape[:2] != p_out.shape[:2]:
                raw_rgb = np.asarray(Image.fromarray(raw_rgb).resize(
                    (p_out.shape[1], p_out.shape[0]), Image.Resampling.NEAREST))
            marker_note, remainder = _remaining_hole_colour(src[window], raw_rgb, marked[window], colour)
            if marker_note:
                if marker_note == "hole_colour_remains":
                    chk["passed"] = False
                notes.append(marker_note)
                chk["findings"][marker_note] = {"largest_patch_pixels": remainder}
        elif confirmed_remove and sid.startswith("hole_colour_"):
            notes.append("hole_colour_unverified")
        for key in ("shadow_note", "tone_step_note", "taken_shade_note", "taken_moved_note"):
            if seam_note := (cstats.get("seam") or {}).get(key):
                notes.append(seam_note["say"])
        if leaves.any():
            there = strongly[py0:py1, px0:px1]
            step = np.abs(p_out.astype(np.int16) - src[py0:py1, px0:px1]).max(axis=2)
            same = 3 * step < taken_away[py0:py1, px0:px1]
            if np.count_nonzero(same & there) > .25 * strong:
                notes.append(_SHADE_STAYED)
            if dbox is not None and _reaches_cut(strongly, dbox):
                notes.append("the shade of the thing runs on beyond this draft")
        lost_nbs = list(cstats.get("lost_neighbours") or ())
        for row in cstats.get("neighbour_checks") or ():
            if row["gone_in_draft"]:
                notes.append(f"{row['name']} was gone in the raw draft (kept from source)" if row["kept_from_source"]
                             else f"{row['name']} is gone as well")
        if lost_nbs:
            chk["passed"] = False
        notes.extend(stay_shift.say(row) for row in moved)
        uncov_go, uncov_th = _coverage_gaps(dbox)
        uncov_entry = None
        if uncov_go > 0 or uncov_th > 0:
            cstats["draft_covers_request"] = False
            cstats["fits"] = False
            chk["passed"] = False
            if uncov_go > 0:
                cstats["draft_uncovered_goes_too_pixels"] = uncov_go
                cstats["goes_too_pixels"] = int(goes_too_mask.sum()) if goes_too_mask is not None else 0
                if "draft_does_not_cover_goes_too" not in notes:
                    notes.append("draft_does_not_cover_goes_too")
            if uncov_th > 0:
                cstats["draft_uncovered_target_pixels"] = uncov_th
                if "draft_does_not_cover_target" not in notes:
                    notes.append("draft_does_not_cover_target")
            if follow_connected:
                uncov_entry = {
                    "id": cid,
                    "draft_box": list(dbox),
                    "uncovered_goes_too_pixels": uncov_go,
                    "uncovered_target_pixels": uncov_th,
                }
        else:
            cstats["draft_covers_request"] = True

        if cstats.get("wide_change_taken") and "wide_change_taken" not in notes:
            notes.append("wide_change_taken")
        if cstats.get("far_change_taken") and "far_change_taken" not in notes:
            notes.append("far_change_taken")
        if cstats.get("ring_nothing_in_common") and "ring_nothing_in_common" not in notes:
            notes.append("ring_nothing_in_common")
        if not cstats.get("line_border_fits", True) and "line_border_broken" not in notes:
            notes.append("line_border_broken")
        p_rem = cstats.pop("_patch_removed", None)
        cand = {
            "id": cid,
            "mode": kind,
            "way": way,
            "join_variant": "connected" if follow_connected else "tight",
            "seed": sd,
            "raw_path": raw_p,
            "draft_box": list(dbox) if dbox is not None else None,
            "engine": engine,
            **said_entry,
            "patch": p_out,
            "patch_mask": p_mk,
            **({"patch_removed": p_rem} if p_rem is not None else {}),
            "patch_box": list(p_box),
            **({"patch_matched": matched} if keep_matched and matched is not None else {}),
            "neighbour_lost": bool(lost_nbs),
            "lost_neighbours": lost_nbs,
            **({"moved_stays": moved} if moved else {}),
            "notes": notes,
            "issues": notes,
            "passed": chk["passed"],
            "findings": chk["findings"],
            "composite": cstats,
        }
        failed_entry = None
        if not cstats.get("fits", True):
            if "join_not_fit" not in notes:
                notes.append("join_not_fit")
            failed_entry = {
                "id": cid, "mode": kind, "join_variant": cand["join_variant"],
                "seed": sd, "engine": engine,
                **said_entry,
                "raw_path": raw_p,
                "draft_box": cand["draft_box"],
                "notes": notes,
                "composite": {k: [{n: v for n, v in row.items() if n != "mask"} for row in rows] if k in ("also_gone", "pasted_back") else rows
                              for k, rows in cstats.items()},
            }
            if not include_unfit:
                records.append((not follow_connected, fresh, None, failed_entry, uncov_entry, None))
                return cstats, p_out
        look_entry = None
        if need_look:
            rgba = np.dstack([p_out, np.full(p_out.shape[:2], 255, dtype=np.uint8)])
            look_entry = (cid, (rgba, thing[py0:py1, px0:px1], {
                "pixels": int(thing[py0:py1, px0:px1].sum()), "scene": True,
                "detail": chk["findings"]["new_appeared"]["detail"],
            }))
        records.append((not follow_connected, fresh, cand, failed_entry, uncov_entry, look_entry))
        return cstats, p_out

    cstats, conn_patch = eval_one(sid, True, conn_hit)
    if retain_tight or (style_mode == "general" and (
        cstats.get("far_change_taken")
        or int(cstats.get("changed_outside_authorized_pixels", 0)) >= max(32, int(0.002 * conn_patch.shape[0] * conn_patch.shape[1]))
    )):
        eval_one(
            f"{sid}_tight_join", False, tight_hit,
            compare_patch=None if retain_tight or cstats.get("far_change_taken") else conn_patch,
        )
    return sid, records


def _toned_plates(src, raw_plates, aside, work_dir):
    """(the plates in the tone of the source, {id: what the candidate says of it}). A drawing whose tone is near enough stays as it is."""
    import numpy as np
    import removal_tone
    from PIL import Image

    h, w = src.shape[:2]
    out, said = {}, {}
    for sid, (plate, box, kind, seed) in raw_plates.items():
        x0, y0, x1, y1 = box or (0, 0, w, h)
        size = plate.shape[1::-1]
        base, off = src[y0:y1, x0:x1], aside[y0:y1, x0:x1]
        if base.shape[:2] != plate.shape[:2]:
            base = np.asarray(Image.fromarray(base).resize(size, Image.Resampling.BOX if size[0] < x1 - x0 else Image.Resampling.LANCZOS))
            off = np.asarray(Image.fromarray(off).resize(size, Image.Resampling.NEAREST))
        fitted, facts = removal_tone.fitted(base, plate, off)
        if facts:
            said[sid] = {"tone_drift": facts}
        if facts.get("fitted") and box is None:         # the draft base takes the same plate
            path = Path(work_dir) / f"{sid}-toned.png"
            Image.fromarray(fitted).save(path)
            said[sid]["toned_path"] = str(path)
        out[sid] = (fitted, box, kind, seed)
    return out, said


ALIKE_MASKS = ("alike_goes", "alike_ask", "alike_left")


def _alike_beside(src, drafts, thing, goes, kept, folder):
    """`goes` with the flecks that look like those asked for. What is to be asked is kept in `folder` for `_weigh_places`."""
    import numpy as np
    import removal_alike

    stays = _loss_exclusions(thing.shape, *kept)
    # From the thing alone: a rejoin that started from the flecks already taken would reach further each time.
    found = removal_alike.find(src, drafts, thing, stays) or {}
    if found and goes is not None:
        for name in ("goes", "ask", "left"):
            found[name] = found[name] & ~goes
    for name in ALIKE_MASKS:
        mask = found.get(name.removeprefix("alike_"))
        path = Path(folder) / f"{name}.png"
        if mask is None or not mask.any():
            path.unlink(missing_ok=True)
        else:
            _save_optional_mask(path, mask)
    (Path(folder) / "alike.json").write_text(json.dumps({"flecks": bool(found.get("flecks"))}), encoding="utf-8")
    if not found or not found["goes"].any():
        return goes
    return found["goes"] if goes is None else np.asarray(goes, dtype=bool) | found["goes"]


def alike_paint(folder, places, shape):
    """bool (H, W): the flecks that leave with the thing, found or answered. They may still stand in a drawing."""
    masks = [place_mask(folder, row["mark"], shape) if row.get("mask") is None else row["mask"]
             for row in places if row.get("flecks") and row.get("answer") == "goes"]
    return _loss_exclusions(shape, *masks)


def _alike_places(src, candidates, thing, label, old, taken_numbers, folder, *, asked, keep=None) -> list[dict]:
    """The numbered places of the pieces that look like the thing asked for, and the flecks that go painted over where they still stand."""
    import cv2 as cv
    import numpy as np
    import removal_alike

    shape = thing.shape
    try:
        flecks = json.loads((Path(folder) / "alike.json").read_text(encoding="utf-8")).get("flecks")
    except (OSError, ValueError):
        flecks = False
    rows = [row for row in old if row.get("alike") and not row.get("void")]
    known = _loss_exclusions(shape, *(row["mask"] for row in rows))
    drafts = [cand["id"] for cand in candidates]
    number = {"P": taken_numbers.get("P", 0), "D": taken_numbers.get("D", 0)}
    for name, mark in zip(ALIKE_MASKS, "PPD"):
        mask = _shade_mask(folder, name, shape) & ~known
        if name == "alike_ask":  # Lost paint may already have an answerable number.
            mask &= ~asked
        if not mask.any():
            continue
        _, _, stats, _ = cv.connectedComponentsWithStats(cv.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
        pieces = sorted(stats[1:].tolist(), key=lambda one: -one[4])
        ys, xs = np.nonzero(mask)
        number[mark] += 1
        rows.append({"mark": f"{mark}{number[mark]}", "number": number[mark], "alike": True, "flecks": bool(flecks), "count": len(pieces),
                     "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                     "boxes": [[max(0, x), max(0, y), min(shape[1], x + w), min(shape[0], y + h)] for x, y, w, h, _ in pieces[:8]],
                     "pixels": int(mask.sum()), "mask": mask, "drafts": drafts, **({"answer": "goes"} if name == "alike_goes" else {})})
    paint = alike_paint(folder, rows, shape)
    if paint.any():
        for cand in candidates:
            image, taken = _materialize_patch(src, cand["patch"], cand["patch_mask"], tuple(cand["patch_box"]))
            image, more = removal_alike.clear(image, src, paint, keep=keep)
            if not more.any():
                continue
            removed = np.zeros(shape, np.uint8)
            x0, y0, x1, y1 = (int(v) for v in cand["patch_box"])
            if cand.get("patch_removed") is not None:
                removed[y0:y1, x0:x1] = cand["patch_removed"]
                cand["patch_removed"] = np.maximum(removed, more.astype(np.uint8) * 255)
            cand.update(patch=image, patch_mask=np.maximum(taken, more.astype(np.uint8) * 255), patch_box=[0, 0, shape[1], shape[0]])
            cand.pop("patch_matched", None)
    for row in rows:
        mark, at = row["mark"], ", ".join(str(box) for box in row["boxes"][:4]) + (" and more" if row["count"] > 4 else "")
        what = f"{row['count']} {'flecks' if row['flecks'] else 'pieces'} that look like {_with_article(label)}"
        if row.get("answer"):
            row["say"] = (f"{mark}: {what} went along, at {at}. If they belong to the picture, write \"stays\": [\"{mark}\"] on rejoin."
                          if row["answer"] == "goes" else f"{mark} {row['box']}: answered, it stays.")
        elif mark[0] == "D":
            row["say"] = f"{mark}: {what} still stand in every drawing, at {at}. On rejoin write \"goes_too\": [\"{mark}\"] to paint them over from beside."
        else:
            row["say"] = (f"{mark}: a drawing also took {what}, at {at}. The source base has put them back. "
                          f"If they were asked for too, write \"goes_too\": [\"{mark}\"] on rejoin.")
    return rows


def _join_and_collect_candidates(
    src,
    thing,
    thing_name: str,
    raw_plates: dict,
    raw_paths: dict,
    *,
    style_info: dict,
    confirmed_remove: bool = False,
    protect=None,
    neighbours_alpha=None,
    neighbour_items=None,
    goes_too_mask=None,
    goes_too_items=None,
    goes_too_boxes=None,
    feather: float | None = None,
    include_unfit: bool = True,
    look=None,
    work_dir: Path,
    engines: dict[str, str],
    draft_boxes: dict[str, tuple[int, int, int, int] | None],
    ways: dict[str, str] | None = None,
    said: dict[str, dict] | None = None,
    hole_marker=None,
    source_alpha=None,
    ground_shade=None,
    keep_matched=False,
    shade_answers=None,
    standing=(),
    firm=None,
    retained_tight=(),
):
    """Join every raw plate through the one shared join and attach advisory notes.

    `ground_shade`: (gone, unsure), bool masks of the shade that went with the thing; measured in the drafts without it. What is unsure stays.
    `shade_answers`: (kept, taken), bool masks of what the caller said about it. `firm`: bool, numbered places that stay."""
    import numpy as np
    import stay_shift

    h, w = src.shape[:2]
    candidates = []
    failed_joins = []
    uncovered_drafts = []
    look_batch = {}
    style_mode = (style_info or {}).get("style_mode", "general")
    go_items_list = list(goes_too_items or ())
    go_boxes_list = list(goes_too_boxes or ())
    drafts = _plates_on(src, raw_plates, style_mode == "pixel_art")
    if confirmed_remove and style_mode != "pixel_art":
        goes_too_mask = _alike_beside(src, drafts, thing, goes_too_mask, (neighbours_alpha, protect, firm), work_dir)
    if ground_shade is None:
        ground_shade = _measure_shade(src, thing, drafts, stays=neighbours_alpha, standing=standing, protect=protect, goes_too=goes_too_mask,
                                      pixel_art=style_info if style_mode == "pixel_art" else False, work_dir=work_dir, answers=shade_answers, boxes=go_boxes_list)
    else:
        _save_shade(work_dir, *ground_shade)
    unsure = ground_shade[1]
    leaves = ground_shade[0] & ~unsure
    named_go = goes_too_mask
    if leaves.any():
        goes_too_mask = leaves if goes_too_mask is None else goes_too_mask | leaves
    if shade_answers is not None and neighbours_alpha is not None and shade_answers[1].any():     # the draft counts there, on a neighbour too
        neighbours_alpha = np.where(shade_answers[1], 0, neighbours_alpha)
    if unsure.any():                                    # it stays, and no change that runs on from the thing takes it
        neighbours_alpha = np.maximum(unsure.astype(np.float32), 0 if neighbours_alpha is None else neighbours_alpha)
    taken_away = np.zeros((h, w), np.float32)          # how far the middle one of the drafts differs from the source
    if leaves.any():
        ys, xs = np.nonzero(leaves)
        steps = [np.where(seen[ys, xs], np.abs(full[ys, xs].astype(np.int16) - src[ys, xs]).max(axis=1), np.nan) for full, seen in drafts]
        taken_away[ys, xs] = np.nan_to_num(np.nanmedian(np.stack(steps), axis=0))
    del drafts
    strongly = taken_away > 30
    strong = max(1, np.count_nonzero(strongly))
    # Learn what the drawing took from the original pixels. The tone fit
    # cannot use either sure or questioned shade as a sample of staying paint.
    toned = {}
    if confirmed_remove and style_mode != "pixel_art":
        aside = _loss_exclusions((h, w), thing, goes_too_mask, unsure, boxes=go_boxes_list)
        raw_plates, toned = _toned_plates(src, raw_plates, aside, work_dir)
    mark = None
    if confirmed_remove and any(sid.startswith("hole_colour_") for sid in raw_plates):
        if hole_marker is not False:
            from PIL import Image

            if hole_marker is None:
                supplied, footprint = _saved_hole_marker(src, thing, named_go, go_boxes_list,
                                                           neighbours_alpha, protect)
            else:
                supplied = _as_rgb_u8(hole_marker)
                if supplied.shape[:2] != (h, w):
                    supplied = np.asarray(Image.fromarray(supplied).resize((w, h), Image.Resampling.NEAREST))
                footprint = np.any(supplied != src, axis=2)
            choices = [(footprint & np.all(supplied == rgb, axis=2), rgb) for _, rgb in _HOLE_COLOURS]
            mark = max(choices, key=lambda entry: np.count_nonzero(entry[0]))

    def _coverage_gaps(dbox):
        if dbox is None:
            return 0, 0
        cx0, cy0, cx1, cy1 = (int(v) for v in dbox)
        cx0, cy0 = max(0, cx0), max(0, cy0)
        cx1, cy1 = min(w, cx1), min(h, cy1)
        in_box = np.zeros((h, w), dtype=bool)
        if cx1 > cx0 and cy1 > cy0:
            in_box[cy0:cy1, cx0:cx1] = True
        uncov_go = int((named_go & ~in_box).sum()) if named_go is not None else 0
        for item in go_boxes_list:
            b = item.get("box") if isinstance(item, dict) else item
            if isinstance(b, (list, tuple)) and len(b) == 4:
                bx0, by0, bx1, by1 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
                if bx1 > bx0 and by1 > by0:
                    uncov_go += int((~in_box[by0:by1, bx0:bx1]).sum())
        uncov_th = int((thing & ~in_box).sum())
        return uncov_go, uncov_th

    step_cache: dict = {}

    def _run_one(
        cid: str, draft_arr, box, kind: str, sd: int, engine: str, raw_p: str, dbox, *,
        follow_connected: bool, compare_patch=None,
    ):
        sid = cid.removesuffix("_tight_join").removesuffix("_own")
        way = (ways or {}).get(sid, "hole" if sid.startswith("hole_") else "words")
        p_out, p_mk, p_box, cstats = composite_wide_soft(
            src, draft_arr, thing | leaves, crop_box=box, feather=feather,
            style_info=style_info, protect=protect, pixel_art=False,
            neighbours=neighbours_alpha, neighbour_items=neighbour_items,
            goes_too=named_go, goes_too_boxes=go_boxes_list,
            follow_connected=follow_connected,
            return_patch_only=True, confirmed_remove=confirmed_remove, painted_hole=(way == "hole"),
            source_alpha=source_alpha, firm=firm, kept_shade=unsure, taken_shade=leaves, _step_cache=step_cache,
        )
        matched = cstats.pop("matched_patch", None)
        if unsure.any() and cstats.get("pasted_back"):  # that has a number of its own
            cstats["pasted_back"] = [row for row in cstats["pasted_back"]
                                     if 2 * np.count_nonzero(unsure[row["box"][1]:row["box"][3], row["box"][0]:row["box"][2]] & row["mask"]) < np.count_nonzero(row["mask"])]
        if compare_patch is not None and compare_patch.shape == p_out.shape:
            diff_px = int(np.count_nonzero(np.max(np.abs(p_out.astype(np.int16) - compare_patch.astype(np.int16)), axis=-1) > 12))
            vis_min = max(32, int(0.0005 * p_out.shape[0] * p_out.shape[1]))
            if diff_px < vis_min:
                return cstats, p_out
        px0, py0, px1, py1 = p_box
        go_patch = goes_too_mask[py0:py1, px0:px1] if goes_too_mask is not None else None
        go_items_patch = [(gn, _as_mask_bool(gm, (h, w))[py0:py1, px0:px1]) for gn, gm in go_items_list]
        go_boxes_patch = _shift_boxes(go_boxes_list, px0, py0, px1 - px0, py1 - py0)
        ign_patch = None
        if neighbours_alpha is not None:
            ign_patch = np.asarray(neighbours_alpha[py0:py1, px0:px1], dtype=np.float32) > 0.0
        if protect is not None:
            p_sub = np.asarray(protect[py0:py1, px0:px1], dtype=bool)
            ign_patch = p_sub if ign_patch is None else (ign_patch | p_sub)
        chk = check_candidate(
            src[py0:py1, px0:px1], p_out, thing[py0:py1, px0:px1], p_mk,
            label=thing_name, goes_too=go_patch,
            goes_too_items=go_items_patch, goes_too_boxes=go_boxes_patch,
            ignore_border=ign_patch, _step_cache=step_cache, _cache_box=p_box,
        )
        notes = list(chk["issues"])
        if mark is not None and sid.startswith("hole_colour_"):
            from PIL import Image

            marked, colour = mark
            window = np.s_[py0:py1, px0:px1]
            raw_rgb = draft_arr
            if box is None and raw_rgb.shape[:2] == (h, w):
                raw_rgb = raw_rgb[window]
            if raw_rgb.shape[:2] != p_out.shape[:2]:
                raw_rgb = np.asarray(Image.fromarray(raw_rgb).resize(
                    (p_out.shape[1], p_out.shape[0]), Image.Resampling.NEAREST))
            marker_note, remainder = _remaining_hole_colour(src[window], raw_rgb, marked[window], colour, src)
            if marker_note:
                if marker_note == "hole_colour_remains":
                    chk["passed"] = False
                notes.append(marker_note)
                chk["findings"][marker_note] = {"largest_patch_pixels": remainder}
        elif confirmed_remove and sid.startswith("hole_colour_"):
            notes.append("hole_colour_unverified")
        for key in ("shadow_note", "tone_step_note", "taken_shade_note", "taken_moved_note"):
            if seam_note := (cstats.get("seam") or {}).get(key):
                notes.append(seam_note["say"])
        if leaves.any():                                # other drafts show the ground without it; this one drew it again
            there = strongly[py0:py1, px0:px1]
            step = np.abs(p_out.astype(np.int16) - src[py0:py1, px0:px1]).max(axis=2)
            same = 3 * step < taken_away[py0:py1, px0:px1]
            if np.count_nonzero(same & there) > .25 * strong:
                notes.append(_SHADE_STAYED)
            if dbox is not None and _reaches_cut(strongly, dbox):
                notes.append("the shade of the thing runs on beyond this draft")
        lost_nbs = list(cstats.get("lost_neighbours") or ())
        for row in cstats.get("neighbour_checks") or ():
            if row["gone_in_draft"]:
                notes.append(f"{row['name']} was gone in the raw draft (kept from source)" if row["kept_from_source"]
                             else f"{row['name']} is gone as well")
        if lost_nbs:
            chk["passed"] = False
        notes.extend(stay_shift.say(row) for row in shifts[sid])
        uncov_go, uncov_th = _coverage_gaps(dbox)
        if uncov_go > 0 or uncov_th > 0:
            cstats["draft_covers_request"] = False
            cstats["fits"] = False
            chk["passed"] = False
            if uncov_go > 0:
                cstats["draft_uncovered_goes_too_pixels"] = uncov_go
                cstats["goes_too_pixels"] = int(goes_too_mask.sum()) if goes_too_mask is not None else 0
                if "draft_does_not_cover_goes_too" not in notes:
                    notes.append("draft_does_not_cover_goes_too")
            if uncov_th > 0:
                cstats["draft_uncovered_target_pixels"] = uncov_th
                if "draft_does_not_cover_target" not in notes:
                    notes.append("draft_does_not_cover_target")
            if follow_connected:
                uncovered_drafts.append({
                    "id": cid,
                    "draft_box": list(dbox),
                    "uncovered_goes_too_pixels": uncov_go,
                    "uncovered_target_pixels": uncov_th,
                })
        else:
            cstats["draft_covers_request"] = True

        if cstats.get("wide_change_taken") and "wide_change_taken" not in notes:
            notes.append("wide_change_taken")
        if cstats.get("far_change_taken") and "far_change_taken" not in notes:
            notes.append("far_change_taken")
        if cstats.get("ring_nothing_in_common") and "ring_nothing_in_common" not in notes:
            notes.append("ring_nothing_in_common")
        if not cstats.get("line_border_fits", True) and "line_border_broken" not in notes:
            notes.append("line_border_broken")
        p_rem = cstats.pop("_patch_removed", None)
        cand = {
            "id": cid,
            "mode": kind,
            "way": way,
            "join_variant": "connected" if follow_connected else "tight",
            "seed": sd,
            "raw_path": raw_p,
            "draft_box": list(dbox) if dbox is not None else None,
            "engine": engine,
            **(said or {}).get(sid, {}),
            "patch": p_out,
            "patch_mask": p_mk,
            **({"patch_removed": p_rem} if p_rem is not None else {}),
            "patch_box": list(p_box),
            **({"patch_matched": matched} if keep_matched and matched is not None else {}),
            "neighbour_lost": bool(lost_nbs),
            "lost_neighbours": lost_nbs,
            **({"moved_stays": shifts[sid]} if shifts[sid] else {}),
            "notes": notes,
            "issues": notes,
            "passed": chk["passed"],
            "findings": chk["findings"],
            "composite": cstats,
        }
        if not cstats.get("fits", True):
            if "join_not_fit" not in notes:
                notes.append("join_not_fit")
            failed_joins.append({
                "id": cid, "mode": kind, "join_variant": cand["join_variant"],
                "seed": sd, "engine": engine,
                **(said or {}).get(sid, {}),
                "raw_path": raw_p,
                "draft_box": cand["draft_box"],
                "notes": notes,
                "composite": {k: [{n: v for n, v in row.items() if n != "mask"} for row in rows] if k in ("also_gone", "pasted_back") else rows
                              for k, rows in cstats.items()},
            })
            if not include_unfit:
                return cstats, p_out
        candidates.append(cand)
        if look is not None:
            rgba = np.dstack([p_out, np.full(p_out.shape[:2], 255, dtype=np.uint8)])
            look_batch[cid] = (rgba, thing[py0:py1, px0:px1], {
                "pixels": int(thing[py0:py1, px0:px1].sum()), "scene": True,
                "detail": chk["findings"]["new_appeared"]["detail"],
            })
        return cstats, p_out

    import draft_join
    import layer_fill_check as lfc
    import layer_pool
    import layer_saves
    import layer_shadow

    use_pool = (
        h * w >= layer_pool.MIN_PIXELS
        and layer_pool.worker_limit(len(raw_plates)) > 1
        and composite_wide_soft is _ORIG_COMPOSITE_WIDE_SOFT
        and _composite_wide_soft is _ORIG_RAW_COMPOSITE_WIDE_SOFT
        and check_candidate is _ORIG_CHECK_CANDIDATE
        and _moved_stays is _ORIG_MOVED_STAYS
        and layer_pool.unpatched(
            (draft_join, "join"),
            (draft_join, "_register_join"),
            (lfc, "measure"),
            (lfc, "outline"),
            (lfc, "kept"),
            (lfc, "points"),
            (layer_shadow, "shadow_evidence"),
        )
    )
    if use_pool:
        saves = layer_saves.CURRENT.get()
        thing_or_leaves = thing | leaves
        ctx = (
            src, thing, thing_or_leaves, thing_name, style_info, style_mode, confirmed_remove,
            protect, neighbours_alpha, neighbour_items, goes_too_mask, named_go,
            go_items_list, go_boxes_list, feather, include_unfit, look is not None,
            source_alpha, keep_matched, firm, unsure, leaves, taken_away, strongly, strong, mark,
        )
        tasks, key_pairs = [], []
        for sid, (draft_arr, box, kind, sd) in raw_plates.items():
            way = (ways or {}).get(sid, "hole" if sid.startswith("hole_") else "words")
            if saves is not None:
                base_opts = dict(
                    crop_box=box, feather=feather, style_info=style_info, protect=protect, pixel_art=False,
                    neighbours=neighbours_alpha, neighbour_items=neighbour_items,
                    goes_too=named_go, goes_too_boxes=go_boxes_list,
                    return_patch_only=True, confirmed_remove=confirmed_remove, painted_hole=(way == "hole"),
                    source_alpha=source_alpha, firm=firm, kept_shade=unsure, taken_shade=leaves,
                )
                conn_key = saves.finding_key("join", [src, draft_arr, thing_or_leaves, {**base_opts, "follow_connected": True}])
                conn_hit = saves.recalled(conn_key)
                if style_mode == "general" or sid in retained_tight:
                    tight_key = saves.finding_key("join", [src, draft_arr, thing_or_leaves, {**base_opts, "follow_connected": False}])
                    tight_hit = saves.recalled(tight_key)
                else:
                    tight_key, tight_hit = None, (False, None)
            else:
                conn_key = tight_key = None
                conn_hit = tight_hit = (False, None)
            key_pairs.append((conn_key, tight_key))
            tasks.append((
                sid, draft_arr, box, kind, sd, engines[sid], raw_paths[sid], draft_boxes.get(sid),
                way, (said or {}).get(sid, {}), conn_hit, tight_hit, sid in retained_tight, ctx,
            ))
        for (conn_key, tight_key), (_, records) in zip(key_pairs, layer_pool.map_ordered(_join_plate_worker, tasks)):
            for is_tight, fresh, cand, failed_entry, uncov_entry, look_entry in records:
                if fresh is not None and saves is not None:
                    saves.remember(tight_key if is_tight else conn_key, fresh)
                if uncov_entry is not None:
                    uncovered_drafts.append(uncov_entry)
                if failed_entry is not None:
                    failed_joins.append(failed_entry)
                if cand is not None:
                    candidates.append(cand)
                if look_entry is not None:
                    look_batch[look_entry[0]] = look_entry[1]
    else:
        shifts = {}
        for sid, (draft_arr, box, kind, sd) in raw_plates.items():
            shifts[sid] = _moved_stays(src, draft_arr, box, thing, neighbour_items)
            cstats, conn_patch = _run_one(
                sid, draft_arr, box, kind, sd, engines[sid], raw_paths[sid], draft_boxes.get(sid),
                follow_connected=True,
            )
            # Show the tight join beside the connected one whenever connected growth took extra pixels
            # above the outside-change limit (0.2% and 32 px) and the two answers differ visibly.
            if sid in retained_tight or (style_mode == "general" and (
                cstats.get("far_change_taken")
                or int(cstats.get("changed_outside_authorized_pixels", 0)) >= max(32, int(0.002 * conn_patch.shape[0] * conn_patch.shape[1]))
            )):
                _run_one(
                    f"{sid}_tight_join", draft_arr, box, kind, sd, engines[sid], raw_paths[sid], draft_boxes.get(sid),
                    follow_connected=False,
                    compare_patch=None if sid in retained_tight or cstats.get("far_change_taken") else conn_patch,
                )

    if look is not None and look_batch:
        try:
            look(look_batch, work_dir / "look")
            for cand in candidates:
                found = look_batch[cand["id"]][2].get("found") or []
                if found:
                    cand["findings"]["new_appeared"]["found"] = found
                    cand["findings"]["new_appeared"]["ok"] = False
                    if "new_object_found" not in cand["notes"]:
                        cand["notes"].append("new_object_found")
        except Exception as exc:  # noqa: BLE001
            for cand in candidates:
                cand["findings"]["new_appeared"]["look_error"] = f"{type(exc).__name__}: {exc}"[:200]

    for cand in candidates:
        cand.update(toned.get(cand["id"].removesuffix("_tight_join").removesuffix("_own"), {}))
    if candidates:
        for way in ("words", "hole"):
            _apply_cross_candidate_busy([c for c in candidates if c["way"] == way])
        for cand in candidates:
            cand["notes"] = list(dict.fromkeys(cand["notes"] + cand["issues"]))
        candidates.sort(key=_candidate_sort_key)

    return candidates, failed_joins, uncovered_drafts


def _number_places(candidates, key, said, reach=4, old=()) -> list[dict]:
    """One number for one place on all drafts: the findings under `key` that touch are one, the largest first.

    Two touch where their paint lies within `reach` pixels along a side; a corner is not enough. What `stays` put back of one stay is
    apart from that of another. `boxes` keeps the pieces, `mask` is all of them within `box`.
    `old`: the places of the sheet before. They keep number, box and paint; what lies beside them is a place with the next number."""
    import cv2 as cv
    import numpy as np

    def area(box):
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    def shared(a, b):
        return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]

    def around(a, b):
        return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]

    def cut(row, box):
        """The paint of `row` in `box`."""
        out, (x0, y0, x1, y1) = np.zeros((box[3] - box[1], box[2] - box[0]), np.uint8), shared(row["box"], box)
        if x1 > x0 and y1 > y0:
            bx, by = row["box"][:2]
            out[y0-box[1]:y1-box[1], x0-box[0]:x1-box[0]] = row["mask"][y0-by:y1-by, x0-bx:x1-bx]
        return out

    def touch(row, place):
        wide = [row["box"][0] - reach, row["box"][1] - reach, row["box"][2] + reach, row["box"][3] + reach]
        if row.get("stay") != place.get("stay") or not area(shared(wide, place["box"])):
            return False
        near = cv.dilate(cut(row, wide), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8))
        return np.count_nonzero(near & cut(place, wide)) >= min(4 * reach * reach, .5 * np.count_nonzero(row["mask"]))

    found = [(row, cand["id"]) for cand in candidates for row in cand["composite"].get(key) or ()]
    for row, _ in found:
        row.setdefault("mask", np.ones((row["box"][3] - row["box"][1], row["box"][2] - row["box"][0]), bool))
    highest = max((row["number"] for row in old if row["mark"][0] == said[-1]), default=0)      # no number is given twice
    old = [row for row in old if not row.get("void")]
    before, seen = [row for row in old if row["mark"][0] == said[-1]], {}
    for row in before:
        row["drafts"] = []
    for place in old:                                   # an answered place and numbered shade need no second number
        settled = place.get("answer") or place["mark"][0] == "S"
        if not settled and place not in before:
            continue
        near, rest = cv.dilate(place["mask"].astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) > 0, []
        for row, name in found:
            x0, y0, x1, y1 = row["box"]
            hit = row["mask"] & near[y0:y1, x0:x1]
            if not hit.any() or not settled and place.get("stay") != row.get("stay"):
                rest.append((row, name))
                continue
            if not settled:
                seen[name, place["mark"]] = place, seen.get((name, place["mark"]), (place, 0))[1] + int(np.count_nonzero(hit))
                place["drafts"].append(name)
            _, ids, stats, _ = cv.connectedComponentsWithStats((row["mask"] & ~hit).astype(np.uint8), connectivity=8)
            for k, (x, y, w, h, pixels) in enumerate(stats[1:].tolist(), 1):
                if pixels >= LEAST:
                    rest.append(({**row, "box": [x0 + x, y0 + y, x0 + x + w, y0 + y + h], "pixels": pixels, "mask": ids[y:y+h, x:x+w] == k}, name))
        found = rest
    places: list[dict] = []
    for row, name in sorted(found, key=lambda one: -np.count_nonzero(one[0]["mask"])):
        box = row["box"]
        place = next((place for place in places if touch(row, place)), None)
        if place is None:
            place = {"box": box, "boxes": [box], "drafts": [], "mask": row["mask"], **{k: row[k] for k in ("stay", "dark", "lit", "hard") if k in row}}
            places.append(place)
        else:
            whole = around(place["box"], box)
            place.update(mask=(cut(place, whole) | cut(row, whole)) > 0, box=whole)
            for k, piece in enumerate(place["boxes"]):
                if area(shared(piece, box)) >= .5 * min(area(piece), area(box)):
                    place["boxes"][k] = around(piece, box)
                    break
            else:
                place["boxes"].append(box)
        if row.get("hard"):
            place["hard"] = True
        place["drafts"].append(name)
        row["place"] = place
    bitten = {(name, id(row["place"])) for row, name in found if row.get("partly")}
    # The connected and tight joins are two versions of the same drawing.
    # Keeping an extra join on a sheet must not cast a second vote for a place.
    places.sort(key=lambda place: (
        -len({name.removesuffix("_tight_join") for name in place["drafts"] if (name, id(place)) not in bitten}),
        -area(place["box"]),
    ))
    for number, place in enumerate(places, 1 + highest):
        place["number"] = number
    for row, name in found:
        place = row["place"]
        seen[name, place["number"]] = place, seen.get((name, place["number"]), (place, 0))[1] + row.get("pixels", int(np.count_nonzero(row["mask"])))
    for place in (*before, *places):
        place["drafts"] = [cand["id"] for cand in candidates if cand["id"] in place["drafts"]]
    for cand in candidates:
        rows = [{"number": place["number"], "box": place["box"], "pixels": pixels, "say": f"{said}{place['number']} {place['box']}",
                 **{k: place[k] for k in ("stay", "dark", "lit") if k in place}}
                for (name, _), (place, pixels) in seen.items() if name == cand["id"]]
        cand["composite"].pop(key, None)
        if rows:
            cand["composite"][key] = sorted(rows, key=lambda row: row["number"])
        cand["notes"].extend(row["say"] for row in cand["composite"].get(key) or () if row["say"] not in cand["notes"])
        cand["issues"] = cand["notes"]
    return [*before, *places]


def _still_full(src, candidates, box, apart) -> list[str]:
    """The drafts in which the thing in `box` still stands, told by the draft that changed the box most.

    `apart` is left out of the count: the removed thing and what stays."""
    import numpy as np

    x0, y0, x1, y1 = box
    free = ~apart[y0:y1, x0:x1]
    changed = {}
    for cand in candidates:
        shown = src[y0:y1, x0:x1].copy()
        px0, py0, px1, py1 = cand["patch_box"]
        ax0, ay0, ax1, ay1 = max(x0, px0), max(y0, py0), min(x1, px1), min(y1, py1)
        if ax1 > ax0 and ay1 > ay0:
            shown[ay0-y0:ay1-y0, ax0-x0:ax1-x0] = cand["patch"][ay0-py0:ay1-py0, ax0-px0:ax1-px0]
        changed[cand["id"]] = np.linalg.norm(shown.astype(np.float32) - src[y0:y1, x0:x1], axis=2)
    thing = max((free & (delta > 32) for delta in changed.values()), key=np.count_nonzero, default=free & False)
    if np.count_nonzero(thing) < max(64, .02 * np.count_nonzero(free)):
        return []
    return [name for name, delta in changed.items() if np.mean(delta[thing] <= 14) >= .25]


def _stands_out(src, place, thing) -> bool:
    """Whether a place is a thing or a part of one, by its paint: hardly any of what lies round it has the same. A scrap of
    ground, wall or cloth goes on beside itself."""
    import cv2 as cv
    import numpy as np

    x0, y0, x1, y1 = place["box"]
    window = np.s_[max(0, y0 - 12):y1 + 12, max(0, x0 - 12):x1 + 12]
    square, held = np.ones((3, 3), np.uint8), place["mask"][window].astype(np.uint8)
    lab = cv.GaussianBlur(cv.cvtColor(src[window].astype(np.float32) / 255, cv.COLOR_RGB2LAB), (0, 0), 1)
    grown = lambda mask, by: cv.dilate(mask, square, iterations=by) > 0  # noqa: E731
    round_it = grown(held, 8) & ~grown(held, 2) & ~grown(thing[window].astype(np.uint8), 4)
    own = lab[held > 0]
    if not len(own) or not round_it.any():
        return True
    colour = np.median(own, axis=0)
    reach = np.percentile(np.linalg.norm(own - colour, axis=1), 75)
    return float(np.mean(np.linalg.norm(lab[round_it] - colour, axis=1) < reach)) < SAME_AROUND


def _check_outside_redrawn(src, cand, thing, places_union, *, source_alpha=None) -> tuple[dict, list[dict]]:
    """Measure pixels a Source base visibly changed (> 12 of 255) outside its removed mask and numbered places.

    Returns `(finding, changed_parts)` where each changed part holds `box`, `pixels`, and full-canvas `mask`
    so the changed place can be numbered in the picture when the draft exceeds the limit (0.2% and 32 px)."""
    import cv2 as cv
    import numpy as np

    h, w = src.shape[:2]
    px0, py0, px1, py1 = (int(v) for v in cand["patch_box"])
    s_crop = src[py0:py1, px0:px1]
    out_crop = cand["patch"]
    if out_crop.shape[:2] != s_crop.shape[:2]:
        return {"ok": True, "share": 0.0, "pixels": 0, "outside_share": 0.0}, []
    if cand.get("patch_removed") is not None:
        rem = np.asarray(cand["patch_removed"], dtype=np.uint8) >= 128
    else:
        rem = thing[py0:py1, px0:px1]
    allowed = rem | places_union[py0:py1, px0:px1]
    if source_alpha is not None:
        allowed = allowed | (np.asarray(source_alpha, dtype=np.uint8)[py0:py1, px0:px1] < 255)
    comp = cand.get("composite") or {}
    is_hard_pa = comp.get("style_mode") == "pixel_art" and comp.get("soft_border") is False and float(comp.get("gridded_ground_share", 1.0)) >= 0.95
    rim_px = 0 if is_hard_pa else 8
    if rim_px > 0 and allowed.any():
        k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * rim_px + 1, 2 * rim_px + 1))
        allowed_rim = cv.dilate(allowed.astype(np.uint8), k) > 0
    else:
        allowed_rim = allowed
    diff = np.abs(out_crop.astype(np.int16) - s_crop.astype(np.int16)).max(axis=2)
    vis_out = (diff > 12) & ~allowed_rim
    total = max(1, h * w)
    out_share = float(vis_out.sum()) / float(total)
    if not vis_out.any():
        return {"ok": True, "share": 0.0, "pixels": 0, "outside_share": 0.0}, []
    _, ids, stats, _ = cv.connectedComponentsWithStats(vis_out.astype(np.uint8), connectivity=8)
    parts = []
    px = 0
    for cid_k, (cx, cy, cw, ch, area) in enumerate(stats[1:].tolist(), 1):
        if area < 32:
            continue
        px += int(area)
        parts.append({
            "box": [px0 + cx, py0 + cy, px0 + cx + cw, py0 + cy + ch],
            "pixels": int(area),
            "mask": ids[cy:cy + ch, cx:cx + cw] == cid_k,
        })
    share = float(px) / float(total)
    ok = not (share > 0.002 and px >= 32)
    return {"ok": ok, "share": round(share, 4), "pixels": px, "outside_share": round(out_share, 4)}, ([] if ok else parts)


def _weigh_places(src, candidates, thing, label, *, goes_boxes=(), stays=None, vote=False, folder=None, old=(), specks=None, source_alpha=None, protect=None) -> list[dict]:
    """Compare the drafts with each other at the places beside the thing, note what is found and sort the drafts anew.

    - An answered box in which the thing still stands is noted on that draft, as a numbered outline is.
    - `vote`: what most of the drafts without the thing lost beside it probably goes with it. The draft that kept it is noted,
      and at any place one that lost a piece and kept the rest.
    These notes end in "stayed", so `still_there` counts them. Returns the numbered places, each with a `say` for the caller.
    `folder` holds the measured shade and gets the paint of each place, `place_P1.png` ...; `old` are the places of the sheet before.
    `specks`: where to look for small dark ones, bool (H, W)."""
    import numpy as np
    import cv2 as cv

    if not candidates:
        return []
    short = min(thing.shape)
    dots = [] if specks is None else _speck_places(src, candidates, specks, goes_boxes, [row for row in old if row["mark"][0] == "D"])
    old_alike = [row for row in old if row.get("alike")]
    dots = [row for row in dots if not row.get("alike")]
    old = [row for row in old if row["mark"][0] != "D" and not (row.get("alike") and not row.get("answer"))]
    if folder is not None:
        dark = _whole_dark(src, candidates, folder, thing.shape, max(4, round(.005 * short))) if vote else None
        old = [*(row for row in old if row["mark"][0] != "S"), *_shade_places(folder, thing.shape, old, boxes=goes_boxes, dark=dark)]
    bitten = {cand["id"] for cand in candidates if any(row.get("partly") for row in cand["composite"].get("also_gone") or ())}
    lost, pasted = (_number_places(candidates, key, said, max(4, round(.005 * short)), old)
                    for key, said in (("also_gone", _ALSO_GONE_NOTE), ("pasted_back", _PASTED_BACK_NOTE)))
    away = cv.distanceTransform((~thing).astype(np.uint8), cv.DIST_L2, 5)
    near = away <= max(8, round(.015 * short))
    beside = away <= min(.15 * np.sqrt(np.count_nonzero(thing)), .1 * short)      # a thin stick to a flag is in no outline
    apart = near if stays is None else near | (stays > 0)

    everything = []
    for mark, rows in (("P", lost), ("B", pasted)):
        for row in rows:
            if row["mask"].shape != thing.shape:
                x0, y0, x1, y1 = row["box"]
                held, row["mask"] = row["mask"], np.zeros(thing.shape, bool)
                row["mask"][y0:y1, x0:x1] = held
            row["mark"] = f"{mark}{row['number']}"
            everything.append(row)
    lost, pasted = ([row for row in rows if not row.get("answer") and row["drafts"]] for rows in (lost, pasted))        # what is still to be asked

    def stayed(box, name, gone=(), only=None):
        for cand in candidates:
            if cand["id"] in full[tuple(box)] and (only is None or cand["id"] in only):
                cand["notes"].append(f"{'part of ' if cand['id'] in gone else ''}what lies {name} stayed")
                cand["passed"] = False

    full = {tuple(row["box"]): _still_full(src, candidates, row["box"], apart) for row in (*goes_boxes, *lost)}
    for row in goes_boxes:
        stayed(row["box"], f"in the box {list(row['box'])}")
    drafts = [c["id"] for c in candidates if not _is_tight_join(c) and not {"thing_stayed", "leftover_piece"} & set(_candidate_notes(c))]
    along = []
    for place in lost:
        x0, y0, x1, y1 = place["box"]
        took = [name for name in place["drafts"] if name in drafts and name not in full[tuple(place["box"])]]      # not a small piece of it
        place["taken_by"], place["of"] = len(took), len(drafts)
        dark, held = place.get("dark"), place["mask"][y0:y1, x0:x1]
        if vote and not dark and len(took) >= 2 and 2 * len(took) > len(drafts) and (beside[y0:y1, x0:x1] & held).any():
            along.append(place)
        goes, keeps = _answers("P", [place])
        place["say"] = (f"P{place['number']} {place['box']} {'something dark with a hard edge, probably a thing, is gone here in' if place.get('hard') else 'something dark is gone here, a thing or a shadow, in' if dark else 'is also gone in'} "
                        f"{', '.join(place['drafts'])}. On rejoin write {goes} to take it, or {keeps} to find its outline and keep the source.")
    for place in lost if vote else ():
        torn = set() if place.get("dark") else {name for name in place["drafts"] if place in along or name not in bitten}       # a bite is a loss
        stayed(place["box"], f"at P{place['number']}", torn, None if place in along else torn)
    if along:
        goes, keeps = _answers("P", along)
        names = _join_phrases([f"P{place['number']} {place['box']}" for place in along])
        say = (f"{min(place['taken_by'] for place in along)} of {len(drafts)} drafts took away what lies at {names} as well: it probably goes with {_with_article(label)}. "
               f"On rejoin write {goes} to take it. If it stays, write {keeps}."
               f"{' What goes and what stays can be split between the two.' if len(along) > 1 else ''}")
        for place in along:
            place.update(goes_along=True, say=say)
    things = [place for place in lost if vote and not place.get("goes_along") and not place.get("dark") and not place.get("lit") and _stands_out(src, place, thing)]
    for cand in candidates if vote else ():
        cand["lost_beside"] = any(cand["id"] in place["drafts"] for place in things)
    for place in pasted:
        place["say"] = (f"B{place['number']} {place['box']}: `stays` put the source{' of ' + place['stay'] if place.get('stay') else ''} back over "
                        f"the change in {', '.join(place['drafts'])}. On rejoin write {_answers('B', [place])[0]} to take the draft there.")
    everything += [row for row in old if row["mark"][0] in "S#"] + dots
    places_union = np.zeros(thing.shape, bool)
    for row in everything:
        m = row.get("mask")
        if m is not None and m.shape == thing.shape:
            places_union |= m
        elif row.get("box"):
            bx0, by0, bx1, by1 = (int(v) for v in row["box"])
            places_union[max(0, by0):by1, max(0, bx0):bx1] = True
    outside_found: list[tuple[dict, dict]] = []
    for cand in candidates:
        if _is_tight_join(cand):
            continue
        chk_b, out_parts = _check_outside_redrawn(src, cand, thing, places_union, source_alpha=source_alpha)
        cand.setdefault("findings", {})["outside_redrawn"] = chk_b
        if not chk_b["ok"]:
            cand["far_outside_redrawn"] = True
            cand["passed"] = False
            if "changed_outside_removed" not in cand["notes"]:
                cand["notes"].append("changed_outside_removed")
            cand["issues"] = cand["notes"]
            for part in out_parts:
                outside_found.append((part, cand))
    if outside_found:
        next_p = max((row["number"] for row in (*everything, *old) if row["mark"][0] == "P"), default=0)
        reach = max(12, round(.015 * short))
        out_places: list[dict] = []
        # Group nearby components per candidate first so one redrawn feature becomes one clean numbered place.
        grouped_found: list[tuple[dict, dict]] = []
        by_cand: dict[str, list[dict]] = {}
        cand_map: dict[str, dict] = {}
        for part, cand in outside_found:
            by_cand.setdefault(cand["id"], []).append(part)
            cand_map[cand["id"]] = cand
        for cid_k, cparts in by_cand.items():
            big = [p for p in cparts if p["pixels"] >= 120] or cparts
            c_merged: list[dict] = []
            for p in sorted(big, key=lambda one: -one["pixels"]):
                bx0, by0, bx1, by1 = p["box"]
                fm = np.zeros(thing.shape, bool)
                fm[by0:by1, bx0:bx1] = p["mask"]
                hit = None
                for cm in c_merged:
                    mx0, my0, mx1, my1 = cm["box"]
                    if bx0 - reach <= mx1 and bx1 + reach >= mx0 and by0 - reach <= my1 and by1 + reach >= my0:
                        dil = cv.dilate(cm["mask"].astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
                        if (dil & fm).any():
                            hit = cm
                            break
                if hit is None:
                    c_merged.append({"box": list(p["box"]), "pixels": p["pixels"], "mask": fm})
                else:
                    hit["mask"] |= fm
                    hit["pixels"] += p["pixels"]
                    hit["box"] = [min(hit["box"][0], bx0), min(hit["box"][1], by0),
                                  max(hit["box"][2], bx1), max(hit["box"][3], by1)]
            for cm in sorted(c_merged, key=lambda one: -one["pixels"])[:6]:
                grouped_found.append((cm, cand_map[cid_k]))
        for part, cand in sorted(grouped_found, key=lambda one: -one[0]["pixels"]):
            bx0, by0, bx1, by1 = part["box"]
            full_m = part["mask"]
            merged = None
            for pl in out_places:
                px0, py0, px1, py1 = pl["box"]
                if bx0 - reach <= px1 and bx1 + reach >= px0 and by0 - reach <= py1 and by1 + reach >= py0:
                    dil = cv.dilate(pl["mask"].astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
                    if (dil & full_m).any():
                        merged = pl
                        break
            if merged is None:
                next_p += 1
                merged = {
                    "mark": f"P{next_p}", "number": next_p,
                    "box": list(part["box"]), "boxes": [list(part["box"])],
                    "drafts": [cand["id"]], "mask": full_m.copy(), "outside_changed": True,
                }
                out_places.append(merged)
            else:
                merged["mask"] |= full_m
                merged["box"] = [min(merged["box"][0], bx0), min(merged["box"][1], by0),
                                 max(merged["box"][2], bx1), max(merged["box"][3], by1)]
                merged["boxes"].append(list(part["box"]))
                if cand["id"] not in merged["drafts"]:
                    merged["drafts"].append(cand["id"])
            comp_ag = cand.setdefault("composite", {}).setdefault("also_gone", [])
            say_p = f"{_ALSO_GONE_NOTE}{merged['number']} {merged['box']}"
            existing_ag = next((r for r in comp_ag if r["number"] == merged["number"]), None)
            if existing_ag is None:
                comp_ag.append({"number": merged["number"], "box": list(merged["box"]), "pixels": part["pixels"], "say": say_p})
            else:
                existing_ag["box"] = list(merged["box"])
                existing_ag["pixels"] += part["pixels"]
                existing_ag["say"] = say_p
        for pl in out_places:
            pl["drafts"] = [c["id"] for c in candidates if c["id"] in pl["drafts"]]
            goes, keeps = _answers("P", [pl])
            pl["say"] = (
                f"{pl['mark']} {pl['box']} changed staying paint outside the removed area in {', '.join(pl['drafts'])}. "
                f"On rejoin write {keeps} to keep the source there, or {goes} if it should go."
            )
            everything.append(pl)
        for cand in candidates:
            if cand.get("far_outside_redrawn"):
                for r in (cand.get("composite") or {}).get("also_gone") or ():
                    if r["say"] not in cand["notes"]:
                        cand["notes"].append(r["say"])
                cand["issues"] = cand["notes"]
    if folder is not None and vote:
        everything = [row for row in everything if not row.get("alike")]
        numbered = [row for row in everything if not row.get("void")]
        asked = _loss_exclusions(thing.shape, *(row["mask"] for row in numbered if row["mark"].startswith("P")))
        everything += _alike_places(
            src, candidates, thing, label, old_alike, _numbers_given(numbered, [*old, *old_alike]), folder,
            asked=asked, keep=_loss_exclusions(thing.shape, stays, protect, _answer_firm(old_alike, thing.shape)),
        )
    candidates.sort(key=_candidate_sort_key)
    for row in everything:
        paint, outline = row.pop("mask"), row.pop("outline", None)
        if folder is not None:
            for mask, more in ((paint, ""), (outline, "_stays")):
                _save_optional_mask(Path(folder) / f"place_{row['mark'].replace('#', 'N')}{more}.png", mask)
    return [{"mark": row["mark"], **row} for row in everything]


def _whole_dark(src, candidates, folder, shape, reach):
    """bool (H, W): the dark places that the drafts lost, each with the unsure shade that touches it. A black thing beside the one that goes
    is found in two halves, one here and one as shade, and is one place. A finding with a `hard` edge in the source is rather a thing."""
    import cv2 as cv
    import numpy as np
    import ground_shade

    halves = [part["mask"] for part in ground_shade.numbered(*(_shade_mask(folder, name, shape) for name in SHADE_MASKS[:2])) if not part["goes"]]
    grey = cv.cvtColor(src, cv.COLOR_RGB2GRAY).astype(np.float32)
    steep = np.hypot(cv.Sobel(grey, cv.CV_32F, 1, 0), cv.Sobel(grey, cv.CV_32F, 0, 1)) / 4
    out = np.zeros(shape, bool)
    for row in (row for cand in candidates for row in cand["composite"].get("also_gone") or () if row.get("dark")):
        held, (x0, y0, x1, y1) = np.zeros(shape, bool), row["box"]
        held[y0:y1, x0:x1] = row.get("mask", True)
        edge = cv.morphologyEx(held.astype(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        if np.percentile(steep[edge], 75) >= HARD_EDGE:
            row["hard"] = True
        near = cv.dilate(held.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) > 0
        more = [half for half in halves if (half & near).any() and np.count_nonzero(half) <= HALF * np.count_nonzero(held)]
        if more:
            held |= np.logical_or.reduce(more)
            ys, xs = np.nonzero(held)
            x0, y0, x1, y1 = (int(v) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            row.update(box=[x0, y0, x1, y1], mask=held[y0:y1, x0:x1], pixels=int(np.count_nonzero(held)))
        out |= held
    return out


def _speck_places(src, candidates, free, boxes, old) -> list[dict]:
    """The numbered small dark specks (`draft_specks`) of the drafts inside `free`. One that the caller answered with "goes", or drew a
    small box over, is painted over in the draft; the others are asked."""
    import draft_specks
    import numpy as np

    def over(box, one, more=4):
        return box[0] < one[2] + more and one[0] < box[2] + more and box[1] < one[3] + more and one[1] < box[3] + more

    small = [row["box"] for row in boxes if max(row["box"][2] - row["box"][0], row["box"][3] - row["box"][1]) <= SPECK_BOX]
    number, rows = max((row["number"] for row in old), default=0), [{**row, "drafts": []} for row in old if not row.get("void")]
    for cand in candidates:
        cand["composite"].pop("specks", None)
        image, taken = _materialize_patch(src, cand["patch"], cand["patch_mask"], tuple(cand["patch_box"]))
        x0, y0, x1, y1 = (int(v) for v in cand["patch_box"])
        for spot in draft_specks.find(image, free & (taken > 0)):
            row = next((row for row in rows if over(row["box"], spot["box"])), None)
            if row is not None and row.get("answer") == "stays":
                continue
            said = [*([row["box"]] if row is not None and row.get("answer") == "goes" else []), *(box for box in small if over(box, spot["box"], 0))]
            if said:
                image, wide = draft_specks.fill(image, spot["mask"], free & _loss_exclusions(free.shape, boxes=[{"box": box} for box in said]))
                cand["patch"] = image[y0:y1, x0:x1].copy()
                cand["patch_mask"] = np.maximum(cand["patch_mask"], wide[y0:y1, x0:x1].astype(np.uint8) * 255)
                cand["notes"].append(f"a small dark speck at {spot['box']} was painted over")
                continue
            if row is None:
                number += 1
                asked = draft_specks.area(spot["mask"], free)           # all that a "goes" may change
                ys, xs = np.nonzero(asked)
                box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                row = {"mark": f"D{number}", "number": number, "box": box, "boxes": [box], "pixels": spot["pixels"], "mask": asked, "drafts": []}
                rows.append(row)
            row["drafts"].append(cand["id"])
            cand["composite"].setdefault("specks", []).append({"number": row["number"], "box": spot["box"], "pixels": spot["pixels"], "say": f"D{row['number']} {spot['box']}"})
    for row in rows:
        row["say"] = (f"{row['mark']} {row['box']}: answered, it {row['answer']}." if row.get("answer") else
                      f"{row['mark']} {row['box']}: a small dark speck in the freed place of {', '.join(row['drafts'])}. "
                      f'On rejoin write "goes_too": ["{row["mark"]}"] to paint it over from beside, or "stays": ["{row["mark"]}"] to leave it.')
    return rows


def _answers(mark, places) -> tuple[str, str]:
    """The two lines for these places: the draft goes in at the pieces alone, a finder looks at the whole."""
    names = json.dumps([f"{mark}{place['number']}" for place in places])
    return f'"goes_too": {names}', f'"stays": {names}'


def _find_touching_unnamed_elements(thing_mask, elements, *, nb_mask=None, go_mask=None, nb_names=(), go_names=()):
    """In a layer set (`elements`), find non-shadow elements touching `thing_mask` that were not named in stays or goes_too."""
    import numpy as np
    from scipy import ndimage

    if not elements:
        return []
    h, w = thing_mask.shape[:2]
    near = ndimage.binary_dilation(thing_mask, iterations=max(6, int(round(0.015 * min(h, w)))))
    named_norm = {_norm_label(n) for n in (*nb_names, *go_names) if n}
    out = []
    for row in elements:
        if row.get("role") in ("shadow", "reflection"):
            continue
        rm = row.get("mask")
        if rm is None:
            continue
        rb = _as_mask_bool(rm, (h, w))
        n_el = int(rb.sum())
        if n_el < 32 or not (rb & near).any():
            continue
        if float((rb & thing_mask).sum()) / max(1, n_el) >= 0.70:
            continue  # this is the target itself
        rname = " ".join(str(row.get("name") or "").replace("_", " ").split())
        if rname and _norm_label(rname) in named_norm:
            continue
        if nb_mask is not None and float((rb & nb_mask).sum()) / max(1, n_el) >= 0.50:
            continue
        if go_mask is not None and float((rb & go_mask).sum()) / max(1, n_el) >= 0.50:
            continue
        out.append((rname or f"layer_{len(out) + 1}", rb))
    return out


def fill_behind(
    picture,
    thing_mask,
    thing_name: str,
    *,
    belongs=None,
    remove_belongs=None,
    behind: str | None = None,
    stands_on: str | None = None,
    elements=None,
    recipe: dict | None = None,
    seeds: tuple[int, int] = DEFAULT_SEEDS,
    runner=None,
    code_root=None,
    stage=None,
    keep: bool = False,
    look=None,
    extra_words: str | None = None,
    feather: float | None = None,
    recipe_mode: str | None = None,
    priority: int = 3,
    edit_model: str = DEFAULT_EDIT_MODEL,
    prompt: str | None = None,
    drafts: list[dict] | None = None,
    choose: str | int | None = None,
    unattended: bool = False,
    protect=None,
    pixel_art: bool | None = None,
    stays=None,
    neighbours=None,
    goes_too=None,
    include_unfit: bool = True,
    max_neighbour_retries: int = 2,
    show_target: str = "words",
    hole_prompt: str | None = None,
    crop_context=None,
    confirmed_remove: bool = False,
    standing=(),
    answers=None,
    outlines=None,
) -> dict:
    """Generate behind-fill candidates, join by measured style, attach advisory notes, and return for choice.

    - Measures picture style (`pixel_art`, `flat_vector`, or `general`) and reports it in `style_mode` /
      `style_measured`:
      - `pixel_art`: nearest-neighbor integer upscale near 1 MP, grid+palette recovery, exact pixel join.
      - `flat_vector`: neighbouring-surface palette snap, binary join along colour edges, zero soft blend.
      - `general`: extended `draft_join.py`, bounded to a local crop window on large canvases (>1536 px)
        so 4000x4000 pictures stay well inside 8 GB RAM.
    - `neighbours` (mask, box, named layer row, or list) keeps those things from source even where the draft
      changed them, with a clean edge to the filled place, and names them in the draft prompt.
    - `standing` ([bool mask]): other things in the picture. Only the measure of the shade reads them: shade along one may be its own.
    - `goes_too` (mask, box, named layer row, or list) removes those things with the target however far they
      reach, follows them out to quiet ground, and names them in the draft prompt.
    - Open `edit_model` setting: `"klein-4b"` (default), `"klein-9b"`, `"klein-9b-fp8-denoiser"`,
      `"flux3-klein"`, `"qwenedit"`, `"qwenedit-lightning8"`.
    - `prompt`: the caller's whole sentence, sent as it is instead of the built one and drawn on the whole unmarked picture
      with both seeds. `drafts`: several asks in one call, each {"edit_model"?, "prompt"?} (`removal_drafts`). Each model
      loads once. Every candidate carries its `engine` and `prompt`.
    - `answers`, `outlines`: the caller's word on numbered pieces of the outlines that it was shown (`_with_answers`).
    - Checks are advisory `notes` only and never choose or refuse. Failed joins (`lines_meet == False`) are left
      out of `candidates` unless `include_unfit` is set for inspection. One contact `sheet` shows the place.
    - Returns `status="choose"` when `choose is None and not unattended` (caller inspects `sheet` and calls
      `pick_candidate(res, id)` or `rejoin_behind(res, neighbours=..., goes_too=...)` without a card), or
      `status="not looked at"` picking the best-fitting whole cut when `unattended=True`.
    """
    import shutil
    import numpy as np
    from PIL import Image
    import layer_fill_flat_pixel as lffp
    import paths as art_paths
    import removal_drafts

    if recipe_mode == "direct_masked":
        raise ValueError("direct_masked is no longer offered; use the shared fill")

    asked = {"edit_model": edit_model, "prompt": prompt, "drafts": drafts, "show_target": show_target}
    asks = removal_drafts.check({k: v for k, v in asked.items() if v is not None})
    edit_model = asks[0]["edit_model"]
    built = [ask for ask in asks if "prompt" not in ask]

    src = _as_rgb_u8(picture)
    source_alpha = _source_alpha(picture)
    h, w = src.shape[:2]
    thing = outline = _as_mask_bool(thing_mask, (h, w))
    style_info = lffp.detect_fill_style(src, pixel_art=pixel_art)
    style_mode = style_info["style_mode"]

    merged_stays = _merge_stay_specs(stays, neighbours)
    nb_mask, nb_alpha, nb_names, nb_items, region_notes = _resolve_region_specs(
        merged_stays, (h, w), elements=elements, role="stays", return_items=True,
    )
    go_mask, _, go_names, go_items, go_boxes, go_notes = _resolve_region_specs(
        goes_too, (h, w), elements=elements, role="goes_too", return_items=True, return_boxes=True,
    )
    region_notes = list(dict.fromkeys([*region_notes, *go_notes]))
    prot_bool = _as_mask_bool(protect, (h, w)) if protect is not None else None
    given = list(nb_items), list(go_items)
    old_places, given_alpha = _with_answers([], answers, outlines, (h, w)), nb_alpha
    thing, nb_alpha, nb_items, go_mask, go_items, settled = _settle(
        thing, thing_name, (nb_alpha, nb_items, nb_names), (go_mask, go_items, go_names), boxes=go_boxes, protect=prot_bool, places=old_places,
    )
    region_notes.extend(settled)
    nb_mask = (nb_alpha >= 0.5) if nb_alpha is not None else None

    touching_unnamed_items = _find_touching_unnamed_elements(
        thing, elements, nb_mask=nb_mask, go_mask=go_mask, nb_names=nb_names, go_names=go_names,
    )
    touching_unnamed = [n for n, _ in touching_unnamed_items]
    for un_name, un_mask in touching_unnamed_items:
        region_notes.append(f"{un_name}: touches the thing, not named")
        if unattended:
            # Unattended default: anything touching the thing stays exact from source.
            nb_items.append((un_name, un_mask))
            given[0].append((un_name, un_mask))
            if un_name not in nb_names:
                nb_names.append(un_name)
            nb_alpha = un_mask.astype(np.float32) if nb_alpha is None else np.maximum(nb_alpha, un_mask.astype(np.float32))
            nb_mask = un_mask if nb_mask is None else (nb_mask | un_mask)

    if not thing.any():
        return {
            "status": "not_done",
            "reason": "thing_mask is empty; nothing to remove",
            "proposal": None,
            "image": None,
            "mask": None,
            "sheet": None,
            "style_mode": style_mode,
            "style_measured": {k: v for k, v in style_info.items() if k != "palette_rgb"},
            "edit_model": edit_model,
            "prompt_used": "",
            "belongs_used": [],
            "neighbours_used": nb_names,
            "goes_too_used": go_names,
            "candidates": [],
        }

    layer_signs.guard().ask(thing if go_mask is None else thing | go_mask)
    if remove_belongs is not None:
        if isinstance(remove_belongs, str):
            remove_belongs_list = [remove_belongs.strip()] if remove_belongs.strip() else []
        else:
            remove_belongs_list = [str(b).strip() for b in remove_belongs if str(b).strip()]
    else:
        remove_belongs_list = []
    if belongs is None:
        belongs_used = remove_belongs_list or propose_belongs(thing, thing_name, elements=elements)
    elif isinstance(belongs, str):
        belongs_used = [belongs.strip()] if belongs.strip() else []
    else:
        belongs_used = [str(b).strip() for b in belongs if str(b).strip()]

    sentence = build_fill_prompt(
        thing_name, belongs_used, behind,
        stands_on=stands_on, extra_words=extra_words,
        neighbours=nb_names, goes_too=go_names,
        remove_belongs=remove_belongs_list or None,
    )
    prompt = asks[0].get("prompt") or sentence
    prompts = {"words": sentence if built else prompt}
    seed_pair = (int(seeds[0]), int(seeds[1])) if len(seeds) >= 2 else (int(seeds[0]), int(seeds[0]) + 1)

    own_stage = stage is None
    work_dir = Path(stage) if stage is not None else (
        Path(code_root or art_paths.code_root)
        / "data/artpipe/tmp/layer_fill_shared"
        / f"{os.getpid()}-{os.urandom(3).hex()}"
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    run_fn = runner or (lambda st, sd: _default_runner(st, sd, priority=priority))

    nb_guard = [m for _, m in nb_items]
    if elements:
        for row in elements:
            if row.get("role") not in ("shadow", "reflection") and row.get("mask") is not None:
                rm = _as_mask_bool(row["mask"], (h, w))
                if rm.any() and float((rm & thing).sum()) / max(1, int(rm.sum())) < 0.70:
                    nb_guard.append(rm)
    go_cover = go_mask.copy() if go_mask is not None else np.zeros((h, w), dtype=bool)
    for item in go_boxes:
        bx0, by0, bx1, by1 = item["box"]
        go_cover[by0:by1, bx0:bx1] = True
    go_cover_opt = go_cover if go_cover.any() else None
    if show_target not in ("words", "hole", "both"):
        raise ValueError("show_target must be words, hole or both")
    draft_images = {"words": src} if show_target != "hole" else {}
    if show_target != "words" and built:
        # A figure's surrounding parts are evidence for what goes in the hole. Keep those pixels visible even inside its bounding box.
        reference = prot_bool
        if crop_context is not None:
            nearby_figure = _as_mask_bool(crop_context, (h, w)) & ~thing
            reference = nearby_figure if reference is None else reference | nearby_figure
        painted, hole = paint_removal_hole(src, thing, goes_mask=go_cover_opt, stays_mask=nb_alpha, protect=reference)
        draft_images["hole"] = painted
        draft_images["hole_colour"], colour_name = _colour_removal_hole(src, hole)
        touching_stays = _find_touching_stays(hole, nb_items, nb_names)
        for mode, colour in (("hole", None), ("hole_colour", colour_name)):
            prompts[mode] = hole_prompt or build_hole_fill_prompt(
                behind, stands_on=stands_on, extra_words=extra_words, neighbours=nb_names,
                touching_stays=touching_stays, mark_colour=colour,
            )
    crop_box, crop_size = tight_crop_box(
        thing, (h, w), behind_mask=crop_context, elements=elements, goes_too=go_cover_opt, neighbour_masks=nb_guard or None,
        skip_large=show_target == "both",
    )
    tight_skipped = None if crop_box is not None else ("neighbours_fill_frame" if nb_guard else "no_smaller_crop")
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        cw, ch = crop_size
    else:
        x0 = y0 = x1 = y1 = cw = ch = 0
    local_box = (
        _local_work_box(thing, (h, w), include_mask=go_cover_opt)
        if (style_mode != "pixel_art" and max(h, w) > LOCAL_WORK_MAX_DIM)
        else None
    )
    keep_stage = keep or (choose is None and not unattended)

    try:
        src_png = work_dir / "source.png"
        thing_png = work_dir / "thing_mask.png"
        Image.fromarray(src).save(src_png)
        _save_source_alpha(work_dir / "source-alpha.png", source_alpha)
        Image.fromarray(thing.astype(np.uint8) * 255).save(thing_png)       # without what `stays` keeps of it: the drafts and the join use this
        outline_png = work_dir / "outline.png"                              # as the caller gave it, for other `stays` later
        Image.fromarray(outline.astype(np.uint8) * 255).save(outline_png)
        nb_mask_png = _save_optional_mask(work_dir / "neighbours_mask.png", nb_alpha, as_alpha=True)
        go_mask_png = _save_optional_mask(work_dir / "goes_too_mask.png", go_mask)
        prot_mask_png = _save_optional_mask(work_dir / "protect_mask.png", prot_bool)
        stays_items_json = _save_region_items(work_dir, "stays", given[0])
        goes_items_json = _save_region_items(work_dir, "goes_too", given[1], go_boxes)
        _save_optional_mask(work_dir / "stays_given.png", given_alpha, as_alpha=True)

        pixel = style_mode == "pixel_art"
        draft_inputs = {}
        for mode, image in draft_images.items():
            if pixel:
                image, _ = lffp.pixel_art_upscale(image, style_info)
            full_path = work_dir / f"source_{mode}.png"
            Image.fromarray(image).save(full_path)
            crop_path = None
            if crop_box is not None and not pixel:
                crop_path = work_dir / f"tight_{mode}.png"
                Image.fromarray(image[y0:y1, x0:x1]).resize(
                    (cw, ch), Image.Resampling.LANCZOS,
                ).save(crop_path)
            draft_inputs[mode] = (full_path, crop_path, image.shape[1], image.shape[0])
        # Free full-canvas input copies already written to work_dir before waiting in the GPU queue.
        draft_images.pop("words", None)
        draft_images.pop("hole", None)
        hole_colour_path = None
        if not pixel and "hole_colour" in draft_images:
            hole_colour_path = draft_inputs["hole_colour"][0]
            draft_images.pop("hole_colour", None)

        def draft_steps(seeds, offset=0, only=None):
            """The steps of all asks, one model after the other so that each loads once."""
            steps, meta = [], {}
            for number, ask in removal_drafts.model_order(asks):
                if only is None or ask in only:
                    run_seeds = ask.get("seeds", seeds) if offset == 0 else seeds
                    add_ask(steps, meta, run_seeds, offset, ask, removal_drafts.suffix(number))
            return steps, meta

        import comfy_server
        import gpu_cards
        active_card = gpu_cards.current() if comfy_server.LOCAL else None

        def add_ask(steps, meta, seeds, offset, ask, tail):
            model, own = ask["edit_model"], ask.get("prompt")
            card_field = {"card": active_card} if active_card else {}
            if own:
                full_path, _, width, height = draft_inputs["words"]
                for idx, sd in enumerate(seeds, 1 + offset):
                    sid = f"whole_{idx}{tail}"
                    steps.append(_build_edit_step(sid, full_path, own, sd, model, work_dir, width=width, height=height))
                    meta[sid] = ("whole", sd, None)
                    engines[sid], sizes[sid], inputs[sid] = model, (width, height), full_path.name
                    said[sid] = {"prompt": own, "own_words": True, **card_field, **removal_drafts.drawn_at(model, width, height)}
                return
            for mode in (way for way in ("words", "hole") if way in draft_inputs):
                for idx, sd in enumerate(seeds, 1 + offset):
                    ink = "hole_colour" if mode == "hole" and idx % 2 == 0 else mode
                    full_path, crop_path, width, height = draft_inputs[ink]
                    layouts = [("whole", full_path, width, height, None)]
                    if crop_path is not None and show_target != "both":
                        layouts.append(("tight", crop_path, cw, ch, crop_box))
                    elif crop_path is not None and idx % 2 == 0:
                        layouts = [("tight", crop_path, cw, ch, crop_box)]
                    for kind, path, dw, dh, box in layouts:
                        prefix = f"{ink}_" if mode == "hole" else ""
                        sid = f"{prefix}{kind}_{idx}{tail}"
                        steps.append(_build_edit_step(sid, path, prompts[ink], sd, model, work_dir, width=dw, height=dh))
                        meta[sid] = (kind, sd, box)
                        engines[sid], sizes[sid], inputs[sid] = model, (dw, dh), path.name
                        said[sid] = {"prompt": prompts[ink], **card_field, **removal_drafts.drawn_at(model, dw, dh)}

        def not_drawn(sid, kind, sd, box, error):
            errors[sid] = error
            failed_drafts.append({"id": sid, "mode": kind, "edit_model": engines[sid], "seed": sd, **said[sid], "input": inputs[sid],
                                  "size": list(sizes[sid]), **({"draft_box": list(box)} if box is not None else {}), "error": error})

        engines: dict[str, str] = {}
        said: dict[str, dict] = {}
        inputs: dict[str, str] = {}
        failed_drafts: list[dict] = []
        sizes: dict[str, tuple[int, int]] = {}
        steps, meta = draft_steps(seed_pair)
        seed_offset = max(len(ask.get("seeds", seed_pair)) for ask in asks)
        used_seeds = {row[1] for row in meta.values()}
        raw_plates: dict[str, tuple[np.ndarray, tuple[int, int, int, int] | None, str, int]] = {}
        raw_paths: dict[str, str] = {}
        draft_boxes: dict[str, tuple[int, int, int, int] | None] = {}
        errors: dict[str, str] = {}

        reports, dirs = run_fn(steps, seed_pair[0])
        for sid, (kind, sd, box) in meta.items():
            png, error = _plate_of(sid, reports, dirs)
            if png is None:
                not_drawn(sid, kind, sd, box, error)
                continue
            png = removal_drafts.unframed(png, engines[sid], *sizes[sid])
            with Image.open(png) as im:
                out = np.asarray(im.convert("RGB"), dtype=np.uint8)
            raw_paths[sid] = str(png)
            draft_boxes[sid] = box
            plate_arr, plate_box = _prepare_raw_plate(
                out, (h, w), style_mode=style_mode, box=box, local_box=local_box,
            )
            raw_plates[sid] = (plate_arr, plate_box, kind, sd)

        hole_marker = draft_images.get("hole_colour")
        if hole_marker is None and hole_colour_path is not None and hole_colour_path.is_file():
            with Image.open(hole_colour_path) as im:
                hole_marker = np.asarray(im.convert("RGB"), dtype=np.uint8)
        candidates, failed_joins, uncovered_drafts = _join_and_collect_candidates(
            src, thing, thing_name, raw_plates, raw_paths,
            style_info=style_info, protect=prot_bool,
            neighbours_alpha=nb_alpha, neighbour_items=nb_items,
            goes_too_mask=go_mask, goes_too_items=go_items, goes_too_boxes=go_boxes,
            feather=feather, include_unfit=include_unfit, confirmed_remove=confirmed_remove,
            look=look, work_dir=work_dir, engines=engines, draft_boxes=draft_boxes, said=said,
            hole_marker=hole_marker, source_alpha=source_alpha, standing=standing,
            )

        # If every fitted candidate lost a named staying neighbour, try up to `max_neighbour_retries` (2) more seeds.
        # Both ways already cover the two seeds. Keep the retry budget for single-way fills.
        neighbour_retry_seeds: list[int] = []
        if built and show_target != "both" and nb_items and max_neighbour_retries > 0 and raw_plates:
            has_kept_nb = any(not c.get("neighbour_lost") for c in candidates)
            retry_idx = 0
            stopped = any(row.get("stopped") for row in reports.values())       # a cancel, or a queue that takes nothing now
            while not has_kept_nb and not stopped and retry_idx < int(max_neighbour_retries):
                retry_idx += 1
                extra_sd = (seed_pair[1] + retry_idx) % (2**63)
                while extra_sd in used_seeds:
                    extra_sd = (extra_sd + 1) % (2**63)
                used_seeds.add(extra_sd)
                neighbour_retry_seeds.append(extra_sd)
                r_steps, r_meta = draft_steps((extra_sd,), offset=seed_offset + retry_idx - 1, only=built)
                try:
                    r_rep, r_dirs = run_fn(r_steps, extra_sd)
                except Exception as exc:                    # the drafts drawn before stay
                    r_rep, r_dirs = {s["id"]: {"state": "failed", "error": str(exc)[:300], "stopped": True} for s in r_steps}, {}
                stopped = any(row.get("stopped") for row in r_rep.values())
                new_plates = {}
                for sid, (kind, sd, box) in r_meta.items():
                    png, error = _plate_of(sid, r_rep, r_dirs)
                    if png is None:
                        not_drawn(sid, kind, sd, box, error)
                        continue
                    png = removal_drafts.unframed(png, engines[sid], *sizes[sid])
                    with Image.open(png) as im:
                        out = np.asarray(im.convert("RGB"), dtype=np.uint8)
                    raw_paths[sid] = str(png)
                    draft_boxes[sid] = box
                    plate_arr, plate_box = _prepare_raw_plate(
                        out, (h, w), style_mode=style_mode, box=box, local_box=local_box,
                    )
                    raw_plates[sid] = (plate_arr, plate_box, kind, sd)
                    new_plates[sid] = (plate_arr, plate_box, kind, sd)
                if new_plates:
                    more_cands, more_failed, more_uncov = _join_and_collect_candidates(
                        src, thing, thing_name, new_plates, raw_paths,
                        style_info=style_info, protect=prot_bool,
                        neighbours_alpha=nb_alpha, neighbour_items=nb_items,
                        goes_too_mask=go_mask, goes_too_items=go_items, goes_too_boxes=go_boxes,
                        feather=feather, include_unfit=include_unfit, confirmed_remove=confirmed_remove,
                        look=look, work_dir=work_dir, engines=engines, draft_boxes=draft_boxes, said=said,
                        hole_marker=hole_marker, source_alpha=source_alpha, standing=standing,
                    )
                    candidates.extend(more_cands)
                    failed_joins.extend(more_failed)
                    uncovered_drafts.extend(more_uncov)
                    candidates.sort(key=_candidate_sort_key)
                    has_kept_nb = any(not c.get("neighbour_lost") for c in candidates)

        places = _weigh_places(src, candidates, thing, thing_name, goes_boxes=go_boxes, stays=nb_alpha, vote=confirmed_remove, folder=work_dir, old=old_places,
                                   specks=None if not confirmed_remove or style_info.get("style_mode") == "pixel_art" else thing if go_mask is None else thing | go_mask,
                                   source_alpha=source_alpha, protect=prot_bool)
        small_note = None
        if comfy_server.LOCAL and "flux3-klein" in engines.values():
            try:
                import gpu_admission
                sample = gpu_admission.physical_sample()
                small_note = removal_drafts.small_card_note(engines.values(), (sample or {}).get("total_vram_mib"))
            except Exception:  # noqa: BLE001
                small_note = None
        region_notes = [*(region_notes or ()), *([small_note] if small_note else ()),
                        *removal_drafts.size_notes([*candidates, *failed_joins]), *removal_drafts.failed_notes(failed_drafts)]
        style_summary = {k: v for k, v in style_info.items() if k != "palette_rgb"}
        saved_mask_fields = {
            **({"card": active_card} if active_card else {}),
            **({"pixel_art": pixel_art} if pixel_art is not None else {}),
            **({"_neighbours_mask_path": nb_mask_png} if nb_mask_png else {}),
            **({"_goes_too_mask_path": go_mask_png} if go_mask_png else {}),
            **({"_protect_mask_path": prot_mask_png} if prot_mask_png else {}),
            **({"_stays_items_path": stays_items_json} if stays_items_json else {}),
            **({"_goes_too_items_path": goes_items_json} if goes_items_json else {}),
            **({"places": places} if places else {}),
            **({"numbers_given": given} if (given := _numbers_given(places, old_places)) else {}),
            **({"uncovered_drafts": uncovered_drafts} if uncovered_drafts else {}),
            **({"touching_unnamed": touching_unnamed} if touching_unnamed else {}),
            **({"region_notes": region_notes} if region_notes else {}),
            **({"tight_skipped": tight_skipped} if tight_skipped else {}),
            **({"neighbour_retry_seeds": neighbour_retry_seeds} if neighbour_retry_seeds else {}),
            "showing_mode": show_target,
            "_outline_path": str(outline_png),
            **({"failed_drafts": failed_drafts} if failed_drafts else {}),
            **({"join_revision": REMOVAL_JOIN_REVISION} if confirmed_remove else {}),
        }

        if not candidates:
            if failed_joins:
                reason = f"none of the {len(failed_joins)} drafts joined cleanly"
            else:
                reason = f"no drafts were rendered ({'; '.join(f'{k}: {v}' for k, v in errors.items()) or 'unknown error'})"
            return {
                "status": "no proposal",
                "reason": reason,
                "proposal": None,
                "image": None,
                "mask": None,
                "sheet": None,
                "looked_at": False,
                "review_state": "not looked at",
                "style_mode": style_mode,
                "style_measured": style_summary,
                "edit_model": edit_model,
                "engine": edit_model,
                "prompt_used": prompt,
                "prompts_used": prompts,
                "belongs_used": belongs_used,
                "stays_used": nb_names,
                "neighbours_used": nb_names,
                "goes_too_used": go_names,
                "crop_box": list(crop_box) if crop_box is not None else None,
                "candidates": [],
                "_source_path": str(src_png),
                "_thing_mask_path": str(thing_png),
                "_thing_name": thing_name,
                "_stage_dir": str(work_dir),
                **saved_mask_fields,
                **({"failed_joins": failed_joins} if failed_joins else {}),
                **({"errors": errors} if errors else {}),
            }

        sheet_path = removal_drafts.on_sheet(
            lffp.build_choice_sheet(src, thing, candidates, work_dir / "choice_sheet.png"), candidates)
        unatt_dec = unattended_decision(candidates, show_target=show_target)

        base_res = {
            "status": "choose",
            "reason": None,
            "proposal": None,
            "unattended_pick": unatt_dec["proposal"],
            "image": None,
            "mask": None,
            "sheet": sheet_path,
            "looked_at": False,
            "review_state": "choose",
            "style_mode": style_mode,
            "style_measured": style_summary,
            "edit_model": edit_model,
            "engine": edit_model,
            "prompt_used": prompt,
            "prompts_used": prompts,
            "belongs_used": belongs_used,
            "stays_used": nb_names,
            "neighbours_used": nb_names,
            "goes_too_used": go_names,
            "crop_box": list(crop_box) if crop_box is not None else None,
            "candidates": candidates,
            "_source_path": str(src_png),
            "_thing_mask_path": str(thing_png),
            "_thing_name": thing_name,
            "_stage_dir": str(work_dir),
            **saved_mask_fields,
            **({"failed_joins": failed_joins} if failed_joins else {}),
            **({"errors": errors} if errors else {}),
        }

        if choose is not None:
            return pick_candidate(base_res, choose, source=src)

        if unattended:
            if unatt_dec["chosen"] is None:
                base_res.update({
                    "status": unatt_dec["status"],
                    "reason": unatt_dec["reason"],
                    "proposal": None,
                    "looked_at": False,
                    "review_state": unatt_dec["review_state"],
                })
                return base_res
            chosen = unatt_dec["chosen"]
            full_im, full_mk = _materialize_patch(src, chosen["patch"], chosen["patch_mask"], tuple(chosen["patch_box"]))
            if chosen.get("patch_removed") is not None:
                full_rem = np.zeros(src.shape[:2], dtype=np.uint8)
                px0, py0, px1, py1 = (int(v) for v in chosen["patch_box"])
                full_rem[py0:py1, px0:px1] = np.asarray(chosen["patch_removed"], dtype=np.uint8)
            else:
                full_rem = (full_mk >= 128).astype(np.uint8) * 255
            base_res.update({
                "status": unatt_dec["status"],
                "reason": unatt_dec["reason"],
                "proposal": chosen["id"],
                "image": full_im,
                "mask": full_mk,
                "removed_mask": full_rem,
                "engine": chosen["engine"],
                "looked_at": False,
                "review_state": unatt_dec["review_state"],
            })
            return base_res

        return base_res
    finally:
        if own_stage and not keep_stage:
            shutil.rmtree(work_dir, ignore_errors=True)


def rejoin_behind(
    previous,
    *,
    stays=None,
    neighbours=None,
    also_stays=None,
    goes_too=None,
    protect=None,
    pixel_art: bool | None = None,
    elements=None,
    source=None,
    thing_mask=None,
    thing_name: str | None = None,
    feather: float | None = None,
    choose: str | int | None = None,
    unattended: bool = False,
    include_unfit: bool = True,
    stage=None,
    code_root=None,
    look=None,
    resolve_path=None,
    resolve_element=None,
    confirmed_remove: bool = False,
    redraw: str | None = None,
    runner=None,
    priority: int = 3,
    ground_shade=None,
    keep_matched: bool = False,
    answers=None,
    outlines=None,
) -> dict:
    """Re-join already-rendered drafts on CPU with updated `neighbours` and/or `goes_too` (no GPU/card).

    `thing_mask` is the outline as the caller gave it. All answers, older and new, are settled again from it (`_settle`).
    `also_stays` come on top of the older `stays`, which new `stays` replace. A thing that stayed and is now in `goes_too` goes.
    `keep_matched`: each candidate brings the drawing as it was laid on the source (`patch_matched`), before any seam.
    `ground_shade`: (gone, unsure) as the caller settled them (`ground_shade.goes_with`), else measured in the drafts.
    `answers`: {"P1": "goes", "S2": "stays"}, the caller's word on numbered places of the sheet of `previous` (`_with_answers`, also for
    `outlines`). It holds in later rejoins too, and the order in which answers come changes nothing.
    `redraw="failed"` first draws the asks whose model failed (`failed_drafts`), with their own model, sentence and seed.

    `previous` may be a `fill_behind` / `rejoin_behind` result dict (even if all prior joins landed in
    `failed_joins`) or a path to a saved removal step directory or `removal.json`.
    """
    import numpy as np
    from PIL import Image
    import layer_fill_flat_pixel as lffp
    import paths as art_paths
    import removal_drafts

    meta_doc = None
    prev_dir = None
    if isinstance(previous, (str, Path)):
        p = Path(previous)
        if p.is_file() and p.suffix.lower() == ".json":
            meta_doc = json.loads(p.read_text(encoding="utf-8"))
            prev_dir = p.parent
        elif p.is_dir():
            prev_dir = p
            rj = p / "removal.json"
            if rj.is_file():
                meta_doc = json.loads(rj.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"rejoin_behind: path not found: {p}")
    elif isinstance(previous, dict):
        meta_doc = previous
        if previous.get("_stage_dir"):
            prev_dir = Path(previous["_stage_dir"])
    else:
        raise TypeError("rejoin_behind expects a fill_behind result dict or a path to a saved removal folder/json")

    src_ref = source
    if src_ref is None and meta_doc is not None and meta_doc.get("_source_path"):
        src_ref = meta_doc["_source_path"]
    if src_ref is None and prev_dir is not None:
        for cand_p in (prev_dir / "fill" / "source.png", prev_dir / "source.png"):
            if cand_p.is_file():
                src_ref = cand_p
                break
    if src_ref is None:
        raise ValueError("rejoin_behind: source image not found; pass source=...")
    src = _as_rgb_u8(src_ref)
    source_alpha = _source_alpha(src_ref)
    if source is None and source_alpha is None and isinstance(src_ref, (str, Path)):
        alpha_path = Path(src_ref).with_name("source-alpha.png")
        if alpha_path.is_file():
            with Image.open(alpha_path) as alpha_image:
                source_alpha = np.asarray(alpha_image.convert("L"))
    h, w = src.shape[:2]

    def saved_mask(*names):
        for ref in names:
            if ref is not None and Path(ref).is_file():
                return _as_mask_bool(ref, (h, w))
        return None

    meta = meta_doc or {}
    folders = [prev_dir / "fill", prev_dir] if prev_dir is not None else []
    drawn_with = saved_mask(meta.get("_thing_mask_path"), *(folder / "thing_mask.png" for folder in folders))
    outline = saved_mask(meta.get("_outline_path"),
                         prev_dir / meta["target_mask"] if meta.get("target_mask") and prev_dir is not None else None,
                         *(folder / name for name in ("target.png", "outline.png") for folder in folders))
    given, before = _as_mask_bool(thing_mask, (h, w)) if thing_mask is not None else None, outline
    outline = next((mask for mask in (given, outline, drawn_with) if mask is not None), None)
    if outline is None:
        raise ValueError("rejoin_behind: target mask not found; pass thing_mask=...")

    label = thing_name
    if not label and meta_doc is not None:
        label = meta_doc.get("_thing_name") or meta_doc.get("label") or (meta_doc.get("target") or {}).get("label")
    label = str(label or "marked thing")

    if pixel_art is None:
        pixel_art = (meta_doc or {}).get("pixel_art")
    style_info = lffp.detect_fill_style(src, pixel_art=pixel_art)
    style_mode = style_info["style_mode"]

    merged_stays = _merge_stay_specs(_merge_stay_specs(stays, neighbours), also_stays)
    new_nb_mask, new_nb_alpha, new_nb_names, new_nb_items, region_notes = _resolve_region_specs(
        merged_stays, (h, w), elements=elements,
        resolve_path=resolve_path, resolve_element=resolve_element, role="stays", return_items=True,
    )
    new_go_mask, _, new_go_names, new_go_items, new_go_boxes, go_notes = _resolve_region_specs(
        goes_too, (h, w), elements=elements,
        resolve_path=resolve_path, resolve_element=resolve_element, role="goes_too", return_items=True, return_boxes=True,
    )
    region_notes = list(dict.fromkeys([*region_notes, *go_notes]))
    new_prot_bool = _as_mask_bool(protect, (h, w)) if protect is not None else None

    # Carry forward saved per-name items (masks and boxes separately) from the prior draft/rejoin.
    prev_nb_items, _ = _load_region_items(meta_doc, prev_dir, "stays", (h, w))
    prev_go_items, prev_go_boxes = _load_region_items(meta_doc, prev_dir, "goes_too", (h, w))

    old_places = _with_answers(_old_places(meta, folders, (h, w)), answers, outlines, (h, w))
    if given is not None and before is not None and not np.array_equal(given, before):     # another outline: only what was answered holds
        old_places = [row if row.get("answer") else {"mark": row["mark"], "number": row["number"], "void": True} for row in old_places]

    prev_nb_path = _load_prior_mask_path(
        meta_doc, prev_dir, "_neighbours_mask_path", "neighbours_mask",
        ("neighbours_mask.png", "fill/neighbours_mask.png"),
    )
    prev_go_path = _load_prior_mask_path(
        meta_doc, prev_dir, "_goes_too_mask_path", "goes_too_mask",
        ("goes_too_mask.png", "fill/goes_too_mask.png"),
    )
    prev_prot_path = _load_prior_mask_path(
        meta_doc, prev_dir, "_protect_mask_path", "protect_mask",
        ("protect_mask.png", "fill/protect_mask.png"),
    )

    stays_supplied = (stays is not None or neighbours is not None)
    if stays_supplied:
        # New `stays` replace the older ones, and win over an older answer for the same place.
        nb_items = list(new_nb_items)
        nb_alpha = new_nb_alpha
        nb_names = list(new_nb_names)
        back = [item for item in prev_go_items if any(_is_same(item, stay) for stay in nb_items)]
        if back:
            prev_go_items = [item for item in prev_go_items if not any(item is one for one in back)]
            region_notes.append(f"{_join_phrases([name for name, _ in back])} went before and now stays.")
        for box in prev_go_boxes if nb_alpha is not None else ():
            x0, y0, x1, y1 = box["box"]
            if pixels := int((nb_alpha[y0:y1, x0:x1] > 0).sum()):
                box["yields"] = True            # until it is written again
                region_notes.append(f"`stays` keeps {pixels} px inside the older `goes_too` box {box['box']}. "
                                    "Write the box again with it to take the draft there.")
    else:
        back = []
        nb_items = [*prev_nb_items, *new_nb_items]
        # As it was given: the saved mask of the join has the answers in it.
        given_path = next((path for path in (folder / "stays_given.png" for folder in folders) if path.is_file()), None)
        nb_alpha = _as_mask_alpha(given_path or prev_nb_path, (h, w)) if given_path or prev_nb_path else None
        if not prev_nb_items and nb_alpha is not None and (nb_alpha >= 0.5).any():
            # Legacy runs without stays_items.json still carry neighbours_mask.png; split connected
            # components so neighbour-loss checks keep working across rejoin.
            from scipy import ndimage as _ndi

            saved_nb_names = [
                str(n) for n in ((meta_doc or {}).get("stays_used") or (meta_doc or {}).get("neighbours_used") or ()) if n
            ]
            nb_bin = nb_alpha >= 0.5
            min_comp_px = max(1024, int(0.02 * int(nb_bin.sum())))
            lbl_nb, n_nb = _ndi.label(nb_bin)
            comps = []
            for cid_nb in range(1, n_nb + 1):
                cm = lbl_nb == cid_nb
                if int(cm.sum()) >= min_comp_px:
                    comps.append(cm)
            for idx_nb, cm in enumerate(comps):
                nm_nb = (
                    saved_nb_names[0]
                    if (len(comps) == 1 and len(saved_nb_names) == 1)
                    else (saved_nb_names[idx_nb] if len(comps) == len(saved_nb_names) else f"staying neighbour {idx_nb + 1}")
                )
                nb_items.append((nm_nb, cm))
        if nb_alpha is None and prev_nb_items:
            nb_alpha = np.maximum.reduce([np.asarray(pm, dtype=np.float32) for _, pm in prev_nb_items])
        if new_nb_alpha is not None:
            nb_alpha = new_nb_alpha if nb_alpha is None else np.maximum(nb_alpha, new_nb_alpha)
        for item in [item for item in nb_items if any(_is_same(item, go) for go in new_go_items)]:
            nb_items = [one for one in nb_items if one is not item]
            nb_alpha = np.where((item[1] > 0) & ~_loss_exclusions((h, w), *(mask for _, mask in nb_items)), 0, nb_alpha)
            region_notes.append(f"{item[0]} stayed before and now goes.")
        nb_names = _clean_prompt_phrases([
            *(str(n) for n in ((meta_doc or {}).get("stays_used") or (meta_doc or {}).get("neighbours_used") or ()) if n),
            *new_nb_names,
        ])

    go_items = list(prev_go_items)
    for name, mask in new_go_items:
        go_items.append((_label(name, None, dict(go_items)), mask))
    said_boxes = _merge_boxes(new_go_boxes, prev_go_boxes)
    go_boxes = [*said_boxes, *_answer_boxes(old_places)]
    go_mask = _as_mask_bool(prev_go_path, (h, w)) if prev_go_path is not None and not back else None
    for _, gm in prev_go_items:
        go_mask = np.asarray(gm, dtype=bool) if go_mask is None else go_mask | np.asarray(gm, dtype=bool)
    if new_go_mask is not None:
        go_mask = new_go_mask if go_mask is None else (go_mask | new_go_mask)
    go_names = _clean_prompt_phrases([
        *(str(n) for n in ((meta_doc or {}).get("goes_too_used") or ()) if n),
        *new_go_names,
    ])

    if any(row.get("alike") and row.get("answer") for row in old_places):
        said_alike = {way: _loss_exclusions((h, w), *(row["mask"] for row in old_places if row.get("alike") and row.get("answer") == way)) for way in ("goes", "stays")}
        go_mask = (said_alike["goes"] if go_mask is None else go_mask | said_alike["goes"]) & ~said_alike["stays"]
    prot_bool = _as_mask_bool(prev_prot_path, (h, w)) if prev_prot_path is not None else None
    if new_prot_bool is not None:
        prot_bool = new_prot_bool if prot_bool is None else (prot_bool | new_prot_bool)

    given, given_alpha = (list(nb_items), list(go_items)), nb_alpha
    thing, nb_alpha, nb_items, go_mask, go_items, settled = _settle(
        outline, label, (nb_alpha, nb_items, nb_names), (go_mask, go_items, go_names),
        boxes=[box for box in go_boxes if not box.get("yields")], protect=prot_bool, places=old_places,
    )
    region_notes.extend(settled)

    saved_crop = None
    if meta_doc is not None and meta_doc.get("crop_box"):
        saved_crop = tuple(int(v) for v in meta_doc["crop_box"])
    else:
        saved_crop, _ = tight_crop_box(thing, (h, w), elements=elements)

    go_cover = go_mask.copy() if go_mask is not None else np.zeros((h, w), dtype=bool)
    for item in go_boxes:
        bx0, by0, bx1, by1 = item["box"]
        go_cover[by0:by1, bx0:bx1] = True
    go_cover_opt = go_cover if go_cover.any() else None
    local_box = (
        _local_work_box(thing, (h, w), include_mask=go_cover_opt)
        if (style_mode != "pixel_art" and max(h, w) > LOCAL_WORK_MAX_DIM)
        else None
    )

    # Collect saved raw drafts from dict (both candidates and failed_joins) or from directory
    draft_entries: list[dict] = []
    seen_ids: set[str] = set()
    if meta_doc is not None:
        for bucket in (meta_doc.get("candidates") or (), meta_doc.get("failed_joins") or ()):
            for item in bucket:
                sid = str(item.get("id") or "")
                if (not sid or sid in seen_ids or item.get("join_variant") == "tight"
                        or item.get("base") == "draft" or sid.endswith(("_tight_join", "_draft_base"))):
                    continue
                rp = item.get("raw_path")
                if not rp and prev_dir is not None:
                    cand_raw = prev_dir / "candidates" / f"{sid}-raw.png"
                    if cand_raw.is_file():
                        rp = str(cand_raw)
                if rp and Path(rp).is_file():
                    seen_ids.add(sid)
                    dbox = item.get("draft_box")
                    if dbox is not None:
                        dbox = tuple(int(v) for v in dbox)
                    elif item.get("mode") == "tight" or sid.startswith("tight_"):
                        dbox = saved_crop
                    draft_entries.append({
                        "id": sid,
                        "mode": str(item.get("mode") or ("tight" if sid.startswith("tight_") else "whole")),
                        "seed": int(item["seed"]) if item.get("seed") is not None else 17,
                        "engine": str(item.get("engine") or meta_doc.get("edit_model") or DEFAULT_EDIT_MODEL),
                        "raw_path": str(rp),
                        "draft_box": dbox,
                        "said": {k: item[k] for k in ("prompt", "own_words", "drawn_at") if item.get(k)},
                    })
    if not draft_entries and prev_dir is not None:
        cand_dir = prev_dir / "candidates"
        if cand_dir.is_dir():
            for raw_file in sorted(cand_dir.glob("*-raw.png")):
                sid = raw_file.name[:-len("-raw.png")]
                if sid in seen_ids or sid.endswith(("_tight_join", "_draft_base")):
                    continue
                seen_ids.add(sid)
                is_tight = sid.removeprefix("hole_").removeprefix("colour_").startswith("tight_")
                draft_entries.append({
                    "id": sid,
                    "mode": "tight" if is_tight else "whole",
                    "seed": 17,
                    "engine": str((meta_doc or {}).get("edit_model") or DEFAULT_EDIT_MODEL),
                    "raw_path": str(raw_file),
                    "draft_box": saved_crop if is_tight else None,
                })

    work_dir = Path(stage) if stage is not None else (
        Path(code_root or art_paths.code_root)
        / "data/artpipe/tmp/layer_fill_shared"
        / f"rejoin-{os.getpid()}-{os.urandom(3).hex()}"
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    src_png = work_dir / "source.png"
    thing_png = work_dir / "thing_mask.png"
    Image.fromarray(src).save(src_png)
    _save_source_alpha(work_dir / "source-alpha.png", source_alpha)
    Image.fromarray(thing.astype(np.uint8) * 255).save(thing_png)
    outline_png = work_dir / "outline.png"
    Image.fromarray(outline.astype(np.uint8) * 255).save(outline_png)
    failed_drafts = _keep_failed([dict(row) for row in meta.get("failed_drafts") or ()], folders, work_dir)
    if redraw is not None:
        if not failed_drafts:
            raise ValueError("no draft failed there, so there is nothing to draw again.")
        layer_signs.guard().ask(thing if go_mask is None else thing | go_mask)
        drawn, failed_drafts = _draw_failed(failed_drafts, work_dir, runner or (lambda st, sd: _default_runner(st, sd, priority=priority)))
        draft_entries.extend(drawn)
    if not draft_entries:
        raise ValueError("rejoin_behind: no saved raw drafts found to rejoin" + "".join(removal_drafts.failed_notes(failed_drafts)))
    nb_mask_png = _save_optional_mask(work_dir / "neighbours_mask.png", nb_alpha, as_alpha=True)
    go_mask_png = _save_optional_mask(work_dir / "goes_too_mask.png", go_mask)
    prot_mask_png = _save_optional_mask(work_dir / "protect_mask.png", prot_bool)
    stays_items_json = _save_region_items(work_dir, "stays", given[0])
    goes_items_json = _save_region_items(work_dir, "goes_too", given[1], said_boxes)
    _save_optional_mask(work_dir / "stays_given.png", given_alpha, as_alpha=True)

    raw_plates: dict[str, tuple[np.ndarray, tuple[int, int, int, int] | None, str, int]] = {}
    raw_paths: dict[str, str] = {}
    draft_boxes: dict[str, tuple[int, int, int, int] | None] = {}
    engines: dict[str, str] = {}
    said: dict[str, dict] = {}
    for entry in draft_entries:
        sid = entry["id"]
        with Image.open(entry["raw_path"]) as im:
            out = np.asarray(im.convert("RGB"), dtype=np.uint8)
        dbox = entry["draft_box"]
        plate_arr, plate_box = _prepare_raw_plate(
            out, (h, w), style_mode=style_mode, box=dbox, local_box=local_box,
        )
        raw_plates[sid] = (plate_arr, plate_box, entry["mode"], entry["seed"])
        raw_paths[sid] = entry["raw_path"]
        draft_boxes[sid] = dbox
        engines[sid] = entry["engine"]
        said[sid] = entry.get("said") or {}

    show_target = (meta_doc or {}).get("showing_mode")
    ways = {c["id"].removesuffix("_tight_join").removesuffix("_own"): c["way"]
            for c in (meta_doc or {}).get("candidates", ()) if c.get("way")}
    if prev_dir is not None and not ways:
        for folder in (prev_dir, prev_dir / "fill"):
            marks = folder / "hole_marks.json"
            try:
                old = json.loads(marks.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(old, dict):
                ways.update(dict.fromkeys(old, "hole"))
    if show_target == "hole":
        ways.update(dict.fromkeys(raw_plates, "hole"))

    hole_marker = None
    if prev_dir is not None and confirmed_remove:
        for folder in (prev_dir, prev_dir / "fill"):
            marker = folder / "source_hole_colour.png"
            if marker.is_file():
                hole_marker = work_dir / marker.name
                if marker.resolve() != hole_marker.resolve():
                    import shutil
                    shutil.copyfile(marker, hole_marker)
                break

    if confirmed_remove and hole_marker is None and any(sid.startswith("hole_colour_") for sid in raw_plates):
        old_target = drawn_with if drawn_with is not None else outline
        if old_target is None:
            hole_marker = False
        else:
            old_stays = _as_mask_alpha(prev_nb_path, (h, w)) if prev_nb_path is not None else None
            old_protect = _as_mask_bool(prev_prot_path, (h, w)) if prev_prot_path is not None else None
            old_marker, _ = _saved_hole_marker(src, old_target, prev_go_path, prev_go_boxes, old_stays, old_protect)
            hole_marker = work_dir / "source_hole_colour.png"
            Image.fromarray(old_marker).save(hole_marker)

    candidates, failed_joins, uncovered_drafts = _join_and_collect_candidates(
        src, thing, label, raw_plates, raw_paths,
        style_info=style_info, protect=prot_bool,
        neighbours_alpha=nb_alpha, neighbour_items=nb_items,
        goes_too_mask=go_mask, goes_too_items=go_items, goes_too_boxes=go_boxes,
        feather=feather, include_unfit=include_unfit, confirmed_remove=confirmed_remove,
        look=look, work_dir=work_dir, engines=engines, draft_boxes=draft_boxes, said=said,
        ways=ways, hole_marker=hole_marker, source_alpha=source_alpha, ground_shade=ground_shade, keep_matched=keep_matched,
        shade_answers=None if ground_shade is not None else _answer_shade(old_places, (h, w)), firm=_answer_firm(old_places, (h, w)),
        # A named previous tight pick stays usable even if the new answers make
        # it redundant. Other candidates follow the same rules as a first join.
        retained_tight={row["id"].removesuffix("_tight_join")
                        for row in (meta_doc or {}).get("candidates", ())
                        if row["id"] == choose and _is_tight_join(row)},
    )

    places = _weigh_places(src, candidates, thing, label, goes_boxes=go_boxes, stays=nb_alpha, vote=confirmed_remove, folder=work_dir, old=old_places,
                               specks=None if not confirmed_remove or style_info.get("style_mode") == "pixel_art" else thing if go_mask is None else thing | go_mask,
                               source_alpha=source_alpha, protect=prot_bool)
    region_notes = [*region_notes, *removal_drafts.size_notes([*candidates, *failed_joins]), *removal_drafts.failed_notes(failed_drafts)]
    style_summary = {k: v for k, v in style_info.items() if k != "palette_rgb"}
    prompt_used = (meta_doc or {}).get("prompt_used", "")
    prompts_used = (meta_doc or {}).get("prompts_used", {"words": prompt_used})
    belongs_used = (meta_doc or {}).get("belongs_used", [])
    edit_model = (meta_doc or {}).get("edit_model", DEFAULT_EDIT_MODEL)
    saved_card = (meta_doc or {}).get("card")
    saved_mask_fields = {
        **({"card": saved_card} if saved_card else {}),
        **({"join_revision": REMOVAL_JOIN_REVISION} if confirmed_remove else {}),
        **({"warnings": [OLDER_REMOVAL_REJOIN]}
           if confirmed_remove and (meta_doc or {}).get("join_revision") != REMOVAL_JOIN_REVISION else {}),
        **({"showing_mode": show_target} if show_target else {}),
        "_outline_path": str(outline_png),
        **({"failed_drafts": failed_drafts, "errors": {row["id"]: row["error"] for row in failed_drafts}} if failed_drafts else {}),
        **({"pixel_art": pixel_art} if pixel_art is not None else {}),
        **({"_neighbours_mask_path": nb_mask_png} if nb_mask_png else {}),
        **({"_goes_too_mask_path": go_mask_png} if go_mask_png else {}),
        **({"_protect_mask_path": prot_mask_png} if prot_mask_png else {}),
        **({"_stays_items_path": stays_items_json} if stays_items_json else {}),
        **({"_goes_too_items_path": goes_items_json} if goes_items_json else {}),
        **({"places": places} if places else {}),
        **({"numbers_given": given} if (given := _numbers_given(places, old_places)) else {}),
        **({"uncovered_drafts": uncovered_drafts} if uncovered_drafts else {}),
        **({"region_notes": region_notes} if region_notes else {}),
    }

    if not candidates:
        return {
            "status": "no proposal",
            "reason": f"none of the {len(failed_joins)} drafts joined cleanly",
            "proposal": None,
            "image": None,
            "mask": None,
            "sheet": None,
            "rejoined": True,
            "looked_at": False,
            "review_state": "not looked at",
            "style_mode": style_mode,
            "style_measured": style_summary,
            "edit_model": edit_model,
            "engine": edit_model,
            "prompt_used": prompt_used,
            "prompts_used": prompts_used,
            "belongs_used": belongs_used,
            "stays_used": nb_names,
            "neighbours_used": nb_names,
            "goes_too_used": go_names,
            "crop_box": list(saved_crop) if saved_crop is not None else None,
            "candidates": [],
            "_source_path": str(src_png),
            "_thing_mask_path": str(thing_png),
            "_thing_name": label,
            "_stage_dir": str(work_dir),
            **saved_mask_fields,
            **({"failed_joins": failed_joins} if failed_joins else {}),
        }

    sheet_path = removal_drafts.on_sheet(
        lffp.build_choice_sheet(src, thing, candidates, work_dir / "choice_sheet.png"), candidates)
    unatt_dec = unattended_decision(candidates, show_target=show_target)

    base_res = {
        "status": "choose",
        "reason": None,
        "proposal": None,
        "rejoined": True,
        "unattended_pick": unatt_dec["proposal"],
        "image": None,
        "mask": None,
        "sheet": sheet_path,
        "looked_at": False,
        "review_state": "choose",
        "style_mode": style_mode,
        "style_measured": style_summary,
        "edit_model": edit_model,
        "engine": edit_model,
        "prompt_used": prompt_used,
        "prompts_used": prompts_used,
        "belongs_used": belongs_used,
        "stays_used": nb_names,
        "neighbours_used": nb_names,
        "goes_too_used": go_names,
        "crop_box": list(saved_crop) if saved_crop is not None else None,
        "candidates": candidates,
        "_source_path": str(src_png),
        "_thing_mask_path": str(thing_png),
        "_thing_name": label,
        "_stage_dir": str(work_dir),
        **saved_mask_fields,
        **({"failed_joins": failed_joins} if failed_joins else {}),
    }

    if choose is not None:
        return pick_candidate(base_res, choose, source=src)

    if unattended:
        if unatt_dec["chosen"] is None:
            base_res.update({
                "status": unatt_dec["status"],
                "reason": unatt_dec["reason"],
                "proposal": None,
                "looked_at": False,
                "review_state": unatt_dec["review_state"],
            })
            return base_res
        chosen = unatt_dec["chosen"]
        full_im, full_mk = _materialize_patch(src, chosen["patch"], chosen["patch_mask"], tuple(chosen["patch_box"]))
        if chosen.get("patch_removed") is not None:
            full_rem = np.zeros(src.shape[:2], dtype=np.uint8)
            px0, py0, px1, py1 = (int(v) for v in chosen["patch_box"])
            full_rem[py0:py1, px0:px1] = np.asarray(chosen["patch_removed"], dtype=np.uint8)
        else:
            full_rem = (full_mk >= 128).astype(np.uint8) * 255
        base_res.update({
            "status": unatt_dec["status"],
            "reason": unatt_dec["reason"],
            "proposal": chosen["id"],
            "image": full_im,
            "mask": full_mk,
            "removed_mask": full_rem,
            "engine": chosen["engine"],
            "looked_at": False,
            "review_state": unatt_dec["review_state"],
        })
        return base_res

    return base_res


def fill_sequence(
    picture,
    things: list[dict],
    *,
    elements=None,
    recipe: dict | None = None,
    seeds: tuple[int, int] = DEFAULT_SEEDS,
    runner=None,
    code_root=None,
    stage=None,
    keep: bool = False,
    look=None,
    feather: float | None = None,
    recipe_mode: str | None = None,
    priority: int = 3,
    edit_model: str = DEFAULT_EDIT_MODEL,
    drafts: list[dict] | None = None,
    unattended: bool = False,
    stop_after_each: bool = False,
) -> dict:
    """Remove separate foreground things one per call (nearest first), feeding each result into the next.

    When `stop_after_each=True` (or when `unattended=False` and an item has no `choose` preset), stops
    after the peel and returns `status="choose"` with the contact `sheet` and `remaining` items so the
    calling agent can look and pick before continuing. In `unattended=True` mode, chains automatically
    using the best-fitting whole cut and marks `review_state="not looked at"`.
    """
    import numpy as np

    cur = _as_rgb_u8(picture)
    h, w = cur.shape[:2]
    union_mask = np.zeros((h, w), dtype=np.uint8)
    steps_out = []
    stage_root = Path(stage) if stage is not None else None
    all_looked = True

    for idx, item in enumerate(things, 1):
        sub_stage = (stage_root / f"step_{idx:02d}") if stage_root is not None else None
        item_choose = item.get("choose")
        step_unattended = bool(unattended and not stop_after_each and item_choose is None)
        res = fill_behind(
            cur,
            item["mask"],
            item["name"],
            belongs=item.get("belongs"),
            behind=item.get("behind"),
            stands_on=item.get("stands_on"),
            elements=elements,
            recipe=recipe,
            seeds=seeds,
            runner=runner,
            code_root=code_root,
            stage=sub_stage,
            keep=keep,
            look=look,
            extra_words=item.get("extra_words"),
            feather=feather,
            recipe_mode=recipe_mode,
            priority=priority,
            edit_model=edit_model,
            drafts=item.get("drafts", drafts),
            choose=item_choose,
            unattended=step_unattended,
            protect=item.get("protect"),
            neighbours=item.get("neighbours"),
            goes_too=item.get("goes_too"),
        )
        steps_out.append({"step": idx, "name": item["name"], **res})
        if res["status"] == "choose":
            return {
                "status": "choose",
                "reason": None,
                "current_step": idx,
                "sheet": res["sheet"],
                "candidates": res["candidates"],
                "remaining": things[idx:],
                "image": cur,
                "mask": union_mask,
                "steps": steps_out,
                "looked_at": False,
                "review_state": "choose",
            }
        if res["status"] not in DRAWN:
            return {
                "status": "no proposal",
                "reason": f"step {idx} ({item['name']}) failed: {res['reason']}",
                "image": cur,
                "mask": union_mask,
                "steps": steps_out,
            }
        if not res.get("looked_at", False):
            all_looked = False
        cur = res["image"]
        union_mask = np.maximum(union_mask, res["mask"])
        if stop_after_each and idx < len(things):
            return {
                "status": "choose",
                "reason": None,
                "current_step": idx,
                "sheet": res["sheet"],
                "remaining": things[idx:],
                "image": cur,
                "mask": union_mask,
                "steps": steps_out,
                "looked_at": all_looked,
                "review_state": "looked at" if all_looked else "not looked at",
            }

    return {
        "status": "ok",
        "reason": None,
        "image": cur,
        "mask": union_mask,
        "steps": steps_out,
        "looked_at": all_looked,
        "review_state": "looked at" if all_looked else "not looked at",
    }


_ORIG_COMPOSITE_WIDE_SOFT = composite_wide_soft
_ORIG_RAW_COMPOSITE_WIDE_SOFT = _composite_wide_soft
_ORIG_CHECK_CANDIDATE = check_candidate
_ORIG_MOVED_STAYS = _moved_stays


