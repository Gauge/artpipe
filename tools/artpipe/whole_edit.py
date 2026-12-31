"""Whole-picture edit selective extraction: keep only what really changed (with shadows & reflections).

Stdlib-only at import time so `./art check` and CLI discovery load zero heavy libraries.

Flow for adding, replacing, or removing a thing without a masked box:
1. For remove/replace (or whenever `element` / `box` is supplied), mark the named thing in the source first
   (via SAM 3 or explicit box) so only that thing and its own shadow & reflection may change.
2. Run the edit model on the whole picture so horizon, lighting, perspective, and surroundings stay coherent.
3. Gently align any sub-pixel/small shift and remove smooth global colour/brightness drift measured on unchanged pixels.
4. Find what really changed via shift-tolerant two-threshold hysteresis (strong core changes grown into connected
   cast shadows and water/ground reflections).
5. When a target thing was marked, keep ONLY the changed component(s) overlapping that target (+ its shadow/reflection)
   and revert every other unrelated changed area byte-for-byte back to the untouched source (`reverted_changes`).
6. On removals over regular/perspective periodic surfaces (such as a checkerboard floor), synthesize an exact
   perspective-aligned periodic continuation on confirmed surface rows.
7. On flat-colour and pixel-art pictures, restore crisp pixel blocks / flat palette and hard boundaries, and check
   sharpness & colour count against the untouched area.
8. On remove/replace with a marked target, check whether the old thing (or a chunk of it) still matches the source
   and warn plainly when anything was left behind (`old_thing_check`).
"""

from __future__ import annotations

import re

EXTRA_MIN_SHARE = 0.002     # >= 0.2% of image area (and >= 256 px) counts as a noteworthy extra change
EXTRA_MIN_PX = 256
EXTRA_GAP_FRAC = 0.05       # separation > 5% of image diagonal between extra region and primary region
WIDE_CHANGE_SHARE = 0.35    # > 35% of image changed suggests background/lighting shift beyond one object
REMOVE_EFFECTS_WARNING = "A shadow or reflection can remain after removing the thing that cast it."


class NeedsEditAnswer(ValueError):
    """A picture needs a new outline or an answer before it can be used."""


OPERATIONS = {
    "add": "add a new object while keeping the rest of the picture exact",
    "replace": "replace a marked object (box or element) with another and check nothing old remains",
    "remove": "remove a marked object (box or element) and check nothing old remains",
    "edit": "modify the picture while keeping unchanged pixels exact",
}
SPATIAL_HINTS = ("top", "bottom", "left", "right", "center")


def needs_operation(step: dict) -> dict | None:
    """Return a plan question dict when `edit` + `keep_unchanged` omits `operation` or target for remove/replace."""
    if step.get("kind") != "edit" or not step.get("keep_unchanged"):
        return None
    if step.get("rejoin") or step.get("outline_only"):
        return None
    op = step.get("operation")
    if op is None:
        return {
            "field": "operation",
            "error": (f"{step['id']}: set `operation` ({', '.join(OPERATIONS)}) when keep_unchanged is true. "
                      "Prompt words never choose the operation. No job was made."),
            "choices": dict(OPERATIONS),
            "set": {"operation": "?"},
        }
    if op == "remove" and step.get("remove_target") and not str(step.get("element") or "").strip():
        import remove_shared

        if named := remove_shared.outline_has_name(step):
            return None
        return {
            "field": "element",
            "error": (f"{step['id']}: write the name of the thing marked by remove_target in `element`, so the removal prompt "
                      "does not fall back to 'marked thing'."
                      + (f" The outline {step['remove_target']} has no name of its own." if named is False else "")),
            "choices": {"element": "short name of the thing marked by remove_target"},
            "set": {"element": "?"},
        }
    if op in ("remove", "replace") and not (step.get("box") or step.get("element") or step.get("outlines_from") or op == "remove" and step.get("remove_target")):
        return {
            "field": "element",
            "error": (f"{step['id']}: set `box` ([x0, y0, x1, y1]) or `element` (object name for SAM 3) "
                      f"for operation={op} with keep_unchanged. Prompt words never choose the target. No job was made."),
            "choices": {"box": "pixel rectangle [x0, y0, x1, y1]", "element": "name of the object to segment via SAM 3"},
            "set": {"box": "?"},
        }
    return None


def _normalize_points(raw) -> list[list[float]]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw):
        return [[float(raw[0]), float(raw[1])]]
    out = []
    if isinstance(raw, (list, tuple)):
        for pt in raw:
            if isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt):
                out.append([float(pt[0]), float(pt[1])])
    return out


def _extract_box_outline_from_part(
    part: dict | None,
    seg_dir,
    rect_mask,
    box: list[int],
    *,
    box_choice: int | None = None,
    grow_margin: bool = True,
    candidates_dir=None,
):
    """Filter one SAM 3 part record to components overlapping `box`, optionally growing by a small margin."""
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    h, w = rect_mask.shape
    seg_dir = Path(seg_dir)
    if part is None or not part.get("found") or not part.get("mask"):
        return None, 0, "nothing_found", {}
    with Image.open(seg_dir / part["mask"]) as mim:
        if mim.size != (w, h):
            mim = mim.resize((w, h), Image.Resampling.NEAREST)
        found = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
    if not found.any():
        return None, 0, "empty_mask", {}

    rect_px = max(1, int(rect_mask.sum()))
    lbl, n = ndi.label(found)
    if part.get("instances"):
        owner = np.zeros(n + 1, dtype=np.int32)
        most = np.zeros(n + 1, dtype=np.int64)
        for number, one in enumerate(part["instances"], 1):
            with Image.open(seg_dir / one["mask"]) as mim:
                shares = np.bincount(lbl[np.asarray(mim.resize((w, h), Image.Resampling.NEAREST).convert("L")) >= 128], minlength=n + 1)
            owner[shares > most] = number
            most = np.maximum(most, shares)
        thing = np.where(owner > 0, owner, len(part["instances"]) + np.arange(n + 1))
    else:
        thing = np.arange(n + 1)

    kept_entries = []
    for cid in range(1, n + 1):
        comp = lbl == cid
        ov = int((comp & rect_mask).sum())
        if ov <= 0:
            continue
        c_px = int(comp.sum())
        if c_px < 9:
            continue
        qualifies = (
            ov >= max(1, int(0.15 * c_px))
            or (ov >= max(48, int(0.05 * rect_px)) and ov >= 0.08 * c_px)
        )
        if not qualifies:
            continue
        ys_c, xs_c = np.nonzero(comp)
        cbox = [int(xs_c.min()), int(ys_c.min()), int(xs_c.max()) + 1, int(ys_c.max()) + 1]
        kept_entries.append((cbox[0], cbox[1], -c_px, cid, cbox, c_px))
    if not kept_entries:
        return None, 0, "no_qualifying_component", {}

    pieces: dict = {}
    for entry in kept_entries:
        pieces.setdefault(int(thing[entry[3]]), []).append(entry)
    kept_entries = []
    for own in pieces.values():
        cbox = [min(e[4][0] for e in own), min(e[4][1] for e in own), max(e[4][2] for e in own), max(e[4][3] for e in own)]
        px = sum(e[5] for e in own)
        kept_entries.append((cbox[0], cbox[1], -px, [e[3] for e in own], cbox, px))
    kept_entries.sort()
    extra_meta: dict = {}
    notes: list[str] = []
    # Small slivers beside one dominant piece (>= 90% of pixels) are the same thing, not multiple things in a box.
    if len(kept_entries) > 1 and box_choice is None:
        total_px = sum(entry[5] for entry in kept_entries)
        dom_idx = max(range(len(kept_entries)), key=lambda i: kept_entries[i][5])
        if kept_entries[dom_idx][5] >= 0.90 * total_px:
            sliver_count = len(kept_entries) - 1
            extra_meta["minor_slivers_ignored"] = sliver_count
            notes.append(f"ignored {sliver_count} small sliver(s) in box")
            kept_entries = [kept_entries[dom_idx]]

    if box_choice is not None:
        box_choice = int(box_choice)
        if not 1 <= box_choice <= len(kept_entries):
            raise ValueError(f"box_choice={box_choice} is out of range for the {len(kept_entries)} things found in the box")

    box_candidates = []
    cdir = Path(candidates_dir) if candidates_dir is not None else None
    if len(kept_entries) > 1:
        if cdir is not None:
            cdir.mkdir(parents=True, exist_ok=True)
        for idx, entry in enumerate(kept_entries, 1):
            row = {"number": idx, "box": entry[4], "pixels": entry[5]}
            if cdir is not None:
                cmask = np.isin(lbl, entry[3])
                cpath = cdir / f"outline_{idx:02d}_candidate.png"
                Image.fromarray(cmask.astype(np.uint8) * 255).save(cpath)
                row["mask_path"] = str(cpath)
            box_candidates.append(row)
        extra_meta["multiple_in_box"] = True
        extra_meta["box_candidates"] = box_candidates
        notes.append("multiple_things_in_box")
        if box_choice is not None:
            found = np.isin(lbl, kept_entries[box_choice - 1][3])
            extra_meta["box_choice"] = box_choice
        else:
            found = np.isin(lbl, [cid for entry in kept_entries for cid in entry[3]])
    else:
        found = np.isin(lbl, kept_entries[0][3])

    ov_total = int((found & rect_mask).sum())
    if ov_total < 1:
        return None, 0, "no_box_overlap", {}
    if float(found.mean()) > 0.65 and int(found.sum()) > 4 * rect_px:
        return None, 0, "rejected_too_large", {}

    if grow_margin:
        bw, bh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        margin = max(3, min(8, int(round(min(bw, bh) * 0.015))))
        k = ndi.generate_binary_structure(2, 2)
        grown = ndi.binary_dilation(found, structure=k, iterations=margin)
    else:
        margin = 0
        grown = found

    outside_px = int((grown & ~rect_mask).sum())
    if outside_px > 0:
        extra_meta["extends_outside_box"] = True
        extra_meta["outside_box_pixels"] = outside_px
        notes.append("extends_outside_box")
    if notes:
        extra_meta["notes"] = notes
    return grown, margin, str(part.get("method") or "sam3_box"), extra_meta


def _find_box_outline(
    source_path,
    rect_mask,
    box: list[int],
    dest,
    *,
    word: str | None = None,
    points: list[list[float]] | None = None,
    negative_points: list[list[float]] | None = None,
    box_choice: int | None = None,
    priority: int = 1,
    predictor=None,
):
    """Find the outline of the thing inside `box` via SAM 3, dilated by a small margin.

    Only connected components that genuinely overlap `box` count; outside twins and unrelated
    pieces are rejected unconditionally. Multiple qualifying things in one box are returned
    numbered with their boxes so the calling agent can choose via `box_choice` or `points`.
    A component cut by the box may extend outside it, recorded with a note.

    Returns `(mask_bool, margin_px, method, extra_meta)` or `(None, 0, reason, {})`.
    """
    from pathlib import Path

    if source_path is None or not Path(source_path).is_file():
        return None, 0, "no_source_file", {}
    try:
        import segment

        if predictor is None and segment.find_sam3_weights() is None:
            return None, 0, "sam3_unavailable", {}
        seg_dir = Path(dest) / "_box_outline_seg"
        seg_dir.mkdir(parents=True, exist_ok=True)
        spec: dict = {"box": [int(v) for v in box]}
        if word and str(word).strip():
            spec["prompt"] = str(word).strip()
        if points:
            spec["points"] = points
        if negative_points:
            spec["negative_points"] = negative_points
        rep = segment.segment_image(
            source_path,
            seg_dir,
            parts={"target": spec},
            engine="sam3",
            clip_foreground="none",
            priority=priority,
            predictor=predictor,
            instances="prompt" in spec,
        )
        part = next((p for p in (rep.get("parts") or []) if p.get("found") and p.get("mask")), None)
        return _extract_box_outline_from_part(part, seg_dir, rect_mask, box, box_choice=box_choice, grow_margin=True)
    except ValueError:
        raise
    except (OSError, RuntimeError):
        return None, 0, "finder_error", {}


def resolve_target_mask(
    source_path,
    source_size: tuple[int, int],
    prompt: str = "",
    dest=None,
    *,
    element=None,
    box=None,
    points=None,
    negative_points=None,
    box_mode: str | None = None,
    box_choice: int | None = None,
    operation=None,
    spatial_hints: list[str] | None = None,
    priority: int = 1,
    predictor=None,
):
    """Mark the target object in `source` from explicit `box` or `element` (never parsed from prompt words).

    Priority:
    1. Explicit `box = [x0, y0, x1, y1]`: by default (`box_mode != "rectangle"`), asks SAM 3 for
       the outline of the thing inside the box (with `element` word and/or `points` if supplied),
       dilated by a small margin. Falls back to the rectangle with a note only when nothing is found.
    2. Explicit `element` string (segmented via SAM 3).

    Returns `(target_mask_bool_or_None, target_meta_dict)`.
    """
    from pathlib import Path
    import numpy as np
    from PIL import Image

    w, h = int(source_size[0]), int(source_size[1])
    op = operation or "edit"
    hints = list(spatial_hints or ())
    pos_pts = _normalize_points(points)
    neg_pts = _normalize_points(negative_points)

    if box is not None:
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        rect_mask = np.zeros((h, w), dtype=bool)
        if not (x1 > x0 and y1 > y0):
            raise ValueError("The target box is outside the source picture; give a box that overlaps it.")
        rect_mask[y0:y1, x0:x1] = True
        word = str(element).strip() if isinstance(element, str) and element.strip() else None
        label = word or "marked thing"
        if str(box_mode or "outline").strip().lower() == "rectangle":
            return rect_mask, {
                "source": "box_rectangle",
                "label": label,
                "op": op,
                "box": [x0, y0, x1, y1],
                "box_outline_found": False,
            }
        outline, margin_px, method, extra_meta = _find_box_outline(
            source_path,
            rect_mask,
            [x0, y0, x1, y1],
            dest,
            word=word,
            points=pos_pts,
            negative_points=neg_pts,
            box_choice=box_choice,
            priority=priority,
            predictor=predictor,
        )
        if outline is not None and outline.any():
            ys, xs = np.nonzero(outline)
            fbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            meta = {
                "source": "sam3_box",
                "method": method,
                "label": label,
                "op": op,
                "box": [x0, y0, x1, y1],
                "found_box": fbox,
                "margin_px": int(margin_px),
                "share": round(float(outline.mean()), 4),
                "box_outline_found": True,
                **({"points": pos_pts} if pos_pts else {}),
                **({"negative_points": neg_pts} if neg_pts else {}),
                **extra_meta,
            }
            if extra_meta.get("notes") and "note" not in meta:
                meta["note"] = extra_meta["notes"][0]
            return outline, meta
        return rect_mask, {
            "source": "box_rectangle_fallback",
            "fallback_reason": method,
            "note": "box_outline_not_found",
            "label": label,
            "op": op,
            "box": [x0, y0, x1, y1],
            "box_outline_found": False,
        }

    phrase = str(element).strip() if isinstance(element, str) and element.strip() else None
    if not phrase or source_path is None:
        return None, {"source": "none", "op": op}

    import segment
    import repaint

    if predictor is None and segment.find_sam3_weights() is None:
        raise ValueError("Marking an element needs SAM 3; supply a box or install SAM 3.")
    seg_dir = Path(dest) / "_target_seg"
    seg_dir.mkdir(parents=True, exist_ok=True)
    pil_m = repaint.resolve_element_mask(Path(source_path), phrase, seg_dir, grow=4, predictor=predictor)
    mask_bool = np.asarray(pil_m.convert("L"), dtype=np.uint8) >= 128
    if mask_bool.shape != (h, w):
        pil_m = pil_m.resize((w, h), Image.Resampling.NEAREST)
        mask_bool = np.asarray(pil_m.convert("L"), dtype=np.uint8) >= 128
    if not mask_bool.any():
        raise ValueError(f"Could not mark the element {phrase!r}; give a box or try a clearer name. The finder looks for these words, so name the thing plainly, such as 'sleeve', and describe it in `prompt`.")
    ys, xs = np.nonzero(mask_bool)
    tbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    return mask_bool, {
        "source": "sam3_element",
        "label": phrase,
        "op": op,
        "box": tbox,
        "share": round(float(mask_bool.mean()), 4),
    }


def check_old_thing_gone(
    src_rgb,
    out_rgb,
    target_mask,
    *,
    target_label: str | None = None,
    op: str = "replace",
) -> dict:
    """Check whether the marked old thing (or a noticeable part of it) still remains in `out_rgb`.

    Compares both colour (`Lab dE`) and local texture correlation (7x7 luminance NCC) inside `target_mask`.
    Similarity is a warning about the marked pixels, not proof of object identity.
    """
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    tmask = np.asarray(target_mask, dtype=bool)
    label = target_label or "old object"
    if tmask.any() and np.array_equal(src_rgb[tmask], out_rgb[tmask]):
        return {"checked": True, "gone": False, "label": label, "remaining_share": 1.0,
                "warning": f"The pixels marked for '{label}' stayed unchanged. Check the selection and try another take."}
    # Erode 2 px so background fringe pixels on the mask perimeter are not miscounted as leftover object
    inner = ndi.binary_erosion(tmask, iterations=2)
    if int(inner.sum()) < 64:
        inner = tmask
    n_t = int(inner.sum())
    if n_t < 32:
        return {"checked": False, "gone": None, "warning": "The target is too small for the old-thing check; inspect it at full size."}

    y, x = np.nonzero(inner)
    y0, x0 = max(0, int(y.min()) - 3), max(0, int(x.min()) - 3)
    win = np.s_[y0:int(y.max())+4, x0:int(x.max())+4]
    inner, src_rgb, out_rgb = inner[win], src_rgb[win], out_rgb[win]
    lab_s = colour.srgb_to_lab(src_rgb, scale="byte", dtype=np.float32)
    lab_o = colour.srgb_to_lab(out_rgb, scale="byte", dtype=np.float32)
    d_raw = np.linalg.norm(lab_o - lab_s, axis=-1)

    gs = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    go = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.ones((7, 7), np.float32) / 49.0
    ms = cv2.filter2D(gs, -1, k)
    mo = cv2.filter2D(go, -1, k)
    vs = np.maximum(cv2.filter2D(gs * gs, -1, k) - ms * ms, 1.0)
    vo = np.maximum(cv2.filter2D(go * go, -1, k) - mo * mo, 1.0)
    cov = cv2.filter2D(gs * go, -1, k) - ms * mo
    ncc = cov / np.sqrt(vs * vo)

    # A pixel inside the old thing still matches the old thing if colour is close AND local structure matches
    still = inner & (d_raw < 9.5) & ((ncc > 0.62) | (d_raw < 4.5))
    still_clean = ndi.binary_opening(still, structure=ndi.generate_binary_structure(2, 1))
    rem_px = int(still_clean.sum())
    rem_share = rem_px / max(1, n_t)

    blob_px = 0
    blob_box = None
    if rem_px > 0:
        lbl, n_c = ndi.label(still_clean)
        sz = np.bincount(lbl.ravel())
        sz[0] = 0
        best_c = int(np.argmax(sz))
        blob_px = int(sz[best_c])
        ys, xs = np.nonzero(lbl == best_c)
        blob_box = [x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1]
    blob_share = blob_px / max(1, n_t)

    # For remove, catch even thin leftovers like a floating candle tip & wick (`blob_lim=0.08, blob_px>=60`).
    rem_lim = 0.16 if op == "remove" else 0.24
    blob_lim = 0.08 if op == "remove" else 0.15
    min_blob_px = 60 if op == "remove" else 120
    gone = not (rem_share >= rem_lim or (blob_share >= blob_lim and blob_px >= min_blob_px))

    warning = None
    if not gone:
        loc = f" (largest leftover at {blob_box})" if blob_box else ""
        warning = (
            f"Part of the original '{label}' ({rem_share:.0%} of its area{loc}) still matches the source and may "
            "have been left behind. Inspect at 100%, name every part of the old thing to remove, or try another seed."
        )

    return {
        "checked": True,
        "gone": gone,
        "label": label,
        "target_pixels": n_t,
        "remaining_pixels": rem_px,
        "remaining_share": round(rem_share, 4),
        "largest_blob_share": round(blob_share, 4),
        **({"largest_blob_box": blob_box} if blob_box else {}),
        **({"warning": warning} if warning else {}),
    }


def _place_name(box: list[int], width: int, height: int) -> str:
    """Plain-English 3x3 location name for a pixel box `[x0, y0, x1, y1]`."""
    cx = 0.5 * (box[0] + box[2]) / max(1, width)
    cy = 0.5 * (box[1] + box[3]) / max(1, height)
    if (box[2] - box[0]) >= 0.75 * width and (box[3] - box[1]) >= 0.75 * height:
        return "most of the picture"
    vert = "top" if cy < 1 / 3 else ("bottom" if cy > 2 / 3 else "middle")
    horiz = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    if vert == "middle" and horiz == "center":
        return "center"
    if vert == "middle":
        return f"middle-{horiz}"
    if horiz == "center":
        return f"{vert}-center"
    return f"{vert}-{horiz}"


def _extract_goes_too_queries(goes_too, resolve=None, *, saved_region_names=()):
    """Return query entries for element-word / box specs in `goes_too` to search on a draft."""
    from pathlib import Path

    if goes_too is None:
        return []
    _img_sfx = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

    def _is_box(v):
        return (
            isinstance(v, (list, tuple))
            and len(v) == 4
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
        )

    def _is_path(text: str) -> bool:
        s = str(text or "").strip()
        if not s:
            return False
        if s.startswith(("@", "$", "/", "./", "../")) or "/" in s or "\\" in s:
            return True
        return Path(s).suffix.lower() in _img_sfx

    items = [goes_too] if (isinstance(goes_too, (str, dict)) or type(goes_too) is int or _is_box(goes_too)) else list(goes_too)
    queries = []
    for idx, item in enumerate(items, 1):
        if item is None or type(item) is int or _is_box(item):
            continue
        if isinstance(item, dict):
            if item.get("mask") is not None or item.get("number") is not None or item.get("box_mode") == "box":
                continue
            word = str(item.get("element") or (item.get("name") if item.get("box") is not None else "") or "").strip()
            if word and (item.get("box") is not None or " ".join(word.casefold().replace("_", " ").split()) not in saved_region_names):
                spec: dict = {"prompt": word}
                if item.get("box") is not None:
                    spec["box"] = [int(v) for v in item["box"]]
                queries.append((f"__go_{idx}__", spec, word))
        elif isinstance(item, str):
            s = item.strip()
            name = " ".join(s.casefold().replace("_", " ").split())
            if not s or s.startswith("#") or _is_path(s) or name in saved_region_names:
                continue
            if resolve is not None:
                try:
                    if resolve(s).is_file():
                        continue
                except Exception:
                    pass
            if Path(s).is_file():
                continue
            queries.append((f"__go_{idx}__", {"prompt": s}, s))
    return queries


def parse_draft_choice(val, count: int | None = None) -> list[int]:
    """Validate a choice, and resolve it when the number of candidates is known."""
    if isinstance(val, str) and val.strip().lower() == "all":
        return list(range(1, count + 1)) if count is not None else []
    items = val if isinstance(val, list) else [val]
    if not items:
        raise ValueError("draft_choice needs at least one candidate number.")
    picked: list[int] = []
    for item in items:
        if type(item) is int:
            num = item
        elif isinstance(item, str) and re.fullmatch(r"#[0-9]+", item.strip()):
            num = int(item.strip()[1:])
        else:
            raise ValueError(f"draft_choice item {item!r} must be a positive integer, '#N', or 'all'")
        if num < 1:
            raise ValueError("draft_choice numbers start at 1.")
        if count is not None and num > count:
            raise ValueError(f"draft_choice={num} is out of range for the {count} found instances")
        if num not in picked:
            picked.append(num)
    return picked


def resolve_saved_draft_choice(
    prev_dir,
    prev_meta: dict | None,
    choice,
    source_size: tuple[int, int],
    *,
    pixel_art: bool | None = None,
):
    """Resolve `draft_choice` from saved draft candidates in `prev_dir` on CPU without running SAM 3."""
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    prev_dir = Path(prev_dir)
    dt = (prev_meta or {}).get("draft_target") or {}
    cands = list(dt.get("box_candidates") or dt.get("candidates") or ())
    if not cands:
        raise ValueError("draft_choice requires saved numbered draft candidates in changes.json.")
    nums = parse_draft_choice(choice, len(cands))
    if not nums:
        raise ValueError("draft_choice selected no instances.")

    w, h = int(source_size[0]), int(source_size[1])
    union_m = np.zeros((h, w), dtype=bool)
    for num in nums:
        cand = cands[num - 1]
        path = cand.get("mask") or cand.get("mask_path")
        mp = prev_dir / path if path else None
        if mp is None or not mp.is_file():
            raise FileNotFoundError(f"Saved draft candidate #{num} mask not found in {prev_dir}.")
        with Image.open(mp) as mim:
            if mim.size != (w, h):
                mim = mim.resize((w, h), Image.Resampling.NEAREST)
            union_m |= np.asarray(mim.convert("L"), dtype=np.uint8) >= 128

    if not union_m.any():
        raise ValueError(f"Saved draft candidate mask for draft_choice={choice!r} is empty.")
    if not pixel_art:
        union_m = ndi.binary_dilation(union_m, structure=ndi.generate_binary_structure(2, 2), iterations=3)
    ys, xs = np.nonzero(union_m)
    fbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    meta = {
        "found": True,
        "source": "saved_draft_choice",
        "label": dt.get("label") or "new thing",
        "op": dt.get("op") or (prev_meta or {}).get("op") or "replace",
        "draft_choice": choice if isinstance(choice, str) else (nums[0] if len(nums) == 1 else nums),
        "box": fbox,
        "share": round(float(union_m.mean()), 4),
        "box_candidates": cands,
    }
    return union_m, meta


def carry_draft_candidates(meta, source_dir, dest):
    """Keep numbered masks usable through intermediate rejoins."""
    from pathlib import Path
    import shutil

    if not meta or source_dir == dest:
        return meta
    candidates = meta.get("box_candidates") or meta.get("candidates")
    if not candidates:
        return meta
    copied = []
    for index, candidate in enumerate(candidates, 1):
        row = dict(candidate)
        path = row.get("mask") or row.get("mask_path")
        if path:
            src = source_dir / path
            if src.is_file():
                name = Path("draft_find", "candidates", f"outline_{index:02}_candidate.png")
                out = dest / name
                out.parent.mkdir(parents=True, exist_ok=True)
                if src.resolve() != out.resolve():
                    shutil.copyfile(src, out)
                row["mask"] = name.as_posix()
                row.pop("mask_path", None)
        copied.append(row)
    return {**meta, "box_candidates": copied}


def resolve_draft_outlines(
    draft_entries: list[tuple],
    source_size: tuple[int, int],
    *,
    draft_element: str | None = None,
    box=None,
    points=None,
    negative_points=None,
    box_mode: str | None = None,
    box_choice: int | None = None,
    goes_too=None,
    saved_region_names=(),
    op: str = "replace",
    spatial_hints: list[str] | None = None,
    pixel_art: bool | None = None,
    priority: int = 3,
    resolve=None,
):
    """Find the new/added thing and any named `goes_too` effects across ALL drafts in ONE SAM 3 search.

    `draft_entries`: list of `(folder_path, raw_draft_path)` tuples.
    Returns list of `(dmask_bool_or_None, dmeta_dict_or_None, draft_go_mask_or_None)` matching `draft_entries`.
    If the new thing is not found in a draft, `dmask` is None and `dmeta["found"]` is False (never guesses).
    """
    from pathlib import Path
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi

    w, h = int(source_size[0]), int(source_size[1])
    pos_pts = _normalize_points(points)
    neg_pts = _normalize_points(negative_points)
    word = str(draft_element).strip() if isinstance(draft_element, str) and draft_element.strip() else None
    go_queries = _extract_goes_too_queries(goes_too, resolve=resolve, saved_region_names=saved_region_names)
    box_is_rect = box is not None and str(box_mode or "outline").strip().lower() == "rectangle"

    want_new = bool(
        word
        or (op in ("add", "replace") and (box is not None or pos_pts))
    )
    if not draft_entries or (not want_new and not go_queries):
        return [(None, None, None) for _ in draft_entries]

    # Fast CPU path when only an explicit rectangle box was asked with no SAM 3 word or goes_too words
    if box_is_rect and not go_queries:
        x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
        rect = np.zeros((h, w), dtype=bool)
        if x1 > x0 and y1 > y0:
            rect[y0:y1, x0:x1] = True
        meta = {"found": bool(rect.any()), "source": "box_rectangle", "label": "box", "op": op,
                "box": [x0, y0, x1, y1], "box_outline_found": False}
        return [(rect if rect.any() else None, dict(meta), None) for _ in draft_entries]

    batch_jobs = []
    new_qmode = None
    rect_mask = None
    clamped_box = None
    if box is not None:
        bx0, by0, bx1, by1 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
        if bx1 > bx0 and by1 > by0:
            clamped_box = [bx0, by0, bx1, by1]
            rect_mask = np.zeros((h, w), dtype=bool)
            rect_mask[by0:by1, bx0:bx1] = True

    for folder, raw_path in draft_entries:
        seg_dir = Path(folder) / "draft_find"
        seg_dir.mkdir(parents=True, exist_ok=True)
        parts: dict[str, dict] = {}
        if want_new and not box_is_rect:
            if clamped_box is not None:
                nspec: dict = {"box": list(clamped_box)}
                if word:
                    nspec["prompt"] = word
                if pos_pts:
                    nspec["points"] = pos_pts
                if neg_pts:
                    nspec["negative_points"] = neg_pts
                parts["__new__"] = nspec
                new_qmode = "box"
            elif word:
                nspec = {"prompt": word}
                if pos_pts:
                    nspec["points"] = pos_pts
                if neg_pts:
                    nspec["negative_points"] = neg_pts
                parts["__new__"] = nspec
                new_qmode = "element"
            elif pos_pts:
                nspec = {"points": pos_pts}
                if neg_pts:
                    nspec["negative_points"] = neg_pts
                parts["__new__"] = nspec
                new_qmode = "points"
        for qkey, qspec, _ in go_queries:
            parts[qkey] = dict(qspec)
        batch_jobs.append({"image": str(raw_path), "out": str(seg_dir), "parts": parts})

    import segment

    try:
        segment.find_sam3_weights()
    except FileNotFoundError:
        out = []
        for _ in draft_entries:
            dmeta = (
                {"found": False, "source": "sam3_unavailable", "label": word or "new thing", "op": op, "raw_draft": "raw_edit.png"}
                if want_new else None
            )
            out.append((None, dmeta, None))
        return out

    docs = segment.segment_batch(
        batch_jobs,
        engine="sam3",
        clip_foreground="none",
        overlap="allow",
        instances=True,
        priority=priority,
    )

    results = []
    grow_ok = not bool(pixel_art)
    for (folder, _), doc in zip(draft_entries, docs):
        folder_p = Path(folder)
        seg_dir = folder_p / "draft_find"
        cand_dir = seg_dir / "candidates"
        by_name = {(p.get("id") or p.get("name")): p for p in (doc.get("parts") or [])}

        # 1. Extract new/added thing outline
        dmask, dmeta = None, None
        if want_new:
            p_new = by_name.get("__new__")
            if p_new and p_new.get("found") and p_new.get("mask"):
                multi = len(p_new.get("instances") or ()) > 1
                if (new_qmode == "box" and rect_mask is not None) or multi:
                    search_rect = rect_mask if rect_mask is not None else np.ones((h, w), dtype=bool)
                    search_box = clamped_box or [0, 0, w, h]
                    dmask, _, method, extra = _extract_box_outline_from_part(
                        p_new, seg_dir, search_rect, search_box,
                        box_choice=box_choice, grow_margin=grow_ok, candidates_dir=cand_dir,
                    )
                    # Convert candidate mask paths to folder-relative posix paths for changes.json & CPU rejoin
                    cands_rel = []
                    for c in (extra.get("box_candidates") or ()):
                        crow = dict(c)
                        mp = crow.pop("mask_path", None)
                        if mp and Path(mp).is_file():
                            crow["mask"] = Path(mp).relative_to(folder_p).as_posix()
                        cands_rel.append(crow)
                    if cands_rel:
                        extra["box_candidates"] = cands_rel
                    if dmask is not None and dmask.any():
                        ys, xs = np.nonzero(dmask)
                        fbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                        dmeta = {
                            "found": True,
                            "source": "sam3_box",
                            "method": method,
                            "label": word or "box",
                            "op": op,
                            "box": fbox,
                            "share": round(float(dmask.mean()), 4),
                            **extra,
                        }
                else:
                    with Image.open(seg_dir / p_new["mask"]) as mim:
                        if mim.size != (w, h):
                            mim = mim.resize((w, h), Image.Resampling.NEAREST)
                        found = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
                    if found.any():
                        dmask = (
                            ndi.binary_dilation(found, structure=ndi.generate_binary_structure(2, 2), iterations=4)
                            if grow_ok else found
                        )
                        ys, xs = np.nonzero(dmask)
                        fbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                        dmeta = {
                            "found": True,
                            "source": f"sam3_{new_qmode}",
                            "label": word or "points",
                            "op": op,
                            "box": fbox,
                            "share": round(float(dmask.mean()), 4),
                        }
            if dmeta is not None and dmeta.get("multiple_in_box") and box_choice is None:
                dmask = None
                dmeta.update(found=False, source="ambiguous", multiple_instances=True, raw_draft="raw_edit.png")
            if dmask is None and dmeta is None:
                dmeta = {
                    "found": False,
                    "source": "not_found",
                    "label": word or ("box" if clamped_box else "new thing"),
                    "op": op,
                    "raw_draft": "raw_edit.png",
                }

        # 2. Extract draft `goes_too` outlines (new shadow, mirror, glow)
        draft_go = None
        for qkey, spec, _ in go_queries:
            pg = by_name.get(qkey)
            if not pg or not pg.get("found") or not pg.get("mask"):
                continue
            if box := spec.get("box"):
                bx0, by0, bx1, by1 = box
                region = np.zeros((h, w), dtype=bool)
                region[max(0, by0):min(h, by1), max(0, bx0):min(w, bx1)] = True
                gm, _, _, _ = _extract_box_outline_from_part(pg, seg_dir, region, box, grow_margin=True)
            else:
                with Image.open(seg_dir / pg["mask"]) as mim:
                    if mim.size != (w, h):
                        mim = mim.resize((w, h), Image.Resampling.NEAREST)
                    gm = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
                gm = ndi.binary_dilation(gm, structure=ndi.generate_binary_structure(2, 2), iterations=3)
            if gm is not None and gm.any():
                draft_go = gm if draft_go is None else (draft_go | gm)

        results.append((dmask, dmeta, draft_go))
    return results


def _draw_draft_outline(raw_rgb, dmask, color=(255, 24, 210)):
    """Draw the found new-thing outline cleanly on top of the raw draft so a caller can judge it."""
    import cv2
    import numpy as np

    canvas = np.asarray(raw_rgb, dtype=np.uint8).copy()
    h, w = canvas.shape[:2]
    m = np.asarray(dmask, dtype=bool)
    if m.shape != (h, w) or not m.any():
        return canvas
    tint = np.asarray(color, dtype=np.float32)
    f = canvas.astype(np.float32)
    f[m] = 0.82 * f[m] + 0.18 * tint
    canvas = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    thick = max(2, int(round(max(w, h) / 260.0)))
    cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, cnts, -1, color, thick)
    return canvas


def _draw_draft_candidates(raw_rgb, candidates: list[dict], base_dir=None):
    """Draw numbered candidate outlines (#1, #2, ...) on raw_edit.png so a caller can pick via draft_choice."""
    from pathlib import Path
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    canvas = np.asarray(raw_rgb, dtype=np.uint8).copy()
    h, w = canvas.shape[:2]
    palette = [
        (255, 45, 210),
        (40, 230, 255),
        (95, 245, 95),
        (255, 210, 50),
        (255, 110, 55),
        (170, 130, 255),
    ]
    thick = max(2, int(round(max(w, h) / 240.0)))
    badges = []
    for idx, cand in enumerate(candidates or (), 1):
        col = palette[(idx - 1) % len(palette)]
        num = int(cand.get("number") or idx)
        m_ref = cand.get("mask") or cand.get("mask_path")
        if m_ref:
            mp = Path(m_ref)
            if not mp.is_absolute() and base_dir is not None:
                mp = Path(base_dir) / mp
            if mp.is_file():
                with Image.open(mp) as mim:
                    mb = np.asarray(mim.resize((w, h), Image.Resampling.NEAREST).convert("L")) >= 128
                if mb.any():
                    canvas = _draw_draft_outline(canvas, mb, col)
                    ys, xs = np.nonzero(mb)
                    badges.append((cand.get("mark", f"#{num}"), int(xs.min()), int(ys.min()), col))
                    continue
        if isinstance(cand.get("box"), (list, tuple)) and len(cand["box"]) == 4:
            x0, y0, x1, y1 = (int(v) for v in cand["box"])
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, thick)
            badges.append((cand.get("mark", f"#{num}"), x0, y0, col))

    im = Image.fromarray(canvas, "RGB")
    dr = ImageDraw.Draw(im)
    font = ImageFont.load_default(max(16, round(min(w, h) / 20)))
    for txt, bx, by, col in badges:
        tb = dr.textbbox((0, 0), txt, font=font)
        tw, th = tb[2] - tb[0] + 10, tb[3] - tb[1] + 8
        px = max(2, min(w - tw - 2, bx))
        py = max(2, min(h - th - 2, by))
        dr.rectangle([px, py, px + tw, py + th], fill=(16, 18, 22), outline=col, width=2)
        dr.text((px + 5, py + 3), txt, fill=col, font=font)
    return np.asarray(im, dtype=np.uint8)


def _extract_taken_changes(mask_u8, changed_px, h: int, w: int):
    """Split a targetless edit's taken pixels into numbered separate changes with box, place, share, and stay masks.

    Eight or more small ones, such as flakes of snow, are one change."""
    import numpy as np
    from scipy import ndimage as ndi

    core = (mask_u8 >= 128) & changed_px
    if not core.any():
        core = (mask_u8 > 0) & changed_px
    if not core.any():
        return [], []
    lbl, cnt = ndi.label(core, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lbl.ravel(), minlength=cnt + 1)
    small = (sizes < EXTRA_MIN_SHARE * h * w) & (np.arange(cnt + 1) > 0)
    if small.sum() >= 8:
        cnt += 1
        lbl[small[lbl]] = cnt
        sizes = np.bincount(lbl.ravel(), minlength=cnt + 1)
    keep_ids = [i for i in range(1, cnt + 1) if sizes[i] >= 16]
    if not keep_ids:
        keep_ids = [int(np.argmax(sizes[1:])) + 1]
    keep_core = np.isin(lbl, keep_ids)
    # Assign soft feather pixels (`mask_u8 > 0`) to their nearest kept core so `stays` removes the full feather too.
    _, nearest = ndi.distance_transform_edt(~keep_core, return_indices=True)
    nearest_lbl = lbl[nearest[0], nearest[1]]
    feather_dist = ndi.distance_transform_edt(~keep_core)
    active = (mask_u8 > 0) & (feather_dist <= 24.0)
    full_lbl = np.where(keep_core, lbl, np.where(active, nearest_lbl, 0))

    raw_rows = []
    k_rim = ndi.generate_binary_structure(2, 2)
    other_cores_all = keep_core
    for cid in keep_ids:
        c_core = lbl == cid
        ys, xs = np.nonzero(c_core)
        if not ys.size:
            continue
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        px = int(c_core.sum())
        stay_m = (full_lbl == cid)
        stay_m = (ndi.binary_dilation(stay_m, structure=k_rim, iterations=2) & ~(other_cores_all & ~c_core)) | c_core
        raw_rows.append((box[0], box[1], -px, box, px, stay_m))
    raw_rows.sort()
    rows = []
    masks = []
    denom = float(max(1, h * w))
    for idx, (_, _, _, box, px, stay_m) in enumerate(raw_rows, 1):
        rows.append({
            "number": idx,
            "box": box,
            "place": _place_name(box, w, h),
            "pixels": px,
            "share": round(px / denom, 4),
        })
        masks.append(stay_m)
    return rows, masks


def _left_out_warning(rows):
    if not rows:
        return ""
    listed = "; ".join(f"#{row['number']} at {row['place']} {row['box']}, {row['share']:.1%} of the picture, up to {row['levels']:.0f} levels"
                       for row in rows[:5])
    noun = "change" if len(rows) == 1 else "changes"
    return f"The draft has {len(rows)} more {noun}, faint or loose, left out here: {listed}. On a rejoin goes_too [\"#N\"] brings one in."


def persist_taken_changes(report: dict, dest, *, prior_outlines=None):
    """Write numbered masks of what a targetless edit took and left out, and register them in `report['outlines']` for CPU rejoin."""
    from pathlib import Path
    import numpy as np
    from PIL import Image

    taken_masks = report.pop("_taken_change_masks", None) or []
    left_masks = report.pop("_left_out_masks", None) or []
    sheet_im = report.pop("_sheet_image", None)
    if sheet_im is not None:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        sheet_im.save(dest / "sheet.png")
    rows = [(row, mask, "taken_change") for row, mask in zip(report.get("taken_changes") or (), taken_masks)]
    left_rows = report.get("unasked_changes") if left_masks else []
    said = _left_out_warning(left_rows)
    rows += [(row, mask, "left_out_change") for row, mask in zip(left_rows, left_masks)]
    if not rows:
        return
    dest = Path(dest)
    outlines_dir = dest / "outlines"
    outlines_dir.mkdir(parents=True, exist_ok=True)
    existing = list(prior_outlines if prior_outlines is not None else (report.get("outlines") or ()))
    max_num = max((int(r.get("number", 0)) for r in existing if isinstance(r, dict)), default=0)

    # Match surviving components against the outlines of the join before, so that numbers stay stable across rejoins.
    prior_taken = []
    for r in existing:
        if isinstance(r, dict) and r.get("role") in ("taken_change", "left_out_change") and r.get("mask"):
            mp = dest / r["mask"]
            if mp.is_file():
                with Image.open(mp) as mim:
                    pm = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
                prior_taken.append((r, pm))
    matched_prior = set()

    for row, m_bool, role in rows:
        reused = None
        best_ov = 0
        for p_row, pm in prior_taken:
            pnum = p_row.get("number")
            if pnum in matched_prior or pm.shape != m_bool.shape:
                continue
            ov = int((pm & m_bool).sum())
            denom = max(1, min(int(pm.sum()), int(m_bool.sum())))
            if ov >= 0.5 * denom and ov > best_ov:
                best_ov = ov
                reused = p_row
        if reused is not None:
            matched_prior.add(reused["number"])
            row["number"] = reused["number"]
            row["mask"] = reused["mask"]
            reused["role"] = role
        else:
            max_num += 1
            m_name = f"taken_{max_num:02d}.png"
            m_path = outlines_dir / m_name
            Image.fromarray(np.asarray(m_bool, dtype=np.uint8) * 255, "L").save(m_path)
            rel = f"outlines/{m_name}"
            row["number"] = max_num
            row["mask"] = rel
            existing.append({
                "number": max_num,
                "name": f"change_{max_num}",
                "role": role,
                "found": True,
                "box": row["box"],
                "place": row["place"],
                "pixels": row["pixels"],
                "share": row["share"],
                "mask": rel,
            })
    report["outlines"] = existing
    if said:
        report["warnings"] = [_left_out_warning(left_rows) if text == said else text for text in report.get("warnings") or ()]


def _build_edit_sheet(
    src_rgb,
    first_rgb,
    alt_rgb=None,
    extra_mask=None,
    *,
    first_label: str = "Joined",
    alt_label: str = "",
    notes: list[str] = (),
    draft_outline_rgb=None,
    draft_outline_caption: str | None = None,
):
    """Build a visual review sheet.

    - When connected and tight differ: Row 1 shows `Source | Primary | Alternative | Extra area`,
      and if `draft_outline_rgb` is supplied, Row 2 shows a large `Found on raw draft` panel with
      `draft_outline_caption` printed directly below it.
    - When only `draft_outline_rgb` is supplied: shows `Source | Found on raw draft | Joined` large
      enough to judge, with `draft_outline_caption` printed directly below the drawn outline.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    h, w = src_rgb.shape[:2]
    overlay_im = None
    has_split = alt_rgb is not None and extra_mask is not None
    if has_split:
        overlay = first_rgb.copy().astype(np.float32)
        if extra_mask.any():
            tint = np.array([255.0, 64.0, 196.0], dtype=np.float32)
            overlay[extra_mask] = 0.50 * overlay[extra_mask] + 0.50 * tint
        overlay_im = Image.fromarray(np.clip(np.rint(overlay), 0, 255).astype(np.uint8), "RGB")

    notes_list = list(notes or ())
    if has_split:
        tw = min(440, w)
        th = max(1, int(round(h * tw / float(max(1, w)))))
        header = 34 + (16 * min(3, len(notes_list)))
        min_text_w = 760 if (draft_outline_caption or notes_list) else 0
        sheet_w = max(tw * 4 + 12, min_text_w)
        row2_h = 0
        dw, dh = 0, 0
        if draft_outline_rgb is not None:
            dw = min(880, max(min(w, 640), tw * 2), sheet_w - 12)
            dh = max(1, int(round(h * dw / float(max(1, w)))))
            row2_h = 26 + dh + (26 if draft_outline_caption else 8)
        sheet = Image.new("RGB", (sheet_w, header + th + row2_h), (22, 22, 24))
        dr = ImageDraw.Draw(sheet)
        panels = [
            (Image.fromarray(src_rgb, "RGB"), "Source"),
            (Image.fromarray(first_rgb, "RGB"), first_label),
            (Image.fromarray(alt_rgb, "RGB"), alt_label),
            (overlay_im, f"Extra area ({extra_mask.mean() * 100:.1f}%)"),
        ]
        res_top = Image.Resampling.NEAREST if tw > w else Image.Resampling.LANCZOS
        for i, (im, title) in enumerate(panels):
            sheet.paste(im.resize((tw, th), res_top), (i * (tw + 4), header))
            dr.text((i * (tw + 4) + 6, 6), title, fill=(242, 242, 245))
        for idx, line in enumerate(notes_list[:3]):
            dr.text((6, 24 + idx * 15), line[:160], fill=(255, 200, 110))
        if draft_outline_rgb is not None:
            y2 = header + th + 6
            x2 = 6
            dr.text((x2, y2), "Found on raw draft", fill=(255, 130, 230))
            res_draft = Image.Resampling.NEAREST if dw > w else Image.Resampling.LANCZOS
            sheet.paste(
                Image.fromarray(draft_outline_rgb, "RGB").resize((dw, dh), res_draft),
                (x2, y2 + 18),
            )
            if draft_outline_caption:
                dr.text((x2, y2 + 22 + dh), draft_outline_caption, fill=(242, 242, 245))
        return overlay_im, sheet

    if draft_outline_rgb is not None:
        tw = min(680, max(w, 320)) if w >= 320 else max(w, 240)
        th = max(1, int(round(h * tw / float(max(1, w)))))
        header = 28 + (16 * min(3, len(notes_list)))
        footer = 28 if draft_outline_caption else 8
        sheet_w = max(tw * 3 + 8, 760 if (draft_outline_caption or notes_list) else tw * 3 + 8)
        sheet = Image.new("RGB", (sheet_w, header + th + footer), (22, 22, 24))
        dr = ImageDraw.Draw(sheet)
        panels = [
            (Image.fromarray(src_rgb, "RGB"), "Source"),
            (Image.fromarray(draft_outline_rgb, "RGB"), "Found on raw draft"),
            (Image.fromarray(first_rgb, "RGB"), first_label),
        ]
        res_single = Image.Resampling.NEAREST if tw > w else Image.Resampling.LANCZOS
        for i, (im, title) in enumerate(panels):
            x = i * (tw + 4)
            sheet.paste(im.resize((tw, th), res_single), (x, header))
            dr.text((x + 6, 6), title, fill=(255, 130, 230) if i == 1 else (242, 242, 245))
        for idx, line in enumerate(notes_list[:3]):
            dr.text((6, 24 + idx * 15), line[:160], fill=(255, 200, 110))
        if draft_outline_caption:
            dr.text((6, header + th + 6), draft_outline_caption, fill=(242, 242, 245))
        return None, sheet

    return None, None


def check_old_effect_gone(src_rgb, raw_rgb, go_mask, visible) -> dict | None:
    """Check whether the raw draft itself still holds part of the named old shadow/mirror in `goes_too`.

    Catches both exact unchanged leftovers and paler shadow ghosts that still project onto the
    same colour/luminance vector from the surrounding ground (`proj >= 0.30`), without
    flagging a genuinely new coloured reflection or cleanly replaced ground.
    """
    import numpy as np
    from scipy import ndimage as ndi
    from checks import colour

    go_vis = np.asarray(go_mask, dtype=bool) & np.asarray(visible, dtype=bool)
    h, w = go_vis.shape
    if int(go_vis.sum()) < 64:
        return None
    ring = ndi.binary_dilation(go_vis, iterations=12) & ~go_vis & np.asarray(visible, dtype=bool)
    lab_s = colour.srgb_to_lab(src_rgb, scale="byte", dtype=np.float32)
    lab_r = colour.srgb_to_lab(raw_rgb, scale="byte", dtype=np.float32)

    check_m = go_vis
    ghost_rem_px = 0
    ghost_blob_px = 0
    ghost_box = None
    if int(ring.sum()) >= 64:
        ring_med = np.median(lab_s[ring], axis=0)
        v_old = lab_s - ring_med
        v_old_n = np.linalg.norm(v_old, axis=-1)
        distinct = go_vis & (v_old_n > 18.0)
        if int(distinct.sum()) >= max(64, int(0.05 * int(go_vis.sum()))):
            check_m = distinct
            v_raw = lab_r - ring_med
            v_old_sq = np.maximum(np.sum(v_old * v_old, axis=-1), 1.0)
            proj = np.sum(v_raw * v_old, axis=-1) / v_old_sq
            perp = np.linalg.norm(v_raw - proj[..., None] * v_old, axis=-1)
            ghost = check_m & (proj >= 0.30) & (proj <= 1.35) & (perp < 0.55 * v_old_n)
            ghost = ndi.binary_opening(ghost, structure=ndi.generate_binary_structure(2, 1))
            ghost_rem_px = int(ghost.sum())
            if ghost_rem_px > 0:
                gl, _ = ndi.label(ghost)
                gsz = np.bincount(gl.ravel())
                gsz[0] = 0
                best_g = int(np.argmax(gsz))
                ghost_blob_px = int(gsz[best_g])
                ys, xs = np.nonzero(gl == best_g)
                ghost_box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    gchk = check_old_thing_gone(src_rgb, raw_rgb, check_m, target_label="named goes_too effect", op="replace")
    n_c = max(1, int(check_m.sum()))
    ghost_share = ghost_rem_px / float(n_c)
    ghost_blob_share = ghost_blob_px / float(n_c)
    if ghost_share >= 0.24 or (ghost_blob_share >= 0.15 and ghost_blob_px >= 120):
        gchk["gone"] = False
        if ghost_share > float(gchk.get("remaining_share", 0.0)):
            gchk["remaining_pixels"] = ghost_rem_px
            gchk["remaining_share"] = round(ghost_share, 4)
            gchk["largest_blob_share"] = round(ghost_blob_share, 4)
            if ghost_box:
                gchk["largest_blob_box"] = ghost_box
    if gchk.get("checked") and not gchk.get("gone", True):
        bbox = gchk.get("largest_blob_box")
        place = _place_name(bbox, w, h) if bbox else "the marked area"
        gchk["place"] = place
        gchk["warning"] = (
            f"The draft itself still holds {gchk['remaining_share']:.0%} of the old shadow or mirror "
            f"in goes_too at {place} {bbox}; try another draft or a local edit."
        )
    return gchk


def _changed_share(source, draft, area, visible):
    """The part of `area` that the draft painted anew."""
    import cv2
    import numpy as np
    import removal_base

    h, w = area.shape
    scale = min(1., 1536 / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    src, raw = (cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) for rgb in (source, draft))
    area, seen = (cv2.resize(mask.astype("uint8"), size, interpolation=cv2.INTER_NEAREST) != 0 for mask in (area, visible))
    area &= seen
    _, changed = removal_base._envelope(src, raw, np.zeros_like(seen), seen)
    return float((changed & area).sum() / max(1, area.sum()))


def _new_paint(source, draft, old, meta, base, box, visible):
    """Corroborate finder instances with the source-to-draft change."""
    import cv2
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from scipy import ndimage as ndi
    import removal_base

    h, w = visible.shape
    scale = min(1., 1536 / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))

    def small(mask):
        return cv2.resize(mask.astype("uint8"), size, interpolation=cv2.INTER_NEAREST) != 0

    src, raw = (cv2.resize(rgb, size, interpolation=cv2.INTER_AREA) for rgb in (source, draft))
    seen = small(visible)
    search = small(_rect_mask(h, w, *box)) & seen if box is not None else seen
    seed = np.zeros_like(seen)
    _, changed = removal_base._envelope(src, raw, seed, seen)
    changed &= search
    chosen = np.zeros((h, w), bool)
    candidates = (meta or {}).get("box_candidates") or ()
    matching = []
    for row in candidates:
        if not (base and row.get("mask")):
            continue
        with Image.open(Path(base) / row["mask"]) as image:
            mask = np.asarray(image.convert("L").resize((w, h), Image.Resampling.NEAREST)) >= 128
        area = small(mask) & search
        if not area.any():
            continue
        # The replacement stands where the old thing stood. A neighbour that only touches it is not the replacement.
        if old is not None and (area & small(old)).sum() < .1 * min(area.sum(), small(old).sum()):
            continue
        share = (changed & area).sum() / area.sum()
        if share >= .18:
            matching.append((share, row["number"], mask))
    # A thing that stood there before and was only redrawn in part changes far less than one that is new.
    best = max((share for share, _, _ in matching), default=0)
    selected = [(number, mask) for share, number, mask in matching if share >= .5 * best]
    for _, mask in selected:
        chosen |= mask
    if old is not None and len(selected) > 1:
        return None
    if chosen.any():
        meta["selected_by_change"] = [number for number, _ in selected]
        return chosen
    if candidates:
        return None

    # Without a finding or a named region, only a single clearly dominant,
    # local edit is evidence enough. A busy redraw remains a question.
    if old is not None and box is None:
        search = search & ndi.binary_dilation(small(old), iterations=3)
    labels, count = ndi.label(changed & search, structure=np.ones((3, 3), bool))
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    ids = np.argsort(areas[1:])[::-1] + 1
    if box is None and old is None and ids.size and areas[ids[0]] > seen.size * .12:
        return None
    ids = [i for i in ids if max(8, seen.size * .000015) <= areas[i] <= seen.size * .12]
    if box is None and old is None:
        if not ids or (len(ids) > 1 and areas[ids[0]] < 2 * areas[ids[1]]):
            return None
        ids = ids[:1]
    if not ids:
        return None
    take = ndi.binary_dilation(ndi.binary_fill_holes(np.isin(labels, ids)), iterations=3) & search
    return cv2.resize(take.astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST) != 0


def join_edit(
    source_rgba,
    edited_rgba,
    *,
    protect=None,
    neighbours=None,
    goes_too=None,
    goes_too_boxes=None,
    source_goes_too=None,
    target_mask=None,
    draft_mask=None,
    draft_meta: dict | None = None,
    draft_base_dir=None,
    target_label: str | None = None,
    new_thing_missing: bool = False,
    new_thing_label: str | None = None,
    op: str = "edit",
    spatial_hints: list[str] | None = None,
    follow_connected: bool | None = None,
    pixel_art: bool | None = None,
    seam="auto",
    emit_tight: bool = True,
    emit_connected: bool = True,
    settled: bool = False,
    search_box=None,
    return_draft_mask: bool = False,
):
    """Join a whole-picture `replace`, `add`, `remove`, or `edit` draft through the one shared `draft_join.join`.

    - `remove`, `replace`, and `add` all use the exact same outline-driven shared `draft_join.join`
      with its connected change (`follow_connected=True` by default). The core comes strictly from
      the outlines (`target_mask` on source, `draft_mask` on draft, `goes_too` on both, `neighbours`
      staying from source). Whenever connected and tight differ visibly, `tight_join.png` + `sheet.png`
      stand alongside so the calling agent can choose.
    - Plain `edit` with `keep_unchanged: true` and no named target keeps every separate coherent
      change (`multi_region=True`).
    - For add and replace, connected new paint corroborates ambiguous instances and provides a
      fallback when the finder has no outline. Unclear changes stay in the draft for review.

    `settled`: what goes and what stays were already told apart (`resolve_stay_go_overlap`).
    Returns `(out_rgba_pil, edit_mask_L_pil, report_dict)`.
    """
    import numpy as np
    from PIL import Image
    import draft_join
    import flat_pixel

    src_im = source_rgba.convert("RGBA")
    edt_im = edited_rgba.convert("RGBA")
    w, h = src_im.size
    if edt_im.size != (w, h):
        is_pix = draft_join._detect_pixel_art(np.asarray(src_im)[..., :3], pixel_art=pixel_art)
        edt_im = edt_im.resize((w, h), Image.Resampling.NEAREST if is_pix else Image.Resampling.LANCZOS)

    src_arr = np.asarray(src_im, dtype=np.uint8)
    src_rgb = src_arr[..., :3]
    visible = src_arr[..., 3] > 0
    if not visible.any():
        zero_m = Image.fromarray(np.zeros((h, w), dtype=np.uint8), "L")
        no_change = "Nothing was joined. The source is entirely transparent. Inspect sheet.png before choosing a visible source."
        _, sheet = _build_edit_sheet(src_rgb, src_rgb, notes=[no_change],
                                     draft_outline_rgb=np.asarray(edt_im)[..., :3])
        return src_im.copy(), zero_m, {
            "schema": "artpipe.whole_edit/2",
            "join": "draft_join",
            "op": op,
            "size": [w, h],
            "changed_share": 0.0,
            "outside_changed": 0,
            "outside_effects_changed": 0,
            "outside_effects_share": 0.0,
            "outside_cut_changed": 0,
            "unasked_changes": [],
            "fits": False,
            "warnings": [no_change],
            **({"needs_answer": no_change, "_sheet_image": sheet, "sheet": "sheet.png"}
               if op in ("add", "replace") else {}),
        }

    def _to_bool(m):
        if m is None:
            return None
        if isinstance(m, Image.Image):
            arr = np.asarray(m.convert("L").resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8) >= 128
        else:
            arr = np.asarray(m, dtype=bool)
            if arr.shape != (h, w):
                arr = np.asarray(
                    Image.fromarray(arr.astype(np.uint8) * 255, "L").resize((w, h), Image.Resampling.NEAREST)
                ) >= 128
        return arr if arr.any() else None

    tmask = _to_bool(target_mask)
    dmask = _to_bool(draft_mask)
    used_difference = False
    find_change = (draft_meta is not None or search_box is not None
                   or (op == "add" and not new_thing_missing))
    if (op in ("add", "replace") and dmask is None and find_change
            and (new_thing_missing or (op == "add" and goes_too is None and not goes_too_boxes))):
        dmask = _new_paint(src_rgb, np.asarray(edt_im)[..., :3], tmask, draft_meta,
                           draft_base_dir, search_box, visible)
        if dmask is not None:
            new_thing_missing = False
            used_difference = True
    keep_source_outline = False
    if (op == "replace" and tmask is not None and dmask is not None and draft_meta
            and draft_meta.get("source") in ("sam3_element", "sam3_box") and follow_connected is None):
        # A draft search may mark a larger enclosing surface. When it mostly
        # contains the old outline and is more than twice its area, keep the
        # old outline as the extent of the edit and leave the excess to review.
        # Excess that the draft painted anew belongs to a larger new thing.
        old_area = int(tmask.sum())
        if (dmask.sum() > 2 * old_area and (dmask & tmask).sum() >= .75 * old_area
                and _changed_share(src_rgb, np.asarray(edt_im)[..., :3], dmask & ~tmask, visible) < .5):
            dmask = dmask & tmask
            keep_source_outline = True
    if tmask is not None and dmask is not None:
        exclude_mask = tmask | dmask
    elif tmask is not None:
        exclude_mask = tmask
    elif dmask is not None:
        exclude_mask = dmask
    else:
        exclude_mask = None

    prot_im = None
    if protect is not None:
        prot_im = protect.convert("L") if isinstance(protect, Image.Image) else Image.fromarray(
            np.asarray(protect, dtype=np.uint8), "L"
        )
        if prot_im.size != (w, h):
            raise ValueError("protect must match the input's size")

    from layer_fill_shared import _as_mask_alpha, resolve_stay_go_overlap

    go_bool = _to_bool(goes_too)
    nb_alpha_in = _as_mask_alpha(neighbours, (h, w)) if neighbours is not None else None
    ov_join_note = None
    if not settled:
        go_bool, nb_alpha_in, _, _, ov_join_note = resolve_stay_go_overlap(
            go_bool, nb_alpha_in, protect=np.asarray(prot_im) >= 128 if prot_im is not None else None,
        )
    if nb_alpha_in is not None:
        neighbours = nb_alpha_in
    if go_bool is not None:
        goes_too = go_bool
    has_go_boxes = bool(goes_too_boxes)
    if new_thing_missing or (op == "add" and exclude_mask is None and go_bool is None and not has_go_boxes):
        zero_m = Image.fromarray(np.zeros((h, w), dtype=np.uint8), "L")
        lbl_str = new_thing_label or target_label or "new thing"
        edt_rgb_raw = np.asarray(edt_im.convert("RGB"), dtype=np.uint8)
        cands = list((draft_meta or {}).get("box_candidates") or ())
        if cands and ((draft_meta or {}).get("multiple_instances") or (draft_meta or {}).get("multiple_in_box") or (draft_meta or {}).get("source") == "ambiguous"):
            listed = ", ".join(f"#{c.get('number', i)} {c.get('box')}" for i, c in enumerate(cands, 1))
            msg = (
                f"Nothing was joined. Found {len(cands)} instances of '{lbl_str}' in raw_edit.png ({listed}). "
                "Inspect sheet.png and rejoin with draft_choice (e.g. 1, [1, 2], or 'all') or draft_mask."
            )
            cand_vis = _draw_draft_candidates(edt_rgb_raw, cands, base_dir=draft_base_dir)
            cap = f"Found {len(cands)} instances ({listed}); rejoin with draft_choice or draft_mask"
        else:
            msg = (
                f"Nothing was joined. No clear instance of '{lbl_str}' was found in raw_edit.png. "
                "Inspect sheet.png and rejoin with draft_mask, box, or points."
            )
            cand_vis = edt_rgb_raw
            cap = f"Nothing found for '{lbl_str}' on raw draft; rejoin with draft_mask, box, or points"
        _, unjoined_sheet = _build_edit_sheet(
            src_rgb,
            src_rgb,
            first_label="Not joined (source kept)",
            notes=[msg],
            draft_outline_rgb=cand_vis,
            draft_outline_caption=cap,
        )
        rep_unjoined = {
            "schema": "artpipe.whole_edit/2",
            "join": "draft_join",
            "op": op,
            "needs_answer": msg,
            "size": [w, h],
            "new_thing_found": False,
            "multiple_instances": bool(cands),
            "raw_draft": "raw_edit.png",
            "sheet": "sheet.png",
            "changed_share": 0.0,
            "object_pixels": 0,
            "effects_pixels": 0,
            "outside_changed": 0,
            "outside_effects_changed": 0,
            "outside_effects_share": 0.0,
            "outside_cut_changed": 0,
            "unasked_changes": [],
            "left_out": [],
            "left_out_pixels": 0,
            "spatial_hints": list(spatial_hints or ()),
            "pixel_art_requested": pixel_art,
            "fits": False,
            "warnings": [msg],
        }
        if unjoined_sheet is not None:
            rep_unjoined["_sheet_image"] = unjoined_sheet
        return src_im.copy(), zero_m, rep_unjoined

    allow_inv = (op != "remove")
    multi_reg = op == "edit" and exclude_mask is None
    brought = np.zeros((h, w), bool)
    if multi_reg:
        # With nothing named, goes_too brings in what an earlier join left out, beside all that is found.
        if go_bool is not None:
            brought |= go_bool
        for row in goes_too_boxes or ():
            left, top, right, bottom = (max(0, round(edge)) for edge in row["box"])
            brought[top:bottom, left:right] = True
        goes_too = go_bool = goes_too_boxes = None
        has_go_boxes = False
    primary_connected = ((op in ("remove", "replace", "add") and not keep_source_outline)
                         if follow_connected is None else bool(follow_connected))
    joined_im, matched_im, sw_im, facts = draft_join.join(
        src_im,
        edt_im,
        exclude=exclude_mask,
        old_target=tmask,
        protect=prot_im,
        neighbours=neighbours,
        goes_too=goes_too,
        goes_too_boxes=goes_too_boxes,
        follow_connected=primary_connected,
        allow_inventions=allow_inv,
        multi_region=multi_reg,
        pixel_art=pixel_art,
        seam=seam,
        return_removed_mask=(op == "remove"),
        local_edit=op in ("add", "replace"),
    )

    out_arr = np.asarray(joined_im.convert("RGBA"), dtype=np.uint8).copy()
    sw_u8 = np.asarray(sw_im.convert("L"), dtype=np.uint8)
    mask_u8 = (255 - sw_u8).astype(np.uint8)
    if not visible.all():
        out_arr[..., 3] = src_arr[..., 3]
        out_arr[~visible, :3] = src_rgb[~visible]
        mask_u8[~visible] = 0

    tight_im = None
    tight_facts = None
    connected_im = None
    connected_facts = None
    connected_overlay = None
    sheet_im = None
    extra_mask = None

    primary_removed = facts.pop("_removed_mask", None)
    if primary_removed is not None and not visible.all():
        primary_removed = np.where(visible, primary_removed, 0).astype(np.uint8)
    tight_removed = None
    connected_removed = None

    if primary_connected and emit_tight and (exclude_mask is not None or go_bool is not None or has_go_boxes) and (
        facts.get("wide_change_taken")
        or facts.get("far_change_taken")
        or int(facts.get("changed_outside_authorized_pixels", 0)) >= max(16, int(0.004 * h * w))
    ):
        t_out, _, _, t_facts = draft_join.join(
            src_im,
            edt_im,
            exclude=exclude_mask,
            old_target=tmask,
            protect=prot_im,
            neighbours=neighbours,
            goes_too=goes_too,
            goes_too_boxes=goes_too_boxes,
            follow_connected=False,
            allow_inventions=allow_inv,
            pixel_art=pixel_art,
            seam=seam,
            return_removed_mask=(op == "remove"),
            local_edit=op in ("add", "replace"),
        )
        t_rem = t_facts.pop("_removed_mask", None)
        t_arr = np.array(t_out.convert("RGBA"), dtype=np.uint8)
        if not visible.all():
            t_arr[..., 3] = src_arr[..., 3]
            t_arr[~visible, :3] = src_rgb[~visible]
            t_out = Image.fromarray(t_arr, "RGBA")
            if t_rem is not None:
                t_rem = np.where(visible, t_rem, 0).astype(np.uint8)
        extra_mask = (
            np.max(np.abs(out_arr[..., :3].astype(np.int16) - t_arr[..., :3].astype(np.int16)), axis=-1) > 12
        ) & np.any(out_arr[..., :3] != src_rgb, axis=-1)
        if int(extra_mask.sum()) >= max(16, int(0.004 * h * w)) or facts.get("wide_change_taken"):
            tight_im = t_out
            tight_facts = t_facts
            tight_removed = t_rem

    if (not primary_connected) and not keep_source_outline and (not multi_reg) and allow_inv and emit_connected and (exclude_mask is not None or go_bool is not None or has_go_boxes):
        c_out, _, c_sw, c_facts = draft_join.join(
            src_im,
            edt_im,
            exclude=exclude_mask,
            old_target=tmask,
            protect=prot_im,
            neighbours=neighbours,
            goes_too=goes_too,
            goes_too_boxes=goes_too_boxes,
            follow_connected=True,
            allow_inventions=allow_inv,
            pixel_art=pixel_art,
            seam=seam,
            return_removed_mask=(op == "remove"),
            local_edit=op in ("add", "replace"),
        )
        c_rem = c_facts.pop("_removed_mask", None)
        c_arr = np.array(c_out.convert("RGBA"), dtype=np.uint8)
        if not visible.all():
            c_arr[..., 3] = src_arr[..., 3]
            c_arr[~visible, :3] = src_rgb[~visible]
            c_out = Image.fromarray(c_arr, "RGBA")
            if c_rem is not None:
                c_rem = np.where(visible, c_rem, 0).astype(np.uint8)
        extra_mask = (
            np.max(np.abs(c_arr[..., :3].astype(np.int16) - out_arr[..., :3].astype(np.int16)), axis=-1) > 10
        ) & np.any(c_arr[..., :3] != src_rgb, axis=-1)
        if int(extra_mask.sum()) >= max(16, int(0.003 * h * w)):
            connected_im = c_out
            connected_facts = c_facts
            connected_removed = c_rem

    left_rows, left_masks, unnamed_facts = [], [], {}
    if multi_reg:
        import edit_unnamed

        stays = np.asarray(prot_im) >= 128 if prot_im is not None else np.zeros((h, w), bool)
        if nb_alpha_in is not None:
            stays = stays | (nb_alpha_in >= .5)
        out_rgb = out_arr[..., :3].copy()
        left_rows, left_masks, unnamed_facts = edit_unnamed.settle(
            src_rgb, np.asarray(edt_im)[..., :3], np.asarray(matched_im.convert("RGB")), out_rgb, mask_u8, visible=visible, stays=stays,
            take=brought, pixel=draft_join._detect_pixel_art(src_rgb, pixel_art=pixel_art),
        )
        out_arr[..., :3] = out_rgb

    outside_cut_changed = int(facts.get("outside_cut_changed", 0))
    outside_effects_changed = int(facts.get("outside_effects_changed", facts.get("outside_changed", outside_cut_changed)))
    outside_changed = int(facts.get("outside_changed", outside_effects_changed))
    changed_px = np.any(out_arr[..., :3] != src_rgb, axis=-1)
    changed_share = round(float(changed_px.mean()), 4)
    outside_effects_share = round(outside_effects_changed / float(max(1, h * w)), 4)
    unasked_changes = left_rows if multi_reg else list(facts.get("unasked_changes") or [])
    if op in ("add", "replace"):
        unasked_changes = [{**row, "number": i, "mark": f"P{i}"}
                           for i, row in enumerate(unasked_changes, 1)]

    new_thing_note = None
    draft_outline_rgb = None
    if dmask is not None:
        edt_rgb_raw = np.asarray(edt_im.convert("RGB"), dtype=np.uint8)
        draft_outline_rgb = _draw_draft_outline(edt_rgb_raw, dmask)
        nt_name = str(new_thing_label or target_label or "new thing").strip() or "new thing"
        nt_pct = round(100.0 * float(dmask.mean()), 1)
        new_thing_note = (
            f"taken as the new thing: {nt_name}, {nt_pct:.1f} % of the picture; "
            "if this is not it, rejoin with draft_mask, box or points"
        )
    if op in ("add", "replace"):
        candidates = (draft_meta or {}).get("box_candidates") or ()
        selected = (draft_meta or {}).get("selected_by_change")
        left = [row for row in candidates if selected is not None and row["number"] not in selected]
        if left or unasked_changes:
            draft_outline_rgb = _draw_draft_candidates(
                draft_outline_rgb if draft_outline_rgb is not None else np.asarray(edt_im)[..., :3],
                [*left, *unasked_changes], base_dir=draft_base_dir,
            )

    taken_changes = None
    taken_change_masks = None
    taken_changes_note = None
    if multi_reg:
        taken_changes, taken_change_masks = _extract_taken_changes(mask_u8, changed_px, h, w)
        n_taken = len(taken_changes)
        noun = "separate change" if n_taken == 1 else "separate changes"
        for number, row in enumerate(left_rows, n_taken + 1):
            row.update(number=number, place=_place_name(row["box"], w, h))
        taken_changes_note = f"taken: {n_taken} {noun}; name in stays what you did not ask for"

    style_info = flat_pixel.analyze_style(src_rgb)
    style_check = flat_pixel.check_flat_pixel_match(
        src_rgb, out_arr[..., :3], mask_u8 == 0, mask_u8 > 0, style_info, mode="edit"
    )
    old_check = None
    if tmask is not None and op in ("remove", "replace"):
        old_check = check_old_thing_gone(src_rgb, out_arr[..., :3], tmask & visible, target_label=target_label, op=op)

    old_goes_check = None
    source_go = go_bool if source_goes_too is None else _to_bool(source_goes_too)
    if source_go is not None and op in ("remove", "replace"):
        edt_rgb = np.asarray(edt_im.convert("RGB"), dtype=np.uint8)
        old_goes_check = check_old_effect_gone(src_rgb, edt_rgb, source_go, visible)

    warnings = []
    if ov_join_note:
        warnings.append(ov_join_note)
    if op == "remove":
        warnings.append(REMOVE_EFFECTS_WARNING)
    if new_thing_note:
        warnings.append(new_thing_note)
    if keep_source_outline:
        warnings.append("The draft outline covered a much larger surface. The source outline limits this replacement. "
                        "Inspect the numbered places on sheet.png before including more.")
    if taken_changes_note:
        warnings.append(taken_changes_note)
    if share := unnamed_facts.get("draft_taken_share"):
        warnings.append(f"No clear separate change stands out, so the draft was taken wherever it differs ({share:.0%} of the picture); compare with the source.")
    if unnamed_facts.get("whole_draft_taken"):
        warnings.append("Most of the picture changed, so the whole draft was taken; name in stays what has to be the source.")

    no_change = None
    if op in ("add", "replace") and not changed_px.any():
        no_change = ("Nothing was joined. Inspect sheet.png and rejoin with draft_mask, box, or points "
                     "if the draft shows what you asked for. Otherwise try another seed.")
        warnings.insert(0, no_change)
    if changed_share == 0.0 and op not in ("add", "replace"):
        warnings.append(
            "No clear change was found above the model's background drift; the original picture was kept. "
            "Reword the prompt more plainly or try another seed."
        )
    if left_rows:
        warnings.append(_left_out_warning(left_rows))
    if left_rest := unnamed_facts.get("drift_left_out"):
        warnings.append(f"Elsewhere the draft differs at {left_rest['places']} small places ({left_rest['share']:.1%} of the picture, up to "
                        f"{left_rest['levels']:.0f} levels), no more than a redraw drifts; the source stays there. See raw_edit.png.")
    if moved := unnamed_facts.get("shift_taken_out"):
        warnings.append(f"The whole draft moved by {moved} levels of red, green and blue; that was taken out as drift. If it is the wish, take raw_edit.png.")
    for uc in unasked_changes[:0 if multi_reg else 5]:
        who = uc.get("mark")
        warnings.append(
            f"Left-out change {who + ' ' if who else ''}in draft at {uc['place']} {uc['box']} ({uc['share']:.1%} of picture); "
            + (f'pass goes_too: ["{who}"] on rejoin if it belongs with the edit.' if who
               else "pass goes_too on rejoin if it belongs with the edit.")
        )
    if facts.get("wide_change_taken"):
        warnings.append(
            f"wide: true (changed {facts.get('wide_change_share', changed_share):.0%} of picture) — "
            "start from tight_join.png and name in goes_too what hangs with the new thing; "
            "take the wide answer only when every part of it was looked at."
        )
    if not facts.get("line_border_fits", True):
        warnings.append("Lines at the join border did not meet cleanly (line_border_broken); inspect at 200%.")
    if facts.get("ring_nothing_in_common"):
        warnings.append("The ring around the edit shared too little with the source for local bending.")
    if old_check and old_check.get("warning"):
        warnings.append(old_check["warning"])
    if old_goes_check and old_goes_check.get("warning"):
        warnings.append(old_goes_check["warning"])
    for sw in style_check.get("warnings") or []:
        if sw not in warnings:
            warnings.append(sw)

    sheet_notes = [w_s for w_s in warnings if "wide: true" in w_s or "Left-out change" in w_s or "line_border" in w_s]
    if no_change:
        sheet_notes.insert(0, no_change)
    if tight_im is not None and tight_facts is not None and extra_mask is not None:
        t_rgb = np.asarray(tight_im.convert("RGB"), dtype=np.uint8)
        t_chg_pct = 100.0 * float(np.any(t_rgb != src_rgb, axis=-1).mean())
        connected_overlay, sheet_im = _build_edit_sheet(
            src_rgb,
            out_arr[..., :3],
            t_rgb,
            extra_mask,
            first_label=f"Connected: {changed_share * 100:.1f}%" + (" [wide: true]" if facts.get("wide_change_taken") else ""),
            alt_label=f"Tight: {t_chg_pct:.1f}%",
            notes=sheet_notes,
            draft_outline_rgb=draft_outline_rgb,
            draft_outline_caption=new_thing_note,
        )
    elif connected_im is not None and connected_facts is not None and extra_mask is not None:
        c_rgb = np.asarray(connected_im.convert("RGB"), dtype=np.uint8)
        c_chg_pct = 100.0 * float(np.any(c_rgb != src_rgb, axis=-1).mean())
        connected_overlay, sheet_im = _build_edit_sheet(
            src_rgb,
            c_rgb,
            out_arr[..., :3],
            extra_mask,
            first_label=f"Connected: {c_chg_pct:.1f}%",
            alt_label=f"Tight: {changed_share * 100:.1f}%",
            notes=sheet_notes,
            draft_outline_rgb=draft_outline_rgb,
            draft_outline_caption=new_thing_note,
        )
    elif draft_outline_rgb is not None:
        _, sheet_im = _build_edit_sheet(
            src_rgb,
            out_arr[..., :3],
            first_label=f"Joined: {changed_share * 100:.1f}%",
            notes=sheet_notes,
            draft_outline_rgb=draft_outline_rgb,
            draft_outline_caption=new_thing_note,
        )
    else:
        edt_rgb_raw = np.asarray(edt_im.convert("RGB"), dtype=np.uint8)
        _, sheet_im = _build_edit_sheet(
            src_rgb,
            out_arr[..., :3],
            first_label=f"Joined: {changed_share * 100:.1f}%",
            notes=sheet_notes,
            draft_outline_rgb=edt_rgb_raw,
            draft_outline_caption=taken_changes_note or f"Joined {changed_share * 100:.1f}% of picture from raw_edit.png",
        )

    seam_facts = facts.get("seam")
    seam_band_im = None
    if seam_facts and seam_facts.get("seam_mode") != "off" and exclude_mask is not None and exclude_mask.any():
        import seam_cut

        edt_rgb_for_seam = np.asarray(edt_im.convert("RGB"), dtype=np.uint8)
        before_fixed = np.where(exclude_mask[..., None], edt_rgb_for_seam, src_rgb)
        rim_vis = (mask_u8 >= 128) & (~exclude_mask)
        seam_band_im = seam_cut.render_band_sheet(
            src_rgb,
            before_fixed,
            out_arr[..., :3],
            exclude_mask,
            rim_vis,
            rim_vis,
            box=seam_facts.get("preview_box"),
            title=f"Seam band before / after (200%) — width={seam_facts.get('band_width_px', 0)}px",
        )
        if sheet_im is not None:
            # Append the 200% before/after band strip directly onto sheet.png so callers see it by default
            sw_max = max(sheet_im.width, seam_band_im.width)
            comb = Image.new("RGB", (sw_max, sheet_im.height + seam_band_im.height + 6), (22, 22, 24))
            comb.paste(sheet_im, (0, 0))
            comb.paste(seam_band_im, (0, sheet_im.height + 6))
            sheet_im = comb

    report = {
        "schema": "artpipe.whole_edit/2",
        "join": "draft_join",
        "op": op,
        **({"needs_answer": no_change} if no_change and op in ("add", "replace") else {}),
        **({"draft_outline_from": "source-to-draft change"} if used_difference else {}),
        **({"_draft_mask": dmask} if return_draft_mask and used_difference and dmask is not None else {}),
        "size": [w, h],
        **({"seam": seam_facts} if seam_facts else {}),
        "changed_share": changed_share,
        "object_pixels": int(facts.get("object_pixels", 0)),
        "effects_pixels": int(facts.get("effects_pixels", 0)),
        "outside_changed": outside_changed,
        "outside_effects_changed": outside_effects_changed,
        "outside_effects_share": outside_effects_share,
        "outside_cut_changed": outside_cut_changed,
        "unasked_changes": unasked_changes,
        **({"places": unasked_changes} if op in ("add", "replace") and unasked_changes else {}),
        **({"new_thing_note": new_thing_note} if new_thing_note else {}),
        **({"taken_changes": taken_changes, "taken_changes_note": taken_changes_note} if taken_changes is not None else {}),
        **({"sheet": "sheet.png"} if sheet_im is not None else {}),
        **unnamed_facts,
        "left_out": facts.get("left_out", []),
        "left_out_pixels": int(facts.get("left_out_pixels", 0)),
        "spatial_hints": list(spatial_hints or ()),
        "pixel_art_requested": pixel_art,
        "fits": bool(facts.get("fits", True)),
        "wide_change_taken": bool(facts.get("wide_change_taken", False)),
        "wide_change_share": float(facts.get("wide_change_share", 0.0)),
        "far_change_taken": bool(facts.get("far_change_taken", False)),
        "far_change_pixels": int(facts.get("far_change_pixels", 0)),
        "neighbours_pixels": int(facts.get("neighbours_pixels", 0)),
        "neighbour_weight_used": facts.get("neighbour_weight_used"),
        "goes_too_pixels": int(facts.get("goes_too_pixels", 0)),
        "pixel_art_protected": bool(facts.get("pixel_art_protected", False)),
        "border_bend_used": bool(facts.get("border_bend_used", False)),
        "border_bend_edge_before_px": facts.get("border_bend_edge_before_px", "not measured"),
        "border_bend_edge_after_px": facts.get("border_bend_edge_after_px", "not measured"),
        "border_bend_jacobian_min": float(facts.get("border_bend_jacobian_min", 1.0)),
        "line_border_fits": bool(facts.get("line_border_fits", True)),
        "line_border_error_px": facts.get("line_border_error_px", "not measured"),
        "protected_conflicts": facts.get("protected_conflicts", []),
        "style_match": {k: v for k, v in style_check.items() if k != "warnings"},
        **({"old_thing_check": old_check} if old_check else {}),
        **({"old_goes_too_check": old_goes_check} if old_goes_check else {}),
        **({"tight_join": {
            "available": True,
            "fits": bool(tight_facts.get("fits", True)),
            "changed_pixels": int(tight_facts.get("changed_pixels_from_source", 0)),
            "outside_changed": int(tight_facts.get("outside_changed", 0)),
        }} if tight_facts is not None else {}),
        **({"connected_join": {
            "available": True,
            "fits": bool(connected_facts.get("fits", True)),
            "changed_pixels": int(connected_facts.get("changed_pixels_from_source", 0)),
            "extra_pixels": int(extra_mask.sum()),
            "extra_share": round(float(extra_mask.mean()), 4),
            "wide_change_taken": bool(connected_facts.get("wide_change_taken", False)),
        }} if connected_facts is not None else {}),
        "warnings": warnings,
    }
    if primary_removed is not None:
        report["_removed_mask"] = primary_removed
    if tight_im is not None:
        report["_tight_image"] = tight_im
    if tight_removed is not None:
        report["_tight_removed_mask"] = tight_removed
    if connected_im is not None:
        report["_connected_image"] = connected_im
    if connected_removed is not None:
        report["_connected_removed_mask"] = connected_removed
    if connected_overlay is not None:
        report["_connected_extra_overlay"] = connected_overlay
    if sheet_im is not None:
        report["_sheet_image"] = sheet_im
    if taken_change_masks is not None:
        report["_taken_change_masks"] = taken_change_masks
        report["_left_out_masks"] = left_masks
    return Image.fromarray(out_arr, "RGBA"), Image.fromarray(mask_u8, "L"), report


def _rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int):
    import numpy as np

    m = np.zeros((h, w), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m
