"""Whole-picture removal through the shared foreground fill."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path

import removal_drafts
import seam_option

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def wanted(step):
    """Only explicit `operation: remove`, `rejoin`, or `outline_only` asks for this, never prompt words."""
    return bool(
        step.get("kind") == "edit"
        and step.get("keep_unchanged")
        and (step.get("operation") == "remove" or step.get("rejoin") or step.get("outline_only"))
    )


def draws(step):
    """Whether this step has drafts drawn. `rejoin` joins saved ones, unless `redraw` asks for the failed ones too, and
    `outline_only` shows the outline alone."""
    import edit_drafts

    return edit_drafts.draws(step) or (wanted(step) and (not step.get("rejoin") or bool(step.get("redraw")))
                                       and not step.get("outline_only"))


def supported_edit_models():
    """Edit models supported by the shared foreground removal drafts."""
    from layer_fill_shared import SUPPORTED_EDIT_MODELS

    return SUPPORTED_EDIT_MODELS


def edit_model(step):
    """The first model of this step's drafts, as the fill calls it: the one that is planned is the one that draws."""
    supported = supported_edit_models()
    name = step.get("model") or step.get("engine")
    if named(step):
        first = removal_drafts.asks(step, name)[0]["edit_model"]
        if name and step.get("edit_model") and removal_drafts.canonical(name) != removal_drafts.canonical(step["edit_model"]):
            raise ValueError(f"edit_model is {step['edit_model']} and the step also names {name}. Name the model of the drafts once, in edit_model.")
        return first
    name = name or "klein"
    if name not in supported:
        raise ValueError(f"removing a thing draws with {', '.join(supported)}, not with {name}")
    return name


def named(step):
    """Whether a fresh removal says itself which models draw (`edit_model`, `drafts`)."""
    return draws(step) and removal_drafts.named(step)


def asks(step):
    """What this step asks of its drafts (`removal_drafts.asks`)."""
    return removal_drafts.asks(step, step.get("model") or step.get("engine"))


def models(step):
    """The models this step names for its drafts, or [] where its own model draws."""
    return list(dict.fromkeys(ask["edit_model"] for ask in asks(step))) if named(step) else []


def _retry_removal(candidates):
    """Distinguish a substantially retained subject from a residual outline or fleck."""
    if not candidates:
        return None
    wrong_neighbours = None
    for candidate in candidates:
        target = (candidate.get("findings") or {}).get("thing_gone") or {}
        change = target.get("draft_changed_share")
        # A broad, connected remainder is stronger evidence than an outline or colour match alone.
        if ("leftover_piece" not in (candidate.get("notes") or ())
                or target.get("remaining_share", 0) < 0.50
                or target.get("largest_blob_share", 0) < 0.15
                or (change is not None and change > 0.50)):
            return None
        neighbours = (candidate.get("composite") or {}).get("neighbour_checks") or ()
        wrong_here = {
            re.sub(r" #\d+$", "", row["name"])
            for row in neighbours
            if change is not None and row.get("name")
            and row.get("changed_share", 0) >= max(0.50, 2 * change)
            and row.get("median_diff", 0) >= 28
            and row.get("kept", 1) <= 0.08
        }
        wrong_neighbours = wrong_here if wrong_neighbours is None else wrong_neighbours & wrong_here
    message = "The target is still there in every draft."
    if wrong_neighbours:
        names = ", ".join(sorted(wrong_neighbours))
        message = f"The drafts took the wrong one ({names}). The target is still there."
    return {**_redraft_way(candidates), "message": message}


def _redraft_way(candidates):
    tried = {removal_drafts.canonical(c["engine"]) for c in candidates
             if c.get("way") == "words" and c.get("engine") in supported_edit_models()}
    flux, klein = "flux3-klein", removal_drafts.DEFAULT
    klein_tried = any(engine.startswith("klein") for engine in tried)
    model = klein if flux in tried and not klein_tried else flux
    different_words = flux in tried and klein_tried
    licence = "FLUX Kommunity License, conditional use" if model == flux else "Apache-2.0"
    return {"licence": licence, "different_words": different_words, "fields": {
        "goal": "edit", "operation": "remove", "keep_unchanged": True,
        "edit_model": model, "show_target": "words",
    }}


def _redraft_command(step, dest, way, result, used, label, *, keep=(), removed=None):
    source = step["input"]
    if source.startswith("@") and ":" not in source:
        source = f"@{dest.parent.name}:{source[1:]}"
    candidates = result["candidates"]
    last_seed = max((row.get("seed") or 0 for row in candidates), default=step.get("seed", 17))
    call = {"id": "remove", "kind": "edit",
            **{key: value for key, value in way["fields"].items() if key != "goal"},
            "input": source, "behind": result.get("behind") or step.get("behind") or
            "Continue the surface and objects that were hidden.",
            "seed": (last_seed + 1) % 2**63}
    target = used.get("target") or {}
    if number := target.get("number"):
        call.update(remove_target=f"#{number}", outlines_from=f"@{dest.parent.name}:{dest.name}/removal.json")
        if label:
            call["element"] = label
    else:
        call.update({k: step[k] for k in ("remove_target", "element", "box", "box_mode", "points", "outlines_from") if k in step})
    for field in ("stays", "goes_too"):
        regions = [f"#{item['number']}" for item in used.get(field, ()) if item.get("number")]
        if regions and "outlines_from" in call:
            call[field] = regions
        elif step.get(field):
            call[field] = step[field]
    call.update({k: step[k] for k in ("remove_belongs", "protect", "pixel_art") if k in step})
    words = (result.get("prompts_used") or {}).get("words") or result.get("prompt_used")
    if keep and removed is not None:
        import removal_answers

        words = " ".join(filter(None, (words, removal_answers.keep_words(keep, removal_answers._box(removed)))))
        have = call.get("stays") or []
        have = [have] if isinstance(have, (str, dict)) else list(have)
        more = [f"#{one['number']}" if one.get("number") and "outlines_from" in call else {"name": one["name"], "box": one["box"]} for one in keep[:4]]
        call["stays"] = have + [one for one in more if one not in have]
    if words:
        call["prompt"] = words
    job = f"removal-retry-{dest.parent.name[-8:]}-{dest.name}"
    return f"./art plan {shlex.quote(json.dumps({'steps': [call]}, ensure_ascii=False))} --save {job} && ./art run {job}"


def _licences(candidates):
    """The terms of every model that drew here, where the caller named one that is not the usual."""
    drew = dict.fromkeys(c["engine"] for c in candidates if c.get("engine"))
    try:
        return removal_drafts.licences(drew) if removal_drafts.told(candidates) else {}
    except ValueError:                              # a saved draft of an engine that is no longer offered
        return {}


def _is_box_spec(val) -> bool:
    return (
        isinstance(val, (list, tuple))
        and len(val) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in val)
    )


def _looks_like_path_ref(text: str) -> bool:
    s = str(text or "").strip()
    if not s:
        return False
    if s.startswith(("@", "$", "/", "./", "../")):
        return True
    if "/" in s or "\\" in s:
        return True
    return Path(s).suffix.lower() in _IMAGE_SUFFIXES


def _parse_outline_number(val) -> int | None:
    """Parse a fixed outline number from `1`, `'#1'`, or `{'number': 1}`."""
    if type(val) is int and val >= 1:
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("#") and s[1:].isdigit() and int(s[1:]) >= 1:
            return int(s[1:])
    if isinstance(val, dict) and type(val.get("number")) is int and val["number"] >= 1:
        return int(val["number"])
    return None


def _resolve_at_ref(ref: str) -> Path | None:
    """Resolve `@RUN:STEP[/leaf]` when no step resolver is passed (e.g. during plan/backend classification)."""
    if not isinstance(ref, str) or not ref.startswith("@") or ":" not in ref:
        return None
    from paths import runtime_home

    body = ref[1:]
    run_id, _, rest = body.partition(":")
    if not run_id or not rest:
        return None
    step_id, _, leaf = rest.partition("/")
    base = runtime_home / "output" / "artpipe" / run_id / step_id
    return (base / leaf) if leaf else base


def _load_saved_report(ref, *, resolve=None, source_digest=None) -> tuple[dict | None, Path | None]:
    """Load saved report JSON (`removal.json`, `outlines.json`, or `changes.json`) and check source digest."""
    if not ref:
        return None, None
    try:
        if resolve is not None and isinstance(ref, str):
            p = Path(resolve(ref))
        elif isinstance(ref, str) and ref.startswith("@") and ":" in ref:
            p = _resolve_at_ref(ref) or Path(ref)
        else:
            p = Path(ref)
    except Exception:  # noqa: BLE001
        return None, None
    json_p = None
    if p.is_file() and p.suffix.lower() == ".json":
        json_p = p
    elif p.is_dir():
        for name in ("removal.json", "outlines.json", "changes.json"):
            cand = p / name
            if cand.is_file():
                json_p = cand
                break
    if json_p is None:
        return None, None
    try:
        doc = json.loads(json_p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None, None
    saved_digest = doc.get("source_digest")
    if source_digest is not None and saved_digest is not None and saved_digest != source_digest:
        raise ValueError("Saved outlines or drafts belong to a different source picture.")
    return doc, json_p.parent


def _load_saved_outlines(ref, *, resolve=None, source_digest=None) -> tuple[list[dict], Path | None]:
    """Load saved fixed-numbered outlines from an earlier outline/removal folder or JSON file."""
    doc, base = _load_saved_report(ref, resolve=resolve, source_digest=source_digest)
    if doc is None:
        return [], None
    rows = doc.get("outlines")
    if not isinstance(rows, list):
        rows = doc.get("touching_parts") if isinstance(doc.get("touching_parts"), list) else []
    return [r for r in rows if isinstance(r, dict)], base


def outline_has_name(step) -> bool | None:
    """Whether the saved outline that a numbered `remove_target` means has a name of its own. None for a mask, which has none.

    A step of the same job is taken at its word here: the run looks again before it draws."""
    number = _parse_outline_number(step.get("remove_target"))
    ref = step.get("outlines_from") or step.get("rejoin")
    if number is None or not ref:
        return None
    rows, _ = _load_saved_outlines(ref)
    row = next((row for row in rows if row.get("number") == number), None)
    if row is None:
        return True
    return _own_name(row.get("name")) and not row.get("auto")


def _own_name(name) -> bool:
    """Whether a name was given. "marked thing" stands for none."""
    return _norm_label(name) not in ("", "marked thing")


def carry_outlines(saved_outlines: list[dict], saved_base: Path | None, dest: Path) -> tuple[list[dict], int]:
    """Copy a saved numbered outline table and its masks into `dest/outlines` with unchanged numbers.

    Returns `(carried_rows, next_free_number)`. Shared across remove, replace, add, and every rejoin.
    """
    import shutil

    outlines_dir = dest / "outlines"
    carried: list[dict] = []
    max_num = 0
    for old_outline in saved_outlines or ():
        if not isinstance(old_outline, dict):
            continue
        row = dict(old_outline)
        num = row.get("number")
        if isinstance(num, int) and num > max_num:
            max_num = num
        if row.get("mask") and saved_base is not None:
            src_m = Path(row["mask"])
            if not src_m.is_absolute():
                src_m = saved_base / src_m
            if src_m.is_file():
                outlines_dir.mkdir(parents=True, exist_ok=True)
                fname = f"outline_{num:02d}.png" if isinstance(num, int) else src_m.name
                dst_m = outlines_dir / fname
                if src_m.resolve() != dst_m.resolve():
                    shutil.copyfile(src_m, dst_m)
                row["mask"] = dst_m.relative_to(dest).as_posix()
        carried.append(row)
    return carried, max_num + 1


def _active_outline_ref(number: int | None, name: str, *, kind: str = "mask", box=None) -> dict:
    ref: dict = {"name": str(name or (f"outline_{number}" if number is not None else "marked thing")), "kind": kind}
    if number is not None:
        ref["number"] = int(number)
    if kind == "box" and box is not None:
        ref["box"] = [int(v) for v in box]
    return ref


def _append_unique_ref(items: list[dict], entry: dict) -> None:
    key = (entry.get("number"), entry.get("name"), entry.get("kind"), tuple(entry.get("box") or ()))
    for existing in items:
        ex_key = (existing.get("number"), existing.get("name"), existing.get("kind"), tuple(existing.get("box") or ()))
        if ex_key == key:
            return
    items.append(entry)


def _saved_outline_names(rows: list[dict]) -> set[str]:
    counts: dict[str, int] = {}
    for row in rows:
        nm = _norm_label(row.get("name"))
        if nm and (row.get("mask") or row.get("kind") == "box"):
            counts[nm] = counts.get(nm, 0) + 1
    return {nm for nm, c in counts.items() if c == 1}


def _lookup_saved_outline(ref_item, saved_outlines: list[dict], base_dir: Path | None) -> dict | None:
    """Resolve a fixed number (`1`, `'#1'`, `{'number': 1}`) or unique saved outline name without running SAM 3."""
    if not saved_outlines or base_dir is None:
        return None
    num = _parse_outline_number(ref_item)
    row = None
    if num is not None:
        row = next((r for r in saved_outlines if r.get("number") == num), None)
        if row is None:
            avail = [r.get("number") for r in saved_outlines if r.get("number") is not None]
            raise ValueError(f"Outline #{num} not found in saved outlines (available: {avail}).")
    else:
        raw_name = ref_item.get("name") or ref_item.get("element") if isinstance(ref_item, dict) else (ref_item if isinstance(ref_item, str) else None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None
        matches = [r for r in saved_outlines if _norm_label(r.get("name")) == _norm_label(raw_name)]
        if not matches:
            return None
        if len(matches) > 1:
            nums = ", ".join(f"#{r.get('number')}" for r in matches)
            raise ValueError(f"Outline name {raw_name!r} matches several saved outlines ({nums}); pick by number.")
        row = matches[0]
    said = str(ref_item.get("say") or "").strip() if isinstance(ref_item, dict) else ""
    found = {"name": said or str(row.get("name") or f"outline_{row.get('number')}"), "number": row.get("number"),
             **({"auto": True} if not said and (row.get("auto") or not row.get("name")) else {})}
    if row.get("kind") == "box" and _is_box_spec(row.get("box")):
        return {**found, "box": row["box"], "box_mode": "box"}
    if not row.get("mask"):
        return {**found, "not_found": True,
                "note": row.get("note") or f"Saved outline #{row.get('number')} has no mask; locks nothing."}
    mp = Path(row["mask"])
    if not mp.is_absolute():
        mp = base_dir / mp
    if not mp.is_file():
        raise FileNotFoundError(f"Saved outline mask not found: {mp}")
    return {**found, "mask": str(mp)}


def _region_needs_finder(spec, *, saved_names: set[str] = frozenset(), has_saved_ref: bool = False) -> bool:
    """Return True if any entry in `stays`, `neighbours`, or `goes_too` needs SAM 3 (name, element, or box hint)."""
    if spec is None:
        return False
    if _is_box_spec(spec):
        return True
    items = list(spec) if isinstance(spec, (list, tuple)) else [spec]
    for item in items:
        if item is None:
            continue
        if _parse_outline_number(item) is not None:
            continue
        if _is_box_spec(item):
            return True
        if isinstance(item, dict):
            if item.get("mask") is not None or item.get("box_mode") == "box":
                continue
            el = str(item.get("element") or "").strip()
            if el and has_saved_ref and _norm_label(el) in saved_names:
                continue
            if el or item.get("box") is not None:
                return True
        elif isinstance(item, str):
            s = item.strip()
            if not s or _looks_like_path_ref(s):
                continue
            if has_saved_ref and _norm_label(s) in saved_names:
                continue
            return True
    return False


def _norm_label(text) -> str:
    return " ".join(str(text or "").casefold().replace("_", " ").split())


def _rejoin_has_saved_target(step, saved_doc, saved_base) -> bool:
    if not (step.get("rejoin") and saved_base is not None and (saved_base / "target_mask.png").is_file()):
        return False
    el = step.get("element")
    if not isinstance(el, str) or not el.strip():
        return True
    want = _norm_label(el)
    saved_lbls = {
        _norm_label((saved_doc or {}).get("label")),
        _norm_label(((saved_doc or {}).get("target") or {}).get("label")),
    }
    return want in saved_lbls


def _saved_draft_choice(step, draft):
    choice = step.get("draft_choice")
    if choice is None and not step.get("box") and (draft.get("box_candidates") or draft.get("candidates")):
        return step.get("box_choice")
    return choice


def _rejoin_has_saved_draft(step, saved_doc, saved_base) -> bool:
    if not step.get("rejoin"):
        return False
    if step.get("draft_mask"):
        return True
    dt = (saved_doc or {}).get("draft_target") or {}
    if _saved_draft_choice(step, dt) is not None and (dt.get("box_candidates") or dt.get("candidates")):
        return True
    if (saved_base is not None and (saved_base / "draft_mask.png").is_file()
            and (dt.get("found") is True or (saved_doc or {}).get("draft_outline_from") == "source-to-draft change")
            and not step.get("box") and not step.get("points") and not step.get("box_choice")):
        nel = step.get("new_element")
        if not isinstance(nel, str) or not nel.strip():
            return True
        if _norm_label(nel) == _norm_label(dt.get("label")):
            return True
    return False


def _place_answers(step, doc=None, base=None):
    """(step without them, {"P1": "goes", "#5": "stays"}, {"P1": outline}): what `stays` and `goes_too` say about numbered places.

    P, B, S and D stand on the sheet of `doc`, the run in `rejoin`; `#5` counts where it is a piece that two outlines share. What stays at
    a P is what a finder sees in its box too, so that box goes into `also_stays` once. Without `doc` nothing is looked up."""
    said, outlines, out, ref = {}, {}, dict(step), step.get("rejoin") or step.get("outlines_from")
    places = {row.get("mark"): row for row in (doc or {}).get("places") or ()}
    pieces = {row.get("number"): row for row in (doc or {}).get("outlines") or () if isinstance(row, dict) and row.get("role") == "overlap" and row.get("mask")}

    def mark(value):
        if step.get("rejoin") and isinstance(value, str) and re.fullmatch(r"\s*[PpBbSsDd]\d+\s*", value):
            return value.strip().upper()
        number = _parse_outline_number(value)
        return f"#{number}" if number in pieces and step.get("operation") == "remove" else None

    def listed(value):
        return [value] if isinstance(value, (str, int, dict)) or _is_box_spec(value) else list(value or ())

    regions = {key: listed(step[key]) for key in ("stays", "neighbours", "goes_too") if step.get(key) is not None}
    def plain(value):
        if number := _parse_outline_number(value):
            return f"#{number}"
        return str(mark(value) or (value.get("box") if isinstance(value, dict) and value.get("box") else value)).strip().casefold()

    stay, go = ({plain(value): mark(value) or value for key in keys for value in regions.get(key, ())} for keys in (("stays", "neighbours"), ("goes_too",)))
    if both := [str(stay[key]) for key in stay if key in go]:
        raise ValueError(f"{', '.join(both)} stand in `stays` and in `goes_too`; write each in one of them.")
    if not step.get("rejoin") and (loose := [value.strip() for items in (*regions.values(), listed(step.get("also_stays"))) for value in items
                                             if isinstance(value, str) and re.fullmatch(r"\s*[PBSD#]\d+\s*", value, re.I) and (value.strip()[0] != "#" or not ref)]):
        raise ValueError(f"{', '.join(loose)} {'is a number' if len(loose) == 1 else 'are numbers'} of a removal sheet; write the run of that sheet in `rejoin`, or name the thing in words.")
    for key, items in regions.items():
        marks = {m: "goes" if key == "goes_too" else "stays" for m in map(mark, items) if m}
        if not marks:
            continue
        said.update(marks)
        out[key] = [value for value in items if not mark(value)]
        if not out[key]:                                # nothing else was said, so what was said before stands
            del out[key]
    known = [*places, *(row.get("id") for row in (doc or {}).get("shade") or ())]          # an older sheet has its shade in a table of its own
    if doc is not None and (missing := [name for name in said if name[0] != "#" and name not in known]):
        raise ValueError(f"The sheet of the run in `rejoin` has no {missing[0]}; it has {', '.join(known) or 'no numbered places'}.")
    for name, way in said.items() if doc is not None else ():
        if doc.get("op") in ("add", "replace") and name in places:
            if way == "goes":
                out["goes_too"] = [*out.get("goes_too", ()), {"box": places[name]["box"], "box_mode": "box"}]
            continue
        if name[0] == "#":
            path = Path(pieces[int(name[1:])]["mask"])
            outlines[name] = str(path if path.is_absolute() else Path(base or ".") / path)
        elif name[0] == "P" and way == "stays" and name in places and not places[name].get("alike") and not (Path(base or ".") / "fill" / f"place_{name}_stays.png").is_file():
            out["also_stays"] = [*out.get("also_stays", ()), {"box": places[name]["box"], "place": name}]
    return out, said, outlines


_PICK_ANSWERS = (
    "stays", "neighbours", "goes_too", "protect", "box", "points", "negative_points",
    "box_mode", "box_choice", "draft_choice", "draft_mask", "element", "new_element",
    "seam", "pixel_art", "spatial_hints",
)


def _rejoin_pick(step, doc, base):
    """Resolve a picked multi-draft add/replace candidate to `(candidate, picked_report_path)`."""
    if not (step.get("rejoin") and (doc or {}).get("op") in ("add", "replace") and doc.get("candidates")):
        return None, None
    import edit_drafts

    candidate = removal_drafts.pick_row(doc["candidates"], step.get("pick", doc["proposal"]), doc.get("failed_drafts"))
    if "pick" not in step:
        return candidate, None
    return candidate, edit_drafts.saved_folder(base, candidate) / "changes.json"


def needs_finder(step, *, resolve=None) -> bool:
    """Return True when a removal/rejoin/outline_only/edit step requires SAM 3 on a card."""
    rejoin_doc, rejoin_base = _load_saved_report(step.get("rejoin") or step.get("outlines_from"), resolve=resolve)
    _, picked_report = _rejoin_pick(step, rejoin_doc, rejoin_base)
    if picked_report is not None:
        if not any(key in step for key in _PICK_ANSWERS):
            return False
        rejoin_arg = step["rejoin"]
        base_resolve = resolve or (lambda value: value)
        resolve = lambda value: picked_report if value == rejoin_arg else base_resolve(value)
        rejoin_doc, rejoin_base = _load_saved_report(rejoin_arg, resolve=resolve)
    step, _, _ = _place_answers(step, rejoin_doc, rejoin_base)
    saved_ref = step.get("outlines_from") or step.get("rejoin")
    saved_doc, saved_base = _load_saved_report(saved_ref, resolve=resolve) if saved_ref else (None, None)
    saved_rows = [r for r in ((saved_doc or {}).get("outlines") or ()) if isinstance(r, dict)]
    if not saved_rows and isinstance((saved_doc or {}).get("touching_parts"), list):
        saved_rows = [r for r in saved_doc["touching_parts"] if isinstance(r, dict)]
    saved_names = _saved_outline_names(saved_rows)
    has_saved = bool(saved_ref)

    box_is_rect = (
        step.get("box") is not None
        and str(step.get("box_mode") or "outline").strip().lower() == "rectangle"
    )
    draft_hint = _draft_rejoin_hint(step, saved_doc, saved_base)
    if draft_hint and not box_is_rect:
        return True
    if draft_hint:
        step = _source_outline_step(step)
    if not box_is_rect and not step.get("remove_target"):
        el = step.get("element")
        if _parse_outline_number(el) is not None:
            pass
        elif isinstance(el, str) and el.strip():
            norm_el = _norm_label(el)
            if not (has_saved and norm_el in saved_names) and not _rejoin_has_saved_target(step, saved_doc, saved_base):
                return True
        elif step.get("box") is not None:
            return True
    if not (draft_hint and box_is_rect) and not _rejoin_has_saved_draft(step, saved_doc, saved_base):
        if isinstance(step.get("new_element"), str) and step["new_element"].strip() and not step.get("outline_only"):
            return True
    for rkey in ("stays", "neighbours", "also_stays", "goes_too"):
        if _region_needs_finder(step.get(rkey), saved_names=saved_names, has_saved_ref=has_saved):
            return True
    searched = {_norm_label(row.get("name")) for row in saved_rows}
    return _region_needs_finder(step.get("remove_belongs"), saved_names=searched, has_saved_ref=has_saved)


def _draft_rejoin_hint(step, saved_doc, saved_base):
    return bool(step.get("rejoin") and saved_base is not None and (saved_base / "raw_edit.png").is_file()
                and (step.get("operation") or (saved_doc or {}).get("op")) in ("add", "replace")
                and (step.get("box") is not None or step.get("points")))


def _source_outline_step(step):
    """A placement answer on a saved add/replace draft marks the draft."""
    return {key: val for key, val in step.items()
            if key not in {"box", "points", "negative_points", "box_mode", "box_choice", "new_element"}}


def _given_wins(step, goes_spec, goes, stays_spec, stays, notes, before=()):
    """`goes_spec`, its rows, `stays_spec` and its rows without the outline that a word or a box found where the other list has the same
    thing by its number: the number was read off a picture, the find was not. `before`: rows that went by an earlier answer; what a finder sees at a
    place that stays does not bring them back."""
    import layer_fill_shared

    def numbers(*keys):
        given = [value for key in keys for value in ([step[key]] if isinstance(step.get(key), (str, int, dict)) else step.get(key) or ())]
        return {number for value in given if (number := _parse_outline_number(value)) is not None}

    sides = {"stays": (stays_spec, stays, numbers("stays", "neighbours")), "goes_too": (goes_spec, goes, numbers("goes_too"))}
    gone = {"stays": [], "goes_too": []}
    for stay in stays:
        for go in (*goes, *(before if isinstance(stay["spec"], dict) and stay["spec"].get("place") else ())):
            if stay["mask"] is None or go["mask"] is None or not layer_fill_shared._is_same(("stay", stay["mask"]), ("go", go["mask"])):
                continue
            by_hand = [stay.get("saved_number") in sides["stays"][2], go.get("saved_number") in sides["goes_too"][2] or any(go is row for row in before)]
            if by_hand[0] == by_hand[1]:
                said = [f"{row['name']} #{row['saved_number']}" if row.get("saved_number") else f"'{row['name']}'" for row in (stay, go)]
                number = stay.get("saved_number") or go.get("saved_number")
                name = f"#{number}" if number else stay["name"]
                raise ValueError(f"Contradictory stay and go masks: {said[0]} in `stays` and {said[1]} in `goes_too` are the same thing. "
                                 f"Write \"stays\": [\"{name}\"] if it stays, or \"goes_too\": [\"{name}\"] if it goes, and leave the other out.")
            key, lost, kept = ("goes_too", go, stay) if by_hand[0] else ("stays", stay, go)
            if not any(lost is row for row in gone[key]):
                gone[key].append(lost)
                notes.append(f"'{lost['name']}' in `{key}` found the same thing as #{kept['saved_number']}, which you gave by its number, so #{kept['saved_number']} counts "
                             f"and it {'stays' if by_hand[0] else 'goes'}.")
    out = []
    for key in ("goes_too", "stays"):
        spec, rows, _ = sides[key]
        out += [[one for one in spec or () if not any(one is row["spec"] for row in gone[key])] or None, [row for row in rows if not any(row is one for one in gone[key])]]
    return out


def _merge_stays_neighbours(step) -> list | None:
    items = []
    for key in ("stays", "neighbours", "also_stays"):
        val = step.get(key)
        if val is None:
            continue
        if isinstance(val, (list, tuple)) and not _is_box_spec(val):
            items.extend(val)
        else:
            items.append(val)
    return items if items else None


def _extract_word_instances(part: dict | None, seg_dir: Path, shape: tuple[int, int]) -> list[tuple[list[int], int, object]]:
    """Extract distinct instances from a SAM 3 word part without any English spatial-word filtering.

    Small slivers beside one dominant instance (>= 90% of pixels) collapse to that dominant instance.
    Returns sorted list of `(box, pixels, mask_bool)`.
    """
    import numpy as np
    from PIL import Image

    h, w = shape
    if part is None or not part.get("found") or not part.get("mask"):
        return []
    raw_masks = []
    if part.get("instances"):
        for one in part["instances"]:
            mp = seg_dir / one["mask"]
            if not mp.is_file():
                continue
            with Image.open(mp) as mim:
                if mim.size != (w, h):
                    mim = mim.resize((w, h), Image.Resampling.NEAREST)
                m = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
            if int(m.sum()) >= 16:
                raw_masks.append(m)
    if not raw_masks:
        with Image.open(seg_dir / part["mask"]) as mim:
            if mim.size != (w, h):
                mim = mim.resize((w, h), Image.Resampling.NEAREST)
            m = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
        if int(m.sum()) >= 16:
            raw_masks.append(m)
    entries = []
    for m in raw_masks:
        ys, xs = np.nonzero(m)
        if not ys.size:
            continue
        b = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        entries.append((b[0], b[1], -int(m.sum()), b, int(m.sum()), m))
    if not entries:
        return []
    entries.sort()
    if len(entries) > 1:
        tot = sum(e[4] for e in entries)
        dom = max(range(len(entries)), key=lambda i: entries[i][4])
        if entries[dom][4] >= 0.90 * tot:
            entries = [entries[dom]]
    return [(e[3], e[4], e[5]) for e in entries]


def _say_word(word, goes, hits) -> list[str]:
    """What the caller has to know of a word with several outlines, or with none that goes."""
    if not hits or goes is not None and len(hits) == 1:
        return []
    numbers = lambda rows: ", ".join(f"#{row['number']}" for row in rows)  # noqa: E731
    if goes is not None:
        return [f"'{word}': #{goes['number']} goes, for it touches the removed thing. Also found and left: "
                f"{numbers(hit for hit in hits if hit is not goes)}."]
    if len(hits) == 1:
        return [f"'{word}': {numbers(hits)} was found and stays, for it lies on or touches what stays. "
                f"If it goes, write its number: \"goes_too\": [\"#{hits[0]['number']}\"]."]
    return [f"'{word}': found {numbers(hits)}, and which of them goes cannot be told, so none is taken. "
            f"Which one belongs to the removed thing? Write its number in goes_too, such as \"goes_too\": [\"#{hits[0]['number']}\"]."]


# Small parts that hang on worn and carried things and that a finder leaves out of their outline. The outline sheet asks for them by itself.
PARTS = ("strap", "buckle", "belt", "button", "collar", "hood", "cord", "fringe", "sleeve")
LIES_OVER = ("hand", "glove", "bag", "scarf", "hair")          # what most often lies over them, so that it has a number to be named by


def _offered(found, target, near, named):
    """[(word, bool mask)] of the finds [(word, bool mask)] that come up to the removed thing, lie mostly beside its outline and are none of the
    `named` outlines: what may belong to it and would stay behind."""
    import numpy as np

    out = []
    for word, m in sorted(found, key=lambda f: -np.count_nonzero(f[1])):
        size = np.count_nonzero(m)
        beside = m & ~target
        if size >= 64 and (m & near).any() and 2 * np.count_nonzero(beside) > size and np.count_nonzero(m) < np.count_nonzero(target) and not any(
                2 * np.count_nonzero(m & o) > size for o in (*named, *(o for _, o in out))):
            out.append((word, m))
    return out


def _that_goes(hits, near, stays):
    """Which of the outlines that one word found goes with the removed thing, or None. A word only finds.

    `near` is the place of the removed thing with a little round it, `stays` the same of all staying things together. The one
    that goes has three times as much of itself in `near` as in `stays`, and as any other such one."""
    import numpy as np

    rows = [(np.count_nonzero(hit["mask"] & near) if near is not None else 0, np.count_nonzero(hit["mask"] & stays), hit) for hit in hits]
    free = sorted(((touch, hit) for touch, held, hit in rows if touch >= 3 * held), key=lambda row: -row[0])
    if len(free) == 1:
        return free[0][1]
    return free[0][1] if free and free[0][0] > 0 and free[0][0] >= 3 * free[1][0] else None


def resolve_outlines(
    step,
    source_path,
    source_size: tuple[int, int],
    dest: Path,
    *,
    resolve=None,
    priority: int = 3,
    pre_target=None,
    pre_target_info=None,
    source_digest=None,
    answers=None,
):
    """Resolve target, stays/neighbours, and goes_too outlines in ONE SAM 3 search (or from `outlines_from`).

    Operation-agnostic: usable by remove, replace, add, rejoin, and outline_only alike.
    - Saved outlines (`outlines_from` or prior `rejoin`) resolve by fixed number (`1`, `'#1'`, `{'number': 1}`)
      or unique name without running a second SAM 3 search.
    - A box says where, a mask says what: `stays` boxes are search hints only (locking nothing if empty);
      `goes_too` dicts with `box_mode='box'` travel as boxes without forcing unchanged pixels.
    - English spatial words (left, right, behind) choose nothing: multiple matches are saved with fixed numbers.
    """
    import re
    import numpy as np
    from PIL import Image
    from scipy import ndimage as ndi
    import layer_fill_shared
    import whole_edit

    w, h = int(source_size[0]), int(source_size[1])
    op = str(step.get("operation") or "edit")
    parts_query: dict[str, dict | str] = {}
    target = pre_target
    target_info = dict(pre_target_info) if isinstance(pre_target_info, dict) else pre_target_info
    target_query_mode = None
    target_rect = None
    target_box = None
    prep_notes: list[str] = []

    saved_ref = step.get("outlines_from") or step.get("rejoin")
    saved_doc, saved_base = _load_saved_report(saved_ref, resolve=resolve, source_digest=source_digest)
    saved_outlines = [r for r in ((saved_doc or {}).get("outlines") or ()) if isinstance(r, dict)]
    if not saved_outlines and isinstance((saved_doc or {}).get("touching_parts"), list):
        saved_outlines = [r for r in saved_doc["touching_parts"] if isinstance(r, dict)]
    if step.get("rejoin") and step["rejoin"] != saved_ref:
        rejoin_doc, rejoin_base = _load_saved_report(step["rejoin"], resolve=resolve, source_digest=source_digest)
    else:
        rejoin_doc, rejoin_base = (saved_doc, saved_base) if step.get("rejoin") else (None, None)
    if _draft_rejoin_hint(step, rejoin_doc, rejoin_base):
        step = _source_outline_step(step)

    outlines_dir = dest / "outlines"
    outlines_dir.mkdir(parents=True, exist_ok=True)
    all_outlines, next_num = carry_outlines(saved_outlines, saved_base, dest)
    carried_by_num = {
        int(r["number"]): r for r in all_outlines if isinstance(r.get("number"), int)
    }

    target_number = _parse_outline_number(step.get("remove_target"))
    if target is None and target_info is None:
        if step.get("remove_target") and target_number is None:
            with Image.open(resolve(step["remove_target"]) if resolve else step["remove_target"]) as marked:
                if marked.size != (w, h):
                    raise ValueError("remove_target must match the source picture's size.")
                target = np.asarray(marked.convert("L")) >= 128
            target_info = {"source": "remove_target", "label": step.get("element") or "marked thing", "op": op}
        elif target_number is not None or ((saved_outlines or _rejoin_has_saved_target(step, rejoin_doc, rejoin_base)) and (
            _parse_outline_number(step.get("element")) is not None
            or ((step.get("outlines_from") or step.get("rejoin")) and not step.get("box") and not step.get("points"))
        )):
            el_ref = target_number if target_number is not None else step.get("element")
            picked = None
            if el_ref is not None and saved_outlines:
                picked = _lookup_saved_outline(el_ref, saved_outlines, saved_base)
            elif step.get("box_choice") is not None and saved_outlines:
                picked = _lookup_saved_outline(int(step["box_choice"]), saved_outlines, saved_base)
            elif saved_outlines:
                used_t = ((saved_doc or {}).get("used_outlines") or {}).get("target")
                if isinstance(used_t, dict) and isinstance(used_t.get("number"), int):
                    picked = _lookup_saved_outline(int(used_t["number"]), saved_outlines, saved_base)
                else:
                    t_row = next((r for r in saved_outlines if r.get("role") == "target" and r.get("mask")), None)
                    if t_row is not None:
                        picked = _lookup_saved_outline(int(t_row["number"]), saved_outlines, saved_base)
            if picked is not None and picked.get("mask"):
                with Image.open(picked["mask"]) as mim:
                    if mim.size != (w, h):
                        raise ValueError("Saved target outline must match the source picture's size.")
                    target = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
                ys, xs = np.nonzero(target)
                tbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if ys.size else [0, 0, w, h]
                target_info = {
                    "source": "outlines_from", "label": picked["name"], "op": op,
                    "box": tbox, "outline_number": picked.get("number"),
                    "share": round(float(target.mean()), 4),
                }
            elif target_number is not None:
                raise ValueError(f"Saved outline #{target_number} has no mask for remove_target.")
            elif _rejoin_has_saved_target(step, rejoin_doc, rejoin_base):
                with Image.open(rejoin_base / "target_mask.png") as mim:
                    if mim.size != (w, h):
                        mim = mim.resize((w, h), Image.Resampling.NEAREST)
                    target = np.asarray(mim.convert("L"), dtype=np.uint8) >= 128
                prev_t = (rejoin_doc or {}).get("target") or {}
                ys, xs = np.nonzero(target)
                tbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if ys.size else [0, 0, w, h]
                target_info = {
                    "source": "rejoin", "label": str(el_ref or prev_t.get("label") or (rejoin_doc or {}).get("label") or "marked thing"),
                    "op": op, "box": tbox, "share": round(float(target.mean()), 4),
                }
            elif step.get("rejoin") and not el_ref:
                prev_used_t = ((rejoin_doc or {}).get("used_outlines") or {}).get("target") or {}
                prev_t = (rejoin_doc or {}).get("target") or {}
                prev_num = prev_used_t.get("number") or prev_t.get("outline_number")
                target, target_info = None, {
                    "source": "rejoin",
                    "label": prev_used_t.get("name") or (rejoin_doc or {}).get("label") or prev_t.get("label") or "marked thing",
                    "op": op,
                    **({"outline_number": int(prev_num)} if isinstance(prev_num, int) else {}),
                }
            elif isinstance(el_ref, str) and el_ref.strip():
                parts_query["__target__"] = {"prompt": el_ref.strip()}
                target_query_mode = "element"
        elif step.get("rejoin") and not step.get("element") and not step.get("box") and not step.get("points"):
            prev_used_t = ((rejoin_doc or {}).get("used_outlines") or {}).get("target") or {}
            prev_t = (rejoin_doc or {}).get("target") or {}
            prev_num = prev_used_t.get("number")
            if prev_num is None:
                prev_num = prev_t.get("outline_number")
            if prev_num is None:
                prev_num = next((r.get("number") for r in saved_outlines if r.get("role") == "target" and isinstance(r.get("number"), int)), None)
            prev_lbl = (
                prev_used_t.get("name")
                or (rejoin_doc or {}).get("label")
                or prev_t.get("label")
                or "marked thing"
            )
            target, target_info = None, {
                "source": "rejoin",
                "label": prev_lbl,
                "op": op,
                **({"outline_number": int(prev_num)} if isinstance(prev_num, int) else {}),
            }
        elif step.get("box") is not None:
            bx0, by0, bx1, by1 = (int(v) for v in step["box"])
            bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(w, bx1), min(h, by1)
            if not (bx1 > bx0 and by1 > by0):
                raise ValueError("The target box is outside the source picture; give a box that overlaps it.")
            target_box = [bx0, by0, bx1, by1]
            target_rect = np.zeros((h, w), dtype=bool)
            target_rect[by0:by1, bx0:bx1] = True
            word = str(step.get("element")).strip() if isinstance(step.get("element"), str) and step["element"].strip() else None
            if str(step.get("box_mode") or "outline").strip().lower() == "rectangle":
                target = target_rect
                target_info = {
                    "source": "box_rectangle", "label": word or "marked thing", "op": op,
                    "box": target_box, "box_outline_found": False,
                }
            else:
                qspec: dict = {"box": target_box}
                if word:
                    qspec["prompt"] = word
                if step.get("points"):
                    qspec["points"] = whole_edit._normalize_points(step["points"])
                if step.get("negative_points"):
                    qspec["negative_points"] = whole_edit._normalize_points(step["negative_points"])
                parts_query["__target__"] = qspec
                target_query_mode = "box"
        elif isinstance(step.get("element"), str) and step["element"].strip():
            parts_query["__target__"] = {"prompt": step["element"].strip()}
            target_query_mode = "element"

    def _unpack_specs(raw_spec, role_prefix: str):
        if raw_spec is None:
            return []
        raw_list = [raw_spec] if (isinstance(raw_spec, (str, dict, int)) or _is_box_spec(raw_spec)) else list(raw_spec)
        def saved_entry(found):
            snum = found.get("number")
            if found.get("box_mode") == "box" and role_prefix == "go":
                return {"mode": "box_only", "disp": found["name"], "box": found["box"],
                        "out": found, "saved_number": snum}
            return {"mode": "ready", "disp": found["name"], "out": found, "saved_number": snum}

        entries = []
        for idx, item in enumerate(raw_list, 1):
            if item is None:
                continue
            qkey = f"__{role_prefix}_{idx}__"
            # 1. Fixed number or saved outline name from `outlines_from` / prior `rejoin` (no second SAM 3 search!)
            if _parse_outline_number(item) is not None:
                if not saved_outlines:
                    raise ValueError(f"{role_prefix}: outline number {item!r} requires outlines_from or rejoin.")
                found_saved = _lookup_saved_outline(item, saved_outlines, saved_base)
                entries.append(saved_entry(found_saved))
                continue
            if saved_outlines and isinstance(item, str) and not _looks_like_path_ref(item):
                found_saved = _lookup_saved_outline(item, saved_outlines, saved_base)
                if found_saved is not None:
                    entries.append(saved_entry(found_saved))
                    continue
            if saved_outlines and isinstance(item, dict) and item.get("mask") is None and item.get("box") is None:
                found_saved = _lookup_saved_outline(item, saved_outlines, saved_base)
                if found_saved is not None:
                    entries.append(saved_entry(found_saved))
                    continue

            if isinstance(item, dict):
                out = dict(item)
                explicit_say = str(out.get("say") or out.get("name") or out.get("element") or "").strip()
                disp = explicit_say or f"{role_prefix}_{idx}"
                if not explicit_say:
                    out["auto"] = True
                if out.get("mask") is not None:
                    if isinstance(out["mask"], str) and resolve is not None:
                        out["mask"] = str(resolve(out["mask"]))
                    entries.append({"mode": "ready", "disp": disp, "out": out})
                elif out.get("box") is not None and out.get("box_mode") == "box" and role_prefix == "go":
                    bx0, by0, bx1, by1 = (max(0, min(w, int(out["box"][0]))), max(0, min(h, int(out["box"][1]))),
                                          max(0, min(w, int(out["box"][2]))), max(0, min(h, int(out["box"][3]))))
                    box_out = {"name": disp, "box": [bx0, by0, bx1, by1], **({} if explicit_say else {"auto": True})}
                    entries.append({"mode": "box_only", "disp": disp, "box": [bx0, by0, bx1, by1], "out": box_out})
                elif out.get("box") is not None:
                    bx0, by0, bx1, by1 = (max(0, min(w, int(out["box"][0]))), max(0, min(h, int(out["box"][1]))),
                                          max(0, min(w, int(out["box"][2]))), max(0, min(h, int(out["box"][3]))))
                    qbox = [bx0, by0, bx1, by1]
                    qspec: dict = {"box": qbox}
                    word = str(out.get("element") or out.get("say") or out.get("name") or "").strip()
                    if word:
                        qspec["prompt"] = word
                    parts_query[qkey] = qspec
                    entries.append({"mode": "sam3_box", "qkey": qkey, "disp": disp, "box": qbox, "out": out})
                elif isinstance(out.get("element"), str) and out["element"].strip():
                    phrase = out["element"].strip()
                    parts_query[qkey] = {"prompt": phrase}
                    entries.append({"mode": "sam3_word", "qkey": qkey, "disp": disp, "phrase": phrase, "out": out})
                else:
                    entries.append({"mode": "ready", "disp": disp, "out": out})
            elif _is_box_spec(item):
                bx0, by0, bx1, by1 = (max(0, min(w, int(item[0]))), max(0, min(h, int(item[1]))),
                                      max(0, min(w, int(item[2]))), max(0, min(h, int(item[3]))))
                qbox = [bx0, by0, bx1, by1]
                disp = f"{role_prefix}_{idx}"
                parts_query[qkey] = {"box": qbox}
                entries.append({"mode": "sam3_box", "qkey": qkey, "disp": disp, "box": qbox, "out": {"name": disp, "box": qbox, "auto": True}})
            elif isinstance(item, str):
                p_found = None
                if resolve is not None:
                    try:
                        cand_p = resolve(item)
                        if cand_p.is_file():
                            p_found = cand_p
                    except Exception:  # noqa: BLE001
                        p_found = None
                if p_found is None and Path(item).is_file():
                    p_found = Path(item)
                if p_found is not None:
                    entries.append({"mode": "ready", "disp": p_found.stem, "out": {"name": p_found.stem, "mask": str(p_found)}})
                else:
                    phrase = item.strip()
                    parts_query[qkey] = {"prompt": phrase}
                    entries.append({"mode": "sam3_word", "qkey": qkey, "disp": phrase, "phrase": phrase, "out": {"name": phrase}})
            else:
                entries.append({"mode": "ready", "disp": f"{role_prefix}_{idx}", "out": item})
        return entries

    stay_entries = _unpack_specs(_merge_stays_neighbours(step), "stay")
    go_entries = _unpack_specs(step.get("goes_too"), "go")
    # Of a removal, a word in goes_too and one in remove_belongs are the same: `_that_goes` picks among what is found.
    words, going = {}, set()
    if op == "remove":
        words = {_norm_label(e["phrase"]): {"word": e["phrase"], "qkey": e["qkey"]} for e in go_entries if e["mode"] == "sam3_word"}
        go_entries = [e for e in go_entries if e["mode"] != "sam3_word"]
        named = {_norm_label(e.get("disp")) for e in go_entries}
        belongs = step.get("remove_belongs") or ()
        # What went by its number, in the drafts or now, is found already: its word is not asked again, and what it named goes on going.
        going = {e["saved_number"] for e in go_entries if e.get("saved_number") is not None}
        if step.get("rejoin"):
            going |= {ref.get("number") for ref in ((rejoin_doc or {}).get("used_outlines") or {}).get("goes_too") or ()}
        going -= {e.get("saved_number") for e in stay_entries}
        for b_idx, word in enumerate([belongs] if isinstance(belongs, str) else belongs, 1):
            word = str(word or "").strip()
            key = _norm_label(word)
            if key and key not in named:
                rows = [row for row in saved_outlines if _norm_label(row.get("name")) == key]
                if old := [row for row in rows if row.get("number") in going and row.get("mask")]:
                    listed = {e.get("saved_number") for e in go_entries}
                    go_entries += [{"mode": "ready", "disp": word, "saved_number": row["number"],
                                    "out": {**_lookup_saved_outline({"number": row["number"]}, saved_outlines, saved_base), "name": word}}
                                   for row in old if row["number"] not in listed]
                    continue
                words.setdefault(key, {"word": word, "rows": rows, "qkey": f"__belongs_{b_idx}__"})
        parts_query.update({w["qkey"]: {"prompt": w["word"]} for w in words.values() if not w.get("rows")})

    offers = [] if op != "remove" or not step.get("outline_only") else [w for w in (*PARTS, *LIES_OVER) if w not in _norm_label(str(step.get("element") or ""))]
    parts_query.update({f"__part_{w}__": {"prompt": w} for w in offers} if parts_query else {})

    # "both sleeves" and "all the lamps" mean every one of them. The finder is asked for the plain name as well.
    every = re.match(r"(both|all\s+the)\s+(?:the\s+)?(\S.*)", parts_query["__target__"]["prompt"], re.I) if target_query_mode == "element" else None
    if every:
        parts_query["__every__"] = {"prompt": every[2]}

    parts_by_id: dict[str, dict] = {}
    seg_dir = dest / "_outlines_seg"
    if parts_query:
        import segment

        try:
            segment.find_sam3_weights()
        except FileNotFoundError:
            if "__target__" in parts_query and target_query_mode == "element":
                raise ValueError("Marking an element needs SAM 3; supply a box or install SAM 3.")
            prep_notes.append("SAM 3 is not installed; box/word search hints locked nothing.")
        else:
            seg_dir.mkdir(parents=True, exist_ok=True)
            rep = segment.segment_image(
                source_path,
                seg_dir,
                parts=parts_query,
                engine="sam3",
                clip_foreground="none",
                overlap="allow",
                instances=True,
                priority=priority,
            )
            for p in rep.get("parts") or ():
                pid = str(p.get("id") or p.get("name") or "")
                if pid:
                    parts_by_id[pid] = p

    target_candidates: list[dict] = []

    if target_query_mode == "box":
        word = str(step.get("element")).strip() if isinstance(step.get("element"), str) and step["element"].strip() else None
        label_t = word or "marked thing"
        part = parts_by_id.get("__target__")
        outline, margin_px, method, extra_meta = whole_edit._extract_box_outline_from_part(
            part, seg_dir, target_rect, target_box, box_choice=step.get("box_choice"),
            grow_margin=True, candidates_dir=outlines_dir,
        )
        if outline is not None and outline.any():
            ys, xs = np.nonzero(outline)
            fbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            target = outline
            for cand in extra_meta.get("box_candidates") or ():
                c_row = dict(cand)
                if c_row.get("mask_path") and Path(c_row["mask_path"]).is_file():
                    c_row["mask"] = Path(c_row.pop("mask_path")).relative_to(dest).as_posix()
                target_candidates.append(c_row)
            if target_candidates:
                extra_meta["box_candidates"] = target_candidates
            target_info = {
                "source": "sam3_box", "method": method, "label": label_t, "op": op,
                "box": target_box, "found_box": fbox, "margin_px": int(margin_px),
                "share": round(float(outline.mean()), 4), "box_outline_found": True,
                **extra_meta,
            }
            if extra_meta.get("notes") and "note" not in target_info:
                target_info["note"] = extra_meta["notes"][0]
        else:
            target = target_rect
            target_info = {
                "source": "box_rectangle_fallback", "fallback_reason": method,
                "note": "box_outline_not_found", "label": label_t, "op": op,
                "box": target_box, "box_outline_found": False,
            }
    elif target_query_mode == "element":
        phrase = str(step["element"]).strip()
        part = parts_by_id.get("__target__")
        inst_list = _extract_word_instances(part, seg_dir, (h, w))
        together = False
        if every:                                       # the words as they are written come first, then the plain name
            pair = every[1].lower() == "both"
            finds = [inst_list, _extract_word_instances(parts_by_id.get("__every__"), seg_dir, (h, w))]
            several = [f for f in finds if len(f) > 1]
            meant = [f for f in several if len(f) == 2 or not pair]
            together, inst_list = bool(meant), (meant or several or [f for f in finds if f] or [[]])[0]
        if not inst_list:
            raise whole_edit.NeedsEditAnswer(f"Could not mark the element {phrase!r}; give a box or try a clearer name. The finder looks for these words, so name the thing plainly, such as 'sleeve', and describe it in `prompt`.")
        k = ndi.generate_binary_structure(2, 2)
        if len(inst_list) > 1:
            # Words like left/right/behind never pick among instances; save each numbered so the caller chooses.
            union_m = np.zeros((h, w), dtype=bool)
            for idx_i, (ibox, ipx, imask) in enumerate(inst_list, 1):
                grown_i = ndi.binary_dilation(imask, structure=k, iterations=layer_fill_shared.MARGIN)
                union_m |= grown_i
                cpath = outlines_dir / f"outline_{idx_i:02d}_candidate.png"
                Image.fromarray(grown_i.astype(np.uint8) * 255).save(cpath)
                target_candidates.append({
                    "number": idx_i, "box": ibox, "pixels": ipx,
                    "mask": cpath.relative_to(dest).as_posix(),
                })
            ys, xs = np.nonzero(union_m)
            target = union_m
            target_info = {
                "source": "sam3_element", "label": phrase, "op": op,
                "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                "share": round(float(union_m.mean()), 4),
                **({"every_one": len(inst_list)} if together else {"multiple_instances": True, "box_candidates": target_candidates}),
            }
            if together:
                target_candidates = []      # they are one target together and nothing is left to choose
        else:
            ibox, _, imask = inst_list[0]
            mask_bool = ndi.binary_dilation(imask, structure=k, iterations=layer_fill_shared.MARGIN)
            ys, xs = np.nonzero(mask_bool)
            target = mask_bool
            target_info = {
                "source": "sam3_element", "label": phrase, "op": op,
                "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                "share": round(float(mask_bool.mean()), 4),
            }
        if op == "replace" and (len(inst_list) == 1 or together):
            # The join needs paint outside the cut, but recolour needs the
            # unexpanded outline so that it cannot tint the background rim.
            outline = np.logical_or.reduce([mask for _, _, mask in inst_list])
            Image.fromarray(outline.astype(np.uint8) * 255).save(dest / "target_outline.png")
            target_info["outline_mask"] = "target_outline.png"

    k = ndi.generate_binary_structure(2, 2)

    def _finalize_entries(entries, role_name: str):
        resolved_specs = []
        preview_items = []

        def keep(spec, disp, mask, **more):
            """One spec with the row that numbers it: the number goes into the spec too."""
            resolved_specs.append(spec)
            preview_items.append({"name": disp, "role": role_name, "mask": mask, "spec": spec,
                                  **({"auto": True} if isinstance(spec, dict) and spec.get("auto") else {}), **more})

        def drawn(mask, name):
            out_png = outlines_dir / f"{role_name}_{name}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(out_png)
            return {"mask": str(out_png)}, {"found": True, "mask_file": out_png.relative_to(dest).as_posix()}

        for idx, ent in enumerate(entries, 1):
            disp = ent["disp"]
            snum = ent.get("saved_number")
            number = {"saved_number": snum} if isinstance(snum, int) else {}
            slug = f"{idx:02d}_" + (re.sub(r"[^a-z0-9]+", "_", disp.lower()).strip("_")[:32] or f"{role_name}_{idx}")
            own = {"name": disp, **{key: ent["out"][key] for key in ("auto", "place") if isinstance(ent["out"], dict) and ent["out"].get(key)}}
            if ent["mode"] in ("ready", "box_only"):
                out = ent["out"]
                if isinstance(out, dict) and out.get("mask") is not None:
                    m_src, m_rel = out["mask"], None
                    if isinstance(m_src, (str, Path)) and Path(m_src).is_file():
                        with Image.open(m_src) as mim:
                            if mim.size != (w, h):
                                raise ValueError(f"Mask for {disp!r} must match the source picture's size.")
                            gray = mim.convert("L")
                            mb = np.asarray(gray, dtype=np.uint8) >= 128
                        m_rel = (carried_by_num.get(snum) or {}).get("mask")
                        if not m_rel:
                            out_png = outlines_dir / f"{role_name}_{slug}.png"
                            gray.save(out_png)
                            m_rel = out_png.relative_to(dest).as_posix()
                    else:
                        mb = np.asarray(m_src, dtype=bool)
                    keep(out, disp, mb, found=bool(mb.any()), **({"mask_file": m_rel} if m_rel else {}), **number)
                elif isinstance(out, dict) and out.get("not_found"):
                    keep(out, disp, None, found=False, note=out.get("note"), **number)
                elif isinstance(out, dict) and out.get("box") is not None:
                    keep(out, disp, None, found=True, box=out["box"], kind="box", **number)
                else:
                    resolved_specs.append(out)
            elif ent["mode"] == "sam3_box":
                qbox = ent["box"]
                rect = np.zeros((h, w), dtype=bool)
                if qbox[2] > qbox[0] and qbox[3] > qbox[1]:
                    rect[qbox[1]:qbox[3], qbox[0]:qbox[2]] = True
                part = parts_by_id.get(ent["qkey"])
                outline, _, reason, _ = whole_edit._extract_box_outline_from_part(
                    part, seg_dir, rect, qbox, grow_margin=(role_name == "goes"),
                )
                if outline is not None and outline.any():
                    if role_name == "stays":
                        outline = layer_fill_shared.stay_outline(picture, outline, gone)
                    spec, row = drawn(outline, slug)
                    keep({**own, **spec}, disp, outline, **row)
                else:
                    note = f"Nothing found in box {qbox} for '{disp}'; box locks nothing."
                    prep_notes.append(note)
                    keep({**own, "box": qbox, "not_found": True, "note": note}, disp, None, found=False, box=qbox, note=note)
            elif ent["mode"] == "sam3_word":
                insts = [m for _, _, m in _extract_word_instances(parts_by_id.get(ent["qkey"]), seg_dir, (h, w))]
                if role_name == "stays" and target is not None:         # a word for everybody does not keep the one who goes
                    insts = [m for m in insts if not layer_fill_shared._is_same(("", m), ("the target", target))]
                if not insts:
                    note = f"Nothing found for '{disp}'; locks nothing."
                    prep_notes.append(note)
                    keep({"name": disp, "not_found": True, "note": note}, disp, None, found=False, note=note)
                    continue
                insts = [ndi.binary_dilation(m, structure=k, iterations=3) if role_name == "goes"
                         else layer_fill_shared.stay_outline(picture, m, gone) for m in insts]
                if len(insts) > 1 and not step.get("outline_only"):
                    prep_notes.append(f"'{disp}' matched {len(insts)} instances; run outline_only to pick one by number.")
                    insts = [np.logical_or.reduce(insts)]
                for sub_i, mb in enumerate(insts, 1):
                    spec, row = drawn(mb, slug if len(insts) == 1 else f"{slug[:3]}{sub_i:02d}_{slug[3:]}")
                    keep({"name": disp, **spec}, disp, mb, **row)
        return (resolved_specs or None), preview_items

    def _hits(asked, index):
        """The outlines that a word means: from the saved table, or from this search."""
        word, hits = asked["word"], []
        for row in asked.get("rows") or ():
            if row.get("mask"):
                found = {**_lookup_saved_outline({"number": row["number"]}, saved_outlines, saved_base), "name": word}
                hits.extend(_finalize_entries([{"mode": "ready", "disp": word, "out": found, "saved_number": row["number"]}], "goes")[1])
        if not asked.get("rows"):
            for sub_i, (_, _, m) in enumerate(_extract_word_instances(parts_by_id.get(asked["qkey"]), seg_dir, (h, w)), 1):
                out_png = outlines_dir / f"word_{index:02d}_{sub_i:02d}.png"
                m = ndi.binary_dilation(m, structure=k, iterations=3)
                Image.fromarray(m.astype(np.uint8) * 255).save(out_png)
                hits.append({"name": word, "role": "goes", "mask": m, "found": True,
                             "mask_file": out_png.relative_to(dest).as_posix(),
                             "spec": {"name": word, "mask": str(out_png)}})
        return hits

    goes_spec, go_previews = _finalize_entries(go_entries, "goes")
    with Image.open(source_path) as opened:
        picture = np.asarray(opened.convert("RGB"))
    gone = np.logical_or.reduce([np.zeros((h, w), bool), *(m for m in (target, *(item["mask"] for item in go_previews)) if m is not None)])
    stays_spec, stay_previews = _finalize_entries(stay_entries, "stays")
    before = []
    for number in going if any(isinstance(spec, dict) and spec.get("place") for spec in stays_spec or ()) else ():
        if (row := _lookup_saved_outline({"number": number}, saved_outlines, saved_base)) and row.get("mask"):
            with Image.open(row["mask"]) as saved:
                before.append({"name": row["name"], "saved_number": number, "mask": np.asarray(saved.convert("L")) >= 128})
    goes_spec, go_previews, stays_spec, stay_previews = _given_wins(step, goes_spec, go_previews, stays_spec, stay_previews, prep_notes, before)
    # Carry prior outlines unchanged with their original numbers; new finds get the next free numbers.
    around = lambda mask: ndi.binary_dilation(mask, iterations=max(8, int(round(0.015 * min(h, w)))))  # noqa: E731
    near_t = around(np.asarray(target, dtype=bool)) if target is not None and np.any(target) else None
    held = [item["mask"] for item in stay_previews if item.get("mask") is not None]
    if step.get("rejoin") and not ("stays" in step or "neighbours" in step):        # the older ones stay
        for ref in ((rejoin_doc or {}).get("used_outlines") or {}).get("stays") or ():
            if (row := _lookup_saved_outline({"number": ref.get("number")}, saved_outlines, saved_base)) and row.get("mask"):
                with Image.open(row["mask"]) as saved:
                    held.append(np.asarray(saved.convert("L")) >= 128)
    held = around(np.logical_or.reduce(held)) if held else np.zeros((h, w), bool)

    # What a word found: the one that goes, and the others, which stay and stay out of the prompt.
    asked_words = []
    for index, asked in enumerate(words.values(), 1):
        word, hits = asked["word"], _hits(asked, index)
        goes = _that_goes(hits, near_t, held)
        for hit in hits:
            if hit is not goes:
                hit.update(role="other", spec={**hit["spec"], "auto": True})
                bare = ndi.binary_erosion(hit["mask"], structure=k, iterations=3, border_value=1)       # without the margin of one that goes
                kept = {**hit["spec"], "mask": str(outlines_dir / f"left_{index:02d}_{len(stays_spec or ()):02d}.png")}
                Image.fromarray(layer_fill_shared.stay_outline(picture, bare, gone).astype(np.uint8) * 255).save(kept["mask"])
                hit["kept"], stays_spec = kept, [*(stays_spec or ()), kept]
        go_previews.extend(hits)
        if goes is not None:
            goes_spec = [*(goes_spec or ()), goes["spec"]]
        if not hits and not any(row.get("note") for row in asked.get("rows") or ()):
            note = f"Not found: '{word}'. Draw a box in goes_too if it has to go."
            prep_notes.append(note)
            go_previews.append({"name": word, "role": "goes", "mask": None, "found": False, "note": note})
        asked_words.append((word, goes, hits))

    if target_candidates:
        for cand in target_candidates:
            num = next_num
            next_num += 1
            cand["number"] = num
            all_outlines.append({
                "number": num,
                "name": str((target_info or {}).get("label") or f"candidate_{num}"),
                **({} if (target_info or {}).get("label") else {"auto": True}),
                "role": "candidate",
                "found": True,
                "touches_target": True,
                "box": cand["box"],
                "pixels": cand["pixels"],
                **({"mask": cand["mask"]} if cand.get("mask") else {}),
            })
        bchoice = (target_info or {}).get("box_choice") if isinstance(target_info, dict) else None
        if isinstance(bchoice, int) and 1 <= bchoice <= len(target_candidates):
            target_info["outline_number"] = target_candidates[bchoice - 1]["number"]
    elif target is not None and np.any(target):
        existing_tnum = (target_info or {}).get("outline_number") if isinstance(target_info, dict) else None
        if not (isinstance(existing_tnum, int) and existing_tnum in carried_by_num):
            num = next_num
            next_num += 1
            t_bool = np.asarray(target, dtype=bool)
            t_png = outlines_dir / f"outline_{num:02d}_target.png"
            Image.fromarray(t_bool.astype(np.uint8) * 255).save(t_png)
            ys_t, xs_t = np.nonzero(t_bool)
            all_outlines.append({
                "number": num,
                "name": str((target_info or {}).get("label") or "marked thing"),
                "role": "target",
                "found": True,
                "touches_target": True,
                "mask": t_png.relative_to(dest).as_posix(),
                "box": [int(xs_t.min()), int(ys_t.min()), int(xs_t.max()) + 1, int(ys_t.max()) + 1],
                "pixels": int(t_bool.sum()),
            })
            if isinstance(target_info, dict):
                target_info["outline_number"] = num

    touching_parts = []
    for item in (*go_previews, *stay_previews):
        snum = item.get("saved_number")
        if isinstance(snum, int) and snum in carried_by_num:
            num = snum
            is_new = False
        else:
            num = next_num
            next_num += 1
            is_new = True
        item["number"] = num
        for spec in (item.get("spec"), item.get("kept")):
            if isinstance(spec, dict):
                spec["number"] = num
        m = item.get("mask")
        touches = bool(near_t is not None and m is not None and (m & near_t).any())
        item["touches_target"] = touches
        row = {
            "number": num,
            "name": item["name"],
            "role": item["role"],
            "found": item["found"],
            "touches_target": touches,
            **({"auto": True} if item.get("auto") else {}),
        }
        if item.get("mask_file"):
            row["mask"] = item["mask_file"]
        if item.get("kind") == "box":
            row["kind"] = "box"
            row["box"] = item["box"]
        if item.get("note"):
            row["note"] = item["note"]
        if m is not None and m.any():
            ys, xs = np.nonzero(m)
            row["box"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            row["pixels"] = int(m.sum())
        touching_parts.append(row)
        if is_new:
            all_outlines.append(row)

    if offers and near_t is not None and not target_candidates:
        found = [(word, m) for word in offers for _, _, m in _extract_word_instances(parts_by_id.get(f"__part_{word}__"), seg_dir, (h, w))]
        listed = []
        for word, m in _offered(found, np.asarray(target, bool), near_t, [i["mask"] for i in (*go_previews, *stay_previews) if i["mask"] is not None]):
            png = outlines_dir / f"outline_{next_num:02d}_part.png"
            Image.fromarray(m.astype(np.uint8) * 255).save(png)
            ys, xs = np.nonzero(m)
            all_outlines.append({"number": next_num, "name": word, "role": "part", "found": True, "touches_target": True, "mask": png.relative_to(dest).as_posix(),
                                 "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "pixels": int(m.sum())})
            listed.append(f"#{next_num} {word}")
            next_num += 1
        if listed:
            prep_notes.append(f"Also found at its rim and outside its outline: {', '.join(listed)}. What of these belongs to it stays behind unless you name it: "
                              f"\"goes_too\": [\"{listed[0].split()[0]}\"]. Name what lies over it in stays, and by the same number in `over` when it is lifted.")

    for item in stay_previews:
        if (item["touches_target"] and re.search(r"\b(?:hands?|fingertips?|fingers?)\b", item["name"], re.I)
                and np.count_nonzero(item["mask"] & near_t) >= 8):
            prep_notes.append(f"Hand #{item['number']} touches what goes. In prompt, say whether the hand stays raised in empty air or the arm comes down.")

    # What the outlines of one that goes and one that stays share: the staying one keeps it, and the caller can turn it round.
    named = lambda item: f"{item['name']} #{item['number']}"  # noqa: E731
    going = [(str((target_info or {}).get("label") or "marked thing"), target)] if target is not None and not target_candidates else []
    pieces = layer_fill_shared.overlaps(
        [*going, *((named(item), item["mask"]) for item in go_previews if item["mask"] is not None and item["role"] == "goes")],
        [(named(item), item["mask"]) for item in stay_previews if item["mask"] is not None])
    known = []
    for old in all_outlines:
        if old.get("role") == "overlap" and old.get("mask"):
            with Image.open(dest / old["mask"]) as saved:
                known.append((old["number"], np.asarray(saved.convert("L")) >= 128))
    for row in pieces:
        if not row["asks"]:
            continue
        number = next((n for n, piece in known if 2 * np.count_nonzero(piece & row["piece"]) > np.count_nonzero(piece | row["piece"])), None)
        if number is None:
            number, next_num = next_num, next_num + 1
            png = outlines_dir / f"outline_{number:02d}_overlap.png"
            Image.fromarray(row["piece"].astype(np.uint8) * 255).save(png)
            all_outlines.append({"number": number, "name": f"{row['go']} over {row['stay']}", "auto": True, "role": "overlap", "found": True,
                                 "touches_target": True, "mask": png.relative_to(dest).as_posix(), "box": row["box"], "pixels": int(row["piece"].sum())})
        elif f"#{number}" in (answers or ()):
            continue
        owner, other, key = (row["go"], row["stay"], "stays") if row["goes"] else (row["stay"], row["go"], "goes_too")
        prep_notes.append(f"#{number} {row['box']}: the outlines of {row['go']} and {row['stay']} share this place, and {owner} {'takes' if row['goes'] else 'keeps'} it. "
                          f"If {other} is in front there: \"{key}\": [\"#{number}\"].")

    for word, goes, hits in asked_words:
        prep_notes.extend(_say_word(word, goes, hits))

    # Active role assignments stand apart from the outlines table; on rejoin, explicit stays replace prior stays.
    prior_used = (rejoin_doc or {}).get("used_outlines") if isinstance(rejoin_doc, dict) else None
    stays_replaced = bool(step.get("rejoin") and ("stays" in step or "neighbours" in step))
    used_outlines = {
        "target": dict(prior_used["target"]) if isinstance(prior_used, dict) and isinstance(prior_used.get("target"), dict) else None,
        "stays": (
            [] if stays_replaced
            else ([dict(x) for x in (prior_used.get("stays") or ()) if isinstance(x, dict)] if isinstance(prior_used, dict) else [])
        ),
        "goes_too": [dict(x) for x in (prior_used.get("goes_too") or ()) if isinstance(x, dict)] if isinstance(prior_used, dict) else [],
    }
    unchosen_target = bool(
        target_candidates
        and not (isinstance(target_info, dict) and isinstance(target_info.get("box_choice"), int))
    )
    if not unchosen_target and isinstance(target_info, dict) and target_info.get("outline_number") is not None:
        used_outlines["target"] = _active_outline_ref(
            int(target_info["outline_number"]),
            str(target_info.get("label") or "marked thing"),
            kind="mask",
        )
    for item in stay_previews:
        if item.get("found") and not (isinstance(item["spec"], dict) and item["spec"].get("place")):       # that one is an answer
            _append_unique_ref(
                used_outlines["stays"],
                _active_outline_ref(
                    item.get("number"), item["name"],
                    kind="box" if item.get("kind") == "box" else "mask",
                    box=item.get("box"),
                ),
            )
    for item in go_previews:
        if item.get("found") and item["role"] != "other":
            _append_unique_ref(
                used_outlines["goes_too"],
                _active_outline_ref(
                    item.get("number"), item["name"],
                    kind="box" if item.get("kind") == "box" else "mask",
                    box=item.get("box"),
                ),
            )

    if step.get("rejoin"):      # what the caller now keeps no longer goes
        kept = {item["number"] for item in stay_previews}
        used_outlines["goes_too"] = [ref for ref in used_outlines["goes_too"] if ref.get("number") not in kept]

    if target_info is None and (all_outlines or stay_previews or go_previews):
        target_info = {"source": "outlines_from" if saved_outlines else "none", "label": "marked thing", "op": op}
    if isinstance(target_info, dict):
        target_info["_all_outlines"] = all_outlines
        target_info["_used_outlines"] = used_outlines

    return target, target_info, stays_spec, goes_spec, stay_previews, go_previews, touching_parts, prep_notes


def _draw_outline_preview(
    source,
    outline_mask,
    target_info,
    *,
    stays_items=(),
    goes_items=(),
    prep_notes=(),
    all_outlines=(),
    used_outlines=None,
    outlines_base: Path | None = None,
):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    src_rgba = np.asarray(source.convert("RGBA")).copy()
    h, w = src_rgba.shape[:2]
    thick = max(2, int(round(max(w, h) / 320.0)))
    box = (target_info or {}).get("box")
    has_box = isinstance(box, (list, tuple)) and len(box) == 4
    badges = []
    legend_rows = []
    drawn_nums: set[int] = set()
    box_overlays: list[tuple[list[int], tuple[int, int, int, int]]] = []

    def _load_row_mask(row: dict):
        if not row or not row.get("mask") or outlines_base is None:
            return None
        mp = Path(row["mask"])
        if not mp.is_absolute():
            mp = outlines_base / mp
        if not mp.is_file():
            return None
        with Image.open(mp) as mim:
            if mim.size != (w, h):
                mim = mim.resize((w, h), Image.Resampling.NEAREST)
            return np.asarray(mim.convert("L"), dtype=np.uint8) >= 128

    rows_by_num = {
        int(r["number"]): r for r in (all_outlines or ()) if isinstance(r, dict) and isinstance(r.get("number"), int)
    }
    target_num = (
        (used_outlines or {}).get("target", {}).get("number")
        if isinstance(used_outlines, dict) and isinstance(used_outlines.get("target"), dict)
        else (target_info or {}).get("outline_number")
    )
    unchosen_candidates = bool(
        (target_info or {}).get("box_candidates")
        and (
            (target_info or {}).get("multiple_instances")
            or ((target_info or {}).get("multiple_in_box") and not (target_info or {}).get("box_choice"))
        )
    )

    if outline_mask is not None and outline_mask.shape == (h, w) and outline_mask.any() and not unchosen_candidates:
        if has_box:
            bx0, by0, bx1, by1 = (max(0, min(w, int(box[0]))), max(0, min(h, int(box[1]))),
                                  max(0, min(w, int(box[2]))), max(0, min(h, int(box[3]))))
            in_box = np.zeros((h, w), dtype=bool)
            if bx1 > bx0 and by1 > by0:
                in_box[by0:by1, bx0:bx1] = True
            outside_part = outline_mask & ~in_box
            if outside_part.any():
                rgb_f = src_rgba[..., :3].astype(np.float32)
                rgb_f[outside_part] = rgb_f[outside_part] * 0.45 + np.array([255.0, 140.0, 20.0], np.float32) * 0.55
                src_rgba[..., :3] = np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)
                out_cnts, _ = cv2.findContours(outside_part.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(src_rgba, out_cnts, -1, (255, 145, 20, 255), thick)
        contours, _ = cv2.findContours(outline_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(src_rgba, contours, -1, (255, 24, 210, 255), thick)
        ys, xs = np.nonzero(outline_mask)
        t_badge = f"#{target_num}" if target_num is not None else "T"
        if isinstance(target_num, int):
            drawn_nums.add(target_num)
        badges.append((t_badge, int(xs.min()), int(ys.min()), (255, 24, 210, 255)))
        t_lbl = (target_info or {}).get("label") or "marked thing"
        legend_rows.append(((255, 24, 210), f"[{t_badge}] {t_lbl} (goes)"))

    stay_palette = [
        (40, 235, 255),
        (90, 240, 90),
        (255, 220, 60),
        (165, 130, 255),
        (60, 200, 180),
    ]
    go_col = (255, 95, 45)

    # Combine current step's previews with any active stays/goes_too carried from prior rejoins
    go_draw_list = list(goes_items)
    seen_go_nums = {it.get("number") for it in go_draw_list if isinstance(it.get("number"), int)}
    for u in ((used_outlines or {}).get("goes_too") or ()):
        unum = u.get("number")
        if isinstance(unum, int) and unum not in seen_go_nums:
            row = rows_by_num.get(unum)
            go_draw_list.append({
                "number": unum,
                "name": u.get("name") or (row or {}).get("name") or f"outline_{unum}",
                "mask": _load_row_mask(row) if row else None,
                "box": u.get("box") or (row or {}).get("box"),
                "kind": u.get("kind") or (row or {}).get("kind"),
                "found": True,
            })
            seen_go_nums.add(unum)

    stay_draw_list = list(stays_items)
    seen_stay_nums = {it.get("number") for it in stay_draw_list if isinstance(it.get("number"), int)}
    for u in ((used_outlines or {}).get("stays") or ()):
        unum = u.get("number")
        if isinstance(unum, int) and unum not in seen_stay_nums:
            row = rows_by_num.get(unum)
            stay_draw_list.append({
                "number": unum,
                "name": u.get("name") or (row or {}).get("name") or f"outline_{unum}",
                "mask": _load_row_mask(row) if row else None,
                "box": u.get("box") or (row or {}).get("box"),
                "kind": u.get("kind") or (row or {}).get("kind"),
                "found": True,
            })
            seen_stay_nums.add(unum)

    for item in go_draw_list:
        num = item.get("number", "?")
        if isinstance(num, int):
            drawn_nums.add(num)
        m = item.get("mask")
        role_tag = "left" if item.get("role") == "other" else "goes"
        if m is not None and m.shape == (h, w) and m.any():
            cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(src_rgba, cnts, -1, (*go_col, 255), thick)
            ys, xs = np.nonzero(m)
            badges.append((f"#{num}", int(xs.min()), int(ys.min()), (*go_col, 255)))
            legend_rows.append((go_col, f"[#{num}] {item['name']} ({role_tag})"))
        elif item.get("kind") == "box" and _is_box_spec(item.get("box")):
            bx0, by0, bx1, by1 = (int(v) for v in item["box"])
            box_overlays.append(([bx0, by0, bx1, by1], (*go_col, 255)))
            badges.append((f"#{num}", bx0, by0, (*go_col, 255)))
            legend_rows.append((go_col, f"[#{num}] {item['name']} ({role_tag} box)"))
        else:
            legend_rows.append(((220, 140, 80), f"[#{num}] {item['name']} (goes — not found, locks nothing)"))

    for idx, item in enumerate(stay_draw_list):
        num = item.get("number", "?")
        if isinstance(num, int):
            drawn_nums.add(num)
        col = stay_palette[idx % len(stay_palette)]
        m = item.get("mask")
        if m is not None and m.shape == (h, w) and m.any():
            cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(src_rgba, cnts, -1, (*col, 255), thick)
            ys, xs = np.nonzero(m)
            badges.append((f"#{num}", int(xs.min()), int(ys.min()), (*col, 255)))
            touch = " [touches]" if item.get("touches_target") else ""
            legend_rows.append((col, f"[#{num}] {item['name']} (stays{touch})"))
        else:
            legend_rows.append(((220, 140, 80), f"[#{num}] {item['name']} (stays — not found, locks nothing)"))

    # Draw every other carried outline from the table with its fixed number so numbers stay visible across sheets.
    idle_col = (150, 200, 230)
    for row in (all_outlines or ()):
        if not isinstance(row, dict):
            continue
        num = row.get("number")
        if not isinstance(num, int) or num in drawn_nums:
            continue
        drawn_nums.add(num)
        m = _load_row_mask(row)
        if row.get("role") == "part":
            legend_rows.append((idle_col, f"[#{num}] {row['name']} (yours to say)"))
        if m is not None and m.shape == (h, w) and m.any():
            cnts, _ = cv2.findContours(m.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(src_rgba, cnts, -1, (*idle_col, 255), max(1, thick - 1))
            ys, xs = np.nonzero(m)
            badges.append((f"#{num}", int(xs.min()), int(ys.min()), (*idle_col, 255)))
        elif _is_box_spec(row.get("box")):
            bx0, by0, bx1, by1 = (int(v) for v in row["box"])
            box_overlays.append(([bx0, by0, bx1, by1], (*idle_col, 255)))
            badges.append((f"#{num}", bx0, by0, (*idle_col, 255)))

    im = Image.fromarray(src_rgba, "RGBA")
    draw = ImageDraw.Draw(im)
    if has_box:
        x0, y0, x1, y1 = (int(v) for v in box)
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 225, 60, 255), width=max(1, thick))
    for ov_box, ov_col in box_overlays:
        x0, y0, x1, y1 = ov_box
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=ov_col, width=max(1, thick))
    placed: list[tuple[int, int]] = []
    for btxt, bx, by, bcol in badges:
        bw_px = max(24, 9 * len(btxt) + 8)
        bx_c = max(0, min(w - bw_px - 1, bx))
        by_c = max(0, min(h - 20, by))
        while any(abs(bx_c - px) < bw_px and abs(by_c - py) < 19 for px, py in placed) and by_c + 39 < h:
            by_c += 20          # no number covers another
        placed.append((bx_c, by_c))
        draw.rectangle([bx_c, by_c, bx_c + bw_px, by_c + 18], fill=(18, 22, 28, 225))
        draw.text((bx_c + 4, by_c + 2), btxt, fill=bcol)
    for cand in (target_info or {}).get("box_candidates") or ():
        cb = cand.get("box")
        num = cand.get("number")
        if isinstance(num, int) and num in drawn_nums:
            continue
        if isinstance(cb, (list, tuple)) and len(cb) == 4:
            cx0, cy0, cx1, cy1 = (int(v) for v in cb)
            draw.rectangle([cx0, cy0, cx1 - 1, cy1 - 1], outline=(40, 235, 255, 255), width=max(1, thick))
            draw.rectangle([cx0, cy0, min(im.width - 1, cx0 + 22), min(im.height - 1, cy0 + 18)], fill=(20, 24, 30, 220))
            draw.text((cx0 + 4, cy0 + 2), str(num), fill=(40, 235, 255, 255))

    if (stay_draw_list or go_draw_list or prep_notes) and (legend_rows or prep_notes):
        extra_lines = list(legend_rows) + [((240, 185, 110), f"Note: {n}") for n in prep_notes]
        bar_h = 12 + 18 * len(extra_lines)
        out_im = Image.new("RGBA", (w, h + bar_h), (24, 28, 34, 255))
        out_im.paste(im, (0, 0))
        ldraw = ImageDraw.Draw(out_im)
        for i, (lcol, ltxt) in enumerate(extra_lines):
            ly = h + 6 + i * 18
            ldraw.rectangle([8, ly + 2, 18, ly + 12], fill=(*lcol, 255))
            ldraw.text((24, ly), ltxt[:140], fill=(242, 244, 248, 255))
        return out_im
    return im


SPELLED = 5             # so many places of one kind have a sentence each


def _shade_tile(source, rows, size=(304, 226)):
    """The source, small, with the numbered shade beside the thing: green goes with it, yellow stays."""
    import numpy as np
    from PIL import Image, ImageDraw

    rgb = np.asarray(source.convert("RGB")).astype(np.float32)
    for row in rows:
        rgb[row["mask"]] = .5 * rgb[row["mask"]] + .5 * np.array((40, 230, 70) if row["goes"] else (255, 220, 40))
    tile = Image.fromarray(rgb.astype(np.uint8)).convert("RGBA")
    tile.thumbnail(size)
    draw, scale = ImageDraw.Draw(tile), tile.width / source.width
    for row in rows:                                    # on the part, not in the middle of its box
        ys, xs = np.nonzero(row["mask"])
        k = len(ys) // 2
        draw.text((xs[k] * scale, ys[k] * scale), row["mark"], fill="white", anchor="mm", stroke_width=2, stroke_fill="black")
    return tile


def _draft_base_answers(source, target, result, stays, dest, *, pixel_art):
    """Pair each drawing with a draft-base answer at the edit boundary."""
    import numpy as np
    from PIL import Image

    import layer_fill_shared
    import removal_alike
    import removal_base

    original = result["candidates"]
    if target is None or not target.any():
        return original, {}, [], _retry_removal(original)
    shape = target.shape
    source_rgb = np.asarray(source.convert("RGB"))
    _, _, _, neighbours, _ = layer_fill_shared._resolve_region_specs(stays, shape, role="stays", return_items=True)
    # Preserve measured named outlines on CPU-only rejoins too.
    if not neighbours and (dest / "stays_items.json").is_file():
        neighbours, _ = layer_fill_shared._load_region_items(result, dest, "stays", shape)
    shade, unsure = layer_fill_shared.measured_shade(result, shape)
    removal = target | (shade & ~unsure)
    _, go_boxes = layer_fill_shared._load_region_items(result, dest, "goes_too", shape)
    for go in go_boxes:
        x0, y0, x1, y1 = go["box"]
        removal[max(0, y0):y1, max(0, x0):x1] = True
    if (dest / "goes_too_mask.png").is_file():
        with Image.open(dest / "goes_too_mask.png") as image:
            removal |= np.asarray(image.convert("L")) >= 128
    protect_file = dest / "protect_mask.png"
    protected = layer_fill_shared._as_mask_bool(protect_file, shape) if protect_file.is_file() else None
    if any(place.get("answer") for place in result.get("places") or ()):
        folder = result.get("_stage_dir")
        kept, taken = layer_fill_shared.answered_paint(result, [folder] if folder else [], shape)
        removal |= taken & ~kept
        protected = kept if protected is None else protected | kept
    flecks = np.zeros(shape, bool)
    if (folder := result.get("_stage_dir")) and any(place.get("alike") for place in result.get("places") or ()):
        flecks = layer_fill_shared.alike_paint(folder, result["places"], shape)
        removal |= flecks if protected is None else flecks & ~protected
    source_boxes = removal_base._body_boxes(source_rgb)
    contact_items = [*neighbours]
    for kind, (x0, y0, x1, y1) in source_boxes:
        mask = np.zeros(shape, bool)
        mask[y0:y1, x0:x1] = True
        if (mask & target).sum() < .25 * mask.sum() and not any((mask & other).sum() > mask.sum() / 2 for _, other in neighbours):
            contact_items.append((f"{kind} at {[x0, y0, x1, y1]}", mask))
    contacts = removal_base.contact(target, contact_items, shade)
    paired, partners, retries = [], {}, []
    for row in original:
        cid = row["id"]
        # Tight and connected source joins can point to the same drawing.
        if row.get("join_variant") == "tight" or not row.get("raw_path"):
            paired.append({**row, "base": "source", "raw_draft": cid.removesuffix("_tight_join")})
            continue
        draft_id = cid + "_draft_base"
        composed, alpha, facts = removal_base.compose(
            source_rgb, row, target, removal, neighbours, source_boxes, pixel_art=pixel_art, protected=protected,
        )
        if flecks.any():
            keep_flecks = layer_fill_shared._loss_exclusions(shape, protected, *(mask for _, mask in neighbours))
            composed, more = removal_alike.clear(composed, source_rgb, flecks, keep=keep_flecks)
            alpha = np.where(more, 255, alpha).astype(np.uint8)
        for number, place in enumerate(facts["places"], 1):
            place["number"] = number
            mark = f"F{number}" if place["kind"] != "missing" else f"M{number}"
            place["mark"] = mark
            if place["kind"] == "missing":
                name = place.get("name", "a source thing")
                suffix = " The far source restores it here." if place["kept"] else " Check the source-base answer."
                place["say"] = f"{draft_id} {mark} {place['box']}: the draft may have lost {name}.{suffix}"
            else:
                place["say"] = (f"{draft_id} {mark} {list(place['box'])}: {place['kind']} {place['reason']}; "
                                "this answer keeps the draft paint there.")
                if place["kind"] == "hand" and place["reason"] == "touches the removal":
                    place["ask_pose"] = True
                    place["say"] += " In prompt, say whether the hand stays raised in empty air or the arm comes down."
        lifted = removal if protected is None else removal & ~protected
        draft = {**row, "id": draft_id, "base": "draft", "raw_draft": cid,
                 "image": composed, "mask": alpha, "removed_mask": lifted.astype(np.uint8) * 255,
                 "composite": {}, "base_details": facts, "findings": {"raw_target": facts["raw_target"]},
                 "notes": [place["say"] for place in facts["places"]], "issues": [],
                 "passed": None}
        source_answer = {**row, "base": "source", "raw_draft": cid}
        paired.extend((draft, source_answer) if contacts else (source_answer, draft))
        partners[cid] = draft_id
        old = facts["raw_target"]
        retries.append({**row, "notes": ["leftover_piece"] if old.get("gone") is False else [],
                        "findings": {"thing_gone": old}})
    draw_order = {cid: n for n, cid in enumerate(dict.fromkeys(
        row["id"].removesuffix("_tight_join") for row in original
    ))}
    if contacts:
        # A tight source join can rank ahead of the connected join internally.
        # Keep it after both regular answers for that drawing on a group sheet.
        paired.sort(key=lambda row: (
            draw_order[row["raw_draft"]],
            row["base"] != "draft",
            row.get("join_variant") == "tight",
        ))
    return paired, partners if contacts else {}, contacts, _retry_removal(retries)


def _ordered(step, source, target, result, dec, preferred, outlines, dest, label):
    """(candidates with the one to offer first in front, the decision, the neighbours that the drawings lost, a line on the order).

    The lost neighbours get numbers of their own among the places of `result`."""
    import numpy as np

    import layer_fill_shared
    import removal_answers

    candidates = result["candidates"]
    proposed = dec["proposal"]
    if proposed and (partner := preferred.get(proposed.removesuffix("_tight_join"))):
        proposed, dec = partner, {**dec, "proposal": partner, "reason": None}
    if target is None or not target.any():
        return candidates, dec, [], None
    rgb = np.asarray(source.convert("RGB"))
    shade, unsure = layer_fill_shared.measured_shade(result, target.shape)
    gone_too = [mask for name in ("goes_too_mask.png",) if (dest / name).is_file()
                for mask in [layer_fill_shared._as_mask_bool(dest / name, target.shape)]]
    if folder := result.get("_stage_dir"):
        gone_too.append(layer_fill_shared.alike_paint(folder, result.get("places") or (), target.shape))
    removed = np.logical_or.reduce([target, shade & ~unsure, *gone_too])
    plates, lost = removal_answers.lost(rgb, candidates, removal_answers.neighbours(outlines, dest, removed, target.shape, label), removed,
                                        pixel_art=result.get("style_mode") == "pixel_art")
    for row in candidates:
        image = row["image"] if row.get("image") is not None else layer_fill_shared.pick_candidate(result, row["id"], source=source)["image"]
        image = np.asarray(image)[..., :3]
        row["leaves"] = removal_answers.leaves(rgb, image, removed)
        row["without"] = [f"{one['name']} at {one['box']}" for one in lost if row["raw_draft"] in one["drawings"]
                          and removal_answers.gone_here(rgb, image, plates[row["raw_draft"]], one)]
    first, note = removal_answers.first(candidates, proposed)
    if note:
        dec = {**dec, "proposal": first}
    if first and step.get("pick") is None:
        candidates = sorted(candidates, key=lambda row: row["id"] != first)
    # A neighbour that one drawing lost and the first answer has is no question.
    here = next((row["without"] for row in candidates if row["id"] == first), ())
    lost = [one for one in lost if one["every"] or f"{one['name']} at {one['box']}" in here]
    places = result.get("places") or []
    given = max([row["number"] for row in places if row["mark"][0] == "P"] + [(result.get("numbers_given") or {}).get("P", 0)], default=0)
    kept = []
    for one in lost:
        same = next((row for row in places if row["mark"][0] == "P" and not row.get("alike") and removal_answers._share(row["box"], one["box"]) >= .6), None)
        if same is not None:
            if same.get("answer"):
                continue                                # the caller has said what becomes of it
            one["mark"] = same["mark"]
        else:
            given += 1
            one["mark"] = f"P{given}"
            mask = one["mask"] if one["mask"] is not None else layer_fill_shared._loss_exclusions(target.shape, boxes=[one])
            if folder:
                layer_fill_shared._save_optional_mask(Path(folder) / f"place_P{given}.png", mask)
            goes, keeps = layer_fill_shared._answers("P", [{"number": given}])
            same = {"mark": one["mark"], "number": given, "name": one["name"], "box": one["box"], "boxes": [one["box"]],
                    "drafts": [row["id"] for row in candidates if row.get("raw_draft") in one["drawings"]],
                    "say": f"{one['mark']} {one['box']}: {one['name']} is gone in {'every drawing' if one['every'] else ', '.join(one['drawings'])}. "
                           f"If it stays, write {keeps} on rejoin; if it goes too, write {goes}."}
            places.append(same)
        same["neighbour"], same["in_every_drawing"] = True, one["every"]
        kept.append(one)
    if kept:
        result["places"] = places
        result["numbers_given"] = {**(result.get("numbers_given") or {}), "P": given}
    return candidates, dec, kept, note


def _question_tiles(source, result, first, dest, most=3):
    """The unanswered places as pictures, saved beside the sheet; the first ones also stand on it."""
    import numpy as np

    import layer_fill_shared
    import removal_answers
    import removal_base

    asked = sorted((row for row in result.get("places") or () if row["mark"][0] == "P" and not row.get("answer")),
                   key=lambda row: (not row.get("alike"), not row.get("in_every_drawing"), not row.get("neighbour"), row["number"]))
    drawn = {row["raw_draft"]: row for row in result["candidates"] if row.get("base") == "draft"}
    if not asked or not drawn:
        return []
    rgb = np.asarray(source.convert("RGB"))
    answer = np.asarray(layer_fill_shared.pick_candidate(result, first, source=source)["image"])[..., :3]
    raw = next(row["raw_draft"] for row in result["candidates"] if row["id"] == first)
    plates, tiles = {}, []
    for place in asked[:8]:
        names = [name.removesuffix("_draft_base").removesuffix("_tight_join") for name in place.get("drafts") or ()]
        name = raw if raw in names or not names or names[0] not in drawn else names[0]
        if name not in drawn:
            continue
        if name not in plates:
            plates[name] = removal_base._load_plate(rgb, drawn[name], False)[0]
        path = dest / "questions" / f"{place['mark']}.png"
        tile = removal_answers.question(rgb, plates[name], answer, place["box"], path)
        place["picture"] = path.relative_to(dest).as_posix()
        if len(tiles) < most:
            tiles.append((place, tile.convert("RGBA")))
    return tiles[::-1]


def _source_digest(source):
    digest = hashlib.sha256(f"{source.width}x{source.height}:".encode())
    digest.update(source.tobytes())
    return digest.hexdigest()


_PLAIN_NOTES = {
    "visible_band": "a visible seam band along the join",
    "smooth_band": "a smooth seam band along the join",
    "changed_outside": "pixels changed outside the removed area",
    "changed_outside_removed": "staying paint was redrawn outside the removed area",
    "leftover_piece": "a leftover piece of the removed thing",
    "leftover_outline": "a leftover outline edge",
    "far_change_taken": "changes far from the target were included",
    "new_colours": "new colours not seen around the gap",
    "join_not_fit": "the seam did not blend cleanly",
    "neighbour_lost": "a nearby staying object lost pixels",
}


def _plain_reason(text):
    return re.sub(r"\w+", lambda word: _PLAIN_NOTES.get(word[0], word[0]), str(text))


def run(step, dest, source, source_path, target, target_info, protect, *, priority=3, resolve=None):
    import shutil

    import numpy as np
    from PIL import Image, ImageDraw

    import layer_fill_shared

    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported removal finding {type(value).__name__}")

    doc, base = _load_saved_report(step.get("rejoin") or step.get("outlines_from"), resolve=resolve)
    picked_provenance = {}
    if step.get("rejoin") and (doc or {}).get("op") in ("add", "replace") and doc.get("candidates"):
        import edit_drafts

        _load_saved_report(step["rejoin"], resolve=resolve, source_digest=_source_digest(source))
        candidate, picked_report = _rejoin_pick(step, doc, base)
        if candidate is not None:
            if candidate.get("engine"):
                picked_provenance["edit_model"] = candidate["engine"]
            if candidate.get("seed") is not None:
                picked_provenance["seed"] = candidate["seed"]
            if doc.get("licences"):
                picked_provenance["licences"] = doc["licences"]
            elif candidate.get("engine"):
                try:
                    picked_provenance["licences"] = removal_drafts.licences([candidate["engine"]])
                except ValueError:
                    pass
        answers_given = any(key in step for key in _PICK_ANSWERS)
        if "pick" in step and not answers_given:
            if note := candidate.get("needs_answer"):
                from whole_edit import NeedsEditAnswer

                raise NeedsEditAnswer(f"{candidate['id']} needs an outline answer. {note}")
            edit_drafts.select(base, dest, doc, candidate)
            return dest / "pass-01.png"
        if picked_report is not None:
            rejoin_arg = step["rejoin"]
            base_resolve = resolve or (lambda value: value)
            resolve = lambda value: picked_report if value == rejoin_arg else base_resolve(value)
            doc, base = _load_saved_report(rejoin_arg, resolve=resolve)
    step, answers, outlines = _place_answers(step, doc, base)
    if answers and doc is None:
        raise ValueError(f"The sheet {step.get('rejoin')} is no longer there, so {', '.join(answers)} name nothing. Draw it again and answer on the new sheet.")
    dest.mkdir(parents=True, exist_ok=True)
    behind = " ".join(str(step.get("behind") or "").split())
    seed = step.get("seed", 17)

    source_digest = _source_digest(source)
    target, target_info, stays_spec, goes_too_spec, stay_previews, go_previews, touching_parts, prep_notes = (
        resolve_outlines(
            step, source_path, source.size, dest,
            resolve=resolve, priority=priority, pre_target=target, pre_target_info=target_info, source_digest=source_digest, answers=answers,
        )
    )
    for spec in [spec for spec in stays_spec or () if isinstance(spec, dict) and spec.get("place")]:
        if spec.get("mask"):
            outlines[spec["place"]] = spec["mask"]
        stays_spec = [one for one in stays_spec if one is not spec] or None
    all_outlines = (target_info or {}).pop("_all_outlines", []) if isinstance(target_info, dict) else []
    used_outlines = (
        (target_info or {}).pop("_used_outlines", {"target": None, "stays": [], "goes_too": []})
        if isinstance(target_info, dict)
        else {"target": None, "stays": [], "goes_too": []}
    )
    label = (
        (target_info or {}).get("label")
        if _parse_outline_number(step.get("element")) is not None
        else (step.get("element") or (target_info or {}).get("label") or "marked thing")
    )

    ambiguous_box = bool((target_info or {}).get("multiple_in_box") and not step.get("box_choice") and not step.get("rejoin"))
    ambiguous_element = bool((target_info or {}).get("multiple_instances") and not step.get("rejoin"))
    if step.get("outline_only") or ambiguous_box or ambiguous_element:
        has_any_outline = bool(all_outlines or stay_previews or go_previews or step.get("operation") == "add")
        if (target is None or not np.any(target)) and not (step.get("outline_only") and has_any_outline):
            raise ValueError("outline_only needs a target via element, box, or remove_target.")
        outline_mask = (
            np.asarray(target, dtype=bool)
            if (target is not None and np.any(target))
            else np.zeros((source.height, source.width), dtype=bool)
        )
        Image.fromarray(outline_mask.astype(np.uint8) * 255).save(dest / "target.png")
        preview = _draw_outline_preview(
            source, outline_mask, target_info,
            stays_items=stay_previews, goes_items=go_previews, prep_notes=prep_notes,
            all_outlines=all_outlines, used_outlines=used_outlines, outlines_base=dest,
        )
        preview_path = dest / "outline-preview.png"
        preview.save(preview_path)
        stale_pass = dest / "pass-01.png"
        if stale_pass.exists():
            stale_pass.unlink()
        warnings = list(prep_notes)
        if (target_info or {}).get("note") == "box_outline_not_found":
            warnings.append(
                "SAM 3 found no outline inside the box; kept the raw rectangle. Pass a point, another element word, "
                "or box_mode='rectangle' if the rectangle was intended."
            )
        if ambiguous_box or ambiguous_element:
            listed = ", ".join(f"#{c['number']} {c['box']}" for c in ((target_info or {}).get("box_candidates") or ()))
            kind_txt = "in box" if ambiguous_box else f"for {label!r}"
            warnings.append(
                f"Multiple things found {kind_txt} ({listed}); no draft was rendered. "
                "Use outlines_from with the outline number (#N), box_choice, or points to pick one, or say both or all the in `element` to take every one."
            )
        if (target_info or {}).get("extends_outside_box"):
            warnings.append(
                f"The found outline reaches {target_info.get('outside_box_pixels', 0)} px outside the box (shown in orange)."
            )
        facts = {
            "status": (
                "choose from outlines"
                if ((ambiguous_box or ambiguous_element) and not step.get("outline_only"))
                else "outline only"
            ),
            "proposal": None,
            "source_digest": source_digest,
            "outline_only": bool(step.get("outline_only")),
            "needs_box_choice": ambiguous_box,
            "needs_choice": bool(ambiguous_box or ambiguous_element),
            "label": label,
            "target_mask": "target.png",
            "preview": "outline-preview.png",
            "target": target_info,
            "outlines": all_outlines,
            "used_outlines": used_outlines,
            "touching_parts": touching_parts,
            "warnings": warnings,
        }
        metadata = json.dumps(facts, indent=2, default=scalar) + "\n"
        (dest / "removal.json").write_text(metadata, encoding="utf-8")
        (dest / "changes.json").write_text(metadata, encoding="utf-8")
        return preview_path

    stays_supplied = ("stays" in step or "neighbours" in step)
    picked_choice = step.get("pick")
    if step.get("rejoin") and picked_choice is not None and str(picked_choice).isdigit() and doc:
        picked_choice = next(
            (row["id"] for row in doc.get("candidates", ()) if row.get("number") == int(picked_choice)),
            picked_choice,
        )
    if step.get("rejoin"):
        rejoin_ref = resolve(step["rejoin"]) if resolve is not None else step["rejoin"]
        rp = Path(rejoin_ref)
        prev_dir = rp.parent if rp.is_file() else rp
        if (prev_dir / "raw_edit.png").is_file() and not (prev_dir / "removal.json").is_file():
            from PIL import ImageChops
            import whole_edit

            dest.mkdir(parents=True, exist_ok=True)
            with Image.open(prev_dir / "raw_edit.png") as raw_im:
                edited_rgba = raw_im.convert("RGBA")
            prev_meta = json.loads((prev_dir / "changes.json").read_text(encoding="utf-8")) if (prev_dir / "changes.json").is_file() else {}
            op = step.get("operation") or prev_meta.get("op") or "edit"
            hw = (source.size[1], source.size[0])
            _, nb_alpha, nb_names, _, _ = layer_fill_shared._resolve_region_specs(
                stays_spec, hw, role="stays", return_items=True,
            )
            go_mask, _, go_names, _, go_boxes, _ = layer_fill_shared._resolve_region_specs(
                goes_too_spec, hw, role="goes_too", return_items=True, return_boxes=True,
            )
            source_go = go_mask.copy() if go_mask is not None else np.zeros(hw, dtype=bool)
            if (prev_dir / "source_goes_too_mask.png").is_file():
                with Image.open(prev_dir / "source_goes_too_mask.png") as saved:
                    source_go |= np.asarray(saved.convert("L").resize(source.size, Image.Resampling.NEAREST)) >= 128
            Image.fromarray(source_go.astype(np.uint8) * 255, "L").save(dest / "source_goes_too_mask.png")
            # Carry forward saved neighbours only when caller did not supply new stays; explicit stays replace old ones.
            if not stays_supplied and (prev_dir / "neighbours_mask.png").is_file():
                prev_nb = np.asarray(Image.open(prev_dir / "neighbours_mask.png").convert("L").resize(source.size, Image.Resampling.NEAREST), dtype=np.float32) / 255.0
                nb_alpha = prev_nb if nb_alpha is None else np.maximum(prev_nb, nb_alpha)
            if (prev_dir / "goes_too_mask.png").is_file():
                prev_go = np.asarray(Image.open(prev_dir / "goes_too_mask.png").convert("L").resize(source.size, Image.Resampling.NEAREST), dtype=np.uint8) >= 128
                go_mask = prev_go if go_mask is None else (prev_go | go_mask)
            go_boxes = layer_fill_shared._merge_boxes(go_boxes, prev_meta.get("goes_too_boxes"))
            tmask = target if target is not None else (
                (np.asarray(Image.open(prev_dir / "target_mask.png").convert("L").resize(source.size, Image.Resampling.NEAREST)) >= 128)
                if (prev_dir / "target_mask.png").is_file() else None
            )
            dmask = (
                (np.asarray(Image.open(prev_dir / "draft_mask.png").convert("L").resize(source.size, Image.Resampling.NEAREST)) >= 128)
                if (prev_dir / "draft_mask.png").is_file() else None
            )
            dmeta = prev_meta.get("draft_target")
            draft_base = prev_dir
            if not stays_supplied:
                nb_names = list(dict.fromkeys([*(prev_meta.get("neighbours_used") or ()), *nb_names]))
            go_names = list(dict.fromkeys([*(prev_meta.get("goes_too_used") or ()), *go_names]))
            raw_saved_path = dest / "raw_edit.png"
            edited_rgba.save(raw_saved_path)
            rj_draft_el = step.get("new_element") or (step.get("element") if op == "add" else None)
            explicit_draft = step.get("draft_mask")
            explicit_choice = _saved_draft_choice(step, dmeta or {})
            rj_pixel_art = step.get("pixel_art", prev_meta.get("pixel_art_requested"))
            if explicit_draft:
                with Image.open(resolve(explicit_draft) if resolve else explicit_draft) as marked:
                    if marked.size != source.size:
                        raise ValueError("draft_mask must match the source picture's size.")
                    dmask = np.asarray(marked.convert("L")) >= 128
                if not dmask.any():
                    raise ValueError("draft_mask must mark the new thing in raw_edit.png.")
                dmeta = {
                    "source": "caller_mask", "found": True, "label": rj_draft_el or (dmeta or {}).get("label"),
                    "box_candidates": (dmeta or {}).get("box_candidates") or (dmeta or {}).get("candidates"),
                }
            elif explicit_choice is not None:
                dmask, dmeta = whole_edit.resolve_saved_draft_choice(
                    prev_dir, prev_meta, explicit_choice, source.size, pixel_art=rj_pixel_art,
                )
            saved_reg_names = _saved_outline_names(
                _load_saved_outlines(step.get("outlines_from") or step["rejoin"], resolve=resolve)[0]
            )
            draft_go_queries = whole_edit._extract_goes_too_queries(
                step.get("goes_too"), resolve=resolve, saved_region_names=saved_reg_names,
            )
            saved_draft_ok = _rejoin_has_saved_draft(step, prev_meta, prev_dir)
            want_draft_search = (
                not explicit_draft
                and explicit_choice is None
                and not saved_draft_ok
                and bool(rj_draft_el or _draft_rejoin_hint(step, prev_meta, prev_dir))
            )
            if want_draft_search or draft_go_queries:
                found_dmask, found_dmeta, found_dgo = whole_edit.resolve_draft_outlines(
                    [(dest, raw_saved_path)],
                    source.size,
                    draft_element=rj_draft_el if want_draft_search else None,
                    box=step.get("box") if want_draft_search else None,
                    points=step.get("points") if want_draft_search else None,
                    negative_points=step.get("negative_points") if want_draft_search else None,
                    box_mode=step.get("box_mode"),
                    box_choice=step.get("box_choice"),
                    goes_too=step.get("goes_too") if draft_go_queries else None,
                    saved_region_names=saved_reg_names,
                    op=op,
                    spatial_hints=step.get("spatial_hints", prev_meta.get("spatial_hints")),
                    pixel_art=rj_pixel_art,
                    priority=priority,
                    resolve=resolve,
                )[0]
                if found_dmask is not None:
                    dmask = found_dmask
                    dmeta = found_dmeta
                    draft_base = dest
                elif found_dmeta is not None:
                    dmask = None
                    dmeta = found_dmeta
                    draft_base = dest
                if found_dgo is not None:
                    if nb_alpha is not None:
                        found_dgo = found_dgo & (nb_alpha < 0.5)
                    go_mask = found_dgo if go_mask is None else (go_mask | found_dgo)
            if (prev_dir / "protect_mask.png").is_file():
                with Image.open(prev_dir / "protect_mask.png") as saved:
                    if saved.size != source.size:
                        raise ValueError("Saved protect mask must match the source picture's size.")
                    prior_protect = saved.convert("L")
                protect = prior_protect if protect is None else ImageChops.lighter(prior_protect, protect.convert("L"))
            if protect is not None:
                protect.save(dest / "protect_mask.png")
            prot_bool = (np.asarray(protect, dtype=np.uint8) >= 128) if protect is not None else None
            go_mask, nb_alpha, _, _, ov_note = layer_fill_shared.resolve_stay_go_overlap(
                go_mask, nb_alpha, protect=prot_bool,
            )
            if ov_note:
                prep_notes.append(ov_note)
            if nb_alpha is not None:
                Image.fromarray(np.clip(np.rint(nb_alpha * 255.0), 0, 255).astype(np.uint8), "L").save(dest / "neighbours_mask.png")
            if go_mask is not None:
                Image.fromarray(go_mask.astype(np.uint8) * 255, "L").save(dest / "goes_too_mask.png")
            if tmask is not None:
                Image.fromarray(tmask.astype(np.uint8) * 255, "L").save(dest / "target_mask.png")
            if dmask is not None:
                Image.fromarray(dmask.astype(np.uint8) * 255, "L").save(dest / "draft_mask.png")
            dmeta = whole_edit.carry_draft_candidates(dmeta, draft_base, dest)
            out_im, soft_m, report = whole_edit.join_edit(
                source, edited_rgba, protect=protect, neighbours=nb_alpha, goes_too=go_mask,
                goes_too_boxes=go_boxes, source_goes_too=source_go,
                target_mask=tmask, draft_mask=dmask, draft_meta=dmeta,
                draft_base_dir=dest,
                target_label=(
                    (prev_meta.get("target") or {}).get("label") if target is None else label
                ),
                new_thing_missing=bool(dmeta is not None and dmeta.get("found") is False),
                new_thing_label=(dmeta.get("label") if isinstance(dmeta, dict) else rj_draft_el),
                op=op,
                spatial_hints=step.get("spatial_hints", prev_meta.get("spatial_hints")),
                pixel_art=rj_pixel_art,
                seam=seam_option.resolved(step, resolve or (lambda p: p)), settled=True,
                search_box=step.get("box"),
                return_draft_mask=True,
            )
            found_dmask = report.pop("_draft_mask", None)
            if found_dmask is not None and dmask is None:
                Image.fromarray(found_dmask.astype(np.uint8) * 255, "L").save(dest / "draft_mask.png")
            for key in ("edit_model", "seed", "licences"):
                if key in picked_provenance:
                    report[key] = picked_provenance[key]
                elif key in prev_meta and prev_meta[key] is not None:
                    report[key] = prev_meta[key]
            if dmeta is not None:
                report["draft_target"] = dmeta
            report["target"] = target_info if target is not None else prev_meta.get("target") or target_info
            if target is None and (outline_file := (report["target"] or {}).get("outline_mask")):
                saved_outline = prev_dir / Path(outline_file).name
                if saved_outline.is_file():
                    shutil.copyfile(saved_outline, dest / saved_outline.name)
            join_removed = report.pop("_removed_mask", None)
            if join_removed is not None:
                Image.fromarray(np.asarray(join_removed, dtype=np.uint8), "L").save(dest / "removed.png")
                removed_file = "removed.png"
            else:
                removed_file = _write_removed_mask(dest, target_mask=tmask, goes_too_mask=go_mask, stays_mask=(nb_alpha >= 0.5) if nb_alpha is not None else None)
            tight_im = report.pop("_tight_image", None)
            tight_rem = report.pop("_tight_removed_mask", None)
            if tight_im is not None:
                tight_im.save(dest / "tight_join.png")
                if tight_rem is not None:
                    Image.fromarray(np.asarray(tight_rem, dtype=np.uint8), "L").save(dest / "tight_join-removed.png")
            conn_im = report.pop("_connected_image", None)
            conn_rem = report.pop("_connected_removed_mask", None)
            if conn_im is not None:
                conn_im.save(dest / "connected_join.png")
                if conn_rem is not None:
                    Image.fromarray(np.asarray(conn_rem, dtype=np.uint8), "L").save(dest / "connected_join-removed.png")
            conn_ov = report.pop("_connected_extra_overlay", None)
            if conn_ov is not None:
                conn_ov.save(dest / "connected_extra_overlay.png")
            sheet_im = report.pop("_sheet_image", None)
            if sheet_im is not None:
                sheet_im.save(dest / "sheet.png")
            if nb_names:
                report["neighbours_used"] = nb_names
            if go_names:
                report["goes_too_used"] = go_names
            if go_boxes:
                report["goes_too_boxes"] = go_boxes
            if op == "remove":
                report["join_revision"] = layer_fill_shared.REMOVAL_JOIN_REVISION
                if prev_meta.get("join_revision") != layer_fill_shared.REMOVAL_JOIN_REVISION:
                    prep_notes.append(layer_fill_shared.OLDER_REMOVAL_REJOIN)
            if prep_notes:
                report["warnings"] = list(dict.fromkeys([*prep_notes, *(report.get("warnings") or ())]))
            report["source_digest"] = source_digest
            if all_outlines:
                report["outlines"] = all_outlines
            report["used_outlines"] = used_outlines
            whole_edit.persist_taken_changes(report, dest)
            report["rejoined_from"] = str(prev_dir)
            if removed_file:
                report["removed_mask"] = removed_file
            primary = dest / "pass-01.png"
            out_im.save(primary)
            soft_m.save(dest / "mask.png")
            (dest / "changes.json").write_text(json.dumps(report, indent=2, default=scalar) + "\n", encoding="utf-8")
            if note := report.get("needs_answer"):
                raise whole_edit.NeedsEditAnswer(note)
            return primary
        if step.get("draft_mask"):
            raise ValueError("draft_mask is for a saved add or replace draft, not a removal.")
        result = layer_fill_shared.rejoin_behind(
            rejoin_ref,
            source=source,
            thing_mask=target,
            thing_name=label if step.get("element") is not None else None,
            protect=protect,
            pixel_art=step.get("pixel_art"),
            stays=(stays_spec or []) if stays_supplied else None,
            also_stays=None if stays_supplied else stays_spec,
            goes_too=goes_too_spec,
            stage=dest / "fill",
            include_unfit=True, confirmed_remove=True, redraw=step.get("redraw"), priority=priority, answers=answers, outlines=outlines,
            choose=picked_choice if isinstance(picked_choice, str) and picked_choice.endswith("_tight_join") else None,
        )
    else:
        if target is None or not np.any(target):
            raise ValueError("Mark the thing to remove with element, box, or remove_target.")
        if _parse_outline_number(step.get("remove_target")) is not None and not _own_name(label):
            raise ValueError(f"The outline {step['remove_target']} has no name of its own. Write the name of the thing in `element`.")
        dest.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(target, dtype=np.uint8) * 255).save(dest / "target.png")
        result = layer_fill_shared.fill_behind(
            source, target, label, behind=behind, remove_belongs=step.get("remove_belongs"),
            protect=protect, pixel_art=step.get("pixel_art"), neighbours=stays_spec, goes_too=goes_too_spec,
            seeds=(seed, (seed + 1) % (2**63)), stage=dest / "fill",
            extra_words=None, priority=priority,
            include_unfit=True, confirmed_remove=True, edit_model=edit_model(step), drafts=asks(step),
            show_target=step.get("show_target", "both"), answers=answers, outlines=outlines,
        )
    candidates = result["candidates"]
    if not candidates:
        raise RuntimeError(" ".join([result["reason"] or "No removal draft was rendered.",
                                     *removal_drafts.failed_notes(result.get("failed_drafts") if step.get("rejoin") else None)]))
    if target is not None and np.any(target):
        Image.fromarray(np.asarray(target, dtype=np.uint8) * 255).save(dest / "target.png")
    elif found := result.get("_outline_path") or result.get("_thing_mask_path"):
        shutil.copyfile(found, dest / "target.png")
    saved_masks = {}
    for res_key, out_name in (
        ("_neighbours_mask_path", "neighbours_mask.png"),
        ("_goes_too_mask_path", "goes_too_mask.png"),
        ("_protect_mask_path", "protect_mask.png"),
        ("_stays_items_path", "stays_items.json"),
        ("_goes_too_items_path", "goes_too_items.json"),
    ):
        if result.get(res_key) and Path(result[res_key]).is_file():
            shutil.copyfile(result[res_key], dest / out_name)
            if out_name.endswith(".png"):
                saved_masks[out_name[:-4]] = out_name
            else:
                saved_masks[out_name[:-5] + "_file"] = out_name
    source_candidates = candidates
    outline_mask = layer_fill_shared._as_mask_bool(dest / "target.png", (source.height, source.width)) if (dest / "target.png").is_file() else None
    candidates, preferred, group_contacts, retry = _draft_base_answers(
        source, outline_mask, result, stays_spec, dest, pixel_art=result.get("style_mode") == "pixel_art",
    )
    result = {**result, "candidates": candidates}
    dec = layer_fill_shared.unattended_decision(source_candidates, show_target=result.get("showing_mode"))
    candidates, dec, lost, order_note = _ordered(step, source, outline_mask, result, dec, preferred, all_outlines, dest, label)
    result = {**result, "candidates": candidates}
    alpha = source.getchannel("A")
    candidates_dir = dest / "candidates"
    candidates_dir.mkdir(exist_ok=True)
    rows = []
    tiles = []
    chosen_masks = {}
    draft_places = {}
    for number, candidate in enumerate(candidates, 1):
        item_id = candidate["id"]
        file = candidates_dir / f"{item_id}.png"
        chosen = layer_fill_shared.pick_candidate(result, item_id, source=source)
        image = Image.fromarray(chosen["image"]).convert("RGBA")
        image.putalpha(alpha)
        image.save(file)
        chosen_masks[item_id] = chosen["mask"]
        Image.fromarray(chosen["mask"]).save(candidates_dir / f"{item_id}-mask.png")
        rem_file = candidates_dir / f"{item_id}-removed.png"
        Image.fromarray(np.asarray(chosen["removed_mask"], dtype=np.uint8), "L").save(rem_file)
        if raw_path := candidate.get("raw_path"):
            shutil.copyfile(raw_path, candidates_dir / f"{item_id}-raw.png")
        row = {k: v for k, v in candidate.items()
               if k not in ("image", "mask", "removed_mask", "matched_draft", "patch", "patch_mask", "patch_removed", "raw_path", "toned_path", "score")}
        row.update(number=number, image=file.relative_to(dest).as_posix(),
                   removed_mask=rem_file.relative_to(dest).as_posix())
        rows.append(row)
        composite = candidate.get("composite") or {}
        missing = composite.get("also_gone") or ()
        pasted = composite.get("pasted_back") or ()
        sheet_lines = {part["say"] for part in (*missing, *pasted, *(composite.get("specks") or ()))}
        draft_base = candidate.get("base") == "draft"
        faults = [] if draft_base else [issue.replace("_", " ") for issue in candidate["issues"] if issue not in sheet_lines]
        note = ", ".join(faults[:2])
        if composite.get("wide_change_taken"):
            note = " · ".join(filter(None, (note, "wide: true — start from tight + goes_too")))
        specks = composite.get("specks") or ()
        if missing or pasted or specks:
            image = image.copy()
            marks = ImageDraw.Draw(image)
            for mark, colour, parts, told in (("P", "#40ecff", missing, "also gone"), ("B", "#ffd440", pasted, "pasted back"), ("D", "#ff7a40", specks, "speck")):
                for part in parts:
                    x0, y0, x1, y1 = part["box"]
                    marks.rectangle((x0, y0, x1-1, y1-1), outline=colour, width=3)
                    marks.text((x0, y0), f"{mark}{part['number']}", fill="white", stroke_width=2, stroke_fill="black")
                if parts:
                    note = " · ".join(filter(None, (note, f"{told}: " + ", ".join(f"{mark}{part['number']}" for part in parts))))
        if base_places := (candidate.get("base_details") or {}).get("places"):
            draft_places[item_id] = base_places
            image = image.copy()
            marks = ImageDraw.Draw(image)
            for place in base_places:
                x0, y0, x1, y1 = place["box"]
                marks.rectangle((x0, y0, x1-1, y1-1), outline="#50e5ff", width=3)
                marks.text((x0, y0), place["mark"], fill="white", stroke_width=2, stroke_fill="black")
            note = "Check " + ", ".join(place["mark"] for place in base_places)
            if any(place.get("ask_pose") for place in base_places):
                note += " · Decide the kept hand's pose in prompt."
        way = f" ({candidate['way']})" if candidate.get("way") else ""
        by = f" {candidate['engine']}" if removal_drafts.told(candidates) else ""
        title = "Draft base" if draft_base else ("Source base (tight)" if candidate.get("join_variant") == "tight" else "Source base")
        tiles.append((f"{number}: {title} · {item_id}", image, " · ".join(filter(None, (note, way.strip(), by.strip())))))
    fill_items_dir = dest / "fill" / "region_items"
    if fill_items_dir.is_dir():
        dst_items_dir = dest / "region_items"
        dst_items_dir.mkdir(exist_ok=True)
        for p_item in fill_items_dir.iterdir():
            if p_item.is_file():
                shutil.copyfile(p_item, dst_items_dir / p_item.name)
    side_notes = []
    if step.get("body_side"):
        import draft_side

        if (first := draft_side.first_picture(source_path)) is None:
            side_notes = ["The body was not measured: body_side needs a draft of an earlier removal as input."]
        try:
            sides = first and draft_side.widths(first, {row["id"]: dest / row["image"] for row in rows}, dest / "_sides", priority=priority) or {}
        except (RuntimeError, OSError) as exc:          # the drafts are done, and this is only a note on them
            sides, side_notes = {}, [f"The body beside the limbs was not compared with the first picture: {str(exc)[:200]}"]
        for k, row in enumerate(rows):
            if side := sides.get(row["id"]):
                row["body_side"] = side
                label_k, image_k, note_k = tiles[k]
                tiles[k] = (label_k, image_k, " · ".join(filter(None, (note_k, f"body +{side['wider_px']}/-{side['narrower_px']} px"))))
    if picked_choice is not None:
        picked_cand = layer_fill_shared.pick_candidate(result, picked_choice, source=source)
        proposed_id = picked_cand["proposal"]
        preview_id = proposed_id
        dec = {**dec, "status": "ok", "review_state": "looked at", "proposal": proposed_id, "reason": None}
    else:
        proposed_id = dec["proposal"]
        preview_id = proposed_id or candidates[0]["id"]
    outline_mask = None
    if target is not None and np.any(target):
        outline_mask = np.asarray(target, dtype=bool)
    elif (dest / "target.png").is_file():
        with Image.open(dest / "target.png") as tm_im:
            outline_mask = np.asarray(tm_im.convert("L")) >= 128
    source_tile = _draw_outline_preview(
        source, outline_mask, target_info,
        stays_items=stay_previews, goes_items=go_previews, prep_notes=prep_notes,
        all_outlines=all_outlines, used_outlines=used_outlines, outlines_base=dest,
    )
    source_tile.save(dest / "outline-preview.png")
    t_src = str((target_info or {}).get("source") or "")
    src_note = (
        "outline from box" if t_src == "sam3_box"
        else "rectangle fallback (nothing found)" if t_src == "box_rectangle_fallback"
        else "box rectangle" if t_src == "box_rectangle"
        else "outline from word" if t_src in ("sam3_element", "sam3_auto")
        else "saved outline" if t_src == "outlines_from"
        else ""
    )
    taken_tile = None
    if outline_mask is not None and preview_id in chosen_masks:
        taken_rgb = layer_fill_shared.build_taken_overlay(
            np.asarray(source.convert("RGB"), dtype=np.uint8), outline_mask, chosen_masks[preview_id],
        )
        taken_tile = Image.fromarray(taken_rgb, "RGB").convert("RGBA")
    places = result.get("places") or []
    shade_rows = [{**row, "mask": layer_fill_shared.place_mask(dest / "fill", row["mark"], (source.height, source.width))} for row in places if row["mark"][0] == "S"]
    if shade_rows:
        tiles.insert(0, ("Shade beside it", _shade_tile(source, shade_rows), "green=goes with it, yellow=stays: a thing or a shadow?"))
    for place, tile in _question_tiles(source, result, preview_id, dest):
        tiles.insert(0, (f"{place['mark']}: stays or goes?", tile, "source | drawing | first answer"))
    if taken_tile is not None:
        tiles.insert(0, (f"Taken ({preview_id})", taken_tile, "magenta=thing, cyan=extra"))
    tiles.insert(0, ("Source", source_tile, src_note))
    sheet = removal_drafts.review_sheet(tiles)
    sheet_path = dest / "removal-sheet.png"
    removal_drafts.with_legend(sheet, candidates).save(sheet_path)
    raw = candidates_dir / f"{preview_id}-raw.png"
    shutil.copyfile(raw if raw.exists() else candidates_dir / f"{preview_id}.png", dest / "raw_edit.png")
    shutil.copyfile(candidates_dir / f"{preview_id}-mask.png", dest / "mask.png")
    rem_preview = candidates_dir / f"{preview_id}-removed.png"
    if rem_preview.is_file():
        shutil.copyfile(rem_preview, dest / "removed.png")
        saved_masks["removed_mask"] = "removed.png"
    elif removed_file := _write_removed_mask(dest):
        saved_masks["removed_mask"] = removed_file
    primary = dest / "pass-01.png"
    if proposed_id is not None:
        shutil.copyfile(candidates_dir / f"{proposed_id}.png", primary)
        return_path = primary
    else:
        if primary.exists():
            primary.unlink()
        return_path = sheet_path
    way = retry or _redraft_way(source_candidates)
    never = [one for one in lost if one["every"]]
    if "input" in step:
        way["command"] = _redraft_command(step, dest, way, result, used_outlines, label, keep=never, removed=outline_mask)
    warning = ("If every drawing takes the wrong thing, invents something, or redraws a kept part, draw anew. "
               "Save a boxed mend for a small fault in an otherwise good drawing.")
    warnings = [warning, "Look at both answers on removal-sheet.png, and check the kept faces, hands and tools."]
    if retry:
        warnings[0] = retry["message"] + " Draw anew from the original."
    if picked_choice is None:
        fields = way["fields"]
        words = ("Change prompt to name the thing by where it is and what it touches."
                 if way["different_words"] else
                 "In prompt, say what goes, what shows behind it and what stays.")
        warnings.insert(1, f'For a fresh draft use edit_model="{fields["edit_model"]}" ({way["licence"]}) '
                           f'and show_target="words". {words}')
        if way.get("command"):
            warnings.insert(2, way["command"])
    if never and picked_choice is None:
        names = ", ".join(f"{one['mark']} ({one['name']}) {one['box']}" for one in never[:6])
        warnings.insert(0, f"No drawing keeps {names}. The source base puts back what the source shows of it, so it may end in a cut where the removed "
                           "thing lay on it: look there at 200 %. If it is cut, draw anew with the command below, which names it.")
    if order_note and picked_choice is None:
        warnings.insert(0, order_note)
    warnings.extend(place["say"] for place in draft_places.get(preview_id, ()))
    for cid, found in draft_places.items():
        if cid != preview_id:
            warnings.extend(place["say"] for place in found if place["kind"] == "missing")
    warnings.extend(prep_notes)
    warnings.extend(side_notes)
    warnings.extend(result.get("region_notes") or ())
    warnings.extend(result.get("warnings") or ())
    if dec["reason"]:
        plain = _plain_reason(dec["reason"])
        if proposed_id is None:
            warnings.append(f"No draft proposed ({plain}). Open removal-sheet.png at 200% to compare all drafts or draw again.")
        else:
            warnings.append(f"{proposed_id} proposed with notes ({plain}). Open removal-sheet.png at 200% to compare all drafts before picking.")
    chosen = next(c for c in candidates if c["id"] == preview_id)
    joined = chosen.get("composite") or {}
    # What probably goes along comes first: it decides which draft is good. Of many small places the first ones are written out.
    # Before that the places of the draft that is taken: the others matter only to who takes another one.
    ours = {preview_id, preview_id.removesuffix("_draft_base").removesuffix("_tight_join")}
    for letter in "PBSD":
        asked = sorted((row for row in places if row["mark"][0] == letter and not row.get("answer") and row.get("drafts", True)),
                       key=lambda row: (not row.get("goes_along"), bool(row.get("drafts")) and not ours & set(row["drafts"])))
        warnings.extend(row["say"] for row in asked[:SPELLED])
        if more := asked[SPELLED:]:
            here = [row["mark"] for row in more if not row.get("drafts") or ours & set(row["drafts"])]
            rest = [row["mark"] for row in more if row["mark"] not in here]
            if here:
                warnings.append(f"{', '.join(here)}: smaller places of the same kind, answered in the same way. Each stands in `places` with its box.")
            if rest:
                warnings.append(f"{', '.join(rest)}: only in drafts other than {preview_id}. Answer them if you take one of those.")
    if told := [f"{row['mark']} {row['answer']}" for row in places if row.get("answer")]:
        warnings.append(f"Answered: {', '.join(told)}.")
    marker_notes = chosen.get("notes") or ()
    if layer_fill_shared._hole_colour(chosen):
        warnings.append(f"{preview_id} left flat hole-marker paint in the filled area; pick another draft on removal-sheet.png or redraw with show_target='words'.")
    elif "possible_hole_colour_remains" in marker_notes:
        warnings.append(f"Check {preview_id} on removal-sheet.png at 200% for flat paint resembling the hole marker; pick another draft if any shows.")
    elif "hole_colour_unverified" in marker_notes:
        warnings.append(f"The original hole marker for {preview_id} was unavailable to check; inspect the filled area at 200%.")
    if joined.get("wide_change_taken"):
        warnings.append(
            f"{preview_id} (wide: true) changed {joined.get('wide_change_share', 0.0):.0%} of the picture outside the target mask — "
            f"inspect the tight join (candidates/{preview_id}_tight_join.png) first and name any attached part or shadow in goes_too; "
            f"use {preview_id} only after checking every changed area."
        )
    if (outside_redrawn := (chosen.get("findings") or {}).get("outside_redrawn")) and outside_redrawn.get("ok") is False:
        warnings.append(
            f"{preview_id} redrew {outside_redrawn.get('share', 0.0):.1%} of the picture outside the target and numbered places "
            "(staying parts may have shifted). Compare against the original at 200% and add changed areas to `stays` if needed."
        )
    if joined.get("far_change_taken") or joined.get("wide_change_taken"):
        at = f" at {', '.join(str(list(b['box'])) for b in joined['far_change_boxes'][:3])}" if joined.get("far_change_boxes") else ""
        warnings.append(f"{preview_id} also changes the picture away from the thing{at}. Look there whether something else is gone; name what must stay in `stays`.")
    if (target_info or {}).get("note") == "box_outline_not_found":
        warnings.append(
            "SAM 3 found no outline inside the box; kept the raw rectangle. Pass a point, another element word, "
            "or box_mode='rectangle' if the rectangle was intended."
        )
    if (target_info or {}).get("multiple_in_box"):
        listed = ", ".join(f"#{c['number']} {c['box']}" for c in (target_info.get("box_candidates") or ()))
        warnings.append(f"Multiple things found in box ({listed}); pass box_choice or points to pick one.")
    if (target_info or {}).get("extends_outside_box"):
        warnings.append(f"The found outline reaches {target_info.get('outside_box_pixels', 0)} px outside the box.")
    if result.get("uncovered_drafts"):
        names = ", ".join(u["id"] for u in result["uncovered_drafts"])
        warnings.append(f"Saved draft(s) {names} do not cover all of goes_too or the target; render a wider draft.")
    warnings = list(dict.fromkeys(warnings))
    facts = {
        "status": dec["status"],
        "review_state": dec["review_state"],
        **({"reason": dec["reason"]} if dec["reason"] else {}),
        **({"pixel_art": result["pixel_art"]} if "pixel_art" in result else {}),
        "proposal": proposed_id,
        "source_digest": source_digest,
        "picture": str(Path(source_path).resolve()),
        "rejoined": bool(step.get("rejoin")),
        "join_revision": layer_fill_shared.REMOVAL_JOIN_REVISION,
        "label": result.get("_thing_name") or label,
        "behind": behind,
        "prompt_used": result["prompt_used"],
        "prompts_used": result.get("prompts_used", {"words": result["prompt_used"]}),
        "edit_model": result.get("edit_model"),
        **({"card": result["card"]} if result.get("card") else {}),
        "licences": _licences(candidates),
        "belongs_used": result["belongs_used"],
        "stays_used": result.get("stays_used", result.get("neighbours_used", [])),
        "neighbours_used": result.get("neighbours_used", []),
        "goes_too_used": result.get("goes_too_used", []),
        "outlines": all_outlines,
        "used_outlines": used_outlines,
        "touching_parts": touching_parts,
        "crop_box": result.get("crop_box"),
        **({"tight_skipped": result["tight_skipped"]} if result.get("tight_skipped") else {}),
        **({"neighbour_retry_seeds": result["neighbour_retry_seeds"]} if result.get("neighbour_retry_seeds") else {}),
        "preview": "outline-preview.png",
        "target_mask": "target.png" if (dest / "target.png").is_file() else None,
        **saved_masks,
        **({"uncovered_drafts": result["uncovered_drafts"]} if result.get("uncovered_drafts") else {}),
        **({"places": places} if places else {}),
        **({"numbers_given": result["numbers_given"]} if result.get("numbers_given") else {}),
        "candidates": rows,
        "showing_mode": result.get("showing_mode"),
        "errors": result.get("errors", {}),
        **({"failed_drafts": result["failed_drafts"]} if result.get("failed_drafts") else {}),
        "target": target_info,
        "sheet": "removal-sheet.png",
        "base_first": "draft" if group_contacts else "source",
        "group_contacts": group_contacts,
        **({"retry_removal": retry} if retry else {}),
        "warnings": warnings,
    }

    metadata = json.dumps(facts, indent=2, default=scalar) + "\n"
    (dest / "removal.json").write_text(metadata, encoding="utf-8")
    (dest / "changes.json").write_text(metadata, encoding="utf-8")
    return return_path


def _write_removed_mask(dest: Path, *, target_mask=None, goes_too_mask=None, stays_mask=None) -> str | None:
    """Save one combined binary mask (`removed.png`) for everything removed: (target union goes_too) minus stays."""
    import numpy as np
    from PIL import Image

    parts = []
    if target_mask is not None:
        parts.append(np.asarray(target_mask, dtype=bool))
    else:
        for name in ("target.png", "target_mask.png"):
            p = dest / name
            if p.is_file():
                with Image.open(p) as im:
                    parts.append(np.asarray(im.convert("L"), dtype=np.uint8) >= 128)
                break
    if goes_too_mask is not None:
        parts.append(np.asarray(goes_too_mask, dtype=bool))
    else:
        p = dest / "goes_too_mask.png"
        if p.is_file():
            with Image.open(p) as im:
                parts.append(np.asarray(im.convert("L"), dtype=np.uint8) >= 128)
    if not parts:
        return None
    shape = parts[0].shape
    combined = np.zeros(shape, dtype=bool)
    for part in parts:
        if part.shape != shape:
            part = np.asarray(
                Image.fromarray(part.astype(np.uint8) * 255, "L").resize(
                    (shape[1], shape[0]), Image.Resampling.NEAREST,
                ),
                dtype=np.uint8,
            ) >= 128
        combined |= part
    items_path = dest / "goes_too_items.json"
    if items_path.is_file():
        try:
            items = json.loads(items_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            items = []
        for item in items if isinstance(items, list) else ():
            if not isinstance(item, dict):
                continue
            mref = item.get("mask")
            if isinstance(mref, str) and mref:
                mp = Path(mref)
                if not mp.is_absolute():
                    mp = dest / mref if (dest / mref).is_file() else dest / "region_items" / mref
                if mp.is_file():
                    with Image.open(mp) as im:
                        arr = np.asarray(im.convert("L").resize((shape[1], shape[0]), Image.Resampling.NEAREST), dtype=np.uint8) >= 128
                    combined |= arr
                    continue
            box = item.get("box")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                x0 = max(0, min(shape[1], int(round(box[0]))))
                y0 = max(0, min(shape[0], int(round(box[1]))))
                x1 = max(x0, min(shape[1], int(round(box[2]))))
                y1 = max(y0, min(shape[0], int(round(box[3]))))
                combined[y0:y1, x0:x1] = True
    # Leave out pixels put back by `stays` (and B-numbered put-back masks merged into neighbours_mask.png)
    stays = None
    if stays_mask is not None:
        stays = np.asarray(stays_mask, dtype=bool)
    elif (dest / "neighbours_mask.png").is_file():
        with Image.open(dest / "neighbours_mask.png") as im:
            stays = np.asarray(im.convert("L"), dtype=np.uint8) >= 128
    if stays is not None:
        if stays.shape != shape:
            stays = np.asarray(
                Image.fromarray(stays.astype(np.uint8) * 255, "L").resize(
                    (shape[1], shape[0]), Image.Resampling.NEAREST,
                ),
                dtype=np.uint8,
            ) >= 128
        combined &= ~stays
    Image.fromarray(combined.astype(np.uint8) * 255, "L").save(dest / "removed.png")
    return "removed.png"


def pick_removal_candidate(step_dir: Path, choice: str | int) -> dict:
    """Switch a saved removal step's picked candidate, updating `pass-01.png`, `mask.png`, `removed.png`,
    `removal.json`, and `changes.json` to match the picked candidate's join outputs."""
    import shutil

    dest = Path(step_dir)
    if dest.is_file():
        dest = dest.parent
    rj = dest / "removal.json"
    if not rj.is_file():
        raise FileNotFoundError(f"No removal.json found in {dest}")
    facts = json.loads(rj.read_text(encoding="utf-8"))
    cands = facts.get("candidates") or []
    picked = None
    if isinstance(choice, int) or (isinstance(choice, str) and str(choice).strip().isdigit()):
        idx = int(str(choice).strip()) - 1
        if 0 <= idx < len(cands):
            picked = cands[idx]
    else:
        cid = str(choice).strip()
        picked = next((c for c in cands if c.get("id") == cid), None)
    if picked is None:
        avail = [c.get("id") for c in cands]
        raise ValueError(f"candidate {choice!r} not found among saved candidates {avail}")
    cid = picked["id"]
    cdir = dest / "candidates"
    img_p = cdir / f"{cid}.png"
    if not img_p.is_file():
        raise FileNotFoundError(f"Candidate image missing: {img_p}")
    shutil.copyfile(img_p, dest / "pass-01.png")
    if (cdir / f"{cid}-mask.png").is_file():
        shutil.copyfile(cdir / f"{cid}-mask.png", dest / "mask.png")
    if (cdir / f"{cid}-removed.png").is_file():
        shutil.copyfile(cdir / f"{cid}-removed.png", dest / "removed.png")
        facts["removed_mask"] = "removed.png"
    if (cdir / f"{cid}-raw.png").is_file():
        shutil.copyfile(cdir / f"{cid}-raw.png", dest / "raw_edit.png")
    facts["proposal"] = cid
    facts["status"] = "ok"
    facts["review_state"] = "looked at"
    facts.pop("reason", None)
    metadata = json.dumps(facts, indent=2, default=str) + "\n"
    rj.write_text(metadata, encoding="utf-8")
    (dest / "changes.json").write_text(metadata, encoding="utf-8")
    return facts
