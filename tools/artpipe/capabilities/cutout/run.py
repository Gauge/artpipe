"""Unified ComfyUI, direct neural, or CPU flat-backdrop cutout asset runner."""
import json
import shutil
import numpy as np
from PIL import Image, ImageOps

import asset25d
import cutout
import cutout_look
import cutout_opinion
import cutout_places
import soft_matte
import visual
from cutout_lines import own_ink


def _write_companions(dest, rgba_arr, *, engine: str, method: str, preserve_primary: bool, extra: dict | None = None):
    primary = dest / "pass-01.png"
    cut_p = dest / "cutout.png"
    mask_p = dest / "mask.png"
    json_p = dest / "cutout.json"

    if preserve_primary and primary.is_file():
        shutil.copyfile(primary, cut_p)
    else:
        Image.fromarray(rgba_arr, "RGBA").save(primary)
        shutil.copyfile(primary, cut_p)

    alpha_u8 = rgba_arr[..., 3]
    Image.fromarray(alpha_u8, "L").save(mask_p)
    stats = cutout.edge_statistics(alpha_u8, engine=engine, method=method, extra=extra)
    json_p.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    return primary


def _primary(step, dest, resolve, render):
    eng = cutout.resolve_engine(step)
    spec = cutout.ENGINES[eng]
    want_refine = bool(step.get("refine", False))
    want_soft = soft_matte.enabled(step)
    want_despill = step.get("despill", eng == "flat")     # the flat backing's colour is known, and it always spills
    want_hard = bool(step.get("hard_alpha", False))
    want_clean = step.get("clean_haze", True)
    haze = {}

    if eng == "birefnet" and step.get("device") != "cpu":
        job = {**step, "_raw_cutout": True}  # This runner handles the final alpha and companion files.
        if step.get("resolution") is not None:
            job["resolution"] = int(step["resolution"])
        path = visual.visual(job, dest, resolve, render)
        with Image.open(path) as res_im, Image.open(resolve(step["input"])) as source:
            expected = source.size[::-1] if source.getexif().get(274) in (5, 6, 7, 8) else source.size
            if res_im.size != expected:
                raise ValueError(f"Cutout size {res_im.size} differs from source size {expected}")
            has_alpha = "A" in res_im.getbands()
            rgba_raw = np.asarray(res_im.convert("RGBA"), dtype=np.uint8)
        if not has_alpha and not (want_refine or want_soft or want_despill or want_hard):
            return path

        in_path = resolve(step["input"])
        with Image.open(in_path) as src_im:
            src_rgba = np.asarray(ImageOps.exif_transpose(src_im).convert("RGBA"), dtype=np.uint8)
        raw_alpha_f = rgba_raw[..., 3].astype(np.float32) / 255.0
        use_source = "spill" in step or want_despill or want_refine
        out_rgba = cutout.finalize_rgba(
            src_rgba if use_source else rgba_raw,
            raw_alpha_f,
            engine=eng,
            despill=want_despill,
            spill=step.get("spill"),
            hard_alpha=want_hard,
            refine=want_refine,
            radius=int(step.get("radius", 2)),
            edge_radius=int(step.get("edge_radius", 0)),
            step=step,
            input_path=in_path,
            resolve=resolve,
            dest=dest,
            clean_haze=want_clean,
            close_interiors=want_clean,
            places=step.get("places"),
            report=haze,
        )
        if not use_source and haze.get("closed_interior_px"):
            filled = out_rgba[..., 3] > rgba_raw[..., 3]
            out_rgba[filled, :3] = src_rgba[filled, :3]
        preserve = has_alpha and not want_refine and not want_soft and np.array_equal(out_rgba, rgba_raw)
        return _write_companions(
            dest,
            out_rgba,
            engine=eng,
            method="model",
            preserve_primary=preserve,
            extra={
                "resolution": int(step.get("resolution") or 1024),
                "despill": step.get("spill") or cutout.despill_label(want_despill),
                "hard_alpha": want_hard,
                **haze,
            },
        )

    in_path = resolve(step["input"])
    # Legacy matting="feynobg" documented offline CPU inference when device was left at auto.
    req_dev = step.get("device", "auto")
    if eng == "feynobg" and step.get("matting") == "feynobg" and req_dev == "auto":
        req_dev = "cpu"

    if spec["kind"] == "cpu":
        with Image.open(in_path) as src_im:
            src_rgba = np.asarray(ImageOps.exif_transpose(src_im).convert("RGBA"), dtype=np.uint8)
        offers: list = []
        raw_a, bg_rgb = cutout.cpu_raw_alpha(
            src_rgba, engine=eng, edge_radius=int(step.get("edge_radius", 0)), offers_out=offers,
        )
        out_rgba = cutout.finalize_rgba(
            src_rgba,
            raw_a,
            engine=eng,
            despill=want_despill,
            spill=step.get("spill"),
            detected_bg_rgb=bg_rgb,
            hard_alpha=want_hard,
            refine=want_refine,
            radius=int(step.get("radius", 2)),
            edge_radius=int(step.get("edge_radius", 0)),
            step=step,
            input_path=in_path,
            resolve=resolve,
            dest=dest,
            clean_haze=want_clean,
            offers=offers,
            places=step.get("places"),
            report=haze,
        )
        return _write_companions(
            dest,
            out_rgba,
            engine=eng,
            method=spec["method"],
            preserve_primary=False,
            extra={
                "detected_background_rgb": list(bg_rgb) if bg_rgb is not None else None,
                "despill": step.get("spill") or cutout.despill_label(want_despill),
                "hard_alpha": want_hard,
                **haze,
            },
        )

    # Direct neural engine in isolated `python -I` worker, then optional `soft_matte` stroke track if enabled.
    raw_cut = dest / "cutout.png"
    cutout.extract_batch(
        [
            {
                "input": str(in_path),
                "out_cutout": str(raw_cut),
                "out_mask": str(dest / "mask.png"),
                "out_json": str(dest / "cutout.json"),
                "despill": want_despill and not want_soft,
                "spill": None if want_soft else step.get("spill"),
                "hard_alpha": want_hard and not want_soft,
                "refine": want_refine,
                "radius": int(step.get("radius", 2)),
                "edge_radius": 0 if want_soft else int(step.get("edge_radius", 0)),
                "clean_haze": want_clean and not want_soft,
                "places": None if want_soft else step.get("places"),
            }
        ],
        engine=eng,
        device=req_dev,
        priority=1,
        resolution=step.get("resolution"),
        first_matte=step.get("first_matte"),
    )
    if want_soft:
        with Image.open(in_path) as src_im, Image.open(raw_cut) as cut_im:
            src_rgba = np.asarray(ImageOps.exif_transpose(src_im).convert("RGBA"), dtype=np.uint8)
            cut_rgba = np.asarray(cut_im.convert("RGBA"), dtype=np.uint8)
        out_rgba = cutout.finalize_rgba(
            src_rgba if ("spill" in step or want_despill) else cut_rgba,
            cut_rgba[..., 3].astype(np.float32) / 255.0,
            engine=eng,
            despill=want_despill,
            spill=step.get("spill"),
            hard_alpha=want_hard,
            refine=False,
            edge_radius=int(step.get("edge_radius", 0)),
            step=step,
            input_path=in_path,
            resolve=resolve,
            dest=dest,
            clean_haze=want_clean,
            places=step.get("places"),
            report=haze,
        )
        return _write_companions(dest, out_rgba, engine=eng, method="model", preserve_primary=False, extra=haze)

    shutil.copyfile(raw_cut, dest / "pass-01.png")
    return dest / "pass-01.png"


def _second_alpha(path, source):
    from pathlib import Path

    with Image.open(path) as im:
        other = ImageOps.exif_transpose(im)
        if other.size != source.shape[1::-1] or ("A" not in other.getbands() and "transparency" not in other.info):
            raise ValueError("second_opinion must be an RGBA cutout at the same source size")
        alpha = np.asarray(other.convert("RGBA"))[..., 3]
    other_source = Path(path).with_name("places-source.png")
    if other_source.is_file():
        with Image.open(other_source) as im:
            if not np.array_equal(np.asarray(ImageOps.exif_transpose(im).convert("RGB")), source):
                raise ValueError("The second cutout's saved source differs from the primary source")
    return alpha


def _source_image(path):
    with Image.open(path) as im:
        original = ImageOps.exif_transpose(im)
        mode = "RGBA" if "A" in original.getbands() or "transparency" in original.info else "RGB"
        return original.convert(mode)


def _backdrop(step, dest, resolve):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import cutout_backdrop as backdrop
    from capabilities.cutout.plan import backdrop_refines
    from layer_fill_flat_pixel import detect_fill_style

    original = resolve(step["input"])
    rgba_source = backdrop.read_rgba(original)
    source = np.ascontiguousarray(rgba_source[..., :3])
    tag = backdrop.source_tag(rgba_source)
    with TemporaryDirectory(prefix="backdrop-", dir=dest) as work:
        drafts, colour, failures = backdrop.drafts(step, rgba_source, resolve, Path(work))
    prepared, records = [], []
    style = detect_fill_style(source)
    hard = step.get("hard_alpha", style["style_mode"] == "pixel_art")
    for i, draft, seed, checked in drafts:
        alpha, record = backdrop.align(source, draft, backdrop.key(draft, colour))
        band = max(2, int(np.ceil(2 * max(s / d for s, d in zip(source.shape[:2], draft.shape[:2])))))
        record.update(draft_number=i, seed=seed, source_verified=checked, trimap_band=band)
        prepared.append((source, alpha, band))
        records.append(record)
    refit = not hard and backdrop_refines(step)
    if refit:
        with TemporaryDirectory(prefix="backdrop-edge-", dir=dest) as work:
            alphas = backdrop.source_mattes(prepared, work, step.get("device", "auto"))
    else:
        alphas = [alpha for _, alpha, _ in prepared]
    previews = []
    for (i, draft, _, _), alpha, record in zip(drafts, alphas, records):
        result = backdrop.finish(source, alpha, hard, record, style, despill=step.get("despill", True),
                                 source_alpha=rgba_source[..., 3])
        draft_name, cutout_name = f"draft-{i}.png", f"cutout-{i}.png"
        backdrop.write_draft(dest / draft_name, draft, tag)
        Image.fromarray(result).save(dest / cutout_name)
        record.update(draft=draft_name, cutout=cutout_name)
        previews.append((i, draft, result, record))
    Image.fromarray(rgba_source).save(dest / "places-source.png")
    backdrop.review_sheet(source, previews, dest / "backdrop-preview.png", failures)
    picked = next((i for i, p in enumerate(previews) if p[0] == (step.get("draft_pick") or 1)), 0)
    pick, draft, result, record = previews[picked]
    note = {"backdrop": records, "backdrop_colour": colour, "draft_pick": pick,
            "draft_failures": failures, "offers_for": f"cutout-{pick}.png"}
    if "despill_changed_pixels" in record:
        note["despill_changed_pixels"] = record["despill_changed_pixels"]
    first = other = None
    if alternate := cutout_opinion.external(step):
        first = _second_alpha(resolve(alternate), source)
        Image.fromarray(first).save(dest / "places-other.png")
        other = np.dstack((source, first))
    places = backdrop.review_places(source, draft, prepared[picked][1], record, first)
    offered = backdrop.review_offers(result[..., 3], places, hard=hard)
    cutout._record_offers(offered, source, result, dest, note, other)
    return _write_companions(dest, result, engine="backdrop",
                             method="source trimap" if refit else "draft key", preserve_primary=False, extra=note)


def _named(step, dest, resolve):
    """The things the caller named, each found for itself, in one cutout."""
    from tempfile import TemporaryDirectory

    import cutout_backdrop as backdrop
    import layer_matte
    import named_cut
    from capabilities.cutout.plan import find_step
    from capabilities.segment import run as finder
    from layer_fill_flat_pixel import detect_fill_style

    rgba_source = backdrop.read_rgba(resolve(step["input"]))
    source = np.ascontiguousarray(rgba_source[..., :3])
    find, folder = find_step(step), dest / "finder"
    folder.mkdir(exist_ok=True)
    row = json.loads(finder.run(find, folder, resolve, None).read_text())["parts"][0]       # stops and names what was not found

    def outline(name):
        with Image.open(folder / name) as im:
            return np.asarray(im.convert("L")) >= 128

    mask = outline(row["mask"])
    things, apart = ([outline(t["mask"]) for t in row["things"] if t["belongs"] is wanted and t.get("mask")] for wanted in (True, False))
    device = step.get("device", "auto")
    with TemporaryDirectory(prefix="named-", dir=dest) as work:
        matte, faint, agreed, asked = named_cut.matte_of(source, mask, things, work, device=device)
        want, trimap, places, facts = named_cut.mend(source, mask, matte, things, apart, faint, agreed)
        style = detect_fill_style(source)
        note = {"things": row["things"], "mattes": asked, "mended": facts, "warnings": finder.warnings(find, folder)}
        if step.get("hard_alpha", style["style_mode"] == "pixel_art"):
            result = backdrop.finish(source, want.astype(np.float32), True, note, style, source_alpha=rgba_source[..., 3])
        else:
            element = {"name": "subject", "role": "element", "mask": want.astype(np.float32), "trimap": trimap}
            layer_matte.refine([(rgba_source, [element])], workdir=work, engine="vitmatte_base",
                               foreground=True, device=device)
            result = element["foreground"]
    other, offered = result[..., 3].copy(), []
    for place, now, why in places:
        there = 0 if now else np.where(matte[place] >= .5, matte[place], 1)     # the answer other takes the opposite
        other[place] = np.minimum(np.rint(there * 255), rgba_source[..., 3][place]).astype(np.uint8)
        ys, xs = np.nonzero(place)
        offered.append({"kind": "model difference", "mask": place, "pixels": int(place.sum()), "reason": why,
                        "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    offered = sorted(offered, key=lambda o: -o["pixels"])[:cutout.MAX_OFFERS]
    Image.fromarray(rgba_source).save(dest / "places-source.png")
    Image.fromarray(other).save(dest / "places-other.png")
    cutout._record_offers(cutout_opinion.with_detached(result[..., 3], offered), source, result, dest, note, np.dstack((source, other)))
    return _write_companions(dest, result, engine="named", method="named things", preserve_primary=False, extra=note)


def _review_questions(source, rgba, secondary, ordinary, dest, note, answer_look, known, looks, take):
    """Write the sheet of numbered places. Returns the places of the first page with their numbers: a place on both has one."""
    from cutout_questions import openings, prioritize

    found = openings(source, rgba[..., 3], secondary, left_out := [], unnumbered := [])
    note.pop("more_openings", None)
    if unnumbered:
        note["more_openings"] = unnumbered
    if left_out:
        note["own_colour_places"] = [box for _, box in sorted(left_out, reverse=True)]
    previous = [o for o in ordinary if o["kind"] == "answer border"]
    ordinary = [o for o in ordinary if o["kind"] not in {"answer border", "possible opening"}]
    borders = [*answer_look.get("questions", []), *previous]
    questions = prioritize([*borders, *found], ordinary,
                           limit=len(borders) + len(found) + max(cutout.MAX_OFFERS, len(ordinary)))
    if rows := answer_look.get("rows"):
        note["answer_review"] = rows
    if secondary is not None:
        other = np.dstack((cutout.unmix_foreground(source[..., :3], secondary.astype(np.float32) / 255), secondary))
    else:
        other = None
    questions, looks = cutout_look.share(questions, looks, take, secondary)
    rows, last = cutout_look.number([*questions, *(look for look in looks if "sheet" not in look)], known)
    cutout._record_offers(rows[:len(questions)], source, rgba, dest, note, other, answer_look.get("moved", ()),
                          {"last": last, "places": rows})
    given = {id(row["mask"]): row for row in rows}
    return rows, [{**look, **{key: given[id(look["mask"])][key] for key in ("id", "number")}} for look in looks]


def _draft_opinion(input_path, record):
    """Reuse the other saved matte or another registered backdrop draft."""
    from pathlib import Path

    folder = Path(input_path).parent
    other = folder / "places-other.png"
    if other.is_file():
        with Image.open(other) as im:
            return np.asarray(im.convert("L"))
    try:
        note = json.loads((folder / "cutout.json").read_text())
    except FileNotFoundError:
        return None
    picked = Path(input_path).name
    if not picked.startswith("cutout-"):
        picked = f"cutout-{note.get('draft_pick')}.png"
    for row in note.get("backdrop", []):
        name = row.get("cutout")
        if name and name != picked and Path(name).name == name:
            if (folder / name).is_file():
                return _second_alpha(folder / name, record[..., :3])
    return None


def _write_rims(dest, before, done, alpha):
    from cutout_colour import write_rims_mark

    if before is not None:
        Image.fromarray(before).save(dest / "rims-before.png")
    if done is not None:
        write_rims_mark(dest, done, alpha)


def _rims_record(cutout_path, alpha):
    """The cutout before rims thinned it, if at hand, and the pixels rims has settled, from the folder of a finished step."""
    from pathlib import Path
    from cutout_colour import rims_mark

    before, done = Path(cutout_path).with_name("rims-before.png"), rims_mark(cutout_path, alpha)
    if done is None or not before.is_file():
        return None, done
    with Image.open(before) as image:
        before = np.asarray(image.convert("RGBA"))
    return before if before.shape[:2] == alpha.shape else None, done


def _look_first(step, source, rgba, dest, note, primary, settled):
    """(places for the first review page, the matte that `other` takes there), from the edge solved once more and a saved second cutout."""
    if not (dest / "places-source.png").is_file():
        note["look_first_failed"] = "the original picture is not at hand, set opinion_source to it"
        return None, None
    if max(rgba.shape[:2]) < cutout_look.SMALL:
        note["whole_enlarged"] = True
        return None, None
    alpha = rgba[..., 3]
    try:
        mattes = {"edge": cutout_look.solve_again(source, alpha, device=step.get("device", "auto"), work_dir=dest)}
    except (FileNotFoundError, RuntimeError, TimeoutError) as exc:
        note["look_first_failed"] = str(exc).rstrip(".")    # the cutout is finished, only its first review page is missing
        return None, None
    if (second := _draft_opinion(primary, source)) is not None and second.shape == alpha.shape:
        mattes["second"] = second
    return cutout_look.places(alpha, mattes, settled)


def _carry_looks(incoming, rgba, dest, note):
    """What the step before knows: (its numbers, what the caller settled with keep, its open places of the first page, their matte)."""
    alpha = rgba[..., 3]
    known = {"last": 0, "places": [], "stood": np.zeros(alpha.shape, np.uint16)}
    settled = np.zeros(alpha.shape, bool)
    if incoming is None:
        return known, settled, [], None
    with Image.open(incoming) as im:
        im = ImageOps.exif_transpose(im)
        if im.size != alpha.shape[::-1]:
            return known, settled, [], None
        same = np.asarray(im.convert("RGBA"))[..., 3] == alpha
    known = cutout_look.known(incoming, alpha.shape)
    looks, settled = cutout_look.saved(incoming, alpha.shape, None)
    applied = note.get("places_applied", {})
    for look in looks:
        if look["id"] in applied.get("keep", []):
            settled = settled | look["mask"]
    settled = settled & same
    if settled.any():
        Image.fromarray(settled.astype(np.uint8) * 255).save(dest / cutout_look.SETTLED)
    answered = {oid for ids in applied.values() for oid in ids}
    stay = [look for look in looks if look["id"] not in answered and 2 * np.count_nonzero(look["mask"] & same) >= look["pixels"]]
    return known, settled, stay, looks[0]["matte"].copy() if looks else None


def run(step, dest, resolve, render):
    from layer_matte import vitmatte_stays

    if not step.get("rim_walk"):
        return _reviewed(step, dest, resolve, render)
    with Image.open(resolve(step["input"])) as image:
        pixels = image.width * image.height
    with vitmatte_stays(pixels):        # one model load for the answers and for the second look at the edge
        return _reviewed(step, dest, resolve, render)


def _reviewed(step, dest, resolve, render):
    from pathlib import Path
    from cutout_colour import preview
    import cutout_review

    for name in ("despill-preview.png", "rims-before.png", "rims-done.png", cutout_look.MASKS, cutout_look.MATTE, cutout_look.SETTLED,
                 cutout_look.NUMBERS, cutout_review.WHOLE, *cutout_review.PAGES):
        (dest / name).unlink(missing_ok=True)
    answered = {}
    primary = _run(step, dest, resolve, render, answered)
    meta = dest / "cutout.json"
    compare = not (step.get("despill") in (False, "strands", "rims") or step.get("spill"))
    if not meta.is_file():
        return primary
    note, before = json.loads(meta.read_text()), json.loads(meta.read_text())
    source = dest / "places-source.png"
    if not source.is_file():
        source = Path(resolve(step.get("opinion_source") or step["input"]))
    with Image.open(primary) as image, Image.open(source) as original:
        original = ImageOps.exif_transpose(original)
        if original.size != image.size:
            return primary
        rgba = np.asarray(image.convert("RGBA"))
        rgb = np.asarray(original.convert("RGBA"))
    incoming = Path(resolve(step["input"])) if cutout.resolve_engine(step) == "alpha" else None
    known, settled, looks, take = _carry_looks(incoming, rgba, dest, note)
    if step.get("rim_walk"):
        looks, take = _look_first(step, rgb, rgba, dest, note, primary, settled)
    rows = known["places"]
    if (dest / "places-source.png").is_file():
        ordinary = answered.get("remaining")
        if ordinary is None:
            ordinary = cutout._load_saved_offers(primary, rgba.shape[:2])
        rows, looks = _review_questions(rgb, rgba, _draft_opinion(primary, rgb), ordinary, dest, note, answered.get("look", {}),
                                        answered.get("known", known), looks or [], take)
        if take is not None and (looks or step.get("rim_walk")):
            note["look_first"] = cutout_look.write(dest, looks, take)
    if last := max(known["last"], note.get("last_number", 0)):
        note["last_number"] = last
        cutout_look.remember(dest, rows, known["stood"])
    if step.get("rim_walk"):
        cutout_review.render(Image.fromarray(rgb), Image.fromarray(rgba), dest, note.get("look_first", []), enlarged=note.get("whole_enlarged", False))
    if note != before:
        meta.write_text(json.dumps(note, indent=2) + "\n")
    if not compare:
        return primary
    selected = step.get("despill") if not step.get("places") else None
    preview(rgb, rgba, dest, selected=selected, background=note.get("detected_background_rgb"))
    return primary


def _lines(source, rgba, done, named):
    """(the cutout with its thin lines in their ink's own colour, what came of it)."""
    from layer_fill_flat_pixel import detect_fill_style

    if detect_fill_style(source)["style_mode"] == "pixel_art":
        return rgba, {"changed_px": 0, "note": "The picture is pixel art, whose cells have no mixed lines: nothing was changed."}
    leave = np.zeros(rgba.shape[:2], bool) if done is None else done.copy()
    for entry in named:
        if entry.get("despill") is False and "box" in entry:
            x0, y0, x1, y1 = (int(round(v)) for v in entry["box"])
            leave[y0:y1, x0:x1] = True
    solved = own_ink(source, rgba, leave=leave)
    changed = int(np.count_nonzero((solved != rgba).any(axis=2)))
    return solved, {"changed_px": changed} if changed else {"changed_px": 0, "note": "No thin line on even ground was found."}


def _run(step, dest, resolve, render, answered):
    """The cutout itself. An answered step leaves in `answered` what its sheet has to show."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    engine = cutout.resolve_engine(step)
    if engine == "backdrop":
        return _backdrop(step, dest, resolve)
    if engine == "named":
        return _named(step, dest, resolve)
    incoming = resolve(step["input"])
    saved = Path(incoming).parent / "places-source.png"
    source_path = resolve(step["opinion_source"]) if step.get("opinion_source") else incoming
    device = step.get("device", "auto")
    hard = bool(step.get("hard_alpha"))
    answers, named = cutout_places.answers(step.get("places"))
    if named and engine != "alpha":
        raise ValueError("Caller-named places go on a follow-up engine=alpha cutout")
    recipe = cutout_opinion.engine_for(step, engine)
    external = cutout_opinion.external(step)
    note = {}
    has_saved = saved.is_file()
    colour_mode = step.get("despill") in ("strands", "cells", "rims") or bool(step.get("lines"))
    if engine == "alpha" and colour_mode and not (has_saved or step.get("opinion_source")):
        raise ValueError("Set opinion_source to the original picture for this despill mode or lines.")
    if (named or external) and not (has_saved or step.get("opinion_source")):
        raise ValueError("Reviewing named places or a saved second cutout needs the original image. Set opinion_source.")
    if engine == "alpha" and (answers or named or external or colour_mode) and (has_saved or step.get("opinion_source")):
        with Image.open(incoming) as im:
            rgba = np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))
        with Image.open(source_path if step.get("opinion_source") else saved) as im:
            record = np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))
        if rgba.shape != record.shape:
            raise ValueError("Saved review source has a different size than the cutout.")
        source = record[..., :3]
        offered = cutout._load_saved_offers(incoming, rgba.shape[:2])
        legacy_alpha = False
        saved_other = saved.with_name("places-other.png")
        same_source = not step.get("opinion_source")
        if has_saved and not same_source:
            with Image.open(saved) as im:
                same_source = np.array_equal(np.asarray(im.convert("RGB")), source)
        second = _draft_opinion(incoming, record) if same_source else None
        if second is None and has_saved and not step.get("opinion_source") and any(o["kind"] == "model difference" for o in offered):
            second = record[..., 3]  # Earlier runs stored it in the source sidecar's alpha.
            legacy_alpha = True
        previous_second = second
        if external:
            second = _second_alpha(resolve(external), source)
        if second is not None and second.shape != rgba.shape[:2]:
            raise ValueError("Saved second matte has a different size than the cutout.")
        another = bool(external) and (previous_second is None or not np.array_equal(previous_second, second))
        if another and not answers:
            offered = []
        known = cutout_look.known(incoming, rgba.shape[:2])
        looks, _ = cutout_look.saved(incoming, rgba.shape[:2], second)
        if not offered and (another or not looks):
            candidates = cutout_opinion.offers(rgba[..., 3], second, [], hard=hard) if second is not None else []
            offered = cutout_opinion.with_detached(rgba[..., 3], candidates)
            for offer in offered:
                known["last"] += 1
                offer["id"] = f"P{known['last']}"
            known["places"] += offered
            another = False
        offered = cutout_look.joined(offered, looks)
        if second is None and any("other" in entry for entry in named):
            raise ValueError("A named other needs second_opinion or a saved second matte.")
        unresolved = sorted(set(answers) - {"ALL", *(o["id"] for o in offered)})
        if unresolved:
            note["unmatched_places"] = unresolved
        changes, answer_look = [], {}
        rims_before, rims_done = _rims_record(incoming, rgba[..., 3])
        ceiling = None if legacy_alpha else record[..., 3]
        if hard and ceiling is not None:
            ceiling = (ceiling >= 128).astype(np.uint8) * 255
        cutout_places.validate_bounds(named, rgba.shape[1::-1])
        with TemporaryDirectory(prefix="named-places-", dir=dest) as work:
            locations = cutout_places.find(source, named, out_dir=work, device=device) if named else []
            rgba, remaining, applied = cutout_opinion.repair(
                rgba, source, second, offered, answers, hard=hard, device=device, work_dir=dest, named=locations,
                order=cutout_places.ordering(step.get("places")), despill=step.get("despill", True),
                edit_report=changes, alpha_ceiling=ceiling, colour_source=source if legacy_alpha else record,
                colour_report=note, answer_look=answer_look, rims_before=rims_before, rims_done=rims_done)
        if step.get("lines") == "ink":
            rgba, note["lines"] = _lines(source, rgba, answer_look.get("rims_done", rims_done), named)
        _write_rims(dest, answer_look.get("rims_before", rims_before), answer_look.get("rims_done", rims_done), rgba[..., 3])
        kept = set(applied.get("keep", []))
        note["place_changes"] = changes
        note["places_applied"] = applied
        if named:
            note["named_places"] = [info for info, _ in locations]
        Image.fromarray(source if legacy_alpha else record).save(dest / saved.name)
        if second is not None:
            Image.fromarray(second).save(dest / saved_other.name)
        # A named drop can detach a piece that was connected before the repair.
        keep_masks = [o["mask"] for o in offered if o["id"] in kept]
        pieces = [o for o in cutout_opinion.detached(rgba[..., 3])
                  if not any(np.any(o["mask"] & mask) for mask in keep_masks)]
        remaining = [{**o, "kind": o.get("sheet", o["kind"])} for o in remaining]
        remaining = [o for o in remaining if o["kind"] not in ("detached piece", cutout_look.KIND)]
        if another:                                 # the answers went to the old places, the new second cutout asks its own
            remaining = cutout_opinion.offers(rgba[..., 3], second, remaining, hard=hard)
        answered.update(remaining=cutout_opinion.with_detached(rgba[..., 3], remaining, pieces=pieces), look=answer_look, known=known)
        return _write_companions(dest, rgba, engine=engine, method="review", preserve_primary=False, extra=note)
    if "other" in answers.values():
        raise ValueError("other needs a saved model difference. Use the cutout that wrote the review sheet.")

    primary = _primary({**step, "places": answers or None, "_place_order": cutout_places.ordering(step.get("places"))},
                       dest, resolve, render)
    if not recipe:
        if engine == "alpha":
            with Image.open(incoming) as was, Image.open(primary) as now:
                was, now = (np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))[..., 3] for im in (was, now))
            from cutout_colour import still_done

            before, done = _rims_record(incoming, was)
            if done is not None and was.shape == now.shape:
                _write_rims(dest, before, still_done(done, was, now), now)
        if has_saved and engine == "alpha" and not step.get("opinion_source"):
            shutil.copyfile(saved, dest / saved.name)
            with Image.open(saved) as im:
                record = np.asarray(im.convert("RGBA"))
            second = _draft_opinion(incoming, record)
            if second is not None:
                Image.fromarray(second).save(dest / "places-other.png")
        elif engine != "alpha" or step.get("opinion_source"):
            _source_image(source_path).save(dest / saved.name)
        if not answers or engine != "alpha":
            with Image.open(primary) as im:
                if "A" in im.getbands():
                    rgba = np.asarray(im.convert("RGBA"))
                else:
                    return primary
            pieces = cutout_opinion.detached(rgba[..., 3])
            if pieces:
                metadata = dest / "cutout.json"
                note = json.loads(metadata.read_text()) if metadata.is_file() else {}
                existing = cutout._load_saved_offers(primary, rgba.shape[:2])
                source = rgba[..., :3]
                if (dest / saved.name).is_file():
                    with Image.open(dest / saved.name) as im:
                        source = np.asarray(im.convert("RGB"))
                cutout._record_offers(cutout_opinion.with_detached(rgba[..., 3], existing, pieces=pieces), source, rgba, dest, note,
                                      known=cutout_look.known(incoming, rgba.shape[:2]) if engine == "alpha" else None)
                metadata.write_text(json.dumps(note, indent=2) + "\n")
        return primary
    original = _source_image(source_path)
    source = np.asarray(original)[..., :3]
    with Image.open(primary) as im:
        if "A" not in im.getbands() or im.size != source.shape[1::-1]:
            return primary
        rgba = np.asarray(im.convert("RGBA"))
    metadata = dest / "cutout.json"
    if metadata.is_file():
        note = json.loads(metadata.read_text())
    offered = cutout._load_saved_offers(primary, rgba.shape[:2])
    try:
        cutout.find_weights(recipe)
    except FileNotFoundError:
        if step.get("second_opinion") != "auto":
            raise
        note["opinion_note"] = f"Second matte {recipe} is unavailable. Install it to compare the two mattes."
    else:
        with TemporaryDirectory(prefix="opinion-", dir=dest) as work:
            matte, other = Path(work) / "mask.png", Path(work) / "cutout.png"
            stats = cutout.extract_batch(
                [{"input": str(source_path), "out_mask": str(matte), "out_cutout": str(other),
                  "hard_alpha": hard, "despill": True}],
                engine=recipe, device=device, priority=1)
            with Image.open(other) as im:
                alternate = np.asarray(im.convert("RGBA"))
        note["second_opinion"] = {"engine": recipe, **{k: stats[k] for k in
                                  ("load_seconds", "peak_vram_mib", "rss_mib") if k in stats}}
        offered = cutout_opinion.offers(rgba[..., 3], alternate[..., 3], offered, hard=hard)
        for name in ("offers", "offers_sheet"):
            note.pop(name, None)
        for name in ("offers-masks.png", "pockets-preview.png"):
            (dest / name).unlink(missing_ok=True)
        cutout._record_offers(cutout_opinion.with_detached(rgba[..., 3], offered), source, rgba, dest, note, alternate)
        original.save(dest / saved.name)
        Image.fromarray(alternate[..., 3]).save(dest / "places-other.png")
        metadata.write_text(json.dumps(note, indent=2) + "\n")
        return primary

    original.save(dest / saved.name)
    if note.get("opinion_note"):
        metadata.write_text(json.dumps(note, indent=2) + "\n")
    return primary


def measure(step, path):
    with Image.open(path) as image:
        result = {"has_alpha": "A" in image.getbands()}
        if "min_coverage" in step and result["has_alpha"]:
            result["coverage"] = 1 - image.getchannel("A").histogram()[0] / (image.width * image.height)
        return result


def asset(step, path, provenance):
    with Image.open(path) as image:
        size = list(image.size)
        alpha = "straight" if "A" in image.getbands() else "opaque"
    return {
        "schema": asset25d.VERSION,
        "pages": [{"image": path.name, "size": size, "alpha": alpha, "maps": {}}],
        "pivot": None,
        "pixels_per_unit": None,
        "directions": [],
        "clips": [],
        "frames": [{"page": 0, "rect": [0, 0, *size]}],
        "provenance": provenance,
    }
