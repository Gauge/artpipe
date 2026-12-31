"""Standalone edge alpha and straight-alpha foreground artifacts."""
from pathlib import Path
import json
from shutil import copyfile


def _map(path):
    import numpy as np
    from PIL import Image, ImageOps

    from depth_map import eight_bit

    with Image.open(path) as im:
        aligned = eight_bit(ImageOps.exif_transpose(im))
        if "A" in aligned.getbands() or "transparency" in aligned.info:
            alpha = aligned.convert("RGBA").getchannel("A")
            if alpha.getextrema()[0] < 255:
                return np.asarray(alpha)
        return np.asarray(aligned.convert("L"))


def run(step, dest, resolve, render):
    import numpy as np
    from PIL import Image
    import cutout
    import layer_discover
    import layer_matte
    from layer_steps import load_source
    from capabilities.layeredge.plan import _resolved_engine, lifted, validate

    validate(step)
    dest = Path(dest)
    source_path = resolve(step["input"])
    source = load_source(source_path)
    size = source.shape[1], source.shape[0]
    elements_path = Path(resolve(step["elements"])) if step.get("elements") else None
    if elements_path is not None:
        rows, doc = layer_discover.load_elements(elements_path, size=size)
        picked = step.get("element")
        if picked is not None:
            names = [picked] if isinstance(picked, str) else list(dict.fromkeys(picked))
            by_name = {row["name"]: row for row in rows}
            missing = [n for n in names if n not in by_name]
            if missing:
                avail = ", ".join(by_name) or "none"
                raise ValueError(f"element {missing[0]!r} not found in elements (available: {avail})")
            if len(names) == 1:
                rows = [by_name[names[0]]]
            else:
                selected = [by_name[n] for n in names]
                mask = np.maximum.reduce([r["mask"] for r in selected])
                ys, xs = np.nonzero(mask > 0)
                box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if xs.size else None
                merged = {**selected[0], "mask": mask, "box": box, "area": float(mask.sum()), "parts": names, "part_masks": {r["name"]: r["mask"] >= .5 for r in selected}}
                if all(r.get("alpha") is not None for r in selected):
                    merged["alpha"] = np.maximum.reduce([r["alpha"] for r in selected])
                else:
                    merged.pop("alpha", None)
                rows = [merged]
    else:
        mask = _map(resolve(step["mask"])).astype(np.float32) / 255
        if mask.shape != source.shape[:2]:
            raise ValueError("mask must share the source canvas")
        ys, xs = np.nonzero(mask > 0)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if xs.size else None
        rows = [{"name": "subject", "role": "element", "box": box, "mask": mask, "source": "mask"}]
        doc = {"source": str(source_path)}

    if step.get("trimap"):
        if len(rows) != 1:
            raise ValueError("trimap needs exactly one element")
        rows[0]["trimap"] = _map(resolve(step["trimap"]))

    engine = step.get("engine", layer_matte.DEFAULT_ENGINE)
    if step.get("pixel_art"):
        engine = _resolved_engine(step)      # auto chooses outline_cpu or vitmatte_base per element, never plate_cpu
    space = step.get("blend_space", "srgb")
    pixel_art, report = bool(step.get("pixel_art")), {}
    if step.get("pixel_art") is None and engine not in ("hard", "given", "none") and not step.get("trimap"):
        from layer_fill_flat_pixel import detect_fill_style

        if detect_fill_style(source[..., :3])["style_mode"] == "pixel_art":
            pixel_art, engine = True, "hard"
            report["warnings"] = ["The picture is pixel art, so its edges were cut hard on its grid. Set pixel_art=false to keep a matte model."]
    report.update(engine=engine, blend_space=space)
    if pixel_art:
        from layer_fill_flat_pixel import detect_fill_style, snap_alpha_grid
        from layer_own import box

        style = detect_fill_style(source[..., :3], pixel_art=True)
        for row in rows:
            if row["role"] in ("figure", "element", "part"):
                snapped = snap_alpha_grid(row["mask"] >= 0.5, style)
                row.update(mask=snapped.astype(np.float32), box=box(snapped), area=float(snapped.sum()))
        report["pixel_grid"] = {key: style[key] for key in ("grid_size", "grid_offset")}
    if pivot := step.get("shoulder"):
        if len(rows) != 1:
            raise ValueError("Choose one element to review at its shoulder.")
        report["shoulder"] = _shoulder_sheet(source, rows[0], pivot, dest, elbow=step.get("elbow"))
        if not report["shoulder"]["inside"]:
            report.setdefault("warnings", []).append("The shoulder is outside this outline. Check whether the sleeve starts too low before drafting.")
    foregrounds, rests = {}, {}
    if engine == "none":
        for row in rows:
            if row.get("alpha") is None:
                row["alpha"] = row["mask"]
    else:
        plate = load_source(resolve(step["plate"])) if step.get("plate") else None
        if plate is not None and not np.all(plate[..., 3] == 255):
            raise ValueError("plate must be opaque")
        if step.get("inside_outline") and engine != "hard" and not lifted(step):
            if engine == "auto":
                engine = "vitmatte_base"
            band = step.get("band_px", 2)
            for row in rows:
                guide = layer_matte.make_trimap(row["mask"], band)
                guide[row["mask"] < .5] = 0
                row["trimap"] = guide
            report["engine"] = engine
        if lifted(step) and not pixel_art:
            report["lift"], plate = _lift(source, plate, rows, dest, render, report.setdefault("warnings", []), step.get("places"),
                                          limb=step.get("limb", False))
            report["report"] = {"refined": []}
        else:
            if lifted(step):
                _cell_gaps(source, plate, rows, dest, report.setdefault("warnings", []), step.get("places"))
            report["report"] = layer_matte.refine(
                [(source, rows)], workdir=dest / "matte", engine=engine, band_px=step.get("band_px"),
                plate=plate, blend_space=space, foreground=True, foreground_rgb=step.get("foreground_rgb"),
                clean_haze=step.get("clean_haze", True),
            )[0]
            if report["report"].get("warnings"):
                report.setdefault("warnings", []).extend(report["report"]["warnings"])
        report["haze_cleared_px"] = sum(note.get("haze_cleared_px", 0) for note in report["report"]["refined"])
        if said := cutout.haze_note(report["haze_cleared_px"]):
            report["warnings"] = [*report.get("warnings", ()), *said]
        (dest / "foreground").mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(rows):
            if "foreground" not in row:
                continue
            filename = f"foreground/{i:03d}.png"
            Image.fromarray(row["foreground"]).save(dest / filename)
            foregrounds[row["name"]] = filename
            if plate is None:
                continue
            reach = layer_matte.band_radius(*size[::-1]) if step.get("band_px") is None else step["band_px"]
            rest, most = layer_matte.rest_over(source, row["foreground"], plate, reach, space)
            if most > 1:
                rests[row["name"]] = f"foreground/{i:03d}_rest.png"
                Image.fromarray(rest).save(dest / rests[row["name"]])
                report.setdefault("rest", {})[row["name"]] = {"max_diff": most, "pixels": int((rest[..., 3] > 0).sum()), "file": rests[row["name"]]}
                report.setdefault("warnings", []).append(
                    f"The edge of {row['name']} over the plate is up to {most} of 255 off the picture. Lay {rests[row['name']]} on top while "
                    "it stands in its place, and leave that file out as soon as it moves.")
    if foregrounds and (step.get("mask") or step.get("element") is not None):
        copyfile(dest / next(iter(foregrounds.values())), dest / "cutout.png")
    extra = {k: doc[k] for k in ("source_sha256", "recipe") if k in doc}
    extra["profile"] = doc.get("profile", "coarse")
    if elements_path is not None and step.get("element") is None:
        from paths import contained

        for key, filename in (("tree", "tree.json"), ("depth", "depth.png")):
            if isinstance(doc.get(key), str) and doc[key]:
                sidecar = contained(elements_path.parent.resolve(), doc[key])
                if sidecar.is_file():
                    copyfile(sidecar, dest / filename)
                    extra[key] = filename
    path = layer_discover.save_elements(rows, dest, size=size, source=doc.get("source"), extra=extra)
    index = json.loads(path.read_text())
    report["files"] = {}
    for item in index["elements"]:
        name = item["name"]
        if name in foregrounds:
            item["foreground"] = foregrounds[name]
        if name in rests:
            item["rest"] = rests[name]
        report["files"][name] = {key: item[key] for key in ("mask", "alpha", "foreground", "rest") if key in item}
    path.write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    (dest / "edges.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return path


def _lift(source, plate, rows, dest, render, warnings, places=None, *, limb=False):
    """(facts, the plate as it was laid on): each row lifted off the picture without it, as the rounds lift their things. Where the
    ground may show through, as between fingers, it stays solid until `places` says drop to the number on places/gaps.png. In flat art
    whole areas of one colour go or stay together, but not on a `limb`: a cuff that lies wholly on cloth of its own colour would stay."""
    from functools import partial

    import numpy as np
    from PIL import Image
    from scipy import ndimage
    import layer_matte
    import layer_rounds
    import layer_steps
    import segment
    from layer_fill_flat_pixel import detect_fill_style
    from layer_own import box

    if plate.shape != source.shape:
        raise ValueError("plate must share the source canvas")
    out, looks, side = {}, [], max(source.shape)
    whole = np.logical_or.reduce([row["mask"] >= .5 for row in rows])
    plate, moved = _laid_on(source, plate, whole)
    ask, seen = layer_steps.cutter(render, dest / "look", looks), {}

    def look_once(crops):                                               # a second lift with answers looks at the same crops
        key = tuple(np.asarray(crop).tobytes() for crop in crops)
        if key not in seen:
            seen[key] = ask(crops)
        return seen[key]

    cut = look_once if ask else None
    pixels = detect_fill_style(source[..., :3])["style_mode"] == "pixel_art"        # there each cell has its own hard edge
    lifts, asked = [], []
    for row in rows:
        found = segment.close_cracks(row["mask"] >= .5, list(row.pop("part_masks", {}).values()))
        near = ndimage.binary_dilation(found, iterations=max(2, round(side / 512)))      # farther out the source shows what stays
        # The line drawn round a limb goes with it, also between it and the clothes it lies on.
        line = np.zeros_like(found) if pixels else layer_matte.own_line(source[..., :3], found)
        lift = partial(layer_rounds.lift, source, plate, [{"name": row["name"], "role": "object", "mask": found | line}],
                       [{"name": "ground", "role": "scene", "mask": ~found}], near=near | line, cut=cut, pixel_art=False, areas=not limb)
        got = lift()
        lifts.append([row, found, lift, got])
        for _, fault in got["faults"]:
            if fault["check"] == "may_open":
                asked += [{**place, "id": f"P{len(asked) + k}", "of": row["name"]} for k, place in enumerate(fault["places"], 1)]
        more = layer_matte.like_outside(source[..., :3], got["lifted"][0]["rgba"][..., 3] >= 128) if got["lifted"] else np.zeros_like(found)
        for place in asked:
            more &= ~layer_matte.gap_mask(place, found.shape)
        asked += [{**place, "of": row["name"]} for place in layer_matte.gap_places(more, start=len(asked) + 1)]
    answers, sheet = _gaps(source, plate, lifts, asked, dest, places)
    if goes := [layer_matte.gap_mask(place, source.shape[:2]) for place in asked if answers.get(place["id"]) == "drop"]:
        # The group reads this beside the cutout, and closes nothing there.
        Image.fromarray(np.logical_or.reduce(goes).astype(np.uint8) * 255).save(dest / "places" / "opened.png")
    for one in lifts:
        row, found, lift, got = one
        mine = [place for place in asked if place["of"] == row["name"]]
        if goes := [layer_matte.gap_mask(place, found.shape) for place in mine if answers.get(place["id"]) == "drop"]:
            got = lift(openings=np.logical_or.reduce(goes))
        got["faults"] = [(name, fault) for name, fault in got["faults"] if fault["check"] != "may_open"]
        if left := [place for place in mine if place["id"] not in answers]:
            fault = layer_rounds.may_open(left)
            ids = ", ".join(place["id"] for place in left)
            fault["say"] = (f"{ids} on places/gaps.png look like the ground, as between fingers, and stay solid. Look, and run this step again with an answer for "
                            f'each: places={{"sheet": "{sheet}", "{left[0]["id"]}": "drop"}} opens it, keep leaves it solid')
            got["faults"].append((row["name"], fault))
        if not got["lifted"]:
            raise ValueError(f"Nothing of {row['name']} is left. Look at its outline.")
        rgba = got["lifted"][0]["rgba"]
        solid = rgba[..., 3] >= 128
        row.update(mask=solid.astype(np.float32), alpha=rgba[..., 3].astype(np.float32) / 255, foreground=rgba, box=box(solid), area=float(solid.sum()))
        out[row["name"]] = {"added_px": int((solid & ~found).sum()), "taken_off_px": int((found & ~solid).sum()),
                            **({"plate_moved": moved} if moved else {}), "open": [fault for _, fault in got["faults"]]}
        warnings.extend(f"{name}: {fault['say']}" for name, fault in got["faults"])
    if failed := [look["error"] for look in looks if "error" in look]:
        warnings.append(f"The edge was found without the cutout model and may hold crumbs of the ground. {failed[0]}")
    return out, plate


def _cell_gaps(source, plate, rows, dest, warnings, places):
    """Pixel art is cut hard, so only its colours tell where the ground shows through a thing. The same numbered questions as in `_lift`."""
    import numpy as np
    from PIL import Image
    import layer_matte

    lifts, asked = [], []
    for row in rows:
        solid = row["mask"] >= .5
        lifts.append((row, {"lifted": [{"rgba": np.where(solid[..., None], source, 0).astype(np.uint8)}]}))
        asked += [{**place, "of": row["name"]} for place in layer_matte.gap_places(layer_matte.like_outside(source[..., :3], solid), start=len(asked) + 1)]
    answers, sheet = _gaps(source, plate, lifts, asked, dest, places)
    opened = np.zeros(source.shape[:2], bool)
    for place in asked:
        if answers.get(place["id"]) == "drop":
            opened |= layer_matte.gap_mask(place, opened.shape)
    if opened.any():
        Image.fromarray(opened.astype(np.uint8) * 255).save(dest / "places" / "opened.png")
        for row in rows:
            row["mask"] = np.where(opened, 0, row["mask"]).astype(np.float32)
    if left := [place["id"] for place in asked if place["id"] not in answers]:
        warnings.append(f"{', '.join(left)} on places/gaps.png look like the ground, as between fingers, and stay solid. Run this step again with an "
                        f'answer for each: places={{"sheet": "{sheet}", "{left[0]}": "drop"}} opens it, keep leaves it solid.')


def _gaps(source, plate, lifts, asked, dest, places):
    """({number: drop or keep}, sign of the sheet or None) of the caller, with the numbered places drawn on places/gaps.png."""
    import hashlib
    import json

    import numpy as np
    import layer_matte
    import layer_steps
    from cutout import normalize_places, render_pocket_offers_sheet, split_places_sheet

    for place in asked:
        place.update(kind="may be open", member=place["of"])

    answers, given = split_places_sheet(places or {})
    answers = normalize_places(answers)
    if not asked:
        if places:
            raise ValueError("Nothing on this thing looks like an opening, so leave `places` out.")
        return {}, None

    def digest(array):
        return hashlib.blake2b(np.ascontiguousarray(array).tobytes(), digest_size=8).hexdigest()

    whose = layer_steps.numbers_sign("gaps", [digest(source), sorted(row["name"] for row, *_ in lifts)])
    known, twice = layer_steps.lasting_numbers(dest, whose, asked)
    sheet = whose
    shown = np.zeros_like(source)
    for *_, got in lifts:
        for layer in got["lifted"][:1]:
            shown[layer["rgba"][..., 3] > 0] = layer["rgba"][layer["rgba"][..., 3] > 0]
    file = dest / "places" / "gaps.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    render_pocket_offers_sheet(source, shown, [{**p, "box": p["at"], "mask": layer_matte.gap_mask(p, source.shape[:2])} for p in asked],
                               file, sheet_id=sheet)
    (file.parent / "sheet.json").write_text(json.dumps(layer_steps.sheet_note(whose, sheet, asked)) + "\n", encoding="utf-8")
    ids = [p["id"] for p in asked]
    if given and given != sheet:
        raise ValueError(f"These answers are for an older sheet. Answer {', '.join(ids)} from {file} (sheet {sheet}) in `places`.")
    if clash := sorted(answers.keys() & twice):
        raise ValueError(f"{', '.join(clash)} stood for two places on sheets that were made at the same time. The places are now {', '.join(ids)}, {file}.")
    if places is not None and not answers:
        raise ValueError(f'Answer {", ".join(ids)} from {file} with drop or keep, such as places={{"sheet": "{sheet}", "{ids[0]}": "drop"}}.')
    if unknown := sorted(answers.keys() - {"ALL"} - known):
        raise ValueError(f"There is no place {', '.join(unknown)}. There are {', '.join(ids)} (sheet {sheet}).")
    if wrong := sorted(number for number, said in answers.items() if said not in ("drop", "keep")):
        raise ValueError(f"Answer {', '.join(wrong)} with drop, which opens it, or keep.")
    return {number: answers.get(number, answers.get("ALL")) for number in ids if number in answers or "ALL" in answers}, sheet


def _laid_on(source, plate, mask):
    """(plate, its shift [x, y] or None): a picture that came back a pixel or two beside the source, laid on it as the removal join does."""
    import numpy as np
    from scipy import ndimage
    from draft_join import align_thing

    if min(mask.shape) < 48 or np.array_equal(source[~mask], plate[~mask]):
        return plate, None
    away = ndimage.binary_dilation(mask, iterations=max(4, round(max(mask.shape) * 0.012)))
    laid, facts = align_thing(source[..., :3], plate[..., :3], exclude=away, ground=False, local=False, whole_draft=True, max_scale_delta=0.06, max_shift_frac=0.06)
    if not facts["used_global"]:
        return plate, None
    return np.dstack([np.asarray(laid)[..., :3], plate[..., 3]]), facts["shift_xy_px"]


def _shoulder_sheet(source, row, pivot, dest, *, elbow=None):
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage

    x, y = (round(v) for v in pivot)
    outline = row["mask"] >= .5
    if not (0 <= y < outline.shape[0] and 0 <= x < outline.shape[1]):
        raise ValueError("The shoulder is outside the canvas.")
    pixels = source[..., :3].copy()
    edge = outline ^ ndimage.binary_erosion(outline)
    pixels[edge] = (255, 0, 255)
    preview = Image.fromarray(pixels)
    draw = ImageDraw.Draw(preview)
    draw.line((x-10, y, x+10, y), fill="yellow", width=3)
    draw.line((x, y-10, x, y+10), fill="yellow", width=3)
    inside = bool(outline[y, x])
    label = "Shoulder inside outline" if inside else "Shoulder outside outline"
    draw.text((x+12, y+4), label, fill="white", stroke_width=2, stroke_fill="black")
    report = {"point": pivot, "inside": inside, "element": row["name"]}
    if elbow is not None:
        ex, ey = (round(v) for v in elbow)
        if not (0 <= ey < outline.shape[0] and 0 <= ex < outline.shape[1]):
            raise ValueError("The elbow is outside the canvas.")
        draw.line((ex-10, ey, ex+10, ey), fill="cyan", width=3)
        draw.line((ex, ey-10, ex, ey+10), fill="cyan", width=3)
        draw.text((ex+12, ey+4), "Elbow" if outline[ey, ex] else "Elbow outside outline",
                  fill="white", stroke_width=2, stroke_fill="black")
        report["elbow"] = {"point": elbow, "inside": bool(outline[ey, ex])}
    preview.save(dest / "outline-preview.png")
    return report
