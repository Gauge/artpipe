"""A garment that a removal took off a figure, as `layerise` lifts it: which paint is its own, what of it stayed without an outline, and what lay
over it. The join mask of a removal is no outline: it holds all that the drawing changed, also shade, redrawn skin and the clothes beside it."""
from pathlib import Path

RIM = .006           # share of the longer side by which the finder's outline may run onto what lies beside the garment
SURER = 8            # levels by which the paint must be nearer to what stays than to the garment
DRAWN = .05          # least share of the cloth under long thin ink: from here on the art is drawn in lines
LINE = 2             # pixels beside the garment's own paint in which paint that both have is still the garment's


def _least(picture, use, own, at, reach):
    """The least step in colour from each pixel of `own` (rows, at `at`) to the paint of `picture` within `reach`, where `use` (bool or None) allows it."""
    import numpy as np

    y, x = at
    best = np.full(len(y), 765, np.int32)
    wide = np.pad(picture.astype(np.int16), ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    may = None if use is None else np.pad(use, reach)
    for v in range(2 * reach + 1):
        for u in range(2 * reach + 1):
            step = np.abs(wide[y + v, x + u] - own).max(axis=1)
            best = np.minimum(best, step if may is None else np.where(may[y + v, x + u], step, 765))
    return best


def to_its_paint(before, after, outline, over=None):
    """`outline` (bool) without the strip along its rim that shows what lies beside or behind the garment: paint found just outside it, or at the
    same place in the picture without it (`after`), and not in the garment near there. Paint that both have, such as the black of a line before a
    dark ground, stays only next to paint that is surely the garment's. `over`: what lies on the garment, which says nothing here."""
    import numpy as np
    from scipy import ndimage

    reach = max(4, round(RIM * max(outline.shape)))
    away = ndimage.distance_transform_edt(np.pad(outline, 1, mode="edge"))[1:-1, 1:-1]
    deep = away > reach
    deep |= outline & (away >= 2) & (away >= ndimage.maximum_filter(away, 3) - .01)        # the middle of a strap, which is thin
    band = (away > 0) & (away <= reach) & ~(deep & (away >= 3))
    beyond = ~outline
    if over is not None:
        band, beyond = band & ~over, beyond & ~over
    near = deep & ~band & (away <= reach + 3)
    if not band.any() or not deep.any():
        return outline

    def beside(at):
        own = before[at].astype(np.int16)
        return own, np.minimum(_least(before, beyond, own, at, reach + 3), _least(after, None, own, at, 2))
    at = np.nonzero(band)
    own, other = beside(at)
    nearer = np.zeros(outline.shape, np.float32)
    nearer[at] = np.clip(_least(before, deep, own, at, reach + 3) - other, -60, 60)
    nearer = np.where(band, ndimage.gaussian_filter(nearer, .8), 0)
    own_paint = band & (nearer < -SURER)
    at = np.nonzero(near)
    own_paint[at] = beside(at)[1] > 2 * SURER
    ring = near | deep & band
    wide = lambda m: ndimage.gaussian_filter(m.astype(np.float32), 2 * reach)  # noqa: E731
    told = wide(own_paint & ring) > .3 * np.maximum(wide(ring), 1e-6)       # else the garment itself looks like the ground there
    unsure = band & (abs(nearer) <= SURER) & told & (ndimage.distance_transform_edt(~own_paint) > LINE)
    out = outline & ~(band & (nearer > SURER) | unsure)
    out &= ~(ndimage.binary_dilation(outline & ~out, iterations=2) & ~ndimage.binary_opening(out) & ~deep)     # crumbs beside what went
    ids, _ = ndimage.label(out)
    out &= np.isin(ids, np.setdiff1d(ids[deep & out], 0))
    ids, _ = ndimage.label(outline & ~out & ndimage.binary_fill_holes(out))
    return out | (ids > 0) & (np.bincount(ids.ravel())[ids] < 24)


def what_left(before, after, outline, named):
    """`outline` (bool) without what of `named`, the outlines that the caller added to the garment, the picture without it still shows: asked for a
    strap in a box, the finder takes the shirt beneath along. Only a place of a tenth of it or more counts, as all cloth has the same paint here and there."""
    import numpy as np
    from scipy import ndimage

    at = np.nonzero(named & outline)
    if not len(at[0]):
        return outline
    reach, still = max(4, round(RIM * max(outline.shape))), np.zeros_like(outline)
    still[at] = _least(after, None, before[at].astype(np.int16), at, reach) <= 2 * SURER
    still = ndimage.binary_opening(ndimage.median_filter(still, 2 * LINE + 1), iterations=LINE + 1)
    ids, _ = ndimage.label(still, np.ones((3, 3)))
    still &= np.bincount(ids.ravel())[ids] >= .1 * len(at[0])
    if not still.any():
        return outline
    ids, _ = ndimage.label(outline & ~still, np.ones((3, 3)))               # and no crumbs at its edge
    return (ids > 0) & (np.bincount(ids.ravel())[ids] >= 24)


def _line(picture, after, cloth, over):
    """(bool: the drawn line round `cloth`, bool: what is as dark beyond it), or None where the art has no drawn outline. Art in lines has them in the cloth too:
    a dark rim alone may be the shade the garment throws. The line is whole: as wide as its ink runs, and beside ground that is as dark,
    also without the garment (`after`), as wide as elsewhere."""
    import numpy as np
    import photo_rim
    from scipy import ndimage

    reach = 2 * max(3, round(max(cloth.shape) / 300))
    ids, _ = ndimage.label(photo_rim.seen_ink(picture, None, reach), np.ones((3, 3)))
    long, within = np.bincount(ids.ravel()) >= 8 * reach, ndimage.distance_transform_edt(cloth) > 2 * reach
    long[0] = False
    line = np.logical_or(*photo_rim.drawn_line(picture, after, cloth, reach))
    if not line.any() or not within.any() or long[ids][within].mean() < DRAWN:
        return None
    ink = np.median(picture[line], axis=0)
    dark = ndimage.median_filter(picture.max(axis=2), 3) <= ink.max() + 3 * SURER            # printed dots are no edge
    inner = ndimage.binary_opening(cloth & ~(dark & (ndimage.distance_transform_edt(cloth) <= reach)), iterations=1)
    far = ndimage.distance_transform_edt(~inner)
    ground = ndimage.binary_dilation(after.max(axis=2) <= ink.max() + 3 * SURER, iterations=LINE)
    ground |= ndimage.distance_transform_edt(~(dark & (far > reach) & (far <= reach + 2))) <= reach + 1         # and dark paint that runs on is no line
    ends = dark & ~ground & ndimage.binary_dilation(~dark & ~inner) & (far <= reach) & ndimage.binary_dilation(line, iterations=LINE)
    width = np.median(far[ends]) + .5 if ends.any() else LINE + 1
    whole = dark & ~over & (far > 0) & (far <= np.where(ground, width, reach))
    return ndimage.binary_propagation(ndimage.binary_dilation(inner) & whole, mask=whole), dark & ground & (far > width + 1)


def without_flecks(item, picture, after, outline, over=None):
    """The lifted garment without what of the ground the cutout brought along at its rim; that rests with the ground. Judged is each piece of the rim beyond
    `outline` (its own paint, bool), never a pixel: one that `after`, the picture without the garment, shows too, or that has the paint beside it
    and not the garment's, leaves. A drawn outline (`_line`) stays, and whole."""
    import numpy as np
    from scipy import ndimage

    old = np.asarray(item["rgba"])
    solid, over = old[..., 3] > 127, np.zeros(outline.shape, bool) if over is None else over
    reach = max(4, round(RIM * max(solid.shape)))
    deep = ndimage.distance_transform_edt(np.pad(solid, 1, mode="edge"))[1:-1, 1:-1] > reach
    if not (solid & outline).any() or not deep.any():
        return
    line, beside = _line(picture, after, outline, over) or (np.zeros_like(solid), np.zeros_like(solid))
    body = outline & ~beside | line
    extra = solid & ~body & ~over
    at, gone = np.nonzero(extra), solid & outline & ~body
    if len(at[0]):
        own, beyond = picture[at].astype(np.int16), ~ndimage.binary_dilation(solid | body, iterations=LINE + 1)
        here, there = (np.zeros(solid.shape, np.float32) for _ in range(2))
        here[at], there[at] = _least(picture, deep, own, at, reach + 3), np.minimum(_least(picture, beyond, own, at, reach + LINE + 1), _least(after, None, own, at, LINE))
        ids, n = ndimage.label(extra, np.ones((3, 3)))
        ground = extra & (there <= np.maximum(here, 2 * SURER))
        most = lambda m: ndimage.uniform_filter(m.astype(np.float32), 2 * LINE + 1, mode="nearest")  # noqa: E731
        whole = np.append(False, ndimage.mean(ground, ids, range(1, n + 1)) > .5)[ids]
        gone |= whole | extra & (most(ground) > .5 * most(extra))               # a fleck that hangs on its line is a piece of its own
    kept = (solid | line) & ~gone
    near = ndimage.binary_dilation(kept != solid, iterations=2 * LINE) & ~over              # there its edge is a new one: even, without crumbs
    kept = np.where(near, (ndimage.gaussian_filter(kept.astype(np.float32), 1.2, mode="nearest") > .5) & (kept | solid | line | beside), kept)
    ids, _ = ndimage.label(ndimage.binary_fill_holes(kept) & ~kept & near)
    kept |= (ids > 0) & (np.bincount(ids.ravel())[ids] < 24)
    ids, _ = ndimage.label(kept, np.ones((3, 3)))
    kept &= np.bincount(ids.ravel())[ids] >= 24
    soft = np.where(kept, 1, ndimage.gaussian_filter(kept.astype(np.float32), .7, mode="nearest"))
    where = ndimage.distance_transform_edt(~(kept & (solid | line)), return_distances=False, return_indices=True)
    rgba = old.copy()
    rgba[near] = np.where(kept[..., None], np.dstack([np.where(solid[..., None], old[..., :3], picture[..., :3]), np.where(solid & ~line, old[..., 3], 255)]),
                          np.dstack([old[..., :3][tuple(where)], np.where(soft < .1, 0, soft * 255)])).astype(np.uint8)[near]
    changed = (rgba != old).any(axis=2)
    if changed.any():
        item["matte_rim"] = changed | (False if item.get("matte_rim") is None else np.asarray(item["matte_rim"]))
        item["rgba"] = rgba


def removal_facts(mask_path, shape):
    """What the removal beside a join mask knows, or None where there is none: {"word", "outline" (bool: the garment with what goes with it, by its
    outlines and not by all that the drawing changed), "stays" [{"number", "name", "mask" or None, "touches"}], "named" (bool: what of the outline
    the caller added)}."""
    import numpy as np
    from PIL import Image
    from remove_shared import _load_saved_report

    folder = Path(mask_path).parent
    folder = folder.parent if folder.name == "candidates" else folder
    doc = _load_saved_report(folder)[0]
    if not doc or not isinstance(doc.get("outlines"), list):
        return None

    def read(name):
        if not name or not (folder / name).is_file():
            return None
        with Image.open(folder / name) as im:
            mask = np.asarray(im.convert("L")) >= 128
        return mask if mask.shape == tuple(shape) and mask.any() else None
    outline = read(doc.get("target_mask") or "target.png")
    if outline is None:
        return None
    stays, used, named = [], doc.get("used_outlines") or {}, np.zeros(outline.shape, bool)
    said = {ref.get("number"): role for role in ("stays", "goes_too") for ref in used.get(role) or ()}
    for row in doc["outlines"]:
        mask, role = read(row.get("mask")), said.get(row.get("number"), row.get("role"))
        if role in ("goes", "goes_too") and mask is not None:
            named |= mask & ~outline if role == "goes_too" else False
            outline = outline | mask
        elif role in ("stays", "part"):
            stays.append({"number": row.get("number"), "name": str(row.get("name")), "mask": mask, "touches": bool(row.get("touches_target"))})
    label = doc.get("label")
    return {"word": label if label and label != "marked thing" else None, "outline": outline, "stays": stays, "named": named}


def lies_over(said, facts, name):
    """([(word, bool mask or None)], notes): what the caller says lies over a lifted garment, by the numbers of the removal's sheet or in words.
    Where nothing is said, what stayed and touches the garment is named in a note, as only an eye knows which of it lies on top."""
    stays = (facts or {}).get("stays") or []
    if said is None:
        near = ", ".join(f"#{r['number']} {r['name']}" for r in stays if r["touches"])
        return [], [f"{near} touched {name}. Where one of them lay over it, it has a gap: name those numbers in `over`, and the cloth beneath them is completed."] if near else []
    covers = []
    for one in said:
        word = str(one).strip()
        token = word.removeprefix("#")
        number = int(token) if token.removeprefix("-").isdecimal() else None
        row = next((r for r in stays if r["number"] == number or number is None and r["name"].lower() == word.lower()), None)
        if number is not None and row is None:
            there = ", ".join(f"#{r['number']} {r['name']}" for r in stays) or "none that stayed"
            raise ValueError(f"over names #{number}, and the sheet of that removal has {there}. Say it in words where it has no number.")
        covers.append((row["name"], row["mask"]) if row else (word, None))
    return covers, []


def garment_pieces(before, after, facts, answers, dest):
    """(bool: the garment with its pieces, bool: what else left, rows, notes). What left the picture with the garment and has no outline of its
    own, such as a buckle or a button, is numbered on `questions/pieces.png`: it is taken where it lies within the garment or has its paint.
    `answers` name the sign of that sheet beside the numbers, for another draft gives the same numbers to other pieces."""
    import hashlib
    import numpy as np
    import layer_leftovers
    import layer_steps
    from cutout import split_places_sheet
    from PIL import Image, ImageDraw
    from scipy import ndimage

    held = np.any([np.zeros(before.shape[:2], bool), *(r["mask"] for r in facts["stays"] if r["mask"] is not None)], axis=0)
    named = what_left(before, after, facts["outline"] & ~(facts["named"] & held), facts["named"])
    outline, scene = to_its_paint(before, after, named, held & ~named), np.ones(before.shape[:2], bool)
    rows = [{"name": "ground", "role": "scene", "mask": scene}, *({"name": r["name"], "role": "object", "mask": r["mask"] & ~outline} for r in facts["stays"] if r["mask"] is not None)]
    found = layer_leftovers.went_along(before, after, outline, rows)[0]
    ids, n = ndimage.label(outline, np.ones((3, 3)))
    size = np.bincount(ids.ravel())
    within = ndimage.binary_fill_holes(outline)

    def share(piece, picture, where):
        """How much of the paint of `piece` is found in `picture` at `where`."""
        bins = np.zeros((16, 16, 16), int)
        np.add.at(bins, tuple((picture[where] >> 4).T), 1)
        return ndimage.binary_dilation(bins >= max(4, np.count_nonzero(where) / 2000))[tuple((before[piece] >> 4).T)].mean()
    for k in np.flatnonzero(size < .01 * size[1:].max(initial=0)):          # a speck in the paint of what stays round it is none of the garment's
        speck = ids == k
        if k and share(speck, before, ndimage.binary_dilation(speck, iterations=6) & ~ndimage.binary_dilation(speck)) > .5:
            outline = outline & ~speck
    out, left, told = outline.copy(), np.zeros_like(outline), []
    ids_ = [f"N{k}" for k in range(1, len(found) + 1)]
    sign = layer_steps.numbers_sign("pieces", [hashlib.blake2b(np.packbits(piece).tobytes(), digest_size=8).hexdigest() for piece in found])
    said, given = split_places_sheet(answers or {})
    wrong, answers = sorted(set(said) - set(ids_)), said if given == sign else {}
    for k, piece in enumerate(found, 1):
        y, x = np.nonzero(piece)
        around = ndimage.binary_dilation(piece, iterations=12) & ~outline
        own = bool((piece & within).sum() > .5 * piece.sum() or share(piece, before, outline) > max(.5, 2 * share(piece, after, around)))
        take = {"take": True, "drop": False}.get(answers.get(f"N{k}"), own)
        (out if take else left)[piece] = True
        told.append({"id": f"N{k}", "at": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], "pixels": int(piece.sum()), "taken": take, "answered": f"N{k}" in answers, "sheet": sign})
    ids, n = ndimage.label(ndimage.binary_fill_holes(out) & ~out)           # a seam between a piece and its garment is the garment's, and so is a button that went
    went, size = np.abs(before.astype(np.int16) - after).max(axis=2) > 24, np.bincount(ids.ravel())
    full = (size < 24) | (size < .01 * out.sum()) & (np.bincount(ids.ravel(), went.ravel()) > .5 * size)
    out |= full[ids] & (ids > 0) & ~held
    line = lambda m: ndimage.binary_dilation(m, iterations=2) & ~m  # noqa: E731
    pale = np.where(out[..., None], before, (before * .4 + 150).astype(np.uint8))
    pale[line(out)] = (0, 170, 0)
    pale[line(left)] = (230, 90, 0)
    grow = max(1., 1400 / max(before.shape))
    sheet = Image.fromarray(pale).resize((round(before.shape[1] * grow), round(before.shape[0] * grow)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(sheet)
    for row in told:
        x, y = row["at"][2] * grow + 4, row["at"][1] * grow
        draw.text((x, y), row["id"], fill=(0, 110, 0) if row["taken"] else (200, 60, 0), stroke_width=2, stroke_fill="white", font_size=24)
    (Path(dest) / "questions").mkdir(parents=True, exist_ok=True)
    if told:
        draw.text((8, 8), f"sheet {sign}", fill="black", stroke_width=2, stroke_fill="white", font_size=24)
    sheet.save(Path(dest) / "questions" / "pieces.png")
    if said and not found:
        raise ValueError("pieces answers a sheet of numbers, and here is no numbered piece: leave it out.")
    if said and given != sign:
        raise ValueError(f"These answers are for {'an older sheet' if given else 'a sheet they do not name'}, and a number may stand for another piece here. Look at questions/pieces.png "
                         f'(sheet {sign}, {", ".join(ids_)}) and answer with "pieces": {{"sheet": "{sign}", "{ids_[0]}": "drop"}} or "take".')
    if wrong:
        raise ValueError(f"pieces names {', '.join(wrong)}, and there are {', '.join(ids_)} on questions/pieces.png (sheet {sign}).")
    names = lambda which: ", ".join(r["id"] for r in told if r["taken"] == which)  # noqa: E731
    notes = [f"What is taken is outlined in green on questions/pieces.png{', with ' + names(True) if names(True) else ''}"
             + (f"; {names(False)} left too and is taken for shade or ground (orange)" if names(False) else "")
             + (f'. Answer with "pieces": {{"sheet": "{sign}", "{ids_[0]}": "drop"}} or "take"' if told else "")
             + ". A piece of the garment that is outside the green line stayed on the figure: name it in `goes_too` of the removal and draw that again."]
    return out, left, told, notes
