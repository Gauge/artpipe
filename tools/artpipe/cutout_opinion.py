"""An independent alpha for review, and a trimap for places the caller drops."""

MODELS = {"ben2", "feynobg", "lucida", "birefnet_dynamic"}
COVERED = "covered or changed"
REPAINTED = "repainted subject"
COMPARISON_KINDS = {COVERED, REPAINTED}
TAKEN = "taken by rims"
UNCLEAR = "left by rims"


def external(step):
    value = step.get("second_opinion")
    return value if value and value not in MODELS | {"off", "auto"} else None


def engine_for(step, primary):
    asked = step.get("second_opinion") or "off"
    if asked != "auto":
        return asked if asked in MODELS else None
    if primary == "alpha" and not step.get("opinion_source"):
        return None
    return "feynobg" if primary == "ben2" else "ben2"


def detached(primary):
    """Find every separate piece with solid alpha; never silently discard it."""
    import numpy as np
    from scipy import ndimage as ndi

    labels, count = ndi.label(primary > 0, np.ones((3, 3)))
    if count < 2:
        return []
    sizes = np.bincount(labels[primary >= 128], minlength=count + 1)
    biggest = int(sizes[1:].argmax()) + 1
    visible = [int(i) for i in np.flatnonzero(sizes[1:]) + 1 if i != biggest]
    tiny = [i for i in visible if sizes[i] < max(4, sizes[biggest] / 10000)]
    pieces = [detached_offer(labels == i, int(sizes[i]), "separate from the main silhouette")
              for i in visible if i not in tiny]
    if tiny:
        pieces.append(detached_offer(np.isin(labels, tiny), int(sizes[tiny].sum()),
                                    "small loose pieces" if len(tiny) > 1 else "separate from the main silhouette"))
    return pieces


def detached_offer(mask, pixels, reason):
    ys, xs = mask.nonzero()
    return {"kind": "detached piece", "mask": mask, "pixels": pixels, "reason": reason,
            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]}


GONE = "this number is no open place any more"


def with_detached(primary, rules, *, pieces=None):
    if pieces is None:
        pieces = detached(primary)
    if not pieces:
        return rules
    import numpy as np

    comparison = [rule for rule in rules if rule["kind"] in COMPARISON_KINDS]
    claimed = np.zeros(primary.shape, dtype=bool)
    for rule in comparison:
        claimed |= rule["mask"]
    output = comparison.copy()
    for row in [*pieces, *(rule for rule in rules if rule["kind"] not in COMPARISON_KINDS)]:
        mask = row["mask"] & ~claimed
        if mask.any():
            ys, xs = np.nonzero(mask)
            output.append({**row, "mask": mask, "pixels": int(mask.sum()),
                           "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
            if row["kind"] == "detached piece":
                claimed |= mask
    return output


def offers(primary, alternate, rules, *, hard=False):
    import numpy as np
    from scipy import ndimage as ndi
    from cutout import MAX_OFFERS

    if primary.shape != alternate.shape:
        raise ValueError("Second matte has a different size than the primary cutout.")
    delta = alternate.astype(np.int16) - primary
    found = []
    for deviation in (delta, -delta):
        labels, _ = ndi.label(deviation >= (128 if hard else 40), np.ones((3, 3)))
        if not labels.any():
            continue
        # Attach each nearby fractional rim to its closest disagreement, without bridging places.
        if not hard:
            distance, index = ndi.distance_transform_edt(labels == 0, return_indices=True)
            support = (deviation > 0) & (distance <= 3)
            labels[support] = labels[tuple(index[:, support])]
        for index, box in enumerate(ndi.find_objects(labels), 1):
            part = labels[box] == index
            strength = deviation[box][part]
            if (strength >= 40).sum() >= (1 if hard else 5):
                found.append((int(strength.sum()), index, box, labels))
    claimed = np.zeros(primary.shape, dtype=bool)
    result = []
    for _, index, (ys, xs), labels in sorted(found, reverse=True, key=lambda row: row[0])[:MAX_OFFERS]:
        mask = labels == index
        result.append({"kind": "model difference", "mask": mask, "pixels": int(mask.sum()),
                       "box": [xs.start, ys.start, xs.stop, ys.stop], "reason": "the two mattes differ"})
        claimed |= mask
    for rule in rules:
        mask = rule["mask"] & ~claimed
        if mask.any():
            ys, xs = np.nonzero(mask)
            result.append({**rule, "mask": mask, "pixels": int(mask.sum()),
                           "box": [int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1]})
    return result


ROOM = 192      # pixels ViTMatte sees around an edge. With 32 it took bits of the ground beside it for the thing.


def _around(mask, margin):
    """The rows and columns of a mask with room around it."""
    import numpy as np

    used = [np.flatnonzero(mask.any(axis=axis)) for axis in (1, 0)]
    return tuple(slice(max(0, int(axis[0]) - margin), int(axis[-1]) + margin + 1) for axis in used)


def _thin(shape, wide):
    """The sections of `shape` that `wide`, its opening, lost. A corner loses its tip too, but that is no section."""
    import numpy as np
    from scipy import ndimage as ndi

    lost = shape & ~wide
    if not wide.any():
        return lost
    labels, _ = ndi.label(lost, np.ones((3, 3)))
    long = np.unique(labels[lost & ~ndi.binary_dilation(wide, np.ones((3, 3)), iterations=2)])
    return np.isin(labels, long[long > 0])


def _tips(corners, wide):
    """The pixels round every sharp corner of an outline where it is too narrow for a sure middle, but widens to `wide`.

    An area that is a needle as a whole has no such corner, it goes to its end."""
    import numpy as np

    tips, points = np.zeros_like(wide), np.asarray(corners, float)
    points = points[(points != np.roll(points, 1, axis=0)).any(axis=1)]
    y, x = np.ogrid[:wide.shape[0], :wide.shape[1]]
    for at, one, two in zip(points, np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)):
        one, two = (one - at) / np.linalg.norm(one - at), (two - at) / np.linalg.norm(two - at)
        half = np.arccos(np.clip(one @ two, -1, 1)) / 2
        if half > np.pi / 7:
            continue                                # a blunt corner loses its tip on its own
        reach = 4.5 / np.sin(max(half, .01)) + 2    # so far in, less than three pixels lie between the two soft sides
        away = (x - at[0]) ** 2 + (y - at[1]) ** 2
        ahead = (x - at[0]) * (one + two)[0] + (y - at[1]) * (one + two)[1] > 0
        if (wide & ahead & (away <= (reach + 4) ** 2)).any():
            tips |= away <= reach ** 2
    return tips


def _fit_edge(source, old, change, value, info, *, alternate, named, literal, device, work_dir):
    """(alpha, pixels it settled) after `change` takes `value` and ViTMatte fits the three pixels around it."""
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from scipy import ndimage as ndi
    from tempfile import TemporaryDirectory
    import layer_matte

    new = np.where(change, value, old).astype(np.uint8)
    band = change if literal else ndi.binary_dilation(change, iterations=3)
    guide = layer_matte.make_trimap(new / 255.0, 3)
    core, ground = change, np.zeros_like(change)
    if value == 0:
        ground = ndi.binary_erosion(change)
        if alternate is not None:
            ground = change & ((alternate <= 12) | (ground & (alternate < 128)))
            guide[band & ~ground & (alternate >= 128) & (old >= 250)] = 255
    if named:
        # Every connected thin piece of a supplied outline must have a trimap seed.
        labels, _ = ndi.label(change)
        core = ndi.binary_erosion(change)
        core |= change & ~np.isin(labels, np.unique(labels[core]))
        guide[core] = value
        if value == 0:
            ground |= core
    if value == 0:
        guide[ground if ground.any() else change] = 0
    if "line" in info:
        guide[change] = value
    if "area" in info:
        # Keep locally thin sections that would vanish on the way to the three-pixel core.
        thin, inner = np.zeros_like(change), change
        for _ in range(3):
            inset = ndi.binary_erosion(inner, border_value=1)
            thin |= _thin(inner, ndi.binary_dilation(inset))
            inner = inset
        core = inner | thin
        core |= ndi.binary_closing(core, np.ones((3, 3))) & change      # where a section grows wider a pixel may fall between
        core &= ~_tips(info["area"], inner)
        guide[band & ~core] = 128
        guide[core] = value
    guide[~band] = np.select([new[~band] >= 250, new[~band] <= 12], [255, 0], 128)     # a soft edge near by is no evidence
    rect = _around(band, ROOM)
    with TemporaryDirectory(prefix="cutout-trimap-", dir=work_dir) as work:
        src, tri, mask = (Path(work) / name for name in ("source.png", "trimap.png", "mask.png"))
        Image.fromarray(np.ascontiguousarray(source[rect])).save(src)
        Image.fromarray(guide[rect]).save(tri)
        layer_matte.vitmatte([{"input": str(src), "trimap": str(tri), "out_mask": str(mask)}], device=device)
        with Image.open(mask) as im:
            new[rect] = np.where(band[rect], np.asarray(im), new[rect])
    settled = band.copy()
    if "area" in info:
        new[core] = value
        new[band] = (np.minimum if value == 0 else np.maximum)(new[band], old[band])
        settled &= new != old
    if "line" in info:
        new[change] = value
        if value == 0:
            # A drop line clears its core and can soften adjoining partial pixels.
            # It may neither paint new coverage nor trim solid pixels outside the line.
            beside = band & ~change
            new[beside] = np.where(old[beside] < 255, np.minimum(new[beside], old[beside]), 255)
            settled &= change | (new != old)
    return new, settled


def repair(image, source, alternate, offered, places, *, hard=False, device="auto", work_dir=None,
           named=(), order=None, refit=True, despill=True, edit_report=None, alpha_ceiling=None,
           colour_source=None, colour_report=None, answer_look=None, rims_before=None, rims_done=None):
    """Apply the answers one after the other, in the order of the list.

    Each one sees the cutout as the one before left it and is finished, edge and colour included, before the
    next begins. Later entries win by that alone, and what an answer changed is the difference it made.

    Rims comes last. It leaves out what keep, other or a wand has set here and what an earlier pass has done
    (`rims_done`), as long as no answer has moved the edge or put other pixels there. A rims place after an
    `other` works on what that brought in. `rims_before` is the cutout before that pass, from which keep takes a place back."""
    import numpy as np
    from scipy import ndimage as ndi
    from cutout import MAX_OFFERS, finish_alpha, normalize_places, unmix_reach
    from cutout_colour import SETTLED, hard_rims, rim_parts, rims, still_done, strands
    from cutout_places import OPEN, asks_rims, box_place, place_action, unique_order, wand_place, wand_region
    from cutout_questions import rims_left, rims_taken
    import cutout_look
    import cutout_wand
    from layer_fill_flat_pixel import detect_fill_style, snap_alpha_grid
    import layer_matte

    answers = normalize_places(places)
    numbered = {str(o.get("id") or f"P{o.get('number') or i}").upper(): o
                for i, o in enumerate(offered, 1)}
    named_by_id = {f"N{i}": row for i, row in enumerate(named, 1)}
    order = unique_order(order if order is not None else [*answers.items(), *((oid, None) for oid in named_by_id)])
    explicit = {oid for oid, _ in order if oid in numbered}
    answered, actions, rows = set(), {"drop": [], "keep": [], "other": []}, []
    for oid, action in order:
        if oid in named_by_id:
            info, mask = named_by_id[oid]
            rows.append((oid, place_action(info), info, mask, True))
            continue
        if oid != "ALL" and oid not in numbered:
            rows.append((oid, action, {"reason": GONE}, None, False))
            continue
        keys = [oid] if oid != "ALL" else [
            key for key, offer in numbered.items() if key not in explicit and offer.get("sheet", offer["kind"]) not in (TAKEN, cutout_look.KIND) and (
                action != "other" or offer.get("sheet", offer["kind"]) in {"model difference", "detached piece", REPAINTED})]
        for key in keys:
            answered.add(key)
            actions[action].append(key)
            rows.append((key, action, numbered[key], numbered[key]["mask"], False))
        if not keys and not explicit:
            rows.append((oid, action, {"reason": "no remaining numbered place takes this answer"}, None, False))
    if alternate is None and (missing := [oid for oid, action, info, *_ in rows if action == "other" and "matte" not in info]):
        raise ValueError(f"{missing[0]} has no second matte to take from.")

    style = detect_fill_style(source) if hard and rows else None
    colour_source = source if colour_source is None else colour_source
    def cells(matte):
        return snap_alpha_grid(matte >= 128, style).astype(np.uint8) * 255 if hard else matte

    if alternate is not None and rows:
        alternate = cells(alternate)
    margin = ROOM + 8 + unmix_reach(image.shape)
    clean = despill if not hard and despill != "strands" else False
    out, looks = image.copy(), []
    rimmed = asks_rims(despill, [info for info, _ in named])
    given_back = np.zeros(image.shape[:2], bool)    # what keep took back from rims
    held = np.zeros(image.shape[:2], bool)          # what an answer of this call has settled for good
    lent, replaced = held.copy(), held.copy()       # what `other` has settled, and the pixels it brought in
    asked = {True: held.copy(), False: held.copy()}     # where rims shall work, and where not
    everywhere = despill == "rims"

    def extent(action, info, mask, authored):
        """The pixels this answer is about."""
        if mask is None:
            return None, info.get("reason", "no outline was found")
        if style:
            points, shut = np.zeros_like(mask), [note["point"] for note in info.get("wand", []) if "too_large" in note]
            for x, y in info.get("points", []):
                points[int(y), int(x)] = [int(x), int(y)] not in shut
            mask = (snap_alpha_grid(mask, style, minimum=0 if "line" in info else 1/3)
                    | snap_alpha_grid(points, style, minimum=0))
        elif action == "other" and authored and info.get("other") is not True and not box_place(info):
            mask = ndi.binary_dilation(mask, iterations=3)
        elif not refit and action == "drop" and info.get("kind") in ("rim", "smudge"):
            faint = (out[..., 3] > 0) & (out[..., 3] < (64 if info["kind"] == "smudge" else 128))
            mask = mask | (ndi.binary_dilation(mask, iterations=2) & faint)
        return (mask, None) if mask.any() else (None, "the outline does not cover a third of any cell")

    def applied(action, info, authored, wand, mask, rect):
        """The answer's crop of the cutout after it, or in words why nothing is to do there."""
        before, paint = out[rect], source[rect]
        old = before[..., 3]
        after = before.copy()
        if action == "despill":
            mode, partial = info["despill"], mask & (old > 0) & (old < 255)
            colours = (strands(colour_source[rect], old, region=partial) if mode == "strands"
                       else finish_alpha(paint, old, despill=mode, canvas=image.shape))
            after[partial, :3] = colours[partial, :3]
            return after, "no fractional edge colour in this place changed"
        if action == "keep" and info.get("kind") == TAKEN:
            if rims_before is None:
                return after, "the cutout before rims is not at hand"
            mask = mask & (before == image[rect]).all(axis=2)       # an answer before this one stays
            after[mask] = rims_before[rect][mask]
            return after, "the cutout already keeps this place"
        if action == "keep" and not authored:
            shown = image[rect]                      # the place comes back as it was when the sheet showed it
            after[mask] = shown[mask]
            if hard or not refit or not (after != before).any():
                return after, "the cutout already keeps this place"
            # An earlier answer had moved it, and its edge with it: the edge may go back as far as it was shown.
            value = 255 if np.median(shown[mask, 3]) >= 128 else 0
            new, settled = _fit_edge(paint, old, mask, value, {}, alternate=None, named=True, literal=False,
                                     device=device, work_dir=work_dir)
            new = np.clip(new, np.minimum(old, shown[..., 3]), np.maximum(old, shown[..., 3]))
            settled &= ~mask & (new != old)
            coloured = finish_alpha(paint, new, despill=clean, canvas=image.shape)
            after[settled] = np.where((new == shown[..., 3])[..., None], shown, coloured)[settled]
            return after, None
        reason, value = "the cutout already had the requested alpha", 0 if action == "drop" else 255
        if action == "drop" and not old[mask].any():
            return after, "the line meets no cutout paint" if "line" in info else "nothing of the place was left in the cutout"
        second = alternate[rect] if alternate is not None else None
        if "matte" in info:
            second = cells(info["matte"])[rect]
        if action == "other":
            new, settled = np.where(mask, second, old), mask
        elif "area" in info and (old[mask] == value).all():
            return after, reason
        elif hard or not refit or info.get("kind") == "detached piece":
            new, settled = np.where(mask, value, old).astype(np.uint8), mask
        elif wand:
            beside = cutout_wand.rim(paint, old, mask)
            new = cutout_wand.solve(paint, old, mask, beside, device=device, work_dir=work_dir)
            settled = new != old
        else:
            if "area" in info:
                info = {**info, "area": [(x - rect[1].start, y - rect[0].start) for x, y in info["area"]]}
            new, settled = _fit_edge(paint, old, mask, value, info, alternate=second,
                                     named=authored or action == "keep" or info.get("kind") in (COVERED, UNCLEAR, cutout_look.KIND),
                                     literal=authored and box_place(info), device=device, work_dir=work_dir)
        if alpha_ceiling is not None:
            new = np.minimum(new, alpha_ceiling[rect])
        coloured = finish_alpha(paint, new, despill=clean, mixed_core=mask if action == "keep" and "line" in info else None, canvas=image.shape)
        after[settled] = coloured[settled]
        return after, reason

    fitted = [mask[_around(mask, ROOM + 3)].size for _, action, _, mask, _ in rows
              if action in ("drop", "keep") and mask is not None and mask.any()]
    # A wand opens at most its box. Without one, and for rims, the whole picture may be looked at.
    for _, action, info, mask, authored in rows:
        if action == "drop" and mask is None and authored and wand_place(info):
            x0, y0, x1, y1 = info.get("box", (0, 0, *image.shape[1::-1]))
            wide, high = (min(size, int(end - start) + 2 * (ROOM + 3))
                          for size, start, end in zip(image.shape[1::-1], (x0, y0), (x1, y1)))
            fitted.append(wide * high)
    if rimmed and not hard:
        fitted.append(held.size)
    with layer_matte.vitmatte_stays(max(fitted, default=0)):
        for oid, action, info, mask, authored in rows:
            wand = action == "drop" and (info.get("sheet", info.get("kind")) == "possible opening" or authored and wand_place(info))
            if wand and authored and "reason" not in info:
                mask = wand_region(source, info, out[..., 3], alternate is not None)
            if rimmed and action == "despill" and mask is not None:
                if style:
                    mask = snap_alpha_grid(mask, style, minimum=1/3)
                works = info["despill"] == "rims"
                asked[works] |= mask
                asked[not works] &= ~mask
                if works:
                    held &= ~(mask & lent)
                continue
            mask, reason = extent(action, info, mask, authored)
            count = 0
            if mask is not None:
                rect = _around(mask, margin)
                mask, before = mask[rect], out[rect].copy()
                out[rect], reason = applied(action, info, authored, wand, mask, rect)
                changed = np.any(out[rect] != before, axis=2)
                count = int(np.count_nonzero(changed))
                if action in ("keep", "other") or wand:
                    held[rect] |= mask | changed
                    for part, now in ((lent, mask | changed), (replaced, changed)):
                        part[rect] = part[rect] | now if action == "other" else part[rect] & ~mask
                if info.get("kind") == TAKEN and action == "keep":
                    given_back[rect] |= changed
                if action == "drop" and "area" in info and ndi.distance_transform_edt(np.pad(mask, 1)).max() <= OPEN + 1:
                    info["left_pixels"] = int(np.count_nonzero(out[rect][mask, 3]))
                if count and action != "despill":
                    looks.append({"id": oid, "action": action, "rect": rect, "mask": mask, "changed": changed,
                                  "before": before[..., 3], "after": out[rect][..., 3].copy()})
            if authored:
                info["changed_pixels"] = count
            if edit_report is not None:
                edit_report.append({"id": oid, "action": action, "changed_pixels": count,
                                    **({} if count else {"reason": reason})})
        moved_edge = (out[..., 3] != image[..., 3]) & ~given_back
        if rims_done is not None:
            rims_done = still_done(rims_done, moved_edge | replaced, False)
            if answer_look is not None:
                answer_look["rims_done"] = rims_done
        unrimmed, region, rim, fresh, unclear = out, held, held, held, np.zeros_like(held)
        if rimmed:
            region = (everywhere | asked[True]) & ~asked[False]
            rim = rim_parts(out[..., 3])[0] & region
            fresh = region & ~held if rims_done is None else region & ~held & ~rims_done
            if hard:
                out = hard_rims(colour_source, out, region=fresh)
            else:
                out = rims(colour_source, out, region=None if fresh.all() else fresh, named=asked[True],
                           unclear=unclear, device=device, work_dir=work_dir)
    if despill == "strands":
        soft = (out[..., 3] > 0) & (out[..., 3] < 255)
        colours = strands(colour_source, out[..., 3])[soft, :3]
        if colour_report is not None:
            colour_report["despill_changed_pixels"] = int(np.any(out[soft, :3] != colours, axis=1).sum())
        out[soft, :3] = colours
    elif despill == "cells":
        out = finish_alpha(colour_source, out[..., 3], despill=despill, style=style)
        if alpha_ceiling is not None:
            out[out[..., 3] > alpha_ceiling] = 0
    if edit_report is not None and alternate is not None:
        # What is gone at the end although both cutouts call it solid is ground both kept, or damage. The caller has to look.
        gone = (image[..., 3] >= 250) & (alternate >= 250) & (unrimmed[..., 3] < 128)
        taken = {}
        for look in looks:
            if look["action"] == "drop":
                took = gone[look["rect"]] & (look["before"] >= 128) & (look["after"] < 128)
                taken[look["id"]] = int(np.count_nonzero(took))
                gone[look["rect"]] &= ~took
        for row in edit_report:
            if taken.get(row["id"]):
                row["solid_in_both"] = taken[row["id"]]
    if answer_look is not None:
        from cutout_questions import answer_review

        reviewed, questions, moved = answer_review(looks, image[..., 3], unrimmed[..., 3] if rimmed else out[..., 3], alternate)
        answer_look.update(rows=reviewed, questions=questions, moved=moved)
    if rimmed:
        thinned = out[..., 3] < unrimmed[..., 3]
        for oid, action, info, mask, _ in rows:
            if action == "despill" and mask is not None:
                info["changed_pixels"] = count = int(np.count_nonzero(np.any(out != unrimmed, axis=2) & mask))
                if edit_report is not None and info["despill"] == "rims":
                    edit_report.append({"id": oid, "action": action, "changed_pixels": count,
                                        **({} if count else {"reason": "rims found no ground here"})})
        lost, places = rims_taken(unrimmed[..., 3], out[..., 3], TAKEN, MAX_OFFERS)
        doubtful, left = rims_left(unclear & (out[..., 3] >= 128), UNCLEAR, MAX_OFFERS)
        places += left
        if colour_report is not None:
            colour_report["rims_taken"] = lost
            colour_report["rims_unclear"] = doubtful
            colour_report["rims_thinned_pixels"] = int(np.count_nonzero(thinned))
            colour_report["despill_changed_pixels"] = int(np.any(out[..., :3] != unrimmed[..., :3], axis=2).sum())
            if rim.any() and not (rim & fresh).any():
                colour_report["rims_done_already"] = True
        if answer_look is not None:
            answer_look["questions"] = [*answer_look["questions"], *places]
            reach = still_done(ndi.binary_dilation(rim, iterations=SETTLED) & region, replaced & held, False)
            answer_look["rims_done"] = reach if rims_done is None else reach | rims_done
            # An earlier pass keeps its own pixels, so that a place it took can still come back.
            answer_look["rims_before"] = (unrimmed if rims_before is None
                                          else np.where((rims_done if rims_done is not None else reach)[..., None], rims_before, unrimmed))
    touched = ndi.binary_dilation(moved_edge, iterations=2)
    return out, [o for oid, o in numbered.items() if oid not in answered
                 and not (o["kind"] in (TAKEN, UNCLEAR) and (o["mask"] & touched).any())], {
        action: ids for action, ids in actions.items() if ids}
