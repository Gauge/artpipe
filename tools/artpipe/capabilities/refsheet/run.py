"""Front-led, bounded reference sheet production."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial, wraps
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as nd
from paths import code_root
from six_look import small
from .beside import bundles, compared, counted, faults, grouped, label, looked_twice, out_of_place, told as told_beside, told_number, worn as words_of
from .draw import NotReady, ORDER, cutting, draw, job
from .even_camera import calibrate
from .even_light import even, framed, on_flat, out_of_order
from .front_list import complete, corrected, doubts, lines, masks, panels, places_from, shown as with_boxes
from .light import dark_eyes, measure as measure_light, spots, told
from .measure import accents, bounds, register
from .plan import validate
from .things import check_errors, check_tasks, current_errors, add_one, extra, hidden, inside, listed, mirrored, misplaced, missing, on_grey, place, places, sentences, take_off, without, wrong
from . import turn
from .wardrobe import busy, compare, named, observe


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf8")
    temp.replace(path)


def remembered(path):
    """The answers of an earlier run, unless the model had no time for one of them."""
    seen = json.loads(path.read_text()) if path.exists() else None
    return seen if seen and all(seen.values()) else None


def kept(path, make):
    """What a try was asked with, so that a run taken up again asks for the same drawing."""
    if not path.exists():
        save(path, make())
    return json.loads(path.read_text())


def pointed_at(path, view, cut, inventory):
    """The places of the front's things, asked once."""
    if path.exists():
        return json.loads(path.read_text())
    found = places(view, cut, named(inventory))
    if len(found) >= sum(bool(q and q["count"]) for q in inventory.values()):
        save(path, found)
    return found


def edited(take, cut, view, mask, spec, *, cutout_engine=None):
    """(figure, the same on grey) after one masked edit, or None. Outside the mask the figure is the old one, to the pixel."""
    try:
        with Image.open(draw(take, spec)) as image:
            soft = mask.filter(ImageFilter.GaussianBlur(4))
            image = Image.composite(image.convert("RGB").resize(view.size), view, soft)
        image.save(take / "after.png")
        with Image.open(draw(take / "cut", cutting(take / "after.png", cutout_engine=cutout_engine))) as whole:
            fresh = Image.merge("RGBA", (*image.split(), whole.convert("RGBA").getchannel("A")))
    except NotReady:
        raise
    except ValueError:
        return None
    new = Image.composite(fresh, cut, mask)
    return new, on_flat(new)


def new_feet(take, cut, spots, angle, sides, front):
    """(figure, the same on grey, its file, checks) with the foot that points the wrong way turned about its ankle, or None when that does not help."""
    new = turn.flipped(spots, angle, cut) if turn.even(front, sides) else None
    if not new:
        return None
    path = take / "feet.png"
    flat = on_flat(new)
    flat.save(path)
    now = turn.turned(angle, turn.points(path, take / "feet-points", draw), sides, front)
    return (new, flat, path, now) if turn.FEET in now and now[turn.FEET]["value"] <= turn.LIMIT else None


def settle(angle, cut, view, first, things, work, source, seed, *, edit_engine="klein", sampling=None, cutout_engine=None):
    """The chosen view beside the front. What is missing though its place is in sight is added, thing by thing, and the pictures are compared once more:
    the repaired view counts only if less is wrong then. first: (figure, view) of the front. returns (figure, view, answers or None, repairs)"""
    key = f"{angle:03}"

    def where_(figure):
        def of(thing):
            alone = next(iter(places_from([dict(thing, under=None)], first[0]).values()))
            return place(alone, angle, figure, 0.004).getbbox()
        return of

    def asked(figure, name):
        path = work / f"{key}-{name}.json"

        def both():
            rows = compared(first[0], figure, angle, things)
            return rows and looked_twice(first[0], figure, angle, things, rows, where_(figure))
        rows = kept(path, both)
        if rows is None:
            path.unlink()                   # the model was busy: a later run asks again
        return rows
    rows, repairs = asked(cut, "beside"), []
    bad = faults(things, rows) if rows else []
    groups = grouped(things, [n for n, state in bad if state == "missing"])
    # what a garment covers on the front and what both looks see on top of it here
    kinds, shows = places_from(things, first[0]), []
    for name, ns in bundles(things).items():
        if rows and kinds[name]["over"] and hidden(kinds[name], angle) and any(rows[n]["state"] == "seen" for n in ns):
            spot = out_of_place(name, kinds[name], angle, first[0], cut)
            if spot.getbbox():
                shows.append((name, ns, spot))
    if not groups and not shows or len(groups) + len(shows) > 4:
        return cut, view, rows, repairs
    new, shown = cut, view
    for n, (name, ns, spot) in enumerate(shows):
        take, done = work / f"{key}-off{n}", None
        take.mkdir(exist_ok=True)
        if np.asarray(spot).mean() <= 0.12 * 255:
            shown.save(take / "before.png")
            spot.save(take / "mask.png")
            spec = take_off(take / "before.png", take / "mask.png", kinds[name], name, seed + 20 + n,
                            edit_engine=edit_engine, sampling=sampling)
            done = edited(take, new, shown, spot, spec, cutout_engine=cutout_engine)
        repairs.append(dict(view=key, thing=name, what="taken away", seed=seed + 20 + n, taken=bool(done)))
        if done:
            new, shown = done
    for n, group in enumerate(groups):
        name, take = label(things, group), work / f"{key}-add{n}"
        take.mkdir(exist_ok=True)
        thing = next(iter(places_from([dict(things[k], under=None) for k in group], first[0]).values()))
        mask, done = place(thing, angle, new), None
        if mask.getbbox() and np.asarray(mask).mean() <= 0.12 * 255:
            shown.save(take / "before.png")
            if thing["box"][1] < 0.35 * np.ptp(bounds(first[0])[1::2]) + bounds(first[0])[1] and thing.get("zone") not in ("head", "face"):
                mask = turn.beside_head(mask, turn.points(take / "before.png", take / "points", draw))
            mask.save(take / "mask.png")
            spec = add_one(take / "before.png", take / "mask.png", thing, things[group[0]]["name"], angle, source, seed + n,
                           edit_engine=edit_engine, sampling=sampling)
            done = edited(take, new, shown, mask, spec, cutout_engine=cutout_engine)
        repairs.append(dict(view=key, thing=name, what="added", seed=seed + n, taken=bool(done)))
        if done:
            new, shown = done
    if new is cut:
        return cut, view, rows, repairs
    now = asked(new, "beside-after")
    left = faults(things, now) if now else bad
    still = [name for name, ns, _ in shows if now and any(now[n]["state"] == "seen" for n in ns)]
    if now and set(left) <= set(bad) and len(left) + len(still) < len(bad) + len(shows):
        return new, shown, now, repairs
    for repair in repairs:
        repair["taken"] = False
    return cut, view, rows, repairs


def outlined(name, found, view, place_, take):
    """The mask of the thing alone inside a wide place, empty when it is not found there. What touches it on the front, the strap it hangs on or the hand before it, stays."""
    x, y, r, b = found[name]["box"]
    near = [n for n, t in found.items() if n != name and inside(found[name]["box"], t["box"]) < 0.9 and t["box"][0] <= r + 8 and t["box"][2] >= x - 8 and t["box"][1] <= b + 8 and t["box"][3] >= y - 8]
    box = list(place_.getbbox())
    parts = masks(view, [dict(name=n, box=box) for n in [name, *near]], take)
    own, empty = parts.get(0), Image.new("L", view.size)
    if own is None:
        return empty
    # a search for what is not there finds the thing itself: such a part is no neighbour
    others = np.any([np.zeros_like(own), *(m for n, m in parts.items() if n and (m & own).sum() < 0.75 * own.sum())], 0)
    label_, n = nd.label(nd.binary_opening(own & ~others, iterations=2))
    if not n:
        return empty
    sizes = np.bincount(label_.ravel())[1:]
    own = np.isin(label_, 1 + np.flatnonzero(sizes >= 0.1 * sizes.max()))
    own = nd.binary_dilation(own, iterations=max(3, round(0.008 * view.height))) & ~nd.binary_erosion(others, iterations=2)
    return Image.fromarray((own * 255).astype("uint8"))


def mend(best, name, angle, front, inventory, found, take, source, seed, first=None, *,
         edit_engine="klein", sampling=None, cutout_engine=None):
    """One masked edit that adds the one thing still missing, or takes away one that cannot be there. The new drawing counts only if that is
    so now and nothing else is lost. first: the figure of the front when its list is known. returns the candidate with the new picture, or None"""
    score, i, _, cut, view, stats, seen, lost, odd, hard, s = best
    take.mkdir(exist_ok=True)
    view.save(take / "before.png")
    thing = found[name]
    mask = place(thing, angle, cut) if name in lost else out_of_place(name, thing, angle, first, cut) if first else extra(thing, name, angle, cut, view)
    if first and name not in lost and angle % 90 and mask.getbbox():      # the place is wide there: only the thing itself
        mask = outlined(name, found, view, mask, take / "find")
    if not mask.getbbox() or np.asarray(mask).mean() > 0.12 * 255:       # a box over half the figure is no answer
        return None
    mask.save(take / "mask.png")
    if name in lost:
        spec = add_one(take / "before.png", take / "mask.png", thing, name, angle, source, seed,
                       edit_engine=edit_engine, sampling=sampling)
    else:
        spec = take_off(take / "before.png", take / "mask.png", thing, name, seed,
                        edit_engine=edit_engine, sampling=sampling)
    if not (made := edited(take, cut, view, mask, spec, cutout_engine=cutout_engine)):
        return None
    new, shown = made
    now = observe(shown, named(inventory), found)
    less = [n for n, q in now.items() if n != name and seen.get(n) and seen[n]["count"] and n not in odd and not (q and q["count"])]
    still, left = missing(angle, inventory, now, found), misplaced(angle, now, found)
    if first:
        left = [n for n in left if not found[n]["over"] and out_of_place(n, found[n], angle, first, new).getbbox()]
    if now.get(name) is None or now[name] is False or name in still + left or less or len(still + left) >= len(lost + odd):
        return None
    save(take / "inventory.json", now)
    return score, i, take / "after.png", new, shown, stats, now, still, left, hard, s


def ask_again(chosen, inventory, views, takes, places_=None):
    """Put the questions again that found the picture model busy, the front first, and renew the checks. It ends at the first view where the model is still busy."""
    late = busy(chosen["000"]["items"])      # without the front no other view could be compared
    for angle, view in views.items():
        row = chosen[f"{angle:03}"]
        if not late and not busy(row["items"]):
            continue
        seen = observe(view, {} if not angle and not named(inventory) else named(inventory), places_)
        if busy(seen):
            return
        if not seen:
            continue
        save(takes[angle] / "inventory.json", seen)
        if not angle:
            inventory = seen
        old = row.pop("wardrobe")
        row["checks"] = {n: q for n, q in row["checks"].items() if n not in old}
        worn = compare(angle, inventory, seen, places_)
        row["checks"].update(worn)
        row.update(items=seen, wardrobe=list(worn), faults=[n for n, q in row["checks"].items() if q["value"] > q["limit"]])


def to_review(chosen):
    """One line for each fault of the chosen drawings."""
    lines = []
    for key, row in chosen.items():
        for name in row["faults"]:
            place = row["checks"][name].get("place")
            lines.append(f"View {key} needs review for {name}{', most of it ' + place if place else ''}.")
    return lines


def _with_checks(build_sheet):
    @wraps(build_sheet)
    def scoped(*args, **kwargs):
        with check_errors():
            return build_sheet(*args, **kwargs)
    return scoped


@_with_checks
def build(person, given, work, out, seed, tries=4, *, edit_engine="klein", cutout_engine=None, sampling=None, shading_mode=None):
    if type(person.get("age")) is not int or person["age"] < 18:
        raise ValueError("The figure must be an adult aged 18 or older")
    height = float(person.get("height_m", person.get("height", 1.75)))
    if not 0.5 <= height <= 3:
        raise ValueError("Give the height in metres")
    supplied = given / "front.png" if given else None
    refs = (
        sorted(
            p
            for p in given.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".png", ".jpeg", ".webp")
        )
        if given
        else []
    )
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(seeds={}, attempts={}, open=[], repairs=[])
    camera = dict(
        distance_m=4.7, height_m=height / 2, picture_size=[832, 1216], views={}
    )
    rows = {}
    cuts = {}
    selected = {}
    inventory = {}
    front = None
    chosen, views, takes, found, figures, things, marked = {}, {}, {}, {}, {}, [], {}

    def store(angle, cut, view):
        """Keep the chosen drawing of a view with its place before the camera."""
        key = f"{angle:03}"
        views[angle], figures[angle] = view, cut
        cut.save(out / f"cut_{key}.png")
        view.save(out / f"view_{key}.png")
        _, y, _, bottom = bounds(cut)
        if not angle % 90:
            cuts[str(angle)] = np.asarray(cut.getchannel("A")) > 127
        rows[str(angle)] = (y, bottom - 1)
        crown, sole = rows["0"]
        camera["views"][str(angle)] = dict(
            turn=angle,
            axis_column=416,
            tilt_down_degrees=0,
            middle_row=(crown + sole) / 2,
            focal_pixels=camera["distance_m"] * (sole - crown) / height,
        )

    def front_list(cut, view, name, before=()):
        """The list of what this front wears. A list given by the caller wins."""
        if given and (given / "things.json").exists():
            return corrected(given / "things.json")
        path = work / name
        things = kept(path, lambda: complete(view, cut, work / f"{path.stem}-masks", before))
        if not things:
            path.unlink()                   # asked again by a later run
        return things

    def named_points(angle):
        """The points of a chosen view, looked for once"""
        if angle not in marked:
            path = work / f"{angle:03}-points.png"
            views[angle].save(path)
            marked[angle] = turn.points(path, path.with_suffix(""), draw)
        return marked[angle]

    def beside(angle):
        return settle(angle, figures[angle], views[angle], (figures[0], views[0]), things, work, selected[0], seed + angle + 177,
                      edit_engine=edit_engine, sampling=sampling, cutout_engine=cutout_engine)

    def take_over(angle, result):
        cut, view, answers, repairs = result
        report["repairs"] += repairs
        chosen[f"{angle:03}"]["beside"] = answers
        if cut is not figures[angle]:
            selected[angle] = work / f"{angle:03}-settled.png"
            view.save(selected[angle])
            store(angle, cut, view)
    for angle in ORDER:
        key = f"{angle:03}"
        attempts = report["attempts"][key] = []
        candidates = []
        fixed = angle == 0 and supplied in refs
        correction = ""
        for i in range(1 if fixed else tries):
            take = work / f"{key}-{i}"
            take.mkdir(exist_ok=True)
            s = None if fixed else seed + angle + i * 10000
            sources = (
                [selected[a] for a in (0, 180) if a in selected] if angle else refs
            )
            if fixed:
                src = supplied
            else:
                words = kept(take / "words.json", lambda: dict(worn="" if not angle else words_of(things, found, angle) if things else listed(found, angle), correction=correction, figure=without(person["words"], found, angle)))
                if angle == 180:
                    sources = [mirrored(sources[0], take / "mirrored.png")]
                src = draw(take, job(dict(person, words=words["figure"]), angle, s, sources, words["correction"], words["worn"], angle == 180,
                                     edit_engine=edit_engine, sampling=sampling))
            try:
                with Image.open(src) as image:
                    alpha = None
                    if image.convert("RGBA").getchannel("A").getextrema()[0] > 127:
                        alpha = Image.open(draw(take / "cut", cutting(src, cutout_engine=cutout_engine)))
                    cut, view, stats, checks = register(image, angle, front, alpha)
                    if fixed:               # its own ground would be drawn round every other view
                        src = on_grey(image, alpha, take / "front.png")
                        stats["ground"] = 192.0
            except NotReady:
                raise
            except ValueError as exc:
                attempts.append(dict(seed=s, error=str(exc)))
                continue
            top, sole = bounds(cut)[1::2]
            span = sole - 1 - top
            if angle:
                checks["focal correction fraction"] = dict(
                    value=round(abs(span / (rows["0"][1] - rows["0"][0]) - 1), 5),
                    limit=0.03,
                )
            marks, side_checks = accents(cut, angle, front["marks"] if front else None)
            stats["marks"] = marks
            checks.update(side_checks)
            if angle in turn.SLANTED:
                view.save(take / "turn.png")
                here, sides = turn.points(take / "turn.png", take / "points", draw), [named_points(a) for a in (90, 270)]
                checks.update(turn.turned(angle, here, sides, named_points(0)))
                wrong_feet = checks.get(turn.FEET, dict(value=0))["value"] > turn.LIMIT
                if wrong_feet and (better := new_feet(take, cut, here, angle, sides, named_points(0))):
                    cut, view, src, now = better
                    checks.update(now)
                    report["repairs"].append(dict(view=key, thing="feet", what="turned", taken=True))
            whole = panels(figures[0], cut, things) if things and angle == 180 else []
            checks.update({f"{name} covers the back": dict(value=1, limit=0) for name in whole})
            observations = take / "inventory.json"
            seen = remembered(observations) or observe(view, named(inventory), found) if angle else {}
            if seen:
                save(observations, seen)
            worn = compare(angle, inventory if angle else seen, seen, found)
            lost = missing(angle, inventory, seen, found) if angle else []
            turned = misplaced(angle, seen, found)
            if things:
                # A count alone takes one strap for another. What a garment should cover is judged when both pictures are compared.
                turned = [n for n in turned if not found[n]["over"] and out_of_place(n, found[n], angle, figures[0], cut).getbbox()]
            checks.update(worn)
            faults = [n for n, q in checks.items() if q["value"] > q["limit"]]
            hard = [n for n in faults if not checks[n].get("review")]
            attempts.append(
                dict(
                    seed=s, checks=checks, items=seen, faults=faults, missing=lost, misplaced=turned, measurements=stats, wardrobe=list(worn)
                )
            )
            score = sum(                    # a wrong thing weighs more than a stride a little too long
                0.5
                + min(
                    1,
                    (checks[n]["value"] - checks[n]["limit"])
                    / max(1, checks[n]["limit"]),
                )
                for n in hard
            )
            candidates.append(
                (score + 0.1 * len(faults) + 0.3 * len(lost + turned) + 1.5 * sum(n.endswith("on hidden side") for n in faults), i, src, cut, view, stats, seen, lost, turned, hard, s)
            )
            feet = [a for a in attempts if turn.FEET in a.get("faults", ())]
            if not lost and not turned and (not hard or hard == [turn.FEET] and len(feet) > turn.REDRAWN):
                break
            correction = wrong(angle, hard, lost, inventory if angle else {}, seen, found, lambda name: told_number(things, name, angle) if things else None, turned)
            for name in whole:
                correction = f"The back is free: of the {name} only two thin strings and their bow are seen there, and what is worn under it shows whole, from the shoulders to its hem. {correction}"
            if turn.FEET in hard:
                correction = f"{turn.again(angle)} {correction}"
            if angle and any("colour on" in name for name in hard):
                near = "left" if angle in (45, 90, 135) else "right"
                for patch in front["marks"]:
                    physical = "left" if patch["right"] else "right"
                    if angle in (90, 270) and near != physical:
                        correction += f" The visible {patch['name']} is plain. The coloured detail is completely occluded on the far side."
                    else:
                        side = (
                            "right"
                            if patch["right"] == (angle in (45, 315))
                            else "left"
                        )
                        correction += f" The coloured {patch['name']} detail appears once only on the {side} of the picture, on the person's own {physical}."
        if not candidates:
            raise ValueError(
                f"View {key} yielded no figure after {len(attempts)} attempts. The last one: {attempts[-1].get('error', 'no reason given')}"
            )
        best = min(candidates, key=lambda c: c[:2])
        _, i, selected[angle], cut, view, stats, seen, lost, odd, hard, s = best
        if angle == 0:
            things = front_list(cut, view, "things.json")
            path = work / f"{key}-{i}" / "inventory.json"
            seen = counted(things) or remembered(path) or observe(view, {})
            if seen:
                save(path, seen)
            front, inventory = stats, seen
            found = places_from(things, cut) if things else pointed_at(work / f"{key}-{i}" / "places.json", view, cut, inventory)
            report["things"] = found
        report["seeds"][key] = s
        row = chosen[key] = next(a for a in attempts if a["seed"] == s and "checks" in a)
        if angle == 0:
            worn = {} if things else compare(0, seen, seen, found)
            row["checks"] = {n: q for n, q in row["checks"].items() if n not in row["wardrobe"]} | worn
            row.update(items=seen, wardrobe=list(worn))
            face = spots(view, cut)
            shine = {n: dict(q, review=True) for n, q in measure_light(view, face, dark_eyes(view, cut)).items()}
            mode = shading_mode or person.get("shading_mode") or "realistic"
            hard_light = out_of_order(mode, shine)
            report["front_light"] = told(hard_light)   # said while the other views are still to be drawn
            if hard_light:
                if fixed:
                    first = Image.open(selected[0].with_name("front_cut.png")).convert("RGBA")
                else:
                    first = cut
                    on_flat(cut).save(work / "front_first.png")
                    selected[0] = work / "front_first.png"
                boxes = framed({n: t["box"] for n, t in found.items()}, cut, first)

                def same_things(figure):
                    """Why the drawing does not wear the same, or None"""
                    if things:
                        rows = compared(first, figure, 0, things)
                        if rows is None:
                            return "nobody could compare its clothes"
                        new_cut = register(figure, 0)[0]
                        rows = looked_twice(cut, new_cut, 0, things, rows, lambda thing: thing["box"])
                        wrong_ = told_beside("000", things, rows)
                        return wrong_[0].removeprefix("View 000: ").rstrip(".").replace(". The front shows it", "") if wrong_ else None
                    now = observe(register(figure, 0)[1], named(inventory), found)
                    other = [n for n, q in inventory.items() if q and now.get(n) and now[n]["count"] != q["count"]]
                    return f"it shows another number of the {other[0]}" if other else None
                ours = not fixed or person.get("front_by") == "artpipe"
                new, offer, report["front_light"] = even(first, selected[0], work / "000-light", draw, partial(cutting, cutout_engine=cutout_engine), [seed + 5 + n * 10000 for n in range(3)], mode, framed(face, cut, first), boxes, same_things, ours, edit_engine=edit_engine, sampling=sampling)
                if offer:
                    on_flat(offer).save(out / "front_proposal.png")
                if new:
                    view.save(out / "front_first.png")
                    selected[0] = work / "000-light.png"
                    on_flat(new).save(selected[0])
                    cut, view, stats, _ = register(new, 0)
                    front = dict(stats, ground=192.0, marks=accents(cut, 0)[0])
                    if things:              # the same things, their places and colours as this front shows them
                        things = front_list(cut, view, "things-light.json", things) or things
                        found, inventory = places_from(things, cut), counted(things)
                        row["items"] = inventory
                    else:
                        found = pointed_at(work / "000-light.json", view, cut, inventory) or found
                    report["things"] = found
                    shine = {n: dict(q, review=True) for n, q in measure_light(view, spots(view, cut), dark_eyes(view, cut)).items()}
            if things:
                report["front_things"] = lines(things)
                save(out / "things.json", things)
                with_boxes(view, things).save(out / "things.jpg", quality=90)
            row["checks"].update(shine)
            row["faults"] = [n for n, q in row["checks"].items() if q["value"] > q["limit"]]
        takes[angle] = work / f"{key}-{i}"
        if angle and not set(hard) - {turn.FEET} and len(lost) <= 1 and len(odd) <= 2:      # otherwise good: single places are mended, one after the other
            for n, name in enumerate(([] if things else lost) + odd):      # with the list of the front both pictures are compared below
                if name not in best[7] + best[8]:
                    continue                # the mend before has settled it
                again = seed + angle + 77 + n
                better = mend(best, name, angle, front, inventory, found, work / f"{key}-mend{n}", selected[0], again, figures[0] if things else None,
                              edit_engine=edit_engine, sampling=sampling, cutout_engine=cutout_engine)
                report["repairs"].append(dict(view=key, thing=name, what="added" if name in lost else "taken away", seed=again, taken=bool(better)))
                if better:
                    best, takes[angle] = better, work / f"{key}-mend{n}"
            _, _, selected[angle], cut, view, _, seen, still, left, _, _ = best
            if best[6] is not row["items"]:
                worn = compare(angle, inventory, seen, found)
                row["checks"] = {n: q for n, q in row["checks"].items() if n not in row["wardrobe"]} | worn
                row.update(items=seen, missing=still, misplaced=left, wardrobe=list(worn), faults=[n for n, q in row["checks"].items() if q["value"] > q["limit"]])
        report["open"] = to_review(chosen)
        store(angle, cut, view)
        if things and angle == 180:       # the views after it are drawn from it
            take_over(angle, beside(angle))
        save(work / "progress.json", report)
    if any(busy(row["items"]) for row in chosen.values()):
        ask_again(chosen, inventory, views, takes, found)
        report["open"] = to_review(chosen)
        save(work / "progress.json", report)
    if things:
        rest = [a for a in ORDER if a and "beside" not in chosen[f"{a:03}"]]
        with ThreadPoolExecutor(2) as pool:     # the picture model takes a minute or two for each
            for angle, result in zip(rest, check_tasks(pool, beside, rest)):
                take_over(angle, result)
        save(work / "progress.json", report)
    report["to_check"] = [line for line in (report["front_light"],) if line] + doubts(things) + turn.told(chosen) + sentences(chosen, inventory, found) + [
        line for key, row in chosen.items() if row.get("beside") for line in told_beside(key, things, row["beside"])]
    report["feet_not_usable"] = turn.unusable(chosen)
    if not named_points(0):
        report["not_measured"] = "The turn of head and feet: the pose model found no person or is not installed. To install it: ./art setup --tools --stage comfy"
    not_checked = current_errors()
    if not_checked:
        report["not_checked"] = not_checked
    report["state"] = "needs a look" if (report["to_check"] or not_checked) else "drawn"
    for row in (a for tried in report["attempts"].values() for a in tried):
        row.pop("wardrobe", None)
    sheet = Image.new("RGB", (3328, 2432))
    for i in range(8):
        with Image.open(out / f"view_{45 * i:03}.png") as view:
            sheet.paste(view, (i % 4 * 832, i // 4 * 1216))
    sheet.save(out / "sheet.png")
    small([out / f"view_{45 * i:03}.png" for i in range(8)], out / "look.jpg")
    save(out / "camera.json", calibrate(camera, rows, cuts, height))
    save(out / "step.json", report)


def run(step, dest, resolve, render):
    from owned_paths import managed_work
    validate(step)
    path = Path(resolve(step["character"]))
    person = json.loads(path.read_text(encoding="utf8"))
    given = Path(resolve(step["given"])) if step.get("given") else None
    seed = step.get("seed", person["seed"])
    digest = hashlib.sha256(path.read_bytes() + str(seed).encode())
    if given:
        for p in sorted(given.iterdir()):
            if p.is_file():
                digest.update(p.name.encode() + p.read_bytes())
    with managed_work(code_root, Path(step["work"]) / digest.hexdigest()[:20], "refsheet", [given, path]) as work:
        if not work.resolve().is_relative_to((code_root / "output").resolve()):
            raise ValueError("Invalid work folder")
        sampling = {k: step[k] for k in ("steps", "sampler", "scheduler", "cfg") if step.get(k) is not None}
        build(person, given, work, dest / "sheet", seed, step.get("tries", 4),
              edit_engine=step.get("edit_engine") or "klein", cutout_engine=step.get("cutout_engine"),
              sampling=sampling or None, shading_mode=step.get("shading_mode"))
    return Path(shutil.copyfile(dest / "sheet/sheet.png", dest / "sheet.png"))
