"""What the front wears, where and in which colour, as words for the other views.

An edit model follows words better than a small detail of its reference picture."""

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
import json
import math

import cv2
import numpy as np
from PIL import Image
import vlm_client
from .measure import bounds, silhouette

GREY = 192                      # the ground of every view of the sheet
ZONES = ((0.13, "head"), (0.19, "neck"), (0.30, "chest"), (0.40, "waist"), (0.50, "hips"), (0.66, "thigh"), (0.76, "knee"), (0.93, "lower leg"), (9, "foot"))
FAR = "on the far side of the body"
FACE = ("scar", "spectacle", "glasses", "beard", "earring")
COLOURS = {"black", "white", "grey", "gray", "brown", "beige", "red", "orange", "yellow", "green", "teal", "blue", "purple", "pink", "dark", "light", "tan"}
NUMBERS = {"a", "an", "one", "two", "three", "four", "five", "six", "several"}
HUES = ((42, "red"), (68, "orange"), (105, "yellow"), (165, "green"), (225, "teal"), (308, "blue"), (335, "purple"), (361, "pink"))


def lab(rgb):
    return cv2.cvtColor(np.asarray(rgb, "float32").reshape(1, -1, 3) / 255, cv2.COLOR_RGB2LAB)[0]


def colour(rgb):
    """A plain word for a colour."""
    light, a, b = lab(rgb)[0]
    strong, hue = math.hypot(a, b), math.degrees(math.atan2(b, a)) % 360
    if strong < (4.5 if light > 62 and 60 <= hue < 110 else 7):       # on light cloth a little yellow is seen, on dark cloth not
        return "black" if light < 22 else "dark grey" if light < 42 else "grey" if light < 72 else "light grey" if light < 90 else "white"
    if light < 9:
        return "black"
    # Orange and yellow with little light are brown, with little strength beige.
    if 42 <= hue < 100 and light < 58 or 25 <= hue < 100 and strong < 30:
        return "dark brown" if light < 32 else "brown" if light < 58 else "beige"
    if light >= 48 and strong < 35 and (hue >= 330 or hue < 25):
        return "pink"
    tone = "dark " if light < 35 else "light " if light > 72 else ""
    return tone + next(name for end, name in HUES if hue < end)


def own_colour(view, mask, box, told=()):
    """The colour in the box that is not found round about it: a strap on trousers, not the trousers.
    told: colour words of the picture model. One of them counts when that colour is really there."""
    x, y, r, b = box
    inside = np.zeros(mask.shape, bool)
    inside[y:b, x:r] = True
    wide, high = max(6, (r - x) // 3), max(6, (b - y) // 3)
    ring = np.zeros(mask.shape, bool)
    ring[max(0, y - high) : b + high, max(0, x - wide) : r + wide] = True
    ring &= mask & ~inside
    inside &= mask
    if inside.sum() < 30:
        return None
    rgb = np.asarray(view)[inside].astype("float32")
    tone = lab(rgb)
    if len(tone) > 6000:
        pick = np.linspace(0, len(tone) - 1, 6000).astype(int)
        rgb, tone = rgb[pick], tone[pick]
    cv2.setRNGSeed(1)
    _, label, mid = cv2.kmeans(tone, 3, None, (3, 30, 0.1), 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(label[:, 0], minlength=3) / len(label)
    far = np.ones(3)
    if ring.sum() > 30:
        about = lab(np.asarray(view)[ring])
        far = np.array([np.percentile(np.linalg.norm(about - m, axis=1), 25) for m in mid]) + 1
    order = np.argsort(-np.where(share > 0.12, far, 0) * share**0.5)
    names = [(colour(np.median(rgb[label[:, 0] == k], axis=0)), far[k]) for k in order if share[k] > 0.05]
    return next((n for n, away in names if n.split()[-1] in told and (away > 10 or ring.sum() <= 30)), names[0][0])


def inside(one, other):
    """Share of one box that lies in another."""
    (x, y, r, b), (p, q, s, t) = one, other
    return max(0, min(r, s) - max(x, p)) * max(0, min(b, t) - max(y, q)) / max(1, (r - x) * (b - y))


def really_covered(found):
    """The picture model is quick to say that a coat hides a thing. It can only hide what lies inside its own outline, and two things never hide each other."""
    said = {name: thing["over"] for name, thing in found.items()}
    for name, thing in found.items():
        cover = found.get(thing["over"])
        if not cover:
            thing["over"] = None
            continue
        if inside(thing["box"], cover["box"]) < 0.85 or said.get(thing["over"]) == name or thing["side"] != "middle":
            thing["over"] = None
    return found


_check_errors = ContextVar("refsheet_check_errors", default=None)


@contextmanager
def check_errors():
    """Keep missing observations with the sheet that requested them."""
    faults = []
    token = _check_errors.set(faults)
    try:
        yield faults
    finally:
        _check_errors.reset(token)


def check_tasks(pool, fn, items):
    """Each parallel check gets its own context with the current sheet's report."""
    futures = [pool.submit(copy_context().run, fn, item) for item in items]
    return (f.result() for f in futures)


def current_errors():
    return list(_check_errors.get() or ())


def _record_error(check: str, exc: object, errors: list | dict | None = None) -> dict:
    rec = {"status": "not checked", "check": check, "error": str(exc)}
    if (faults := _check_errors.get()) is not None and faults is not errors:
        faults.append(rec)
    if isinstance(errors, list):
        errors.append(rec)
    elif isinstance(errors, dict):
        errors.update(rec)
    return rec


def places(view, cut, inventory, *, errors=None):
    """{name: box in pixels, looks, colour, zone, side of the picture, over: what hides it from behind} for every thing of the front the picture model can point at."""
    found = {}
    names = [n for n, q in inventory.items() if q and q["count"]]
    if not names or not vlm_client.configured():
        return found
    mask = np.asarray(cut.getchannel("A")) > 127
    left, top, right, sole = bounds(cut)
    tall, axis = sole - top, (left + right) / 2
    try:
        with vlm_client.use_role("vision", within=180):
            for name in names:
                reply = vlm_client.ask_json(
                    f"Look at the {json.dumps(name)} of this person. Give the box round all of it in thousandths of the picture as [left, top, right, bottom], "
                    "what it is in at most ten words with number, material and how far it reaches but without colour or side, and the garment that hides it when the person is seen "
                    f"from directly behind, one of {json.dumps([n for n in names if n != name])}, or null when it can be seen from behind as well. For trousers, boots and sleeves add under details, in at most fourteen words, what marks them on every side: pads, folds, seams, straps, laces, "
                    "height of the shaft. Else null. "
                    'JSON {"box":[100,200,300,400],"looks":"two leather straps with buckles","hidden_behind":null,"details":null}.',
                    [view], max_tokens=300, temperature=0, timeout=90,
                )
                box = reply.get("box") if isinstance(reply, dict) else None
                if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in box) and box[0] < box[2] and box[1] < box[3]):
                    continue
                box = [round(v * size / 1000) for v, size in zip(box, view.size * 2)]
                looks = reply.get("looks")
                words = looks.lower().replace(",", " ").split()[:12] if isinstance(looks, str) else []
                told = {w for w in words if w in COLOURS}
                looks = " ".join(w for w in words if w not in COLOURS).strip(" .;") or name
                over, more = reply.get("hidden_behind"), reply.get("details")
                middle, height = (box[0] + box[2]) / 2 - axis, ((box[1] + box[3]) / 2 - top) / tall
                both = inventory[name]["position"] == "both" or inventory[name]["count"] == 2
                found[name] = dict(
                    box=box, looks=looks, colour=own_colour(view, mask, box, told), zone=next(z for end, z in ZONES if height < end),
                    side="both" if both else "middle" if abs(middle) < 0.035 * tall else "left" if middle < 0 else "right",
                    over=over if over in names and over != name else None,
                    details=" ".join(more.split()[:16]).strip(" .,;") if isinstance(more, str) and len(more.split()) > 1 else None,
                    small=bool((box[2] - box[0]) * (box[3] - box[1]) < 0.22 * (right - left) * tall),
                )
    except (TimeoutError, vlm_client.RequestFailed) as exc:
        _record_error("things.places", exc, errors)
    return really_covered(found)


def hidden(thing, angle):
    """Why it cannot be seen from there, or None. The left side of the front picture is the person's right."""
    if thing["over"] and 90 <= angle <= 270:
        return f"under the {thing['over']}"
    if thing["side"] == "left" and 45 < angle < 135 or thing["side"] == "right" and 225 < angle < 315:
        return FAR
    return None


def phrase(thing, angle):
    """The thing with colour, height and side, in the person's own terms and as the picture shows it."""
    if thing.get("named"):                  # the list of the front names it better than a question about one box
        thing = dict(thing, colour=None, looks=("" if thing["count"] == 1 else f"{('two', 'three', 'four', 'five', 'six')[min(thing['count'], 6) - 2]} ") + thing["named"])
    first, _, rest = thing["looks"].partition(" ")
    number = first + " " if rest and first in NUMBERS else ""
    what = f"{number}{thing['colour']} {rest if number else thing['looks']}" if thing["colour"] else thing["looks"]
    zone = thing["zone"]
    if thing["side"] == "both":
        return f"{what} on each side at the height of the {zone}" if angle % 180 == 0 else f"{what} at the height of the {zone}"
    if thing["side"] == "middle":
        return f"{what} at the height of the {zone}"
    own = "right" if thing["side"] == "left" else "left"
    if angle in (90, 270):
        return f"{what} on the outer side of the near {zone}"
    seen = thing["side"] if angle in (0, 45, 315) else own
    one = "" if number not in ("", "a ", "an ", "one ") else "one single "
    return f"{one}{what.removeprefix('one ').removeprefix('a ') if one else what} only at the {zone} on the person's own {own}, the {seen} side of the picture"


def listed(found, angle):
    """The list for the first try of a view. What cannot be seen from there is not named: every back drawn with "the belt is under the coat" had a belt over the coat."""
    seen, coats = [], {}
    for name, thing in found.items():
        if any(word in name for word in FACE) and 90 < angle < 270:
            continue
        if hidden(thing, angle):
            if thing["over"] in found:
                coats.setdefault(thing["over"], [])
        elif thing["small"]:                # a coat is seen in the reference, a buckle is not
            seen.append(phrase(thing, angle) + (f" ({thing['details']})" if thing.get("details") else ""))
        elif thing.get("details"):
            seen.append(f"{thing['colour'] or ''} {name} with {thing['details']}".strip())
    back = ", seen from behind" if angle in (135, 180, 225) else ""
    return (f"Worn{back} and drawn in full: {'; '.join(seen)}. " if seen else "") + outermost(found, coats)


def outermost(found, coats):
    """One sentence for each garment that covers something."""
    text = ""
    for coat in coats:
        on = [n for n, thing in found.items() if n != coat and not thing["over"] and inside(thing["box"], found[coat]["box"]) > 0.7]
        text += f"The {coat} is the outermost layer and unbroken from its collar to its hem{', only the ' + ' and the '.join(on) + ' lies on it' if on else ''}. "
    return text


def without(words, found, angle):
    """The description of the figure without the short phrases for what cannot be seen from there."""
    gone = [n.lower().split(" with ")[0].split()[-1] for n, thing in found.items() if hidden(thing, angle)]
    parts = words.split(",")
    return ",".join(p for p in parts if len(p.split()) > 3 or not any(n.rstrip("s") in p.lower() for n in gone))


def missing(angle, front, seen, found):
    """The things that must be seen from there and were not found at all. An unanswered question is no proof."""
    lost = []
    for name, thing in found.items():
        item = seen.get(name)
        turned = thing["side"] == "left" and 0 < angle < 180 or thing["side"] == "right" and angle > 180      # the body may cover it there
        if any(word in name for word in FACE) or turned or hidden(thing, angle) or not front.get(name):
            continue
        if item and not item["count"]:
            lost.append(name)
    return lost


def misplaced(angle, seen, found):
    """What a view shows where it cannot be: a thing on the wrong side of the body, a second one of a single thing, a belt over the coat that covers it.
    From the side: a holster that is worn on the far side. Slanted: a second one of a single thing, for there one alone can stand on either side of the picture."""
    if not angle:
        return []
    odd = []
    for name, thing in found.items():
        item = seen.get(name)
        if any(word in name for word in FACE) or not item or not item["count"]:
            continue
        if angle % 90:
            wrong_ = not thing["over"] and thing["side"] in ("left", "right") and thing.get("count", 1) == 1 and item["count"] == 2 and item["position"] == "both"
        elif angle != 180:
            wrong_ = hidden(thing, angle) == FAR
        else:
            wrong_ = thing["over"] or thing["side"] in ("left", "right") and (item["position"] in (thing["side"], "both") or item["count"] > thing.get("count", 1))
        if wrong_:
            odd.append(name)
    return odd


def sentences(chosen, front, found):
    """What is still missing or too many in the chosen drawings, one plain sentence each. Only an answered question counts."""
    lines = []
    for key, row in chosen.items():
        angle, seen = int(key), row["items"]
        if not angle:
            continue
        told = row.get("beside") is not None        # both pictures were compared: that answer counts for what is missing
        for name in [] if told else missing(angle, front, seen, found):
            lines.append(f"View {key}: the {name} is missing. The front shows it.")
        for name in misplaced(angle, seen, found):
            thing = found[name]
            if thing["over"]:
                lines.append(f"View {key}: the {name} lies over the {thing['over']}. On the front it is under it.")
            elif seen[name]["count"] > thing.get("count", 1) or seen[name]["position"] == "both":
                lines.append(f"View {key}: there is one {name} too many. The front shows one.")
            else:
                lines.append(f"View {key}: the {name} is on the wrong side of the body.")
        for name, thing in found.items():
            item = seen.get(name)
            if not told and angle == 180 and thing["side"] == "both" and front.get(name) and item and 0 < item["count"] < front[name]["count"]:
                lines.append(f"View {key}: only {item['count']} of {front[name]['count']} is seen of the {name}.")
    return lines


def wrong(angle, hard, lost, front, seen, found, number=None, odd=None):
    """The words for the next try, from what the check found. number: says how many of a thing are on which side, odd: what is out of place for certain"""
    say = []
    if lost:
        say.append("The last drawing left out " + "; ".join(phrase(found[n], angle) for n in lost) + ". Draw each of them clearly.")
    for name, thing in found.items():
        item, ref = seen.get(name), front.get(name)
        if not item or not ref or name in lost:
            continue
        if hidden(thing, angle) == FAR and item["count"]:
            near = [m for m, other in found.items() if m != name and other["zone"] == thing["zone"] and other["side"] in ("both", "left" if angle > 180 else "right") and not other["over"] and other["small"]]
            line = f"The {thing['zone']} on this side carries the {' and the '.join(near)} only." if near else f"The {thing['zone']} on this side is plain clothing."
            say += [line] if line not in say else []
        elif thing["over"] and hidden(thing, angle) and item["count"] and (odd is None or name in odd):
            say.append(f"The back of the {thing['over']} at the {thing['zone']} is plain, one smooth piece from seam to seam.")
        elif angle == 180 and 0 < item["count"] < ref["count"]:
            say.append(number and number(name) or f"There are {ref['count']} of the {name}, one on each side.")
        elif name in (misplaced(angle, seen, found) if odd is None else odd):
            this, other = thing["side"], "right" if thing["side"] == "left" else "left"
            say.append(f"There is one {name} only. It belongs on the {other} side of the picture, on the person's own {other} {thing['zone']}. There is none on the {this} side of the picture.")
    if any("margin" in n for n in hard):
        say.append("Keep a clear margin on all sides.")
    if any(n.startswith("profile") for n in hard):
        say.append("One foot stands directly behind the other in strict profile, arms close to the body.")
    if any(n in ("feet together", "uneven soles fraction") for n in hard):
        say.append("Both feet stand on the same line with a gap between them.")
    if any("arm" in n and not n.startswith("profile") for n in hard):
        say.append("Hold the arms as far from the body as in image one.")
    if any(n in ("light difference", "ground difference", "uneven background") for n in hard):
        say.append("Match the light of image one, on one even light grey ground without a gradient or shadow.")
    if any(n in ("scale difference", "short crop fraction", "focal correction fraction") for n in hard):
        say.append("The figure is as tall in the picture as in image one.")
    return " ".join(say)


def place(thing, angle, cut, grow=0.03):
    """The place a thing of the front has in another view: turned about the axis of the figure, a little larger, as a mask of the size of cut."""
    mask = np.asarray(cut.getchannel("A")) > 127
    left, top, right, sole = bounds(cut)
    x, y, r, b = thing["box"]
    more = grow * (sole - top)
    out = np.zeros(mask.shape, "uint8")
    y, b = max(0, round(y - more)), round(b + more)
    if angle in (90, 270):                  # the depth of a thing is not known from the front: the whole width of the figure there
        cols = np.flatnonzero(mask[y:b].any(0))
        if len(cols):
            out[y:b, max(0, cols[0] - round(more / 2)) : cols[-1] + round(more / 2)] = 255
        return Image.fromarray(out)
    axis, turn = (left + right) / 2, math.cos(math.radians(angle))
    a, c = sorted(axis + (v - 416) * turn for v in (x, r))
    out[y:b, max(0, round(a - more)) : round(c + more)] = 255
    return Image.fromarray(out)


def on_grey(image, alpha, dest):
    """A given front on the light grey ground of the other views. The old ground goes from its rim too, else its colour is drawn round every view."""
    cut, _, ground = silhouette(image, alpha)
    rgba = np.asarray(cut).astype("float32")
    share = rgba[..., 3:] / 255
    solid = cv2.erode((rgba[..., 3] > 250).astype("uint8"), np.ones((3, 3), np.uint8)) > 0
    if solid.any():
        _, near = cv2.distanceTransformWithLabels((~solid).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        own = rgba[..., :3][solid][near - 1]
        rim = (share[..., 0] > 0) & ~solid
        rgba[..., :3][rim] = own[rim]
    Image.fromarray(rgba.round().clip(0, 255).astype("uint8")).save(dest.with_name(dest.stem + "_cut.png"))
    out = rgba[..., :3] * share + GREY * (1 - share)
    Image.fromarray(out.round().clip(0, 255).astype("uint8")).save(dest)
    return dest


def mirrored(front, dest):
    """The front as a mirror shows it. From behind every thing lies on that side of the picture, and an edit model leaves things on the side where it sees them."""
    with Image.open(front) as image:
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(dest)
    return dest


def add_one(drawing, mask, thing, name, angle, front, seed, *, edit_engine="klein", sampling=None):
    """The job for one missing thing. Everything outside the mask stays."""
    return {"steps": [dict(
        id="view", kind="edit", engine=edit_engine or "klein", input=str(drawing), mask=str(mask), references=[str(front)], crop_context=None, keep_source=True, seed=seed,
        **(sampling or {}),
        prompt=f"Add {phrase(thing, angle)} to the person in image one, the same {name} as in image two, seen from this side and worn in its natural place. "
        "Keep the clothes under it, the pose, the light and the ground as they are.",
    )]}


def where_checked(view, thing, name, *, errors=None):
    """`(boxes, status_or_None)`. `status` is `{"status": "not checked", ...}` if the vision model failed or is unconfigured."""
    if not vlm_client.configured():
        return [], _record_error(f"things.where:{name}", "vision model not configured", errors)
    try:
        with vlm_client.use_role("vision", within=180):
            reply = vlm_client.ask_json(
                f"Find every {name} ({thing['looks']}) in this picture, also a second one on the other side of the body. Give each its box in thousandths of the picture "
                'as [left, top, right, bottom]. JSON {"boxes":[[100,200,300,400]]}.', [view], max_tokens=300, temperature=0, timeout=90)
    except (TimeoutError, vlm_client.RequestFailed) as exc:
        return [], _record_error(f"things.where:{name}", exc, errors)
    boxes = reply.get("boxes") if isinstance(reply, dict) else None
    found = [[round(v * size / 1000) for v, size in zip(box, view.size * 2)] for box in boxes or []
             if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in box) and box[0] < box[2] and box[1] < box[3]]
    return found, None


def where(view, thing, name, *, errors=None):
    """The boxes, in pixels, of every such thing in a drawing. Records a not-checked status on failure."""
    return where_checked(view, thing, name, errors=errors)[0]


def extra(thing, name, angle, cut, view, *, status=None):
    """The place of what should not be there: of a single thing the one on the wrong side, of a covered thing all of it."""
    mask = np.zeros(view.size[::-1], "uint8")
    left, top, right, sole = bounds(cut)
    more = round(0.012 * (sole - top))
    boxes, err = where_checked(view, thing, name)
    if err and isinstance(status, dict):
        status.update(err)
    for x, y, r, b in boxes:
        wrong_side = ((x + r) / 2 < (left + right) / 2) == (thing["side"] == "left")
        if thing["over"] or angle != 180 or wrong_side:
            mask[max(0, y - more) : b + more, max(0, x - more) : r + more] = 255
    return Image.fromarray(mask)


def take_off(drawing, mask, thing, name, seed, *, edit_engine="klein", sampling=None):
    """The job that takes away one thing that should not be there."""
    under = f"the plain back of the {thing['over']}" if thing["over"] else "the plain clothing of the figure and the empty light grey ground beside it"
    return {"steps": [dict(
        id="view", kind="edit", engine=edit_engine or "klein", input=str(drawing), mask=str(mask), crop_context=None, keep_source=True, seed=seed,
        **(sampling or {}),
        prompt=f"Remove the {name} at the {thing['zone']}. In its place is {under}, with the same material, folds and light as round about. Everything else stays.",
    )]}
