"""Front and one view side by side for the picture model: which things of the front does the view show, hide or lose?

One question about all things with both pictures and time to think finds what single counts miss: it looks at the place on the body before it calls a thing hidden."""

import json
import re
import vlm_client
from PIL import Image, ImageDraw
from .measure import bounds
from .things import COLOURS, GREY, _record_error, hidden, outermost, place

VIEW = {0: "from the front in other light", 45: "turned 45 degrees, front and one side", 90: "from the side", 135: "from behind at an angle", 180: "from behind", 225: "from behind at an angle", 270: "from the other side", 315: "turned 45 degrees, front and one side"}
STATES = ("seen", "hidden", "missing", "different")
MOST = 24                       # with 16 a figure with many straps lost its boots
NUMBER = ("", "one", "two", "three", "four", "five", "six", "seven", "eight")
SAME = ({"trousers", "pants", "jeans", "leggings"}, {"coat", "jacket", "parka", "blazer"}, {"boot", "boots", "shoe", "shoes"}, {"shirt", "sweater", "top", "jumper", "tunic", "pullover"},
        {"bag", "pouch", "holster", "satchel"}, {"strap", "belt", "band", "harness"}, {"glove", "gloves", "gauntlet"}, {"cape", "cloak", "mantle"}, {"scarf", "shawl"}, {"hat", "cap"}, {"skirt", "kilt"})
NEAR = ({"red", "pink"}, {"brown", "tan", "beige", "leather", "orange"}, {"black", "grey", "gray"}, {"white", "beige", "cream", "ivory"}, {"white", "beige", "grey", "gray", "silver"}, {"blue", "teal", "navy"}, {"green", "teal", "olive"},
        {"red", "maroon", "burgundy", "pink"}, {"purple", "pink", "violet"}, {"yellow", "gold", "golden", "beige", "orange"}, {"green", "brown", "olive", "khaki"})
HUES = (COLOURS - {"dark", "light"}).union(*NEAR) - {"leather"}

LIST = """The picture shows one character from the front. List every separate thing it wears or carries, from head to feet, small ones too (straps, pouches, holsters, bands). Not the body, hair or beard, and not the parts of a thing, as its buckles or zips.
For each, give stratum "front" if it covers another listed thing, "back" if covered, or "none" if neither, both, or unclear. Give a known rig part or structural parent only when visible and certain.
Answer with JSON only: {"things": [{"name": "short name with colour", "where": "place on the body, and left or right side of the picture", "stratum": "front|back|none", "part": null, "parent": null}]}."""
ALL = """Picture 1 shows a character from the front, picture 2 should show the same character %s. These things are seen in picture 1: %s.
For each say what picture 2 shows: "seen", "hidden" (then name what lies in front of it), "missing" (its place on the body is in sight, but the thing is not there) or "different" (say how, and name under "now" what is there instead as a short name with colour). Look at the place on the body, do not guess from the angle.
Answer with JSON only: {"things": [{"n": 1, "state": "seen|hidden|missing|different", "why": "...", "now": "..." or null}]}."""




def ask(text, pictures, *, errors=None):
    """The parsed answer, or None (recording a not-checked status) when the model is busy or fails."""
    if not vlm_client.configured():
        _record_error("beside.ask", "vision model not configured", errors)
        return None
    small = []
    for picture in pictures:
        figure = Image.new("RGB", picture.size, (GREY, GREY, GREY))
        figure.paste(picture, mask=picture.getchannel("A") if picture.mode == "RGBA" else None)
        figure.thumbnail((1000, 1000), Image.LANCZOS)
        small.append(figure)
    try:
        with vlm_client.use_role("vision", within=1200):
            reply = vlm_client.ask_result(text, small, parse=vlm_client.parse_json, thinking=True, seed=0, timeout=900)
    except (TimeoutError, vlm_client.RequestFailed) as exc:
        _record_error("beside.ask", exc, errors)
        return None
    if reply.get("ok") and isinstance(reply.get("parsed"), dict):
        return reply["parsed"]
    _record_error("beside.ask", reply.get("error") or reply.get("outcome") or "no parsed answer", errors)
    return None


def head(name):
    """The noun of a name: 'belt' of 'black belt with metal buckle'."""
    return re.split(r"\s+(?:with|on|of|from|in|over)\s+", name.lower())[0].split()[-1]


def tidy(rows):
    """The list without parts of other things, with the place said once and one word where the model offers two."""
    out = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"].strip():
            continue
        where = row["where"].strip() if isinstance(row.get("where"), str) else ""
        said = re.findall(r"\(([^)]*)\)", row["name"])
        name = " ".join(re.sub(r"\b[\w-]+/([\w-]+)", r"\1", re.sub(r"\([^)]*\)", " ", row["name"])).split())
        name = re.split(r"\s+on\s+(?!each|both)", name)[0]       # 'band on shirt' is a band
        if not name:
            continue
        out.append(dict(name=name, where=" ".join([*said, where]).strip(),
                        stratum=row["stratum"] if row.get("stratum") in ("front", "back") else "none",
                        **{k: row[k] for k in ("part", "parent") if isinstance(row.get(k), str) and row[k].strip()}))
    return out[:MOST]


def compared(front, view, angle, things):
    """[{state, why, now}] in the order of things, or None without a full answer."""
    if not things:
        return None
    reply = ask(ALL % (VIEW[angle], "; ".join(f"{i}. {t['name']} ({t['where']})" for i, t in enumerate(things, 1))), [front, view])
    rows = reply.get("things") if reply else None
    rows = {r["n"]: r for r in rows if isinstance(r, dict) and r.get("state") in STATES and type(r.get("n")) is int} if isinstance(rows, list) else {}
    if set(rows) != set(range(1, len(things) + 1)):
        return None
    return [dict(state=rows[n]["state"], why=str(rows[n].get("why") or ""), now=rows[n]["now"] if isinstance(rows[n].get("now"), str) else None) for n in sorted(rows)]


def second_look(front, view, thing, box, there, *, errors=None):
    """'seen', 'hidden', 'missing' or None. Both places enlarged, each in a red box: a narrow band is lost in a picture of the whole figure,
    and beside the box a strap of the other leg would be taken for this one. box: where the front shows it, there: its place in the view"""
    if not vlm_client.configured():
        _record_error("beside.second_look", "vision model not configured", errors)
        return None
    parts = []
    for picture, q in ((front, box), (view, there)):
        flat = Image.new("RGB", picture.size, (GREY, GREY, GREY))
        flat.paste(picture, mask=picture.getchannel("A") if picture.mode == "RGBA" else None)
        ImageDraw.Draw(flat).rectangle((q[0] - 3, q[1] - 3, q[2] + 3, q[3] + 3), outline="red", width=2)
        more = max(30, round(0.4 * max(q[2] - q[0], q[3] - q[1])))
        part = flat.crop((max(0, q[0] - more), max(0, q[1] - more), min(flat.width, q[2] + more), min(flat.height, q[3] + more)))
        scale = min(5.0, 900 / max(part.size))
        parts.append(part.resize([round(v * scale) for v in part.size], Image.LANCZOS))
    try:
        with vlm_client.use_role("vision", within=600):
            reply = vlm_client.ask_json(
                f"The red box in picture 1 marks the {thing['name']} ({thing.get('where') or thing.get('zone') or 'body'}) of a figure. The red box in picture 2 marks a place on the same figure in another drawing, perhaps from another side. "
                f"Look only inside the red box of picture 2, not beside it. \"seen\": the {thing['name']} is in the box. \"hidden\": something lies over its place. "
                '"missing": the box shows only what would lie under or behind it. JSON {"state":"seen|hidden|missing"}', parts, max_tokens=100, temperature=0, timeout=120)
    except (TimeoutError, vlm_client.RequestFailed) as exc:
        _record_error("beside.second_look", exc, errors)
        return None
    state = reply.get("state") if isinstance(reply, dict) else None
    return state if state in STATES else None


def out_of_place(name, thing, angle, front, cut):
    """The mask of a thing where it cannot be, empty when it is not there: a covered one on top of its cover, a single one on the wrong side.
    front, cut: the figures of the front and of the view"""
    alone = dict(thing, side=thing["side"])
    if not thing["over"] and (angle == 180 or angle % 90):      # the same place on the other leg or arm
        left, _, right, _ = bounds(front)
        x, y, r, b = thing["box"]
        alone["box"] = [left + right - r, y, left + right - x, b]
    wide = angle % 90 and not thing["over"]      # how far it stands out towards the viewer is not known from the front
    if wide:                                # two were counted; its outline is looked for before anything is taken away
        return place(alone, angle, cut, 0.04)
    there = place(alone, angle, cut, 0.004).getbbox()
    if not there or second_look(front, cut, dict(thing, name=name), thing["box"], there) != "seen":
        return Image.new("L", cut.size)
    return place(alone, angle, cut, 0.012)


def looked_twice(front, view, angle, things, rows, place):
    """The answers with every 'missing' looked at once more, enlarged. place: gives the box of a thing in the view, or None"""
    out = []
    for thing, row in zip(things, rows):
        there = place(thing) if row["state"] == "missing" and thing.get("box") else None
        state = second_look(front, view, thing, thing["box"], there) if there else None
        out.append(dict(row, state=state, why=f"seen when enlarged; at first: {row['why']}") if state == "seen" or state == "hidden" and thing.get("under") is not None else row)      # what nothing covers is not hidden
    return out


def words(name):
    return set(re.findall(r"[a-z]+", name.lower()))


def other_kind(was, now):
    """True when the thing has become another one or another colour. A changed cut, fold or seam is no fault of a view."""
    a, b = words(was), words(now)
    hue, new = a & HUES, b & HUES
    if "black" in hue | new and "dark" in a | b and hue | new <= {"black", "brown", "grey", "gray"}:
        new = set()                         # dark brown, dark grey and black are one in the shade
    if hue and new and not hue & new and not any(hue & g and new & g for g in NEAR):
        return True
    kind, other = [[i for i, group in enumerate(SAME) if w & group] for w in (a, b)]
    return bool(kind and other and not set(kind) & set(other))


def faults(things, rows):
    """[(number, 'missing' or 'different')] that count."""
    out = []
    for n, (thing, row) in enumerate(zip(things, rows)):
        if row["state"] == "missing" or row["state"] == "different" and row["now"] and other_kind(thing["name"], row["now"]):
            out.append((n, row["state"]))
    return out


def side(thing):
    """Where it is in the front picture. The words name the person's own side first and the picture's side after it."""
    if thing.get("side"):                   # counted in its box
        return thing["side"]
    found = re.findall(r"\b(left|right)\b(?= (?:side )?(?:of|in) (?:the )?(?:picture|image))", thing["where"].lower())
    return found[-1] if found else "middle"


def base(name):
    return name.lower().split(" with ")[0]


def grouped(things, numbers):
    """[[number, ..]] of things with one name on one side: three straps on a thigh are one repair and one sentence."""
    groups = {}
    for n in numbers:
        groups.setdefault((base(things[n]["name"]), side(things[n])), []).append(n)
    return list(groups.values())


def bundles(things):
    """{name: [number, ..]}: both gloves, all straps of one kind."""
    kinds = {}
    for n, thing in enumerate(things):
        kinds.setdefault(base(thing["name"]), []).append(n)
    return {things[ns[0]]["name"] if len({things[n]["name"].lower() for n in ns}) == 1 else kind: ns for kind, ns in kinds.items()}


def counted(things):
    """The list as the inventory of the front with counts, places and visible order."""
    out = {}
    for name, ns in bundles(things).items():
        sides = {side(things[n]) for n in ns}
        strata = {things[n].get("stratum", "none") for n in ns}
        out[name] = dict(count=len(ns), position="both" if {"left", "right"} <= sides else sides.pop() if len(sides) == 1 else "middle",
                         stratum=next(iter(strata)) if len(strata) == 1 else "none")
        for k in ("part", "parent"):
            value = things[ns[0]].get(k)
            if value and all(things[n].get(k) == value for n in ns):
                out[name][k] = value
    return out


def places_of(things, numbers):
    return ", ".join(dict.fromkeys(w for n in numbers if (w := things[n]["where"].split(",")[0].strip())))


def worn(things, found, angle):
    """The words for a view: each thing with its colour, number, side and height. What cannot be seen from there is not named, for what is named is drawn."""
    seen, coats = [], []
    others = {head(t["name"]).rstrip("s") for t in things}
    for name, ns in bundles(things).items():
        if things[ns[0]].get("wear") == "face" and 90 < angle < 270:
            continue
        thing, sides = found.get(name, {}), {}
        for n in ns:
            if hidden(dict(over=thing.get("over"), side=side(things[n])), angle):
                if thing.get("over") in found:
                    coats.append(thing["over"])
            else:
                sides.setdefault(side(things[n]), []).append(n)
        if not sides:
            continue
        if things[ns[0]].get("front_only") and 90 < angle < 270:
            text = f"of the {name} only its thin strings, tied behind, and its edge at the side, for it covers the front alone"
            seen.append(text if angle != 180 else text.replace(", and its edge at the side", "").replace(" and its edge at the side", ""))
            continue
        if len(sides.get("left", ())) == len(sides.get("right", ())) == 1:
            text = f"{name}, one on each side ({places_of(things, ns)})"
        else:
            text = " and ".join(at(name if not i else "", things, sides[s], s, angle) for i, s in enumerate(sides))
        # Pads, folds and laces help, the names of other things only bring those once more.
        more = [d.strip() for d in (thing.get("details") or "").split(",")]
        more = [d for d in more if d and ("buckle" not in name or "buckle" not in d) and not any(o in d.lower() for o in others)]
        seen.append(text + (f", with {', '.join(more)}" if more else ""))
    layers = []
    kind_of = {n: name for name, ns in bundles(things).items() for n in ns}
    for n, thing in enumerate(things):      # only what can be seen from there: both sides of the pair
        for k in thing.get("beneath") or []:
            if things[k].get("front_only") and 90 < angle < 270:
                continue
            shown = [not hidden(dict(over=found.get(kind_of[q], {}).get("over"), side=side(things[q])), angle) for q in (n, k)]
            low, top = base(thing["name"]), base(things[k]["name"])
            if all(shown):
                layers.append(f"{low}, tucked into the {top}" if things[k].get("wear") == "feet" else f"{top} over the {low}")
    layers = f"Layers: {'; '.join(dict.fromkeys(layers))}. " if layers else ""
    back = ", seen from behind" if angle in (135, 180, 225) else ""
    return (f"Worn{back} and drawn in full, each in its own colour: {'; '.join(seen)}. " if seen else "") + layers + outermost(found, dict.fromkeys(coats))


def plural(name, count):
    """'brown straps with buckle' for more than one"""
    first, *rest = re.split(r"\s+(?=with )", name, maxsplit=1)
    return " ".join([first + "s" * (count > 1 and not first.endswith("s")), *rest])


def told_number(things, name, angle):
    """'Draw all 5: three brown straps on the person's own right (...) and two on the person's own left (...).'"""
    sides = {}
    for n in bundles(things).get(name, []):
        sides.setdefault(side(things[n]), []).append(n)
    text = " and ".join(at(name if not i else "", things, sides[s], s, angle) for i, s in enumerate(sides))
    return f"Draw every one of these: {text}." if text else ""


def at(name, things, numbers, side_, angle):
    """'three brown straps on the person's own right (upper thigh, lower thigh), the left side of the picture'"""
    where, number = places_of(things, numbers), NUMBER[min(len(numbers), 8)]
    if side_ == "middle":
        return f"{number + ' ' if len(numbers) > 1 else ''}{plural(name, len(numbers))} ({where})"
    own = "right" if side_ == "left" else "left"
    seen = "near side of the body" if angle in (90, 270) else f"{side_ if angle in (0, 45, 315) else own} side of the picture"
    return f"{number}{' ' + plural(name, len(numbers)) if name else ''} on the person's own {own} ({where}), the {seen}"


def label(things, numbers):
    """The name with its place: a figure wears two gloves, and only one of them may be missing."""
    where = places_of(things, numbers)
    return things[numbers[0]]["name"] + (f" ({where})" if where else "")


def told(key, things, rows):
    """One plain sentence for each fault."""
    found = faults(things, rows)
    lines = []
    for group in grouped(things, [n for n, state in found if state == "missing"]):
        lines.append(f"View {key}: the {label(things, group)} is missing. The front shows it.")
    for n, state in found:
        if state == "different":
            lines.append(f"View {key}: the {label(things, [n])} is drawn as {rows[n]['now'].strip()}.")
    return lines
