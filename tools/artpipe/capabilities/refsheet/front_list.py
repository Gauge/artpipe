"""The list of what the front wears: every view, every repair and the undressing after it start from this list.

The picture model says what there is. Where a thing lies and how many there are is counted in boxes, its colour is measured in its own mask, and over or under is asked for two things at a time."""

from concurrent.futures import ThreadPoolExecutor
import json
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw
import vlm_client
from .beside import NEAR, LIST, ask, bundles, head, side, tidy
from .draw import draw
from .measure import bounds
from .things import COLOURS, GREY, ZONES, _record_error, check_tasks, colour, inside, lab, own_colour

ROUNDS = 3                      # how often it is asked what the list lacks
TONES = COLOURS | {"cream", "olive", "navy", "maroon", "burgundy", "charcoal", "ivory", "khaki", "teal", "violet", "turquoise", "blond", "faded", "bright", "pale", "deep"}
KIN = {"cream": "beige", "ivory": "white", "tan": "beige", "khaki": "beige", "olive": "green", "navy": "blue", "charcoal": "grey", "gray": "grey", "maroon": "red", "burgundy": "red", "violet": "purple", "turquoise": "teal"}
REST = """The picture shows one character from the front. This is the list of what it wears and carries: %s.
Look at it from head to feet, both arms and both legs, also for narrow straps and bands that cross the chest, the waist or a limb or join two other straps. Which separate thing worn on this figure is not in this list? Not the body, hair or beard, and not a part of a listed thing, as its collar, buckles, pockets or zips.
For each give stratum "front" if it covers another thing, "back" if covered, or "none" if neither, both, or unclear. Give part and parent where certain, otherwise null.
Answer with JSON only: {"things": [{"name": "short name with colour", "where": "place on the body, and left or right side of the picture", "stratum": "front|back|none", "part": null, "parent": null}]}. An empty list when nothing is lacking."""
PART = "This picture is an enlarged part of the figure. "
BOXES = """These things are worn in this picture: %s.
Give for each number a box round every single piece of it that can be seen, in thousandths of the picture as [left, top, right, bottom]. Three straps are three boxes, a pair of gloves is two. A thing that is not there gets an empty list.
Answer with JSON only: {"things": [{"n": 1, "boxes": [[1,2,3,4]]}]}."""
COUNT = """The picture is a part of a clothed figure. How many separate %s are in it? Each that runs on its own from edge to edge is one, also when several lie close above each other.
Give for each one box, and one box for every buckle or clasp, in thousandths of this picture as [left, top, right, bottom].
Answer with JSON only: {"pieces": [[1,2,3,4]], "buckles": [[1,2,3,4]]}."""
TRAITS = """The picture shows a figure and these are the things it wears or carries: %s.
Say for each number:
"wear": the part of the body it clothes, one of "trunk", "legs", "feet", "hands", "head", "face", or "none" when it clothes nothing, as a strap, a bag or an ornament.
"strap": true when it is a narrow band, belt, strap or cord that runs round or across the body, also when several are named together.
"front_only": true when it is a panel that covers the front of the body alone and leaves the back free, held by strings or straps, as a bib does. A coat, a shirt, a dress or a skirt goes round the body: false.
"part_of": the number of the thing it is only a sewn or fixed part of, as the buckle of a belt or the collar of a coat, else null. A strap or bag worn over a garment is no part of it.
Answer with JSON only: {"things": [{"n": 1, "wear": "...", "strap": false, "front_only": false, "part_of": null}]}."""
AGAIN = """The picture is a part of a clothed figure. Look closely at the %s. One look counted %d, another %d. How many separate ones are there really? Follow each from one edge of the body to the other.
Answer with JSON only: {"count": 1}."""
WORN = ("trunk", "legs", "feet", "hands", "head", "face", "none")
PAIR = """The red box marks the %s, the blue box the %s of the same person. Look at the place where they meet. Which of the two is worn over the other?
"red": the %s lies on top, its outline runs through unbroken and it covers what is below. "blue": the %s lies on top, it covers a part of the other or hangs over it. "none": they only lie side by side.
Answer with JSON only: {"on_top": "red|blue|none"}."""
MARKS = {
    "legs": ("the %s of this person", (("knee_pads", "are there pads or sewn-on panels at the knees", "pads at the knees"), ("side_pockets", "are there pockets on the outer sides of the thighs", "side pockets"),
                                       ("folds", "is the cloth bunched in deep folds at the knees or above the footwear", "deep folds at the knees"), ("seam", "does a seam run down the outside of each leg", "a seam down the outside of each leg"))),
    "feet": ("the footwear of this person", (("laces", "is it closed with laces", "laces in front"), ("zip", "is there a zip on the side", "a zip on the side"), ("cuff", "is the upper edge folded over", "a folded upper edge"),
                                             ("folds", "is the shaft wrinkled", "a wrinkled shaft"))),
}
HIGH = {"ankle": "a shaft to the ankle", "calf": "a shaft to the middle of the lower leg", "knee": "a shaft to just below the knee", "thigh": "a shaft over the knee"}


def named_list(things):
    return "; ".join(f"{i}. {t['name']} ({t['where']})" for i, t in enumerate(things, 1))


def fresh(rows, things):
    """What an answer names that the list does not have."""
    known = {(re.sub(r"\W+", " ", t["name"].lower()), side(t)) for t in things}
    return [t for t in tidy(rows) if (re.sub(r"\W+", " ", t["name"].lower()), side(t)) not in known] if isinstance(rows, list) else []


def gather(view):
    """The names: first of the whole figure, then what enlarged parts of it show besides, then again until nothing new comes."""
    rows = (ask(LIST, [view]) or {}).get("things")
    things = tidy(rows) if isinstance(rows, list) else []
    if not things:
        return []
    grey = np.abs(np.asarray(view.convert("RGB")).astype(int) - GREY).max(-1) > 12
    down, across = np.flatnonzero(grey.any(1)), np.flatnonzero(grey.any(0))
    if len(down):
        top, tall, left, right = down[0], down[-1] - down[0], max(0, across[0] - 10), min(view.width, across[-1] + 10)
        parts = [view.crop((left, max(0, round(top + a * tall)), right, min(view.height, round(top + b * tall)))) for a, b in ((0.08, 0.36), (0.3, 0.58), (0.52, 0.8), (0.74, 1.02))]
        parts = [p.resize([round(v * 1000 / max(p.size)) for v in p.size], Image.LANCZOS) for p in parts]
        with ThreadPoolExecutor(2) as pool:
            for reply in check_tasks(pool, lambda p: ask(PART + REST % named_list(things), [p]), parts):
                more = fresh((reply or {}).get("things"), things)
                things += [dict(t, late=True) for t in more]
    for _ in range(ROUNDS):
        more = fresh((ask(REST % named_list(things), [view]) or {}).get("things"), things)
        if not more:
            break
        things += [dict(t, late=True) for t in more]
    return things


def traits(view, things):
    """The things with "wear" and "strap", without those that are only a part of another. Everything after this goes by these properties, not by names."""
    rows = quick(TRAITS % named_list(things), view).get("things")
    rows = {r["n"]: r for r in rows if isinstance(r, dict) and type(r.get("n")) is int} if isinstance(rows, list) else {}
    out = []
    for n, thing in enumerate(things, 1):
        row = rows.get(n, {})
        other = row.get("part_of")
        if type(other) is int and other != n and 1 <= other <= len(things) and rows.get(other, {}).get("part_of") != n:
            continue
        out.append(dict(thing, wear=row["wear"] if row.get("wear") in WORN else "none", strap=row.get("strap") is True, **({"front_only": True} if row.get("front_only") is True and row.get("wear") in ("trunk", "legs") and row.get("strap") is not True else {})))
    return out




def quick(text, picture, *, errors=None):
    """An answer without time to think, for what is only looked up. Records not-checked on failure."""
    if not vlm_client.configured():
        _record_error("front_list.quick", "vision model not configured", errors)
        return {}
    try:
        with vlm_client.use_role("vision", within=600):
            reply = vlm_client.ask_json(text, [picture], max_tokens=2500, temperature=0, timeout=180)
    except (TimeoutError, vlm_client.RequestFailed) as exc:
        _record_error("front_list.quick", exc, errors)
        return {}
    return reply if isinstance(reply, dict) else {}


def overlap(one, other):
    return min(inside(one, other), inside(other, one))


def pixels(boxes, frame):
    """Boxes in thousandths of a frame (left, top, right, bottom) as pixels of the picture. What is no box goes."""
    x, y, r, b = frame
    size, start = (r - x, b - y) * 2, (x, y) * 2
    return [[round(o + v * s / 1000) for v, s, o in zip(q, size, start)] for q in boxes or [] if isinstance(q, list) and len(q) == 4 and all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in q)
            and q[0] < q[2] and q[1] < q[3]]


def around(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def pieces(view, thing):
    """(boxes, boxes of the buckles) of the straps in the box of a thing, as the picture model sees them enlarged: three on a thigh are easily given as one."""
    box = thing["box"]
    more = max(12, round(0.15 * max(box[2] - box[0], box[3] - box[1])))
    frame = [max(0, box[0] - more), max(0, box[1] - more), min(view.width, box[2] + more), min(view.height, box[3] + more)]
    part = view.crop(frame)
    scale = min(6.0, 900 / max(part.size))
    reply = quick(COUNT % (plain(thing["name"]) + "s"), part.resize([round(v * scale) for v in part.size], Image.LANCZOS))
    lists = [pixels(reply[key], frame) if isinstance(reply.get(key), list) else [] for key in ("pieces", "buckles")]
    out = []
    for one in lists[0]:
        if inside(one, box) > 0.5 and not any(overlap(one, q) > 0.5 for q in out):
            out.append(one)
    return out, lists[1]


def recount(view, thing, one, other):
    """A third count, with time to think, of the enlarged place"""
    x, y, r, b = thing["box"]
    more = max(12, round(0.15 * max(r - x, b - y)))
    part = view.crop((max(0, x - more), max(0, y - more), min(view.width, r + more), min(view.height, b + more)))
    scale = min(6.0, 900 / max(part.size))
    return (ask(AGAIN % (plain(thing["name"]), one, other), [part.resize([round(v * scale) for v in part.size], Image.LANCZOS)]) or {}).get("count")


def strands(mask):
    """The boxes of the single straps in a mask. Patches on one line are one strap that something interrupts."""
    count, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    big = [n for n in range(1, count) if stats[n, 4] >= max(40, 0.15 * stats[1:, 4].max())]
    lines_ = {}
    for n in big:
        points = np.argwhere(label == n)[:, ::-1].astype("float32")
        middle, axes, spread = cv2.PCACompute2(points, mean=None)
        lines_[n] = middle[0], axes[1], np.sqrt(max(spread[1, 0], 1)) * 2, spread[0, 0] / max(spread[1, 0], 1)
    groups = []
    for n in big:
        def on_line(m):
            (c, across, half, long_), (d, across2, half2, long2) = lines_[n], lines_[m]
            return long_ > 4 and long2 > 4 and abs(np.dot(d - c, across)) < 1.5 * half + half2 and abs(np.dot(across, across2)) > 0.9 and abs(np.dot(d - c, across2)) < 1.5 * half2 + half
        for group in groups:
            if any(on_line(m) for m in group):
                group.append(n)
                break
        else:
            groups.append([n])
    return [around([[int(stats[n, 0]), int(stats[n, 1]), int(stats[n, 0] + stats[n, 2]), int(stats[n, 1] + stats[n, 3])] for n in g]) for g in groups]


def located(view, things):
    """One entry for each piece that can be seen, with its box. Its side is where the box lies, not what was said. A second entry in the same place goes."""
    rows = quick(BOXES % named_list(things), view).get("things")
    boxes = {}
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and type(row.get("n")) is int and isinstance(row.get("boxes"), list):
            boxes[row["n"]] = pixels(row["boxes"], (0, 0, *view.size))
    out = []
    for n, thing in enumerate(things, 1):
        name = single(thing)
        noun, found = head(name), boxes.get(n, [])
        if whole(thing) and found:       # one garment, however many patches of it are seen
            found = [around(found)]
        for box in found:
            if not any(overlap(t["box"], box) > 0.6 and (thing.get("late") or head(t["name"]) == noun) for t in out):
                out.append(dict(thing, name=name, box=box))
    return out


def whole(thing):
    """one garment for the trunk, both legs or the face: a plural name says how it is cut, not that there are several"""
    return thing["wear"] in ("trunk", "legs", "face") and not thing["strap"]


def single(thing):
    """The name for one box of a thing: 'thigh strap' for one of the 'thigh straps'. What is one garment keeps its name."""
    name = thing["name"]
    noun = head(name)
    if not noun.endswith("s") or noun.endswith("ss") or whole(thing):
        return name
    return re.sub(rf"\b({re.escape(noun)})\b", lambda m: m.group(0)[:-1], name, count=1, flags=re.I)


def masks(view, things, take):
    """{number: mask} of each thing in its own box"""
    take.mkdir(parents=True, exist_ok=True)
    view.save(take / "front.png")
    parts = {f"t{n:02}": {"prompt": plain(t["name"]), "box": t["box"], "stratum": t.get("stratum", "none"),
                         **{k: t[k] for k in ("part", "parent") if t.get(k) is not None}} for n, t in enumerate(things)}
    try:
        found = draw(take, {"steps": [dict(id="view", kind="segment", input=str(take / "front.png"), parts=parts, overlap="over_under", mask_mode="hard")]})
    except ValueError as exc:
        _record_error("front_list.masks", exc)
        return {}
    folder = found if found.is_dir() else found.parent
    report = folder / "parts.json"
    if report.is_file():
        order = json.loads(report.read_text(encoding="utf8")).get("stratum_check", {})
        numbered = {f"t{n:02}": t for n, t in enumerate(things)}
        for q in order.get("questions", ()):
            a, b = (numbered.get(name) for name in q["about"])
            if a is not None and b is not None:
                a.setdefault("mask_order_questions", []).append(
                    f"Which is in front at {q['at']}, {a['name']} or {b['name']}? Give their stratum fields. Both masks were kept.")
    out = {}
    for n in range(len(things)):
        path = next(iter(sorted(folder.rglob(f"*t{n:02}*.png"))), None)
        if path:
            with Image.open(path) as image:
                grey = np.asarray(image.getchannel("A") if image.mode == "RGBA" else image.convert("L"))
            if grey.shape == view.size[::-1]:
                out[n] = grey > 127
    return out


def plain(name):
    """The name without its colours."""
    words = [w for w in name.split() if not set(re.split(r"[-,]", w.lower())) - {""} <= TONES]
    while words and words[0].lower() in ("and", "or", "with"):
        words = words[1:]
    return " ".join(words) or name


def tones(view, mask):
    """(the word for the median colour in a mask, the words of all colours that hold a tenth of it)"""
    rgb = np.asarray(view.convert("RGB"))[mask].astype("float32")
    if len(rgb) < 30:
        return None, set()
    tone = lab(rgb)
    middle = np.median(tone, 0).astype("float32")
    main = colour((cv2.cvtColor(middle.reshape(1, 1, 3), cv2.COLOR_LAB2RGB) * 255)[0, 0])
    cv2.setRNGSeed(1)
    pick = np.linspace(0, len(tone) - 1, min(6000, len(tone))).astype(int)
    _, label, mid = cv2.kmeans(tone[pick], 5, None, (3, 30, 0.1), 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(label[:, 0], minlength=5) / len(pick)
    words = [colour((cv2.cvtColor(m.reshape(1, 1, 3), cv2.COLOR_LAB2RGB) * 255)[0, 0]).split()[-1] for m in mid]
    parts = {w: sum(s for v, s in zip(words, share) if v == w) for w in words}
    first, second = (sorted(parts, key=parts.get, reverse=True) + [None])[:2]
    # stripes and checks: the middle of two colours is neither of them. Black and grey beside a colour are its outline and its shade.
    if second and parts[second] > 0.3 and ({first, second} == {"black", "white"} or not {first, second} & {"black", "grey"} and not any({first, second} <= g for g in NEAR)):
        main = f"{first} and {second}"
    return main, {w for w, s in zip(words, share) if s > 0.07}


def coloured(name, main, all_):
    """The name with the measured colour first. A colour said of a part, as a white collar, stays when that colour is there."""
    first, *rest = re.split(r"\s+(?=with )", name, maxsplit=1)
    text = f"{main} {plain(first)}" if main else first
    for part in rest:
        words = part.split()
        kept = " ".join(w for w in words if w.lower() not in TONES or KIN.get(w.lower(), w.lower()) in all_)
        text += " " + re.sub(r"^with (and )?", "with ", kept)
    return text


def boxed(view, one, other):
    """The place of both things, enlarged, one in a red box and the other in a blue one"""
    image = view.convert("RGB")
    pen = ImageDraw.Draw(image)
    for box, ink in ((other, "blue"), (one, "red")):
        pen.rectangle(box, outline=ink, width=3)
    x, y, r, b = one
    more = max(40, round(0.6 * max(r - x, b - y)))
    image = image.crop((max(0, x - more), max(0, y - more), min(view.width, r + more), min(view.height, b + more)))
    scale = min(3.0, 1000 / max(image.size))
    return image.resize([round(v * scale) for v in image.size], Image.LANCZOS)


def covers(cover, thing):
    """True when an upper garment could hide the other from behind."""
    return cover["wear"] == "trunk" and not cover["strap"] and not cover.get("front_only") and area(thing["box"]) < area(cover["box"]) and inside(thing["box"], cover["box"]) >= 0.5


def meet(one, other):
    """True when two boxes touch or overlap."""
    return min(one[2], other[2]) >= max(one[0], other[0]) and min(one[3], other[3]) >= max(one[1], other[1])


def layered(view, things):
    """Each thing gets "under", the number of the upper garment that hides it from behind, or None, and "beneath", the numbers of all that lies over a part of it.
    Two things at a time, with both boxes shown. Pieces of one kind on one side are asked for once."""
    def garment(k):
        return things[k]["wear"] in ("trunk", "legs") and not things[k]["strap"]
    asked, group = {}, {}
    for n, thing in enumerate(things):
        for m, cover in enumerate(things):
            # one of the two is a garment; of two garments each pair is asked for once, the smaller one first
            if n == m or not garment(m) or not meet(thing["box"], cover["box"]):
                continue
            legs = cover["wear"] == "legs"
            feet = thing["wear"] == "feet"
            if garment(n):
                if (area(thing["box"]), n) > (area(cover["box"]), m):
                    continue
            elif not (legs and feet) and inside(thing["box"], cover["box"]) < 0.5:
                continue
            key = plain(thing["name"]), thing["side"], m
            asked.setdefault(key, (n, m))
            group[n, m] = key

    def look(pair):
        a, b = (plain(things[k]["name"]) for k in pair)
        return (ask(PAIR % (a, b, a, b), [boxed(view, *(things[k]["box"] for k in pair))]) or {}).get("on_top")
    with ThreadPoolExecutor(2) as pool:
        answers = dict(zip(asked, check_tasks(pool, look, asked.values())))
    said = {pair: answers[key] for pair, key in group.items()}
    for n, thing in enumerate(things):
        thing["beneath"] = sorted({k for (k, m), top in said.items() if m == n and top == "red"} | {m for (k, m), top in said.items() if k == n and top == "blue"})
    for n, thing in enumerate(things):
        thing["under"] = max((m for m in thing["beneath"] if covers(things[m], thing)), key=lambda m: area(things[m]["box"]), default=None)      # the outermost: a shirt under a vest under a coat
    return _strata(things)


def _strata(things):
    """Draw individual stratum fields from the producer's pairwise order."""
    front = {n for t in things for n in t.get("beneath", ())}
    for n, thing in enumerate(things):
        covers_another = n in front
        covered = bool(thing.get("beneath"))
        if covered or covers_another:
            thing["stratum"] = "none" if covered and covers_another else "back" if covered else "front"
        else:
            thing.setdefault("stratum", "none")
    return things


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def owners(clasped, things):
    """{thing: number of its buckles} from (box of a buckle, thing it was seen in). One buckle seen in two things belongs to the one it lies in the middle of,
    measured across the strap: the narrower way of its box."""
    def off(clasp, n):
        box = things[n]["box"]
        k = 0 if box[2] - box[0] < box[3] - box[1] else 1
        return abs(clasp[k] + clasp[k + 2] - box[k] - box[k + 2]) / (box[k + 2] - box[k]), area(box)
    left, out = list(clasped), {}
    while left:
        clasp = left[0][0]
        same = [q for q in left if overlap(q[0], clasp) > 0.4]
        left = [q for q in left if q not in same]
        n = min(same, key=lambda q: off(*q))[1]
        out[n] = out.get(n, 0) + 1
    return out


def marked(view, name, kind):
    """What marks trousers and footwear on every side, in fixed words, or None."""
    if kind not in MARKS:
        return None
    who, asked = MARKS[kind]
    text = f"Look at {who % plain(name) if '%s' in who else who}. Answer each question with true or false: " + "; ".join(f'"{key}": {question}' for key, question, _ in asked) + "."
    if kind == "feet":
        text += ' And "shaft": how high does it reach, one of "none", "ankle", "calf", "knee", "thigh".'
    said = quick(text + " Answer with one JSON object with these keys only.", view)
    return ", ".join(([HIGH[said["shaft"]]] if kind == "feet" and said.get("shaft") in HIGH else []) + [words for key, _, words in asked if said.get(key) is True]) or None


def complete(view, cut, take, things=()):
    """The finished list of a front: [{name, where, side, box, under, marks}]. things: names known from a front before this one."""
    things = located(view, traits(view, list(things) or gather(view)))
    if not things:
        return []
    found = masks(view, things, take)
    left, top, right, sole = bounds(cut)
    solid, axis, tall = np.asarray(cut.getchannel("A")) > 127, (left + right) / 2, sole - top
    single_, clasped = [], []
    for n, thing in enumerate(things):
        mask = found.get(n)
        mask = mask & solid if mask is not None and (mask & solid).sum() > 60 else None
        main, others = tones(view, mask) if mask is not None else (own_colour(view, solid, thing["box"]), set())
        thing = dict(thing, name=coloured(thing["name"], main, others | {main.split()[-1]} if main else others), colour_from="mask" if mask is not None else "box")
        boxes, clasps = [thing["box"]], []
        if thing["strap"]:
            # In a mask a bridge joins two straps, and what hangs over one parts it. When mask and enlarged picture disagree, one more question decides.
            told, clasps = pieces(view, thing)
            seen = strands(mask) if mask is not None else []
            if told and seen and len(told) != len(seen):
                count = recount(view, thing, len(told), len(seen))
                if count not in (len(told), len(seen)):
                    thing["unsure"] = [len(told), len(seen)]
                boxes = seen if count == len(seen) else told
            else:
                boxes = seen or told or boxes
        for box in boxes:
            middle = (box[0] + box[2]) / 2 - axis
            single_.append(dict(thing, box=box, side="middle" if abs(middle) < 0.035 * tall else "left" if middle < 0 else "right"))
            clasped += [(c, len(single_) - 1) for c in clasps if inside(c, box) > 0.5]
    things = single_
    for n, count in owners(clasped, things).items():
        things[n]["buckles"] = count
    layered(view, things)
    told = {}
    for thing in things:
        name = plain(thing["name"])
        if name not in told:
            told[name] = marked(view, thing["name"], thing["wear"])
        thing["marks"] = told[name] or (f"{thing['buckles']} buckle{'s' * (thing['buckles'] > 1)}" if thing.get("buckles") else None)
        thing["by"] = "model"
    return things


def places_from(things, cut):
    """The list in the form the views ask for: {name: box, zone, side, over, ...}, one entry for each kind of thing."""
    left, top, right, sole = bounds(cut)
    tall, kinds, out = sole - top, bundles(things), {}
    kind_of = {n: name for name, ns in kinds.items() for n in ns}
    for name, ns in kinds.items():
        boxes = [things[n]["box"] for n in ns]
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        sides = {things[n]["side"] for n in ns}
        under = {things[n].get("under") for n in ns}
        strata = {things[n].get("stratum", "none") for n in ns}
        known = {}
        for field in ("part", "parent"):
            values = {things[n].get(field) for n in ns}
            if len(values) == 1 and None not in values:
                known[field] = values.pop()
        out[name] = dict(
            box=box, looks=name, named=name, count=len(ns), colour=None, zone=next(z for end, z in ZONES if ((box[1] + box[3]) / 2 - top) / tall < end),
            side="both" if {"left", "right"} <= sides else next(iter(sides)) if len(sides) == 1 else "middle",
            over=kind_of.get(under.pop()) if len(under) == 1 else None,
            stratum=strata.pop() if len(strata) == 1 else "none",
            **known,
            details=things[ns[0]].get("marks"), **({"front_only": True} if things[ns[0]].get("front_only") else {}), small=(box[2] - box[0]) * (box[3] - box[1]) < 0.22 * (right - left) * tall,
        )
    return out


def panels(front, back, things):
    """The names of what covers the front alone and yet lies over the back too, measured: its colour fills the middle of its mirrored place there.
    front, back: both figures cut out. Where the front has the same colour beside the piece nothing can be told."""
    left, _, right, _ = bounds(front)
    first, second = (np.asarray(p.convert("RGB")).astype("float32") for p in (front, back))
    solid = [np.asarray(p.getchannel("A")) > 127 for p in (front, back)]

    def of(picture, mask):
        return lab(picture[mask]) if mask.sum() > 60 else None
    out = []
    for thing in things:
        if not thing.get("front_only"):
            continue
        x, y, r, b = thing["box"]
        wide, high = (r - x) // 4, (b - y) // 4
        core, ring, there = (np.zeros(solid[0].shape, bool) for _ in range(3))
        core[y + high:b - high, x + wide:r - wide] = True
        ring[y + high:b - high, max(0, x - wide):r + wide] = True
        ring[y + high:b - high, x:r] = False
        there[y + high:b - high, left + right - r + wide:left + right - x - wide] = True
        own, beside, now = of(first, core & solid[0]), of(first, ring & solid[0]), of(second, there & solid[1])
        if own is None or now is None:
            continue
        tone = np.median(own, 0)
        if beside is not None and np.linalg.norm(np.median(beside, 0) - tone) < 12:
            continue
        if (np.linalg.norm(now - tone, axis=1) < 12).mean() > 0.4:
            out.append(thing["name"])
    return list(dict.fromkeys(out))


def lines(things):
    """One line for each thing, for the answer of the step."""
    out = []
    for n, t in enumerate(things, 1):
        own = {"left": ", on the person's own right", "right": ", on the person's own left"}.get(t.get("side"), "")
        over = list(dict.fromkeys(things[k]["name"] for k in t.get("beneath") or ([t["under"]] if isinstance(t.get("under"), int) else [])))
        under = f", under {' and '.join(over)}" if over else ""
        out.append(f"{n}. {t['name']}: {t['where'].split(',')[0]}{own}{under}{', ' + t['marks'] if t.get('marks') else ''}")
    return out


def doubts(things):
    """What the list is not sure of, as one question each for the caller."""
    asked = {}
    for t in things:
        for q in t.get("mask_order_questions", ()):
            asked[q] = q
        if t.get("unsure"):
            asked[t["name"], t["where"]] = f"How many of the {t['name']} ({t['where'].split(',')[0]}) does the front show: {t['unsure'][0]} or {t['unsure'][1]}? things.jpg shows what was counted."
    return list(asked.values())


def corrected(path):
    """The list as the caller wrote it. It wins over the model; what it does not say stays empty."""
    things = json.loads(path.read_text(encoding="utf8"))
    things = things.get("things") if isinstance(things, dict) else things
    if not isinstance(things, list) or not things:
        raise ValueError("things.json holds a list of things, each with name, where, side and box")
    for n, t in enumerate(things, 1):
        box = t.get("box") if isinstance(t, dict) else None
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box) and box[0] < box[2] and box[1] < box[3] and isinstance(t.get("name"), str) and t["name"].strip()):
            raise ValueError(f"things.json, thing {n}: give a name and a box [left, top, right, bottom] in pixels of view_000.png")
        if t.setdefault("side", "middle") not in ("left", "middle", "right"):
            raise ValueError(f"things.json, thing {n}: side is left, middle or right, as the picture shows it")
        if t.setdefault("under", None) is not None and not (type(t["under"]) is int and 0 <= t["under"] < len(things) and t["under"] != n - 1):
            raise ValueError(f"things.json, thing {n}: under is the number of the covering thing, counted from 0, or null")
        if t.setdefault("beneath", [t["under"]] if t["under"] is not None else None) is None:
            t["beneath"] = []
        if not (isinstance(t["beneath"], list) and all(type(k) is int and 0 <= k < len(things) and k != n - 1 for k in t["beneath"])):
            raise ValueError(f"things.json, thing {n}: beneath lists the numbers of all that lies over it, counted from 0")
        t.setdefault("where", "")
        t.setdefault("marks", None)
        if t.setdefault("wear", "none") not in WORN:
            raise ValueError(f"things.json, thing {n}: wear is one of {', '.join(WORN)}")
        if t.get("stratum", "none") not in ("front", "back", "none"):
            raise ValueError(f"things.json, thing {n}: stratum is front, back or none")
    return _strata(things)


def shown(view, things):
    """The front with every box and its number, for the eye."""
    image = view.convert("RGB")
    pen = ImageDraw.Draw(image)
    for n, t in enumerate(things, 1):
        ink = ("red", "blue", "green", "purple", "orange", "teal")[n % 6]
        pen.rectangle(t["box"], outline=ink, width=2)
        pen.text((t["box"][0] + 3, t["box"][1] + 1), str(n), fill=ink, stroke_width=2, stroke_fill="white", font_size=20)
    return image
