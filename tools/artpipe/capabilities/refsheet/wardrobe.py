"""The vision model sees one picture. Compare the observations in code."""

import json
import vlm_client

POSITIONS = ("left", "right", "middle", "both", "hidden")
ALL = "wardrobe, arm, pouch and scar"
BUSY = " not checked: the picture model was busy"


def ask(image, prompt):
    return vlm_client.ask_json(
        prompt, [image], max_tokens=900, temperature=0, timeout=90
    )


def observe(image, inventory, found=None):
    """What is seen of each garment. The review must not stall the drawing queue if the vision service is busy:
    a question without a free slot or an answer in time is False, one with a useless answer None.
    found: how the things look on the front, so that straps are not looked for as a backpack."""
    seen = {}
    names = []
    ordered = {}
    missing = None
    if not vlm_client.configured():
        return seen
    try:
        with vlm_client.use_role("vision", within=180):
            if inventory:
                names = list(inventory)
            else:
                front = ask(
                    image,
                    'List only visible garments, accessories, arm bands, leg straps, holsters, knee pads, pouches and face scars, once per type. For each give stratum front, back or none according to what covers what. JSON {"names":[{"name":"coat","stratum":"front"}]}.',
                )
                if not isinstance(front, dict) or not isinstance(
                    front.get("names"), list
                ):
                    return seen
                for row in front["names"]:
                    name = row.get("name") if isinstance(row, dict) else None
                    if isinstance(name, str) and 0 < len(name.strip()) <= 60:
                        ordered.setdefault(name.strip().lower(), row.get("stratum"))
                names = list(ordered)[:20]
            for name in names:
                part = image.crop((245, 35, 587, 300)) if "scar" in name else image
                looks = (found or {}).get(name, {}).get("looks")
                reply = ask(
                    part,
                    "How many visible instances of "
                    + json.dumps(f"{name} ({looks})" if looks and looks != name else name)
                    + ' are here, and where in the picture? Count only visible items. Use image coordinates. Return JSON {"count":1,"position":"left","stratum":"front|back|none"}. Allowed positions are left, right, middle, both, hidden. Give front if it covers another thing, back if covered, none if both or unclear.',
                )
                if (
                    isinstance(reply, dict)
                    and type(reply.get("count")) is int
                    and 0 <= reply["count"] <= 20
                    and reply.get("position") in POSITIONS
                ):
                    stratum = reply.get("stratum", ordered.get(name))
                    seen[name] = dict(count=reply["count"], position=reply["position"],
                                      stratum=stratum if stratum in ("front", "back") else "none")
                else:
                    seen[name] = None
    except TimeoutError:
        missing = False
    except vlm_client.RequestFailed as failed:
        missing = False if failed.result.get("outcome") == "stalled" else None
    for name in names or ([ALL] if missing is False else []):
        seen.setdefault(name, missing)
    return seen


def busy(seen):
    """True when a question found the picture model busy, so that it is worth asking again."""
    return any(item is False for item in seen.values())


def named(seen):
    """The garments of the front, without the mark of a list that could not be asked for."""
    return {name: item for name, item in seen.items() if name != ALL}


def compare(angle, front, seen, found=None):
    """The checks of one view against the front. found: the places of the front's things, which say what a coat hides from behind."""
    checks = {}
    late = busy(front) or busy(seen)
    front = named(front)
    if not front or not named(seen):
        return {
            ALL + (BUSY if late else " unchecked"): dict(
                value=1, limit=0, review=True
            )
        }
    for name, ref in front.items():
        if not ref:
            checks[name + (BUSY if ref is False else " unchecked")] = dict(value=1, limit=0, review=True)
            continue
        pos = ref["position"]
        item = seen.get(name)
        face = "scar" in name or "spectacle" in name
        hidden = (
            face
            and 90 < angle < 270
            or pos == "left"
            and 0 < angle < 180
            or pos == "right"
            and angle > 180
        )
        if not item:
            checks[name + (BUSY if item is False else " unchecked")] = dict(value=1, limit=0, review=True)
            continue
        count = item["count"]
        target = ref["count"]
        if angle in (90, 270) and count:
            target = min(count, target)     # of a pair one or both are seen from the side
        elif angle in (90, 270) and target == 2:
            target = 1
        covered = bool(found and found.get(name, {}).get("over")) and 90 <= angle <= 270
        if hidden and count:
            checks[name + " on hidden side"] = dict(value=1, limit=0, review=True)
        if (hidden or covered) and not count:
            continue
        checks[name + " count discrepancy"] = dict(
            value=abs(count - target), limit=0, review=True
        )
        if pos in ("left", "right") and count and angle in (0, 180):
            expect = pos if not angle else ("right" if pos == "left" else "left")
            checks[name + " side discrepancy"] = dict(
                value=int(item["position"] != expect), limit=0, review=True
            )
    return checks
