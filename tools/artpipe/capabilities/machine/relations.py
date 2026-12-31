"""Read motion as a constrained graph. Only measured geometry can supply a position."""

from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
from PIL import Image

WORDS = ("fixed", "turns", "swings", "slides", "screws", "rolls", "hangs")


def question(parts):
    rows = ", ".join(f'{p["number"]} {p["kind"]}' for p in parts)
    return (
        "Image 1 shows a machine. Image 2 numbers its visible pieces. Explain its intended working motion. "
        "What does a person move, and what moves then? Use ONLY these piece numbers: " + rows + ". "
        "One part is the stationary base. For every other piece give one physical carrier and how it moves "
        "relative to that carrier. Do not give positions. Allowed words for how: fixed (follows it, no relative motion), "
        "turns (on its own axis), swings (about a pivot or hinge), slides (along a guide), screws (turns AND "
        "travels in threads), hangs (suspended, stays vertical), rolls (with another wheel). "
        "When a handle is fixed to a shaft, put by_hand on the moving shaft. A screw in a stationary nut "
        "screws on the nut. A device moved by weight has by_hand on its moving beam. "
        "A part is never its own carrier. The carrier chain always ends at the base. "
        "Use pivot for the number of a separate visible pivot or hinge only, else omit pivot. "
        "For repeated pieces with the same motion and carrier use one row with their numbers in part. "
        "A pair of wheels linked by contact, a chain or a belt needs a turns row per wheel AND "
        "one extra rolls row with the other wheel in with, same_way true only for an open belt or chain. "
        "Do not give hidden pieces. Answer only JSON like "
        '{"base":1,"relations":[{"part":[2],"how":"turns","on":1,"by_hand":true},'
        '{"part":[3,4],"how":"fixed","on":2}]}.'
    )


def ask(folder, inventory, seed=17):
    import vlm_client

    folder = Path(folder)
    images = []
    for name in ("front.png", "numbered.png"):
        with Image.open(folder/name) as im:
            images.append(im.convert("RGB"))
    replies = []
    prompt = question(inventory["parts"])
    for i in range(3):
        reply = vlm_client.ask_json(prompt, images, max_tokens=2500, seed=seed+6+i, temperature=.2)
        replies.append(reply)
        (folder/"evidence"/f"motion-{i+1}.json").write_text(json.dumps(reply, indent=2)+"\n")
    return replies


def vote(replies, parts):
    """One vote for each part, carrier and relation per pass. A name has no mechanical meaning."""
    ids = {str(p["number"]): p["id"] for p in parts}
    bases, votes, pivots, hands = Counter(), defaultdict(Counter), defaultdict(Counter), Counter()
    rolling = Counter()
    for response in replies:
        if not isinstance(response, dict) or not isinstance(response.get("relations"), list):
            continue
        if str(response.get("base")) in ids:
            bases[ids[str(response["base"])]] += 1
        seen, pairs = set(), set()
        for row in response["relations"]:
            if not isinstance(row, dict) or row.get("how") not in WORDS:
                continue
            how = row["how"]
            on = row.get("with" if how == "rolls" else "on")
            parents = tuple(ids[str(n)] for n in (on if isinstance(on, list) else [on]) if str(n) in ids)
            if not parents:
                continue
            keys = row.get("part")
            for number in keys if isinstance(keys, list) else [keys]:
                part = ids.get(str(number))
                if not part or part in parents:
                    continue
                if how == "rolls":
                    pair = tuple(sorted((part, parents[0])))
                    if pair not in pairs:
                        rolling[pair, row.get("same_way") is True] += 1
                        pairs.add(pair)
                    continue
                if part in seen:
                    continue
                seen.add(part)
                votes[part][how, parents] += 1
                pivot = ids.get(str(row.get("pivot")))
                if pivot:
                    pivots[part][pivot] += 1
                if str(row.get("by_hand")).lower() in ("by_hand", "true", "yes", "1"):
                    hands[part] += 1
    if not bases or max(bases.values()) < 2:
        raise ValueError("no agreement on the stationary support, review numbered.png and motion votes")
    base = bases.most_common(1)[0][0]
    result = {}
    for part, options in votes.items():
        (word, parents), count = options.most_common(1)[0]
        if count < 2 or part == base:
            continue
        q = dict(part=part, how=word, on=parents[0])
        if len(parents) > 1:
            q["supports"] = parents
        if pivots[part] and max(pivots[part].values()) >= 2:
            q["pivot"] = pivots[part].most_common(1)[0][0]
        if hands[part] >= 2:
            q["by_hand"] = True
        result[part] = q
    contacts = [{"how": "rolls", "part": a, "with": b, "same_way": same}
                for ((a, b), same), count in rolling.items() if count >= 2]
    return base, result, contacts


def _inside(point, row, gap=0.):
    x, y, u, v = row["visible_box"]
    return x-gap <= point[0] <= u+gap and y-gap <= point[1] <= v+gap


def _closest(point, line):
    start, end = np.array(line)
    direction = end-start
    return start+direction*np.clip((point-start)@direction/(direction@direction), 0., 1.)


def supported(reading, inventory, replies):
    """Check motion claims against fitted lines and pivots, retaining reasons for changes."""
    base, links, contacts = vote(replies, inventory["parts"])
    items = {row["id"]: row for row in inventory["parts"]}
    parts = {p["id"]: p for p in reading["parts"]}
    changes, faults = [], []
    links = {n: q for n, q in links.items() if n in parts and q["on"] in parts}
    if base not in parts:
        faults.append("the stationary support has no measured shape")
    for key in parts:
        if key != base and key not in links:
            faults.append(f"{key} has no agreed carrier and movement")
    for n, q in links.items():
        if q["how"] != "screws" or "line" not in parts[n]:
            continue
        thread = parts[n]
        for m, rel in links.items():
            if n == m:
                continue
            if rel.get("on") == n and rel.get("by_hand") and rel["how"] == "turns":
                rel["how"] = "fixed"
                changes.append(f"{m} drives {n} without a separate pivot")
            if rel["how"] == "slides" and "line" in parts[rel["on"]]:
                guide = np.subtract(*parts[rel["on"]]["line"])
                screw = np.subtract(*thread["line"])
                if abs(screw@guide) < .97*np.linalg.norm(screw)*np.linalg.norm(guide):
                    continue
                if any(_inside(p, items[m]) for p in thread["line"]):
                    rel.update(on=n, how="fixed")
                    changes.append(f"{n} ends on {m} and runs parallel to its guide, test for blocked rotation")

    # Members swinging together about one visible bearing form one moving group.
    for n, q in list(links.items()):
        if q["how"] != "swings" or "circle" not in parts[n]:
            continue
        centre = parts[n]["circle"][:2]
        candidates = [m for m, rel in links.items() if m != n and rel["how"] == "swings" and
                      rel["on"] == q["on"] and _inside(centre, items[m])]
        if len(candidates) == 1:
            m = candidates[0]
            links[m]["at"] = centre
            if q.get("by_hand"):
                links[m]["by_hand"] = True
            links[n] = dict(part=n, how="fixed", on=m)
            changes.append(f"{n} shares the observed pivot of {m}")

    # Chains meeting at a common suspension retain the same hanging pivot.
    suspension = defaultdict(list)
    for n, q in links.items():
        if parts[n]["kind"] == "chain" and q["how"] in ("swings", "hangs"):
            suspension[q["on"]].append(n)
    for carrier, group in suspension.items():
        for n in group:
            a = np.array(parts[n]["line"][0])
            nearby = [parts[m]["line"][0] for m in group
                      if np.linalg.norm(parts[m]["line"][0]-a) < 3*parts[n]["width"]]
            anchor = np.mean(nearby, axis=0)
            if "line" in parts[carrier]:
                anchor = _closest(anchor, parts[carrier]["line"])
            if not _inside(anchor, items[carrier], parts[n]["width"]):
                faults.append(f"{n} lacks a visible point of suspension")
                continue
            links[n].update(how="hangs", at=anchor.round(2).tolist())
            changes.append(f"{n} hangs from the nearest support on {carrier}")
    for n, q in links.items():
        parent = q["on"]
        body, support = parts[n], parts[parent]
        pivot = q.pop("pivot", None)
        others = q.pop("supports", ())
        if len(others) > 1:
            if not all(k in links and parent in links and links[k].get("at") == links[parent].get("at")
                       and links[k]["how"] == "hangs" for k in others):
                faults.append(f"{n} has several independent carriers, check the closure")
            else:
                changes.append(f"{n} is carried by the common suspension of {' and '.join(others)}")
        if q["how"] == "screws":
            if "line" not in body or body["kind"] != "screw":
                faults.append(f"{n} lacks a visible threaded axis")
            else:
                q["line"] = body["line"]
        if q["how"] == "slides":
            if "line" not in support:
                faults.append(f"{n} has no measured guide")
            else:
                q["line"] = support["line"]
        if q["how"] == "hangs" and "at" not in q:
            if pivot in parts and "circle" in parts[pivot]:
                q["at"] = parts[pivot]["circle"][:2]
            else:
                faults.append(f"{n} needs a measured suspension point")
        if q["how"] not in ("swings", "turns") or "at" in q:
            continue
        axis = parts.get(pivot, body)
        if "line" in axis:
            q["line"] = axis["line"]
        elif "circle" in axis:
            q["at"] = axis["circle"][:2]
        elif "circle" in support and _inside(support["circle"][:2], items[n]):
            q["at"] = support["circle"][:2]
        else:
            faults.append(f"{n} has no measured pivot")
    # A hand control away from a hinge also gives a grip for swinging its
    # carrier. Require a rigid path, a measured hinge, and a real lever arm.
    for n, q in links.items():
        if not q.get("by_hand") or q["how"] != "turns" or "at" not in q:
            continue
        k = q["on"]
        seen = set()
        while k in links and links[k]["how"] == "fixed" and k not in seen:
            seen.add(k)
            k = links[k]["on"]
        joint = links.get(k, {})
        if joint.get("how") == "swings" and "line" in joint and not joint.get("by_hand"):
            grip = np.array(q["at"])
            if np.linalg.norm(_closest(grip, joint["line"])-grip) > parts[k].get("width", 1):
                joint["by_hand"] = True
                changes.append(f"grip {n} provides leverage to swing {k} about its hinge")
    reading["relations"] = list(links.values())
    for contact in contacts:
        pair = contact["part"], contact["with"]
        if not all(links.get(k, {}).get("how") == "turns" for k in pair):
            faults.append(f"{pair[0]} and {pair[1]} need two supported axes to roll together")
        else:
            reading["relations"].append(contact)
    if not any(r.get("by_hand") for r in reading["relations"]):
        faults.append("no agreed drive")
    return dict(changes=changes, faults=faults)
