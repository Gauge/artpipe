"""Take a picture apart from front to back: what nothing covers is lifted, the picture beneath is completed, and so on.

`run(source, rows, tree)` takes the rows and the tree of `layer_discover.propose` and gives a LayerSet whose things are each
whole, with the paint they needed, and the tree with what is still wrong in `open`. `redo` paints single layers again and leaves
every other layer byte for byte. `plan` says beforehand how many rounds and edits that takes.

A round lifts all things that nothing covers (`layer_paint.hidden`). Things that carry others leave with them. Where covers lie on
covers many deep, a place where only a sliver is hidden does not make a round: that sliver is continued from what is seen.
Each round is complete in itself: laid on the picture beneath, its layers give the picture before it. So the whole stack gives
the source again, whatever was painted.
"""
from __future__ import annotations

from functools import partial, reduce
from pathlib import Path
import re

import layer_signs
from layer_paint import SHADE

ROUNDS = 8              # default budget of edits' rounds for things and surfaces together
SLIVER = 0.0006         # of the picture: a hidden part smaller than this is continued, never drawn
FREE = 0.08             # of the picture's width: how far a surface runs on under what lies before it
SECONDS = 15            # card time of one edit
PATTERN = 3.0           # levels of fine detail from which a layer has a pattern that colours alone do not carry on
BLEED = 0.02            # of the longer side: colour kept round a layer's shape
AGAIN = 0.7             # share of its seen part in which the finder meets a thing again, so that its find says where it ends
LYING = ("shadow", "reflection")
PEOPLE = "character"
WORN = ('left on the person, so there is only colour beneath it. It comes off where a garment goes on beneath it: name that one, such as "over": "shirt" in elements, '
        "and the finder looks for it. What lies beneath the innermost clothes is the work of the character way (docs/artpipe/SIX-STEPS.md)")
TOLD_ON = ("left with the person, so there is only colour beneath it: role `item` takes off what is no garment, and a garment that lies on "
           "another comes off when you name it in elements")
SEE_THROUGH_MIN_PX = 30
CUTOUT_SOLID_LINE = "From {first} on a cutout shows the thing itself here. About one in eight is an opening all the same."
MAY_OPEN = ("what lies at {ids} looks like the ground, so it was left solid. About one in seven of these places is the thing itself, mostly pale or evenly coloured stretches, so look before you answer ALL. Where the ground does show, "
            """open all at once with do=gaps on this layer and places={{"ALL": "drop"}}. {{"ALL": "drop", "{last}": "keep"}} leaves that one shut""")
MAY_OPEN_NO_CUTOUT = ("what lies at {ids} looks like the ground, so it was left solid. About half of these places are the thing itself (no cutout ran here), mostly pale or evenly coloured stretches, so look before you answer ALL. Where the ground does show, "
                      """open all at once with do=gaps on this layer and places={{"ALL": "drop"}}. {{"ALL": "drop", "{last}": "keep"}} leaves that one shut""")
RIM_ASK = ("the border cells at {ids} have a colour between the thing and the ground, and run on in one colour. A soft step does that, and so does an outline, a highlight, "
           "a glow or a dithered edge drawn on purpose. They stay with the thing. Where they are only a soft step, do=gaps on this layer with places={{\"{first}\": \"drop\"}} "
           "gives them to the ground; \"keep\" settles that they belong to the thing")
LIGHT_ASK = ("the parts at {ids} lie between lines of the thing in another colour than the ground beside it: pale metal, teeth or a stripe, or an opening onto something else. "
             "They stay with the thing. Where one is an opening, do=gaps on this layer with places={{\"{first}\": \"drop\"}} opens it; \"keep\" settles that it belongs to the thing")
PAINTED_ASK = "{ids}: this part was painted by a model and lies under what stands in front, so look at it on the sheet, where the cover is off"
WIDER = "its mask extended past what the cutout showed; the extra border strip matching the background was returned to the background"
REST_SHADOW_NOTE = "Right only at the old place to put the picture back together at rest; does not move with the thing. Switch it off when the thing moves; use layershadow (engine=joined_edit with plain_plate) for a movable shadow."
MOVED_SHADOW_NOTE = "Shows only when its caster moves (hidden at rest so the resting picture stays exact). Switch it on and switch the rest-only shadow off when posing the caster."


def _orders(tree):
    """[(front, behind)]: authoritative shared order pairs (`by='caller'` always wins, reverse inferred edges dropped)."""
    import layer_order

    return layer_order.pairs(tree)


def _carrier(row):
    mw = row.get("moves_with")
    to = mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None
    return to or row.get("parent")


def _tops(rows):
    import layer_build

    by = {r["name"]: r for r in rows}
    return {n: layer_build._root(r, by) for n, r in by.items()}


def _role(row, parts=None):
    """Canonical tree role for `row`, reconciling `tree['parts']` and legacy `'background'` -> `'scene'`."""
    p = (parts or {}).get(row.get("name"), {}) if isinstance(row, dict) else {}
    r = p.get("role") or (row.get("role") if isinstance(row, dict) else None)
    return "scene" if r == "background" else r


def _is_scene(row, parts=None):
    return _role(row, parts) == "scene"


def _roots(rows, tree):
    """{name: the group it leaves with}. A thing leaves with all its parts. An `item` that lies over or under
    another part of the same carrier leaves by itself, `clothing` does where more clothing lies beneath it,
    a thing the caller named does in front of anything that is no person, and on a person where a garment goes on
    beneath it, and a child explicitly ordered in front by the caller (`by == 'caller'`) leaves in its own round while
    keeping its `parent` for motion. What `layer_signs.staying` names stays on its person in every case; where that person has no row, it
    stays with the ground."""
    by, top = {r["name"]: r for r in rows}, _tops(rows)
    parts = {p["name"]: p for p in (tree or {}).get("parts", ())}
    alone = set()
    for a, b in _orders(tree):
        if a not in by or b not in by or top[a] != top[b]:
            continue
        alone |= {n for n in (a, b) if n != top[n] and _role(by[n], parts) == "item"}
        if a != top[a] and _person(by[top[a]], parts) and _role(by[a], parts) == _role(by[b], parts) == "clothing":
            alone.add(a)
        if a != top[a] and (_named_cover(by[a], parts, ()) if "over" in (by[a].get("worn"), parts.get(a, {}).get("worn")) else
                            _named_cover(by[a], parts) and not _person(by[top[a]], parts)):
            alone.add(a)
    for o in (tree or {}).get("orders", ()):
        if o.get("by") == "caller":
            a, b = o.get("front"), o.get("behind")
            if a in by and b in by and top[a] == top[b] and a != top[a]:
                alone.add(a)
    stay = layer_signs.staying(rows, tree)
    alone -= stay
    ground = {n: under for n in stay if n == top[n] and (under := _ground_under(by[n], rows, parts))}
    for n in stay - {n for n in stay if n == top[n]}:       # what hangs on another thing, such as a belt, does not leave with that
        whose = [b for a, b in _orders(tree) if a == n and b in by and _person(by[b], parts)]
        if _person(by[top[n]], parts):
            ground[n] = top[n]
        elif whose:
            ground[n] = _most_rim(by[n], [by[b] for b in whose])

    def group(n):
        seen = set()
        while n in ground or n not in alone and n != top[n] and n not in seen:
            if n in ground:
                return group(ground[n])
            seen.add(n)
            nxt = _carrier(by[n])
            if not nxt or nxt not in by:
                break
            n = nxt
        return n
    return {n: group(n) for n in by}


def _ground_under(row, rows, parts):
    """The scenery that has most of the rim of `row`, or None."""
    return _most_rim(row, [r for r in rows if _is_scene(r, parts)])


def _most_rim(row, of):
    """The one of the rows `of` that has most of the rim of `row`, or None."""
    import numpy as np
    import layer_own

    if len(of) < 2:
        return of[0]["name"] if of else None
    rim = layer_own.grow(np.asarray(row["mask"]) > .5, 3)
    return max(of, key=lambda r: int((rim & (np.asarray(r["mask"]) > .5)).sum()))["name"]


def _wearers(rows, names, root):
    """Names of what a leaving thing of `names` is worn on: the person with all that leaves with it, and what the thing lies on most.
    These take its shade, and its loose hairs hang over them. What else the person wears, such as a second strap, keeps its own.
    `root`: with what each row leaves (`_roots`)."""
    top = _tops(rows)
    whose = {top.get(n) for n in names}
    family = [r for r in rows if top[r["name"]] in whose and root.get(r["name"], r["name"]) not in names]
    lies_on = {_most_rim(r, family) for r in rows if r["name"] in names}
    return {r["name"] for r in family if r["name"] in lies_on or root.get(r["name"], r["name"]) in whose}


def _on_carrier(rows, tree):
    """Named things that leave before the thing that carries them, or before another named thing behind them: what lies beneath each
    is looked for by itself."""
    root, by = _roots(rows, tree), {r["name"]: r for r in rows}
    top, parts = _tops(rows), {p["name"]: p for p in (tree or {}).get("parts", ())}
    named = lambda n: (by[n].get("source") or parts.get(n, {}).get("found")) == "caller" and not _is_scene(by[n], parts)  # noqa: E731
    first = {n for n in by if root[n] == n and _named_cover(by[n], parts, ()) and not _person(by[n], parts)}
    return {n for n in first if n != top[n]} | {a for a, b in _orders(tree) if a in first and b in by and root[b] != a and named(b)}


def _named_cover(row, parts, told=("item", "clothing")):
    """Whether the caller named this thing and it is no real part of its carrier, such as an arm or a wheel said to be one.
    `told`: roles that say by themselves how it leaves."""
    part = parts.get(row["name"], {})
    return ((row.get("source") or part.get("found")) == "caller" and _role(row, parts) not in ("part", *told)
            and not any(row.get(k) or part.get(k) for k in ("part", "of", "stratum_of")))


def _box_of(rows, name):
    import layer_own

    return [int(v) for v in layer_own.box(next(r["mask"] for r in rows if r["name"] == name) > 0.5)]


def _worn_alone(rows, tree):
    """{name: why}: what lies on a person and does not come off by itself."""
    stay, root, top, by = layer_signs.staying(rows, tree), _roots(rows, tree), _tops(rows), {r["name"]: r for r in rows}
    parts = {p["name"]: p for p in (tree or {}).get("parts", ())}
    with_it = {a for a, b in _orders(tree) if a in root and b in root and top[a] == top[b] and a != top[a] and root[a] == root[b] and _person(by[root[a]], parts)}
    return {n: WORN if n in stay else TOLD_ON for n in sorted(stay | with_it)}


def _hull(mask):
    import cv2
    import numpy as np

    out = np.zeros(mask.shape, np.uint8)
    lines = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if lines:
        cv2.fillConvexPoly(out, cv2.convexHull(np.concatenate(lines)), 1)
    return out > 0


def _covers(rows, tree):
    """{(front, behind): most pixels of `behind` that `front` can hide}, between groups; and which groups are surfaces."""
    import numpy as np
    import layer_paint

    root, stay = _roots(rows, tree), layer_signs.staying(rows, tree)
    parts = {p["name"]: p for p in (tree or {}).get("parts", ())}
    masks, scene = {}, set()                            # what stays on somebody and has no ground to stay with never leaves either
    step = max(1, max(rows[0]["mask"].shape) // 400)    # an estimate: a small copy will do
    for r in rows:
        k, small = root[r["name"]], np.asarray(r["mask"], bool)[::step, ::step]
        masks[k] = masks[k] | small if k in masks else small
        if r["name"] == k and (_is_scene(r, parts) or k in stay):
            scene.add(k)
    hulls, out = {}, {}
    for front, behind in _orders(tree):
        a, b = root.get(front), root.get(behind)
        if a is None or b is None or a == b or a in scene and b not in scene:
            continue
        if b in scene and a not in scene:               # a thing never waits for the ground; the ground is complete at the end
            continue
        if b not in hulls:                              # what shows says little of what does not: allow for a quarter more all round
            size = 0.25 * float(np.sqrt(masks[b].sum()))
            hulls[b] = _hull(masks[b]) | layer_paint.grown(masks[b], size / max(masks[b].shape))
        out[a, b] = int((hulls[b] & masks[a]).sum())
    return out, masks, scene


def _levels(names, edges, rank):
    """{name: round}, from 1: the longest chain of covers above it. Rings are settled by `layer_order.free`."""
    import layer_order

    above = {n: {a for a, b in edges if b == n and a != n} for n in names}
    done, k = {}, 0
    while left := [n for n in names if n not in done]:
        k += 1
        done.update(dict.fromkeys(layer_order.free(left, above, rank), k))
    return done


def _joined(levels, edges, room):
    """{level: round} for `room` rounds: neighbouring levels share one where least is hidden between them, so that a cover
    never leaves after what it hides. Where two ways hide alike, the evener one."""
    last = max(levels.values())
    cost = lambda i, j: sum(v for e, v in edges.items() if all(i <= levels[n] <= j for n in e))  # noqa: E731
    best = {0: (0, 0, ())}                              # {levels used: (hidden area, squares of the sizes, where each round ends)}
    for _ in range(room):
        best = {j: min((hid + cost(i + 1, j), size + (j - i) ** 2, (*ends, j)) for i, (hid, size, ends) in best.items() if i < j)
                for j in range(1, last + 1) if any(i < j for i in best)}
    ends = best[last][2]
    return {k: 1 + sum(k > e for e in ends) for k in range(1, last + 1)}


def plan(rows, tree, budget=ROUNDS):
    """What will be lifted together: {"rounds": [[names of groups]], "slivers": [(front, behind)], "short": those
    of them that hide real area, "edits", "seconds"}.

    Where the budget is smaller than the depth, neighbouring depths share a round where least is hidden between them. The caller joins or splits groups in
    the tree."""
    import numpy as np
    import layer_order
    import layer_paint

    rows = [r for r in rows if r.get("role") not in LYING]
    if not rows:
        return {"rounds": [], "slivers": [], "short": [], "edits": 0, "seconds": 0}
    covers, masks, scene = _covers(rows, tree)
    size = next(iter(masks.values())).size
    things = [n for n in masks if n not in scene]
    root = _roots(rows, tree)
    caller_edges = {
        (root.get(o["front"], o["front"]), root.get(o["behind"], o["behind"]))
        for o in layer_order.effective_orders(tree)
        if o.get("by") == "caller"
    }
    top = _tops(rows)                                   # what one wears is no sliver, however small: a face is seen beneath glasses
    slivers, short = [
        e for e, v in covers.items()
        if v < SLIVER * size and e[0] not in scene and top[e[0]] != top[e[1]] and e not in caller_edges
    ], []
    heavy = {e: v for e, v in covers.items() if e not in slivers and e[0] not in scene}
    ground = {e: v for e, v in covers.items() if e[0] in scene and e[1] in scene}
    rank = layer_order.place_rank(masks)
    under = _levels([n for n in masks if n in scene], ground, rank)
    deep = max(under.values(), default=0)
    room = max(1, budget - max(0, deep - 1))
    levels = _levels(things, heavy, rank)
    if budget != 1 and max(levels.values(), default=0) > room:
        joined = _joined(levels, heavy, room)
        short = [e for e in heavy if joined[levels[e[0]]] == joined[levels[e[1]]]]      # real cover, given up only for the budget
        slivers += short
        heavy = {e: v for e, v in heavy.items() if e not in short}
        levels = {n: joined[k] for n, k in levels.items()}
    middle = {n: float(np.nonzero(m.any(axis=0))[0].mean()) if m.any() else 0 for n, m in masks.items()}
    stages = []
    for k in range(1, max(levels.values(), default=0) + 1):
        names = sorted((n for n in things if levels[n] == k), key=lambda n: (middle[n], rank[n]))
        stages.append(names)
    # Neighbours share an edit; one instruction names only so many things. Where the budget is too small for that, more share one.
    parts = [max(1, -(-len(names) // layer_paint.WORDS)) for names in stages]
    while sum(parts) > max(room, len(stages)):
        k = max((k for k, n in enumerate(parts) if n > 1), key=lambda k: parts[k] / len(stages[k]))
        parts[k] -= 1
    rounds = [names[len(names) * i // few:len(names) * (i + 1) // few] for names, few in zip(stages, parts) for i in range(few)]
    rounds += [sorted((n for n in under if under[n] == k), key=rank.get) for k in range(1, deep)]       # the last ones are the bottom
    if budget == 1:
        rounds = [stages[0]] if stages else rounds[:1]
    else:
        rounds = rounds[:budget]
    lifted = {name for names in rounds for name in names}
    left = [n for n in masks if n not in lifted]
    edits, on = 0, _on_carrier(rows, tree)
    for names in rounds:                                # four drawings for each of the largest, two for each group of small ones
        big = len(layer_paint.large([{"mask": masks[n], "alone": n in on} for n in names]))
        edits += 4 * big + 2 * layer_paint.groups(len(names) - big)
    return {"rounds": rounds, "bottom": left, "slivers": sorted(slivers), "short": sorted(short), "edits": edits, "seconds": edits * SECONDS}


def stops(todo, rows, tree, done=0, settled=()):
    """[{"round", "shows": [things]}], the stops still to be expected with `review_rounds` after round `done`: a round stops once for all that can be drawn at
    the same time, and once more for what stands on that. `settled`: things of the next round that have their pick. As the picture shows the things
    now: what comes into view later can add a stop."""
    import numpy as np
    import layer_paint

    rows = [r for r in rows if r.get("role") not in LYING]
    root, on, out = _roots(rows, tree), _on_carrier(rows, tree), []
    for number, names in enumerate(todo["rounds"], 1):
        if number <= done:
            continue
        masks = {n: reduce(np.logical_or, held) for n in names if (held := [np.asarray(r["mask"]) > .5 for r in rows if root.get(r["name"], r["name"]) == n])}
        things = [{"id": n, "name": n, "mask": m, "alone": n in on, "over": [b for a, b in todo["slivers"] if a == n and b in names],
                   **({"drafted": todo["drafts"][number].get(n)} if number in todo.get("drafts", ()) else {})} for n, m in masks.items() if m.any()]
        waves = {}
        for _, turn, wave in layer_paint.in_turns(things) if things else ():
            shows = [things[k]["id"] for k in turn["of"]]
            if turn["id"] not in settled and not set(shows) <= set(settled) or number > done + 1:
                waves.setdefault(wave, []).extend(shows)
        out += [{"round": number, "shows": waves[w]} for w in sorted(waves)]
    return out


def _share_out(masks, shape, where=None):
    """int (H, W): which of the masks each pixel belongs to or lies nearest to. `where`: only there does it matter."""
    import numpy as np
    from layer_paint import window
    from scipy import ndimage

    owner = np.full(shape, -1, np.int32)
    for k, m in enumerate(masks):
        owner[m] = k
    bare = owner < 0 if where is None else (owner < 0) & where
    win = window(bare, 0.03)
    if win:                                             # the nearest pixel that is owned lies in the window, or is looked for in all
        win = win if (owner[win] >= 0).any() else np.s_[:, :]
        near = ndimage.distance_transform_edt(owner[win] < 0, return_distances=False, return_indices=True)
        at = bare[win]
        owner[win][at] = owner[win][near[0][at], near[1][at]]
    return owner


def _beneath(rows, parts):
    """What the surfaces that stay are called, for an edit that takes the one before them away."""
    import layer_paint

    said = dict.fromkeys(f"the {layer_paint.word_of(r['name'], parts)}" for r in sorted(rows, key=lambda r: -int(r["mask"].sum())) if _is_scene(r, parts))
    return " and ".join(list(said)[:3]) or None


def _tell_apart(items, extra=()):
    """Give items that ended up with the exact same description a clear spatial or size qualifier."""
    groups = {}
    for item in items:
        groups.setdefault(item["name"], []).append(item)
    extra_by = {}
    for desc, cx, cy, area in extra:
        extra_by.setdefault(desc, []).append({"_cx": cx, "_cy": cy, "_area": area, "_extra": True})
    for desc, group in groups.items():
        peers = group + extra_by.get(desc, [])
        if len(peers) < 2:
            continue
        if len(peers) == 2 and max(p["_area"] for p in peers) >= 1.6 * max(1, min(p["_area"] for p in peers)):
            big_first = peers[0]["_area"] > peers[1]["_area"]
            labels = ("larger", "smaller") if big_first else ("smaller", "larger")
            ordered = peers
        else:
            dx = max(p["_cx"] for p in peers) - min(p["_cx"] for p in peers)
            dy = max(p["_cy"] for p in peers) - min(p["_cy"] for p in peers)
            horiz = dx >= dy
            ordered = sorted(peers, key=lambda p: (p["_cx"], p["_cy"], p.get("id", "")) if horiz else (p["_cy"], p["_cx"], p.get("id", "")))
            if len(ordered) == 2:
                labels = ("left", "right") if horiz else ("upper", "lower")
            else:
                first, last, side = ("leftmost", "rightmost", "left") if horiz else ("topmost", "bottommost", "top")
                labels = [first, *(f"{i + 1}th from {side}" if i >= 3 else ("2nd", "3rd")[i - 1] + f" from {side}" for i in range(1, len(ordered) - 1)), last]
        for item, tag in zip(ordered, labels):
            if not item.get("_extra"):
                item["name"] = f"{tag} {desc}"


def _placed(word, mask, view):
    """An item of `_tell_apart`: the word with the spot where `mask` lies in `view`."""
    import layer_paint

    y, x = mask.nonzero()
    return {"name": f"{word} {layer_paint.spot([x.min(), y.min(), x.max(), y.max()], view)}", "_cx": float(x.mean()), "_cy": float(y.mean()), "_area": len(x)}


def _told(names, masks, rest, tree, view, picks=None, falls=None, mirrors=None, reflective=False):
    """What the shared fill hears of each thing: its word, what leaves with it, and in words what lies behind it."""
    import layer_paint

    parts, tops = {p["name"]: p for p in tree.get("parts", ())}, _tops(rest)
    out = []
    for k, (n, mask) in enumerate(zip(names, masks)):
        word = layer_paint.word_of(n, parts)
        alike = [m for m, p in parts.items() if m != n and p.get("role") not in LYING and layer_paint.word_of(m, parts) == word]
        if not _person(parts.get(n, {})):                   # the drawing hears of what hangs on it: named, it leaves too
            hung = [layer_paint.word_of(m, parts) for m, p in parts.items() if p.get("parent") == n and p.get("part") and p.get("found") == "caller"]
            count = {w: hung.count(w) for w in hung}
            word += " with " + " and ".join(f"the {w}" if c == 1 else f"its {c} {w}s" for w, c in count.items()) if count else ""
        cx, cy, area = 0.0, 0.0, 0
        if mask.any():
            y, x = mask.nonzero()
            cx, cy, area = float(x.mean()), float(y.mean()), int(len(x))
            if alike:
                word += " " + layer_paint.spot([x.min(), y.min(), x.max(), y.max()], view)
        near = layer_paint.grown(mask, 0.02) & ~mask
        touch, on_person = {}, 0
        hangs = parts.get(n, {}).get("hangs") or {}         # what a part goes in beneath, such as a door's frame, lies before it and not behind it
        for r in rest:
            share = 0 if _over(tree, r["name"], n) or hangs.get("front") == "rest" and r["name"] == hangs.get("on") else int((r["mask"] & near).sum())
            on_person += share * _person({"name": tops[r["name"]]}, parts)
            if share > 0.08 * near.sum():
                called = layer_paint.word_of(r["name"], parts)
                if called != "object":
                    touch[called] = touch.get(called, 0) + share
        behind = parts.get(n, {}).get("behind_say") or ", ".join(f"the {w}" for w in sorted(touch, key=touch.get, reverse=True)[:3])
        worn = ["everything it wears and holds"] if _person(parts.get(n, {})) else ["everything on it"] if any(p.get("parent") == n for p in parts.values()) else []
        on = n
        while parts.get(on, {}).get("parent") in parts:
            on = parts[on]["parent"]
        mirror = mirrors[k] if mirrors else None
        effects = ["its cast shadow", "its reflection"] if (reflective or (mirror is not None and mirror.any())) else ["its cast shadow"]
        out.append({"name": word, "mask": mask, "gripped": bool(parts.get(n, {}).get("gripped")),
                    "worn": parts.get(n, {}).get("worn") in ("over", "free") or bool(parts.get(n, {}).get("gripped")) or 2 * on_person > near.sum(), "falls": falls[k] if falls else None, "mirrors": mirror, "belongs": [*worn, *effects], "behind": behind or None,
                    "id": n, "take": (picks or {}).get(n), "on": on if on != n and _person({"name": on}, parts) else None, "_cx": cx, "_cy": cy, "_area": area})
    extra = []
    for r in rest:
        if r.get("role") in LYING or r.get("role") == "scene" or not r["mask"].any():
            continue
        rw = layer_paint.word_of(r["name"], parts)
        if any(m != r["name"] and p.get("role") not in LYING and layer_paint.word_of(m, parts) == rw for m, p in parts.items()):
            ry, rx = r["mask"].nonzero()
            rw += " " + layer_paint.spot([rx.min(), ry.min(), rx.max(), ry.max()], view)
            extra.append((rw, float(rx.mean()), float(ry.mean()), int(len(rx))))
    _tell_apart(out, extra)
    for item in out:
        item.pop("_cx", None), item.pop("_cy", None), item.pop("_area", None)
    return out


def _stays(gone, rest, picture, parts, photo, view=None, like=None, places=False, beside=(), still=()):
    """(words, whether people are among them): what the place, or its cut `view` (x0, y0, x1, y1), shows without `gone` (bool), the farthest first. `like`: what `gone` itself is called: how dark it is, whether it is out of focus, and whether
    it runs on to the edge of the picture that `gone` hides. `places`: every thing is told with the spot where it stands, or the model
    paints it a second time into the freed place. `beside`: [(id, row)], what leaves in the same round. Those of `still` stand in the picture
    that is drawn on, so they are told too: "nobody stands in front" sends a man away who does. Rounds saved before these two rules
    keep their words, so that their drawings fit."""
    import numpy as np
    import layer_paint
    from scipy import ndimage

    if places:
        rest = [*rest, *(r for k, r in beside if k in still)]
    if view:                                             # a cut is told only of what it shows, else the model paints the whole room into it
        at = slice(view[1], view[3]), slice(view[0], view[2])
        gone, picture, rest = gone[at], picture[at], [{**r, "mask": r["mask"][at]} for r in rest]
    by, (h, w), company = {}, gone.shape, set()
    people = [layer_paint.word_of(r["name"], parts) for r in rest if _person(r, parts)]
    placed = {}                                          # two men told as "the man" come back as one, and
    for r in rest:                                       # "the clock stays, no clock at the top left" takes no clock away
        word = layer_paint.word_of(r["name"], parts)
        if r.get("role") not in LYING and (r["mask"] & ~gone).any() and \
                (word == like or (people.count(word) > 1 if _person(r, parts) else places and r.get("role") != "scene")):
            placed[id(r)] = _placed(word, r["mask"], [0, 0, w, h])
    _tell_apart([placed[id(r)] for r in rest if id(r) in placed and _person(r, parts)])
    for r in rest:
        if r.get("role") not in LYING and (word := layer_paint.word_of(r["name"], parts)) != "object" and (r["mask"] & ~gone).any():
            if id(r) in placed:
                word = placed[id(r)]["name"]
            if _person(r, parts):
                company.add(word)
            m, d = by.get(word, (gone & False, []))
            by[word] = (m | r["mask"], [*d, float(np.mean(r.get("depth") or 0))])
    # Brown wood in the shade is low in the mean and still no dark thing: its brightest channel tells.
    grey, bright, near = picture.astype(np.float32).mean(axis=2), picture.max(axis=2), layer_paint.grown(gone, 0.01)
    fine, out, beside = np.abs(grey - ndimage.gaussian_filter(grey, 2)), [], ~layer_paint.grown(gone, 0.01)
    # its sharpest edges tell, for a plain wall in focus has no detail either
    soft = photo and beside.any() and np.percentile(fine[beside], 99.5) < 0.3 * np.percentile(fine[gone], 99.5)
    for word in sorted(sorted(by, key=lambda n: -by[n][0].sum())[:8], key=lambda n: min(by[n][1])):
        seen = by[word][0] & ~gone
        rows, cols = np.nonzero(seen)
        lo, hi = np.percentile(rows, [10, 90]).astype(int)
        wide = (seen & near).any() and any(free and gone[lo:hi + 1, at].mean() > 0.5 for at, free in ((0, cols.min() > 0), (w - 1, cols.max() < w - 1)))
        out.append(f"the {'dark ' if word not in company and np.median(bright[seen]) < 64 else ''}{word}{' out of focus' if soft else ''}"
                   f"{' running across the whole width of the picture' if wide else ''}")
    return out, bool(company)


def _person(row, parts=None):
    """A character by its role, or a thing the finder saw as a person whatever the caller called it (`layer_signs`). No animal it is sure of."""
    seen = row.get("person")
    seen = (parts or {}).get(row.get("name"), {}).get("person") if seen is None else seen
    return _role(row, parts) == PEOPLE if seen is None else bool(seen)


def _met(finds, body, seen):
    """Which finds of the emptied picture are the thing whose seen part is `body`: what each shows of the picture that was `seen` before is
    mostly the thing, not what lies beside it, and together they hold most of `body`. None, where they do not."""
    import numpy as np

    same = [m for m in finds if (n := np.count_nonzero((m >= .5) & body)) and n >= .6 * np.count_nonzero((m >= .5) & seen)]
    held = np.count_nonzero(reduce(np.logical_or, [m >= .5 for m in same]) & body) if same else 0
    return same if held and held >= AGAIN * np.count_nonzero(body) else []


def made_up(finds, shown, rows, own=None):
    """Which `finds` in an emptied picture the drawing made up: things of which no piece is seen in the source. `shown`: bool (H, W), where the
    picture still is the source's to the pixel. What lies behind a cover shows at least a piece, so a bench that goes on behind somebody counts as
    seen, and so does what lies inside a thing that goes on, such as a pocket on a man. The room itself (`scene`) is no thing. `own`: only
    what stands in there."""
    import numpy as np
    from scipy import ndimage

    whole = []
    for f in finds:
        m = np.asarray(f["mask"]) > .5
        if f.get("role") != "scene" and (size := np.count_nonzero(m)) >= 20:       # two px along an outline are its edge, no piece of it
            seen = np.count_nonzero(ndimage.binary_erosion(m, iterations=2) & shown) >= 20
            whole.append((f, m, size, seen))
    solid = [np.asarray(r["mask"], bool) for r in rows if r.get("role") != "scene"]
    solid += [m for _, m, _, seen in whole if seen and any(np.count_nonzero(m & shown & r) >= .6 * np.count_nonzero(m & shown) for r in solid)]
    return [f for f, m, size, seen in whole if not seen and (own is None or np.count_nonzero(m & own) >= .5 * size)
            and not any(np.count_nonzero(m & s) >= .8 * size for s in solid)]


def _told_once(finds):
    """[{"word", "at"}] of finds, one for each place: the surest word."""
    import numpy as np
    import layer_own

    out = []
    for f in sorted(finds, key=lambda f: -f["score"]):
        m = np.asarray(f["mask"]) > .5
        if not any(np.count_nonzero(m & o) > .5 * min(np.count_nonzero(m), np.count_nonzero(o)) for o, _ in out):
            out.append((m, {"word": f["word"], "at": [int(v) for v in layer_own.box(m)]}))
    return [row for _, row in out]


def _found_again(rows, finds, seen):
    """{index of a thing in `rows`: bool mask of all its finds in the emptied picture}, for things that came into view and
    those whose seen part the finder met again. Such a find tells where the thing ends."""
    import numpy as np

    out = {}
    for k, r in enumerate(rows):
        if r.get("came") and r.get("role") != "scene":
            out[k] = r["soft"] > .5
            continue
        if r.get("role") in ("scene", PEOPLE) or not r.get("word"):
            continue
        body = r["mask"] & seen
        if same := _met([f["mask"] for f in finds if f["word"] == r["word"]], body, seen):
            out[k] = reduce(np.logical_or, [m >= .5 for m in same])
    return out


def _strays(rows, finds, hole):
    """bool (H, W): seen pixels a thing holds although the finder, in the emptied picture, ends the thing before them and
    sees a surface there."""
    import numpy as np
    from scipy import ndimage

    out = np.zeros(hole.shape, bool)
    ground = [f["mask"] > .5 for f in finds if f.get("role") == "scene"]
    if not ground:
        return out
    ground = reduce(np.logical_or, ground)
    for k, whole in _found_again(rows, finds, ~hole).items():
        off = rows[k]["mask"] & ~hole & ground & ~ndimage.binary_dilation(whole, iterations=2)
        groups, _ = ndimage.label(off)                  # a rim that both leave a little apart is no stray
        off = np.isin(groups, np.unique(groups[ndimage.binary_erosion(off, iterations=3)])) & off
        if off.any():                                   # and a crumb that hung on the thing only through it goes along
            kept, _ = ndimage.label(rows[k]["mask"] & ~hole & ~off)
            crumbs = np.setdiff1d(kept[ndimage.binary_dilation(off) & ~off], kept[whole])
            out |= off | np.isin(kept, crumbs[crumbs > 0])
    return out


def _to_surfaces(after, rows, finds, hole, depth):
    """New paint nobody claimed goes to the surfaces behind, not to a thing whose end the finder has seen. Changes `rows`."""
    import numpy as np
    from scipy import ndimage
    import layer_own

    ends = _found_again(rows, finds, ~hole)
    if not ends:
        return
    owner = np.full(hole.shape, -1, np.int32)
    for k, r in enumerate(rows):
        owner[r["mask"]] = k
    loose = np.zeros(hole.shape, bool)
    reach = max(2, round(max(hole.shape) * BLEED / 2))
    for k, whole in ends.items():                       # what the thing goes round is its own, as a rope that crosses it
        sure = np.pad(whole | rows[k]["mask"] & ~hole, reach)
        sure = ndimage.distance_transform_edt(ndimage.distance_transform_edt(~sure) <= reach) > reach
        loose |= rows[k]["mask"] & hole & ~ndimage.binary_fill_holes(sure[reach:-reach, reach:-reach] | whole)
    if not loose.any():
        return
    apart = np.isin(owner, [k for k, r in enumerate(rows) if r.get("role") != "scene"]) | loose
    if apart.all():
        return
    given = layer_own.fill_rest(after, np.where(apart, -1, owner), np.zeros(hole.shape, np.float32) if depth is None else depth)
    owner[loose] = given[loose]
    for k, r in enumerate(rows):
        mask = owner == k
        if np.array_equal(mask, r["mask"]) or not mask.any():
            continue
        r.update(mask=mask, made=mask & hole, area=int(mask.sum()), box=layer_own.box(mask))


def _whole_again(rows, finds, hole, unplaced=()):
    """What went on behind the thing that left has its whole outline now, as `whole_thing` finds it: also what the ground had held of it
    before. `unplaced`: finds that open no layer of their own; one that goes on from such a thing under the same word is more of it."""
    import numpy as np
    from scipy import ndimage
    import layer_own

    ground = [r for r in rows if r.get("role") == "scene"]
    if not ground:
        return
    free, reach = reduce(np.logical_or, [r["mask"] for r in ground]), max(2, round(max(hole.shape) * BLEED / 2))
    for k, whole in _found_again(rows, finds, ~hole).items():
        r = rows[k]
        more = [f["mask"] > .5 for f in unplaced if f["word"] == r.get("word")]
        while on := [m for m in more if (ndimage.binary_dilation(whole, iterations=reach + 1) & m).any()]:
            whole, more = reduce(np.logical_or, on, whole), [m for m in more if not any(m is o for o in on)]
        if not (whole & hole).any():                    # nothing lay over it: its outline is the one it was given
            continue
        closed = ndimage.binary_closing(np.pad(whole | r["mask"], reach), iterations=reach)[reach:-reach, reach:-reach]
        got = closed & free
        if not got.any():
            continue
        free &= ~got
        for q in (r, *ground):
            mask = q["mask"] | got if q is r else q["mask"] & ~got
            if not np.array_equal(mask, q["mask"]):
                q.update(mask=mask, made=mask & hole, area=int(mask.sum()), box=layer_own.box(mask) if mask.any() else [0, 0, 0, 0])


def _to_the_ground(rows, invented, hole):
    """The paint of a thing that the drawing made up belongs to the ground behind it, and to no neighbour. What `_whole_again` took for more of a
    thing of the same word stays with that."""
    import numpy as np
    import layer_own

    for f in invented:
        m = np.asarray(f["mask"]) > .5
        same = [r["mask"] for r in rows if r.get("role") != "scene" and r.get("word") == f["word"]]
        m = m & hole & ~reduce(np.logical_or, same, np.zeros_like(hole))
        ground = _ground_under({"mask": m}, rows, {}) if m.any() else None
        if ground is None:
            continue
        for r in rows:
            mask = r["mask"] | m if r["name"] == ground else r["mask"] & ~m
            if not np.array_equal(mask, r["mask"]):
                r.update(mask=mask, made=mask & hole, area=int(mask.sum()), box=layer_own.box(mask) if mask.any() else [0, 0, 0, 0])
    rows[:] = [r for r in rows if r["mask"].any()]


def _row_words(row):
    """The names the finder or caller used for one outline."""
    return {w for w in (row.get("word"), *(row.get("words") or ())) if w}


def _thin_row(row):
    """Keep only lightweight metadata of a row after lifting so `stack` drops full-canvas masks."""
    return {k: v for k, v in row.items() if k not in ("mask", "made", "soft", "whole")}


def _matte_clusters(masks, shape, pad):
    """Group non-empty masks whose padded boxes overlap into [(indices, win)], keeping touching things together."""
    import layer_own

    h, w = shape
    raw = []
    for k, m in enumerate(masks):
        b = layer_own.mask_box(m)
        if b is not None:
            raw.append((k, [max(0, b[0] - pad), max(0, b[1] - pad), min(w, b[2] + pad), min(h, b[3] + pad)]))
    merged = layer_own.merge_boxes([b for _, b in raw])
    out = [([], b) for b in merged]
    for k, b in raw:
        for idxs, ob in out:
            if b[0] >= ob[0] and b[1] >= ob[1] and b[2] <= ob[2] and b[3] <= ob[3]:
                idxs.append(k)
                break
    return [(idxs, (slice(b[1], b[3]), slice(b[0], b[2]))) for idxs, b in out if idxs]


def _owners_windowed(now, after, hole_m, rest_rows, deep, region=None):
    """Run `layer_build.owners` only inside padded windows of `hole_m | region` (when no new `finds` exist).

    Untouched rows keep their mask reference without copying and get a demand-paged empty `made` array.
    Returns None to fall back to full-canvas `layer_build.owners` if any window has no owned border."""
    import cv2
    import numpy as np
    import layer_build
    import layer_own

    h, w = hole_m.shape
    work = hole_m if region is None else (hole_m | region)
    if not work.any():
        return [{**r, "made": np.zeros((h, w), bool)} for r in rest_rows]
    pad = 8
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(work.astype(np.uint8), connectivity=8)
    boxes = layer_own.merge_boxes([
        [max(0, int(stats[k, cv2.CC_STAT_LEFT]) - pad), max(0, int(stats[k, cv2.CC_STAT_TOP]) - pad),
         min(w, int(stats[k, cv2.CC_STAT_LEFT]) + int(stats[k, cv2.CC_STAT_WIDTH]) + pad),
         min(h, int(stats[k, cv2.CC_STAT_TOP]) + int(stats[k, cv2.CC_STAT_HEIGHT]) + pad)]
        for k in range(1, count)
    ])
    if len(boxes) == 1 and boxes[0] == [0, 0, w, h]:
        return None
    rboxes = [[int(v) for v in r["box"]] if r.get("box") is not None and len(r["box"]) == 4 else layer_own.mask_box(r["mask"]) for r in rest_rows]
    # Collect per-window updates before mutating masks so a fallback leaves inputs clean.
    updates = {}
    made_parts = {}
    touched = set()
    dropped = set()
    for x0, y0, x1, y1 in boxes:
        hwin = (slice(y0, y1), slice(x0, x1))
        sub_hole = hole_m[hwin]
        cand = [i for i, b in enumerate(rboxes)
                if b is not None and b[0] < x1 and x0 < b[2] and b[1] < y1 and y0 < b[3] and rest_rows[i]["mask"][hwin].any()]
        if not cand or not any((rest_rows[i]["mask"][hwin] & ~sub_hole).any() for i in cand):
            return None
        sub_rows = [{**rest_rows[i], "mask": rest_rows[i]["mask"][hwin]} for i in cand]
        sub_out = layer_build.owners(now[hwin], after[hwin], sub_hole, sub_rows,
                                     depth=None if deep is None else deep[hwin], finds=())
        by_name = {sr["name"]: sr for sr in sub_out}
        for i in cand:
            touched.add(i)
            sr = by_name.get(rest_rows[i]["name"])
            if sr is None and (rest_rows[i]["mask"][hwin] & ~sub_hole).any():
                dropped.add(i)
            updates.setdefault(i, []).append((hwin, None if sr is None else sr["mask"]))
            if sr is not None and sr["made"].any():
                made_parts.setdefault(i, []).append((hwin, sr["made"]))
    out = []
    for i, r in enumerate(rest_rows):
        if i in dropped:
            continue
        if i not in touched:
            out.append({**r, "made": np.zeros((h, w), bool)})
            continue
        mask = r["mask"].copy()
        for hwin, sub_m in updates[i]:
            mask[hwin] = False if sub_m is None else sub_m
        if not mask.any():
            continue
        made_arr = np.zeros((h, w), bool)
        for hwin, sub_made in made_parts.get(i, ()):
            made_arr[hwin] |= sub_made
        dvals = [0.0, 0.0] if deep is None else [round(float(np.percentile(deep[mask], q)), 3) for q in (10, 90)]
        out.append({**r, "mask": mask, "made": made_arr, "area": int(mask.sum()), "box": layer_own.box(mask), "depth": dvals})
    return out


def _staying_words(rest, tree):
    """{word: role} of what stays: all that `lift` lets the finder search for."""
    parts = {p["name"]: p for p in (tree or {}).get("parts", ())}
    return {r["word"]: _role(r, parts) for r in reversed(rest) if r.get("word") and _role(r, parts) not in LYING
            and not (r["word"] == "rest" and r.get("source") == "vocabulary")}


def divided_contact(part, parent, half):
    """The known cut and its inward support within the turning joint."""
    from scipy import ndimage

    band = max(2, round(max(part.shape) / 600))
    beside = ndimage.binary_dilation(parent & ~part, iterations=band)
    cut = ndimage.binary_dilation(part, iterations=band) & beside
    support = ndimage.binary_dilation(cut & part, iterations=max(1, round(half)), mask=part)
    return cut | support


def _to_what_lies_behind(after, before, rest, inside, tree, hole, depth):
    """Take new paint from the things the caller set in front of what left: a place that opens behind a thing belongs to
    what lies behind it. Where nothing else stays, it keeps its owner."""
    import numpy as np
    import layer_order
    import layer_own

    names = {r["name"] for r in (*rest, *inside)}
    front = {}
    for o in layer_order.effective_orders(tree, names=names):
        if o.get("by") == "caller" and not o.get("at"):
            front.setdefault(o["behind"], set()).add(o["front"])
    if not front.keys() & {r["name"] for r in inside}:
        return rest
    owner = _share_out([np.asarray(r["mask"], bool) for r in inside], hole.shape, hole)
    masks = {r["name"]: r["mask"] for r in rest}
    changed = set()
    for k, r in enumerate(inside):
        ahead, more = set(), {r["name"]}
        while more:
            more = set().union(*(front.get(n, ()) for n in more)) - ahead
            ahead |= more
        here = hole & (owner == k)
        wrong = np.zeros(hole.shape, bool)
        for q in rest:
            if q["name"] in ahead:
                wrong |= q["made"] & here
        behind = [q for q in rest if q["name"] not in ahead and q["name"] in before]
        if not wrong.any() or not behind:
            continue
        near = np.full(hole.shape, -1, np.int32)
        for j, q in enumerate(behind):
            near[masks[q["name"]] & ~wrong] = j
        if (near < 0).all():
            continue
        near = layer_own.fill_rest(after, near, np.zeros(hole.shape, np.float32) if depth is None else depth)
        for q in rest:
            if q["name"] in ahead and (q["made"] & wrong).any():
                masks[q["name"]] = masks[q["name"]] & ~wrong
                changed.add(q["name"])
        for j, q in enumerate(behind):
            got = wrong & (near == j)
            if got.any():
                masks[q["name"]] = masks[q["name"]] | got
                changed.add(q["name"])
    out = []
    for r in rest:
        m = masks[r["name"]]
        if r["name"] not in changed:
            out.append(r)
        elif m.any():
            made = (r["made"] & m) | (m & ~r["mask"])
            out.append({**r, "mask": m, "made": made, "area": int(m.sum()), "box": layer_own.box(m),
                        "depth": r.get("depth") if depth is None else [round(float(np.percentile(depth[m], q)), 3) for q in (10, 90)]})
    return out


def _round_all(places):
    return [f(p["at"][i] for p in places) for i, f in enumerate((min, min, max, max))]


def _id_range(places):
    ids = [p["id"] for p in places]
    nums = [int(i[1:]) for i in ids]
    if len(ids) == 1:
        return ids[0]
    if nums == list(range(nums[0], nums[0] + len(nums))):
        return f"{ids[0]} to {ids[-1]}"
    return ", ".join(ids)


def small_openings(count, pixels, at):
    """One note counting `see_through` places below `SEE_THROUGH_MIN_PX` that stayed solid."""
    noun, verb = ("place", "looks") if count == 1 else ("places", "look")
    return {"check": "small_openings", "at": [int(v) for v in at], "tried": 0, "hint": True,
            "count": int(count), "pixels": int(pixels),
            "say": f"{count} small {noun} below {SEE_THROUGH_MIN_PX} px ({pixels} px) {verb} like the ground and stayed solid"}


def may_open(places, *, has_cutout=None):
    """The open point for the numbered `places` that may be openings and stay solid until the caller says so."""
    cells = [text.format(ids=_id_range(some), first=some[0]["id"]) for kind, text in (("rim", RIM_ASK), ("light", LIGHT_ASK))
             if (some := [p for p in places if p.get("cells") == kind])]
    every, places = places, [p for p in places if not p.get("cells")]
    ids = [p["id"] for p in places]
    first_solid = next((p["id"] for p in places if p.get("cutout_solid")), None)
    open_group = [p["id"] for p in places if not p.get("cutout_solid")]
    cutout_known = bool(has_cutout) or (first_solid is not None)
    if not places:
        say = ". And ".join(cells)
    elif first_solid is not None and open_group:
        lead = open_group[0] if len(open_group) == 1 else f"{open_group[0]}-{open_group[-1]}"
        say = (f"what lies at {_id_range(places)} looks like the ground, so it was left solid. "
               f"About one in seven before {first_solid} is the thing itself, mostly pale or evenly coloured stretches, so look before you answer. "
               f"{CUTOUT_SOLID_LINE.format(first=first_solid)} "
               f'Open with do=gaps on this layer, such as places={{"{lead}": "drop"}}; unanswered places stay solid')
    elif first_solid is not None:
        say = (f"what lies at {_id_range(places)} looks like the ground, so it was left solid. "
               f"{CUTOUT_SOLID_LINE.format(first=first_solid)} "
               f'Open any real opening with do=gaps on this layer, such as places={{"{ids[0]}": "drop"}}; unanswered places stay solid')
    elif has_cutout is False:
        say = MAY_OPEN_NO_CUTOUT.format(ids=_id_range(places), last=ids[-1])
    else:
        say = MAY_OPEN.format(ids=_id_range(places), last=ids[-1])
    if places and cells:
        say = ". And ".join([say, *cells])
    if painted := [p for p in every if p.get("painted")]:
        say += ". " + PAINTED_ASK.format(ids=_id_range(painted))
    out = {"check": "may_open", "at": _round_all(every), "tried": 0, "hint": True, "pixels": sum(p["pixels"] for p in every),
           "places": every, "say": say}
    if has_cutout is not None:
        out["has_cutout"] = bool(has_cutout)
    elif cutout_known:
        out["has_cutout"] = True
    if first_solid is not None:
        out["cutout_solid_from"] = first_solid
    return out


def lift(before, after, inside, rest, *, hole=None, went=None, mirrored=None, near=None,
         surface=False, soft_mask=None, tree=None, cut=None, search=None, depth=None,
         made=None, ways=None, slivers=None, root=None, stack=None, used_names=None, pixel_art=None, covers=None, openings=None, known_shades=None,
         shadow_doubt=None, disputed_shade=None, rim_allowed=None, cut_edge=None, accepted=None, source=None, said=None, apart=None, called=None, areas=True,
         witness=None, full_drawing=False, whole_losses=(), group_plate=None):
    """Turn (picture before, emptied picture, what was lifted, what stays) into lifted layers, their shade layers,
    and the shared-out rest.

    `before`, `after`: uint8 RGB (H, W, 3) before and after lifting `inside`.
    `inside`: lifted rows (each with `name`, `mask`, optional `role`, `parent`, `depth`, `score`).
    `rest`: staying rows beneath (each with `name`, `mask`, optional `word`, `role`, `parent`, `depth`, `score`).
    `hole`: bool (H, W) of painted pixels in `after` (default: where `inside` covers or `after` differs from `before`).
    `went`: bool (H, W) of cast shade/reflection lifted outside `inside` (default: empty).
    `mirrored`: float32 (H, W) reflection strength in `went` (default: zeros).
    `near`: bool (H, W) allowed change region (default: whole canvas).
    `surface`: True when lifting a scene surface rather than an object (keeps untouched pixels solid, skips `search`).
    `tree`, `cut`, `search`, `depth`: as in `run`. `covers`: what `cut` gave for `inside` already.
    `made`, `ways`, `slivers`, `root`, `stack`, `used_names`: optional state from `run`.
    `known_shades`: masks keyed by caster; they take precedence over nearest-object attribution.
    `shadow_doubt`: paint that the drafts changed near a cast but that failed the shadow measurement.
    `accepted`: bool (H, W), what left with the things; `after` is then the picture to go on from, as it is. What it changed elsewhere is
    no part of a thing and belongs to its resting correction.
    `areas`: False keeps the known outline of a limb in flat art, see `layer_matte.against`.
    `witness`: (tone-matched backing, where it is available, missing rim), from the unjoined drawing.
    `full_drawing`: pass the finished edit picture on unchanged; its difference is ownership and rest evidence.
    `whole_losses`: (name, outline, leaves) of things missing from a connected drawing.
    `group_plate`: the selected connected plate before any explicitly accepted paint is added.
    `cut_edge`: known split between parts of one surface. Use the ownership mask there.
    `source`: the picture as it was given. With it nothing opens a layer of which no pixel shows there: the drawing made it up.

    `said`: bool (H, W), paint that the caller gave back to the ground. `called`: {name: bool (H, W)}, paint nobody owns that the caller gave
    a name: a layer of that name once most of it has left. `apart`: bool (H, W), what earlier rounds made such layers of; their paint is
    laid down by nobody else.

    Returns {"after", "hole", "lifted", "shades", "rest", "bounds", "faults", "own", "noted"}; `own`: {name of a new layer: bool (H, W)}, what
    nobody owned and left too (`layer_leftovers.went_along`); `noted`: {thing: bool (H, W)}, ground beside it that may be a part of it.
    """
    import numpy as np
    from scipy import ndimage
    import layer_build
    import layer_leftovers
    import layer_matte
    import layer_own
    import layer_paint
    import layer_shadow

    now = np.ascontiguousarray(np.asarray(before)[..., :3])
    after = np.ascontiguousarray(np.asarray(after)[..., :3])
    h, w = now.shape[:2]
    masks = [np.asarray(r["mask"], bool) for r in inside]
    whole = reduce(np.logical_or, masks) if masks else np.zeros((h, w), bool)
    near_m = np.ones((h, w), bool) if near is None else np.asarray(near, bool)
    went_m = (np.zeros((h, w), bool) if went is None else np.asarray(went, bool)) & near_m & ~whole
    if hole is None:
        hole_m = (whole | (np.abs(after.astype(np.int16) - now).max(axis=2) > 6)) & near_m
    else:
        hole_m = np.asarray(hole, bool) & near_m
    approved_paint = ~hole_m if group_plate is None else np.any(after != group_plate, axis=2)
    agreed_extra = (np.asarray(accepted, bool) & approved_paint & ~whole & np.any(after != now, axis=2)
                    if full_drawing and accepted is not None else np.zeros_like(whole))
    with_it = None if accepted is None else np.asarray(accepted, bool) | whole
    if with_it is not None:
        if said is not None and not surface:            # the caller said it stays, whatever the drawing did there
            after, with_it = np.where((said & ~whole)[..., None], now, after), with_it & ~said | whole
            hole_m &= ~said | whole
        hole_m |= np.any(after != now, axis=2)
    if full_drawing:
        hole_m = whole | np.any(after != now, axis=2)
    rest_rows = [dict(r, mask=np.asarray(r["mask"], bool)) for r in rest]
    held_paint = reduce(np.logical_or, (r["mask"] for r in rest_rows if r.get("role") == "scene" and r.get("rest_of")), np.zeros_like(whole))
    glass = (np.asarray(mirrored) > SHADE) if mirrored is not None else np.zeros_like(whole)
    band = max(2, round(max(h, w) / 600))
    own, stood_by, noted, plain = {}, {}, {}, np.zeros_like(whole)
    settled = plain
    backing, backed, proved_rim = witness if witness is not None else (now, plain, plain)
    if with_it is not None and not surface and masks:   # what stood there unnamed and is gone too is a thing of its own, right beside
        told = reduce(np.logical_or, (m for m in (*(known_shades or {}).values(), said, apart, *(called or {}).values()) if m is not None), glass)
        stays_whole = [m for _, m, leaves in whole_losses if not leaves and not np.any(m & agreed_extra)]
        named_by_caller = reduce(np.logical_or, (called or {}).values(), np.zeros_like(whole))
        leaves_whole = [m & ~named_by_caller for name, m, leaves in whole_losses
                        if leaves and name == "a source thing" and 2 * np.count_nonzero(m & named_by_caller) < m.sum()]
        settled = reduce(np.logical_or, (m for _, m, _ in whole_losses), told) & ~agreed_extra | named_by_caller
        measured = after
        if witness is not None:
            proved_rim = proved_rim & ~told & near_m & ~whole
            if cut is not None:
                measured = np.where(backed[..., None], backing, now)
        pieces, plain, unsure, anew = layer_leftovers.went_along(now, measured, whole, rest_rows, settled | proved_rim)
        if witness is not None and cut is not None:
            near_cover = layer_paint.grown(whole, .02)
            pieces = [p for p in pieces if np.any(p & near_cover)]
            never = reduce(np.logical_or, (r["mask"] for r in rest_rows if r.get("role") != "scene"), settled)
            cavity = ndimage.binary_fill_holes(whole) & ~whole & backed & ~never
            missing = cavity & (np.abs(now.astype(np.int16) - backing).max(axis=2) > 14)
            labels, count = ndimage.label(missing, np.ones((3, 3)))
            for index in np.flatnonzero(np.bincount(labels[missing], minlength=count + 1) >= 36):
                p = labels == index
                if not any(np.any(p & known) for known in pieces):
                    pieces.append(p)
            cut_pieces = layer_leftovers.cut_losses(now, backing, pieces, backed, never, cut, pixel_art)
            cut_all = reduce(np.logical_or, cut_pieces, np.zeros_like(whole))
            for p in cut_pieces:
                if not full_drawing:
                    after = np.where(p[..., None], backing, after)
                hole_m |= p
                unsure &= ~p
            proved_rim &= ~cut_all
            # The difference regions can nominate objects, but cannot decide which
            # pixels of a standing object to paste back into a saved drawing.
            for p in pieces:
                unsure |= p & ~(cut_all | proved_rim)
            pieces, anew = cut_pieces, np.zeros_like(anew)
        if full_drawing:
            from removal_base import _on_lift

            unsure |= anew
            anew = np.zeros_like(anew)
            for mask in stays_whole:
                unsure |= mask
            # A later caller can explicitly accept paint beyond the drawn
            # plate. Otherwise a lost outline must belong to this lift.
            carried = [p for p in pieces if np.any(p & agreed_extra) or _on_lift(p, whole)]
            for p in pieces:
                if not any(p is q for q in carried):
                    unsure |= p
            pieces = [*carried, *leaves_whole]
        after = np.where(anew[..., None], now, after)       # it stays, so it stays as it was
        with_it, hole_m, went_m, unsure = with_it & ~anew, hole_m & ~anew, went_m & ~anew, unsure | anew
        named_stays = reduce(np.logical_or, (r["mask"] for r in rest_rows if r.get("role") != "scene"), settled)
        changed = hole_m & ~named_stays & ~went_m & ~proved_rim & ~held_paint & (
            np.abs(after.astype(np.int16) - now).max(axis=2) > layer_leftovers.PAINT)
        loose = layer_leftovers.loose_ground(changed, whole)
        sizeable = []
        for p in pieces:                                # a cutout may shrink the nominated shape to a few pixels
            keep = p if (p & settled).any() else layer_leftovers.pieces(p)
            unclaimed = p & ~keep & hole_m & ~(settled | went_m | proved_rim)
            loose |= layer_leftovers.loose_ground(unclaimed, whole, all_small=True)
            if keep.any():
                sizeable.append(keep)
        if loose.any():
            after[loose] = now[loose]
            with_it, hole_m, unsure = with_it & ~loose, hole_m & ~loose, unsure & ~loose
        pieces = [(None, p & ~loose) for p in sizeable if np.count_nonzero(p & went_m) <= .5 * np.count_nonzero(p)]  # not its shade or mirror image
        for name, m in (called or {}).items():
            left_too = m & ~reduce(np.logical_or, (r["mask"] for r in rest_rows if r.get("role") != "scene"), whole) & np.any(after != now, axis=2)
            if 2 * np.count_nonzero(left_too) > np.count_nonzero(m):
                pieces.append((name, left_too))
                plain &= ~left_too
        unsure = layer_leftovers.pieces(unsure)         # only a piece somebody could name is asked about
        used = {r["name"] for r in (*inside, *rest_rows)} | set(used_names or ())
        inside, seen_by, first = list(inside), None if covers is None else list(covers), [r["name"] for r in inside]
        for name, piece, mine in ((n, p, m) for n, p in [*pieces, (None, unsure)] if p.any() for m in [_share_out(masks, (h, w), p)]):
            near_to = first[int(np.bincount(mine[piece]).argmax())]
            if piece is unsure:
                noted = {n: piece & (mine == k) for k, n in enumerate(first) if (piece & (mine == k)).any()}
                continue
            name = name or next(n for n in (f"beside_{near_to}_{k}" for k in range(1, len(used) + 2)) if n not in used)
            used.add(name)
            own[name], stood_by[name] = piece, near_to
            at, thing = next((k, r["mask"]) for k, r in enumerate(inside) if r["name"] == near_to)
            under, around = np.roll(piece, 1, axis=0) & thing, ndimage.binary_dilation(piece) & thing
            at += np.count_nonzero(under) <= .5 * np.count_nonzero(around)              # it stands on the thing, or else behind it
            inside.insert(at, dict(name=name, mask=piece, word=None, role="object", parent=None, score=0, source="unowned", depth=None))
            if seen_by is not None:
                seen_by.insert(at, None)
        covers = seen_by
        masks = [np.asarray(r["mask"], bool) for r in inside]
        whole = reduce(np.logical_or, masks)
        with_it, went_m = with_it | whole, went_m & ~whole
    reserved = np.zeros_like(whole) if disputed_shade is None else disputed_shade & ~whole
    cast = went_m & ~glass & ~(held_paint | reserved)
    shade, fp_cast = layer_shadow.shadow_evidence(now, after, cast)

    if shade.any():
        # Whatever lies directly between the lifted thing and its own confirmed cast (both gone)
        # belongs to the contact seam/shadow and must come from the draft, not revert to source.
        reach = max(6, round(max(h, w) * .008))
        between = (cast & ~shade) & layer_own.grow(whole, reach) & layer_own.grow(shade, reach)
        if between.any():
            shade = shade | between
            fp_cast = fp_cast & ~between
    near_fp, away_fp = layer_leftovers.keep_relevant(fp_cast, masks, [shade] if shade.any() else (), gap=2)
    draft_drift = away_fp.copy()
    if shadow_doubt is not None:
        draft_drift |= shadow_doubt & ~(whole | shade | reserved)
    unowned = near_fp
    if near_fp.any():
        import cv2 as _cv

        n_cc, _, st_cc, _ = _cv.connectedComponentsWithStats(near_fp.astype(np.uint8), connectivity=8)
        n_big = sum(1 for i in range(1, n_cc) if st_cc[i, 4] >= 24)
        n_flecks = sum(1 for i in range(1, n_cc) if st_cc[i, 4] < 24)
        shattered = near_fp.sum() > shade.sum() and (n_big >= 8 or n_flecks >= 50)
        if shattered:
            draft_drift |= near_fp
            unowned = np.zeros_like(whole)
    if with_it is not None:                             # what is no plain shade is the thing's resting correction
        unowned, held_paint = np.zeros_like(whole), np.zeros_like(whole)
        went_m &= glass | shade & np.all(after >= now, axis=2)
    else:
        held_paint = (held_paint | fp_cast | (cast & ~shade) | reserved) & ~whole
        went_m &= (glass | shade) & ~held_paint
    hole_m &= ~held_paint
    border_hole, spared = hole_m & ~whole & ~went_m, np.zeros((h, w), bool)
    if border_hole.any() and with_it is None:
        bwin = layer_paint.window(border_hole, 0)
        bh_sub = border_hole[bwin]
        for r in rest_rows:                             # a pole so thin that the painted border takes most of it stays as it was
            rm = r["mask"]
            hit = np.count_nonzero(rm[bwin] & bh_sub)
            if hit:
                seen_n = np.count_nonzero(rm & ~whole)
                if hit > 0.5 * seen_n:
                    spared |= rm
                    hole_m[bwin] &= ~(rm[bwin] & ~whole[bwin] & ~went_m[bwin])
                    bh_sub = hole_m[bwin] & ~whole[bwin] & ~went_m[bwin]
    is_pixel = pixel_art
    if is_pixel is None:
        import pixel_layers
        is_pixel = pixel_layers.measured(now) or False
    seen, strip, hangs, lobe_offers = [None] * len(masks), np.zeros_like(whole), np.zeros_like(whole), np.zeros_like(whole)
    contact_paint = went_m.copy()
    openings_m = np.asarray(openings, dtype=bool) if openings is not None else None
    if not surface:
        seen = layer_matte.covers(now, masks, cut) if covers is None else covers    # the outline is what the picture itself shows, not where the drawing differs
        rim = layer_matte.loose(now, masks, seen, [r["mask"] for r in rest_rows if r.get("role") != "scene"]) & layer_paint.grown(whole, layer_paint.HANG) & near_m & ~spared
        if (stop := (went_m | reserved) & rim).any():
            rim = layer_paint.edge_connected(whole, rim, stop) & ~whole
        hangs = rim
        hole_m = hole_m | rim & (np.abs(after.astype(np.int16) - now).max(axis=2) > 6)      # what hangs out of the painted border leaves too
        beside = hole_m & ~whole & ~went_m
        ground, strip = layer_matte.beyond(now, after, masks, seen, beside, [r["mask"] for r in rest_rows if r.get("role") != "scene"], offer=lobe_offers)
        old = layer_matte.only_ground(now, after, whole, beside) & ~rim
        ground = ground | (layer_matte.moved(now, after, old) if any(s is not None for s in seen) else old)
        if with_it is None:
            hole_m = hole_m & ~ground
        else:
            with_it = with_it & ~ground | rim | whole
        # Ground matching cannot give a witnessed moving fringe back to a
        # staying layer. Only do this where that layer receives paint and the
        # draft actually reaches the fringe; a bounding box is no evidence.
        if rest_rows and not is_pixel:
            fringe = rim if soft_mask is None else rim | np.asarray(soft_mask, bool)
            fringe = fringe & near_m & ~whole & ~spared & ~strip
            if rim_allowed is not None:
                fringe &= rim_allowed
            if fringe.any():
                fringe &= reduce(np.logical_or, (r["mask"] for r in rest_rows))
                contact_paint[fringe] |= np.any(after[fringe] != now[fringe], axis=1)
    hole_m &= ~held_paint
    contact_paint &= ~held_paint
    if cut_edge is not None:
        contact_paint &= ~cut_edge
        hole_m &= whole | ~cut_edge
    if with_it is not None:
        contact_paint = hole_m.copy()
    if full_drawing:
        proved_rim &= np.any(after != now, axis=2)
    if proved_rim.any():
        proved_rim &= ~held_paint
        if rim_allowed is not None:
            proved_rim &= rim_allowed
        if cut_edge is not None:
            proved_rim &= ~cut_edge
        if is_pixel:
            import pixel_layers

            proved_rim &= ~pixel_layers.Cells(is_pixel, (h, w)).whole(~proved_rim)
        if not full_drawing:
            after = np.where(proved_rim[..., None], backing, after)
        hole_m |= proved_rim
        contact_paint |= proved_rim
    hole_m |= contact_paint
    if full_drawing:
        hole_m |= np.any(after != now, axis=2)
        contact_paint = hole_m.copy()
    else:
        after = np.where(hole_m[..., None], after, now)
    # A pixel beside the thing that the paint hardly changed was never part of it.
    thing_area = whole if soft_mask is None else (whole | np.asarray(soft_mask, bool))
    off = np.abs(after.astype(np.int16) - now).max(axis=2)
    same = hole_m & ~thing_area & (off <= np.where(contact_paint, 1, 6))
    if not full_drawing:
        after[same] = now[same]
    # Its shade is a layer of its own: the share of light left on the ground, so that laid over the paint it gives the picture.
    shades = {}
    mirrored_m = np.where(went_m, np.zeros((h, w), np.float32) if mirrored is None else mirrored, 0)
    if (mirrored_m > SHADE).sum() >= 40:
        shades["reflection"] = mirrored_m
    dark = went_m & ~(mirrored_m > SHADE)
    shaded = after
    if dark.any():
        if not full_drawing:
            after[dark] = np.maximum(after[dark], now[dark])
        shaded = np.where(dark[..., None], now, after)
        shades["shadow"] = layer_shadow.multiply_rgba(now, after, dark)
    if "reflection" in shades:                      # it has a layer of its own, so it is not the thing's edge
        shaded = np.where((mirrored_m > SHADE)[..., None], now, shaded)
    if with_it is not None:                         # the matte takes every change for the thing; a mirror image or light beside it is none
        edge = with_it if went is None else with_it & ~np.asarray(went, bool) | whole
        shaded = np.where(edge[..., None], shaded, now)
    faults = []
    bleed = round(max(h, w) * BLEED)
    pad = bleed + max(12, 4 * band, round(max(h, w) * layer_paint.HANG)) + 4      # as far as a loose hair hangs out
    clusters = _matte_clusters(masks, (h, w), pad)
    coverage = None
    if not surface and not is_pixel and any(s is not None for s in seen):
        cover, trusted = layer_matte._shown(now, None, masks, seen, ~whole)
        if rim_allowed is not None:
            trusted &= rim_allowed
        cover[~trusted] = np.nan
        coverage = cover
    others = reduce(np.logical_or, (np.asarray(r["mask"], bool) for r in rest if r.get("role") != "scene"), np.zeros((h, w), bool))
    st_gaps = None
    for idxs, cwin in clusters:
        sub_whole = reduce(np.logical_or, (masks[k][cwin] for k in idxs))
        sub_gaps = layer_matte.see_through(now[cwin], shaded[cwin], sub_whole)
        if sub_gaps.any():
            if st_gaps is None:
                st_gaps = np.zeros((h, w), bool)
            st_gaps[cwin] |= sub_gaps
    explicit_gaps = (openings_m & whole) if (openings_m is not None and (openings_m & whole).any()) else None
    if strip.any():
        for r, m in zip(inside, masks):
            if np.count_nonzero(strip & m) >= 40:       # a crumb is no news
                y, x = np.nonzero(strip & m)
                faults.append((r["name"], {"check": "outline", "at": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], "tried": 0, "hint": True, "say": WIDER}))
    shows = None
    if explicit_gaps is not None or strip.any():
        shows = (explicit_gaps | strip) if explicit_gaps is not None else strip
        shaded = np.where(shows[..., None], now, shaded)
        if with_it is None:
            after[shows] = now[shows]
            hole_m = hole_m & ~shows
    by_itself = np.zeros((h, w), np.uint8)          # 2 perhaps an opening (stays solid until answered)
    lifted_by_k, bounds_out = {}, {}
    made_map = made or {}
    ways_list = ways if ways is not None else []
    slivers_map = slivers or {}
    root_map = root or {}
    tree_obj = tree or {}
    for idxs, cwin in clusters:
        sub_whole = reduce(np.logical_or, (masks[k][cwin] for k in idxs))
        sub_body = sub_whole if shows is None else (sub_whole & ~shows[cwin])
        contact = None if cut_edge is None else cut_edge[cwin]
        rim, sub_seen = np.zeros(sub_body.shape, bool), np.zeros(sub_body.shape, np.uint8)
        sub_alpha, sub_colour = layer_matte.against(
            now[cwin], shaded[cwin], sub_body,
            band=None if is_pixel else band, closed=sub_body, pixel_art=is_pixel,
            gaps=np.zeros_like(sub_body) if shows is None else shows[cwin],
            coverage=None if coverage is None else coverage[cwin], independent=not surface, rim_out=rim,
            gaps_out=sub_seen, areas=areas, others=others[cwin],
        )
        extra = proved_rim[cwin]
        if coverage is not None and not is_pixel:
            cov_c = coverage[cwin]
            extra = extra & ~(np.isfinite(cov_c) & (cov_c < 0.5))
        if extra.any():
            import layer_cleanup

            if is_pixel:
                sub_alpha[extra], sub_colour[extra] = 1, now[cwin][extra]
            else:
                guide = np.where(extra, 128, np.where(sub_body, 255, 0)).astype(np.uint8)
                alpha = layer_matte.plate_alpha(now[cwin], after[cwin], guide, sub_body | extra, independent=True)
                rgba, _ = layer_cleanup.recover_foreground(now[cwin], alpha, plate=after[cwin])
                sub_alpha[extra], sub_colour[extra] = rgba[..., 3][extra] / 255, rgba[..., :3][extra]
        if sub_seen.any():
            by_itself[cwin] = np.maximum(by_itself[cwin], sub_seen)
        if contact is not None and contact.any():
            sub_alpha[contact] = sub_whole[contact]
            sub_colour[contact] = now[cwin][contact]
            rim &= ~contact
        if not surface and not is_pixel and rim.any():
            import layer_cleanup

            sub_alpha, crumb_info = layer_cleanup.drop_loose_crumbs(sub_alpha, outline=sub_body)
            dropped_crumbs = crumb_info["dropped_mask"]
            if dropped_crumbs.any():
                sub_colour[dropped_crumbs] = 0
                rim |= dropped_crumbs
        # Keep the cleaned receiver behind its rest-only rim correction.
        # Otherwise restore_exact paints the original fringe back onto it.
        rim |= contact_paint[cwin] & hole_m[cwin] & ~went_m[cwin]
        if surface:                                 # the part that is not painted beneath is simply all there
            sub_alpha = np.where(sub_body & ~hole_m[cwin], 1.0, sub_alpha)
        cy0, cx0 = cwin[0].start, cwin[1].start
        ch, cw = sub_whole.shape
        if len(idxs) == 1:
            k = idxs[0]
            sub_owner = np.where((sub_alpha > 0) | rim, 0, -1).astype(np.int32)
            local_wins = _windows(sub_owner, 1, bleed)
        else:
            support = (sub_alpha > 0) | rim
            sub_owner = _share_out([masks[k][cwin] for k in idxs], (ch, cw), support)
            local_wins = _windows(np.where(support, sub_owner, -1), len(idxs), bleed)
        for local_i, (k, lwin) in enumerate(zip(idxs, local_wins)):
            if lwin is None:
                continue
            r = inside[k]
            ly, lx = lwin
            win = (slice(cy0 + ly.start, min(cwin[0].stop, cy0 + ly.stop)), slice(cx0 + lx.start, min(cwin[1].stop, cx0 + lx.stop)))
            mine = sub_alpha[lwin] if len(idxs) == 1 else np.where(sub_owner[lwin] == local_i, sub_alpha[lwin], 0)
            rgba = _on_canvas(np.dstack([sub_colour[lwin], np.rint(mine * 255).astype(np.uint8)]), win, (h, w))
            prior = made_map.get(r["name"])
            paint = _on_canvas(np.where(mine > 0, prior[win], 0).astype(prior.dtype), win, (h, w)) if prior is not None else None
            hides = [m["mask"][win] for m in inside if m["name"] != r["name"] and _over(tree_obj, m["name"], r["name"])]
            if stack is not None or lifted_by_k:
                seen_stack = [*(stack or ()), *(lifted_by_k[j] for j in sorted(lifted_by_k))]
                hides += [_mask_of(seen_stack, a, (h, w))[win] for a in slivers_map.get(root_map.get(r["name"]), ())]
            if hides:
                paint = _tuck(rgba, paint, reduce(np.logical_or, hides), ways_list, win,
                              lambda at, name=r["name"]: faults.append((name, {"check": "continued", "at": at, "tried": 0, "say": layer_paint.CONTINUED})),
                              draft=None if prior is None else (now[win], prior[win]))
            bounds_out[r["name"]] = (win[1].start, win[0].start, win[1].stop, win[0].stop)
            lifted_by_k[k] = dict(name=r["name"], rgba=rgba, row=_thin_row(r), made=paint, blend="normal", of=None)
            if rim[lwin].any():
                lifted_by_k[k]["matte_rim"] = _on_canvas(rim[lwin] & (sub_owner[lwin] == local_i), win, (h, w))
    for name in [n for n in own if n not in (called or {})]:            # what is left of it beside the ground may be loose pixels
        k = next(k for k, r in enumerate(inside) if r["name"] == name)
        s = lifted_by_k.get(k)
        if s is not None and layer_leftovers.pieces(s["rgba"][..., 3] > 127).any():
            continue
        t = next(t for t, r in enumerate(inside) if r["name"] == stood_by[name])
        restore = layer_leftovers.loose_ground(masks[k], masks[t], all_small=True) & ~(settled | went_m)
        if restore.any():
            after[restore] = now[restore]
            hole_m &= ~restore
            contact_paint &= ~restore
            whole &= ~restore
        masks[t] = masks[t] | (masks[k] & ~restore)
        inside[t] = dict(inside[t], mask=masks[t])
        if s is not None and t in lifted_by_k:
            owner = lifted_by_k[t]
            edge = (s["rgba"][..., 3] > 0) & ~restore & (owner["rgba"][..., 3] == 0)
            owner["rgba"][edge] = s["rgba"][edge]
            if edge.any():
                a, b, c, d = bounds_out[stood_by[name]]
                x, y, u, v = layer_own.box(edge)
                bounds_out[stood_by[name]] = (min(a, x), min(b, y), max(c, u), max(d, v))
                if s["made"] is not None:
                    if owner["made"] is None:
                        owner["made"] = np.zeros_like(s["made"])
                    owner["made"][edge] = s["made"][edge]
            if s.get("matte_rim") is not None:
                owner["matte_rim"] = owner.get("matte_rim", False) | (s["matte_rim"] & ~restore)
        del inside[k], masks[k], own[name]
        bounds_out.pop(name, None)
        lifted_by_k = {j - (j > k): v for j, v in lifted_by_k.items() if j != k}
    if with_it is not None and not surface:             # beside its mask a thing has its edge and its hair, and nothing else
        beyond = ~(ndimage.binary_dilation(whole, iterations=band) | hangs)
        for s in lifted_by_k.values():
            more = (s["rgba"][..., 3] > 0) & beyond
            back = more & (plain | ndimage.binary_dilation(ndimage.binary_opening(more, iterations=band + 1), iterations=band))
            if back.any():
                s["rgba"][back] = 0
                if s["made"] is not None:
                    s["made"][back] = 0
                s["matte_rim"] = back if s.get("matte_rim") is None else np.asarray(s["matte_rim"]) | back
    if full_drawing:
        # Exact rest on a changed plate may use a patch carried by the lift,
        # including inside a soft cutout. It never retouches the plate.
        for s in lifted_by_k.values():
            rim = s.get("matte_rim")
            s["matte_rim"] = (s["rgba"][..., 3] > 0) | (rim if rim is not None else False)
    if with_it is not None:                         # what the drawing changed too far off for any of the windows above
        far = contact_paint & (~went_m if not full_drawing else True) & np.any(after != now, axis=2)
        for s in lifted_by_k.values():
            if s.get("matte_rim") is not None:
                far &= ~np.asarray(s["matte_rim"])
        if far.any():
            owner = _share_out(masks, (h, w), far)
            for k, s in lifted_by_k.items():
                if (mine := far & (owner == k)).any():
                    s["matte_rim"] = mine if s.get("matte_rim") is None else np.asarray(s["matte_rim"]) | mine
    if apart is not None:
        for s in lifted_by_k.values():
            if s.get("matte_rim") is not None:
                s["matte_rim"] = np.asarray(s["matte_rim"]) & ~apart
    tree_parts_by_name = {p.get("name"): p for p in tree_obj.get("parts", ()) if isinstance(p, dict)}
    has_places = by_itself.any() or (st_gaps is not None) or lobe_offers.any()
    for r, m in zip(inside, masks) if has_places else ():
        part_open = m & (by_itself == 2)
        lobe_part = None
        if lobe_offers.any():
            lobe_part = m & lobe_offers
            if shows is not None:
                lobe_part &= ~shows
            part_open |= lobe_part
        if st_gaps is not None:
            st_part = m & st_gaps
            if shows is not None:
                st_part &= ~shows
            if st_part.any():
                s_ids, _ = ndimage.label(st_part, np.ones((3, 3)))
                small_cnt, small_px, small_box = 0, 0, None
                for si, sat in enumerate(ndimage.find_objects(s_ids), 1):
                    scomp = s_ids[sat] == si
                    spx = int(scomp.sum())
                    if spx >= SEE_THROUGH_MIN_PX:
                        part_open[sat] |= scomp
                    elif spx >= layer_matte.GAP[2] and not (scomp & part_open[sat]).any():
                        small_cnt += 1
                        small_px += spx
                        bx = [sat[1].start, sat[0].start, sat[1].stop, sat[0].stop]
                        small_box = bx if small_box is None else [
                            min(small_box[0], bx[0]), min(small_box[1], bx[1]),
                            max(small_box[2], bx[2]), max(small_box[3], bx[3]),
                        ]
                if small_cnt:
                    faults.append((r["name"], small_openings(small_cnt, small_px, small_box)))
        if part_open.any():
            prev_part = tree_parts_by_name.get(r["name"]) or {}
            start_id = int(prev_part.get("next_place_id") or 1)
            for o in prev_part.get("open") or ():
                if o.get("check") in ("may_open", "opened"):
                    for p in o.get("places") or ():
                        pid = str(p.get("id") or "")
                        if pid.startswith("P") and pid[1:].isdigit():
                            start_id = max(start_id, int(pid[1:]) + 1)
            places = layer_matte.gap_places(part_open, start=start_id, coverage=coverage)
            if places:
                if lobe_part is not None and lobe_part.any():
                    for p in places:
                        (px0, py0, px1, py1), plocal = layer_matte.gap_local_mask(p, (h, w))
                        if np.any(lobe_part[py0:py1, px0:px1] & plocal):
                            p["ask_only"] = True
                faults.append((r["name"], may_open(places, has_cutout=coverage is not None)))
                if isinstance(prev_part, dict) and r["name"] in tree_parts_by_name:
                    prev_part["next_place_id"] = start_id + len(places)
    lifted = [lifted_by_k[k] for k in range(len(inside)) if k in lifted_by_k]
    for s in lifted:
        if s.get("matte_rim") is not None:              # its edge is settled over this picture, not over what later things threw on it
            s["began"] = np.where(s["matte_rim"][..., None], np.dstack([now, np.full((h, w), 255, np.uint8)]), 0).astype(np.uint8)
    shade_layers = []
    taken = {s["name"] for s in (stack or ())} | {s["name"] for s in lifted}
    if shades:
        cast = np.any([v[..., 3] > 0 if v.ndim == 3 else v > SHADE for v in shades.values()], axis=0)
        owner = _share_out(masks, (h, w), cast)     # what falls has its thing too, also where the thing itself is not
        claimed = [(k, cast & known_shades[r["name"]]) for k, r in enumerate(inside) if known_shades and r["name"] in known_shades]
        if claimed:
            single = np.sum([m for _, m in claimed], axis=0) == 1
            for k, m in claimed:
                owner[m & single] = k
        for kind, value in shades.items():
            for item, part in _build_shades(kind, value, now, after, inside, owner, taken, rest):
                taken.add(item["name"])
                shade_layers.append({**item, "part": part})
    out_rest = []
    if rest:
        deep = depth(after) if depth else None
        tree_parts = {p["name"]: p for p in tree_obj.get("parts", ())}
        roles = _staying_words(rest_rows, tree_obj)
        lifted_places = {}

        def remember(row, mask):
            for word in _row_words(row) & roles.keys():
                lifted_places[word] = lifted_places[word] | mask if word in lifted_places else mask

        for r in inside:
            remember(r, r["mask"])
        for s in (stack or ()):
            if s.get("blend") == "normal" and s.get("of") is None:
                remember(s.get("row") or tree_parts.get(s["name"], {}), s["rgba"][..., 3] > 127)
        finds, unplaced = [], []
        seen_now = [{**f, "role": f.get("role") or roles.get(f["word"])} for f in (search(after, sorted(roles)) if search and not surface and roles else ())]
        invented = [] if source is None else made_up(seen_now, (after == np.asarray(source)[..., :3]).all(axis=2), rest_rows)
        for f in seen_now:
            if any(f is q for q in invented):
                unplaced.append(f)
                continue
            w_f = f["word"]
            if w_f not in roles:
                continue
            if w_f in lifted_places:
                fmask = np.asarray(f["mask"]) > 0.5
                fnew = fmask & hole_m
                fseen = fmask & ~hole_m
                # Allow extending an existing staying layer of the same word, but never spawn a new layer
                # from the exact place where that word was already lifted.
                touches_staying = any(np.count_nonzero(r["mask"] & fseen) >= 20 for r in rest_rows if r.get("word") in roles and w_f in _row_words(r))
                if not touches_staying and fnew.any() and np.count_nonzero(fnew & lifted_places[w_f]) >= 0.3 * np.count_nonzero(fnew):
                    unplaced.append(f)
                    continue
            finds.append({**f, "role": f.get("role") or roles[w_f]})
        unclear = []
        before_names = {r["name"] for r in rest_rows}
        strays = _strays(rest_rows, finds, hole_m) if finds else None
        if not finds:
            out_rest = _owners_windowed(now, after, hole_m, rest_rows, deep, region=whole if shows is None else (whole | shows))
        else:
            out_rest = None
        if out_rest is None:
            full_hole = hole_m if strays is None else (hole_m | strays)
            out_rest = layer_build.owners(now, after, full_hole, rest_rows, depth=deep, finds=finds, unclear=unclear)
            _to_surfaces(after, out_rest, finds, full_hole, deep)
            if strays is not None and strays.any():
                for r in out_rest:                      # what only changes hands was in the picture before
                    r["made"] = r["mask"] & hole_m
        else:
            _to_surfaces(after, out_rest, finds, hole_m, deep)
        # Never allow a word already lifted from the same place to open a brand-new layer.
        blocked_fresh = [
            r for r in out_rest
            if r["name"] not in before_names and r.get("word") in lifted_places
            and np.count_nonzero(r["mask"] & lifted_places[r["word"]]) >= 0.25 * max(1, np.count_nonzero(r["mask"]))
        ]
        if blocked_fresh:
            kept_finds = []
            for f in finds:
                mask = np.asarray(f["mask"]) > .5
                if not any(f["word"] in _row_words(r) and np.count_nonzero(mask & r["mask"]) >= .25 * np.count_nonzero(r["mask"])
                           for r in blocked_fresh):
                    kept_finds.append(f)
                else:
                    unplaced.append(f)
            full_hole = hole_m if strays is None else (hole_m | strays)
            out_rest = layer_build.owners(now, after, full_hole, rest_rows, depth=deep, finds=kept_finds, unclear=unclear)
            _to_surfaces(after, out_rest, kept_finds, full_hole, deep)
            if strays is not None and strays.any():
                for r in out_rest:
                    r["made"] = r["mask"] & hole_m
        out_rest = _to_what_lies_behind(after, before_names, out_rest, inside, tree_obj, hole_m, deep)
        _whole_again(out_rest, finds, hole_m, unplaced)
        if cut and finds and not surface:
            from layer_receiver import reoutline
            reoutline(after, rest_rows, out_rest, _found_again(rest_rows, finds, ~hole_m), hole_m, cut, is_pixel)
        _to_the_ground(out_rest, invented, hole_m)
        for few in [r for r in out_rest if r["name"] not in before_names and not layer_leftovers.pieces(r["mask"]).any()]:
            others_ = [r for r in out_rest if r is not few]                 # loose pixels are no thing that came into view
            if not others_:
                continue
            owner = _share_out([r["mask"] for r in others_], (h, w), few["mask"])
            for k, r in enumerate(others_):
                if (got := few["mask"] & (owner == k)).any():
                    mask = r["mask"] | got
                    r.update(mask=mask, made=r["made"] | got & hole_m, area=int(mask.sum()), box=layer_own.box(mask))
            out_rest = others_
        used = set(used_names or ()) | taken
        for r in out_rest:                              # `owners` knows only the names still in the picture, not those already lifted
            if r["name"] not in before_names and r["name"] in used:
                r["name"] = _free(r["name"], used)
            used.add(r["name"])
        for u in unclear:
            x0, y0, x1, y1 = u["at"]
            r = max(out_rest, key=lambda r: np.count_nonzero(r["made"][y0:y1, x0:x1]))
            faults.append((r["name"], {"check": "owner", "at": [int(v) for v in u["at"]], "tried": 0, "say": f"the finder also saw {u['word']} here; it was not clear whose it is"}))
    rim_m = hole_m & ~whole
    if soft_mask is not None:
        rim_m = (hole_m | (np.asarray(soft_mask, bool) & near_m)) & ~whole
    if draft_drift.sum() >= max(200, round(0.0005 * h * w)):
        dbox = layer_own.mask_box(draft_drift)
        if dbox is not None:
            hit_named = [r["name"] for r in rest_rows if r.get("role") != "scene" and (r["mask"] & draft_drift).sum() >= 64]
            where = ", ".join(hit_named[:3]) if hit_named else "the background"
            who = ", ".join(r["name"] for r in inside[:3])
            target_r = hit_named[0] if hit_named else (rest_rows[0]["name"] if rest_rows else (inside[0]["name"] if inside else None))
            if target_r:
                faults.append((target_r, {
                    "check": "draft_drift", "at": [int(v) for v in dbox], "tried": 0, "hint": True,
                    "say": f"this draft also changed {where} away from {who}; pick another draft in picks",
                }))
    return {
        "after": after,
        "hole": hole_m,
        "rim": rim_m,
        "lifted": lifted,
        "shades": shade_layers,
        "rest": out_rest,
        "bounds": bounds_out,
        "faults": faults,
        "unowned": unowned,
        "drift": draft_drift,
        "own": own,
        "noted": noted,
    }


def _shade_caster(shade, rows, root, parts):
    """Resolve the contacts of a cast whose caster was divided into parts."""
    import numpy as np
    import layer_shadow

    name = shade.get("of")
    if name in root:
        return root[name]
    descendants = []
    for row in rows:
        parent = _carrier(parts.get(row["name"], row))
        seen = {row["name"]}
        while parent and parent not in seen:
            if parent == name:
                descendants.append(row)
                break
            seen.add(parent)
            parent = _carrier(parts.get(parent, {}))
    hit = np.asarray(shade["mask"]) > .5
    if not descendants or not hit.any():
        return name
    contacts = {}
    for row in descendants:
        key = root[row["name"]]
        contacts[key] = contacts.get(key, np.zeros_like(hit)) | row["mask"]
    return layer_shadow.associate(hit, [(n, m, None) for n, m in contacts.items()], None)


@layer_signs.entry
def run(source, rows, tree, *, runner=None, budget=None, seed=17, look=None, search=None, depth=None, told=None, recipe=None, cut=None, saves=None, picks=None, settings=None, pixel_art=None, shadows=None,
        review_rounds=False, give_to=None, review=None, seam="auto", offer=None, again=None, things_in=None, whole_held=True, shades=None, signs=None, edit_model=None, added=None, came=None, stop_after=()):
    """Lift everything. Returns (layers, tree); `layers.tree` is that tree.

    `runner(steps, seed)` draws. `look(picture)` finds people and things, for notes. `search(picture, words)` looks for the
    caller's words again in what came into view (finds as `layer_discover.look_for` gives them). `depth(picture)` measures the
    depth map after each round. `told(text)` hears what is being done. `recipe`: the picture's own model, as `layer_paint.hidden` takes it.
    `cut(crops)`: a cutout model's coverage of each crop; without it no gap in a thing opens and its outline is the finder's
    (`layer_matte.covers`).
    `saves` (`layer_saves.Saves`) keeps every finished round with `settings`, and goes on from the one it was opened with; `rows` and
    `tree` then come from there. `picks`: {round: {thing: drawing}}, the caller's choice among the drawings; under (thing, "itself") the one that shows the thing alone. `again`: {round: {thing: {"say", "seed"}}}: draw it with
    the caller's words for what lies there, or another seed. `shades`: {round: {thing: [(box or None, name)]}}: whose the shade is that was asked about beside it.
    `signs`: {round: {thing: sign of the sheet its pick was made on}}, see `layer_paint.hidden`.
    With `review_rounds` no drawing is accepted that the caller has not chosen: the run makes the drawings of a round, hands them to `offer(number,
    record, picture, tree)`, saves the round before and ends, with `next_round` in the tree. Without it that happens only where all drawings of a thing show
    something that the source shows nowhere (`made_up`). `things_in(pictures, words)`: all that the finder sees in each picture, for that.
    `whole_held`: what hands held is completed when it leaves (`layer_held`).
    `added`: names that `layer_added` put into the saved round. The round is saved again with them, and with `review_rounds` the run ends there, before
    anything is drawn. `came(picture, bare, rows, tree, painted, number)`: what a round laid bare that has no name, kept with the round as `new`.
    `stop_after`: numbers of rounds after which the run ends, as the caller has said something about the saved round that is to be asked again."""
    import copy
    import numpy as np
    import layer_discover
    import layer_hands
    import layer_held
    import layer_leftovers
    import layer_matte
    import layer_own
    import layer_paint
    import layer_stops
    import layer_torn
    import pixel_layers
    import layer_fill_flat_pixel as lffp

    src = np.asarray(source)
    now = np.ascontiguousarray(src[..., :3]).copy()
    h, w = now.shape[:2]
    is_pixel = pixel_layers.measured(now, pixel_art) or False      # measured once, on the source: no later picture is asked again
    photo = not is_pixel and lffp.detect_fill_style(now)["style_mode"] == "general"
    was = saves.state() if saves and saves.start else None
    if was:
        if was["size"] != (w, h) or not np.array_equal(was["source"], src):
            raise ValueError("the saved round is of another picture")
        rows, tree, budget = was["rows"], was["tree"], was["budget"]
    tree = copy.deepcopy(tree)
    tree.pop("next_round", None), tree.pop("waiting", None)
    parts = {p["name"]: p for p in tree["parts"]}
    left = [dict(r, role=_role(r, parts), mask=np.asarray(r["mask"], bool)) for r in rows if _role(r, parts) not in LYING]
    lying = [dict(r, role=_role(r, parts), of=parts.get(r["name"], {}).get("of", r.get("of")))
             for r in rows if _role(r, parts) in LYING and layer_discover.reflection_on_water(r, left)]
    root, given = _roots(left, tree), [r["name"] for r in left]
    layer_signs.GUARD.set(layer_signs.Guard(left, tree))
    casts = {}
    for r in lying:
        r["of"] = _shade_caster(r, left, root, parts)
        if r["role"] == "shadow":
            mask = np.asarray(r["mask"]) > .5
            caster = r["of"]
            casts[caster] = casts[caster] | mask if caster in casts else mask
    unresolved = casts.pop(None, np.zeros((h, w), bool))
    disputed = unresolved | (np.sum(list(casts.values()), axis=0) > 1) if len(casts) > 1 else unresolved
    budget = budget or ROUNDS
    todo = was["todo"] if was else plan(left, tree, budget)
    made = {}
    bounds = {}
    ways, stack, facts = [], [], []                     # stack: layer fields, front to back
    slivers = {}
    hands = {r["name"]: np.asarray(r["mask"]) > .5 for r in rows if r.get("hand") or parts.get(r["name"], {}).get("hand")}
    for a, b in todo["slivers"]:
        slivers.setdefault(b, set()).add(a)

    def fault(name, rows_):
        if rows_ and name in parts:
            dest = parts[name].setdefault("open", [])
            seen = {(o.get("check"), tuple(o.get("at") or ()), o.get("say")) for o in dest}
            for row_ in rows_:
                key = (row_.get("check"), tuple(row_.get("at") or ()), row_.get("say"))
                if key not in seen:
                    seen.add(key)
                    dest.append(row_)

    def invented_in(whole, rest, pictures, own):
        """{drawing: what speaks against it}: what it shows in `own` that the source shows nowhere, and large things that nobody named and that
        stay, but are gone from it."""
        import layer_pool

        marks = {name: [] for name in pictures}
        if things_in:
            roles = _staying_words(rest, tree)
            found = things_in(list(pictures.values()), [w for w, role in roles.items() if role != "scene"], [w for w, role in roles.items() if role == "scene"])
            for (name, picture), finds in zip(pictures.items(), found):
                marks[name] += _told_once(made_up(finds, (picture == src[..., :3]).all(axis=2), rest, own))
        if pictures:
            taken = reduce(np.logical_or, [r["mask"] for r in rest if r.get("role") != "scene"], whole)
            items = list(pictures.items())
            min_lost = .1 * whole.sum()
            tasks = [(now, picture, whole, taken, said) for _, picture in items]
            if h * w >= layer_pool.MIN_PIXELS and layer_leftovers.went_along is layer_leftovers._ORIG_WENT_ALONG:
                gone_all = layer_pool.map_ordered(layer_leftovers._went_along_task, tasks)
            else:
                gone_all = [layer_leftovers.went_along(now, picture, whole, rest, said)[0] for _, picture in items]
            for (name, _), gone in zip(items, gone_all):
                marks[name] += [{"lost": int(m.sum()), "at": [int(v) for v in layer_own.mask_box(m)]} for m in gone if m.sum() >= min_lost]
        return marks


    def save(number, *, complete=False, **asked):
        nonlocal last
        last = number
        if saves:
            saves.save(number, {"size": (w, h), "source": src, "rows": rows, "tree": tree, "budget": budget, "todo": todo, "now": now, "left": left, "root": root,
                                "given": given, "made": made, "bounds": bounds, "ways": ways, "stack": stack, "facts": facts, "said": said, "apart": apart, "called": called, **asked}, settings, complete=complete)

    def whose(own, noted, names, losses=()):
        """What nobody owned and left together with `names` is a layer of its own (`own`), or stayed with the ground though a line parts it from
        that (`noted`): both get numbers on the picture of before, which is saved again with them."""
        asked, group, rows_, whose_row = copy.deepcopy(tree), ", ".join(names), left, {}
        classified = reduce(np.logical_or, (m for _, m, _ in losses), np.zeros((h, w), bool))
        for name, mask in (*own.items(), *noted.items()):   # a row for each, or thin ones side by side get one number between them
            mask = mask & ~classified
            rows_, _ = layer_leftovers.scene_paint(rows_, asked, mask, apart=True)
            whose_row.update({r["name"]: name for r in rows_ if r.get("rest_of") and 2 * np.count_nonzero(r["mask"] & mask) > np.count_nonzero(r["mask"])})
        for name in own:
            parts[name] = {"name": name, "parent": None, "role": "object", "over": [], "say": f"nobody named it, and it left the picture together with {group}"}
            tree["parts"].append(parts[name])
        ledger, last_number = layer_leftovers.ledger(now, rows_, asked)
        for piece in ledger:
            on = whose_row.get(piece["layer"]) if "piece" in piece else None
            if on:
                n = piece["piece"]
                say = (f"Piece {n} was unnamed, left the picture together with {group}, and became its own layer" if on in own else
                       f"Piece {n} beside {on} stayed on the background")
                fault(on, [{"check": "whose", "at": [int(v) for v in piece["box"]], "tried": 0, "piece": n, "round": last,
                            "say": f"{say}. To change it: `resume` steps/rounds/{last:02d}.json with whose {{\"{n}\": NAME}} or give_to {{\"piece\": {n}, \"to\": NAME}}, the thing it belongs to or the "
                                   f"ground it stays with, or {{\"piece\": {n}, \"name\": NEW}}"}])
        direct, places = {}, []
        for index, (name, mask, leaves) in enumerate(losses, last_number + 1):
            at = [int(v) for v in layer_own.mask_box(mask)]
            direct[index] = (names[0], name, mask)
            places.append({"number": index, "box": at})
            action = (f"moved off the background together with {names[0]}" if leaves
                      else f"stayed untouched on the background instead of moving with {names[0]}")
            fault(names[0], [{"check": "whose", "piece": index, "at": at, "round": last,
                              "say": f"Piece {index}, {name}, {action}. To change it resume steps/rounds/{last:02d}.json with whose {{\"{index}\": NAME}}, the layer it belongs with"}])
        if places and saves:
            loss_sheet = saves.choice(last + 1)(names[0], "ownership_losses", layer_paint._loss_sheet(now, after, places))
            for note in parts[names[0]]["open"]:
                if note.get("piece") in direct:
                    note["sheet"] = loss_sheet
                    note["say"] = f"{note['say']} See {loss_sheet}."
        if review and saves and whose_row:
            review(now, rows_, asked, last, names)
        if direct:
            asked.setdefault("leftovers", {})["last_piece"] = max(direct)
        save(last, tree=asked, left=rows_, loss_pieces=direct)

    def settle_shade(owner, mask):
        """The caller said whose this shade is: from now on it lies there as a row of its own."""
        nonlocal disputed
        for r in (*lying, *(r for r in rows if _role(r, parts) in LYING)):
            r["mask"] = (np.asarray(r["mask"]) > .5) & ~mask
        disputed = disputed & ~mask
        row = {"name": _free(f"{owner}_shade", {r["name"] for r in rows}), "role": "shadow", "of": owner, "mask": mask, "box": list(layer_own.mask_box(mask)), "told": True}
        rows.append(row)
        for held in (lying, rows):
            held[:] = [r for r in held if np.any(r["mask"]) or r.get("role") not in LYING]
        lying.append(dict(row))

    if was:
        now, left, root, given, made, bounds, ways, stack, facts = (
            was[k] for k in ("now", "left", "root", "given", "made", "bounds", "ways", "stack", "facts"))
    said = was.get("said", np.zeros((h, w), bool)) if was else np.zeros((h, w), bool)         # paint the caller sent back to the ground
    apart = was.get("apart", np.zeros((h, w), bool)) if was else np.zeros((h, w), bool)       # what unnamed paint got a layer of its own
    called = dict(was.get("called") or {}) if was else {}   # {name: bool}, such paint the caller named, until it leaves the picture
    done = last = saves.start["round"] if was else 0
    if give_to:
        if not was:
            raise ValueError("layerise give_to needs resume from the numbered paint sheet")
        moves = [give_to] if isinstance(give_to, dict) else give_to
        direct = was.get("loss_pieces", {})
        reviewed = []
        for move in moves:
            if move["piece"] not in direct:
                reviewed.append(move)
                continue
            carrier, _, mask = direct[move["piece"]]
            if move.get("to") not in (None, *(r["name"] for r in left)):
                raise ValueError(f"piece {move['piece']} needs a named layer on this round")
            if move.get("to") == carrier or move.get("name"):
                called[move.get("name", f"beside_{carrier}_{move['piece']}")] = mask
                said &= ~mask
            else:
                said |= mask
        moves = reviewed
        review_rows = {r["name"]: r for r in left}
        numbered = {p["piece"]: p for p in layer_leftovers.ledger(now, left, tree)[0] if "piece" in p}
        asked_for = [layer_leftovers.selection(review_rows[p["layer"]], p) for m in moves
                     if m.get("to") and (p := numbered.get(m["piece"]))]
        if moves:
            left, tree = layer_discover._review_rest(now, left, tree, None, moves, None, None, 1)
        parts = {p["name"]: p for p in tree["parts"]}
        root.update(_roots(left, tree))
        said = reduce(np.logical_or, asked_for, said)
        for name in [m["name"] for m in moves if m.get("name") and not m.get("to")]:
            row = next(r for r in left if r["name"] == name)                                      # it waits in the ground for the round that takes it along
            ground = next(r for r in left if r["name"] == row["parent"])
            ground["mask"], called[name] = ground["mask"] | row["mask"], row["mask"]
            left = [r for r in left if r is not row]
            tree["parts"] = [p for p in tree["parts"] if p["name"] != name]
            tree["orders"] = [o for o in tree.get("orders") or () if name not in (o.get("front"), o.get("behind"))]
            root.pop(name, None)
        parts = {p["name"]: p for p in tree["parts"]}
        save(done)
        if done in stop_after and saves:
            if review is not None:
                review(now, left, tree, done)
            tree["next_round"] = done + 1 if done < len(todo["rounds"]) else None
            save(done)
    waits = bool(added) and review_rounds or (bool(give_to) and done in stop_after and bool(saves))      # an order or a word alone shows nothing to look at
    if added is not None:
        for name, why in _worn_alone(left, tree).items():
            if name in added:
                fault(name, [{"check": "worn", "at": _box_of(left, name), "tried": 0, "say": why}])
        save(done)
        if waits:
            if review is not None:
                review(now, left, tree, done)
            tree["next_round"] = done + 1 if done < len(todo["rounds"]) else None
            save(done)
    if not was:
        for name, why in _worn_alone(left, tree).items():
            fault(name, [{"check": "worn", "at": _box_of(left, name), "tried": 0, "say": why}])
    for front, behind_ in () if was else todo["short"]:
        y, x = np.nonzero(np.any([r["mask"] for r in left if root.get(r["name"], r["name"]) == front], axis=0))
        fault(behind_, [{"check": "budget", "at": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1], "tried": 0,
                         "say": f"what {front} hides of it is not painted, as the rounds did not suffice: more `rounds` paint it"}])
    if not was:
        save(0)
    was = None
    for number, names in enumerate([] if waits else todo["rounds"], 1):
        if number <= done:
            continue
        inside = [r for r in left if root.get(r["name"], r["name"]) in names]
        if len(inside) > 1:
            import layer_order
            # Order lifted items front-to-back so popping onto the LayerSet places them back-to-front per shared order.
            inside = list(reversed(layer_order.stack_order(inside, tree, group_things=False)))
        names = [n for n in names if any(root.get(r["name"], r["name"]) == n for r in inside)]      # the paint may have closed over one
        if not names:
            continue
        rest = [r for r in left if root.get(r["name"], r["name"]) not in names]
        surface = all(_is_scene(r, parts) for r in inside if r["name"] in names)
        masks = [r["mask"] for r in inside]
        whole = reduce(np.logical_or, masks)
        if not rest and layer_paint.grown(whole, layer_paint.MARGIN).all():
            continue                                    # it fills the picture and nothing is left behind it: it is the ground
        seen = [None] * len(masks) if surface else layer_matte.covers(now, masks, cut)
        true = masks if is_pixel or surface or not rest else layer_matte.shared_lines(now, layer_matte.without_corners(now, masks, seen), seen)
        if true is not masks:                           # the ground in a rounded corner stays with what stays beside it
            body = reduce(np.logical_or, true)
            corner = whole & ~body
            owner = _share_out([r["mask"] for r in rest], (h, w), corner)
            for r, m in (*zip(inside, true), *((r, r["mask"] & ~body | corner & (owner == k)) for k, r in enumerate(rest))):
                r["mask"] = m
                if r.get("box") is not None:
                    r["box"] = list(layer_own.mask_box(m) or r["box"])
            masks, whole = true, body
        on_ground = lambda at: layer_stops.surface(at if isinstance(at, np.ndarray) else _within(at or (0, 0, w, h), (h, w)), left)  # noqa: E731
        told_shades = {t: [(at, on_ground(at) if n == layer_stops.GROUND and n not in {r["name"] for r in left} else root.get(n, n)) for at, n in of]
                       for t, of in (shades or {}).get(number, {}).items()}
        stands = {root.get(r["name"], r["name"]) for r in left}
        for n in {n for of in told_shades.values() for _, n in of} - stands:
            raise ValueError(f"shade: {n!r} does not stand in the picture of round {number}. There stand {', '.join(sorted(stands))}")
        for at, n in (one for of in told_shades.values() for one in of):
            if at is not None and (mask := disputed & (at if isinstance(at, np.ndarray) else _within(at, (h, w)))).any():
                settle_shade(n, mask)
        threw = [r for r in lying if root.get(r.get("of"), r.get("of")) in names]
        near = np.ones((h, w), bool)
        if surface and rest:                            # the ground runs on under its cover as far as a cover moves
            near = layer_paint.grown(np.any([r["mask"] for r in rest], axis=0), FREE * w / max(h, w))
        if told:
            told(f"round {number} of {len(todo['rounds'])}: {', '.join(names)}")
        groups = [np.any([r["mask"] for r in inside if root.get(r["name"], r["name"]) == n], axis=0) for n in names]
        falls, mirrors = ([np.any([np.asarray(r["mask"]) > 0.5 for r in threw if r["role"] == kind and root.get(r.get("of"), r.get("of")) == n] or [whole & False], axis=0)
                           for n in names] for kind in LYING)
        falls, mirrors = ([m & ~disputed for m in kind] for kind in (falls, mirrors))       # whose it is, is asked first
        reflective_masks = [r["mask"] for r in rest if layer_discover.is_reflective_surface(r)]
        reflective_surface = reduce(np.logical_or, reflective_masks) if reflective_masks else None
        things = _told(names, groups, rest, tree, [0, 0, w, h], (picks or {}).get(number), falls, mirrors, reflective=reflective_surface is not None)
        on, garment = _on_carrier(left, tree), {r["name"]: r.get("beneath") or parts.get(r["name"], {}).get("beneath") for r in inside}
        for t in things:
            t["alone"] = t["id"] in on
            if number in todo.get("drafts", ()):
                t["drafted"] = todo["drafts"][number].get(t["id"])
            if garment.get(t["id"]):                    # the finder saw what goes on beneath it
                t["behind"] = f"the {garment[t['id']]}" + (f", {t['behind']}" if t["behind"] else "")
        later = {root.get(r["name"], r["name"]) for r in rest}
        protected_shades = [np.asarray(r["mask"]) > .5 for r in lying if r.get("of") in later]
        protected_shades.append(disputed)
        known_shades = {name: fall | mirror for name, fall, mirror in zip(names, falls, mirrors) if fall.any() or mirror.any()}
        if surface:
            things = [{**t, "behind": _beneath(rest, parts) or t["behind"]} for t in things]
        for t in things:                                # a cover that shares the round with what it hides leaves before it
            if on := [b for a, b in todo["slivers"] if a == t["id"] and b in names]:
                t["over"] = on
                t["behind"] = ", ".join(list(dict.fromkeys([*(f"the {layer_paint.word_of(b, parts)}" for b in on), *(t["behind"] or "").split(", ")]))[:3]).strip(", ")
        things = [{**t, "left": partial(_stays, t["mask"], rest, now, parts, photo, like=layer_paint.word_of(t["id"], parts),
                                         places=bool((settings or {}).get("places")), beside=[(root.get(r["name"], r["name"]), r) for r in inside])} for t in things]
        gone_hands = {n: m for n, m in hands.items() if not any(r["name"] == n for r in rest)}
        for t in things:
            if t["gripped"] and (on_it := [m for m in gone_hands.values() if layer_hands.touches(m, t["mask"], src[..., :3])]):
                t["hands"] = (np.any(on_it, axis=0), src[..., :3])
        # What lies behind a thing takes its shade and throws none on what lies before it.
        wearer = _wearers(left, names, root)
        others = [r["mask"] for r in rest if r.get("role") != "scene" and not any(_over(tree, n, r["name"]) for n in names)]
        top, people = _tops(left), {r["name"] for r in rest if _person(r, parts)}
        figures = [r["mask"] for r in rest if top[r["name"]] in people and r["name"] not in wearer]
        if search and not surface and (expect := getattr(look, "expect", None)):
            expect(_staying_words(rest, tree))
        spilled = []
        if saves and stack:
            for s in stack:
                for key in ("rgba", "began"):
                    if isinstance(s.get(key), np.ndarray):
                        spilled.append((s, key, saves._pack(s[key])))
                        s[key] = None
        try:
            after, rec = layer_paint.hidden(now, things, others, runner=runner, seed=seed + 10 * number, look=look, recipe=recipe,
                                            rim=layer_matte.loose(now, masks, seen, [r["mask"] for r in rest if r.get("role") != "scene"]) if any(seen) else None,
                                            kept=saves.choice(number) if saves else None, stay=[r["mask"] for r in rest if r.get("role") != "scene" and r["name"] not in wearer],
                                            picks=(picks or {}).get(number), pixel_art=is_pixel,
                                            hold=reduce(np.logical_or, [r["mask"] for r in rest if r.get("role") != "scene"], np.zeros((h, w), bool)),
                                            ask=review_rounds, again=(again or {}).get(number), figures=figures, invented=None if surface else partial(invented_in, whole, rest),
                                            detect_reflections=reflective_surface if reflective_surface is not None else False,
                                            shades=told_shades, signs=(signs or {}).get(number),
                                            keep_shade=reduce(np.logical_or, protected_shades) if protected_shades else None,
                                            paired_bases=True, draft_rims=cut is not None, edit_model=edit_model, group_cut=cut,
                                            group_stays=[(r["name"], r["mask"]) for r in rest if not _is_scene(r, parts)],
                                            group_keep={r["name"] for r in rest if _person(r, parts) or
                                                        (r.get("source") or parts.get(r["name"], {}).get("found")) == "caller"},
                                            kept_answer=said, gone_answer=reduce(np.logical_or, called.values(), np.zeros_like(whole)))
        finally:
            for s, key, ref in spilled:
                s[key] = saves._unpack(ref)
            spilled.clear()
        tree.setdefault("stands", {})[str(number)] = {n: {k: v for k, v in of.items() if k != "sheet"} for n, of in rec["stands"].items()}
        for p in (settings or {}).get("picks") or ():   # a pick of a run that showed no sheet before gets the sign of what it was taken from
            if p["round"] == number and p.get("sheet") is None and str(p["take"]).startswith(("whole", "tight")) and (sign := rec["stands"].get(p["thing"], {}).get("sheet")):
                p["sheet"] = sign
        if rec["waiting"]:
            tree["next_round"], tree["waiting"] = number, {"round": number, "things": rec["waiting"], "later": rec["later"]}
            if offer:
                asked_ = [disputed & _within(q["at"], (h, w)) for q in tree.get("cast_questions") or ()]
                rec.update(last=last, rows=left, root=root, casts=[m for m in asked_ if m.any()])
                offer(number, rec, now, tree)
            save(last)                                  # with the settings of this run, its words among them
            import lease_ram

            lease_ram.trim_host_ram()
            break
        for n, mask in rec.get("told_shade") or ():
            settle_shade(n, mask)
            if n in names:
                known_shades[n] = known_shades.get(n, mask) | mask
        behind = [r for r in rest if not _is_scene(r, parts) and not _person(r, parts) and any(_over(tree, n, r["name"]) for n in names)]
        mended = []
        if behind and runner and search and not surface:
            after, mended = layer_torn.behind(after, whole, [{**r, "word": r.get("word") or layer_paint.word_of(r["name"], parts)} for r in behind], rec, runner, search,
                                              over=", ".join(names[:3]), seed=seed + 10 * number, kept=saves.choice(number) if saves else None, pixel_art=is_pixel,
                                              told=(picks or {}).get(number), others=[(r["name"], r["mask"]) for r in rest if not _is_scene(r, parts) and not _person(r, parts)], number=number)
        for owner, notice in rec.get("group_notices", ()):
            fault(owner, [notice])
        retained = reduce(np.logical_or, (m for _, m, leaves in rec["whole_losses"] if not leaves), np.zeros_like(whole))
        if retained.any():
            # Another drawing in this round may have redrawn the same person.
            # Keep the source outline across the whole round, for every receiver.
            after = np.where(retained[..., None], now, after)
            for key in ("made", "with_it", "went", "mirrored"):
                rec[key][retained] = 0
            inside = [dict(r, mask=r["mask"] & ~retained) for r in inside]
            seen = [None if matte is None else (matte[0], np.where(retained[matte[0]], 0, matte[1])) for matte in seen]
        witness = (rec["backing"], rec["backed"], rec["rim"]) if "backed" in rec and rec["backed"].any() else None
        step = lift(now, after, inside, rest, source=src, hole=rec["made"] > 0, accepted=rec["with_it"], went=rec["went"], mirrored=rec["mirrored"],
                    near=near, surface=surface, tree=tree, cut=cut, covers=seen, search=search, depth=depth,
                    made=made, ways=ways, slivers=slivers, root=root, stack=stack, used_names=parts, pixel_art=is_pixel,
                    known_shades=known_shades, shadow_doubt=rec.get("shadow_doubt"), disputed_shade=disputed,
                    rim_allowed=(src[..., 3] == 255) if src.shape[2] == 4 else None, said=said,
                    apart=apart, called=called, witness=witness, full_drawing=rec.get("group_join", False),
                    whole_losses=rec["whole_losses"], group_plate=after if rec.get("group_join") else None)
        own = {n: m for n, m in step["own"].items() if n not in called}
        owned = reduce(np.logical_or, own.values(), np.zeros_like(whole))
        losses = [(name, mask, leaves) for name, mask, leaves in rec["whole_losses"]
                  if leaves or 2 * np.count_nonzero(mask & owned) < mask.sum()]
        if own or step["noted"] or losses:
            whose(own, step["noted"], names, losses)
        for name in step["own"].keys() & called.keys():
            parts[name] = {"name": name, "parent": None, "role": "object", "over": [], "say": name.replace("_", " ")}
            tree["parts"].append(parts[name])
        for s in step["lifted"]:
            if s["name"] in step["own"]:
                apart = apart | (s["rgba"][..., 3] == 255)
        called = {n: m for n, m in called.items() if n not in step["own"]}
        after, hole = step["after"], step["hole"]
        if rec["hands"] and step["rest"]:
            layer_hands.handed_on(step["rest"], rec["hands"], hole)
        if mended and step["rest"]:
            layer_torn.handed_on(step["rest"], mended, hole)
        for thing, hand, _ in rec["hands"]:             # the named hand it was: from now on only what the resting picture shows
            for n in (n for n, m in gone_hands.items() if n != thing and n in parts and (m & hand).sum() * 2 > m.sum()):
                parts[n].update(parent=thing, rests=True)
        held = [t["id"] for t in things if t["gripped"]]
        if held and whole_held and runner and search and not surface and hasattr(look, "hands"):
            holds, limbs = layer_hands.seen_hands(look.hands([src[..., :3]])[0], (h, w))      # as the picture has them, also when the person left first
            told_ = layer_held.complete(src[..., :3], step["lifted"], [*holds, *hands.values()], limbs, rec, runner,
                                        getattr(look, "find", None) or (lambda pictures, words: [search(p, words) for p in pictures]), seed=seed + 10 * number, number=number, words={r["name"]: r.get("word") or layer_paint.word_of(r["name"], parts) for r in inside},
                                        cut=cut, kept=saves.choice(number) if saves else None, pixel_art=is_pixel, picks=(picks or {}).get(number),
                                        first_way=len(ways), stood={t["id"]: t["mask"] for t in things if t["gripped"]}, edit_model=edit_model)
            for name, row_fault in told_.items():
                fault(name, [row_fault])
        for name, row_fault in step["faults"]:
            fault(name, [row_fault])
        bounds.update(step["bounds"])
        stack.extend(step["lifted"])
        for sh in step["shades"]:
            part = sh.pop("part")
            stack.append(sh)
            if sh["name"] not in parts:
                parts[sh["name"]] = part
                tree["parts"].append(part)
        index = len(ways)
        ways += rec["ways"]
        painted = np.zeros((h, w), np.int32)            # what an earlier round painted stays paint, whoever holds it now
        for r in (*rest, *inside):
            prior_m = made.get(r["name"])
            if prior_m is not None:
                take_p = r["mask"] & (prior_m > 0)
                if take_p.any():
                    painted[take_p] = prior_m[take_p]
        for r in inside:
            made.pop(r["name"], None)
        hm = hole & (rec["made"] > 0)
        if hm.any():
            painted[hm] = rec["made"][hm].astype(np.int32) + index
        facts.append({"round": number, "lifted": names, "edits": rec["edits"], "tries": rec["tries"], "open": rec["open"], "unseen": rec["unseen"]})
        if rest:
            before_names = {r["name"] for r in rest}
            rest = step["rest"]
            open_ways = rec.get("open_ways")
            for r in rest:
                has_new = bool(r["made"].any())
                if has_new or r["name"] in made:
                    rm = r["mask"]
                    b = r.get("box")
                    mb = [int(v) for v in b] if b is not None and len(b) == 4 else layer_own.mask_box(rm)
                    rwin = (slice(mb[1], mb[3]), slice(mb[0], mb[2])) if mb is not None else None
                    if rwin is not None:
                        sub_p = np.where(rm[rwin], painted[rwin], 0)
                        max_p = int(sub_p.max(initial=0))
                        if max_p:
                            made[r["name"]] = _on_canvas(sub_p.astype(np.uint16 if max_p > 255 else np.uint8), rwin, (h, w))
                        elif r["name"] in made:
                            made[r["name"]] = np.zeros((h, w), np.uint8)
                    elif r["name"] in made:
                        made[r["name"]] = np.zeros((h, w), np.uint8)
                if r["name"] not in before_names:
                    root[r["name"]] = r["name"]
                    parts[r["name"]] = {"name": r["name"], "parent": None, "role": r.get("role") or "object", "say": f"came into view behind {', '.join(names[:3])}",
                                        "depth": r["depth"], "over": []}
                    tree["parts"].append(parts[r["name"]])
                    if not _late(todo, r["name"], number, budget):
                        fault(r["name"], [{"check": "budget", "at": [int(v) for v in r["box"]], "tried": 0,
                                           "say": "came into view when no round was left, so nothing is painted beneath it"}])
                if open_ways is not None and len(open_ways) == len(rec["open"]):
                    hits = [dict(o) for o, wid in zip(rec["open"], open_ways)
                            if _meets(o["at"], r["made"] & (rec["made"] == wid) if wid else r["made"])]
                else:
                    hits = [dict(o) for o in rec["open"] if _meets(o["at"], r["made"])]
                fault(r["name"], hits)
                r.pop("made", None)
        elif rec["open"] and stack:
            fault(stack[-1]["name"], rec["open"])
        del painted
        left, now = rest, after
        if step["unowned"].any():
            left, new_paint = layer_leftovers.scene_paint(left, tree, step["unowned"])
        else:
            new_paint = 0
        if came and left and hole.any():
            paint = reduce(np.logical_or, [m > 0 for m in made.values()], np.zeros((h, w), bool))
            if new := came(now, hole, left, tree, paint, number):
                facts[-1]["new"] = new
        question = disputed & layer_paint.grown(whole, layer_paint.HANG) & ~whole
        cast_questions = tree.setdefault("cast_questions", []) if question.any() else []
        box = layer_own.mask_box(question) if question.any() else None
        new_cast = box is not None and not any(q["at"] == list(box) for q in cast_questions)
        if new_cast:
            cast_questions.append({"at": list(box), "round": number, "say": "Which thing casts this shade? It stays in the ground until its caster is clear. "
                                   "Say it with any drawing of the next round: \"shade\": [{\"at\": this box, \"of\": NAME}] in `picks`"})
        if saves and (new_paint or new_cast or review_rounds or number in stop_after):
            if review is not None:
                review(now, left, tree, number)
            # What nobody owns is asked beside the drawings of the next round, as the answer to both goes to the same saved round.
            if number in stop_after or review_rounds and not runner:
                tree["next_round"] = number + 1 if number < len(todo["rounds"]) else None
                save(number)
                break
        save(number, complete=True)
    for name, mask in called.items():
        fault(max(left, key=lambda r: np.count_nonzero(r["mask"] & mask))["name"] if left else stack[-1]["name"],
              [{"check": "whose", "at": [int(v) for v in layer_own.mask_box(mask)], "tried": 0,
                "say": f"{name} left the picture with no thing, so it stays in this layer. Name it in `elements` to lift it"}])
    # Scenery nobody named never becomes its own layer: fold any unplaced scene_paint rows back into their parent surface.
    by_left = {r["name"]: r for r in left}
    fallback_scene = next(
        (q["name"] for q in left if q.get("role") == "scene" and not (q.get("rest_of") or parts.get(q["name"], {}).get("rest_of"))),
        None,
    )
    folded = {}
    for r in left:
        base = r.get("rest_of") or parts.get(r["name"], {}).get("rest_of")
        target = base if base in by_left else fallback_scene
        if r.get("role") == "scene" and base and target and target != r["name"]:
            parent_r = by_left[target]
            parent_r["mask"] = parent_r["mask"] | r["mask"]
            if r["name"] in made:
                m_r = made.pop(r["name"])
                made[target] = np.maximum(made[target], m_r) if target in made else m_r
            if parts.get(r["name"], {}).get("open"):
                fault(target, parts[r["name"]]["open"])
            folded[r["name"]] = target
    if folded:
        left = [r for r in left if r["name"] not in folded]
        given = [n for n in given if n not in folded]
        tree["parts"] = [p for p in tree["parts"] if p["name"] not in folded]
        for p in tree["parts"]:
            if p.get("on") in folded:
                p["on"] = folded[p["on"]]
        if tree.get("orders"):
            tree["orders"] = [
                o for o in tree["orders"]
                if o.get("front") not in folded and o.get("behind") not in folded
            ]
        parts = {p["name"]: p for p in tree["parts"]}
    for r in lying:                                     # no given row goes without a word
        owner_of = root.get(r.get("of"), r.get("of"))
        if r.get("told") and _is_scene(parts.get(owner_of, {}), parts):    # the caller said it is the ground's own
            continue
        if not any(s["row"].get("role") == r["role"] and s["row"].get("of") in (r.get("of"), owner_of) for s in stack):
            mask = np.asarray(r["mask"]) > 0.5
            ground = max(left, key=lambda q: np.count_nonzero(q["mask"] & mask), default=None)
            target = ground["name"] if ground is not None else (stack[-1]["name"] if stack else None)
            why = f"{r['of']} did not leave with it" if r.get("of") else "`of` does not say whose it is"
            fault(target, [{"check": "shade", "at": _box_of(lying, r["name"]), "tried": 0, "say": f"the {r['role']} {r['name']} stays in this layer: {why}"}])
    collapsed = budget == 1 and (len(left) > 1 or any(not _is_scene(r, parts) for r in left))
    if collapsed:
        import layer_tree

        left_names = {r["name"] for r in left}
        name = "background" if "background" in left_names else _free("background", parts)
        row = parts.get(name) or {"name": name, "role": "scene", "parent": None, "say": "the ground behind the first round"}
        if name not in parts:
            tree["parts"].append(row)
            parts[name] = row
        for part in tree["parts"]:
            if part["name"] != name and part.get("on") in left_names:
                part["on"] = name
        if dropped := sorted(left_names - {name}):
            tree, _, _ = layer_tree.apply(tree, [], [{"drop": dropped}])
            parts = layer_tree.row_map(tree)
        used = np.maximum.reduce([made[n] for n in left_names if n in made]) if left_names & made.keys() else None
        stack.append(dict(name=name, rgba=now, row=row, made=used, blend="normal", of=None))
        given = [n for n in given if n not in left_names] + [name]
        left = []
    # What is left covers the canvas between them and lies side by side.
    owner = _share_out([r["mask"] for r in left], (h, w)) if left else None
    for (k, r), win in reversed(list(zip(enumerate(left), _windows(owner, len(left), round(max(h, w) * BLEED)) if left else ()))):
        if win is None:
            continue
        rgba = _on_canvas(np.dstack([now[win], np.where(owner[win] == k, 255, 0).astype(np.uint8)]), win, (h, w))
        y, x = win
        bounds[r["name"]] = (x.start, y.start, x.stop, y.stop)
        stack.append(dict(name=r["name"], rgba=rgba, row=_thin_row(r), made=made.pop(r["name"], None), blend="normal", of=None))
    if not left and not collapsed:
        name = next(n for n in ("background", *(f"background_{k}" for k in range(2, len(parts) + 3))) if n not in parts)
        row = {"name": name, "role": "scene", "parent": None}
        tree["parts"].append(row)
        stack.append(dict(name=name, rgba=now, row=row, made=None, blend="normal", of=None))
    made.clear()
    try:
        return finish_stack(
            src,
            stack,
            tree,
            parts=parts,
            given=given,
            bounds=bounds,
            ways=ways,
            facts=facts,
            shadows=shadows,
            fault=fault,
            pixel_art=is_pixel,
        )
    finally:
        import lease_ram

        lease_ram.trim_host_ram()


def finish_stack(
    src,
    stack,
    tree,
    *,
    parts=None,
    given=(),
    bounds=None,
    ways=(),
    facts=None,
    shadows=None,
    fault=None,
    profile="scene",
    space="srgb",
    background="transparent",
    depth=None,
    source_meta=None,
    provenance=None,
    prior_set=None,
    return_rest=False,
    pixel_art=False,
    cover_paint=(),
):
    """Build the finished LayerSet from front-to-back `stack`, settle edges and resting patches, check the
    worn-item guard over the whole set (including `prior_set` layers when chaining), and return `(layers, tree)`
    (or `(layers, tree, rest)` when `return_rest=True`). `pixel_art`: the measure of the cells; then the layers go to whole cells,
    and those of `prior_set` stay as they are."""
    import copy
    import numpy as np
    import layer_cleanup
    import layer_held
    import layer_order
    import layerset
    import pixel_layers

    h, w = src.shape[:2]
    parts = {p["name"]: p for p in tree.get("parts") or ()} if parts is None else parts
    bounds = bounds or {}
    layers = layerset.LayerSet(
        w,
        h,
        profile=profile,
        space=space,
        background=background,
        depth=depth,
        source={"kind": "layerise", "step": "rounds"} if source_meta is None else source_meta,
        provenance=list(provenance) if provenance else None,
    )
    prior_bg = None
    earlier_layers = []
    if prior_set is not None:
        prior_ordered = prior_set.ordered()
        prior_bg = next((la for la in prior_ordered if la.role == "background"), prior_ordered[0] if prior_ordered else None)
        earlier_layers = [la for la in prior_ordered if la is not prior_bg]
        for lid in (prior_set.source or {}).get("reserved_ids") or ():
            if lid:
                layers.reserve_id(str(lid))
        if prior_bg is not None and prior_bg.id:
            layers.reserve_id(prior_bg.id)
        for la in earlier_layers:
            if la.id:
                layers.reserve_id(la.id)
        for p in (prior_set.tree or {}).get("parts") or ():
            if isinstance(p, dict) and p.get("id"):
                layers.reserve_id(str(p["id"]))

    rims, began, laid = {}, {}, []
    z = 0
    while stack:
        s = stack.pop()
        paint, table = s.get("made"), s.get("ways")
        if paint is not None and paint.any() and table is None and ways:
            b = bounds.get(s["name"])
            pwin = (slice(b[1], b[3]), slice(b[0], b[2])) if b is not None else (slice(0, h), slice(0, w))
            sub = paint[pwin]
            used = [int(v) for v in np.unique(sub) if v]
            if not used:
                pwin = (slice(0, h), slice(0, w))
                sub = paint
                used = [int(v) for v in np.unique(sub) if v]
            if used:
                table = [ways[v - 1] for v in used]
                dtype = np.uint8 if len(used) <= 255 else np.uint16
                remap = np.zeros(max(used) + 1, dtype)
                remap[used] = np.arange(1, len(used) + 1, dtype=dtype)
                paint = _on_canvas(remap[sub], pwin, (h, w))
            else:
                paint = None
        elif paint is None or not paint.any():
            paint = None
        row = s.get("row") or {}
        if s.get("matte_rim") is not None:
            part = parts.get(s["name"], {})
            owner = part.get("parent") if part.get("rests") else s["name"]
            owner = owner or s["name"]
            rims[owner] = rims[owner] | s["matte_rim"] if owner in rims else s["matte_rim"]
            if s.get("began") is not None:
                began[owner] = np.where(began[owner][..., 3:] > 0, began[owner], s["began"]) if owner in began else s["began"]
        laid.append(s["name"])
        role = s.get("role") or (
            "shadow" if s.get("of") and s.get("blend") == "multiply"
            else "effect" if s.get("of")
            else "background" if _is_scene(row, parts) and z == 0
            else "element"
        )
        rest_only = bool(s.get("rest_only"))
        if s.get("layer_source") is not None:
            layer_source = dict(s["layer_source"])
        else:
            layer_source = {"step": "rounds", "score": round(float(row.get("score") or 0), 4)}
            if rest_only:
                layer_source.update(rest_only=True, note=REST_SHADOW_NOTE)
        extra = dict(s["extra"]) if s.get("extra") else ({"rest_only": True} if rest_only else None)
        if not rest_only and parts.get(s["name"], {}).get("rests"):                 # a named hand that a drawn one took the place of
            extra = {**(extra or {}), "rest_only": True, "seen_of": parts[s["name"]]["parent"]}
        explicit_id = None
        if prior_set is not None and role == "background" and prior_bg is not None and prior_bg.id:
            explicit_id = prior_bg.id
        layers.add(
            s["name"], s["rgba"], id=explicit_id, z=float(z), role=role, blend=s.get("blend", "normal"),
            made=paint, completed=s.get("completed"), ways=table, source=layer_source, extra=extra,
        )
        z += 1
    # Enforce authoritative caller orders (`by='caller'`) on the finished stack without breaking rest or shadows.
    caller_orders = [o for o in layer_order.effective_orders(tree, names=layers.names()) if o.get("by") == "caller"]
    if caller_orders:
        ordered_all = layers.ordered()
        normal_layers = [la for la in ordered_all if la.role != "shadow"]
        shadow_layers_cur = [la for la in ordered_all if la.role == "shadow"]
        reordered_norm = layer_order.stack_order(
            normal_layers, {"parts": tree.get("parts") or [], "orders": caller_orders}, group_things=False
        )
        # Re-insert each shadow immediately below its caster.
        sh_caster = {p["name"]: p.get("of") for p in tree.get("parts") or () if isinstance(p, dict) and p.get("role") == "shadow"}
        final_stack = list(reordered_norm)
        for sla in shadow_layers_cur:
            caster = sh_caster.get(sla.name)
            idx_c = next((i for i, x in enumerate(final_stack) if x.name == caster), 0)
            final_stack.insert(idx_c, sla)
        for zi, la in enumerate(final_stack):
            la.z = float(zi)
        layers.renumber()
    if fault is not None and src.shape[2] == 4 and (src[..., 3] < 255).any():
        for name, place in _source_opacity(layers, src[..., 3]):
            fault(name, [{"check": "opacity", "at": place, "tried": 0, "say": "the picture is too see-through here for a layer beneath, so it has a hole when the thing in front moves"}])
    protected = reduce(np.logical_or, rims.values()) if rims else None
    draft_base = any(str(way.get("drawing", "")).endswith("_draft_base") for way in ways)
    full_drawing = any(way.get("group_join") for way in ways)
    layer_cleanup.restore_exact(layers, src, 0 if draft_base else 1,
                                where=None if protected is None else ~protected, bounds=bounds)
    if rims:
        layers.tree = tree
        now_laid = [la.name for la in layers.ordered()]
        before = {n: (was, set(laid[:laid.index(n)]) ^ set(now_laid[:now_laid.index(n)])) for n, was in began.items()}
        tree["matte_rims"] = layer_cleanup.settle_matte_rims(layers, src, rims, ground_limit=0, before=before)   # the ground stays the accepted picture
    if prior_set is not None:
        layer_cleanup.underlap_paint(layers, src, where=~protected if full_drawing and protected is not None else None)
        if pixel_art:                                   # `src` is what these layers make together, without the earlier ones
            layers.tree = tree
            pixel_layers.settle(layers, src, pixel_art=pixel_art)
            tree = layers.tree
        if cover_paint:
            layers.tree = tree
            layer_held.apply_cover_paint(layers, src, cover_paint)
            tree = layers.tree
    new_names = set(layers.names())
    if prior_set is not None:
        # Place earlier layers from `prior_set` directly above the settled sub-stack, byte-for-byte untouched.
        z_top = max((la.z for la in layers.layers), default=-1.0) + 1.0
        for la in earlier_layers:
            la_copy = copy.deepcopy(la)
            la_copy.z = float(z_top)
            layers.layers.append(la_copy)
            z_top += 1.0
        layers.renumber()
        new_ids = {la.name: la.id for la in layers.layers if la.name in new_names}
        new_bg = next((la for la in layers.layers if la.name in new_names and la.role == "background"), None)
        new_bg_name = new_bg.name if new_bg is not None else None

        def _is_prior_bg_part(part):
            if not isinstance(part, dict) or prior_bg is None:
                return False
            if prior_bg.id and part.get("id") == prior_bg.id:
                return True
            if part.get("name") == prior_bg.name and (not prior_bg.id or not part.get("id")):
                return True
            return False

        prior_parts = [p for p in (prior_set.tree or {}).get("parts") or () if isinstance(p, dict)]
        prior_bg_part = next((p for p in prior_parts if _is_prior_bg_part(p)), None)
        sub_bg_part = next(
            (p for p in tree.get("parts") or () if isinstance(p, dict) and (p.get("name") == new_bg_name or p.get("role") == "scene")),
            None,
        )
        combined_parts = []
        if prior_bg_part is not None:
            p_copy = copy.deepcopy(prior_bg_part)
            if new_bg_name:
                p_copy["name"] = new_bg_name
                if new_bg_name in new_ids:
                    p_copy["id"] = new_ids[new_bg_name]
            if sub_bg_part and sub_bg_part.get("open"):
                p_copy["open"] = [*list(p_copy.get("open") or ()), *copy.deepcopy(sub_bg_part["open"])]
            combined_parts.append(p_copy)
        elif sub_bg_part is not None:
            p_copy = copy.deepcopy(sub_bg_part)
            if p_copy.get("name") in new_ids:
                p_copy["id"] = new_ids[p_copy["name"]]
            combined_parts.append(p_copy)
        for p in tree.get("parts") or ():
            if isinstance(p, dict) and p is not sub_bg_part:
                p_copy = copy.deepcopy(p)
                if p_copy.get("name") in new_ids:
                    p_copy["id"] = new_ids[p_copy["name"]]
                combined_parts.append(p_copy)
        prior_non_bg_parts = [copy.deepcopy(p) for p in prior_parts if p is not prior_bg_part]
        combined_parts.extend(prior_non_bg_parts)
        covered_names = {p.get("name") for p in combined_parts}
        for la in earlier_layers:
            if la.name not in covered_names:
                fy, fx = np.nonzero(la.alpha > 0)
                lbox = [int(fx.min()), int(fy.min()), int(fx.max()) + 1, int(fy.max()) + 1] if len(fy) else [0, 0, w, h]
                combined_parts.append({
                    "name": la.name,
                    **({"id": la.id} if la.id else {}),
                    "role": "shadow" if la.role == "shadow" else "object",
                    "parent": None,
                    "box": lbox,
                    **({"rest_only": True} if la.extra and la.extra.get("rest_only") else {}),
                })
        tree["parts"] = combined_parts
        tree["orders"] = list((prior_set.tree or {}).get("orders") or ()) + list(tree.get("orders") or ())
        merged_rims = [*((prior_set.tree or {}).get("matte_rims") or ()), *(tree.get("matte_rims") or ())]
        if merged_rims:
            tree["matte_rims"] = copy.deepcopy(merged_rims)
        _only_hidden(layers, bounds=bounds, names=new_names)
    else:
        _only_hidden(layers, bounds=bounds)                 # after the rims: what lies under their resting patch is hidden too
    tree["parts"] = [p for p in tree["parts"] if p["name"] in layers.names() or any(_carrier(q) == p["name"] or q.get("parent") == p["name"] or q.get("stratum_of") == p["name"] for q in tree["parts"])
                     or p["name"] in given]
    if facts is not None:
        tree["rounds"] = facts
    layers.tree = tree
    _named(layers, tree)
    if prior_set is None:
        layer_cleanup.underlap_paint(layers, src, where=~protected if full_drawing and protected is not None else None)
        if pixel_art:
            pixel_layers.settle(layers, src, pixel_art=pixel_art)
        if cover_paint:
            layer_held.apply_cover_paint(layers, src, cover_paint)
    if shadows:
        layers, tree = attach_shadows(layers, tree, shadows, in_place=True)
    layer_signs.guard().compare(layers)
    if return_rest:
        return layers, tree, layer_cleanup.rest_error(layers, src)
    return layers, tree


def attach_shadows(layers, tree, shadow_sets, *, in_place=False):
    """Attach finished `layershadow` results beside the resting Multiply shadows of named things.

    Both layers stay in the set: the resting `rest_only` layer keeps the resting picture exact, while the
    attached `moved_only` layer stays hidden at rest (named `(when moved)` in exports) and shows only when
    its caster moves. Re-attaching for the same thing replaces only its earlier `moved_only` layer.

    `shadow_sets`: {thing_name: LayerSet | path to layerset.json or its folder}.
    Returns `(layers, tree)`.
    """
    import copy
    from pathlib import Path
    import layerset

    if not shadow_sets:
        return (layers, tree) if in_place else (layers.copy(), copy.deepcopy(tree))
    out = layers if in_place else layers.copy()
    tree = copy.deepcopy(tree) if tree is not None else (copy.deepcopy(out.tree) if out.tree is not None else {"schema": "artpipe.parttree/1", "width": out.width, "height": out.height, "parts": []})
    parts = tree.setdefault("parts", [])
    names = out.names()
    part_names = {p["name"] for p in parts if isinstance(p, dict) and p.get("name")}
    attachments = []
    for thing, given in shadow_sets.items():
        if thing not in names and thing not in part_names:
            raise ValueError(f"There is no thing {thing!r} in the layer set to attach a shadow to.")
        if thing in names and out.get(thing).role == "shadow":
            raise ValueError(f"{thing!r} is a shadow. Name the thing casting it.")
        from_ref = None
        if isinstance(given, layerset.LayerSet):
            shadow_ls = given
        else:
            p = Path(given)
            if p.is_dir():
                p = p / "layerset.json"
            from_ref = str(p)
            shadow_ls = layerset.load(p)
        candidates = [la for la in shadow_ls.layers if la.role == "shadow"]
        if len(candidates) > 1:
            raise ValueError(f"layershadow result for {thing!r} has two or more shadow layers. Supply a result for one caster.")
        if not candidates or not candidates[0].visible or candidates[0].opacity <= 0:
            raise ValueError(f"layershadow result for {thing!r} has no separated shadow layer.")
        sh_layer = candidates[0]
        if shadow_ls.rest_shadow(sh_layer) or sh_layer.blend != "normal":
            raise ValueError(f"layershadow result for {thing!r} gives a resting shadow. Supply a movable shadow made with joined_edit and plain_plate.")
        sh_tree_row = next((p for p in (shadow_ls.tree or {}).get("parts", ()) if p.get("name") == sh_layer.name), {})
        caster = sh_tree_row.get("of")
        if caster != thing and caster in names | part_names:
            raise ValueError(f"This layershadow result is for {caster!r}. Supply one for {thing!r}.")
        if (shadow_ls.width, shadow_ls.height) == (out.width, out.height):
            sh_rgba = sh_layer.rgba.copy()
        elif shadow_ls.tree and isinstance(shadow_ls.tree.get("picture"), list) and len(shadow_ls.tree["picture"]) == 4:
            x0, y0, x1, y1 = (int(v) for v in shadow_ls.tree["picture"])
            if (x1 - x0, y1 - y0) != (out.width, out.height):
                raise ValueError(f"layershadow result for {thing!r} is {shadow_ls.width}x{shadow_ls.height}, expected {out.width}x{out.height}")
            if not (0 <= x0 < x1 <= shadow_ls.width and 0 <= y0 < y1 <= shadow_ls.height):
                raise ValueError(f"layershadow result for {thing!r} places the picture outside its canvas.")
            sh_rgba = sh_layer.rgba[y0:y1, x0:x1].copy()
        else:
            raise ValueError(f"layershadow result for {thing!r} is {shadow_ls.width}x{shadow_ls.height}, expected {out.width}x{out.height}")

        if not sh_rgba[..., 3].any():
            raise ValueError(f"layershadow result for {thing!r} has no separated shadow layer in the picture.")
        existing_of = [p["name"] for p in parts if p.get("role") == "shadow" and p.get("of") == thing and p["name"] in names]
        moved_names = [n for n in existing_of if out.moved_shadow(out.get(n))]
        resting_names = [n for n in existing_of if n not in moved_names]      # also one of an older set, which has no mark yet
        if not resting_names and not moved_names:
            fallback = f"{thing}_shadow"
            recorded = next((p.get("of") for p in parts if p.get("name") == fallback), None)
            if fallback in names and out.get(fallback).role == "shadow" and recorded in (None, thing):
                if out.moved_shadow(out.get(fallback)):
                    moved_names = [fallback]
                else:
                    resting_names = [fallback]
        if len(resting_names) > 1 or len(moved_names) > 1:
            both = resting_names + moved_names
            raise ValueError(f"{thing!r} already has several shadows ({', '.join(both)}). Attaching needs at most one resting and one movable shadow.")
        attachments.append((thing, from_ref, sh_layer, sh_tree_row, sh_rgba, resting_names, moved_names))

    for thing, from_ref, sh_layer, sh_tree_row, sh_rgba, resting_names, moved_names in attachments:
        rest_part = next((p for p in parts if resting_names and p.get("name") == resting_names[0]), {})
        if resting_names:
            rest_layer = out.get(resting_names[0])
            # Legacy sets can have a conventional shadow layer name but no caster row.
            if not rest_part:
                rest_part = {"name": rest_layer.name, "id": rest_layer.id, "parent": None}
                parts.append(rest_part)
            rest_layer.extra["rest_only"] = True
            rest_part.update(role="shadow", of=thing, rest_only=True, shadow_move="rest_only")
        on_surface = rest_part.get("on")
        if moved_names:
            target_name = moved_names[0]
            old_moved = out.get(target_name)
            target_z = old_moved.z
            target_id = old_moved.id
            old_part = next((p for p in parts if p.get("name") == target_name), {})
            on_surface = on_surface or old_part.get("on")
            drop_set = set(moved_names)
            out.layers = [la for la in out.layers if la.name not in drop_set]
            parts[:] = [p for p in parts if p.get("name") not in drop_set]
        else:
            preferred = f"{thing}_shadow_moved" if resting_names else f"{thing}_shadow"
            target_name = _free(preferred[:63], out.names() | {p.get("name") for p in parts if p.get("name")})
            if resting_names:
                target_z = out.get(resting_names[0]).z + 0.5
            else:
                thing_members = {thing} | {p["name"] for p in parts if p.get("role") != "shadow" and thing in (p.get("parent"), p.get("of"))}
                thing_zs = [la.z for la in out.layers if la.name in thing_members]
                target_z = (min(thing_zs) - 0.5) if thing_zs else 0.5
            target_id = out.next_id()
            if on_surface is None:
                lies = sh_rgba[..., 3] > 8
                under = [la for la in out.ordered() if la.z < target_z and la.role in ("background", "element", "figure", "part") and la.blend == "normal"]
                if under and lies.any():
                    best = max(under, key=lambda la: int(((la.alpha > 8) & lies).sum()))
                    if int(((best.alpha > 8) & lies).sum()) > 0:
                        on_surface = best.name

        src_meta = {**sh_layer.source, "step": "layershadow", "rest_only": False, "moved_only": True, "note": MOVED_SHADOW_NOTE}
        if from_ref is not None:
            src_meta["from"] = from_ref
        extra = {k: v for k, v in sh_layer.extra.items() if k != "rest_only"}
        extra["moved_only"] = True
        out.add(target_name, sh_rgba, id=target_id, z=target_z, role="shadow",
                blend=sh_layer.blend, opacity=sh_layer.opacity, visible=False,
                source=src_meta, extra=extra)
        new_part = {
            "name": target_name, "id": target_id, "role": "shadow", "of": thing,
            "parent": None, "moved_only": True, "shadow_move": "auto",
            "say": f"movable shadow of {thing} (when moved)", "over": [],
        }
        if on_surface is not None:
            new_part["on"] = on_surface
        if rest_part.get("depth") is not None:
            new_part["depth"] = rest_part["depth"]
        if sh_tree_row.get("cut_sides"):
            new_part["cut_sides"] = list(sh_tree_row["cut_sides"])
        parts.append(new_part)
    out.renumber()
    out.tree = tree
    _named(out, tree)
    return out, tree


def _named(layers, tree):
    """Every layer has the ID of its part, a part that came with none or with another's gets the next free one, and none is given twice."""
    import layer_tree

    for rid in [*(tree.get("reserved_ids") or ()), *(p.get("id") for p in tree["parts"])]:
        layers.reserve_id(rid)
    taken = set()
    for p in tree["parts"]:
        if p.get("id") in taken:
            p.pop("id")
        elif p.get("id"):
            taken.add(p["id"])
    rows = layer_tree.row_map(tree)
    for la in layers.layers:
        part = rows.get(la.name, {})
        la.id = part.get("id") or layers.next_id()
        if part:
            part["id"] = la.id
    tree["reserved_ids"] = list(layers.source["reserved_ids"])


def _source_opacity(layers, alpha):
    """Give the layers of a see-through picture its opacity, so that the stack shows it at rest and a moved cutout shows it too.

    Paint under a thing is as see-through as the layer is where it shows: a pane stays a pane behind the vase in front of it.
    A thing over such a layer keeps what the layer does not explain. Where the picture is no more solid than the layer alone,
    both cannot hold; then the picture at rest does, the paint is empty, and (name, box) of it is returned."""
    import numpy as np
    import layer_fill
    import layer_paint

    stack = [la for la in reversed(layers.ordered()) if la.visible]
    lay = [la for la in stack if la.blend == "normal"]
    target = alpha.astype(np.float32) / 255
    through, sight = np.ones(alpha.shape, np.float32), {}
    beneath = np.ones(alpha.shape, np.float32)          # share of light that passes all hidden paint of a pixel
    for la in lay:
        a = la.alpha.astype(np.float32) / 255
        hid, seen = (a > 0) & (through <= 0.002), (a > 0) & (through > 0.5)
        if hid.any() and seen.any():
            field = np.repeat(alpha[..., None], 3, axis=2)
            win = layer_paint.window(hid | seen, 0.01)
            own = np.where(hid[win], layer_fill._smooth(field[win], layer_fill.sources(seen[win], hid[win]), hid[win])[..., 0], 255)
            if own.min() < 255:
                la.rgba[..., 3][win] = np.minimum(la.alpha[win], own).astype(np.uint8)
        if hid.any():
            sight[la.name] = hid
            beneath = np.where(hid, beneath * (1 - la.alpha.astype(np.float32) / 255), beneath)
        through = through * (1 - a)
    some = alpha < 255
    actual, original = np.zeros(alpha.shape, np.float32), np.zeros(alpha.shape, np.float32)
    behind_ = 1 - beneath
    fits = some & (behind_ < target - 1 / 255)          # the thing in front adds to what its ground explains
    goal = np.where(fits, 1 - (1 - target) / np.maximum(beneath, 1 / 255), target)
    for la in lay:
        a = la.alpha.astype(np.float32) / 255
        hid = sight.get(la.name)
        original = original + (1 - original) * a if hid is None else np.where(hid, original, original + (1 - original) * a)
        needed = np.rint(np.clip((goal * original - actual) / np.maximum(1 - actual, 1 / 255), 0, 1) * 255) / 255
        new = np.where(some & (a > 0), needed, a)
        if hid is not None:
            new = np.where(hid & some, np.where(fits, a, 0), new)
        la.rgba[..., 3] = np.rint(new * 255).astype(np.uint8)
        front = new if hid is None else np.where(hid, 0, new)
        actual = actual + (1 - actual) * front
    empty = {n: hid & some & ~fits & (alpha > 0) for n, hid in sight.items()}
    box = lambda m: [int(f(v)) + k for k, f in ((0, np.min), (1, np.max)) for v in np.nonzero(m)[::-1]]  # noqa: E731
    return [(n, box(m)) for n, m in empty.items() if m.sum() > SLIVER * m.size]


def rows_of(layers):
    """The things of a finished set as rows with their masks, without corrections that show only at rest."""
    parts = {p["name"]: p for p in (layers.tree or {}).get("parts") or ()}
    return [{**{k: v for k, v in parts.get(la.name, {}).items() if k not in ("box", "area", "depth", "open")}, "name": la.name, "source": parts.get(la.name, {}).get("found"),
             "mask": la.alpha > 127} for la in layers.layers
            if la.visible and la.blend == "normal" and not la.extra.get("rest_only") and not layers.rest_patch_carrier(la)]


def leaving(layers, target, covers):
    """Which of the layers `covers` may leave to have something painted beneath them: (names, {person: layers that leave with it},
    names that stay). `target`: the layer that is painted, or None. What `layer_signs.staying` names leaves only with its whole
    person, and not at all where the paint is for that person."""
    names = list(covers)
    if not layer_signs.asks(layers):
        return names, {}, []
    rows = rows_of(layers)
    stay, top = layer_signs.staying(rows, layers.tree, names), _tops(rows)
    whole, left = {}, []
    for n in names:
        if n in stay:
            if top[n] == n or top[n] == top.get(target):
                left.append(n)
            else:
                whole.setdefault(top[n], [m for m in top if top[m] == top[n]])
    gone = {m for some in whole.values() for m in some}
    return [n for n in names if n not in gone and n not in left], whole, left


def _fronts_leaving(layers, target, fronts):
    """`redo_fronts` without what stays on a person (`leaving`): (fronts, names that stay)."""
    import numpy as np

    keep, whole, left = leaving(layers, target.name, [n for n, _ in fronts])
    if not whole and not left:
        return fronts, []
    masks = dict(fronts)
    for person, some in whole.items():
        masks[person] = np.any([layers.get(n).alpha > 127 for n in some if n in layers.names()], axis=0)
    out = [(n, masks[n]) for n in (*keep, *whole)]
    return sorted(out, key=lambda c: -int(c[1].sum())), left


def _redo_hole(layers, target):
    """Only the target's hidden paint is needed, in the bounds of its provenance."""
    import numpy as np
    from layer_paint import window

    hole = np.zeros(target.alpha.shape, bool)
    if target.made is None or (win := window(target.made, 0)) is None:
        return hole
    trans = np.ones(hole[win].shape, np.float64)
    for layer in reversed(layers.ordered()):
        if layer is target:
            break
        if layer.visible and layer.blend == "normal" and layer.opacity > 0:
            trans *= 1.0 - layer.alpha[win].astype(np.float64) / 255.0 * layer.opacity
    hole[win] = (trans <= 0) & (target.alpha[win] > 0) & (target.made[win] > 0)
    return hole


def redo_fronts(layers, target):
    """[(name, bool mask)] of what lies over the hidden paint of `target`, the largest first. The rest layer of a cover is part of
    that cover and no thing of its own, and so is a piece of it that lies apart. A piece of `target` itself covers nothing."""
    hole, pieces = _redo_hole(layers, target), layers.pieces()
    covers = {o.name: o.alpha > 127 for o in layers.layers if o.visible and o.blend == "normal" and o.z > target.z
              and not layers.rest_patch_carrier(o) and pieces.get(o.name) != target.name}
    covers = {n: m for n, m in covers.items() if pieces.get(n) not in covers}
    for o in layers.layers:
        carrier = layers.rest_patch_carrier(o) or o.name
        carrier = pieces.get(carrier, carrier)
        if o.visible and o.z > target.z and o.name not in covers and carrier in covers:
            covers[carrier] = covers[carrier] | (o.alpha > 127)
    lies = {name: int((hole & mask).sum()) for name, mask in covers.items()}
    return [(name, covers[name]) for name in sorted((n for n in covers if lies[n]), key=lies.get, reverse=True)]


def connected_whole_plate(source, draft, cover, seen=None, *, soft=None, seam="auto", pixel_art=False, joined=False):
    """The picture the finder and matte see after the cover comes off. `joined`: `draft` is what the join made and the sheet shows."""
    import pixel_layers

    return pixel_layers.find_seam(source, draft, cover, seen, style=pixel_layers.measured(source, pixel_art), soft_cover=soft, seam=seam, joined=joined)


def _shade_off(layers, picture, draft, covers, body):
    """What a set already holds clean under the shade of `covers` stays clean. Returns (picture, places closed to the draft).

    The picture is the one the set shows without the covers wherever only their shadow or resting correction lies and not
    they themselves (`body`). The draft may not lay the shade there again: it stays out where it looks like the shaded picture."""
    import numpy as np
    from scipy import ndimage
    from layer_work import flat, row

    def leaves(la):
        part = row(layers.tree, la.name) or {}
        return (la.name in covers or layers.rest_patch_carrier(la) in covers
                or part.get("role") == "shadow" and part.get("of") in covers)

    lies = np.zeros(body.shape, bool)
    for la in layers.layers:
        if la.visible and la.name not in covers and leaves(la):
            lies |= la.alpha > 0
    lies &= ~body
    if not lies.any():
        return picture, lies
    left = flat(layers, lambda la: not leaves(la))
    lies &= left[..., 3] == 255
    clean = np.where(lies[..., None], left[..., :3], picture)
    soft = [ndimage.gaussian_filter(p[..., :3].astype(np.float32), (2, 2, 0)) for p in (picture, draft, clean)]
    apart = lambda a, b: np.abs(soft[a] - soft[b]).max(axis=2)  # noqa: E731
    again = lies & (apart(0, 2) > 10) & (apart(1, 0) < apart(1, 2))
    # a strip as thin as an outline is where two outlines meet, not shade
    return clean, ndimage.binary_propagation(ndimage.binary_opening(again, iterations=2), mask=again)


def _whole_rim_colours(picture, alpha, prepared, layers, target, removed):
    """Unmix one learned alpha on the ground of the picture each pixel came from."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    from layer_cleanup import recover_foreground, unmix_rim
    from layer_work import flat, row

    a = alpha.astype(np.float32) / 255
    if prepared is None or layers is None or target not in layers.names() or not ((alpha > 0) & (alpha < 255)).any():
        return recover_foreground(picture, a)[0]

    subject = layers.get(target)

    def below(layer):
        part = row(layers.tree, layer.name)
        return (layer.z < subject.z and not layers.rest_patch_carrier(layer)
                and not (part and part.get("stratum_of") == target))

    source_ground = flat(layers, below)
    take = prepared["take_draft"]
    draft_ground = flat(layers, lambda layer: below(layer) and layer.name not in removed)
    # Use the draft's measured ground where the matte is transparent. Carry
    # the local colour difference under its edge on the completed backing.
    rim = (alpha > 0) & (alpha < 255)
    clear = take & (alpha == 0) & (draft_ground[..., 3] == 255)
    local = take & rim
    if clear.any() and local.any():
        loc = tuple(distance_transform_edt(~clear, return_distances=False, return_indices=True)[:, local])
        delta = picture[loc].astype(np.int16) - draft_ground[loc][:, :3]
        draft_ground[local, :3] = np.clip(draft_ground[local, :3] + delta, 0, 255)
    plate = np.where(take[..., None], draft_ground, source_ground)
    if layers.space == "srgb":
        # The same rim solver rejects a solved colour that is closer to the
        # backdrop than to the part, without revising the learned coverage.
        rim_rgb, _, _ = unmix_rim(picture, alpha >= 128, a, behind_rgb=plate, keep_alpha=True)
        rgba = np.dstack((rim_rgb, alpha))
    else:
        rgba, _ = recover_foreground(picture, a, plate=plate, blend_space=layers.space)
    unknown = rim & (plate[..., 3] != 255)
    if unknown.any():
        fallback, _ = recover_foreground(picture, a, blend_space=layers.space)
        rgba[unknown] = fallback[unknown]
    return rgba


def lay_behind(layers, source, draft, front, *, seam="auto", receiver=None, receivers=None,
               outlines=None, ways=None, dest=None, prepared=None, joined=False, pixel_art=None):
    """Lay the connected draft onto its existing receivers; keep a signed correction with the front.

    `joined`: `draft` is the picture the join made (`layer_fill_shared`) and the sheet shows. Its paint goes into the layers as it is."""
    import numpy as np
    from scipy import ndimage
    import layer_cleanup
    import layer_fill_shared
    import pixel_layers
    import seam_cut

    ordered = layers.ordered()
    front = [la for la in ordered if la.name in front]
    if not front:
        return {}
    layer = front[-1]
    alpha = np.maximum.reduce([la.alpha for la in front])
    cover = alpha >= 128
    names = {f.name for f in front}
    outlines = outlines or {}
    rows = [la for la in ordered if la.visible and la.opacity == 1 and la.blend == "normal"
            and (la.z < layer.z or la.name in outlines) and la.name not in names and not layers.rest_patch_carrier(la)]
    if receiver is not None:
        receivers = {receiver}
    elif receivers is None:
        receivers = {la.name for la in rows if la.made is not None and (cover & (la.made > 0)).any()} or None
    if receivers is not None:
        rows = [la for la in rows if la.name in receivers]
    if not cover.any() or not rows:
        return {}
    owner = np.full(cover.shape, -1, np.int32)
    for k, la in enumerate(rows):
        owner[la.alpha > 0] = k
    receivers = {la.name for la in rows}
    protected, opaque_above = np.zeros_like(cover), np.zeros_like(cover)
    for la in ordered:
        if not la.visible or not la.opacity:
            continue
        if la.name in receivers:
            opaque_here = la.alpha == 255
            protected &= ~opaque_here
            opaque_above &= ~opaque_here
        elif (la.name not in names and not layers.rest_patch_carrier(la) and la.role not in ("shadow", "effect")
              and (not outlines or la.role not in ("background", "scene"))):
            protected |= la.alpha > 0
            if la.opacity == 1 and la.blend == "normal":
                opaque_above |= la.alpha == 255
    src = np.asarray(source)
    opaque = src[..., 3] == 255 if src.shape[2] == 4 else np.ones_like(cover)
    available = (owner >= 0) & opaque
    result = prepared if prepared is not None else pixel_layers.find_seam(
        src, draft, cover, available & ~protected, style=pixel_layers.measured(src, pixel_art), soft_cover=(alpha > 0) & (alpha < 255),
        seam=seam, joined=joined)
    plate = result["draft_matched"]
    # If the draft kept an upper layer in view, its paint is not a sample
    # of what lies beneath. Paint there only with evidence of the receiver.
    under = opaque_above & cover & available
    take = result["take_draft"] & available & ~protected
    written = {}
    released = {}
    rims = {}
    replaced, wrote = np.zeros_like(cover), np.zeros_like(cover)
    changed = []
    for k, la in enumerate(rows):
        use = (owner == k) & take
        if la.name in outlines:
            use = (la.alpha > 0) | (outlines[la.name][..., 3] > 0)
        else:
            use |= (owner == k) & under & (np.abs(la.rgba[..., :3].astype(np.int16) - plate).max(axis=2) <
                                          np.abs(src[..., :3].astype(np.int16) - plate).max(axis=2))
        if use.any():
            if la.name in outlines:
                rgba = outlines[la.name]
                different = use & np.any(la.rgba != rgba, axis=2)
                painted = different & (rgba[..., 3] > 0)
                gone = different & (la.alpha > 0) & (rgba[..., 3] == 0)
                if gone.any():
                    released[la.name] = int(gone.sum())
                    rims[la.name] = gone & ~result["take_draft"]
                replaced |= different
                layer_cleanup.record_paint(la, painted.copy(), (ways or [{"way": "peel"}])[0])
                layer_cleanup.writable(la).rgba[different] = rgba[different]
                written[la.name] = int(painted.sum())
            else:
                painted = use & ((la.alpha < 255) | np.any(la.rgba[..., :3] != plate, axis=2))
                layer_cleanup.record_paint(la, painted, {"way": "fill_behind", "for": layer.name})
                layer_cleanup.writable(la).rgba[use, :3] = plate[use]
                la.rgba[use, 3] = 255
                written[la.name] = int(painted.sum())
            take |= use
            wrote |= use
            changed.append(la.name)
            for old in ordered:
                if (layers.rest_patch_carrier(old) == la.name and not old.extra.get("rest_delta")
                        and (use & (old.alpha > 0)).any()):
                    layer_cleanup.writable(old).rgba[use] = 0
                    layer_cleanup._rest_patch_box(layers, old)
                    changed.append(old.name)
    rim_facts = layer_cleanup.settle_matte_rims(layers, src, rims, ground_roles={"background", "scene"}) if rims else {}
    changed.extend(n for info in rim_facts.values() for n in info.get("ground_layers", ()) if n not in changed)
    patches = {}
    restore = replaced if prepared is not None else take & ~protected | wrote
    for old in ordered:                                 # one correction for each cover: an earlier one is worked out again with this
        carrier = layers.rest_patch_carrier(old)
        if carrier in names and old.extra.get("rest_delta") and old.name.startswith(f"{carrier}_draft_rest"[:60]):
            restore = restore | (old.alpha > 0)
            layer_cleanup.writable(old).rgba[:] = 0
            layer_cleanup._rest_patch_box(layers, old)
            changed.append(old.name)
    named = alpha > 0
    shades = {part["name"] for part in (layers.tree or {}).get("parts", ())
              if part.get("role") == "shadow" and part.get("of") in names}
    for la in ordered:
        if la.visible and la.name in shades:
            named |= la.alpha > 0
    missing = layer_fill_shared.also_gone(src, plate, named, excluded=protected | ~opaque, taken=restore)
    if restore.any():
        at = np.nonzero(restore)
        distance = np.full(len(at[0]), np.inf)
        carriers = np.zeros(len(at[0]), dtype=np.intp)
        for i, front_layer in enumerate(front):
            alpha_front = front_layer.alpha > 0
            if alpha_front.any():
                dist = ndimage.distance_transform_edt(~alpha_front)[at]
                closer = dist <= distance
                carriers[closer], distance[closer] = i, dist[closer]
        z = np.array([front_layer.z for front_layer in front])[carriers]
        # A nearer cover takes its own outline from an older correction on a farther one.
        for old in ordered:
            carrier = layers.rest_patch_carrier(old)
            if not old.extra.get("rest_delta") or carrier not in layers.names():
                continue
            behind = layers.get(carrier)
            both = (old.alpha[at] > 0) & (behind.z < z)
            if both.any():
                both &= distance <= ndimage.distance_transform_edt(behind.alpha < 128)[at]
            if both.any():
                pos = tuple(axis[both] for axis in at)
                layer_cleanup.writable(old).rgba[pos] = 0
                layer_cleanup._rest_patch_box(layers, old)
                changed.append(old.name)
        before = layer_cleanup._composed(layers, at)
        need = np.any(before[:, :3] != src[at][:, :3], axis=1) | (before[:, 3] != 255)
        if need.any():
            at = tuple(axis[need] for axis in at)
            carriers = carriers[need]
            for i, front_layer in enumerate(front):
                mine = carriers == i
                if not mine.any():
                    continue
                pos = tuple(axis[mine] for axis in at)
                want = src[pos][:, :3]
                patch = layer_cleanup.rest_patch(layers, front_layer, pos, want, top=True, suffix="draft_rest")
                x0, y0, x1, y1 = patch.bbox()
                paint = np.zeros((y1-y0, x1-x0, 3), np.int16)
                paint[pos[0]-y0, pos[1]-x0] = want.astype(np.int16) - before[need, :3][mine]
                patch.extra["rest_delta"] = {"box": [x0, y0, x1, y1], "pixels": paint}
                patches[front_layer.name] = patch.name
                changed.append(patch.name)
    if changed:
        _only_hidden(layers, names=set(changed))
    sheet = None
    if dest is not None and take.any():
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        sheet = dest / "seam_200.png"
        joined = result["out_rgb"] if prepared is not None else np.where(take[..., None], plate, src[..., :3])
        seam_cut.render_band_sheet(src, src, joined, cover, result["rim"], result["band"],
                                   box=result["preview_box"], title=f"{layer.name}: connected draft at 200%").save(sheet)
    return {"pixels": int(restore.sum()), "written": sum(written.values()), "written_by": written,
            "released_old_outline": released, "rest_patch": patches.get(layer.name) or next(iter(patches.values()), None),
            "rest_patches": patches,
            **({"released_rest_owners": rim_facts} if rim_facts else {}),
            **({"seam_sheet": str(sheet)} if sheet else {}),
            **({"also_gone": missing} if missing else {}),
            "seam": {k: v for k, v in result["facts"].items() if k != "elapsed_ms"}, "mask": take, "changed": changed}


@layer_signs.entry
def redo(layers, tree, asks, *, runner=None, seed=None, look=None, recipe=None, kept=None, in_place=False, seam="auto", changed=None, drafts=None, tries=None, fronts=None, pixel_art=None, edit_model=None):
    """Paint the hidden part of single layers again. `asks`: [{"name", "say"?, "seed"?, "take"?}], `say` what really lies there,
    `take` one of the drawings (`layer_paint.hidden`), or {cover: drawing}. `drafts`: what the caller asks of the drafts
    (`removal_drafts.asks`), `for` naming a cover. `tries` (list) receives every drawing with its notes. `fronts`: the covers as
    they were when kept drawings were made, [(name, bool mask)], instead of those of the set (`redo_fronts`).

    Every other layer stays byte for byte, and so does all that shows. Use `in_place` for a privately owned stack.
    Returns (layers, tree)."""
    import copy
    import numpy as np
    import layer_paint
    import pixel_layers
    import removal_drafts

    out, tree = (layers if in_place else layers.copy()), copy.deepcopy(tree)
    out.tree = tree
    layer_signs.hold(out, look=False)
    parts = {p["name"]: p for p in tree["parts"]}
    for ask in asks:
        if ask.get("name") not in out.names():
            raise ValueError(f"There is no layer {ask.get('name')!r} to paint again.")
        la = out.get(ask["name"])
        hole = _redo_hole(out, la)
        if not hole.any():
            raise ValueError(f"{la.name} has no hidden paint that could be made again: all of it shows.")
        picture = np.asarray(out.composite())[..., :3]
        style = pixel_layers.handed(picture, pixel_art)
        covers, left = _fronts_leaving(out, la, redo_fronts(out, la) if fronts is None else fronts)
        if left and not covers:
            raise ValueError(f"{la.name} is not painted again beneath {', '.join(left)}, which is {WORN}.")
        first = ask.get("seed", seed)
        if first is None:                               # another seed than any that drew it before
            first = max([int(w.get("seed") or 0) for w in la.ways] + [0]) + 1000
        names, masks = [n for n, _ in covers], [m for _, m in covers]
        things = _told(names, masks, [], tree, [0, 0, *hole.shape[::-1]])
        things = [{**t, "behind": ask.get("say") or f"the {layer_paint.word_of(la.name, parts)}", "take": ask["take"].get(t["id"]) if isinstance(ask.get("take"), dict) else ask.get("take")}
                  for t in things]
        if drafts:
            removal_drafts.of(drafts, None, names)      # says before any drawing what it cannot place

        def said(ids, names=names):
            rows = [r for n in ids for r in removal_drafts.of(drafts, n, names)]
            return [r for i, r in enumerate(rows) if r not in rows[:i]]
        ask_kept = (lambda thing, name, pic, target=la.name: kept(f"{target}_{thing}", name, pic)) if kept else None
        new, rec = layer_paint.hidden(picture, things, runner=runner, seed=first, look=look, recipe=recipe, kept=ask_kept, save_drafts=True, pixel_art=style,
                                       drafts=said if drafts else None, paired_bases=True, edit_model=edit_model)
        if tries is not None:
            tries.extend(rec["tries"])
        if not rec["edits"] or all("error" in t for t in rec["tries"]):
            raise RuntimeError(f"{la.name} was not painted again: {(rec['tries'] or [{'error': 'nothing drew'}])[-1].get('error')}")
        before_hole = hole
        hole = before_hole & (rec["made"] > 0)
        for n in left:
            hole &= out.get(n).alpha == 0
            rec["open"].append({"check": "worn", "at": [int(v) for v in out.get(n).bbox()], "tried": 0, "say": f"nothing new was painted beneath {n}, which is {WORN}"})
        rec["open"] = [{**o, "say": o["say"].replace("`picks`", "`take`").rsplit(" for ", 1)[0]} if o["check"] == "unseen" else o for o in rec["open"]]
        ids = la.made.astype(np.int32)
        ids[hole] = rec["made"][hole].astype(np.int32) + len(la.ways)
        used = np.unique(ids[ids > 0])
        if len(used) > 65535:
            raise RuntimeError(f"{la.name} was not painted again: too many distinct paint records")
        combine = la.ways + rec["ways"]
        dtype = np.uint8 if len(used) <= 255 else np.uint16
        remap = np.zeros(int(used.max(initial=0)) + 1, dtype)
        remap[used] = np.arange(1, len(used) + 1, dtype=dtype)
        if not la.rgba.flags.writeable:
            la.rgba = la.rgba.copy()
        la.rgba[hole, :3] = new[hole]
        la.made = remap[ids]
        la.ways = [combine[k - 1] for k in used]
        for over, (a, b, c, d), patch in rec.get("drafts", ()):
            shown = picture.copy()
            shown[b:d, a:c] = patch
            take = lay_behind(out, picture, shown, over, seam=seam, receiver=la.name, joined=True, pixel_art=style)
            if changed is not None:
                changed.update(take.get("changed", ()))
            if note := take.get("seam", {}).get("shadow_note"):
                rec["open"].append({"check": "draft_seam", "say": note["say"]})
            for missing in take.get("also_gone", ()):
                rec["open"].append({"check": "also_gone", "at": missing["box"], "say": missing["say"]})

        if la.name in parts:
            h_, w_ = hole.shape

            def repainted(fault):
                if fault["check"] not in ("unseen", "smear", "stranger", "left", "continued", "also_gone") or not fault.get("at"):
                    return False
                x0, y0, x1, y1 = fault["at"]
                x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w_, int(x1)), min(h_, int(y1))
                if x1 <= x0 or y1 <= y0:
                    return False
                needed = before_hole[y0:y1, x0:x1]
                return bool(needed.any() and hole[y0:y1, x0:x1][needed].all())
            kept_open = [o for o in parts[la.name].get("open", ()) if not repainted(o)]
            seen_open = {(o.get("check"), tuple(o.get("at") or ()), o.get("say")) for o in kept_open}
            for o in rec["open"]:
                key = (o.get("check"), tuple(o.get("at") or ()), o.get("say"))
                if key not in seen_open:
                    seen_open.add(key)
                    kept_open.append(o)
            parts[la.name]["open"] = kept_open
    out.tree = tree
    layer_signs.guard().compare(out)
    return out, tree


def _only_hidden(layers, *, bounds=None, names=None):
    """New paint is what does not show at rest. Beside a soft edge it lies half open and equals the picture again."""
    import numpy as np
    import layer_cleanup
    from layer_paint import window

    order = layers.ordered()
    last = next((i for i, la in enumerate(order) if la.made is not None), None)
    if last is None:
        return
    trans = np.ones((layers.height, layers.width), np.float64)
    for la in reversed(order[last:]):
        box = bounds[la.name] if bounds is not None and la.name in bounds else la.bbox()
        if la.made is not None and (names is None or la.name in names):
            win = window(la.made, 0)
            if win:
                made = layer_cleanup.writable(la).made[win]
                made[(trans[win] > 0.5) | (la.alpha[win] == 0)] = 0
                la.completed = _on_canvas(made > 0, win, trans.shape)
            else:
                la.completed = np.zeros(trans.shape, bool)
        if box is not None and la.visible and la.blend == "normal" and la.opacity > 0:
            x0, y0, x1, y1 = box
            win = np.s_[y0:y1, x0:x1]
            trans[win] *= 1.0 - la.alpha[win].astype(np.float64) / 255.0 * la.opacity


def _over(tree, front, behind):
    return (front, behind) in _orders(tree)


def _mask_of(stack, name, shape):
    import numpy as np

    found = [s["rgba"][..., 3] > 127 for s in stack if s["name"] == name or _carrier(s["row"]) == name]
    return np.any(found, axis=0) if found else np.zeros(shape, bool)


def _meets(at, mask):
    return bool(mask[at[1]:at[3], at[0]:at[2]].any())


def _within(at, shape):
    """bool (H, W): the box."""
    import numpy as np

    out = np.zeros(shape, bool)
    out[at[1]:at[3], at[0]:at[2]] = True
    return out


def _late(todo, name, number, budget):
    """A thing that came into view leaves in the next round of things. False where the budget has no round left for it."""
    rounds = todo["rounds"]
    if number < len(rounds):
        rounds[number].append(name)
    elif len(rounds) < budget:
        rounds.append([name])
    else:
        return False
    return True


def _windows(owner, count, pad):
    """For each number below `count` the slices of the canvas that hold it in `owner`, `pad` pixels wider, or None."""
    from scipy import ndimage

    found = ndimage.find_objects(owner + 1, count)
    return [f and tuple(slice(max(0, s.start - pad), s.stop + pad) for s in f) for f in found]


def _on_canvas(crop, win, shape):
    """The crop on an empty canvas. The system gives memory only to the part that is written, so sixty layers cost what they hold."""
    import numpy as np

    out = np.zeros((*shape, *crop.shape[2:]), crop.dtype)
    out[win] = crop
    return out


def _tuck(canvas, made, covers, ways, win, tell=None, *, draft=None):
    """Run a layer on a little under covers that left with it, so that no gap opens at once. `covers` is the window's.
    `tell(box)` hears where only colours run on though the layer has a pattern."""
    import numpy as np
    import layer_paint
    from scipy import ndimage

    if not covers.any():
        return made
    rgba, side = canvas[win], max(canvas.shape) / max(covers.shape)        # shares are of the whole picture
    own = rgba[..., 3] > 127
    if not own.any():
        return made
    zone = covers & ~own & layer_paint.grown(own, 0.012 * side)
    if not zone.any():
        return made
    if draft is not None:
        rgb, tags = draft
        painted = zone & np.isin(tags, [i for i, way in enumerate(ways, 1) if way.get("engine") not in (None, "cpu")])
        if painted.any():
            if made is None:
                made = np.zeros(canvas.shape[:2], tags.dtype)
            rgba[painted, :3], rgba[painted, 3], made[win][painted] = rgb[painted], 255, tags[painted]
            zone &= ~painted
            if not zone.any():
                return made
            own |= painted
    core = ndimage.binary_erosion(own, iterations=2)
    base = np.where((core if core.any() else own)[..., None], rgba[..., :3], 0)
    filled = layer_paint.carry_on(base, ~(core if core.any() else own))
    if tell and zone.sum() >= 64:
        import cv2
        ring = core & layer_paint.grown(zone, 0.02 * side)
        fine = np.abs(base - cv2.GaussianBlur(base, (0, 0), 1.5).astype(np.float32)).max(axis=2)
        if ring.any() and np.percentile(fine[ring], 90) >= PATTERN:
            ys, xs = np.nonzero(zone)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            tell([x0 + win[1].start, y0 + win[0].start, x1 + win[1].start, y1 + win[0].start])
    rgba[zone] = np.dstack([filled, np.full(zone.shape, 255, np.uint8)])[zone]
    way = {"way": "continue", "engine": "cpu", "seed": 17, "try": 1, "why": "a narrow strip under what left with it"}
    if way not in ways:
        ways.append(way)
    way_id = ways.index(way) + 1
    if made is None:
        made = np.zeros(canvas.shape[:2], np.uint8 if way_id <= 255 else np.uint16)
    elif made.dtype == np.uint8 and way_id > 255:
        made = made.astype(np.uint16)
    made[win][zone] = way_id
    return made


def _free(name, used):
    """`name`, or the first of its numbered forms that no layer has."""
    base = re.sub(r"_\d+$", "", name)[:58]
    return next(n for n in (name, *(f"{base}_{k}" for k in range(2, len(used) + 3))) if n not in used)


def _build_shades(kind, value, before, after, inside, owner, taken, under=()):
    """Build [(stack_item, part_dict)] for the shadow or reflection of each lifted thing."""
    import numpy as np
    import layer_matte
    import layer_own

    out = []
    seen = set(taken)
    for k, r in enumerate(inside):
        if _carrier(r) in {q["name"] for q in inside}:
            continue
        group = [j for j, q in enumerate(inside) if q["name"] == r["name"] or _carrier(q) == r["name"]]
        mine = np.isin(owner, group)
        if kind == "shadow":
            hit = mine & (value[..., 3] > 0)
            if (value[..., 3][hit] > 8).sum() < 40:
                continue
            b = layer_own.mask_box(hit)
            swin = (slice(b[1], b[3]), slice(b[0], b[2]))
            rgba = _on_canvas(np.where(mine[swin][..., None], value[swin], 0).astype(np.uint8), swin, owner.shape)
            blend = "multiply"
        else:
            zone = (value > SHADE) & mine
            if zone.sum() < 40:
                continue
            swin = layer_own.window(zone, owner.shape, 8)
            alpha, colour = layer_matte.against(before[swin], after[swin], zone[swin], band=0)
            crop = np.dstack([colour, np.rint(np.where(zone[swin], alpha, 0) * 255).astype(np.uint8)])
            if (crop[..., 3] > 8).sum() < 40:
                continue
            rgba = _on_canvas(crop, swin, owner.shape)
            blend = "normal"
        name = _free(f"{r['name']}_{kind}"[:63], seen)
        seen.add(name)
        rest_only = kind == "shadow"
        row = {"name": name, "role": kind, "of": r["name"], "parent": None, "score": None}
        item = dict(name=name, rgba=rgba, row=row, made=None, blend=blend, of=r["name"], rest_only=rest_only)
        part = {"name": name, "role": kind, "of": r["name"], "parent": None, "say": f"{kind} of {r['name']}", "depth": r.get("depth"), "over": []}
        if rest_only:
            part["rest_only"] = True
            part["shadow_move"] = "rest_only"
        lies = rgba[..., 3] > 8
        on = max(under, key=lambda q: int((q["mask"] & lies).sum()), default=None)
        if on is not None:                          # what it falls on, so that a mover can lay it there again
            part["on"] = on["name"]
        out.append((item, part))
    return out


# -- single-thing whole through lift -------------------------------------------------------------------
def _as_alpha_u8(mask, shape: tuple[int, int]):
    import cv2
    import numpy as np
    from PIL import Image

    h, w = shape
    if mask is None:
        return np.zeros((h, w), dtype=np.uint8)
    if isinstance(mask, (str, Path)):
        with Image.open(mask) as im:
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
    elif isinstance(mask, Image.Image):
        arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    else:
        raw = np.asarray(mask)
        if raw.ndim == 3:
            raw = raw[..., -1]
        if raw.dtype == bool:
            arr = raw.astype(np.uint8) * 255
        elif np.issubdtype(raw.dtype, np.floating):
            arr = np.clip(np.rint(raw * (255.0 if raw.max(initial=0.0) <= 1.0 else 1.0)), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(raw, 0, 255).astype(np.uint8)
    if arr.shape != (h, w):
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(arr)


def _clamp_box(box, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = shape
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, x1 = max(0, min(w, x0)), max(0, min(w, x1))
    y0, y1 = max(0, min(h, y0)), max(0, min(h, y1))
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _as_part_spec(item) -> dict:
    if isinstance(item, str):
        return {"prompt": item.strip()}
    if isinstance(item, (list, tuple)):
        if len(item) == 4 and all(isinstance(v, (int, float)) for v in item):
            return {"box": [float(v) for v in item]}
        if len(item) == 2 and all(isinstance(v, (int, float)) for v in item):
            return {"points": [[float(item[0]), float(item[1])]]}
        if all(isinstance(v, str) for v in item):
            return {"phrases": [v.strip() for v in item if v.strip()]}
        if all(isinstance(v, (list, tuple)) and len(v) == 2 for v in item):
            return {"points": [[float(p[0]), float(p[1])] for p in item]}
        raise ValueError(f"unsupported prompt/geometry item: {item!r}")
    if isinstance(item, dict):
        spec: dict = {}
        words = item.get("words") if item.get("words") is not None else item.get("phrases")
        if words is not None:
            words = [words] if isinstance(words, str) else list(words)
            spec["phrases"] = [str(w).strip() for w in words if str(w).strip()]
        prompt = item.get("say") if item.get("say") is not None else item.get("prompt")
        if prompt is not None and not spec.get("phrases"):
            if isinstance(prompt, (list, tuple)):
                spec["phrases"] = [str(w).strip() for w in prompt if str(w).strip()]
            elif str(prompt).strip():
                spec["prompt"] = str(prompt).strip()
        for k in ("box", "negative_boxes", "points", "negative_points", "mask"):
            if item.get(k) is not None:
                spec[k] = item[k]
        if item.get("point") is not None and "points" not in spec:
            spec["points"] = [item["point"]]
        return spec
    raise ValueError(f"unsupported prompt/geometry item: {item!r}")


def _run_segment_specs(rgb, parts_specs: dict[str, dict], *, find_fn=None, priority: int = 2, instances: bool = False):
    """Run ONE single-pass SAM 3 query (or `find_fn`) over named part specs -> `{id: list[float32 (H,W)]}`."""
    import tempfile
    import numpy as np
    from PIL import Image

    h, w = rgb.shape[:2]
    out: dict[str, list] = {pid: [] for pid in parts_specs}
    seg_parts: dict[str, dict] = {}
    for pid, spec in parts_specs.items():
        if spec.get("mask") is not None:
            out[pid].append(_as_alpha_u8(spec["mask"], (h, w)).astype(np.float32) / 255.0)
            continue
        if find_fn is not None:
            q = spec.get("phrases") or ([spec["prompt"]] if spec.get("prompt") else None)
            arg = q[0] if (isinstance(q, list) and len(q) == 1) else (q if q is not None else spec)
            try:
                raw = find_fn(rgb, arg, spec)
            except TypeError:
                raw = find_fn(rgb, arg)
            if raw is None:
                continue
            if isinstance(raw, (list, tuple)):
                out[pid].extend(_as_alpha_u8(m, (h, w)).astype(np.float32) / 255.0 for m in raw)
            else:
                out[pid].append(_as_alpha_u8(raw, (h, w)).astype(np.float32) / 255.0)
        else:
            clean = {k: v for k, v in spec.items() if k != "mask"}
            if clean:
                seg_parts[pid] = clean
    if not seg_parts:
        return out
    import paths
    import segment

    root = Path(paths.code_root) / "data/artpipe/tmp/layer_rounds"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="find_", dir=root) as td:
        ip, od = Path(td) / "pic.png", Path(td) / "seg"
        Image.fromarray(rgb).save(ip)
        res = segment.segment_image(
            ip, od, parts=seg_parts, engine="sam3", mask_mode="soft",
            overlap="allow", instances=instances, device="auto", priority=priority,
        )
        for p in res.get("parts") or []:
            pid = p.get("name") or p.get("id")
            if pid not in out:
                continue
            insts = p.get("instances") or []
            if instances and insts:
                for inst in insts:
                    mp = od / inst["mask"] if inst.get("mask") else None
                    if mp is not None and mp.is_file():
                        out[pid].append(_as_alpha_u8(mp, (h, w)).astype(np.float32) / 255.0)
            elif p.get("found") and p.get("mask"):
                mp = od / p["mask"]
                if mp.is_file():
                    out[pid].append(_as_alpha_u8(mp, (h, w)).astype(np.float32) / 255.0)
    return out


def _resolve_cover_mask(src_rgb, cover_spec, *, layers=None, find_fn=None, priority: int = 2):
    """Build one cover bool mask from layer name(s), words, boxes, points, or explicit mask."""
    import numpy as np

    h, w = src_rgb.shape[:2]
    union = np.zeros((h, w), dtype=bool)
    if isinstance(cover_spec, str):
        if layers is not None and cover_spec in layers.names():
            return layers.get(cover_spec).alpha >= 128
        cover_spec = {"say": cover_spec}
    elif not isinstance(cover_spec, dict):
        return _as_alpha_u8(cover_spec, (h, w)) >= 128

    if cover_spec.get("mask") is not None:
        union |= _as_alpha_u8(cover_spec["mask"], (h, w)) >= 128
    lnames = ([str(cover_spec["layer"])] if cover_spec.get("layer") else []) + [str(n) for n in (cover_spec.get("layers") or ())]
    if layers is not None:
        for ln in lnames:
            if ln in layers.names():
                union |= layers.get(ln).alpha >= 128

    queries: dict[str, dict] = {}
    words = cover_spec.get("words") if cover_spec.get("words") is not None else cover_spec.get("phrases")
    if isinstance(words, str):
        words = [words]
    for i, wd in enumerate(words or ()):
        if str(wd).strip():
            queries[f"w_{i}"] = {"prompt": str(wd).strip()}
    if not words and cover_spec.get("say") and not lnames:
        s_val = cover_spec["say"]
        for i, wd in enumerate([s_val] if isinstance(s_val, str) else list(s_val)):
            if str(wd).strip():
                queries[f"w_{i}"] = {"prompt": str(wd).strip()}
    boxes = list(cover_spec.get("boxes") or ()) + ([cover_spec["box"]] if cover_spec.get("box") is not None else [])
    for i, bx in enumerate(boxes):
        x0, y0, x1, y1 = _clamp_box(bx, (h, w))
        if x1 > x0 and y1 > y0:
            queries[f"b_{i}"] = {"box": [float(x0), float(y0), float(x1), float(y1)]}
    pts = list(cover_spec.get("points") or ()) + ([cover_spec["point"]] if cover_spec.get("point") is not None else [])
    for i, pt in enumerate(pts):
        queries[f"p_{i}"] = {"points": [[float(pt[0]), float(pt[1])]]}

    if queries:
        got = _run_segment_specs(src_rgb, queries, find_fn=find_fn, priority=priority)
        for ms in got.values():
            for m in ms:
                union |= m >= 0.5
    return union


def _candidate_metrics(c: dict) -> dict:
    """Compact advisory numbers for one rendered candidate (notes only, never gates)."""
    out = {}
    if c.get("seed") is not None:
        out["seed"] = int(c["seed"])
    if c.get("mode"):
        out["mode"] = str(c["mode"])
    if c.get("score") is not None:
        try:
            out["score"] = round(float(c["score"]), 3)
        except (TypeError, ValueError):
            pass
    comp = c.get("composite") or {}
    if "fits" in comp:
        out["fits"] = bool(comp["fits"])
    for key in ("seam_de", "border_de", "mean_de", "max_de", "change_px", "edit_px"):
        if comp.get(key) is not None:
            try:
                out[key] = round(float(comp[key]), 2)
            except (TypeError, ValueError):
                pass
    find = c.get("findings") or {}
    left = find.get("leftover") or {}
    if left.get("score") is not None:
        try:
            out["leftover"] = round(float(left["score"]), 3)
        except (TypeError, ValueError):
            pass
    if isinstance(c.get("metrics"), dict):
        for k, v in c["metrics"].items():
            out.setdefault(k, v)
    return out


def _candidate_label(c: dict) -> str:
    metrics = _candidate_metrics(c)
    parts = [str(c["id"])]
    if c.get("engine"):
        parts.append(str(c["engine"]))
    if "seed" in metrics:
        parts.append(f"s{metrics['seed']}")
    if "score" in metrics:
        parts.append(f"score {metrics['score']}")
    if "fits" in metrics and not metrics["fits"]:
        parts.append("join_unfit")
    if "seam_de" in metrics:
        parts.append(f"seam dE {metrics['seam_de']}")
    elif "border_de" in metrics:
        parts.append(f"border dE {metrics['border_de']}")
    if "leftover" in metrics:
        parts.append(f"left {metrics['leftover']}")
    notes = c.get("notes") or c.get("fill_issues") or []
    parts.append(f"notes: {', '.join(str(x) for x in notes) if notes else 'none'}")
    return " | ".join(parts)


DRAWN_BY = ("engine", "prompt", "own_words", "drawn_at")        # what a draft tells of itself, kept with the saved state


def _materialize_candidates(raw_cands: list[dict], src_rgb, *, failed_joins: list[dict] = ()) -> list[dict]:
    import layer_fill_shared

    out, seen_ids = [], set()
    for i, c in enumerate(raw_cands):
        img = c.get("joined_rgb") if c.get("joined_rgb") is not None else c.get("image")
        mask = c.get("edit_mask") if c.get("edit_mask") is not None else c.get("mask")
        if img is None and c.get("patch") is not None:
            img, mask = layer_fill_shared._materialize_patch(src_rgb, c["patch"], c.get("patch_mask"), tuple(c["patch_box"]))
        if img is None and c.get("raw_path") and Path(c["raw_path"]).is_file():
            img = layer_fill_shared._as_rgb_u8(c["raw_path"])
        if img is None:
            continue
        cid = str(c.get("id") or f"cand_{i + 1}")
        seen_ids.add(cid)
        notes = list(dict.fromkeys([*(c.get("notes") or ()), *(c.get("fill_issues") or ()), *(c.get("issues") or ())]))
        out.append({
            "id": cid,
            "mode": c.get("mode"),
            "seed": c.get("seed"),
            **{k: c[k] for k in DRAWN_BY if c.get(k)},
            "score": c.get("score"),
            "joined_rgb": layer_fill_shared._as_rgb_u8(img),
            "edit_mask": mask,
            "source_weight": c.get("source_weight"),
            "composite": c.get("composite"),
            "findings": c.get("findings"),
            "fill_passed": c.get("fill_passed", c.get("passed")),
            "fill_issues": notes,
            "notes": notes,
        })
    # Never discard a rendered draft whose join did not pass a check: keep it for inspection and choice.
    for j, fj in enumerate(failed_joins or ()):
        cid = str(fj.get("id") or f"raw_{j + 1}")
        if cid in seen_ids:
            continue
        raw_p = fj.get("raw_path")
        img = fj.get("joined_rgb") if fj.get("joined_rgb") is not None else fj.get("image")
        if img is None and raw_p and Path(raw_p).is_file():
            img = layer_fill_shared._as_rgb_u8(raw_p)
        if img is None or img.shape[:2] != src_rgb.shape[:2]:
            continue
        notes = list(dict.fromkeys([*(fj.get("notes") or ()), *(fj.get("issues") or ()), "raw_draft_unjoined"]))
        seen_ids.add(cid)
        out.append({
            "id": cid,
            "mode": fj.get("mode"),
            "seed": fj.get("seed"),
            **{k: fj[k] for k in DRAWN_BY if fj.get(k)},
            "score": fj.get("score"),
            "joined_rgb": layer_fill_shared._as_rgb_u8(img),
            "edit_mask": None,
            "source_weight": None,
            "composite": fj.get("composite"),
            "findings": fj.get("findings"),
            "fill_passed": False,
            "fill_issues": notes,
            "notes": notes,
        })
    return out


def _save_whole_state(dest_dir: Path, cover_mask, candidates: list[dict], *, covers_note: str | None = None,
                      cover_layers=(), unattended_pick=None, region_notes=(), failed_drafts=(), stage=None) -> tuple[Path, str | None]:
    import json
    import math
    import numpy as np
    from PIL import Image, ImageDraw
    import removal_drafts

    dest_dir.mkdir(parents=True, exist_ok=True)
    cdir = dest_dir / "candidates"
    cdir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(cover_mask, dtype=bool).astype(np.uint8) * 255).save(dest_dir / "cover_mask.png")
    saved, panels = [], []
    for i, c in enumerate(candidates):
        cid = c["id"]
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in cid)
        ip = cdir / f"{safe}.png"
        Image.fromarray(c["joined_rgb"]).save(ip)
        notes = list(c.get("notes") or c.get("fill_issues") or [])
        metrics = _candidate_metrics(c)
        rec = {"id": cid, "mode": c.get("mode"), "seed": c.get("seed"), **{k: c[k] for k in DRAWN_BY if c.get(k)}, "score": metrics.get("score"),
               "image": str(ip.relative_to(dest_dir)),
               "fill_passed": c.get("fill_passed"), "fill_issues": notes, "notes": notes, "metrics": metrics}
        if c.get("source_weight") is not None:
            sp = cdir / f"{safe}_sw.png"
            Image.fromarray(_as_alpha_u8(c["source_weight"], c["joined_rgb"].shape[:2])).save(sp)
            rec["source_weight"] = str(sp.relative_to(dest_dir))
        elif c.get("edit_mask") is not None:
            mp = cdir / f"{safe}_edit.png"
            Image.fromarray(_as_alpha_u8(c["edit_mask"], c["joined_rgb"].shape[:2])).save(mp)
            rec["edit_mask"] = str(mp.relative_to(dest_dir))
        saved.append(rec)
        panels.append((_candidate_label(c), Image.fromarray(c["joined_rgb"])))
    sheet_path = None
    if panels:
        cols = 2 if len(panels) > 1 else 1
        rows = math.ceil(len(panels) / cols)
        cw = max(im.width for _, im in panels)
        ch = max(im.height for _, im in panels)
        bar, pad = 24, 8
        top_banner = 30 if covers_note else 0
        sheet = Image.new("RGB", (cols * (cw + pad) + pad, top_banner + rows * (ch + bar + pad) + pad), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        if covers_note:
            draw.rectangle([0, 0, sheet.width, top_banner], fill=(42, 36, 28))
            draw.text((8, 7), covers_note[:240], fill=(255, 220, 120))
        for i, (lbl, im) in enumerate(panels):
            r_i, c_i = divmod(i, cols)
            x, y = pad + c_i * (cw + pad), top_banner + pad + r_i * (ch + bar + pad)
            draw.text((x + 4, y + 4), lbl[:140], fill=(235, 235, 235))
            sheet.paste(im, (x, y + bar))
        sp = dest_dir / "candidates.png"
        removal_drafts.with_legend(sheet, candidates).save(sp)
        sheet_path = str(sp)
    state_p = dest_dir / "peel_state.json"
    state_p.write_text(json.dumps({"cover_mask": "cover_mask.png", "cover_layers": list(cover_layers),
                                  "unattended_pick": unattended_pick, "region_notes": list(region_notes),
                                  "candidates_sheet": "candidates.png" if sheet_path else None, "candidates": saved,
                                  **({"stage": str(stage)} if stage else {}),
                                  **({"failed_drafts": list(failed_drafts)} if failed_drafts else {})}, indent=1) + "\n", encoding="utf-8")
    return state_p, sheet_path


def saved_whole_covers(state_ref, layers, target):
    import json
    import numpy as np

    if isinstance(state_ref, dict):
        state = state_ref
        mask = state.get("cover_mask")
    else:
        path = Path(state_ref)
        if path.is_dir():
            path /= "peel_state.json"
        if not path.is_file():
            return None
        state = json.loads(path.read_text(encoding="utf-8"))
        mask = path.parent / state["cover_mask"] if state.get("cover_mask") else None
    if names := state.get("cover_layers"):
        return names
    if mask is None:
        return None
    # Older states did not name their carriers. Reuse an exact, unique match
    # to a saved lower layer; leave ambiguous masks for the caller to name.
    cover = _as_alpha_u8(mask, (layers.height, layers.width)) >= 128
    matches = [la for la in layers.ordered()
               if la.visible and not la.extra.get("rest_only") and not la.role in ("background", "scene")
               and la.name != target and np.array_equal(la.alpha >= 128, cover)]
    if len(matches) == 1 and matches[0].z < layers.get(target).z:
        return [matches[0].name]
    return None


def _load_whole_state(state_ref):
    import json
    import layer_fill_shared

    if isinstance(state_ref, dict):
        return state_ref
    p = Path(state_ref)
    if p.is_dir():
        p = p / "peel_state.json"
    base = p.parent
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if any(not (base / c["image"]).is_file() for c in data["candidates"]):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(f"{p} is missing or was kept by an older version. Draw the drafts again with stop_at=drafts.") from None
    cands = []
    for c in data.get("candidates") or ():
        rgb = layer_fill_shared._as_rgb_u8(base / c["image"])
        notes = list(c.get("notes") or c.get("fill_issues") or [])
        entry = {"id": c["id"], "mode": c.get("mode"), "seed": c.get("seed"), **{k: c[k] for k in DRAWN_BY if c.get(k)}, "score": c.get("score"),
                 "metrics": c.get("metrics") or {}, "joined_rgb": rgb,
                 "fill_passed": c.get("fill_passed"), "fill_issues": notes, "notes": notes}
        if c.get("source_weight"):
            entry["source_weight"] = _as_alpha_u8(base / c["source_weight"], rgb.shape[:2])
        if c.get("edit_mask"):
            entry["edit_mask"] = _as_alpha_u8(base / c["edit_mask"], rgb.shape[:2])
        cands.append(entry)
    cov = layer_fill_shared._as_rgb_u8(base / data["cover_mask"])[..., 0] >= 128 if data.get("cover_mask") else None
    return {"cover_mask": cov, "candidates": cands, "unattended_pick": data.get("unattended_pick"), "region_notes": data.get("region_notes") or [],
            "candidates_sheet": str(base / data["candidates_sheet"]) if data.get("candidates_sheet") else None, "state_path": str(p),
            "stage": str(base / data.get("stage", ".")), "cover_layers": data.get("cover_layers") or [], "failed_drafts": data.get("failed_drafts") or []}


def _compose_pick(candidates: list[dict], pick, src_rgb, cover_bool, failed_drafts=()):
    import cv2
    import numpy as np
    import removal_drafts

    h, w = src_rgb.shape[:2]
    by_id = {c["id"]: c for c in candidates}
    if not by_id:
        raise ValueError("no emptied candidates available")
    places = []
    if pick is None:
        base_id = removal_drafts.without_named_only(candidates)[0]["id"]
    elif isinstance(pick, int) and 1 <= pick <= len(candidates):
        base_id = candidates[pick - 1]["id"]
    elif isinstance(pick, str):
        base_id = pick
    elif isinstance(pick, dict):
        base_id = str(pick.get("candidate") or pick.get("default") or next(iter(by_id)))
        places = list(pick.get("places") or ())
    else:
        raise ValueError(f"unsupported pick specification: {pick!r}")
    if base_id not in by_id:
        why = removal_drafts.not_drawn(base_id, failed_drafts)
        raise ValueError(f"{'candidate' if why else 'unknown candidate'} {base_id!r}{' was not drawn' if why else ''}; available: {', '.join(by_id)}{why}")

    def _sw(c):
        if c.get("source_weight") is not None:
            sw = _as_alpha_u8(c["source_weight"], (h, w))
        elif c.get("edit_mask") is not None:
            sw = (255 - _as_alpha_u8(c["edit_mask"], (h, w))).astype(np.uint8)
        else:
            sw = np.where(cover_bool, 0, 255).astype(np.uint8)
        return np.where(cover_bool, 0, sw).astype(np.uint8)

    base = by_id[base_id]
    joined = base["joined_rgb"].copy()
    sw = _sw(base)
    applied = []
    for pl in places:
        alt_id = str(pl.get("candidate") or "")
        if alt_id not in by_id:
            raise ValueError(f"unknown place candidate {alt_id!r}; available: {', '.join(by_id)}"
                             + removal_drafts.not_drawn(alt_id, failed_drafts))
        alt = by_id[alt_id]
        alt_sw = _sw(alt)
        reg = np.zeros((h, w), dtype=np.float32)
        if pl.get("mask") is not None:
            reg = _as_alpha_u8(pl["mask"], (h, w)).astype(np.float32) / 255.0
        elif pl.get("box") is not None:
            x0, y0, x1, y1 = _clamp_box(pl["box"], (h, w))
            reg[y0:y1, x0:x1] = 1.0
        else:
            raise ValueError("each entry in pick.places needs `box` or `mask`")
        f = max(3, int(pl.get("feather", 8)))
        blend = cv2.GaussianBlur(reg, (f * 2 + 1, f * 2 + 1), 0)
        blend = np.where((sw < 255) | (alt_sw < 255) | cover_bool, blend, 0.0)[..., None]
        joined = np.clip(np.rint(joined.astype(np.float32) * (1.0 - blend) + alt["joined_rgb"].astype(np.float32) * blend), 0, 255).astype(np.uint8)
        sw = np.clip(np.rint(sw.astype(np.float32) * (1.0 - blend[..., 0]) + alt_sw.astype(np.float32) * blend[..., 0]), 0, 255).astype(np.uint8)
        applied.append({"candidate": alt_id, **({"box": list(pl["box"])} if pl.get("box") is not None else {})})
    return {"id": base_id, "mode": base.get("mode"), "seed": base.get("seed"), **{k: base[k] for k in DRAWN_BY if base.get(k)}, "joined_rgb": joined,
            "source_weight": sw, "places": applied, "brought": bool(base.get("brought")), "notes": list(base.get("fill_issues") or [])}


def _layer_named(words, names):
    """The layer these words name, also with spaces or capitals ("yellow cup" for yellow_cup), or None."""
    from layer_fill_shared import _norm_label

    return words if words in names else next((n for n in names if _norm_label(n) == _norm_label(words)), None)


def _save_regions(folder, covers, groups, notes):
    """Keep what SAM 3 found before the drafts: `regions.json` with its masks. `_load_regions` gives the same values back."""
    import json
    import numpy as np
    from PIL import Image

    folder = Path(folder)
    (folder / "regions").mkdir(parents=True, exist_ok=True)

    def kept(mask, name):
        Image.fromarray(np.rint(np.asarray(mask, np.float32) * 255).astype(np.uint8)).save(folder / "regions" / f"{name}.png")
        return f"regions/{name}.png"

    rows = {key: group and [{**item, "found": kept(item["mask"], f"{key}_{i}"), "mask": None}
                            if isinstance(item, dict) and hasattr(item.get("mask"), "shape") else item for i, item in enumerate(group)]
            for key, group in groups.items()}
    path = folder / "regions.json"
    path.write_text(json.dumps({"covers": [kept(m, f"cover_{i}") for i, m in enumerate(covers)], **rows, "notes": list(notes)}, indent=1) + "\n",
                    encoding="utf-8")
    return path


def _load_regions(path, shape):
    import json
    import numpy as np

    base, data = Path(path).parent, json.loads(Path(path).read_text(encoding="utf-8"))
    mask = lambda leaf: _as_alpha_u8(base / leaf, shape)  # noqa: E731
    groups = [data[key] and [{"name": item["name"], "mask": mask(item["found"]).astype(np.float32) / 255} if isinstance(item, dict) and item.get("found") else item
                             for item in data[key]] for key in ("neighbours", "goes_too")]
    return [mask(leaf) >= 128 for leaf in data["covers"]], *groups, data["notes"]


def _whole_fill_regions(rgb, choices, names, *, find_fn, priority):
    """Resolve words and points before handing regions to the shared fill."""
    import numpy as np

    queries, groups = {}, []
    for group in choices:
        items = []
        if isinstance(group, (str, Path, dict)) or (
            isinstance(group, (list, tuple)) and len(group) in (2, 4) and all(isinstance(v, (int, float)) for v in group)
        ):
            group = [group]
        for item in group or ():
            if isinstance(item, str) and (layer := _layer_named(item, names)):
                items.append(layer)
                continue
            if isinstance(item, str) and Path(item).is_file():
                items.append(item)
                continue
            if isinstance(item, (str, list, tuple, dict)):
                spec = _as_part_spec(item)
                if not (spec.keys() & {"points", "prompt", "phrases"}) or spec.get("mask") is not None:
                    items.append(item)
                    continue
                key = f"region_{len(queries)}"
                queries[key] = spec
                name = spec.get("prompt") or " ".join(spec.get("phrases", ())) or str(spec.get("points"))
                items.append((key, name))
            else:
                items.append(item)
        groups.append(items)
    if not queries:
        return (*choices, [])
    masks = _run_segment_specs(rgb, queries, find_fn=find_fn, priority=priority)
    notes = []
    for items in groups:
        for i, item in enumerate(items):
            if not isinstance(item, tuple) or not isinstance(item[0], str) or item[0] not in queries:
                continue
            key, name = item
            hits = masks.get(key) or ()
            if not hits:
                notes.append(f"Could not find {name!r} beside the cover.")
            items[i] = {"name": name, "mask": np.maximum.reduce(hits)} if hits else None
    return (*(list(filter(lambda x: x is not None, group)) or None for group in groups), notes)


def _cover_name(spec, number):
    row = spec if isinstance(spec, dict) else {"name": str(spec)}
    return str(row.get("name") or row.get("layer") or f"cover_{number}")


OUTLINE_THING, OUTLINE_CLOSED = 128, 64          # outline.png adds them up: the thing, and what the matte must leave open


def whole_thing(
    picture,
    seen_mask,
    thing,
    tree=None,
    *,
    layers=None,
    covers=None,
    behind: str | None = None,
    belongs=None,
    neighbours=None,
    goes_too=None,
    stands_on=None,
    show_target="both",
    outline=None,
    removed_layers=(),
    matte="vitmatte_base",
    include=None,
    exclude=None,
    openings=None,
    pixel_art: bool | None = None,
    seam="auto",
    pick=None,
    places=None,
    emptied=None,
    behind_rgb=None,
    covers_note: str | None = None,
    unattended: bool = False,
    dest: str | Path | None = None,
    runner=None,
    find_fn=None,
    seed: int = 17,
    priority: int = 2,
    drafts=None,
    stop_at=None,
    regions=None,
    found=None,
    redraw=None,
):
    """Complete an occluded thing from the cover-hidden picture and the caller's chosen draft.

    `drafts`: what the caller asks of the drafts (`removal_drafts.asks`), `for` naming a cover where several come off.
    `stop_at`: end after "regions" (what SAM 3 finds before the drafts), "drafts" or "outline" (what it finds on the chosen draft).
    The next stage goes on with `regions` (regions.json), `emptied` (the saved drafts) and `found` (outline.png).
    `redraw="failed"` with `emptied`: first draw the asks whose model failed there, and add them to the saved ones."""
    import numpy as np
    import layer_fill_shared
    import layer_matte
    import pixel_layers
    import removal_drafts
    from PIL import Image

    src = layer_fill_shared._as_rgb_u8(picture)
    h, w = src.shape[:2]
    style = pixel_layers.measured(src, pixel_art)       # of the source alone: covers that come off one by one are not measured
    pixel_art = pixel_layers.handed(src, pixel_art)
    seen_u8 = _as_alpha_u8(seen_mask, (h, w))
    seen_bool = seen_u8 >= 128

    thing_d = dict(thing) if isinstance(thing, dict) else {"name": str(thing), "say": str(thing)}
    target_name = str(thing_d.get("name") or "thing")
    target_say = str(thing_d.get("say") or thing_d.get("prompt") or target_name.replace("_", " "))
    seeds = (int(seed), int(seed) + 1)
    if places and not isinstance(pick, dict):
        pick = {"candidate": pick, "places": list(places)}

    # 1. Obtain emptied candidates (saved state, supplied ground, or front-to-back fill_behind)
    state_path, sheet_path = None, None
    review_state = "not looked at" if unattended and pick is None else None
    region_notes, failed_drafts = [], []
    cum_cover = np.zeros((h, w), dtype=bool)
    if emptied is not None:
        loaded = _load_whole_state(emptied)
        cands = loaded["candidates"]
        if loaded.get("cover_mask") is not None:
            cum_cover |= np.asarray(loaded["cover_mask"], dtype=bool)
        elif thing_d.get("cover_mask") is not None:
            cum_cover |= _as_alpha_u8(thing_d["cover_mask"], (h, w)) >= 128
        state_path, sheet_path = loaded.get("state_path"), loaded.get("candidates_sheet")
        region_notes = list(loaded.get("region_notes") or ())
        failed_drafts = loaded.get("failed_drafts") or []
        if redraw is not None:
            more = layer_fill_shared.rejoin_behind(
                {"_stage_dir": loaded.get("stage") or str(Path(state_path).parent), "candidates": [], "failed_drafts": failed_drafts},
                redraw=redraw, runner=runner, priority=priority, stage=dest, thing_name=target_say, include_unfit=True)
            failed_drafts = more.get("failed_drafts") or []
            cands.extend(_materialize_candidates(more["candidates"], layer_fill_shared._as_rgb_u8(more["_source_path"]),
                                                 failed_joins=list(more.get("failed_joins") or [])))
            if dest is not None:
                state_path, sheet_path = _save_whole_state(Path(dest), cum_cover, cands, covers_note=covers_note, region_notes=region_notes,
                                                           unattended_pick=loaded.get("unattended_pick") or more.get("unattended_pick"),
                                                           cover_layers=loaded.get("cover_layers") or (), failed_drafts=failed_drafts)
                state_path = str(state_path)
            loaded["unattended_pick"] = loaded.get("unattended_pick") or more.get("unattended_pick")
        if pick is None and loaded.get("unattended_pick") in {c["id"] for c in cands}:
            pick = loaded["unattended_pick"]            # what the same call takes when it does not stop
    elif behind_rgb is not None:
        bg_img = behind_rgb["image"] if isinstance(behind_rgb, dict) else behind_rgb
        if covers:
            for cs in covers:
                cum_cover |= _resolve_cover_mask(src, cs, layers=layers, find_fn=find_fn, priority=priority)
        elif thing_d.get("cover_mask") is not None:
            cum_cover |= _as_alpha_u8(thing_d["cover_mask"], (h, w)) >= 128
        cands = [{"id": str(behind_rgb.get("proposal") or "behind_ground") if isinstance(behind_rgb, dict) else "behind_ground",
                  "joined_rgb": layer_fill_shared._as_rgb_u8(bg_img), "brought": True,
                  "edit_mask": cum_cover.astype(np.uint8) * 255}]
    else:
        cover_specs = list(covers or ())
        if not cover_specs and thing_d.get("cover_mask") is not None:
            cover_specs = [{"name": str(thing_d.get("cover_name") or "foreground cover"), "mask": thing_d["cover_mask"], "belongs": belongs, "behind": behind or target_say}]
        cur_rgb = src.copy()
        cands = []
        peeled_layers = []
        elements = None
        fill_neighbours, fill_goes = neighbours, goes_too
        if layers is not None and (neighbours or goes_too):
            names = set(layers.names())
            named_regions = {_layer_named(item, names) for group in (neighbours, goes_too) for item in (group or ())
                             if isinstance(item, str)}
            elements = [{"name": la.name, "mask": la.alpha, "role": "scene" if la.role == "background" else la.role}
                        for la in layers.ordered() if la.visible and not la.extra.get("rest_only")
                        and (la.name not in {target_name, *removed_layers} and la.role not in ("background", "scene")
                             or la.name in named_regions)]
            if regions is None:
                fill_neighbours, fill_goes, region_notes = _whole_fill_regions(
                    src, (neighbours, goes_too), names, find_fn=find_fn, priority=priority)
        if regions is not None:
            cover_masks, fill_neighbours, fill_goes, region_notes = _load_regions(regions, (h, w))
            if len(cover_masks) != len(cover_specs):
                raise ValueError("These regions were found for other covers. Find them again with stop_at=regions.")
        else:                                           # all searches come before the first draft, so the two models take one turn each
            cover_masks = [_resolve_cover_mask(src, cs, layers=layers, find_fn=find_fn, priority=priority) for cs in cover_specs]
        if stop_at == "regions":
            path = _save_regions(dest, cover_masks, {"neighbours": fill_neighbours, "goes_too": fill_goes}, region_notes)
            return {"status": "regions", "accepted": False, "regions": str(path), "notes": region_notes}
        called = [_cover_name(cs, i) for i, cs in enumerate(cover_specs)]
        if drafts:
            removal_drafts.of(drafts, None, called)     # says before any drawing what it cannot place
        for idx_c, cs in enumerate(cover_specs):
            cm = cover_masks[idx_c]
            if not cm.any():
                continue
            cum_cover |= cm
            c_dict = cs if isinstance(cs, dict) else {"name": str(cs)}
            cname = called[idx_c]
            peeled_layers.extend(n for n in (cname, *(c_dict.get("layers") or ()))
                                 if n in removed_layers and n not in peeled_layers)
            if c_dict.get("behind_rgb") is not None:
                cur_rgb = layer_fill_shared._as_rgb_u8(c_dict["behind_rgb"])
                cands = [{"id": f"ground_{idx_c}", "joined_rgb": cur_rgb, "brought": True, "edit_mask": cum_cover.astype(np.uint8) * 255}]
                continue
            step_dest = (Path(dest) / f"choose_step_{idx_c}_{cname}") if (dest is not None and len(cover_specs) >= 2) else (Path(dest) if dest is not None else None)
            fill = layer_fill_shared.fill_behind(
                cur_rgb, cm, cname,
                belongs=c_dict.get("belongs", belongs),
                behind=c_dict.get("behind", behind or target_say),
                neighbours=fill_neighbours, goes_too=fill_goes, stands_on=stands_on,
                show_target=show_target, elements=elements, pixel_art=pixel_art,
                seeds=seeds, runner=runner, priority=priority,
                stage=step_dest, unattended=unattended,
                drafts=removal_drafts.of(drafts, cname, called) if drafts else None,
            )
            failed_drafts = list(fill.get("failed_drafts") or [])
            cands = _materialize_candidates(
                list(fill.get("candidates") or []), cur_rgb, failed_joins=list(fill.get("failed_joins") or [])
            )
            if not cands and fill.get("image") is not None:
                cands = [{"id": str(fill.get("proposal") or "fill_1"), "joined_rgb": layer_fill_shared._as_rgb_u8(fill["image"]), "edit_mask": fill.get("mask")}]
            last = idx_c == len(cover_specs) - 1        # only there can `redraw` go on from drafts that all failed
            if step_dest is not None and (cands or failed_drafts and last):
                kept = dict(covers_note=covers_note, cover_layers=peeled_layers, region_notes=region_notes,
                            unattended_pick=fill.get("unattended_pick") or (cands[0]["id"] if cands else None), failed_drafts=failed_drafts)
                sp_p, sh_p = _save_whole_state(step_dest, cum_cover, cands, **kept)
                if step_dest != Path(dest):             # the last cover's drafts also lie where a single cover's do
                    sp_p, sh_p = _save_whole_state(Path(dest), cum_cover, cands, stage=step_dest.name, **kept)
                state_path, sheet_path = str(sp_p), sh_p
            step_pick = c_dict.get("pick") if idx_c < len(cover_specs) - 1 else pick
            if fill.get("status") == "choose" and step_pick is None and not unattended and cands:
                return {
                    "status": "choose", "accepted": False, "reason": None,
                    "step": idx_c, "cover": cname,
                    "sheet": sheet_path or (str(fill.get("sheet")) if fill.get("sheet") else None),
                    "candidates_sheet": sheet_path or (str(fill.get("sheet")) if fill.get("sheet") else None),
                    "peel_state": state_path,
                    "candidates": [c["id"] for c in cands],
                    "unattended_pick": fill.get("unattended_pick") or cands[0]["id"],
                }
            if not cands:
                if last and failed_drafts:
                    break
                return {"status": "not_done", "accepted": False, "reason": fill.get("reason") or f"no candidates when removing {cname}"}
            if idx_c < len(cover_specs) - 1:
                chosen = _compose_pick(cands, step_pick or fill.get("unattended_pick"), cur_rgb, cm, failed_drafts)
                cur_rgb = chosen["joined_rgb"]
            elif pick is None and unattended:
                pick = fill.get("unattended_pick") or cands[0]["id"]
                review_state = "not looked at"

    if not cands and failed_drafts and cum_cover.any():
        return {"status": "choose" if stop_at == "drafts" else "not_done", "accepted": False, "reason": "no draft was drawn", "peel_state": state_path,
                "failed_drafts": failed_drafts, "notes": region_notes}
    if not cands or not cum_cover.any():
        return {"status": "not_done", "accepted": False, "reason": "no cover mask or emptied candidate available"}
    if stop_at == "drafts":
        return {"status": "choose", "accepted": False, "candidates_sheet": sheet_path, "peel_state": state_path,
                "candidates": [c["id"] for c in cands], "unattended_pick": pick, "notes": region_notes, "failed_drafts": failed_drafts}

    picked = _compose_pick(cands, pick, src, cum_cover, failed_drafts)
    joined_rgb = picked["joined_rgb"]
    shown, shaded = src, None
    if layers is not None and removed_layers:
        shown, shaded = _shade_off(layers, src, joined_rgb, set(removed_layers), cum_cover)
    prepared = connected_whole_plate(shown, joined_rgb, cum_cover, None if shaded is None else ~shaded,
                                     soft=thing_d.get("soft_cover"), seam=seam, pixel_art=style or False, joined=not picked.get("brought"))
    finder_rgb = prepared["out_rgb"]

    def connected_result(alpha, alpha_source, notes=(), found=None):
        snap = ask = None
        if style:                                       # its paint is whole cells already, and so is its outline: no soft rim to unmix
            grid = pixel_layers.Cells(style, (h, w))
            kept = grid.most(alpha / 255.0)
            if found is not None:
                at = np.ix_(grid.ys, grid.xs)
                light, ask = (grid.spread(k) for k in pixel_layers.light_parts(kept[at], grid.most(found)[at], grid.colours(finder_rgb)))
                kept |= light
            alpha = kept * np.uint8(255)
            snap = {"applied": True, "grid_size": style["grid_size"], "grid_offset": style["grid_offset"],
                    **({"cell": style["cell"]} if style.get("cell") else {})}
            rgba = np.dstack((finder_rgb, alpha))
            rgba[alpha == 0, :3] = 0
        else:
            rgba = _whole_rim_colours(finder_rgb, alpha, prepared, layers, target_name, removed_layers)
        if dest is not None:
            Path(dest).mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgba).save(Path(dest) / "learned_matte.png")
        return {"accepted": True, "status": "ok", "connected": True, "candidate_id": picked["id"],
                "candidates": [c["id"] for c in cands], "candidates_sheet": sheet_path, "peel_state": state_path,
                "full_rgba": rgba, "draft_rgb": joined_rgb, "cover_mask": cum_cover & (alpha > 0),
                "prepared": prepared, "asked": ask,
                "review_state": review_state,
                "facts": {"candidate_seed": picked.get("seed"), **{f"candidate_{k}": picked[k] for k in DRAWN_BY if picked.get(k)}, "candidate_mode": picked.get("mode"),
                          "candidate_notes": [{"id": c["id"], "notes": list(c.get("notes") or c.get("fill_issues") or ()),
                                               "metrics": _candidate_metrics(c)} for c in cands],
                          "pixel_art_snap": snap,
                          "places": picked.get("places") or None,
                          "matte": {"requested": matte, "used": alpha_source},
                          "notes": [*region_notes, *picked.get("notes", ()), *removal_drafts.size_notes([picked]),
                                    *removal_drafts.failed_notes(failed_drafts), *(notes or ())],
                          "reused_emptied": emptied is not None,
                          "reused_ground": behind_rgb is not None and emptied is None}}

    alpha_given = _as_alpha_u8(outline, (h, w)) if outline is not None else None
    if outline is not None and np.asarray(outline).shape != (h, w):
        raise ValueError("the saved outline must use the draft canvas")
    if alpha_given is not None and not (include or exclude or openings):
        if not alpha_given.any():
            return {"status": "not_done", "accepted": False, "reason": "the supplied draft outline is empty"}
        return connected_result(alpha_given, "supplied")

    def matted(finder_bool, closed):
        import tempfile

        if pixel_layers.said(pixel_art):
            return connected_result(np.where(finder_bool & ~closed, 255, 0).astype(np.uint8), "hard")
        guide = layer_matte.make_trimap(finder_bool, layer_matte.band_radius(h, w))
        guide[closed] = 0
        target = {"name": target_name, "role": "element", "mask": finder_bool.astype(np.float32), "trimap": guide}
        if dest is not None:
            Path(dest).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="whole-matte-", dir=dest) as stage:
            report = layer_matte.refine([(finder_rgb, [target])], engine=matte, workdir=stage,
                                        priority=priority, clean_haze=False)[0]
        alpha = np.rint(target["alpha"] * 255).astype(np.uint8)
        alpha[closed] = 0
        if not alpha.any():
            return {"status": "not_done", "accepted": False, "reason": "the learned matte was empty"}
        return connected_result(alpha, target.get("matte", {}).get("alpha_source", matte), report.get("warnings", ()), finder_bool & ~closed)

    if found is not None:
        levels = np.asarray(Image.open(found).convert("L"))
        if levels.shape != (h, w):
            raise ValueError("the found outline must use the draft canvas")
        return matted((levels & OUTLINE_THING) > 0, (levels & OUTLINE_CLOSED) > 0)

    specs = {"target": _as_part_spec(target_say)} if alpha_given is None else {}
    nb_keys, inc_keys, exc_keys, open_keys = [], [], [], []
    def _add_items(items, prefix, bucket):
        if items is None:
            return
        if isinstance(items, (str, Path)) or hasattr(items, "shape") or isinstance(items, dict) or (
            isinstance(items, (list, tuple)) and len(items) in (2, 4) and all(isinstance(v, (int, float)) for v in items)
        ):
            items = [items]
        for i, it in enumerate(items):
            k = f"{prefix}_{i}"
            specs[k] = {"mask": it} if (hasattr(it, "shape") or (isinstance(it, (str, Path)) and Path(it).is_file())) else _as_part_spec(it)
            bucket.append(k)

    if alpha_given is None:
        _add_items(neighbours, "nb", nb_keys)
    _add_items(include, "inc", inc_keys)
    _add_items(exclude, "exc", exc_keys)
    _add_items(openings, "open", open_keys)

    got = _run_segment_specs(finder_rgb, specs, find_fn=find_fn, priority=priority, instances=True)
    # The finds that are the thing seen before; one of which nothing was seen is the first find
    t_soft = np.zeros((h, w), dtype=np.float32)
    t_list = got.get("target") or []
    shown_before = ~cum_cover if thing_d.get("soft_cover") is None else ~(cum_cover | thing_d["soft_cover"])
    was_seen = seen_bool & shown_before
    for m in _met(t_list, was_seen, shown_before) if was_seen.any() else t_list[:1]:
        t_soft = np.maximum(t_soft, m)
    t_pre = t_soft >= 0.5
    t_area = int(t_pre.sum())

    nb_soft = np.zeros((h, w), dtype=np.float32)
    for k in nb_keys:
        pm = np.zeros((h, w), dtype=np.float32)
        for m in got.get(k) or ():
            pm = np.maximum(pm, m)
        if t_area >= 24 and float(((pm >= 0.5) & t_pre).sum()) / t_area >= 0.75:
            continue
        nb_soft = np.maximum(nb_soft, pm)
    nb_bool = (nb_soft >= 0.5) & ((nb_soft >= t_soft) | (t_soft < 0.75))

    inc_soft = np.zeros((h, w), dtype=np.float32)
    for k in inc_keys:
        for m in got.get(k) or ():
            inc_soft = np.maximum(inc_soft, m)
    exc_bool = np.zeros((h, w), dtype=bool)
    for k in exc_keys:
        for m in got.get(k) or ():
            exc_bool |= m >= 0.5
    open_bool = np.zeros((h, w), dtype=bool)
    for k in open_keys:
        for m in got.get(k) or ():
            open_bool |= m >= 0.5

    for stay in thing_d.get("stays") or ():      # what stays on is no paint of the target while the emptied picture shows it
        stay = np.asarray(stay, dtype=bool) & ~seen_bool
        inside = stay & cum_cover
        if inside.any() and np.median(np.abs(joined_rgb[inside].astype(np.int16) - src[inside][:, :3]).max(axis=1)) > 24:
            stay &= ~cum_cover
        exc_bool |= stay

    if alpha_given is not None:
        alpha = np.maximum(alpha_given, np.rint(inc_soft * 255).astype(np.uint8))
        alpha[open_bool | exc_bool] = 0
        if not alpha.any():
            return {"status": "not_done", "accepted": False, "reason": "the supplied outline is empty after region edits"}
        return connected_result(alpha, "supplied")

    finder_bool = ((t_soft >= 0.5) & ~nb_bool & ~exc_bool) | ((inc_soft >= 0.5) & ~exc_bool)
    if finder_bool.any():
        closed = open_bool | exc_bool
        if stop_at == "outline":
            path = Path(dest) / "outline.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((finder_bool * OUTLINE_THING + closed * OUTLINE_CLOSED).astype(np.uint8)).save(path)
            return {"status": "outline", "accepted": False, "outline": str(path), "candidate_id": picked["id"], "review_state": review_state,
                    "candidates_sheet": sheet_path, "peel_state": state_path}
        return matted(finder_bool, closed)
    return {"status": "not_done", "accepted": False, "reason": "no find in the emptied picture is the thing seen before" if t_list and not t_area
            else "finder returned no target mask",
            "candidates": [c["id"] for c in cands], "candidates_sheet": sheet_path, "peel_state": state_path}
