"""Things named or corrected in the middle of the rounds: what came into view behind a lifted thing, a better outline, another order.

Works on the state of a saved round (`layer_saves`) before the next one is drawn. The things still standing and the plan of the rounds
that follow change. The lifted layers, their paint and what was drawn stay as they are."""
from __future__ import annotations

import copy
from pathlib import Path

LYING = ("shadow", "reflection")
SIGNS = ("person", "worn", "beneath", "beneath_say", "hand", "gripped", "parent")      # what `layer_signs` tells of a thing
NEW_PX = 20                                             # a find of fewer pixels is no thing
UNCOVERED = .1                                          # least share of a find that a round laid bare, for it to have come into view
KINDS = ("pipe", "post", "pole", "beam", "rope", "cable", "bucket", "shelf", "panel", "metal part")     # beside the finder's own list, for what stood behind something


def _named_in(change):
    """The things a change is about."""
    for verb in ("join", "drop", "front", "split", "set"):
        if verb in change:
            value = change[verb]
            return list(value) if isinstance(value, (list, tuple)) else [value]
    return []


def _made_by(change):
    """The names a change gives."""
    out = [change[k] for k in ("add", "name") if isinstance(change.get(k), str)]
    return out + [p if isinstance(p, str) else p.get("name") for p in change.get("into") or ()]


def refuse(state, resume, elements=(), changes=()):
    """Stop with a sentence where something is asked of a thing that has been lifted, or a new thing has a name in use. Needs no picture."""
    left = {r["name"] for r in state["left"]}
    parts = {p["name"] for p in state["tree"].get("parts") or ()}
    root, rounds = state.get("root") or {}, {n: f["round"] for f in state["facts"] for n in f["lifted"]}
    gone = {s["name"] for s in state["stack"]} - left
    here = Path(resume)

    def lifted(name):
        number = rounds.get(name) or rounds.get(root.get(name))
        before = f"{here.with_name(f'{number - 1:02d}.json')}, the checkpoint before that round" if number else "the checkpoint before it left"
        return f"{name} was lifted{f' in round {number}' if number else ''} and its layer is finished, so it stays as it is. To change it, resume {before}"

    made = {name for change in changes or () for name in _made_by(change)}
    for item in elements or ():
        num = item.get("number") if isinstance(item, dict) else None
        if num is not None and (not isinstance(num, int) or isinstance(num, bool) or num < 1):
            raise ValueError("elements: 'number' must be a positive integer")
        name = item.get("name") if isinstance(item, dict) else None
        if name and name in made:
            raise ValueError(f"The name {name} is given twice. Each new thing needs a name of its own")
        made.add(name)
        if name in left:
            raise ValueError(f'{name} still stands in the picture. To have it found better, give changes such as {{"set": "{name}", "find": {{"words": "what it looks like", '
                             '"box": [40, 60, 90, 400]}}. For another thing choose another name')
        if name in gone or name in parts:
            raise ValueError(f"{lifted(name)}. For another thing choose another name" if name in gone else f"The name {name} is in use. Choose another one")
        on = item.get("part_of") if isinstance(item, dict) else None
        if isinstance(on, str) and on in gone:
            raise ValueError(f"{name or on}: {lifted(on)}, so a part of it cannot be lifted from the picture before it")
    made = set()
    for change in changes or ():
        for name in _named_in(change):
            if name is None:
                raise ValueError("With resume, changes are about single things that still stand: leave out the entry for the whole tree")
            if name in gone and name not in made:
                raise ValueError(f"{lifted(name)} with this change")
        for name in _made_by(change):
            if name in gone:
                raise ValueError(f"The name {name} belongs to a lifted layer. Choose another one")
            made.add(name)


def tried(state, changes, resolve):
    """Make the changes on the names alone, as the plan does: an unknown thing, a mask file that does not fit or orders in a circle stop here."""
    import layer_steps

    left = {r["name"] for r in state["left"]}
    tree, _, _ = layer_steps.apply_round_changes(state["tree"], [*state["left"], *(r for r in state["rows"] if r["name"] not in left)], changes, resolve, find=True)
    for part in tree.get("parts") or ():
        spec = part.get("find")
        if isinstance(spec, dict) and spec.get("points"):
            raise ValueError(f"{part['name']}: with resume, `points` in `find` cannot be used (missing `box` or `mask`). Give `find.box` or a `mask` file")


def _overlap_score(finding, mask):
    """Mask IoU between `mask` and `finding` (falling back to box IoU when a legacy finding has no stored mask)."""
    import numpy as np
    import layer_matte
    import layer_own

    m = np.asarray(mask, bool)
    if isinstance(finding.get("mask"), str) and finding["mask"]:
        try:
            (x0, y0, x1, y1), local = layer_matte.gap_local_mask(finding, m.shape)
        except ValueError:
            return 0.0
        inter = int(np.count_nonzero(m[y0:y1, x0:x1] & local))
        if not inter:
            return 0.0
        union = int(np.count_nonzero(m)) + int(np.count_nonzero(local)) - inter
        return inter / union if union else 0.0
    at = finding.get("at")
    if not at:
        return 0.0
    other = layer_own.box(m)
    both = max(0, min(at[2], other[2]) - max(at[0], other[0])) * max(0, min(at[3], other[3]) - max(at[1], other[1]))
    union = (at[2] - at[0]) * (at[3] - at[1]) + (other[2] - other[0]) * (other[3] - other[1]) - both
    return both / union if union > 0 else 0.0


def _close_findings(facts, round_number, fresh_rows, given_numbers):
    """Close at most one open finding per newly named thing: by the finding's own number when the caller gave it,
    otherwise by the best mask overlap (> 0.5 IoU), and never two at once."""
    with_new = [f for f in facts if f.get("new")]
    ordered = [f for f in with_new if f.get("round") == round_number] + [f for f in reversed(with_new) if f.get("round") != round_number]
    numbered = [r for r in fresh_rows if r["name"] in given_numbers]
    by_overlap = [r for r in fresh_rows if r["name"] not in given_numbers]
    for r in numbered:
        wanted = given_numbers[r["name"]]
        hit = next((t for f in ordered for t in f["new"]["things"] if not t.get("named") and t.get("number") == wanted), None)
        if hit is not None:
            hit["named"] = r["name"]
    for r in by_overlap:
        best, best_score = None, 0.5
        for f in ordered:
            for t in f["new"]["things"]:
                if t.get("named"):
                    continue
                score = _overlap_score(t, r["mask"])
                if score > best_score:
                    best, best_score = t, score
        if best is not None:
            best["named"] = r["name"]


def _paint(made, shape):
    """The number of the drawing that painted each pixel still in the picture, 0 where the source shows."""
    import numpy as np

    out = np.zeros(shape, np.uint16 if any(m.dtype != np.uint8 for m in made.values()) else np.uint8)
    for m in made.values():
        np.maximum(out, m, out=out)
    return out


def _changed(state, changes, apply):
    """(tree, standing rows, lying rows and those of the source, names whose outline is new, [what is still to be looked for])."""
    import numpy as np

    left = {r["name"] for r in state["left"]}
    others = [r for r in state["rows"] if r["name"] not in left]
    tree, rows, told = apply(state["tree"], [*state["left"], *others], changes)
    parts, was = {p["name"]: p for p in tree["parts"]}, {r["name"]: r["mask"] for r in state["left"]}
    kept = {r["name"] for r in others}
    rows = [dict(r, mask=np.asarray(r["mask"]) > .5) for r in rows]
    standing = [r for r in rows if r["name"] not in kept]
    fresh = {r["name"] for r in standing if r["name"] not in was or not np.array_equal(r["mask"], was[r["name"]])}
    asked, have = [], {r["name"] for r in standing}
    pieces = {p if isinstance(p, str) else p["name"] for c in changes if "split" in c for p in c["into"]}
    for name, part in parts.items():
        spec = part.pop("find", None)
        if spec is None and not (name in pieces and name not in have):
            continue
        spec = spec or {}
        if spec.get("points"):
            raise ValueError(f"{name}: with resume, `points` in `find` cannot be used (missing `box` or `mask`). Give `find.box` or a `mask` file")
        asked.append({"name": name, "say": spec.get("words") or part.get("word") or part.get("say") or name.replace("_", " "),
                      **({"at": [int(v) for v in spec["box"]]} if spec.get("box") else {}),
                      **{k: part[k] for k in ("role", "stratum") if part.get(k) and part[k] != "none"}})
    for r in standing:                                  # a new name or a better word is told to the painter too
        word = parts[r["name"]].get("word")
        if word and word != r.get("word"):
            r["word"], r["words"] = word, {word: 1.0}
    return tree, standing, [r for r in rows if r["name"] in kept], fresh, asked, told


def _found(now, standing, asked, empty, depth, look):
    """(rows of the things that were looked for, their shadows, signs of the finder, dropped finds)."""
    import numpy as np
    import layer_discover
    import layer_own
    import layer_signs

    words, beneath = layer_discover.asked(asked, only=True), layer_signs.said_beneath(asked)
    finds, signs = layer_signs.split(look(now, layer_signs.asked(words, beneath)), beneath)
    finds = layer_own.placed_only(finds, now.shape[:2])
    # What stands is told as it is known, so that a new thing takes only what is its own, also on both sides of a cover.
    known = {f"standing thing {k}": r for k, r in enumerate(standing) if r.get("role") != "scene"}
    finds += [{"word": w, "source": "caller", "role": r.get("role") or "object", "role_source": "caller", "score": 1.0, "name": r["name"],
               "mask": r["mask"].astype(np.float32)} for w, r in known.items()]
    rows, _, dropped = layer_own.settle(now, [*finds, layer_discover._rest(finds, now.shape[:2])], depth, empty)
    new, same = [], {}
    for r in rows:
        if r["word"] in known or r["source"] != "caller":
            same.update({w: known[r["word"]]["name"] for w in r["words"] if r["word"] in known and w not in known})
            continue
        for k in ("whole", "soft", "shown", "surface", "part_of", "roles", "said"):
            r.pop(k, None)
        new.append(dict(r, role=r.get("role") or "object", role_source=r.get("role_source") or "default"))
    answers = layer_discover._answers(asked, new, dropped)
    for a in answers:
        if not a["rows"] and a["word"] in same:
            a["why"] = f"it is {same[a['word']]}, which stands already"
    return [r for r in new if r["role"] not in LYING], [r for r in new if r["role"] in LYING], signs, answers


def _owned(rows, fresh, empty):
    """Every pixel belongs to one standing thing: to a new outline first, and what nobody has to the ground nearest to it."""
    import numpy as np
    import layer_rounds

    shape = rows[0]["mask"].shape
    taken = np.zeros(shape, bool)
    for r in sorted((r for r in rows if r["name"] in fresh), key=lambda r: r.get("role") == "scene"):
        r["mask"] = r["mask"] & ~taken
        taken |= r["mask"]
    for r in rows:
        if r["name"] not in fresh:
            r["mask"] = r["mask"] & ~taken
            taken = taken | r["mask"]
    bare = ~taken if empty is None else ~taken & ~empty
    if bare.any():
        ground = [r for r in rows if r.get("role") == "scene"] or rows
        owner = layer_rounds._share_out([r["mask"] for r in ground], shape, bare)
        for k, r in enumerate(ground):
            r["mask"] = r["mask"] | bare & (owner == k)


def _ordered(now, rows, tree, fresh, depth):
    """`rows` back to front with the new ones in their place, and the orders of each pair with a new one in it. The others stay."""
    import layer_order

    told = [o for o in tree.get("orders") or () if o.get("by") == "caller"]
    _, found = layer_order.resolve(now, [dict(r) for r in rows], {"parts": copy.deepcopy(tree["parts"]), "orders": told, "questions": []}, depth, divide=False)
    new = lambda a, b: bool({a, b} & fresh)  # noqa: E731
    tree["orders"] = [o for o in tree.get("orders") or () if o.get("by") == "caller" or not new(o["front"], o["behind"])]
    tree["orders"] += [o for o in found["orders"] if o.get("by") != "caller" and new(o["front"], o["behind"])]
    over, parts = {p["name"]: p.get("over") or [] for p in found["parts"]}, {p["name"]: p for p in tree["parts"]}
    for r in rows:
        part = parts[r["name"]]
        part["over"] = sorted({*(n for n in part.get("over") or () if not new(n, r["name"])), *(n for n in over.get(r["name"], ()) if new(n, r["name"]))})
    last = max([0, *(u.get("number") or 0 for u in (*(tree.get("unsure_orders") or ()), *(tree.get("questions") or ())))])
    for key, pair in (("unsure_orders", lambda u: (u["a"], u["b"])), ("questions", lambda q: q["about"])):
        tree[key] = [u for u in tree.get(key) or () if key == "questions" and u.get("why") != "order" or not new(*pair(u)[:2])]
        for u in found[key]:
            if key == "questions" and u.get("why") != "order" or not new(*pair(u)[:2]):
                continue
            tree[key].append({**u, "number": last + u["number"], **({"ask": u["ask"].replace(f"#{u['number']}:", f"#{last + u['number']}:")} if "ask" in u else {})})
    out = [r for r in rows if r["name"] not in fresh]
    for r in (r for r in rows if r["name"] in fresh):
        behind = {o["behind"] for o in tree["orders"] if o["front"] == r["name"]}
        out.insert(max((i + 1 for i, q in enumerate(out) if q["name"] in behind or q.get("role") == "scene"), default=0), r)
    return out


def _planned(state, number, left, tree, wanted):
    """(plan, budget): the rounds so far, and those that follow planned anew. The budget grows only where a wanted thing found no round."""
    import layer_rounds

    old, budget = state["todo"], state["budget"]
    root, room = layer_rounds._roots(left, tree), budget if not number else max(1, budget - number)
    scene = {r["name"] for r in left if layer_rounds._is_scene(r, {p["name"]: p for p in tree["parts"]})}
    need = {root[n] for n in wanted if n in root} | {n for names in old["rounds"][number:] for n in names if n in root}
    need, new = ({n for n in some if root.get(n) == n and n not in scene} for some in (need, {root[n] for n in wanted if n in root}))
    while True:
        more = layer_rounds.plan(left, tree, room)
        lifted = {n for names in more["rounds"] for n in names}
        if budget == 1 and not number or room >= number + 99 or need <= lifted and not any(new & set(e) for e in more["short"]):
            break
        room += 1
    gone = {n for names in old["rounds"][:number] for n in names}
    drafts, waits = dict(old.get("drafts") or {}), (state["tree"].get("waiting") or {}).get("round")
    if waits and waits not in drafts:                   # its drawings are there already: they keep their turn, so that answers to them hold
        alone = layer_rounds._on_carrier(state["left"], state["tree"])
        drafts[waits] = {n: n in alone for n in old["rounds"][waits - 1]}
    return {**more, **({"drafts": drafts} if drafts else {}), "rounds": [*old["rounds"][:number], *more["rounds"]],
            "slivers": sorted({tuple(e) for e in more["slivers"]} | {tuple(e) for e in old["slivers"] if e[0] in gone})}, max(budget, number + room if number else room)


def into(state, number, elements=(), changes=(), *, look=None, depth=None, apply=None):
    """(state, report) of saved round `number` with `elements` looked for in its emptied picture and `changes` made to what still stands.

    `look(picture, words)`: the finder, as `layer_discover.look_for` gives its finds. `depth(picture)`: a depth map or None. `apply`: `layer_steps.apply_round_changes`
    with its files read. `state` itself is not changed. `report["things"]` says of each new thing what of it the source shows and what is paint."""
    import numpy as np
    import layer_discover
    import layer_leftovers
    import layer_own
    import layer_rounds
    import layer_signs
    import layer_steps

    now, src, elements = state["now"], state["source"], list(elements or ())
    shape = now.shape[:2]
    empty = src[..., 3] == 0 if src.shape[2] == 4 and (src[..., 3] == 0).any() else None
    paint = _paint(state["made"], shape)
    tree, told, asked, fresh = copy.deepcopy(state["tree"]), [], [], set()
    left = [dict(r, mask=np.asarray(r["mask"], bool)) for r in state["left"]]
    held = [r for r in state["rows"] if r["name"] not in {q["name"] for q in left}]
    if changes:
        tree, left, held, fresh, asked, told = _changed({**state, "left": left, "tree": tree}, changes, apply)
    before, signs, answers, lying = {r["name"]: r for r in left}, None, [], []
    if elements or asked:
        measured = depth(now) if depth else None
        measured = np.full(shape, .5, np.float32) if measured is None else measured
        again = {a["name"] for a in asked}
        new, lying, signs, answers = _found(now, [r for r in left if r["name"] not in again], [*elements, *asked], empty, measured, look)
        used = {p["name"] for p in tree["parts"]} | {r["name"] for r in left}
        names = {r["name"] for r in new}
        if lost := [n for n in again if n not in names and n not in before]:
            raise ValueError(f"changes: nothing was found for {', '.join(lost)}. Give a mask file, or another box and words")
        for r in (*new, *lying):
            if r["name"] not in again and r["name"] in used:
                was, r["name"] = r["name"], layer_rounds._free(r["name"], used)
                for a in answers:
                    a["rows"] = [r["name"] if n == was else n for n in a["rows"]]
            used.add(r["name"])
        for r in new:
            if old := before.get(r["name"]):            # a thing found anew keeps what was known of it
                old.update(mask=r["mask"], word=r["word"], words=r["words"], score=r["score"])
            else:
                left.append(r)
            fresh.add(r["name"])
        for n in again - names:
            told.append(f"{n} was not found better, so its outline stays")
        tree["words"] = [*(w for w in tree.get("words") or () if w.get("name") not in again), *answers]
    else:
        measured = depth(now) if depth and fresh else None
        measured = np.full(shape, .5, np.float32) if measured is None else measured
    if not left:
        raise ValueError(f"Nothing stands in the picture after round {number}, so nothing can be added there")
    was_masks = {r["name"]: r["mask"] for r in state["left"]}
    _owned(left, fresh, empty)
    gone = [r["name"] for r in left if not r["mask"].any()]
    if hidden := [n for n in gone if before.get(n, {}).get("role") != "scene"]:
        told.append(f"{', '.join(hidden)} held nothing but what is named anew, so it is no thing of its own any more")
    left = [layer_leftovers._updated(r, r["mask"], measured) if r["name"] in fresh or not np.array_equal(r["mask"], was_masks.get(r["name"])) else r
            for r in left if r["name"] not in gone]
    for r in left:
        r.pop("whole", None)
    fresh -= set(gone)
    parts = {p["name"]: p for p in tree["parts"] if p["name"] not in gone}
    tree["orders"] = [o for o in tree.get("orders") or () if o["front"] not in gone and o["behind"] not in gone]
    for r in left:
        part = parts.setdefault(r["name"], {"name": r["name"], "parent": r.get("parent"), "over": [], "stratum": r.get("stratum"), "stratum_of": None})
        if r["name"] in fresh:
            part.update({k: r[k] for k in ("role", "depth", "area", "word", "part", "stratum", "beneath_say") if r.get(k)}, box=[int(v) for v in r["box"]])
            if r.get("role") != "scene":
                r["source"] = part["found"] = "caller"
    tree["parts"] = list(parts.values())
    if fresh:
        left = _ordered(now, left, tree, fresh, measured)
    if signs is not None:                               # who wears or holds the new things; what is known of the others stays
        seen, told_tree = [dict(r) for r in left], copy.deepcopy(tree)
        layer_signs.note(now, seen, told_tree, layer_signs.laid(signs, (0, 0, *shape[::-1]), shape))
        by, noted = {r["name"]: r for r in seen}, {p["name"]: p for p in told_tree["parts"]}
        parts = {p["name"]: p for p in tree["parts"]}
        for r in left:
            if r["name"] in fresh:
                for k in SIGNS:
                    r.update({k: by[r["name"]][k]} if by[r["name"]].get(k) is not None else {})
                    parts[r["name"]].update({k: noted[r["name"]][k]} if noted[r["name"]].get(k) is not None else {})
                if covered := [o for o in noted[r["name"]].get("open") or () if o.get("check") == "covered"]:
                    parts[r["name"]]["open"] = [*(parts[r["name"]].get("open") or ()), *covered]
    told += layer_steps.carry(elements, left, tree) if elements else []
    if elements:
        import layer_things

        told += layer_things.hang(elements, left, tree)
    parts = {p["name"]: p for p in tree["parts"]}
    for r in left:
        if r["name"] in fresh:
            r.setdefault("source", "caller")
            said = layer_discover.in_words({**r, "word": r.get("word") or r["name"].replace("_", " "), "depth": r.get("depth") or [0, 1]}, left, tree, shape[::-1])
            r["say"] = parts[r["name"]]["say"] = said
    for r in lying:
        r["on"] = max(left, key=lambda q: np.count_nonzero(q["mask"] & (r["mask"] > .5)))["name"]
        tree["parts"].append({"name": r["name"], "parent": None, "role": r["role"], "of": r.get("of"), "on": r["on"], "depth": r["depth"], "over": [], "found": "caller"})
    todo, budget = _planned(state, number, left, tree, fresh)
    made = {r["name"]: np.where(r["mask"], paint, 0).astype(paint.dtype) for r in left if (r["mask"] & (paint > 0)).any()}
    known = {r["name"]: r for r in state["rows"]}
    rows = [dict(known[r["name"]]) if r["name"] in known and r["name"] not in fresh else dict(r, mask=r["mask"] & (paint == 0))
            for r in left if r["name"] in known or (r["mask"] & (paint == 0)).any()]
    things, facts = [], [dict(f, new={**f["new"], "things": [dict(t) for t in f["new"]["things"]]}) if f.get("new") else f for f in state["facts"]]
    given_numbers = {}
    for item in elements or ():
        if isinstance(item, dict) and isinstance(item.get("number"), int) and not isinstance(item.get("number"), bool):
            key = item.get("name") or (item.get("say").strip().replace(" ", "_") if isinstance(item.get("say"), str) and item.get("say").strip() else None)
            if key:
                given_numbers[key] = item["number"]
    for change in changes or ():
        if isinstance(change, dict) and isinstance(change.get("add"), str) and isinstance(change.get("number"), int) and not isinstance(change.get("number"), bool):
            given_numbers[change["add"]] = change["number"]
    _close_findings(facts, number, [r for r in left if r["name"] in fresh], given_numbers)
    for r in left:
        if r["name"] not in fresh:
            continue
        root = layer_rounds._roots(left, tree)[r["name"]]
        painted = int(np.count_nonzero(r["mask"] & (paint > 0)))
        pairs = [(o["front"], o["behind"]) for o in tree["orders"] if r["name"] in (o["front"], o["behind"])]
        things.append({"name": r["name"], "say": r.get("word"), "at": [int(v) for v in layer_own.box(r["mask"])], "seen": int(r["mask"].sum()) - painted, "painted": painted,
                       "covered_by": sorted({a for a, _ in pairs} - {r["name"]}), "covers": sorted({b for _, b in pairs} - {r["name"]}),
                       "round": next((n for n, names in enumerate(todo["rounds"], 1) if n > number and root in names), None)})
    names = {r["name"] for r in left}
    out = {**state, "rows": [*held, *rows, *lying], "tree": tree, "budget": budget, "todo": todo, "left": left, "made": made, "facts": facts,
           "root": {**state["root"], **layer_rounds._roots(left, tree)},
           "given": [*(n for n in state["given"] if n in names or n not in was_masks), *(n for n in (r["name"] for r in left) if n not in state["given"])]}
    return out, {"round": number, "things": things, **({"changes": told} if told else {}), "not_found": [w for w in answers if not w["rows"]],
                 "rounds": todo["rounds"][number:]}


def sheet(picture, source, left, things, file):
    """Each new thing beside the source, at 200 % or more: a red line round what the source shows of it, a blue one round what is paint."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage

    by, cells, (h, w) = {r["name"]: r["mask"] for r in left}, [], picture.shape[:2]
    for n, t in enumerate(things, 1):
        x0, y0, x1, y1 = t["at"]
        pad = round(.2 * max(x1 - x0, y1 - y0)) + 12
        box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
        cut = np.s_[box[1]:box[3], box[0]:box[2]]
        zoom = max(2, min(6, 360 // max(1, box[2] - box[0])))
        big = lambda a: np.repeat(np.repeat(a, zoom, 0), zoom, 1)  # noqa: E731
        mask, view = big(by[t["name"]][cut]), big(picture[cut]).copy()
        seen = big((picture[cut] == source[cut][..., :3]).all(axis=2))
        rim = ndimage.binary_dilation(mask, iterations=2) & ~mask
        near = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        view[rim & seen[tuple(near)]], view[rim & ~seen[tuple(near)]] = (230, 30, 30), (30, 80, 240)
        cells.append((f"{n}  {t['name']}: {t['seen']} px seen (red), {t['painted']} px paint (blue)", np.hstack([big(source[cut][..., :3]), view])))
    page = Image.new("RGB", (max(max(c.shape[1], 9 * len(s)) for s, c in cells) + 8, sum(c.shape[0] + 32 for _, c in cells)), "white")
    pen, y = ImageDraw.Draw(page), 0
    for text, cell in cells:
        pen.text((4, y + 6), text, fill="black", font_size=16)
        page.paste(Image.fromarray(cell), (4, y + 28))
        y += cell.shape[0] + 32
    import layer_saves

    layer_saves.save_image(page, file)


def came_up(finds, bare, rows, tree, paint):
    """What the finder sees where a round laid the picture `bare` and what no name covers: [{"number", "word", "at", "seen", "painted", "add"}], the
    largest first. `add` is the line for `elements`. What holds a standing thing whole, or fills the picture, is the place it stands in."""
    import numpy as np
    import layer_matte
    import layer_own
    import layer_rounds

    named = [np.asarray(r["mask"], bool) for r in rows if r.get("role") != "scene"]
    cover, used, fresh = np.any(named, axis=0) if named else np.zeros(bare.shape, bool), {p["name"] for p in tree["parts"]}, []
    for f in finds:
        m = np.asarray(f["mask"]) > .5
        size = np.count_nonzero(m)
        if (f.get("role") == "scene" or not NEW_PX <= size < layer_own.FILLS * m.size or np.count_nonzero(m & bare) < max(NEW_PX, UNCOVERED * size) or np.count_nonzero(m & cover) >= .5 * size
                or any(np.count_nonzero(m & n) >= .8 * np.count_nonzero(n) for n in named)):
            continue
        fresh.append(f)
    chosen = []
    for f in sorted(fresh, key=lambda f: -f["score"]):
        m = np.asarray(f["mask"]) > .5
        if not any(np.count_nonzero(m & o) > .5 * min(np.count_nonzero(m), np.count_nonzero(o)) for o, _ in chosen):
            chosen.append((m, {"word": f["word"], "at": [int(v) for v in layer_own.box(m)]}))
    out = []
    for n, (mask, row) in enumerate(sorted(chosen, key=lambda pair: -(pair[1]["at"][2] - pair[1]["at"][0]) * (pair[1]["at"][3] - pair[1]["at"][1])), 1):
        name = layer_rounds._free(row["word"].replace(" ", "_"), used)
        used.add(name)
        out.append({"number": n, **row, "seen": int(np.count_nonzero(mask & ~paint)), "painted": int(np.count_nonzero(mask & paint)),
                    "mask": layer_matte.place_mask(mask, row["at"]),
                    "add": {"name": name, "say": row["word"], "at": row["at"], "number": n}})
    return out


def _box(find):
    import numpy as np
    import layer_own

    return layer_own.box(np.asarray(find["mask"]) > .5)


def numbered(picture, things, file):
    """The round's picture with a numbered box round each thing that came up."""
    from PIL import Image, ImageDraw

    page = Image.fromarray(picture).copy()
    pen = ImageDraw.Draw(page)
    for t in things:
        x0, y0, x1, y1 = t["at"]
        pen.rectangle((x0 - 2, y0 - 2, x1 + 2, y1 + 2), outline="magenta", width=2)
        spot = (max(0, x0 - 2), max(0, y0 - 24))
        pen.rectangle((*spot, spot[0] + 12 * len(str(t["number"])) + 6, spot[1] + 21), fill="magenta")
        pen.text((spot[0] + 4, spot[1] + 1), str(t["number"]), fill="white", font_size=17)
    import layer_saves

    layer_saves.save_image(page, file)
