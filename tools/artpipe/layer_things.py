"""The parts of a thing that move in the world, as the caller says in `elements`: a leaf in its frame, a boom on its crane, a hook on its boom.

An element names what it is part of (`part_of`) and how it moves there (`joint`). `check` reads that before anything runs. `hang` writes it into the
proposal, so that the part leaves in a round before what carries it and the round's drawing completes what lay behind it. `move` does the rest once the
part has left: its place in the tree and its motion, and where it goes in beneath its carrier it runs on there, as far as the motion uncovers it.
People come apart in `layer_people`, by their pose; both write the same rows. Nothing here knows a name."""
from __future__ import annotations

import copy
import math

KINDS = ("turn", "swing", "hinge", "slide", "scale_from", "bend")
ROPE = "rope"                           # held at two points, of which a part that moves carries one: `move` works out its turn and its length
OWN = ("at", "front")                   # of `joint`; all else is the motion as tree.json has it
INNER = 3                               # px from its end at which a part's own colours are clean of the rim
REBATE = 10                             # px that a leaf or a drawer, whose edge the picture shows, still reaches in beneath its frame
GAP = 1 / 60                            # the widest strip between a leaf and its frame that neither has, as a share of the picture's longer side
MOST = .25                              # the longest run-on, as a share of the picture's shorter side
SHAPE = ('{"name": "right_leaf", "say": "right door leaf", "part_of": "door_frame", "joint": {"kind": "hinge", "plane": [four corners [x, y] of the leaf\'s own '
         'plane, the first two on the hinge], "range": [-20, 60]}} or {"name": "boom", "part_of": "crane", "joint": {"kind": "turn", "at": [x, y], '
         '"range": [-15, 15], "front": "rest"}} or {"name": "stay", "part_of": "crane", "joint": {"kind": "rope", "at": [x, y] on what carries it, "to": [x, y] on what moves, '
         '"tied": {"to": "boom"}}}, where front says which lies over the other at the joint: part, or rest for a part that goes in beneath its carrier')


def _points(value, count):
    return isinstance(value, (list, tuple)) and len(value) == count and all(
        isinstance(p, (list, tuple)) and len(p) == 2 and all(type(v) in (int, float) for v in p) for p in value)


def _check_relations(out, known=None, *, check_drivers=True):
    """Validate `part_of` carrier cycles and `tied` drivers/cycles across `out` (and optional `known` tree parts)."""
    import layer_tree

    known_parts = known or {}
    # 1) Carrier cycles (`part_of` / `parent`)
    carriers = {}
    for n, p in known_parts.items():
        on = (p.get("hangs") or {}).get("on") or p.get("parent")
        if isinstance(on, str) and on:
            carriers[n] = on
    for n, of in out.items():
        if of.get("on"):
            carriers[n] = of["on"]
    for start in sorted(carriers):
        seen, cur = [], start
        while cur in carriers and cur not in seen:
            seen.append(cur)
            cur = carriers[cur]
        if cur in seen:
            cycle = seen[seen.index(cur):] + [cur]
            raise ValueError(f"elements: part_of carriers go in a circle: {' -> '.join(cycle)}")

    # 2) Moving parts and `tied` driver validation
    motions = {}
    for n, p in known_parts.items():
        m = (p.get("hangs") or {}).get("motion") or p.get("motion")
        if isinstance(m, dict):
            motions[n] = m
    for n, of in out.items():
        if isinstance(of.get("motion"), dict):
            motions[n] = of["motion"]

    movers = sorted(n for n, m in motions.items() if m.get("kind") != "flow")
    all_rows = {n: {"name": n, "role": "object", "parent": None, "motion": m} for n, m in motions.items()}
    fake_tree = {"schema": layer_tree.SCHEMA, "parts": list(all_rows.values())}
    for n, of in out.items():
        m = of.get("motion")
        if not isinstance(m, dict) or m.get("tied") is None:
            continue
        tied = m["tied"]
        if not isinstance(tied, dict) or not isinstance(tied.get("to"), str) or not tied["to"].strip() or tied["to"] == n:
            raise ValueError(f"elements: tied in the joint of {n} needs 'to' naming another moving element: {SHAPE}")
        driver = tied["to"]
        if check_drivers and driver not in motions:
            other_movers = sorted(m for m in movers if m != n)
            raise ValueError(f"elements: {n} is tied to {driver!r}, which has no joint here. Moving elements here: {', '.join(other_movers) or 'none'}")
        if driver in motions and motions[driver].get("kind") == "flow":
            raise ValueError(f"elements: {n} cannot be tied to flow {driver!r}")
        # Tie cycle check
        seen, cur = [n], driver
        while cur in motions and cur not in seen:
            seen.append(cur)
            nxt = motions[cur].get("tied")
            cur = nxt.get("to") if isinstance(nxt, dict) and isinstance(nxt.get("to"), str) else None
        if cur in seen:
            cycle = seen[seen.index(cur):] + [cur]
            raise ValueError(f"elements: motion tied goes round in a circle: {' -> '.join(cycle)}")
        if m.get("kind") == ROPE:
            if driver in motions and motions[driver].get("tied"):
                raise ValueError(f"elements: {driver!r} does not move by itself, so rope {n} cannot follow it")
            continue
        if driver in motions:
            if wrong := layer_tree._check_tied(all_rows[n], fake_tree, n):
                raise ValueError(f"elements: {'; '.join(wrong)}. A joint reads like {SHAPE}")
        else:
            # Validate pairs even when driver lives in an unloaded checkpoint.
            stub = {**fake_tree, "parts": [*fake_tree["parts"], {"name": driver, "role": "object", "motion": {"kind": "turn", "range": [-180, 180]}}]}
            if wrong := layer_tree._check_tied(all_rows[n], stub, n):
                raise ValueError(f"elements: {'; '.join(wrong)}. A joint reads like {SHAPE}")


def check(elements, *, known=None, check_drivers=True):
    """{name: {"on", "at", "front", "motion"}} of the elements that are part of a thing. Raises in one sentence what cannot be meant."""
    import layer_tree
    from layer_discover import _layer_name

    out = {}
    for item in elements or ():
        if isinstance(item, dict) and item.get("behind") is not None and not (isinstance(item["behind"], str) and item["behind"].strip() and isinstance(item.get("name"), str)):
            raise ValueError('elements: behind says in words what lies behind a named element once it is gone, such as "the dark passage, quite empty"')
        if isinstance(item, dict) and "made_of" in item and not (isinstance(item["made_of"], str) and item["made_of"].strip() and isinstance(item.get("name"), str)):
            raise ValueError('elements: made_of describes a named figure in a short phrase, such as "worn white painted metal with dark joints"')
        if not isinstance(item, dict) or not (item.get("part_of") or item.get("joint")):
            continue
        name, joint = item.get("name"), item.get("joint")
        if not isinstance(name, str) or _layer_name(name, "") != name:
            raise ValueError(f"An element with part_of or joint needs a name of letters, digits and _: {SHAPE}")
        if name in out:
            raise ValueError(f"elements: {name} is named twice with a joint")
        on = item.get("part_of")
        if on is not None and (not isinstance(on, str) or not on.strip() or on == name):
            raise ValueError(f"elements: part_of of {name} is the name of what carries it, or is left out where the ground does")
        if joint is None:
            out[name] = {"on": on, "at": None, "front": "part", "motion": None}
            continue
        if isinstance(joint, dict) and joint.get("kind") == ROPE:
            tied = joint.get("tied")
            if (set(joint) - {"kind", "at", "to", "tied", "front"} or not _points([joint.get("at"), joint.get("to")], 2)
                    or not isinstance(tied, dict) or not isinstance(tied.get("to"), str) or not tied["to"].strip() or tied["to"] == name):
                raise ValueError(f"elements: a rope such as {name} has its two ends in at and to, and in tied what moves the second: {SHAPE}")
            if math.hypot(joint["to"][0] - joint["at"][0], joint["to"][1] - joint["at"][1]) < 1e-6:
                raise ValueError(f"elements: rope {name} needs two distinct points for at and to (both are {list(joint['at'])})")
            out[name] = {"on": on, "at": joint["at"], "front": joint.get("front", "part"), "motion": {"kind": ROPE, "to": joint["to"], "tied": tied}}
            continue
        if not isinstance(joint, dict) or joint.get("kind") not in KINDS or joint.get("front", "part") not in ("part", "rest"):
            raise ValueError(f"elements: the joint of {name} has a kind of {', '.join(KINDS)} and reads like {SHAPE}")
        motion = {k: copy.deepcopy(v) for k, v in joint.items() if k not in OWN}
        if motion.get("tied") and motion.get("seconds") is not None:
            raise ValueError(f"elements: the tied joint of {name} follows its driver's pace; leave seconds out")
        if _points(joint.get("plane"), 4) and "size" not in joint:      # a wheel lies in a square; a leaf is as high and wide as it is drawn until told
            side = [math.dist(joint["plane"][i], joint["plane"][i + 1]) for i in (0, 1)]
            motion["size"] = [round(max(v, 1), 1) for v in side] if joint["kind"] == "hinge" else [1, 1]
        at = joint.get("at")
        if at is None and _points(joint.get("plane"), 4):       # a hinge lies on the first side, a wheel turns about the middle
            corners = joint["plane"][:2] if joint["kind"] == "hinge" else joint["plane"]
            at = [round(sum(p[i] for p in corners) / len(corners), 1) for i in (0, 1)]
        if at is None and joint["kind"] == "bend" and isinstance(line := joint.get("line"), (list, tuple)) and len(line) and _points(line[:1], 1):
            at = list(line[0])      # a strand hangs where its line begins
        if at is not None and not _points([at], 1):
            raise ValueError(f"elements: at in the joint of {name} is one point [x, y]")
        row = {"name": name, "role": "object", "parent": None, "motion": {**motion, "tied": None}, **({"joint": {"x": at[0], "y": at[1]}} if at else {})}
        if wrong := layer_tree._check_motion(row, {"schema": layer_tree.SCHEMA, "parts": [row]}, name, faces=False):
            raise ValueError(f"elements: {'; '.join(wrong)}. A joint reads like {SHAPE}")
        out[name] = {"on": on, "at": at, "front": joint.get("front", "part"), "motion": motion}
    _check_relations(out, known=known, check_drivers=check_drivers)
    return out


def hang(elements, rows, tree):
    """Write what `check` reads into the proposal. Returns a sentence for each part that could not be placed."""
    notes, parts, by = [], {p["name"]: p for p in tree["parts"]}, {r["name"]: r for r in rows}
    said = check(elements)
    for item in elements or ():
        if isinstance(item, dict) and item.get("name") in parts:
            for supplied, stored in (("behind", "behind_say"), ("made_of", "made_of")):
                if item.get(supplied):
                    parts[item["name"]][stored] = item[supplied].strip()
    for name, of in said.items():
        if name not in by or name not in parts:
            notes.append(f"{name} was not found in the picture, so it cannot move. Give it with `changes`: {{\"add\": \"{name}\", \"mask\": a file}}.")
            continue
        on = of["on"]
        if on is not None and on not in by:
            notes.append(f"{name} hangs on nothing yet: {on!r} is no thing here. There are {', '.join(n for n in by if n != name)}.")
        for thing in (by[name], parts[name]):                   # it leaves by itself, not with what the finder hung it on
            for key in ("parent", "moves_with", "of"):
                thing.pop(key, None) if key != "parent" else thing.update(parent=None)
        parts[name]["hangs"] = of
        for thing in (x for n in {name, on} & set(by) for x in (by[n], parts.get(n, {}))):      # neither a named part nor what carries one is clothing, though a robot's head looks like a person
            if thing.get("worn") == "open":
                thing["worn"] = "free"
        if on in by:
            tree["orders"] = [o for o in tree.get("orders") or () if {o.get("front"), o.get("behind")} != {name, on}]
            tree["orders"].append({"front": name, "behind": on, "at": parts[name].get("box"), "by": "caller", "sure": 1.0})
    for name in said:                                           # what the finder hung on its own part, as a cloak on the head above it, hangs there no more
        at, seen = name, {name}
        while (at := said[at]["on"] if at in said else None) in by and at not in seen:
            seen.add(at)
        for n in seen & set(by) - set(said):
            for thing in (by[n], parts.get(n, {})):
                if any(thing.get(k) in seen for k in ("parent", "moves_with")):
                    thing.pop("moves_with", None)
                    thing["parent"] = None
    return notes


def mended(elements):
    """Whether `elements` say nothing but how parts hang and move, which a resumed run may still change after the look."""
    return bool(elements) and all(isinstance(e, dict) and e.get("name") and (e.get("joint") or e.get("part_of")) and set(e) <= {"name", "part_of", "joint"} for e in elements)


def hang_anew(elements, tree):
    """The joints of parts that have left already, as the caller mends them on `resume`. What the caller leaves out stays as it was."""
    parts = {p["name"]: p for p in tree["parts"]}
    raw = {e["name"]: e for e in elements or () if isinstance(e, dict) and isinstance(e.get("name"), str)}
    checked = check(elements, known=parts)
    updated = {}
    for name, of in checked.items():
        if not (row := parts.get(name, {})).get("hangs"):
            raise ValueError(f"elements: {name} has no joint yet to mend. There are {', '.join(n for n, p in parts.items() if p.get('hangs')) or 'none'}")
        if of.get("on") and of["on"] not in parts:
            raise ValueError(f"elements: {name} cannot hang on {of['on']!r}. There are {', '.join(sorted(n for n in parts if n != name)) or 'none'}")
        prev = row["hangs"]
        if raw.get(name, {}).get("joint") is None:
            updated[name] = {**prev, "on": of["on"] or prev["on"]}
        else:
            updated[name] = {**of, "on": of["on"] or prev["on"]}
    _check_relations(updated, known=parts)
    for name, value in updated.items():
        parts[name]["hangs"] = value


def _shifts(tree, name, points):
    """How far each of `points` goes at the two ends of the motion of `name`, in px, the larger of the two."""
    import layer_motion
    import numpy as np

    row = next(p for p in tree["parts"] if p["name"] == name)
    far = np.zeros(len(points))
    for value in row["motion"]["range"]:
        m = np.asarray(layer_motion.matrix(tree, name, {name: value}), float).reshape(3, 3)
        q = np.c_[points, np.ones(len(points))] @ m.T
        far = np.maximum(far, np.hypot(*(q[:, :2] / q[:, 2:] - points).T))
    return far


def _way_in(own, ends, over):
    """The direction in which a part goes in beneath its carrier at `ends`: the one that leads back longest inside the part, which is the way of a bar.
    Where many lead back alike, as on a broad side, it is straight across the line where the two meet."""
    import numpy as np

    h, w = own.shape
    middle = ends.mean(axis=0)
    wide = max(3., float(np.hypot(*(ends - middle).T).max()))
    some = ends[::max(1, len(ends) // 40)]
    far = np.arange(1, int(min(8 * wide, max(h, w))) + 1)
    angles = np.radians(np.arange(0, 360, 3))
    ways, lengths = np.c_[np.cos(angles), np.sin(angles)], []
    for way in ways:
        x, y = (np.rint(some[:, i, None] - way[i] * far).astype(int) for i in (0, 1))
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inside &= own[y.clip(0, h - 1), x.clip(0, w - 1)]
        ahead = np.rint(some + way * 5).astype(int)
        into = over[ahead[:, 1].clip(0, h - 1), ahead[:, 0].clip(0, w - 1)].mean()
        lengths.append(float(np.median(np.where(inside.all(axis=1), len(far), inside.argmin(axis=1)))) * (into > .5))
    lengths = np.array(lengths)
    if not lengths.max():
        return None
    best = ways[lengths >= .9 * lengths.max()].sum(axis=0)
    return best / max(float(np.hypot(*best)), 1e-6)


def run_beneath(part, carrier, reach):
    """`part` (RGBA) goes on beneath `carrier` (RGBA) from every place where the two meet, straight on with the colours it has across its end.
    `reach`(points) says how many px are needed there. Returns (RGBA, bool: what was made)."""
    import numpy as np
    from scipy import ndimage

    out, own, over = part.copy(), part[..., 3] > 127, carrier[..., 3] > 127
    made, (h, w) = np.zeros(own.shape, bool), own.shape
    over &= ~own
    meet = own & ndimage.binary_dilation(over, np.ones((3, 3)), iterations=2)
    ids, n = ndimage.label(ndimage.binary_dilation(meet, iterations=2))
    clean = ndimage.binary_erosion(own, iterations=1)
    for k in range(1, n + 1):
        ends = np.argwhere(meet & (ids == k))[:, ::-1].astype(float)
        if len(ends) < 3:
            continue
        way = _way_in(own, ends, over)
        if way is None:
            continue
        needs = np.minimum(np.ceil(reach(ends) * 1.2) + 4, MOST * min(h, w))
        far, need = int(needs.max()), np.zeros(own.shape, np.float32)
        need[tuple(ends[:, ::-1].astype(int).T)] = needs
        need = ndimage.maximum_filter(need, 5)
        a, b = np.maximum(np.floor(ends.min(axis=0) - far - 2).astype(int), 0)
        c, d = np.ceil(ends.max(axis=0) + far + 3).astype(int)
        yy, xx = np.mgrid[b:min(d, h), a:min(c, w)]
        free = over[yy, xx] | (part[yy, xx, 3] < 255) & ndimage.binary_dilation(meet & (ids == k), iterations=2)[yy, xx]
        for step in range(1, far + 1):                          # each pixel takes the first of the part that it meets on the way back
            py, px = np.rint(yy - way[1] * step).astype(int), np.rint(xx - way[0] * step).astype(int)
            fits = (py >= 0) & (py < h) & (px >= 0) & (px < w)
            py, px = py.clip(0, h - 1), px.clip(0, w - 1)
            hit = free & fits & own[py, px] & (ids[py, px] == k) & (need[py, px] >= step)
            if hit.any():
                qy, qx = np.rint(py - way[1] * INNER).astype(int).clip(0, h - 1), np.rint(px - way[0] * INNER).astype(int).clip(0, w - 1)
                deep = clean[qy, qx] | own[qy, qx]
                paint = np.where(deep[..., None], part[qy, qx], part[py, px])
                out[yy[hit], xx[hit], :3], out[yy[hit], xx[hit], 3] = paint[hit][:, :3], 255
                made[yy[hit], xx[hit]] = True
                free &= ~hit
    return out, made


def _rope(layers, tree, name, of, on):
    """A rope turns about its first end and grows or shrinks along itself, so that its second stays where `tied` takes it. The turn is a row without
    pixels, `NAME_turn`, on which the rope hangs."""
    import layer_motion
    import layer_tree
    import numpy as np

    rows, driver = {p["name"]: p for p in tree["parts"]}, of["motion"]["tied"]["to"]
    moves = (rows.get(driver) or {}).get("motion") or {}
    if not moves.get("range") or moves.get("tied"):
        raise ValueError(f"{driver!r} does not move by itself, so no rope can follow it")
    at, to = np.array(of["at"], float), np.array(of["motion"]["to"], float)
    lo, hi = moves["range"]
    turns, longer, way = [], [], to - at
    for v in sorted({0., *np.linspace(lo, 0, 6), *np.linspace(0, hi, 6)}):
        q = np.asarray(layer_motion.matrix(tree, driver, {driver: float(v)}), float).reshape(3, 3) @ [*to, 1]
        now = q[:2] / q[2] - at
        turns.append([round(float(v), 3), round(math.degrees(math.atan2(way[0] * now[1] - way[1] * now[0], way @ now)), 3) + 0.])
        longer.append([round(float(v), 3), round(float(np.hypot(*now) / np.hypot(*way)) - 1, 5) + 0.])
    span = lambda pairs: [min(p[1] for p in pairs), max(p[1] for p in pairs)]  # noqa: E731
    row = rows[name]
    pivot = {"name": f"{name}_turn"[:63], "role": row.get("role", "object"), "parent": on, "over": [], "joint": {"x": at[0], "y": at[1]},
             "motion": {"kind": "turn", "range": span(turns), "tied": {"to": driver, "values": turns}}}
    if pivot["name"] in rows:
        raise ValueError(f"{pivot['name']} is taken; give the rope another name")
    across = np.array([-way[1], way[0]]) / np.hypot(*way) * 10
    tree["parts"].insert(tree["parts"].index(row), pivot)
    row.update(parent=pivot["name"], joint={"x": at[0], "y": at[1]},
               motion={"kind": "scale_from", "line": [[round(float(v), 2) for v in p] for p in (at - across, at + across)], "range": span(longer), "tied": {"to": driver, "values": longer}})
    if wrong := [p for p in layer_tree.problems(tree, layers) if repr(name) in p or repr(pivot["name"]) in p]:
        raise ValueError("; ".join(wrong))


def _inner_clean(rgba, seen=None):
    """Own seen pixels well inside `rgba`, stepping inward or shrinking the margin when the part is narrow."""
    from scipy import ndimage

    solid = rgba[..., 3] == 255
    own_seen = solid & seen if seen is not None else solid
    for base in ((own_seen, solid) if seen is not None else (solid,)):
        if not base.any():
            continue
        for k in range(INNER, 0, -1):
            eroded = ndimage.binary_erosion(base, iterations=k)
            if eroded.any():
                return eroded
        return base
    return rgba[..., 3] > 127


def between(part, carrier, picture, covered, *, seen=None):
    """The strip that lies between a leaf and its frame and that neither has, such as the leaf's own thickness or its hinge pin, goes with the leaf as
    `picture` shows it; where another thing owns that pixel (`covered`), it comes only from the leaf's own seen paint. Returns (RGBA, bool: what was added)."""
    import numpy as np
    from part_make import carried_on
    from scipy import ndimage

    own, over = part[..., 3] > 127, carrier[..., 3] > 127
    if not own.any() or not over.any():
        return part.copy(), own & False
    ways, far = [], []
    for side in (own, over):
        d, at = ndimage.distance_transform_edt(~side, return_indices=True)
        ways.append(at - np.indices(own.shape)), far.append(d)
    gap = ~own & ~over & (far[0] + far[1] <= GAP * max(own.shape) + 1) & ((ways[0] * ways[1]).sum(axis=0) < -.5 * far[0] * far[1])       # one on each side of it
    if not gap.any():
        return part.copy(), gap
    gap |= (part[..., 3] < 255) & own & ndimage.binary_dilation(gap, iterations=2)
    out, clear, hidden = part.copy(), gap & ~covered, gap & covered
    out[clear, :3] = picture[clear][:, :3]
    clean = _inner_clean(part, seen)
    if hidden.any() and clean.any():
        out[hidden, :3] = carried_on(part[..., :3], clean, hidden)[hidden]
    out[gap, 3] = 255
    return out, gap


def rebate(part, carrier, wide=REBATE, *, source=None, seen=None):
    """`part` (RGBA) whose outline is its own, such as a leaf in its frame, goes a little on beneath `carrier` all along the line where they meet, so that
    no crack opens there. Paint is taken only from `source` (default `part`) well inside its own seen pixels. Returns (RGBA, bool: what was made)."""
    import numpy as np
    from part_make import carried_on
    from scipy import ndimage

    own, over = part[..., 3] > 127, carrier[..., 3] > 127
    far, near = ndimage.distance_transform_edt(~own, return_indices=True)
    meet = own & ndimage.binary_dilation(over & ~own, np.ones((3, 3)), iterations=2)
    made = (over & ~own | (part[..., 3] < 255) & ndimage.binary_dilation(meet, iterations=2)) & (far <= wide) & meet[tuple(near)]
    src = part if source is None else source
    clean = _inner_clean(src, seen)
    if not made.any() or not clean.any():
        return part.copy(), made & False
    out = part.copy()
    out[made, :3], out[made, 3] = carried_on(src[..., :3], clean, made)[made], 255
    return out, made


def _past_free_edge(shape, plane):
    """bool (H, W): what lies past the free edge of a leaf, the last two corners of its plane, seen from its hinge. Nothing of the leaf is made there."""
    import numpy as np

    a, b = (np.array(p, float) for p in plane[2:4])
    side = lambda x, y: (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])  # noqa: E731
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    hinge = side(*np.mean(plane[:2], axis=0))
    return side(xx, yy) * np.sign(hinge) < 0


def _alone(layers, tree, name, before):
    """What others left on `name` goes with it: the corrections that hold at rest only belong to what lies there and not to the urn that stood before it, and
    a shade on the ground lies beneath a part that swings out over it. The picture at rest stays `before`."""
    import layer_cleanup
    import numpy as np

    part, rows = layers.get(name), {p["name"]: p for p in tree["parts"]}
    mine = part.rgba[..., 3] > 127
    for la in layers.rest_patches():
        owner = layers.rest_patch_carrier(la)
        if owner != name and la.z > part.z and not (rows.get(owner) or {}).get("hangs") and (at := mine & (la.rgba[..., 3] > 0)).any():
            la.rgba = np.where(at[..., None], 0, la.rgba).astype(np.uint8)
            if not la.rgba[..., 3].any():
                layers.layers.remove(la)
                tree["parts"][:] = [p for p in tree["parts"] if p["name"] != la.name]
    grounds = {la.name: la.z for la in layers.layers if la.role == "background" or (rows.get(la.name) or {}).get("role") == "scene"}
    for la in layers.ordered():
        if (row := rows.get(la.name) or {}).get("role") == "shadow" and row.get("on") in grounds and la.z > part.z > grounds[row["on"]]:
            low = grounds[row["on"]]
            la.z = (low + min(o.z for o in layers.layers if o.z > low)) / 2
    off = (np.asarray(layers.composite()) != before).any(axis=2)
    if off.any():
        layer_cleanup.rest_patch(layers, part, off, before[off], top=True, suffix="joint_rest")


def _beneath(layers, tree, name, on):
    """Put `name` right beneath its carrier `on` and let it run on there. What the picture then lacks at rest is shown while nothing moves."""
    import layer_cleanup
    import numpy as np

    part, carrier = layers.get(name), layers.get(on)
    before = np.asarray(layers.composite())
    kind = next(p for p in tree["parts"] if p["name"] == name)["motion"]["kind"]
    if kind in ("hinge", "slide"):
        things = {p["name"] for p in tree["parts"] if p.get("role") not in ("scene", "background", "shadow", "reflection")} - {name, on}
        others = [la.rgba[..., 3] > 0 for la in layers.layers if la.name in things and not la.extra.get("rest_only")]
        own_seen = (part.made == 0) if part.made is not None else None
        wider, gap = between(part.rgba, carrier.rgba, before, np.any(others, axis=0) if others else np.zeros(before.shape[:2], bool), seen=own_seen)
        rgba, made = rebate(wider, carrier.rgba, source=part.rgba, seen=own_seen)
        made |= gap
        if plane := next(p for p in tree["parts"] if p["name"] == name)["motion"].get("plane"):
            past = made & _past_free_edge(made.shape, plane)
            rgba, made = np.where(past[..., None], part.rgba, rgba).astype(np.uint8), made & ~past
    else:
        rgba, made = run_beneath(part.rgba, carrier.rgba, lambda points: _shifts(tree, name, points))
    if made.any():
        table = [*part.ways, {"way": "run on", "say": "the part goes on beneath what carries it, from its own paint"}]
        index = np.zeros(made.shape, np.uint16) if part.made is None else np.asarray(part.made).astype(np.uint16)
        index[made] = len(table)
        part.rgba, part.made, part.ways, part.completed = rgba, index, table, index > 0
    low = [la.z for la in layers.layers if la.z < carrier.z]
    part.z = (carrier.z + max(low)) / 2 if low else carrier.z - 1
    off = (np.asarray(layers.composite()) != before).any(axis=2)
    if off.any():
        layer_cleanup.rest_patch(layers, part, off, before[off], top=True, suffix="joint_rest")
    return int(made.sum())


def _on_the_ground(layers, tree):
    """Resting corrections of bare ground go down to the ground, so that a part which swings past covers them. The picture at rest stays as it is."""
    import numpy as np

    rows = {p["name"]: p for p in tree["parts"]}
    patches = [la for la in layers.ordered() if layers.rest_patch_carrier(la)]
    grounds = [la for la in layers.layers if la.role == "background" or (rows.get(la.name) or {}).get("role") == "scene"]
    if not patches or not grounds:
        return
    ground = max(grounds, key=lambda la: la.z)
    held = {la.name for la in (*patches, *grounds)}
    bare = ~np.any([la.rgba[..., 3] > 0 for la in layers.layers if la.name not in held] or [np.zeros(ground.rgba.shape[:2], bool)], axis=0)
    above = min((la.z for la in layers.layers if la.z > ground.z), default=ground.z + 1)
    taken = layers.names() | set(rows)
    for k, la in enumerate(patches, 1):
        if not (at := bare & (la.rgba[..., 3] > 0)).any():
            continue
        z = ground.z + (above - ground.z) * k / (len(patches) + 1)
        if not ((la.rgba[..., 3] > 0) & ~at).any():
            la.z = z
            continue
        name = next(n for i in range(1, len(taken) + 2) if (n := f"{la.name[:52]}_low" + (f"_{i}" if i > 1 else "")) not in taken)
        taken.add(name)
        low = layers.add(name, np.where(at[..., None], la.rgba, 0).astype(np.uint8), z=z, id=layers.next_id(), role=la.role,
                         extra=copy.deepcopy(la.extra))
        la.rgba = np.where(at[..., None], 0, la.rgba).astype(np.uint8)
        tree["parts"].append({"name": name, "role": (rows.get(la.name) or {}).get("role", "object"), "parent": layers.rest_patch_carrier(la), "id": low.id})


def _tied_turned(layers, tree, name, path):
    """Turned sheet for a tied part (such as a rope or follower), driven by its root driver at both ends of the driver's range."""
    import joint_under
    import layer_motion
    import layer_move
    import layer_people
    import layer_saves
    import numpy as np
    from PIL import Image, ImageDraw

    rows = {p["name"]: p for p in tree.get("parts") or ()}
    driver, seen = name, set()
    while (tied := ((rows.get(driver) or {}).get("motion") or {}).get("tied")) and driver not in seen:
        seen.add(driver)
        driver = tied.get("to") if isinstance(tied, dict) else None
    dm = (rows.get(driver) or {}).get("motion") or {}
    if not driver or driver == name or not dm.get("range"):
        return None
    lo, hi = dm["range"]
    turns = dm.get("kind") in ("turn", "swing", "hinge")
    if turns and hi - lo >= 360:
        lo, hi = -3 * layer_people.TURN, 3 * layer_people.TURN
    stack = layer_move.Stack(layers, tree=tree)
    if name not in stack.names:
        return None
    poses = [("", layer_motion.tied_values(tree, {driver: v}), {}) for v in (lo, 0, hi)]
    crop = layer_move.around(stack, [name], poses, margin=.05, least=80)
    shown = []
    for v in (lo, hi):
        got = stack.stack({driver: v}, crop)
        shown.append(Image.fromarray(np.rint((got[..., :3] + 1 - got[..., 3:]).clip(0, 1) * 255).astype(np.uint8)))
    two = [i.resize((2 * i.width, 2 * i.height), Image.Resampling.LANCZOS) for i in shown]
    font = joint_under._ui_font(18)
    page = Image.new("RGB", (sum(i.width for i in two) + 8, two[0].height + 34), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    draw.text((6, 5), f"{name} (with {driver}: {lo:g} and {hi:g}" + (" degrees)" if turns else ")"), fill="black", font=font)
    page.paste(two[0], (0, 30))
    page.paste(two[1], (two[0].width + 8, 30))
    return layer_saves.save_image(page, path)


def _hang_tie_depth(rows, name):
    steps, cur = 0, name
    while (tied := ((rows.get(cur, {}).get("hangs") or {}).get("motion") or {}).get("tied")) and steps <= len(rows):
        cur = tied.get("to") if isinstance(tied, dict) else None
        if not cur:
            break
        steps += 1
    return steps


def move(layers, tree, folder):
    """Every part that has left gets its place in the tree and its motion, those that nothing is tied to first. Returns {name: {"on", "made", "turned"} or
    {"why"}}, with one sheet for each: the part at both ends of its range at 200 %."""
    import layer_people
    import numpy as np
    from pathlib import Path

    out, here = {}, layers.names()
    parts = {p["name"]: p for p in tree.get("parts") or ()}
    rows = {name: part for name, part in parts.items() if part.get("hangs")}
    for name in sorted(rows, key=lambda n: _hang_tie_depth(rows, n)):
        of = rows[name]["hangs"]
        if name not in here:
            continue
        on = of["on"] if of["on"] in here else None
        motion = of["motion"]
        tied = (motion or {}).get("tied")
        driver_name = tied.get("to") if isinstance(tied, dict) else None
        if isinstance(driver_name, str) and motion.get("seconds") is not None:
            # Older checkpoints could save a redundant pace before checking the tie.
            driver = parts.get(driver_name, {}).get("motion") or {}
            if motion["seconds"] == driver.get("seconds"):
                motion = {k: v for k, v in motion.items() if k != "seconds"}
        said = {"motion": motion, "joint": of["at"], "on": on}
        before = np.asarray(layers.composite())
        try:
            if of["motion"] and of["motion"]["kind"] == ROPE:
                _rope(layers, tree, name, of, on)
            elif of["motion"]:
                layer_people.moves(layers, tree, name, {k: v for k, v in said.items() if v is not None})
            elif on:
                rows[name]["parent"] = on
            out[name] = {"on": on, **({"why": f"{of['on']} has not left the picture yet, so {name} moves by itself"} if of["on"] and not on else {})}
            if on and of["front"] == "rest" and of["motion"] and of["motion"]["kind"] != ROPE:
                out[name]["made"] = _beneath(layers, tree, name, on)
            if of["motion"]:
                _alone(layers, tree, name, before)
        except ValueError as exc:
            out[name] = {"why": str(exc)}
    if any(rows[n].get("motion") for n in out):
        _on_the_ground(layers, tree)
    for name in (n for n in out if rows[n].get("motion")):
        if rows[name]["motion"].get("tied"):
            sheet = _tied_turned(layers, tree, name, Path(folder) / f"{name}_turned.png")
        else:
            sheet = layer_people.turned(layers, tree, name, [name], Path(folder) / f"{name}_turned.png")
        if sheet:
            out[name]["turned"] = sheet
    return out
