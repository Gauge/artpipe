"""Order visible layers, preserve caller decisions, and show unresolved contacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

from item_crossings import STEP

WEIGHT = {"sure": 3.0, "likely": 2.0, "guess": 1.0, "unknown": 0.5}
RIGHT = {"sure": 0.99, "likely": 0.97, "guess": 0.8, "unknown": 0.7}
TWO_SIDED = 0.025       # of the longer side: a shorter place is no reason for dividing a thing
HELD = 0.5              # least share of a thing's outline against the other to say that it lies on it
FAR = 0.05              # median depth up to which a far object against a scene needs care
CLEAR, FIRM = 0.70, 1.80
OUTLINE_MIN_SPAN = 40   # room for both sides of the two outline turns


def _boxes_overlap(a, b) -> bool:
    if not (isinstance(a, (list, tuple)) and len(a) == 4 and isinstance(b, (list, tuple)) and len(b) == 4):
        return False
    return float(a[0]) < float(b[2]) and float(b[0]) < float(a[2]) and float(a[1]) < float(b[3]) and float(b[1]) < float(a[3])


def _norm_box(at):
    if isinstance(at, (list, tuple)) and len(at) == 4:
        return [int(round(float(v))) for v in at]
    return None


def _clip(value: float, limit: float) -> float:
    return max(-1.0, min(1.0, float(value) / float(limit)))


def _mask_box(mask):
    import numpy as np

    ys = np.flatnonzero(mask.any(axis=1))
    if not len(ys):
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(mask[y0:y1].any(axis=0))
    return y0, y1, int(xs[0]), int(xs[-1]) + 1


# -- authoritative caller precedence & stack ordering --------------------------------------------------
def effective_orders(tree, *, names=None):
    """Expand caller orders to split pieces; keep only inferred places the caller did not settle."""
    tree = tree or {}
    allowed = set(names) if names is not None else None
    parts = tree.get("parts") or ()
    pieces = {}
    for part in parts:
        if part.get("stratum_of"):
            pieces.setdefault(part["stratum_of"], []).append(part["name"])

    def available(a, b):
        return isinstance(a, str) and isinstance(b, str) and a != b and (
            allowed is None or (a in allowed and b in allowed))

    caller, inferred = {}, []
    for order in tree.get("orders") or ():
        a, b = order.get("front"), order.get("behind")
        at = _norm_box(order.get("at"))
        by = order.get("by") or "inferred"
        if by == "caller":
            for front in (a, *pieces.get(a, ())):
                for behind in (b, *pieces.get(b, ())):
                    if available(front, behind):
                        caller.setdefault((front, behind, tuple(at or ())), dict(
                            front=front, behind=behind, by=by, sure=1.0, **({"at": at} if at else {})))
        elif available(a, b):
            inferred.append(dict(front=a, behind=b, by=by, sure=float(order.get("sure", .9)),
                                 **({"at": at} if at else {})))
    seen = {(e["front"], e["behind"]) for e in (*caller.values(), *inferred)}
    for part in parts:
        a = part["name"]
        for b in part.get("over") or ():
            if available(a, b) and (a, b) not in seen:
                inferred.append(dict(front=a, behind=b, by="over", sure=.9))
                seen.add((a, b))
    claimed = {}
    for a, b, at in caller:
        claimed.setdefault(frozenset((a, b)), []).append(at)
    inferred = [e for e in inferred if not any(
        not at or not e.get("at") or _boxes_overlap(at, e["at"])
        for at in claimed.get(frozenset((e["front"], e["behind"])), ()))]
    return list(caller.values()) + sorted(inferred, key=lambda e: (-e["sure"], e["front"], e["behind"]))


def pairs(tree, *, names=None):
    orders = effective_orders(tree, names=names)
    caller = {(e["front"], e["behind"]) for e in orders if e["by"] == "caller"}
    return list(dict.fromkeys((e["front"], e["behind"]) for e in orders
                              if e["by"] == "caller" or (e["behind"], e["front"]) not in caller))


def _item_name(item):
    return item if isinstance(item, str) else item["name"] if isinstance(item, dict) else item.name


def stack_order(items, tree=None, *, depth=None, group_things=True):
    """Lay strongest constraints first, keeping pieces of one thing together where possible."""
    import numpy as np
    import layer_runs

    names = {_item_name(i): i for i in items}
    parts = (tree or {}).get("parts") or []
    rows = [*parts, *[{**(i.get("row") or i), "name": n} for n, i in names.items() if isinstance(i, dict)]]
    metadata = layer_runs._merge_rows(rows)
    if depth is not None:
        def key(n):
            item, row = names[n], metadata.get(n, {})
            mask = item.get("mask") if isinstance(item, dict) else None
            middle = np.median(depth[mask]) if mask is not None and mask.any() else np.mean(row.get("depth") or (0,))
            return row.get("role") not in ("scene", "background"), middle
        order = sorted(names, key=key)
    else:
        order = list(names)
    order = layer_runs.together(order, layer_runs.things(rows) if group_things else {},
                                pairs(tree, names=names), parents=layer_runs._parents(rows) if group_things else None)
    return [names[n] for n in order]


def place_rank(masks):
    """{name: rank}: the larger piece first, then the one that begins higher and farther to the left. This settles whatever nothing else
    does, so the order in which things were named never shows in what is made."""
    import numpy as np

    def key(n):
        at = np.flatnonzero(masks[n])
        return -len(at), int(at[0]) if len(at) else -1, int(at[-1]) if len(at) else -1, str(n)
    return {n: k for k, n in enumerate(sorted(masks, key=key))}


def free(left, above, rank):
    """Those of `left` that nothing else left covers (`above`: {name: its covers}). Where there are none, of each ring that nothing
    outside it covers the first by `rank`."""
    left_, over = set(left), {}
    if out := [n for n in left if not above[n] & left_]:
        return out
    for n in left:
        seen, more = set(), [n]
        while more:
            fresh = above[more.pop()] & left_ - seen
            seen |= fresh
            more += fresh
        over[n] = seen
    rings = {frozenset(over[n]) for n in left if n in over[n] and all(over[m] == over[n] for m in over[n])}
    heads = {min(ring, key=rank.get) for ring in rings}
    return [n for n in left if n in heads]


def _lower(one, two, zone):
    """Which of two masks (0, 1) lies below the other along this place; None when neither clearly does."""
    import numpy as np

    at = [int(np.count_nonzero(up[:-3] & zone[:-3] & down[3:])) for up, down in ((two, one), (one, two))]
    k = int(at[1] > at[0])
    return k if at[k] >= 2 * max(1, at[1 - k]) else None


def _held(one, two):
    """Which of two masks (0, 1) lies in front because its outline runs mostly against the other; None when neither."""
    import numpy as np
    from layer_own import grow

    rims = [grow(m, 2) & ~m for m in (one, two)]
    share = [int(np.count_nonzero(rim & other)) / max(1, int(np.count_nonzero(rim))) for rim, other in zip(rims, (two, one))]
    k = int(share[1] > share[0])
    return k if share[k] >= HELD and share[k] >= 2 * share[1 - k] else None


def _hull_cut(one, two):
    """Which visible mask ends against paint in the missing part of its outline."""
    def cut(mask, other):
        return ((_hull_mask(mask) & ~mask) & other).sum() / max(1, mask.sum())
    return cut(one, two) - cut(two, one)


def _rim(child, parent, zones):
    """A child actually ends inside the visible sides of its carrier at this contact."""
    import numpy as np
    from layer_own import grow

    import cv2 as cv
    count, labels, stats, _ = cv.connectedComponentsWithStats(parent.astype(np.uint8))
    if count <= 1:
        return None
    body = labels == (1 + stats[1:, cv.CC_STAT_AREA].argmax())
    near = grow(body, 1) & child
    beyond = grow(parent & ~body, 1) & child
    parent = body
    for c, p, t, far in ((child, parent, near, beyond), (child[::-1], parent[::-1], near[::-1], beyond[::-1]),
                         (child.T, parent.T, near.T, beyond.T), (child.T[::-1], parent.T[::-1], near.T[::-1], beyond.T[::-1])):
        ys = np.flatnonzero(c.any(axis=1))
        parent_start = np.argmax(p.any(axis=1))
        if not ys.size or ys[-1] + 1 >= c.shape[0] or 2 * parent_start <= ys[0] + ys[-1]:
            continue
        end = ys[-1]
        tip = np.flatnonzero(c[end])
        if not (t[end, tip].any() and p[end+1, tip].any()):
            continue
        # A carrier that goes on along the other side too is crossed by the child, as by a band. It has no rim there.
        if 2 * np.count_nonzero(far.any(axis=0)) >= np.count_nonzero(t.any(axis=0)):
            continue
        # The terminal edge meets paint, and paint flanks both sides of the intact end.
        y0 = max(ys[0], end - (tip[-1] - tip[0] + 1))
        for cr, pr in zip(c[y0:end+1], p[y0:end+1]):
            xs = np.flatnonzero(cr)
            if xs.size and pr[:xs[0]].any() and pr[xs[-1]+1:].any():
                return body, max(zones, key=lambda z: (z[1] & near).sum())[0]
    return None


def _ends_inside(child, parent):
    """Whether `child` ends inside the outline of `parent` with nothing of it beyond, on one side only: a stem in a vase, a hand
    that lies on a coat and a hand in its pocket look the same there. So does a thing that `parent` surrounds and that is cut off
    straight at one end at least."""
    import numpy as np
    from layer_own import grow

    if np.count_nonzero(child) < 25:
        return False
    rim = grow(child, 1) & ~child
    if (rim & parent).sum() >= .9 * rim.sum():
        for c in (child, child[::-1], child.T, child.T[::-1]):
            wide = np.count_nonzero(c, axis=1)
            wide = wide[np.flatnonzero(wide)[0]:]
            deep = max(2, round(.03 * np.count_nonzero(wide)))
            if wide[:deep].min() >= .7 * wide.max():
                return True
        return False
    for c, p in ((child, parent), (child[::-1], parent[::-1]), (child.T, parent.T), (child.T[::-1], parent.T[::-1])):
        ys = np.flatnonzero(c.any(axis=1))
        end = ys[-1]
        tip, top = np.flatnonzero(c[end]), np.flatnonzero(c[ys[0]])
        if end + 1 >= c.shape[0] or not p[end + 1:end + 3, tip].any() or p[:ys[0], top[0]:top[-1] + 1].any():
            continue
        first = max(ys[0], end - (tip[-1] - tip[0] + 1))
        rows = [(np.flatnonzero(cr), pr) for cr, pr in zip(c[first:end + 1], p[first:end + 1])]
        if all(xs.size and pr[:xs[0]].any() and pr[xs[-1] + 1:].any() for xs, pr in rows):
            return True
    return False


def _runs_behind(one, two):
    """Which of two masks (0, 1) lies in two pieces with the other one between them, and so runs behind it; None when neither or both.
    Both pieces have to meet it with their short side, as a strap does. The halves of an open coat meet the shirt with their long one."""
    import cv2 as cv
    import numpy as np
    from layer_own import grow

    def split(mask, other):
        count, ids, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if count < 3:
            return False
        near = grow(other, 2) & mask
        ends = []
        for i in 1 + np.flatnonzero(stats[1:, cv.CC_STAT_AREA] >= max(25, .08 * mask.sum())):
            end = near & (ids == i)
            if np.count_nonzero(end) >= 3 and stats[i, cv.CC_STAT_AREA] >= np.ptp(np.argwhere(end), axis=0).max() ** 2:
                ends.append(end)
        ends = sorted(ends, key=np.count_nonzero)[-2:]
        if len(ends) < 2:
            return False
        between = _hull_mask(ends[0] | ends[1]) & ~mask
        return np.count_nonzero(between) >= 25 and np.count_nonzero(between & other) >= .6 * np.count_nonzero(between)
    found = [k for k, pair in enumerate(((one, two), (two, one))) if split(*pair)]
    return found[0] if len(found) == 1 else None


def _raw_vs_visible(a_row, b_row, win) -> float:
    """Finder's raw whole outline against visible exclusive mask: >0 means `b` cut into `a`'s raw outline (`b` in front).

    When SAM 3's raw unpartitioned mask (`whole`) for `a` extends across `b`'s visible exclusive mask (`mask`)
    more than `b`'s raw outline extends across `a`, `b` sits in front of `a`. Returns 0 when raw outlines are absent.
    """
    import numpy as np

    wa_full = a_row.get("whole")
    wb_full = b_row.get("whole")
    if wa_full is None or wb_full is None:
        return 0.0
    ma = a_row["mask"][win]
    mb = b_row["mask"][win]
    wa = np.asarray(wa_full, dtype=bool)[win]
    wb = np.asarray(wb_full, dtype=bool)[win]
    # Check if raw masks actually differ from visible masks (saved elements.json sets whole = mask).
    a_lost_to_b = int(np.count_nonzero((wa & ~ma) & mb))
    b_lost_to_a = int(np.count_nonzero((wb & ~mb) & ma))
    if max(a_lost_to_b, b_lost_to_a) < 20:
        return 0.0
    share_b_in_raw_a = a_lost_to_b / max(1, int(np.count_nonzero(mb)))
    share_a_in_raw_b = b_lost_to_a / max(1, int(np.count_nonzero(ma)))
    return float(share_b_in_raw_a - share_a_in_raw_b)


def _steps_at(depth, one, two, zone):
    """How far `two` stands before `one` here: over the border, and between the two sides."""
    import item_crossings
    import layer_own

    return layer_own.step_at(depth, one, two, zone), item_crossings.nearer(depth, one, two, zone)


def _outlines_at(one, two, zones, *, held_full=None):
    """What the outlines say at each place where two masks meet: `(turn_diff, straight, held_sgn)`."""
    import item_crossings

    turns = item_crossings.bends(one, two), item_crossings.bends(two, one)
    held = {None: 0, 0: -1, 1: 1}[_held(one, two) if held_full is None else held_full]
    out = []
    for _, zone in zones:
        a, b = (item_crossings.turn_at(t, zone) for t in turns)
        out.append((0.0, False, held) if a is None or b is None else (float(a - b), min(a, b) <= 40.0, held))
    return out


def _weigh(line, steps, *, w_step: float = 0.0, enc: float = 0.0, raw_ov: float = 0.0,
           low: int = 0, span: int = 100):
    """Unified evidence score: >0 favors `two`, <0 favors `one`. Returns `(total, depth_score, shape_score)`."""
    turn, straight, held = line
    b_step, s_step = steps
    depth_score = _clip(b_step, 0.10) * 1.55 + _clip(s_step, 0.15) * 1.30
    if abs(b_step) < 0.015 and abs(s_step) < 0.02:
        depth_score += _clip(w_step, 0.10) * 0.70
    turn_score = _clip(turn, 60.0) * (1.85 if straight else 0.85) if (span >= OUTLINE_MIN_SPAN) else 0.0
    shape_score = turn_score + 0.90 * held + _clip(enc, 1.5) * 0.80 + _clip(raw_ov, 0.5) * 0.90
    vert_score = 0.35 * low if (abs(b_step) < 0.01 and abs(s_step) < 0.015 and abs(turn_score) < 0.5) else 0.0
    return depth_score + shape_score + vert_score, depth_score, shape_score


def _decide(a, b, said, steps, scene, nested, line=(0.0, False, 0), *,
            w_step=0.0, enc=0.0, raw_ov=0.0, low=0, span=100):
    border, sides = steps
    total, depth_score, shape_score = _weigh(line, steps, w_step=w_step, enc=enc, raw_ov=raw_ov,
                                             low=low, span=span)
    if len(scene) == 1:
        obj = a if b == scene[0] else b
        sign = -1 if obj == a else 1
        if border * sign >= STEP and sides * sign <= -STEP:
            return obj, "guess", "conflicting depth"
        if max(border * sign, sides * sign) <= STEP and w_step * sign <= -STEP / 2 and low * sign < 0:
            return scene[0], "likely", "depth+lower"
        if abs(total) < CLEAR or (min(border * sign, sides * sign) > -STEP and total * sign < 0):
            return obj, "likely" if line[2] == sign or (border * sign >= 0 and w_step * sign >= 0) else "guess", "scene"
    if abs(total) < CLEAR:
        if "marks" in said:
            return said["marks"], "likely", "marks"
        if len(scene) == 2 and low and w_step * low >= -STEP:
            return b if low > 0 else a, "likely", "lies lower"
        if nested:
            return nested, "likely", "lies in it"
    if abs(total) < .25:
        return None, "unknown", "whole depth"
    by = "depth" if abs(depth_score) >= abs(shape_score) else "outline"
    if abs(total - depth_score - shape_score) > max(abs(depth_score), abs(shape_score)):
        by = "lies lower"
    conflict = depth_score * shape_score < 0 and min(abs(depth_score), abs(shape_score)) >= CLEAR
    if conflict:
        by = "depth against outline" if by == "depth" else "outline against depth"
    sure = "guess" if abs(total) < CLEAR or conflict else "sure" if abs(total) >= FIRM else "likely"
    return b if total > 0 else a, sure, by


def _meetings(rgb, rows, depth, only=None):
    """One entry per place where two rows meet, with the zone of the place."""
    import cv2 as cv
    import numpy as np
    import item_crossings

    out = []
    middle = {r["name"]: float(np.median(depth[r["mask"]])) if np.any(r["mask"]) else 0.0 for r in rows}
    boxes = {r["name"]: _mask_box(r["mask"]) for r in rows}
    rows = sorted(rows, key=lambda r: (*(boxes[r["name"]] or (0, 0, 0, 0)), r["name"]))
    for n, a in enumerate(rows):
        if boxes[a["name"]] is None:
            continue
        for b in rows[n + 1:]:
            if boxes[b["name"]] is None:
                continue
            if only and not (only & {a["name"], b["name"]}):
                continue
            (ay, aY, ax, aX), (by_, bY, bx, bX) = boxes[a["name"]], boxes[b["name"]]
            if by_ > aY + 3:
                break
            if ax > bX + 3 or bx > aX + 3:
                continue
            entire = np.s_[max(0, min(ay, by_) - 4):max(aY, bY) + 4, max(0, min(ax, bx) - 4):max(aX, bX) + 4]
            scene = [r["name"] for r in (a, b) if r.get("role") == "scene"]
            if scene:
                pad = 17
                win = np.s_[max(entire[0].start, max(ay, by_) - pad):min(entire[0].stop, min(aY, bY) + pad),
                            max(entire[1].start, max(ax, bx) - pad):min(entire[1].stop, min(aX, bX) + pad)]
            else:
                win = entire
            one, two = a["mask"][win], b["mask"][win]
            if not (cv.dilate(one.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0)[two].any():
                continue
            nested = a["name"] if a.get("parent") == b["name"] else b["name"] if b.get("parent") == a["name"] else None
            zones = list(item_crossings.places(one, two))
            if win != entire and len(zones) > 1:
                win = entire
                one, two = a["mask"][win], b["mask"][win]
                zones = list(item_crossings.places(one, two))
            if not zones:
                continue
            at_rim = None
            if nested:
                child, parent = (one, two) if nested == a["name"] else (two, one)
                rim = _rim(child, parent, zones)
                if rim:
                    body, at_rim = rim
                    zones = [(box, z) for box, z in zones if (body & z).any()]
            else:
                rim = None
            exact_touch = cv.dilate(one.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & two
            steps = [_steps_at(depth[win], one, two, zone) for _, zone in zones]
            held_full = _held(a["mask"][entire], b["mask"][entire])
            held_sgn = -1 if held_full == 0 else (1 if held_full == 1 else 0)
            lines = [(0.0, False, held_sgn)] * len(zones) if scene else _outlines_at(one, two, zones, held_full=held_full)
            w_step = middle[b["name"]] - middle[a["name"]]
            raw_ov = _raw_vs_visible(a, b, win)
            # Only compute local hull cut-off & colour marks when needed.
            need_marks = (not scene) and any(
                abs(_weigh(line, step, w_step=w_step, raw_ov=raw_ov, span=max(zw, zh))[0]) < CLEAR
                for ((_zx, _zy, zw, zh), _z), line, step in zip(zones, lines, steps)
            )
            said = {tuple(r["xywh"]): r["said"] for r in item_crossings.compare(rgb[win], a["name"], one, b["name"], two)} if need_marks else {}
            behind = None if scene else _runs_behind(one, two)
            inside = not scene and behind is None and (_ends_inside(one, two) or _ends_inside(two, one))
            for ((x, y, w, h), zone), step, line in zip(zones, steps, lines):
                low_raw = _lower(one, two, zone) if w >= h else None
                low_sgn = -1 if low_raw == 0 else (1 if low_raw == 1 else 0)
                span = max(w, h)
                # Compute convex-hull cut-off in a padded window around the contact.
                pad_c = max(24, span)
                cy0, cy1 = max(0, y - pad_c), min(one.shape[0], y + h + pad_c)
                cx0, cx1 = max(0, x - pad_c), min(one.shape[1], x + w + pad_c)
                enc = _hull_cut(one[cy0:cy1, cx0:cx1], two[cy0:cy1, cx0:cx1])
                front, sure, by_lbl = _decide(
                    a["name"], b["name"], said.get((x, y, w, h), {}), step, scene, nested, line,
                    w_step=w_step, enc=enc, raw_ov=raw_ov, low=low_sgn, span=span,
                )
                if by_lbl == "scene" and middle[front] < FAR:
                    sure = "guess"
                if (x, y, w, h) == at_rim:
                    front = b["name"] if nested == a["name"] else a["name"]
                    sure, by_lbl = "likely", "ends inside the parent's rim"
                leans = _weigh(line, step, w_step=w_step)[1] * (1 if front == b["name"] else -1)     # what the depth says of this front
                if inside and front is not None and by_lbl != "ends inside the parent's rim" and leans < CLEAR / 2:
                    sure, by_lbl = "likely" if sure == "sure" else sure, "ends inside the other"
                shared = (one & two & zone).any()
                resting = (sure == "sure" and not nested and not scene and low_raw is not None and front == (a, b)[low_raw]["name"]
                        and abs(enc) < STEP and not raw_ov and not shared
                        and (aX-ax, bX-bx)[low_raw] > w > h)
                if resting:
                    sure, by_lbl = "guess", "an edge could be resting against the lower surface"
                # A thing that lies on a surface touches it, so there is no step in depth. That the surface is nearer as a whole says
                # nothing then; the thing cuts a notch into its outline, and one that stands behind its far edge does not.
                if (low_raw is not None and not scene and not nested and w > h and not shared and front == (a, b)[low_raw]["name"]
                        and abs(step[0]) < .015 and abs(step[1]) < .02 and enc * (1 if low_raw == 0 else -1) >= STEP):
                    front, sure, by_lbl = (a, b)[1 - low_raw]["name"], "likely", "lies on it"
                if front is None:
                    if held_full is None:       # where the depth says nothing either, the smaller thing is taken as the nearer
                        front = max((a, b), key=lambda r: (middle[r["name"]], -np.count_nonzero(r["mask"])))["name"]
                    else:
                        front, sure, by_lbl = (a, b)[held_full]["name"], "likely", "lies in it"
                at = [x + win[1].start, y + win[0].start, x + win[1].start + w, y + win[0].start + h]
                out.append(dict(
                    front=front,
                    behind=b["name"] if front == a["name"] else a["name"],
                    sure=sure,
                    by=by_lbl,
                    zone=zone[y:y + h, x:x + w].copy(),
                    at=at,
                    size=span,
                    contact=int(np.count_nonzero(exact_touch & zone)),
                    consequential=shared or abs(enc) >= STEP or bool(raw_ov) or resting,
                    minimum=max(2, round(min(max(aY-ay, aX-ax), max(bY-by_, bX-bx)) * TWO_SIDED)),
                    leans=leans,
                ))
            here = out[-len(zones):]
            if behind is not None:
                over, under = (a, b)[1 - behind]["name"], (a, b)[behind]["name"]
                if not any(m["front"] == under and m["by"] == "outline" and m["sure"] != "guess" for m in here):    # clear outlines come first
                    for m in here:
                        if m["front"] == over and m["sure"] == "sure":
                            continue
                        against = m["front"] == under and m["leans"] >= CLEAR
                        m.update(front=over, behind=under, sure="guess" if against else "likely",
                                 by="two pieces against depth" if against else "goes on behind it")
            for m in here:
                del m["leans"]
    _beside_nearer(out, rows, depth, middle)
    _agree(out)
    surfaces = {r["name"] for r in rows if r.get("role") == "scene"}
    firm = {(m["front"], m["behind"]) for m in out if m["sure"] == "sure"}
    for m in out:
        if (m["sure"] == "sure" and m["by"] == "depth" and middle[m["front"]] < middle[m["behind"]]
                and not (surfaces & {m["front"], m["behind"]})
                and (m["size"] < OUTLINE_MIN_SPAN or (m["behind"], m["front"]) not in firm)):
            m.update(sure="guess", by="depth against the whole")
    _said(rows, out)
    return out


def _beside_nearer(meets, rows, depth, middle):
    """The depth reading runs over from a much nearer thing onto what lies beside it. A place along such a thing settles nothing by depth."""
    import cv2 as cv
    import numpy as np

    reach = max(4, round(max(depth.shape) / 64))
    for m in meets:
        if m["by"] != "depth" or m["sure"] == "guess":
            continue
        x0, y0, x1, y1 = m["at"]
        win = np.s_[max(0, y0 - reach):y1 + reach, max(0, x0 - reach):x1 + reach]
        zone = np.zeros(depth[win].shape, bool)
        zone[y0 - win[0].start:, x0 - win[1].start:][:m["zone"].shape[0], :m["zone"].shape[1]] = m["zone"]
        near = np.zeros(zone.shape, np.uint8)
        for r in rows:
            if r["name"] not in (m["front"], m["behind"]) and middle[r["name"]] >= max(middle[m["front"]], middle[m["behind"]]) + 2 * STEP:
                near |= r["mask"][win].astype(np.uint8)
        if near.any() and (cv.dilate(near, np.ones((2 * reach + 1,) * 2, np.uint8)) > 0)[zone].mean() >= .5:
            m.update(sure="guess", by="depth beside a nearer thing")


def _said(rows, meets):
    """Apply explicit `stratum` hints without ever pushing an unranked `scene`/`sky` in front of a `back` object."""
    rank = {r["name"]: {"front": 1, "back": -1}.get(r.get("stratum"), 0) for r in rows if not r.get("stratum_of")}
    roles = {r["name"]: r.get("role") for r in rows}
    caller = {r["name"] for r in rows if r.get("source") == "caller"}
    for m in meets:
        if m.get("by") == "caller":
            continue
        pair = m["front"], m["behind"]
        a, b = (rank.get(n, 0) for n in pair)
        if a == b:
            continue
        winner = pair[a < b]
        loser = pair[a > b]
        if roles.get(winner) == "scene" and rank.get(winner, 0) == 0 and roles.get(loser) != "scene":
            continue
        firm = a * b < 0 and caller.issuperset(pair)
        if firm or m["sure"] in ("guess", "unknown"):
            m.update(front=winner, behind=loser, sure="sure" if firm else "likely", by="told")


def _agree(meets):
    """Places of one pair that depth leaves open follow its firm places, where those say the same or nearly all do."""
    pairs_map = {}
    for m in meets:
        pairs_map.setdefault(frozenset((m["front"], m["behind"])), []).append(m)
    for found in pairs_map.values():
        firm = {}
        for m in found:
            if m["sure"] == "sure":
                firm[m["front"]] = firm.get(m["front"], 0) + m["size"]
        front = max(firm, key=firm.get, default=None)
        if front is None or firm[front] < 4 * (sum(firm.values()) - firm[front]):
            continue
        size = max(m["size"] for m in found if m["sure"] == "sure" and m["front"] == front)
        for m in found:
            if m["front"] != front and m["sure"] != "sure" and m["by"] not in ("scene", "caller") and m["size"] < size:
                m.update(front=front, behind=m["front"], sure="likely", by="other places")


def _thickness(mask):
    import cv2 as cv
    import numpy as np

    return float(cv.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv.DIST_L2, 5).max())


def _near(mask):
    from scipy import ndimage

    return ndimage.binary_dilation(mask, iterations=4)


def _side_of(mask, ahead, below):
    import cv2 as cv
    import numpy as np
    from scipy import ndimage

    wide = cv.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    away = [ndimage.distance_transform_edt(~zone) for zone in (ahead, below)]
    marks = np.zeros(mask.shape, np.int32)
    marks[mask & (away[0] <= 2)], marks[mask & (away[1] <= 2) & (away[1] < away[0])] = 1, 2
    marks[~mask] = 3
    level = np.clip(255 - 255 * wide / max(1.0, float(wide.max())), 0, 255).astype(np.uint8)
    cv.watershed(np.dstack([level] * 3), marks)
    unset = mask & ~np.isin(marks, (1, 2))
    marks[unset] = np.where(away[0] < away[1], 1, 2)[unset]
    return mask & (marks == 1)


def _two_sided(rows, meets):
    pairs_map = {}
    for m in meets:
        if m["sure"] == "sure" and m["by"] != "caller" and m["size"] >= TWO_SIDED * max(rows[0]["mask"].shape):
            pairs_map.setdefault(frozenset((m["front"], m["behind"])), []).append(m)
    by_name = {r["name"]: r for r in rows}
    for pair, found in pairs_map.items():
        if len({m["front"] for m in found}) < 2:
            continue
        a, b = (by_name[n] for n in pair)
        if a.get("parent") == b["name"] or b.get("parent") == a["name"]:
            continue
        things = [r for r in (a, b) if r.get("role") != "scene" and not r.get("rest_of")]
        if not things:
            continue
        thing = min(things, key=lambda r: (_thickness(r["mask"]), _mask_box(r["mask"]), r["name"]))
        if thing.get("stratum_of") or thing.get("undivided"):
            continue
        ahead = [m for m in found if m["front"] == thing["name"]]
        return thing["name"], ahead, [m for m in found if m["front"] != thing["name"]]
    return None


def _cycle(rows, meets):
    after = {}
    for m in meets:
        old = after.setdefault(m["behind"], {}).get(m["front"])
        pri = 4.0 if m.get("by") == "caller" else WEIGHT[m["sure"]]
        old_pri = -1.0 if old is None else (4.0 if old.get("by") == "caller" else WEIGHT[old["sure"]])
        if old is None or pri > old_pri:
            after[m["behind"]][m["front"]] = m
    state = {}

    def visit(name, path):
        state[name] = 1
        for front, m in after.get(name, {}).items():
            if state.get(front) == 1:
                start = next(k for k, step in enumerate(path) if step["behind"] == front) if front != name else len(path)
                return path[start:] + [m]
            if front not in state and (found := visit(front, path + [m])):
                return found
        state[name] = 2
        return None

    for r in rows:
        if r["name"] not in state and (found := visit(r["name"], [])):
            return found
    return None


def _ring(rows, meets):
    long_ = TWO_SIDED * max(rows[0]["mask"].shape)
    ring = _cycle(rows, [m for m in meets if m["sure"] == "sure" and m["by"] != "caller" and m["size"] >= long_])
    if not ring or len(ring) < 3:
        return None
    by_name = {r["name"]: r for r in rows}
    fits = [
        m["front"] for m in ring
        if by_name[m["front"]].get("role") != "scene"
        and not (by_name[m["front"]].get("stratum_of") or by_name[m["front"]].get("undivided") or by_name[m["front"]].get("rest_of"))
    ]
    if not fits:
        return None
    name = min(fits, key=lambda n: _thickness(by_name[n]["mask"]))
    return name, [m for m in ring if m["front"] == name], [m for m in ring if m["behind"] == name]


def _divide(rgb, rows, meets, depth, name, ahead, below):
    import numpy as np

    row = next(r for r in rows if r["name"] == name)

    def contact_mask(group):
        out = np.zeros_like(row["mask"])
        for meeting in group:
            x0, y0, x1, y1 = meeting["at"]
            out[y0:y1, x0:x1] |= meeting["zone"]
        return out

    front = _side_of(row["mask"], contact_mask(ahead), contact_mask(below))
    halves = []
    back = row["mask"] & ~front
    if not front.any() or not back.any():
        return [r if r is not row else {**r, "undivided": True} for r in rows], meets
    apart = not (_near(front) & back).any()
    taken = {r["name"] for r in rows}
    for stratum, mask in (("back", back), ("front", front)):
        values = depth[mask]
        if apart:
            other = next(f"{name}_{k}" for k in range(2, 999) if f"{name}_{k}" not in taken)
            kind = {"name": other, "apart_from": name, "stratum": None} if stratum == "back" else {"name": name, "stratum": None}
        else:
            base = f"{name}_{stratum}"
            candidate = base if base not in taken else next(f"{base}_{k}" for k in range(2, 999) if f"{base}_{k}" not in taken)
            kind = {"name": candidate, "stratum": stratum, "stratum_of": name}
        taken.add(kind["name"])
        halves.append({
            **row, **kind, "mask": mask,
            "area": int(mask.sum()),
            "box": [int(v) for v in np.array(_mask_box(mask))[[2, 0, 3, 1]]],
            "depth": [round(float(np.percentile(values, q)), 3) for q in (10, 90)],
        })
    at = next(k for k, r in enumerate(rows) if r is row)
    rows = rows[:at] + halves + rows[at + 1:]
    for r in rows:
        if r.get("parent") == name:
            r["parent"] = max(halves, key=lambda h: int(np.count_nonzero(h["mask"] & _near(r["mask"]))))["name"]
    kept = [m for m in meets if name not in (m["front"], m["behind"])]
    fresh = [m for m in _meetings(rgb, rows, depth, {h["name"] for h in halves})
             if {m["front"], m["behind"]} != {h["name"] for h in halves}]
    return rows, kept + fresh


def _apply_caller_meetings(meets, tree, rows):
    by_name = {r["name"]: r for r in rows}
    expanded = {**tree, "parts": [*tree.get("parts", ()), *rows]}
    claimed = {}
    out = []
    for e in effective_orders(expanded, names=by_name):
        if e["by"] != "caller":
            continue
        f, b = e["front"], e["behind"]
        at = e.get("at")
        claimed.setdefault(frozenset((f, b)), []).append(at)
        if at is None:
            af, ab = _mask_box(by_name[f]["mask"]), _mask_box(by_name[b]["mask"])
            if af and ab:
                at = [min(af[2], ab[2]), min(af[0], ab[0]), max(af[3], ab[3]), max(af[1], ab[1])]
            else:
                at = [0, 0, 1, 1]
        out.append(dict(front=f, behind=b, by="caller", sure="sure", at=at,
                        size=max(at[2]-at[0], at[3]-at[1])))
    return [m for m in meets if m["by"] != "caller" and not any(
        at is None or _boxes_overlap(at, m["at"]) for at in claimed.get(frozenset((m["front"], m["behind"])), ())
    )] + out


def _back_to_front(rows, meets, depth, tree=None):
    """Sort `rows` back to front from `meets`, keeping pieces of one thing together."""
    tmp_tree = {
        "parts": [{k: v for k, v in p.items() if k != "over"} for p in (tree or {}).get("parts", ())],
        "orders": [
            {"front": m["front"], "behind": m["behind"], "by": m.get("by", "inferred"),
             "sure": 1.0 if m.get("by") == "caller" else RIGHT.get(m.get("sure", "likely"), 0.9),
             **({"at": m["at"]} if m.get("at") else {})}
            for m in meets
        ],
    }
    return stack_order(rows, tmp_tree, depth=depth, group_things=True)


def newly_met(source, rows, tree, depth, changed, before=()):
    """Orders for pairs with one of `changed` in them that touch only since paint was given to them: not in the rows of `before`, and
    neither ordered, dropped nor still asked about. What contradicts the stack of `rows` (back to front) is left out, so no order of before
    is turned round."""
    import numpy as np

    source = np.ascontiguousarray(np.asarray(source)[..., :3])
    held = [r for r in before if not r.get("rest_of")]
    known = {frozenset((o["front"], o["behind"])) for o in (*tree.get("orders", ()), *(tree.get("unsure_orders") or ()),
                                                            *(tree.get("dropped_orders") or ()), *_meetings(source, held, depth))}
    rows = [r for r in rows if not r.get("rest_of")]        # loose paint is no thing
    place = {r["name"]: i for i, r in enumerate(rows)}
    return [{"front": m["front"], "behind": m["behind"], "by": m["by"], "sure": RIGHT[m["sure"]], "at": m["at"]}
            for m in _meetings(source, rows, depth)
            if {m["front"], m["behind"]} & set(changed) and frozenset((m["front"], m["behind"])) not in known
            and m["sure"] in ("sure", "likely") and place[m["front"]] > place[m["behind"]]]


def resolve(source, rows, tree, depth, *, divide=True):
    """Return ordered rows and a tree with measured and unresolved contacts."""
    import numpy as np

    rgb = np.ascontiguousarray(np.asarray(source)[..., :3])
    tree_in = dict(tree or {})
    given = rows
    rows = sorted((dict(r) for r in rows), key=lambda r: (*(_mask_box(r["mask"]) or (0, 0, 0, 0)), r["name"]))
    meets = _meetings(rgb, rows, depth)
    meets = _apply_caller_meetings(meets, tree_in, rows)
    for _ in range(len(rows) if divide else 0):
        cut = _two_sided(rows, meets) or _ring(rows, meets)
        if cut is None:
            break
        rows, meets = _divide(rgb, rows, meets, depth, *cut)
        meets = _apply_caller_meetings(meets, tree_in, rows)
    dropped = []
    while ring := _cycle(rows, meets):
        # Never drop a caller edge if any non-caller edge exists in the cycle.
        non_caller = [m for m in ring if m.get("by") != "caller"]
        pool = non_caller or ring
        weakest = min(pool, key=lambda m: (WEIGHT[m["sure"]], m["size"]))
        meets.remove(weakest)
        dropped.append(weakest)
    rows = [{k: v for k, v in r.items() if k != "undivided" and (k != "stratum" or v in ("front", "back"))}
            for r in _back_to_front(rows, meets, depth, tree_in)]
    names = {r["name"]: r for r in rows}
    old = {p["name"]: p for p in tree_in.get("parts", ())}
    for r in given:
        old.setdefault(r["name"], {k: r.get(k) for k in ("name", "role", "depth", "parent")})
    parts = [
        dict(
            old.get(r["name"]) or old.get(r.get("stratum_of")) or {"name": r["name"]},
            name=r["name"],
            stratum=r.get("stratum"),
            stratum_of=r.get("stratum_of"),
            depth=r.get("depth"),
            parent=r.get("parent"),
            over=sorted({m["behind"] for m in meets if m["front"] == r["name"]}),
        )
        for r in rows
    ]
    parts += [dict(p, over=[]) for p in old.values() if p["name"] not in names]

    # Ask about places with real contact, once for each unresolved pair.
    settled, doubtful = {}, {}
    for m in meets:
        key = frozenset((m["front"], m["behind"]))
        if m["sure"] in ("sure", "likely"):
            settled.setdefault(key, set()).add(m["front"])
        elif m["consequential"] and m["contact"] >= m["minimum"]:
            doubtful.setdefault(key, []).append(m)
    unsolved = [max(candidates, key=lambda m: m["contact"]) for k, ms in doubtful.items()
                if (candidates := [m for m in ms if settled.get(k) != {m["front"]}])]
    unsure_list = []
    for num, m in enumerate(sorted(unsolved, key=lambda m: -m["contact"]), 1):
        a, b = sorted((m["front"], m["behind"]))
        at = m["at"]
        unsure_list.append(dict(number=num, a=a, b=b, front=m["front"], behind=m["behind"], took=m["front"],
                                at=at, size=m["size"], why=m["by"], sure=RIGHT[m["sure"]],
                                answer_if_a={"front": [a, b], "at": at}, answer_if_b={"front": [b, a], "at": at}))

    asked = [q for q in tree_in.get("questions", ()) if q.get("why") != "order"]
    asked += [
        dict(
            about=[r["apart_from"], r["name"]],
            why="one or two",
            ask=f"Are {r['apart_from']} and {r['name']} one thing, or two?",
            choices=["one thing", "two things"],
            at=r["box"],
            took="two things",
        )
        for r in rows if r.get("apart_from") in names
    ]
    for u in unsure_list:
        asked.append(dict(
            number=u["number"],
            about=[u["front"], u["behind"]],
            why="order",
            ask=f"#{u['number']}: Which is in front where they overlap, {u['a']} or {u['b']}? ({u['why']}). Set the order before lifting with changes: [{{\"front\": [\"{u['a']}\", \"{u['b']}\"]}}] (front layer first).",
            choices=[u["a"], u["b"]],
            at=u["at"],
            took=u["took"],
        ))

    def public(m):
        sure_val = 1.0 if m.get("by") == "caller" else RIGHT[m["sure"]]
        return {**{k: m[k] for k in ("front", "behind", "at", "by")}, "sure": sure_val}

    out_tree = {
        **tree_in,
        "parts": parts,
        "orders": [public(m) for m in meets],
        "unsure_orders": unsure_list,
        "questions": asked,
        "dropped_orders": [public(m) for m in dropped],
    }
    return rows, out_tree


SIGNS = {"caller": "you said so", "told": "you said what lies in front", "ends inside the parent's rim": "the farther one ends inside its outline",
         "ends inside the other": "one ends inside the outline of the other, so it may lie on it or go into it",
         "goes on behind it": "the farther one goes on at its other side",
         "lies in it": "it lies within the other", "lies on it": "it lies on the other", "lies lower": "it lies lower", "marks": "the colours at the border", "scene": "it stands before the ground",
         "outline": "the outlines", "depth": "the depth reading", "depth+lower": "the depth reading, and it lies lower",
         "other places": "the other places where they meet", "whole depth": "nothing in the picture showed it clearly",
         "depth against outline": "the depth reading, but the outlines say the other way round",
         "outline against depth": "the outlines, but the depth reading says the other way round",
         "two pieces against depth": "the farther one goes on at its other side, but the depth reading says the other way round",
         "depth against the whole": "the depth reading at this place, but as a whole it lies farther away",
         "depth beside a nearer thing": "the depth reading, which a nearer thing beside it blurs",
         "conflicting depth": "the depth reading, which contradicts itself here",
         "an edge could be resting against the lower surface": "it may only stand on the other"}
OPEN = ("ends inside the parent's rim", "ends inside the other")      # what goes into a thing and what lies on it look the same


def words(tree):
    """`(sentences, assumed)`: who was taken to lie in front of whom, and by which sign, for a caller that has not seen it yet.

    Things have the names that `changes` takes. Only things that meet are told, the ground and the sky are left out. `assumed` holds
    the sentences nothing in the picture settled: these are the ones to look at before anything is painted.
    """
    parts = {p["name"]: p for p in tree.get("parts") or ()}
    pairs_map = {}
    for o in tree.get("orders") or ():
        pair = o["front"], o["behind"]
        if all(n in parts and parts[n].get("role") not in ("scene", "sky", "background") for n in pair):
            pairs_map.setdefault(frozenset(pair), []).append(o)
    def reason(o):
        sign = SIGNS.get(o.get("by"), "nothing in the picture showed it clearly")
        return f"({'by ' if sign.startswith('the ') and not sign.startswith('the farther ') else ''}{sign})"

    lines, assumed = [], []
    for found in pairs_map.values():
        weight = {}
        for o in found:
            x0, y0, x1, y1 = o.get("at") or (0, 0, 1, 1)
            weight.setdefault(o["front"], []).append((o.get("sure", .9), max(x1 - x0, y1 - y0), o))
        ranked = sorted(weight, key=lambda n: max(w[:2] for w in weight[n]), reverse=True)
        best, *others = (max(weight[n], key=lambda w: w[:2])[2] for n in ranked)
        open_ = best.get("by") not in ("caller", "told") and (best.get("sure", .9) < RIGHT["likely"] or best.get("by") in OPEN)
        line = f"{best['front']} in front of {best['behind']} {reason(best)}"
        for o in others:                                # a layer lies before the other or behind it, not both
            line += ", but behind it" + (f" at {', '.join(map(str, o['at']))}" if o.get("at") else " in another place") + f" {reason(o)}"
        lines.append(line)
        if open_ or others:
            assumed.append(line)
    return lines, assumed


CORRECT = 'If one is wrong, say it with changes [{"front": ["THE NEARER", "THE FARTHER"]}], or give the thing stratum front or back in elements.'


def to_check(assumed):
    """What a caller has to look at before anything is painted, or nothing."""
    return "Look at these, the picture does not settle them: " + "; ".join(assumed) + ". " + CORRECT if assumed else ""


def _outline(picture, mask, colour):
    from PIL import Image
    from layer_own import grow

    picture.paste(Image.blend(picture, Image.new("RGB", picture.size, colour), .25),
                  mask=Image.fromarray(mask))
    picture.paste(colour, (0, 0, *picture.size), Image.fromarray(grow(mask, 2) & ~mask))


def render_unsure_sheet(source, rows, unsure_pairs, dest):
    """Save one numbered sheet with clean and outlined views of each contact."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps

    if not unsure_pairs:
        return None
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    picture = Image.fromarray(np.asarray(source)[..., :3].astype(np.uint8, copy=False))
    masks = {r["name"]: r["mask"] for r in rows if isinstance(r, dict) and r.get("mask") is not None}
    masks.update({r.name: r.alpha for r in rows if hasattr(r, "alpha")})
    tile = (320, 260)
    card_w, card_h = 2 * tile[0] + 12, tile[1] + 48
    columns = min(2, len(unsure_pairs))
    sheet = Image.new("RGB", (columns * card_w, 32 + math.ceil(len(unsure_pairs)/columns) * card_h), "#181c22")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "Unsure order | A in magenta, B in cyan, contact in yellow")
    records = []
    for i, u in enumerate(unsure_pairs):
        a, b = u["a"], u["b"]
        x0, y0, x1, y1 = u["at"]
        margin = max(tile) // 4
        x, y = max(0, x0-margin), max(0, y0-margin)
        box = x, y, min(picture.width, x1+margin), min(picture.height, y1+margin)
        clean = picture.crop(box)
        marked = clean.copy()
        for n, colour in [(n, c) for some, c in zip(u.get("names") or ([a], [b]), ("#ff43d8", "#21dbff")) for n in some]:
            if n in masks:
                _outline(marked, masks[n][y:box[3], x:box[2]] > 0, colour)
        ImageDraw.Draw(marked).rectangle((x0-x, y0-y, x1-x, y1-y), outline="#ffff30", width=2)
        row, col = divmod(i, columns)
        ox, oy = col * card_w, 32 + row * card_h
        draw.text((ox+4, oy), f"#{u['number']} | took {u['took']} ({u['why']})")
        draw.text((ox+4, oy+18), f"A: {a}", fill="#ff43d8")
        draw.text((ox+tile[0]+4, oy+18), f"B: {b}", fill="#21dbff")
        for j, img in enumerate((clean, marked)):
            sheet.paste(ImageOps.pad(img, tile, color="#10141a"), (ox+4+j*tile[0], oy+37))
        records.append({**{k: u[k] for k in ("number", "a", "b", "at", "took", "why")},
                        **({k: v for k, v in u.items() if k.startswith("answer_if_")} or
                           {"answer_if_a": {"front": [a, b], "at": u["at"]}, "answer_if_b": {"front": [b, a], "at": u["at"]}})})
    doc = dict(sheet="order_questions.png", json="order_questions.json", count=len(records), pairs=records)
    import layer_saves

    layer_saves.save_image(sheet, dest / doc["sheet"])
    layer_saves.save_json(doc, dest / doc["json"], indent=1, trailing_newline=True)
    return doc


def both_ways(tree, names):
    """Pairs that the found orders put in front of each other by turns, as entries of `unsure_orders`: only one of the two can be in front
    in a stack of flat layers. What the caller ordered is settled."""
    met = {}
    for e in effective_orders(tree, names=names):
        met.setdefault(frozenset((e["front"], e["behind"])), []).append(e)
    ranks = {n: k for k, n in enumerate(stack_order(sorted(names), tree, group_things=False))}
    out = []
    for pair, found in met.items():
        if len({e["front"] for e in found}) < 2 or any(e["by"] == "caller" for e in found):
            continue
        a, b = sorted(pair)
        boxes = [e["at"] for e in found if e.get("at")]
        if not boxes:
            continue
        at = [min(x[0] for x in boxes), min(x[1] for x in boxes), max(x[2] for x in boxes), max(x[3] for x in boxes)]
        times = [sum(e["front"] == n for e in found) for n in (a, b)]
        front, behind = (a, b) if ranks[a] > ranks[b] else (b, a)
        out.append(dict(a=a, b=b, front=front, behind=behind, took=front, at=at, size=max(at[2]-at[0], at[3]-at[1]), sure=.5,
                        why=f"{a} was found in front at {times[0]} places, {b} at {times[1]}",
                        answer_if_a={"front": [a, b]}, answer_if_b={"front": [b, a]}))
    return out


def framing(rows, tree):
    """[(names, name of the scenery)]: things that frame scenery (a window, an arch, the wall round them) with nothing else seen through them.
    They are part of the place they stand in, not things in front of it. The outdoors is the farthest of all, and most of it lies in openings
    that do not run on to the edge of the picture; what one sees beside or over a thing (a wall over a table) is not framed.

    Things frame scenery that lies for the most part within their outline and has most of its own edge on them; one that frames a whole piece of it inside such a frame belongs
    to it. Whatever else touches the scenery and lies behind all of them is seen through them."""
    import cv2
    import numpy as np
    from layer_own import grow

    by = {r["name"]: r for r in rows}
    ahead = {}
    for front, behind in pairs(tree, names=by):
        ahead.setdefault(front, set()).add(behind)
    small = max(1, max(np.shape(rows[0]["mask"])) // 800) if rows else 1
    masks = {n: np.asarray(r["mask"])[::small, ::small] > .5 for n, r in by.items()}
    role = lambda n: by[n].get("role")  # noqa: E731
    out = []
    deep = {n: float(np.mean(r["depth"])) for n, r in by.items() if r.get("depth") is not None}
    settled = {(o["front"], o["behind"]) for o in effective_orders(tree, names=by) if o.get("by") == "caller"}
    for far in (n for n in by if role(n) == "scene" and not any(d < deep.get(n, d) for d in deep.values())):
        count, pieces = cv2.connectedComponents(masks[far].astype(np.uint8), connectivity=8)
        whole = np.bincount(pieces[masks[far]], minlength=count)
        open_ = np.unique(np.concatenate([pieces[0], pieces[-1], pieces[:, 0], pieces[:, -1]]))
        if whole[open_].sum() * 2 >= whole.sum():
            continue
        hulls = {n: _hull_mask(masks[n]) for n in by if role(n) in ("object", "item") and far in ahead.get(n, ())}
        held = {n: np.bincount(pieces[h & masks[far]], minlength=count) for n, h in hulls.items()}
        frames = [n for n in hulls if held[n].sum() * 2 > whole.sum()]
        frames += [n for n in hulls if n not in frames and (held[n] * 2 > whole).any()
                   and any((masks[n] & hulls[f]).sum() * 2 > masks[n].sum() for f in frames)]
        rim = grow(masks[far], 2)
        edge = rim & ~masks[far]                        # a cloud or a table covers much of what lies behind it, and bounds little of it
        if not frames or (edge & np.any([masks[n] for n in frames], axis=0)).sum() * 2 <= edge.sum():
            continue
        if all((n, far) in settled for n in frames):
            continue
        if any(m not in frames and role(m) != "scene" and (masks[m] & rim).any() and not ahead.get(m, set()) & set(frames)
               and any(m in ahead[n] for n in frames) for m in by):
            continue
        out.append((sorted(frames), far))
    return out


def ask_open(rows, tree):
    """The tree with a numbered question for each thing that a run would otherwise decide by itself: a pair in front of each other by
    turns, and a frame round the scenery that would leave as a thing in front."""
    rows = [r for r in rows if r.get("mask") is not None and r.get("role") not in ("shadow", "reflection")]
    names = [r["name"] for r in rows]
    here = lambda u: all(n in names for some in u.get("names") or ([u["a"], u["b"]],) for n in some)  # noqa: E731
    scene = {r["name"] for r in rows if r.get("role") == "scene"}
    open_ = lambda names_: all(n in names for n in names_) and not scene.issuperset(names_)  # noqa: E731  a frame that became scenery is answered
    unsure = [u for u in tree.get("unsure_orders") or () if here(u) and (u.get("why") != "frame" or open_(u["names"][0]))]
    held = [[*u["names"][0], u["behind"]] for u in unsure if u.get("why") == "frame"]
    asked = [q for q in tree.get("questions") or () if q.get("why") != "frame" or q["about"] in held]
    before = (len(tree.get("unsure_orders") or ()), len(tree.get("questions") or ()), len(unsure), len(asked))
    known = {frozenset((u["a"], u["b"])) for u in unsure if u.get("why") != "frame"}
    fresh = [u for u in both_ways(tree, names) if frozenset((u["a"], u["b"])) not in known]
    number = max([u.get("number") or 0 for u in (*unsure, *asked)], default=0)
    for u in fresh:
        number += 1
        unsure.append(dict(u, number=number))
        asked.append(dict(number=number, about=[u["front"], u["behind"]], why="order", choices=[u["a"], u["b"]], at=u["at"], took=u["took"],
                          ask=f"#{number}: Which is in front where they overlap, {u['a']} or {u['b']}? ({u['why']}; assumed {u['took']} in front). To flip before lifting, add {{\"front\": [\"{u['b'] if u['took'] == u['a'] else u['a']}\", \"{u['took']}\"]}} to changes."))
    seen = {tuple(q.get("about") or ()) for q in asked if q.get("why") == "frame"}
    for frames, far in framing(rows, tree):
        if (*frames, far) in seen:
            continue
        number += 1
        at = _around([r["mask"] for r in rows if r["name"] in (*frames, far)])
        said = ", ".join(frames)
        join = {"join": [*frames, far], "role": "scene"}
        unsure.append(dict(number=number, a=said, b=far, names=[frames, [far]], front=frames[0], behind=far, took="things of their own", at=at,
                           size=max(at[2]-at[0], at[3]-at[1]), sure=.5, why="frame", answer_if_room=join))
        asked.append(dict(number=number, about=[*frames, far], why="frame", choices=["part of the room", "things of their own"], at=at,
                          took="things of their own", ask=f"#{number}: Behind {said} only {far} is seen. Do they belong to the room or ground round them, "
                          "or do they stand in front as things of their own? The room: join them with it as one scene."))
    if before == (len(unsure), len(asked), len(unsure), len(asked)):
        return tree
    return {**tree, "unsure_orders": unsure, "questions": asked}


def _around(masks):
    import numpy as np

    y0, y1, x0, x1 = _mask_box(np.any([np.asarray(m) > .5 for m in masks], axis=0))
    return [int(v) for v in (x0, y0, x1, y1)]


def _hull_mask(mask):
    import cv2 as cv
    import numpy as np

    out = np.zeros(mask.shape, np.uint8)
    cnts, _ = cv.findContours(mask.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv.fillConvexPoly(out, cv.convexHull(np.concatenate(cnts)), 1)
    return out > 0


def covers_over(layers, target_name, *, named=None, leave=None):
    """Find unrelated layers in front with paint inside the target outline or, unless covers are named, at its edge."""
    import layer_runs
    from layer_own import grow
    from layer_move import Stack

    tree = layers.tree or {}
    layers.get(target_name)
    names = set(layers.names())
    if unknown := set(leave or ()) - names:
        raise ValueError(f"leave_covers names unknown layer(s): {', '.join(sorted(unknown))}")
    named, leave = set(named or ()), set(leave or ())
    parts = tree.get("parts") or []
    target = layers.get(target_name)
    owners = layer_runs.things(parts)
    root = owners.get(target_name, target_name)
    target_links = set()
    for p in parts:
        if p["name"] == target_name:
            target_links.update(p.get("holds") or ())
            target_links.update(p.get(k) for k in ("parent", "figure", "of", "moves_with"))
            target_links.update(p.get("held_by") or ())
        if target_name in (p.get("moves_with"), p.get("of")) or any(
            target_name in (p.get(k) or ()) for k in ("held_by", "holds")
        ):
            target_links.add(p["name"])
    visible_stack = layers.ordered()
    actual = {la.name: i for i, la in enumerate(visible_stack)}
    ordered = stack_order(visible_stack, tree, group_things=False)
    indexes = {la.name: i for i, la in enumerate(ordered)}
    box = target.bbox()
    result = dict(target=target_name, all_covers=[], named_covers=[], unnamed_covers=[], left_on=[], linked=[], touching=[],
                  to_remove=[], by_reason={})
    if box is None and not named:
        return result
    x, y, x1, y1 = box or (0, 0, 0, 0)
    x, y, x1, y1 = max(0, x - 2), max(0, y - 2), min(layers.width, x1 + 2), min(layers.height, y1 + 2)
    win = (slice(y, y1), slice(x, x1))
    outline = _hull_mask(target.alpha[win] > 0)
    edge = grow(target.alpha[win] > 0, 2)
    clips = Stack(layers) if layers.has_clips() else None
    for la in reversed(ordered):
        n = la.name
        if n == target_name or (n not in named and indexes[n] <= indexes[target_name]):
            continue
        if not la.visible or la.blend != "normal" or not la.opacity or la.extra.get("rest_only") or la.bbox() is None:
            continue
        linked = n not in named and (la.role == "part" or n in target_links or owners.get(n, n) == root)
        reason = "in front, with paint inside the outline"
        if n not in named:
            if actual[n] <= actual[target_name]:
                continue
            if clips and (cb := la.bbox()) and clips.rows.get(n, {}).get("clip_to"):
                cx, cy, cx1, cy1 = cb
                lx, ly, rx, ry = max(x, cx), max(y, cy), min(x1, cx1), min(y1, cy1)
                if lx >= rx or ly >= ry or not (
                    (clips.rest_alpha(n)[ly-cy:ry-cy, lx-cx:rx-cx] > 1/255)
                    & outline[ly-y:ry-y, lx-x:rx-x]).any():
                    continue
            elif not ((la.alpha[win] > 1 / la.opacity) & outline).any():
                if linked or not ((la.alpha[win] * la.opacity >= .05 * 255) & edge).any():
                    continue
                reason = "in front, touching its edge"
                if named and n not in leave:
                    result["touching"].append(n)
                    result["by_reason"][n] = reason + "; name it in covers if it hides a part"
                    continue
        if linked and n not in leave:
            result["linked"].append(n)
            result["by_reason"][n] = f"belongs to {target_name} and stays on; name it in covers to take it off"
            continue
        result["all_covers"].append(n)
        result["by_reason"][n] = "named" if n in named else reason
        if n in leave:
            result["left_on"].append(n)
        else:
            result["to_remove"].append(n)
            result["named_covers" if n in named else "unnamed_covers"].append(n)
    return result


def render_covers_sheet(picture, layers, target_name, cover_info, dest):
    """Mark which covers will come off, and which the caller keeps on."""
    import numpy as np
    from PIL import Image, ImageDraw

    picture = Image.fromarray(np.asarray(picture)[..., :3].astype(np.uint8, copy=False))
    width, height = picture.size
    covers = [*cover_info["all_covers"], *cover_info["linked"], *cover_info["touching"]]
    sheet = Image.new("RGB", (max(width, 440), height + 32 + 20 * len(covers)), "#181c22")
    draw = ImageDraw.Draw(sheet)
    _outline(picture, layers.get(target_name).alpha > 0, "#48f878")
    for i, name in enumerate(covers, 1):
        if name in cover_info["left_on"]:
            colour, status = "#b4b4b4", "leaving on"
        elif name in cover_info["linked"]:
            colour, status = "#b4b4b4", "belongs to it, staying on (name it in covers to take it off)"
        elif name in cover_info["touching"]:
            colour, status = "#b4b4b4", "touches its edge, staying on (name it in covers if it hides a part)"
        elif name in cover_info["unnamed_covers"]:
            colour, status = "#ff741e", "unnamed, taking off"
        else:
            colour, status = "#24e2ff", "named, taking off"
        layer = layers.get(name)
        box = layer.bbox()
        x, y, x1, y1 = box
        crop = picture.crop(box)
        _outline(crop, layer.alpha[y:y1, x:x1] > 0, colour)
        picture.paste(crop, (x, y))
        draw.text((12, height + 8 + 20*i), f"#{i} {name} | {status}", fill=colour)
        ImageDraw.Draw(picture).text((x, y), f"#{i} {name}", fill=colour, stroke_width=1, stroke_fill="black")
    sheet.paste(picture, (0, 0))
    draw.text((12, height+8), f"Target: {target_name} | use leave_covers to keep a layer on", fill="#48f878")
    path = Path(dest) / "covers_sheet.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    import layer_saves

    layer_saves.save_image(sheet, path)
    return path
