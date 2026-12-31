"""Rest layers and explicitly numbered reviews of their visible paint."""

from __future__ import annotations

import copy
import re
from functools import reduce

import cv2 as cv
import numpy as np
from scipy import ndimage

import layer_own
from mask_distance import precise_distance

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
OUTLINE = .006  # of the longer side: how far a drawn outline reaches past the mask of its thing, and half of how wide it is
PAINT = 6  # maximum per RGB channel for a local continuation of the same paint
DEPTH = .05  # depth values are normalized, larger means closer


def _components(mask, pad=1, *, group_thin_gap=0):
    x0, y0, x1, y1 = layer_own.box(mask)
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    labels, stats = cv.connectedComponentsWithStats(sub, connectivity=8)[1:3]
    next_id = len(stats) - 1
    if group_thin_gap > 0 and next_id > 1:
        # Group nearby thin fragments (such as parallel harp strings) into one review item.
        thin = np.zeros_like(sub)
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 24:
                continue
            comp = (labels[y:y+h, x:x+w] == i).astype(np.uint8)
            if float(cv.distanceTransform(np.pad(comp, 1), cv.DIST_L2, 3).max()) < 6.0:
                thin[y:y+h, x:x+w] |= comp
        if thin.any():
            k = 2 * group_thin_gap + 1
            grown = cv.dilate(thin, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
            groups = cv.connectedComponents(grown, connectivity=8)[1]
            merged = np.zeros_like(labels)
            next_id, group_map = 0, {}
            for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
                comp = labels[y:y+h, x:x+w] == i
                if thin[y:y+h, x:x+w][comp].any():
                    gid = int(groups[y:y+h, x:x+w][comp][0])
                    if gid not in group_map:
                        next_id += 1
                        group_map[gid] = next_id
                    merged[y:y+h, x:x+w][comp] = group_map[gid]
                else:
                    next_id += 1
                    merged[y:y+h, x:x+w][comp] = next_id
            labels = merged
    labels_p = np.pad(labels, pad)
    for gid in range(1, next_id + 1):
        ys, xs = np.nonzero(labels == gid)
        if not len(xs):
            continue
        bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bounds = (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0)
        yield bounds, int(len(xs)), labels_p[by0:by1 + 2 * pad, bx0:bx1 + 2 * pad] == gid


def _hull_mask(mask):
    pts = np.argwhere(mask)
    if len(pts) < 3:
        return mask.copy()
    out = np.zeros(mask.shape, np.uint8)
    cv.fillConvexPoly(out, cv.convexHull(pts[:, ::-1].astype(np.int32)), 1)
    return out > 0


def keep_relevant(mask, named_masks, cast_masks=(), *, gap=3):
    """Split candidate unowned pixels into (relevant, away) using picture geometry only:
    components that touch a named thing (across `gap`), touch its cast, or lie inside its convex hull."""
    mask = np.asarray(mask, bool)
    if not mask.any() or not named_masks:
        return np.zeros_like(mask), mask.copy()
    anchor = np.zeros_like(mask)
    for m in named_masks:
        mb = np.asarray(m, bool)
        if mb.any():
            anchor |= layer_own.grow(mb, gap) | _hull_mask(mb)
    for c in cast_masks:
        cb = np.asarray(c, bool)
        if cb.any():
            anchor |= layer_own.grow(cb, 2)
    _, labels = cv.connectedComponents(mask.astype(np.uint8), connectivity=8)
    hits = set(np.unique(labels[mask & anchor])) - {0}
    kept = np.isin(labels, list(hits)) if hits else np.zeros_like(mask)
    return kept, mask & ~kept


def _window(array, bounds, pad=1, fill=0):
    x0, y0, x1, y1 = bounds
    h, w = array.shape[:2]
    out = array[max(0,y0-pad):y1+pad, max(0,x0-pad):x1+pad]
    edges = ((max(0,pad-y0), max(0,y1+pad-h)), (max(0,pad-x0), max(0,x1+pad-w)))
    return np.pad(out, edges + ((0, 0),)*(array.ndim-2), constant_values=fill)


def _same(picture, piece, edge):
    return picture is not None and np.max(np.abs(
        np.median(picture[piece], axis=0) - np.median(picture[edge], axis=0))) <= PAINT


def _front(f, b, local, depth, parts, orders, bounds):
    front, back = parts[f-1].get("name"), parts[b-1].get("name")
    directions = set()
    for order in orders or ():
        a, c = order["front"], order["behind"]
        at = order.get("at")
        if {a, c} == {front, back} and (order.get("by") == "caller" or (at and order.get("sure", 0) >= .9)):
            if at is None or (at[0] <= bounds[0] and at[1] <= bounds[1] and at[2] >= bounds[2] and at[3] >= bounds[3]):
                directions.add(a)
    if directions:
        return directions == {front}
    return (depth is not None and np.quantile(depth[local == f], .1)
            > np.quantile(depth[local == b], .9) + DEPTH)


def claim_edges(owner, parts, depth=None, rgb=None, orders=()):
    rest = owner == 0
    claimed = 0
    if not rest.any() or rgb is None:
        return {"claimed_px": claimed}
    for bounds, area, piece in _components(rest):
        x0, y0, x1, y1 = bounds
        if area < 4 or max(x1-x0, y1-y0) < 4:
            continue
        # A line has no two-pixel interior. A hole, patch or tiny detached object stays editable.
        if precise_distance(~piece).max() >= 2:
            continue
        local = _window(owner, bounds, fill=-1)
        ring = (cv.dilate(piece.astype(np.uint8), CROSS) > 0) & ~piece
        neighbours = np.unique(local[ring & (local > 0)])
        picture = _window(rgb[..., :3], bounds)
        depths = _window(depth, bounds) if depth is not None else None
        for i in neighbours:
            touches = ring & (local == i)
            if not np.all((cv.dilate(touches.astype(np.uint8), CROSS, iterations=2) > 0)[piece]) or not _same(picture, piece, touches):
                continue
            soft = parts[i-1].get("soft")
            # At an outer edge require the actual finder mask to cross the whole line.
            # At a shared edge also require observed front order, rather than the front name or proximity.
            if len(neighbours) == 1:
                certain = soft is not None and (_window(soft, bounds)[piece] > .5).all()
            else:
                certain = all(j == i or _front(i, j, np.where(ring, local, 0), depths, parts, orders, bounds)
                              for j in neighbours)
            if certain:
                owner[y0:y1, x0:x1][piece[1:-1, 1:-1]] = i
                claimed += area
                break
    return {"claimed_px": claimed}


def _updated(row, mask, depth):
    from layer_parts import measured

    facts = (measured(mask, depth) if depth is not None
             else dict(area=int(mask.sum()), box=layer_own.box(mask)))
    return dict(row, mask=mask, whole=mask, **facts)


def _beyond_chance(shown, places, free, step):
    """(share of `places` (y, x) where `shown(y, x)` holds, the same beside them): on bricks or leaves much is met by chance. `free`: bool, where
    beside counts, `step`: px."""
    (y, x), (h, w) = places, free.shape
    beside = []
    for far in (5, 8, 11):
        for turn in np.arange(8) * np.pi / 4 + far:
            v, u = y + round(far * step * np.sin(turn)), x + round(far * step * np.cos(turn))
            inside = (v >= 0) & (v < h) & (u >= 0) & (u < w)
            inside[inside] = free[v[inside], u[inside]]
            if inside.any():
                beside.append(shown(v, u, inside).mean())
    return shown(y, x, np.ones(len(y), bool)).mean(), np.mean(beside) if beside else 0


def _sized_pieces(mask):
    labels, stats = cv.connectedComponentsWithStats(np.asarray(mask).astype(np.uint8), connectivity=8)[1:3]
    large = stats[:, cv.CC_STAT_AREA] > (2 * OUTLINE * max(mask.shape)) ** 2
    large[0] = False
    return labels, large


def pieces(mask):
    """What of `mask` somebody could name: connected pieces larger than an outline-width square."""
    labels, large = _sized_pieces(mask)
    return large[labels]


def loose_ground(mask, outline, *, all_small=False):
    """Small changed pieces separated from the lifted outline stay as source paint."""
    outside = mask & ~outline
    if not outside.any():
        return outside
    labels, leave = _sized_pieces(outside)
    if all_small:
        leave[:] = False
    edge = ndimage.binary_dilation(outline, structure=np.ones((3, 3), bool)) & ~outline
    leave[np.unique(labels[edge])] = True
    leave[0] = True
    return ~leave[labels]


def _went_along_task(task):
    before, after, whole, taken, known = task
    return went_along(before, after, whole, [{"role": "object", "mask": taken}], known)[0]


def went_along(before, after, whole, rows, known=None):
    """([bool (H, W)], bool, bool, bool): solid paint that nobody owns and that left the picture together with `whole` (bool), such as a can on a bench
    or a pillar beside somebody, each piece a thing of its own; then the paint of the ground, which the drawing only made darker or lighter or
    which runs on into what stays; then parts of that with a line round them, which may be something else, and pieces of which the drawing does not
    tell whether they left; then things that the drawing did anew and that stay. A thin piece along `whole` that the drawing does not show is in
    none of them: it is the outline of what left. Small detached pieces are handled by `loose_ground` on the selected join.
    `rows`: what stays. `known`: bool, what has an owner or an answer. Smaller pieces stay with the ground."""
    from layer_paint import STRAND, grown
    from layer_shadow import shadow_evidence

    before, after = (np.ascontiguousarray(np.asarray(p)[..., :3]) for p in (before, after))
    taken = reduce(np.logical_or, [r["mask"] for r in rows if r.get("role") != "scene"], whole)
    off = cv.absdiff(before, after).max(axis=2)
    changed = (off > PAINT) & ~whole
    square = np.ones((5, 5), np.uint8)

    def steps(picture):
        soft = cv.GaussianBlur(picture, (0, 0), .7).astype(np.float32)
        return np.maximum(*(np.abs(np.gradient(soft, axis=a)).max(axis=2) for a in (0, 1)))

    line = steps(before)
    edge, still = (cv.dilate(e, square) > PAINT for e in (line, steps(after)))
    beside = cv.dilate(taken.astype(np.uint8), square) > 0
    beside[[0, 1, -2, -1]] = beside[:, [0, 1, -2, -1]] = True             # the picture's own end is no outline
    inner = changed & (line <= STRAND)                  # a line parts a can from the shade it stands in: each field is judged by itself
    a, b = before.astype(np.float32), after.astype(np.float32)             # the same paint, evenly darker or lighter: the ground
    light = (a * b).sum(axis=2) / np.maximum((b * b).sum(axis=2), 36)
    uneven = np.abs(light - cv.GaussianBlur(light, (0, 0), 2)) * b.mean(axis=2)
    shade = np.maximum(np.abs(a - light[..., None] * b).max(axis=2) - .04 * a.mean(axis=2), uneven - .06 * a.mean(axis=2)) <= PAINT / 2
    fields, n = ndimage.label(ndimage.binary_erosion(inner))               # where a line has a gap of a pixel or two they are still two
    share = lambda m: np.bincount(fields.ravel(), m.ravel(), n + 1)  # noqa: E731
    ends = fields > 0
    ends &= ~ndimage.binary_erosion(ends) & ~beside
    size, free, bare = share(fields > 0), share(ends), share(ends & ~edge)
    of = lambda which: ndimage.binary_dilation(which[fields] & (fields > 0), iterations=2) & inner  # noqa: E731
    near = ndimage.binary_dilation(whole, iterations=4)
    even, runs_on = share(shade) > .5 * size, (free > 0) & (bare > .5 * free)            # no line between it and what stays: one paint with that
    narrow = ndimage.binary_opening(inner & shade & ~ndimage.binary_dilation(fields > 0, iterations=2), np.ones((3, 3)))    # no room for a field
    ground, unsure = of(even | runs_on) | narrow, of(even & (free > 0) & (np.maximum(bare, share(ends & still)) <= .2 * free) & (share(near) > 0))    # its lines left with it
    out, band, (h, w) = [], max(2, round(max(whole.shape) / 600)), whole.shape
    along = grown(whole, 2 * OUTLINE)
    redrawn, painted, untold = (np.zeros_like(whole) for _ in range(3))
    loose = changed & ~(taken | ground)
    if known is not None:
        loose &= ~known
        unsure &= ~known
    wide = lambda m: ndimage.binary_opening(m, iterations=band + 1)  # noqa: E731
    core = wide(loose)                                  # thinner is the edge of the thing that left
    loose &= ndimage.binary_dilation(core, iterations=band + 2)
    ground_here = ground & ndimage.binary_dilation(wide(ground), iterations=band + 2)     # less, enclosed in a thing, is a speck of the thing
    solid = shadow_evidence(before, after, changed)[1]
    labels, n = ndimage.label(loose, np.ones((3, 3)))
    of_core, of_solid = (np.bincount(labels[m], minlength=n + 1) for m in (core, core & solid))
    for k in np.flatnonzero((of_core >= 36) & (of_solid > .5 * of_core)):
        full = ndimage.binary_fill_holes(labels == k)
        piece = full & ~(taken | ground_here | (off == 0))       # what the drawing kept stays where it is, pixel for pixel
        piece &= ~ndimage.binary_propagation(~piece, mask=~piece | shade & inner)            # what is left of the ground along its edge
        rim = piece & ~ndimage.binary_erosion(piece) & (cv.dilate((full & (off == 0)).astype(np.uint8), square) == 0)
        at = np.nonzero(piece)
        if not len(at[0]):
            continue
        few = slice(None, None, len(at[0]) // 1000 + 1)
        own = before[at][few].astype(np.int16)

        def paint(y, x, use, own=own):                  # its own paint, a pixel or two off
            y, x = y[use], x[use]
            return reduce(np.minimum, (np.abs(after[np.clip(y + v, 0, h - 1), np.clip(x + u, 0, w - 1)] - own[use]).max(axis=1)
                                       for v in range(-2, 3) for u in range(-2, 3))) <= 3 * PAINT
        shown, chance = _beyond_chance(paint, (at[0][few], at[1][few]), ~taken, band)
        lines, usual = _beyond_chance(lambda y, x, use: still[y[use], x[use]], np.nonzero(rim), ~taken, band) if rim.any() else (0, 0)
        told = (shown - chance) / max(1 - chance, .01)
        if told > .25 or lines > usual + .5:            # a pot that was only drawn anew still has its paint, or its outline where nothing else has lines
            redrawn |= piece
            if told > .25:
                painted |= piece
        elif (piece & near).any() and 2 * np.count_nonzero(piece & along) > np.count_nonzero(piece) \
                and ndimage.distance_transform_edt(np.pad(piece, 1)).max() <= OUTLINE * max(h, w):
            continue
        elif not pieces(piece).any():                   # no separate layer or question
            continue
        elif told > .1:
            untold |= piece
        else:
            out.append(piece)
    if painted.any():                                   # the outline of what left runs along it, and is not put back with it
        redrawn &= ~(painted & grown(whole, OUTLINE))
        redrawn &= ndimage.binary_dilation(wide(redrawn), iterations=band + 2)            # no crumbs of the one between crumbs of the other
    return out, ground, pieces(wide(unsure) | untold), redrawn


def cut_losses(source, backing, proposals, available, blocked, cut, pixel_art=None):
    """Verify missing objects with source cutouts. A difference mask only asks where to look."""
    if not cut:
        return []
    asks = []
    for piece in proposals:
        x0, y0, x1, y1 = layer_own.box(piece)
        dx, dy = max(9, round(.35 * (x1 - x0))), max(9, round(.35 * (y1 - y0)))
        asks.append(np.s_[max(0, y0-dy):y1+dy, max(0, x0-dx):x1+dx])
    if not asks:
        return []
    nearby = reduce(np.logical_or, proposals)
    crops = []
    for piece, win in zip(proposals, asks):
        # Give the cutout an uncluttered view of this proposal. Its own paint
        # still comes from the source, and so does everything outside the competing pieces.
        competitors = nearby[win] & ~ndimage.binary_dilation(piece[win], iterations=3)
        crops.append(np.where(competitors[..., None], backing[win], source[win]) if competitors.any() else source[win])
    if not (mattes := cut(crops)):
        return []
    done, out = blocked.copy(), []
    for piece, win, matte in zip(proposals, asks, mattes):
        if matte is None or matte.shape != source[win].shape[:2]:
            continue
        clips = matte > .5
        labels, count = ndimage.label(clips, np.ones((3, 3)))
        ids = np.bincount(labels[piece[win] & clips], minlength=count + 1)
        ids[0] = 0
        take = labels == ids.argmax()
        if not ids.max() or 2 * ids.max() < piece.sum() or take.sum() > 4 * piece.sum():
            continue
        if np.any(take & (~available[win] | done[win])):
            continue
        changed = np.abs(source[win].astype(np.int16) - backing[win]).max(axis=2) > 14
        if 2 * np.count_nonzero(take & changed) <= take.sum():
            continue
        mask = np.zeros_like(done)
        mask[win] = take
        if pixel_art:
            import pixel_layers

            mask = pixel_layers.Cells(pixel_art, mask.shape).whole(mask)
            if np.any(mask & (done | ~available)):
                continue
        done |= mask
        out.append(mask)
    return out


def scene_paint(rows, tree, mask, depth=None, *, apart=False):
    """Mark unexplained paint inside a surface for review without moving pixels. `apart`: paint in a rest that is there already gets a row of its own."""
    if not mask.any():
        return rows, 0
    solids = [r["mask"] for r in rows if r.get("role") not in ("scene", "shadow", "reflection")]
    if solids:
        mask = mask & ~np.any(solids, axis=0)
    parts = {p["name"]: p for p in tree["parts"]}
    reserved = parts.keys() | {r["name"] for r in rows}
    result, added = [], 0
    for row in rows:
        if row.get("role") != "scene" or row.get("rest_of") and not apart:
            result.append(row)
            continue
        inside = row["mask"] & mask
        keep = row["mask"] & ~inside
        if inside.sum() < (1 if apart else 36) or not keep.any():
            result.append(row)
            continue
        base = row.get("rest_of") or row["name"]
        stem = layer_own.named(f"{base}_paint")
        name = next(n for n in (stem, *(f"{stem}_{k}" for k in range(2, len(reserved) + 3))) if n not in reserved)
        reserved.add(name)
        row = _updated(row, keep, depth)
        paint = _updated({"name": name, "word": None, "role": "scene", "parent": None, "rest_of": base,
                          "score": 0, "source": "unowned", "depth": row.get("depth"), "soft": inside.astype(np.float32),
                          "say": "paint without a named owner"}, inside, depth)
        if row["name"] in parts:
            parts[row["name"]].update(box=row["box"], area=row["area"])
        tree["parts"].append({k: paint[k] for k in ("name", "role", "parent", "rest_of", "depth", "box", "area", "say")})
        result.extend((row, paint))
        added += int(inside.sum())
    return result, added


def prepare(rows, tree, depth, rgb):
    """Review an earlier proposal without another find. Old remainder rows roll back into one rest."""
    from layer_parts import claim_remainder

    tree = copy.deepcopy(tree)
    parts = {p["name"]: p for p in tree["parts"]}
    result = list(rows)
    summary = []
    parents = {}
    for row in rows:
        n = row["name"]
        parent = row.get("rest_of") or row.get("parent")
        if parent and (row.get("rest_of") or re.fullmatch(re.escape(parent) + r"_remainder(?:_\d+)?", n)):
            parents.setdefault(parent, []).append(row)
    for parent, rests in parents.items():
        # An existing rest has already been reviewed for automatic edges. A second look must not change it.
        if len(rests) == 1 and rests[0].get("rest_of"):
            continue
        old = {r["name"] for r in rests}
        siblings = [r for r in result if r["name"] not in old and r.get("role") not in ("scene", "shadow", "reflection")
                    and (r.get("of") == parent or r.get("parent") == parent)]
        owner = np.full(rests[0]["mask"].shape, -1, np.int32)
        for r in rests:
            owner[r["mask"]] = 0
        for i, row in enumerate(siblings, 1):
            owner[row["mask"]] = i
        facts = claim_remainder(owner, siblings, depth, rgb=rgb, orders=tree.get("orders"))
        rest = owner == 0
        updates = {}
        for i, row in enumerate(siblings, 1):
            if not np.array_equal(row["mask"], owner == i):
                updates[row["name"]] = _updated(row, owner == i, depth)
        name = f"{parent}_rest"
        while name in parts and name not in old:
            name += "_"
        row = None
        if rest.any():
            keep = {k: v for k, v in rests[0].items() if k not in ("id", "moves_with", "stratum", "stratum_of")}
            row = _updated(dict(keep, name=name, parent=parent, rest_of=parent, words={}), rest, depth)
        first = rests[0]["name"]
        result = [v for r in result for v in ([row] if row is not None and r["name"] == first else
                   [] if r["name"] in old else [updates.get(r["name"], r)])]
        replaced = []
        for p in tree["parts"]:
            n = p["name"]
            if n == first and row is not None:
                new = {k: v for k, v in p.items() if k not in ("id", "moves_with", "stratum", "stratum_of")}
                replaced.append(dict(new, name=name, parent=parent, rest_of=parent, box=row["box"], area=row["area"]))
            elif n not in old:
                if n in updates:
                    p.update(box=updates[n]["box"], area=updates[n]["area"])
                replaced.append(p)
        tree["parts"] = replaced
        for p in (*tree["parts"], *result):
            for field in ("parent", "of", "on"):
                if p.get(field) in old:
                    p[field] = name if rest.any() else parent
            if "over" in p:
                p["over"] = [n for n in p["over"] if n not in old]
        tree["orders"] = [o for o in tree.get("orders", []) if not old.intersection((o["front"], o["behind"]))]
        tree["round"] = list(dict.fromkeys(name if n in old else n for n in tree.get("round", ())
                                          if rest.any() or n not in old))
        summary.append({"rest": name, **facts})
    return result, tree, summary


def describe(rgb, rows, previous=()):
    """Return a stable, JSON-ready ledger. IDs of reviewed pieces are never recycled."""
    rows = [r if "area" in r else dict(r, area=int(np.count_nonzero(r["mask"]))) for r in rows]
    by_name = {r["name"]: r for r in rows}
    prior = {(x["layer"], tuple(x["point"]), tuple(x["box"]), x["pixels"]): x["piece"]
             for x in previous if "piece" in x}
    next_id = max((x.get("piece", x.get("last_piece", 0)) for x in previous), default=0)
    owner = np.full(rgb.shape[:2], -1, np.int32)
    for i, r in enumerate(rows):
        if r.get("role") not in ("shadow", "reflection"):
            owner[r["mask"]] = i
    ledger = []
    for row in rows:
        parent = row.get("rest_of")
        if not parent:
            continue
        local_parts = {i for i, r in enumerate(rows) if r["name"] != row["name"] and
                       (r["name"] == parent or parent in (r.get("of"), r.get("parent")))}
        scene = row.get("role") == "scene"
        if scene:
            local_parts = {i for i, r in enumerate(rows) if r.get("role") not in ("scene", "shadow", "reflection")}
        pad = 6 if scene else 1
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)) if scene else CROSS
        named_area = sum(rows[i]["area"] for i in local_parts)
        tiny_count = tiny_area = 0
        for bounds, area, mask in _components(row["mask"], pad=pad, group_thin_gap=14 if scene else 0):
            # Gather specks and thin slivers that cannot be read at 1:1 into the summary line.
            if area < 24 or (area <= 48 and float(cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 3).max()) < 2.2):
                tiny_count += 1
                tiny_area += area
                continue
            ring = (cv.dilate(mask.astype(np.uint8), kernel) > 0) & ~mask
            vicinity = _window(owner, bounds, pad=pad, fill=-1)
            picture = _window(rgb[..., :3], bounds, pad=pad)
            nearby, counts = np.unique(vicinity[ring], return_counts=True)
            offers = []
            for i, _ in sorted(zip(nearby, counts), key=lambda v: (-v[1], v[0])):
                if i in local_parts:
                    n = rows[i]["name"]
                    same = _same(picture, mask, ring & (vicinity == i))
                    offers.append({"to": n, "why": ("touches " + n + (", same colour at the edge" if same else ""))})
            limit = max((by_name[o["to"]]["area"] for o in offers[:2]), default=0)
            big = area > limit and area >= max(64, round(.03 * named_area))
            sub_m = mask[pad:-pad, pad:-pad] if pad else mask
            sub_n, sub_labels = cv.connectedComponents(sub_m.astype(np.uint8), connectivity=8)
            pts = []
            for k in range(1, sub_n):
                sy, sx = np.argwhere(sub_labels == k)[0]
                pts.append((int(sx + bounds[0]), int(sy + bounds[1])))
            point = pts[0]
            extra = {"points": pts} if len(pts) > 1 else {}
            ledger.append(dict(layer=row["name"], of=parent, box=bounds, point=point, pixels=area,
                               offers=offers[:2], **extra, **({"note": "not named yet"} if big else {})))
        if tiny_count:
            ledger.append(dict(layer=row["name"], of=parent, flecks=tiny_count, pixels=tiny_area))
    ledger.sort(key=lambda p: ("flecks" in p, -p["pixels"], p["layer"], p.get("box", ())))
    for item in ledger:
        if "flecks" in item:
            continue
        key = (item["layer"], item["point"], item["box"], item["pixels"])
        number = prior.get(key)
        if number is None:
            next_id += 1
            number = next_id
        item["piece"] = number
    return ledger, next_id


def selection(row, item, *, cropped=False):
    """Resolve the exact saved component(s) and refuse a stale or mismatched piece."""
    x0, y0, x1, y1 = item["box"]
    win = np.s_[y0:y1, x0:x1]
    labels = cv.connectedComponents(row["mask"][win].astype(np.uint8), connectivity=8)[1]
    pts = item.get("points") or [item["point"]]
    wanted = {int(labels[y - y0, x - x0]) for x, y in pts} - {0}
    selected = np.isin(labels, list(wanted)) if wanted else np.zeros_like(labels, bool)
    if not wanted or int(selected.sum()) != item["pixels"]:
        raise ValueError(f"piece {item['piece']} no longer matches its saved outline; look at the latest proposal")
    return selected if cropped else layer_own.place(selected, row["mask"].shape, win)


def ledger(rgb, rows, tree):
    old = tree.get("leftovers") or {}
    return describe(rgb, rows, [*old.get("pieces", ()), {"last_piece": old.get("last_piece", 0)}])


def _layer(source, name, mask, *, word=None, link=None):
    parent = source["rest_of"]
    row = {k: source[k] for k in ("depth",) if k in source}
    row.update(name=name, word=word or name.replace("_", " "), words={}, score=0, role="object",
               of=parent, parent=parent, source="caller", mask=mask, soft=mask.astype(np.float32))
    if link:
        row["moves_with"] = {"to": link, "why": "caller placement"}
    return row


def place(rgb, rows, tree, depth, items, moves):
    from layer_discover import _apply_give_to
    from paths import valid_layer_name

    by_name = {r["name"]: r for r in rows}
    names = {p["name"] for p in tree["parts"]} | by_name.keys()
    pieces = {r["piece"]: r for r in items if "piece" in r}
    moves = [moves] if isinstance(moves, dict) else moves
    planned = {m["name"] for m in moves if m.get("name")}
    new, selections, answer = {}, {}, []
    for move in moves:
        cmd = dict(move)
        ref = cmd.get("piece")
        if isinstance(ref, str) and ref.isdecimal():
            ref = int(ref)
        if not isinstance(ref, int) or isinstance(ref, bool) or not pieces and not items and not (tree.get("leftovers") or {}).get("last_piece"):
            if "moves_with" in cmd or "name" in cmd:
                raise ValueError("name or moves_with needs the number of a piece in NAME_rest")
            answer.append(cmd)
            continue
        if ref not in pieces or ref in selections:
            raise ValueError(f"piece {ref} is missing or was placed twice; use the latest rest sheet or an L-prefixed layer ID")
        item = pieces[ref]
        source = by_name[item["layer"]]
        selections[ref] = selection(source, item)
        if (target := cmd.get("to")) and target not in by_name:
            strata = [p["name"] for p in tree["parts"] if p.get("stratum_of") == target and p["name"] in by_name]
            if strata:
                near = layer_own.grow(selections[ref], 6)
                cmd["to"] = max(strata, key=lambda n: int((near & by_name[n]["mask"]).sum()))
        if "to" not in cmd:
            link = cmd.get("moves_with")
            name = cmd.get("name") or f"{source['rest_of']}_piece_{ref}"
            if not valid_layer_name(name) or name in names:
                raise ValueError(f"piece {ref} needs an unused layer name")
            if link and link not in planned and (link not in by_name or by_name[link].get("rest_of")
                                                  or by_name[link]["role"] in ("shadow", "reflection")):
                raise ValueError(f"piece {ref} needs a named solid part to move with, got {link!r}")
            names.add(name)
            new[name] = _layer(source, name, np.zeros_like(source["mask"]), link=link)
            cmd["to"] = name
        if set(cmd) - {"piece", "name", "moves_with", "to", "from"} or cmd.get("from", item["layer"]) != item["layer"]:
            raise ValueError(f"piece {ref} uses its saved mask and belongs to {item['layer']!r}")
        answer.append({**cmd, "piece": ref, "from": item["layer"]})
    # Put each new raster in its donor's slot, preserving the old layers' relative order.
    for cmd in answer:
        if cmd["to"] in new:
            donor = next(i for i, r in enumerate(rows) if r["name"] == cmd["from"])
            rows = [*rows[:donor], new.pop(cmd["to"]), *rows[donor:]]
    return _apply_give_to(rgb, rows, tree, depth, answer, selected=selections)


def name_pieces(rgb, rows, tree, depth, items, requests, workdir, priority):
    """Run a single finder batch of the caller's words on masked, enlarged piece crops."""
    import tempfile

    from layer_discover import _apply_give_to
    from layer_parts import look_for

    by_piece = {r["piece"]: r for r in items if "piece" in r}
    by_name = {r["name"]: r for r in rows}
    missing = [r["piece"] for r in requests if r["piece"] not in by_piece]
    if missing:
        raise ValueError(f"unknown rest piece(s) {missing}; use the latest sheet")
    things = [{"mask": selection(by_name[by_piece[r["piece"]]["layer"]], by_piece[r["piece"]]),
               "words": r["words"], "only": True, "context": True} for r in requests]
    with tempfile.TemporaryDirectory(prefix="leftover-find-", dir=workdir) as tmp:
        finds = look_for(rgb, things, tmp, priority=priority)
    used = {p["name"] for p in tree["parts"]} | by_name.keys()
    report, moves, selected = [], [], {}
    for request, thing, found in zip(requests, things, finds):
        number = request["piece"]
        item = by_piece[number]
        source = by_name[item["layer"]]
        available = thing["mask"].copy()
        # Resolve overlapping word masks by pixel confidence instead of list order.
        per_word = []
        for word in request["words"]:
            norm_w = " ".join(word.lower().split())
            candidates = [f for f in found if f["word"] == norm_w]
            if not candidates:
                continue
            best = max(candidates, key=lambda f: f["score"])
            soft = np.asarray(best["mask"], np.float32)
            hits = (soft > .5) & available
            if hits.any():
                per_word.append((word, soft, float(best.get("score") or 0.0), hits))
        if len(per_word) > 1:
            best_val = np.zeros(available.shape, np.float32)
            owner_idx = np.full(available.shape, -1, np.int32)
            for idx_w, (_, soft, score, hits) in enumerate(per_word):
                strength = np.where(hits, soft * max(0.1, score), 0.0)
                better = hits & (strength > best_val)
                best_val[better] = strength[better]
                owner_idx[better] = idx_w
            word_masks = [(w, owner_idx == idx_w) for idx_w, (w, _, _, _) in enumerate(per_word)]
        else:
            word_masks = [(w, hits) for w, _, _, hits in per_word]
        named = []
        for word, mask in word_masks:
            mask = mask & available
            if not mask.any():
                continue
            stem = layer_own.named(f"{source['rest_of']}_{word}")
            name = next(n for n in (stem, *(f"{stem}_{i}" for i in range(2, 999))) if n not in used)
            used.add(name)
            idx = next(i for i, r in enumerate(rows) if r["name"] == source["name"])
            rows = [*rows[:idx], _layer(source, name, np.zeros_like(mask), word=word), *rows[idx:]]
            available &= ~mask
            selected[name] = mask
            moves.append({"piece": name, "from": source["name"], "to": name})
            named.append(name)
        report.append({"piece": number, "words": request["words"], "named": named,
                       "state": "found" if named else "nothing found", "pixels_left": int(available.sum())})
    return (_apply_give_to(rgb, rows, tree, depth, moves, selected=selected) if moves else rows), report


def _fit_panel(im, max_w, max_h, *, max_scale=6.0):
    """Resize `im` to fill `(max_w, max_h)` cleanly without distortion (upscaling small pieces sharply)."""
    from PIL import Image

    iw, ih = max(1, im.width), max(1, im.height)
    scale = min(max_w / iw, max_h / ih, max_scale)
    nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
    method = Image.Resampling.NEAREST if scale > 1.05 else Image.Resampling.LANCZOS
    return im.resize((nw, nh), method)


def _context_crop(rgb, row, item, target_w, target_h):
    """Crop the source around `item` expanded to match `(target_w, target_h)` so the context panel fills its half."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = item["box"]
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    pad = max(16, min(64, round(max(bw, bh) * 0.18)))
    cw, ch = bw + 2 * pad, bh + 2 * pad
    ratio = target_w / max(1, target_h)
    if cw / ch < ratio:
        cw = min(w, round(ch * ratio))
    elif cw / ch > ratio:
        ch = min(h, round(cw / ratio))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    rx0 = max(0, min(w - cw, cx - cw // 2))
    ry0 = max(0, min(h - ch, cy - ch // 2))
    rx1, ry1 = min(w, rx0 + cw), min(h, ry0 + ch)
    rx0, ry0 = max(0, rx1 - cw), max(0, ry1 - ch)
    full_m = selection(row, item)
    sub_rgb = rgb[ry0:ry1, rx0:rx1, :3].copy()
    sub_m = full_m[ry0:ry1, rx0:rx1].astype(np.uint8)
    return sub_rgb, sub_m


def sheets(rgb, rows, tree, folder):
    """Save outlined crops and wide numbered contact sheets, largest first, with tiny bits in a summary line."""
    import textwrap
    from PIL import Image, ImageDraw, ImageFont

    items, last = ledger(rgb, rows, tree)
    report = {"state": "not looked at" if items else "empty", "pieces": items, "last_piece": last,
              "count": sum(p.get("flecks", 1) for p in items)}
    if not items:
        return report
    folder.mkdir(parents=True, exist_ok=True)
    by_name = {r["name"]: r for r in rows}
    font = ImageFont.load_default(size=15)
    numbered = [p for p in items if "piece" in p]
    flecks = [p for p in items if "flecks" in p]

    cols = 2
    per_page = 8
    sheet_w, pad_out, gutter = 1480, 14, 14
    card_w = (sheet_w - 2 * pad_out - gutter) // cols
    panel_gap, card_pad = 8, 10
    panel_w = (card_w - 2 * card_pad - panel_gap) // 2
    panel_h = 256
    head_h, foot_h = 26, 62
    card_h = card_pad + head_h + panel_h + 8 + foot_h + card_pad
    top_h = 44
    pages = [numbered[i:i + per_page] for i in range(0, len(numbered), per_page)] or [[]]

    for p_idx, page in enumerate(pages, 1):
        n_rows = (len(page) + cols - 1) // cols if page else 0
        is_last = p_idx == len(pages)
        sum_lines = []
        if is_last and flecks:
            parts_s = [f"{f['layer']}: {f['flecks']} tiny {'piece' if f['flecks'] == 1 else 'pieces'} ({f['pixels']} px)" for f in flecks]
            sum_lines = textwrap.wrap("Summary (too small/thin at 1:1, kept in rest): " + "; ".join(parts_s), 155)
        sum_h = (16 + 20 * len(sum_lines) + 12) if sum_lines else 0
        sheet_h = top_h + n_rows * (card_h + gutter) + pad_out + sum_h
        sheet = Image.new("RGB", (sheet_w, max(120, sheet_h)), (24, 28, 34))
        pen = ImageDraw.Draw(sheet)
        pen.text((pad_out, 12),
                 "Rest pieces (largest first): offers only. Place with give_to; split a mixed piece with name_pieces.",
                 font=font, fill="white")
        for i, item in enumerate(page):
            col_i, row_i = i % cols, i // cols
            cx = pad_out + col_i * (card_w + gutter)
            cy = top_h + row_i * (card_h + gutter)
            pen.rectangle([cx, cy, cx + card_w, cy + card_h], fill=(32, 37, 45), outline=(66, 74, 88), width=1)
            name = item["layer"]
            number = item["piece"]
            px, py = item["box"][:2]
            pen.text((cx + card_pad, cy + card_pad),
                     f"#{number}  {name}  {item['pixels']} px  ({px}, {py})", font=font, fill="white")

            # Standalone outlined crop file (piece-N.png)
            bounds = item["box"]
            c_pad = min(48, max(16, round(max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * .12)))
            row = by_name[name]
            part = selection(row, item, cropped=True).astype(np.uint8)
            ring = np.pad(part, c_pad)
            pic_crop = _window(rgb[..., :3], bounds, c_pad).copy()
            rim_c = (cv.dilate(ring, CROSS) > 0) & ~ring.astype(bool)
            out_c = (cv.dilate(ring, np.ones((5, 5), np.uint8)) > 0) & ~ring.astype(bool)
            pic_crop[out_c] = (5, 5, 5)
            pic_crop[rim_c] = (255, 236, 15)
            crop_im = Image.fromarray(pic_crop)
            if max(crop_im.size) <= 300:
                crop_im = crop_im.resize((2 * crop_im.width, 2 * crop_im.height), Image.Resampling.NEAREST)
            crop = folder / f"piece-{number}.png"
            import layer_saves

            layer_saves.save_image(crop_im, crop)
            item["crop"] = f"questions/{folder.name}/{crop.name}"

            # Left half of card: aspect-matched context view filling panel_w x panel_h
            ctx_rgb, ctx_m = _context_crop(rgb, row, item, panel_w, panel_h)
            ctx_fit = _fit_panel(Image.fromarray(ctx_rgb), panel_w, panel_h, max_scale=6.0)
            ctx_m_rs = cv.resize(ctx_m, ctx_fit.size, interpolation=cv.INTER_AREA) > 0
            ctx_arr = np.asarray(ctx_fit).copy()
            ctx_rim = (cv.dilate(ctx_m_rs.astype(np.uint8), CROSS) > 0) & ~ctx_m_rs
            ctx_out = (cv.dilate(ctx_m_rs.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~ctx_m_rs
            ctx_arr[ctx_m_rs] = np.rint(.88 * ctx_arr[ctx_m_rs] + .12 * np.array([255, 236, 15])).astype(np.uint8)
            ctx_arr[ctx_out] = (8, 8, 8)
            ctx_arr[ctx_rim] = (255, 236, 15)
            lx, ly = cx + card_pad, cy + card_pad + head_h
            pen.rectangle([lx, ly, lx + panel_w, ly + panel_h], fill=(18, 20, 26), outline=(54, 60, 72))
            sheet.paste(Image.fromarray(ctx_arr),
                        (lx + (panel_w - ctx_fit.width) // 2, ly + (panel_h - ctx_fit.height) // 2))

            # Right half of card: isolated piece on neutral light grey filling panel_w x panel_h
            iso_pad = 4
            iso_m = np.pad(part, iso_pad)
            iso_rgb = np.where(iso_m[..., None] > 0, _window(rgb[..., :3], bounds, iso_pad, fill=224), 224).astype(np.uint8)
            iso_fit = _fit_panel(Image.fromarray(iso_rgb), panel_w, panel_h, max_scale=6.0)
            rx = lx + panel_w + panel_gap
            pen.rectangle([rx, ly, rx + panel_w, ly + panel_h], fill=(224, 224, 228), outline=(54, 60, 72))
            sheet.paste(iso_fit, (rx + (panel_w - iso_fit.width) // 2, ly + (panel_h - iso_fit.height) // 2))

            note = (f'Not named yet: split/name with name_pieces: {{"piece": {number}, "words": [...]}}'
                    if "note" in item else "give_to (to, moves_with, name) or name_pieces if mixed.")
            choices = " / ".join(o["why"] for o in item["offers"]) or "No touching part to offer."
            lines = textwrap.wrap(note, 86)[:2] + textwrap.wrap(choices, 86)[:2]
            pen.text((lx, ly + panel_h + 6), "\n".join(lines[:3]), font=font, fill="white")

        if sum_lines:
            sy = top_h + n_rows * (card_h + gutter) + 4
            pen.line([(pad_out, sy), (sheet_w - pad_out, sy)], fill=(70, 78, 92), width=1)
            pen.text((pad_out, sy + 10), "\n".join(sum_lines), font=font, fill=(215, 222, 232))
        import layer_saves

        layer_saves.save_image(sheet, folder / f"sheet-{p_idx}.png")
    report["sheets"] = [f"questions/{folder.name}/sheet-{i}.png" for i in range(1, len(pages) + 1)]
    return report


_ORIG_WENT_ALONG = went_along

