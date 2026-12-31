"""Build a LayerSet from discovered elements: order, visible partition, shadows, hidden fill and cleanup.

`build(source, elements)` takes the source image (H, W, 3|4 uint8) and element rows from `layer_discover`
(name, role, part, side, figure, soft `mask`, `segment_layer`) and returns `(LayerSet, report)`:

1. Order (`order_elements`): background at the back, cast shadows just above it, then scene elements and
   figures in the order the occlusion evidence gives; each figure's parts follow it in schema rank.
2. Visible partition: from the front back, each layer takes its mask's share of what is still unclaimed;
   the background takes the rest. Layer alpha is chosen so the stack recomposites to the source exactly.
3. Shadows: a cast shadow becomes a Multiply layer of one tint with soft alpha, and the layer below is
   lightened by the same amount, so the stack still recomposites. `shadows="remove"` keeps the lightened
   layer and drops the shadow.
4. Fill (`layer_fill`): every pixel any layer above touches is refilled from the layer's untouched pixels,
   and the hidden extent comes from `extent`. Only pixels hidden by half or more are marked `completed`.
5. Cleanup (`layer_cleanup`): edge colours are solved against the filled layers below, specks are moved
   and colour is bled past each edge.
"""

from __future__ import annotations

import re

SHADOW_MODES = ("layer", "remove")
SOFT_LO, SOFT_HI = 0.3, 0.7   # engine probability mapped to alpha 0 and 1
INSIDE_PART = .9      # least share of a part inside a larger one to lie on it
BODY_RANK, HELD_RANK = 20, 41       # places on the scale of `layerset.RIG_PARTS`, back to front


def _rank(row):
    """The place inside its figure that a part's row brings along (`rank`, `z` or `order`), or None. Its name says nothing."""
    if row.get("carried_mask"):
        return HELD_RANK
    return next((float(row[k]) for k in ("rank", "z", "order") if row.get(k) is not None), None)


def _given(one, two):
    """1 where the first of two is in front by the `stratum` given to both, -1 where the second is, 0 where that says nothing."""
    a, b = ({"front": 1, "back": -1}.get(r.get("stratum"), 0) for r in (one, two))
    return (a-b)//2 if a*b < 0 else 0


def part_order(parts, depth=None, *, rgb=None):
    """(parts of one figure back to front, questions). Parts that both bring a place follow it, then those given as
    front and back. Of two others
    the one that lies in the other is in front, as nobody could have found it behind; else the picture says which one shows
    where they share pixels (`colour_pairs`), else the depth map; else it is asked. On 12 drawn rigs with a known order, names
    hidden, 74 of 660 pairs came out wrong (298 in the order of finding)."""
    import numpy as np
    from scipy import ndimage

    ranks = [_rank(p) for p in parts]
    if None not in ranks:
        return [parts[k] for k in sorted(range(len(parts)), key=lambda k: ranks[k])], []
    masks = [p["mask"] > 0.5 for p in parts]
    boxes = [_mask_box(m) for m in masks]
    told = {}
    for found, trust in ((depth_order(parts, depth)[1] if depth is not None else [], 1), (colour_pairs(rgb, parts, "both") if rgb is not None else [], 2)):
        at = {p["name"]: k for k, p in enumerate(parts)}
        for p in found:
            if p["margin"] > 0:
                f, b = at[p["front"]], at[p["back"]]
                told[frozenset((f, b))] = (trust, p["margin"], f, b)
    behind, open_ = {k: set() for k in range(len(parts))}, []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            if ranks[i] is not None and ranks[j] is not None:
                if ranks[i] != ranks[j]:
                    f, b = (i, j) if ranks[i] > ranks[j] else (j, i)
                    told[frozenset((i, j))] = (3, abs(ranks[i] - ranks[j]), f, b)
                continue
            ov = _overlap_slice(boxes[i], boxes[j])
            if ov is None:
                continue
            if said := _given(parts[i], parts[j]):
                told[frozenset((i, j))] = (2.9, 1, *((i, j) if said > 0 else (j, i)))
                continue
            small, large = sorted((i, j), key=lambda k: int(masks[k].sum()))
            y0, y1, x0, x1 = boxes[large]
            filled = np.zeros_like(masks[large])            # a hole kept free for the other counts as well
            filled[y0:y1, x0:x1] = ndimage.binary_fill_holes(masks[large][y0:y1, x0:x1])
            inside = int((masks[small] & filled).sum())
            if inside >= INSIDE_PART * masks[small].sum() and masks[large].sum() >= 2 * masks[small].sum():
                told[frozenset((i, j))] = (2.5, inside, small, large)      # behind the other nobody could have found it
            elif frozenset((i, j)) not in told and (masks[i][ov] & masks[j][ov]).sum() >= MIN_OVERLAP:
                open_.append((i, j, masks[i] & masks[j]))

    def reaches(a, b):
        todo, seen = [a], set()
        while todo:
            k = todo.pop()
            if k == b:
                return True
            if k not in seen:
                seen.add(k)
                todo.extend(behind[k])
        return False

    for _, _, f, b in sorted(told.values(), key=lambda t: (-t[0], -t[1])):      # one that contradicts surer ones is left out
        if not reaches(b, f):
            behind[f].add(b)
    out, left = [], list(range(len(parts)))
    while left:
        k = next(k for k in left if not behind[k] & set(left))
        out.append(k)
        left.remove(k)
    questions = []
    for i, j, shared in sorted(open_, key=lambda o: -np.count_nonzero(o[2])):
        front, back = (i, j) if out.index(i) > out.index(j) else (j, i)
        a, z = parts[front]["name"], parts[back]["name"]
        y0, y1, x0, x1 = _mask_box(shared)
        questions.append(dict(about=[a, z], why="order", ask=f"Which is in front, {a} or {z}?", choices=[a, z], at=[x0, y0, x1, y1], took=a))
    return [parts[k] for k in out], questions


MIN_OVERLAP = 20      # px two elements must share before their order is decided from depth


def _mask_box(mask):
    import numpy as np

    ys = np.flatnonzero(mask.any(axis=1))
    if not len(ys):
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(mask[y0:y1].any(axis=0))
    return y0, y1, int(xs[0]), int(xs[-1]) + 1


def _overlap_slice(ba, bb):
    if ba is None or bb is None:
        return None
    y0, y1 = max(ba[0], bb[0]), min(ba[1], bb[1])
    x0, x1 = max(ba[2], bb[2]), min(ba[3], bb[3])
    if y1 <= y0 or x1 <= x0:
        return None
    return slice(y0, y1), slice(x0, x1)


def depth_order(top, depth):
    """Order top-level elements back to front from a relative depth map (larger = nearer).

    Start from each element's median depth; then for every overlapping pair, the shared pixels show the front
    element, so the element whose own depth is closer to the shared pixels' depth goes in front.
    Returns (ordered rows, pair decisions)."""
    import numpy as np

    masks = [r["mask"] > 0.5 for r in top]
    boxes = [_mask_box(m) for m in masks]
    areas = [int(m[b[0]:b[1], b[2]:b[3]].sum()) if b is not None else 0 for m, b in zip(masks, boxes)]
    med = []
    for m, b in zip(masks, boxes):
        if b is None:
            med.append(0.0)
        else:
            y0, y1, x0, x1 = b
            med.append(float(np.median(depth[y0:y1, x0:x1][m[y0:y1, x0:x1]])))
    order = sorted(range(len(top)), key=lambda i: (med[i], top[i]["name"]))
    pairs = []
    for i in range(len(top)):
        bi = boxes[i]
        if bi is None or areas[i] < 2 * MIN_OVERLAP:
            continue
        for j in range(i + 1, len(top)):
            ov = _overlap_slice(bi, boxes[j])
            if ov is None or areas[j] < 2 * MIN_OVERLAP:
                continue
            shared_sub = masks[i][ov] & masks[j][ov]
            shared_px = int(shared_sub.sum())
            if shared_px < MIN_OVERLAP or areas[i] - shared_px < MIN_OVERLAP or areas[j] - shared_px < MIN_OVERLAP:
                continue
            d_s = float(np.median(depth[ov][shared_sub]))
            a, b = masks[i], masks[j]
            shared = np.zeros_like(a)
            shared[ov] = shared_sub
            d_a = float(np.median(depth[bi[0]:bi[1], bi[2]:bi[3]][(a & ~shared)[bi[0]:bi[1], bi[2]:bi[3]]]))
            bj = boxes[j]
            d_b = float(np.median(depth[bj[0]:bj[1], bj[2]:bj[3]][(b & ~shared)[bj[0]:bj[1], bj[2]:bj[3]]]))
            front, back = (i, j) if abs(d_a - d_s) < abs(d_b - d_s) else (j, i)
            pairs.append({"front": top[front]["name"], "back": top[back]["name"], "shared_px": shared_px,
                          "margin": round(abs(abs(d_a - d_s) - abs(d_b - d_s)), 4), "_f": front, "_b": back})
    order = _apply_pairs(top, order, pairs)
    return [top[i] for i in order], pairs


REGION_MIN = 40       # px a shared region needs to vote
RING = 14             # px around a shared region whose unshared pixels stand for each element
COLOUR_MARGIN = 3.0   # ΔE by which a region's colours must favour one element
STRATA_MIN = 120      # px each side needs before an element is split into strata around another
STRATA_SHARE = 0.2    # and the smaller side's share of the decided pixels


EDGE_GAP = 2          # px between the two pixels of a step (spans an anti-aliased edge)
EDGE_MIN = 6.0        # ΔE a border step must exceed its side's own texture by to count as an occlusion edge


def _steps(lab, src, dst, gap=EDGE_GAP):
    """ΔE (CIE76) between pixel pairs `gap` px apart along the axes, from `src` pixels to `dst` pixels."""
    import numpy as np

    h, w = src.shape
    out = []
    for dy, dx in ((0, gap), (gap, 0), (0, -gap), (-gap, 0)):
        ys, ye = max(0, -dy), h - max(0, dy)
        xs, xe = max(0, -dx), w - max(0, dx)
        s = src[ys:ye, xs:xe] & dst[ys + dy:ye + dy, xs + dx:xe + dx]
        if s.any():
            d = lab[ys:ye, xs:xe][s] - lab[ys + dy:ye + dy, xs + dx:xe + dx][s]
            out.append(np.sqrt((d ** 2).sum(-1)))
    return np.concatenate(out) if out else np.zeros(0)


def edge_excess(lab, reg, own, ring):
    """How much more the colour steps from `own` pixels into the region exceed `own`'s steps among themselves
    (near the region): large where the region's border is an occlusion edge for that element. None: too few."""
    import numpy as np

    across = _steps(lab, own, reg)
    inside = _steps(lab, own & ring, own & ring)
    if len(across) < 10 or len(inside) < 10:
        return None
    return float(np.median(across) - np.median(inside))


def region_votes(rgb, a, b, depth=None, cue="colour", *, _lab_img=None):
    """Which of two masks the source shows in each connected region they share.

    A region's own pixels are compared with each mask's unshared pixels within `RING` px: by colour (median
    nearest-colour distance in Lab), by depth (the side whose depth is nearer the region's) or, with
    `cue="edge"`, by border continuity: the front element's surface runs on into the region, the back element
    meets an occlusion edge there (`edge_excess`; with one side unmeasurable, the other decides alone). With
    `cue="both"` the edge decides and colour fills in where it cannot; `agree` marks regions where both cues
    decided alike, and only those can split an element into strata.
    Returns [{"mask", "px", "front": "a"|"b"|None, "margin"}]."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from checks import colour

    shared = a & b
    labels, n = ndimage.label(shared, structure=np.ones((3, 3), bool))
    out = []
    rng = np.random.default_rng(0)

    def sample(m, k):
        idx = np.flatnonzero(m)
        return idx if len(idx) <= k else rng.choice(idx, k, replace=False)

    flat = rgb.reshape(-1, 3)
    if _lab_img is not None:
        lab_img = _lab_img
    else:
        lab_img = (colour.srgb_to_lab(flat, scale="byte").reshape(rgb.shape)
                   if cue in ("edge", "both") and depth is None else None)
    for i in range(1, n + 1):
        reg = labels == i
        px = int(reg.sum())
        if px < REGION_MIN:
            continue
        ring = ndimage.binary_dilation(reg, iterations=RING)
        sa, sb = ring & a & ~b, ring & b & ~a
        row = {"mask": reg, "px": px, "front": None, "margin": 0.0}
        edge = near = None
        if lab_img is not None:
            ea, eb = edge_excess(lab_img, reg, a & ~b, ring), edge_excess(lab_img, reg, b & ~a, ring)
            if ea is not None and eb is not None and abs(ea - eb) >= EDGE_MIN / 2:
                edge = ("a" if ea < eb else "b", abs(ea - eb))
            elif ea is not None and eb is None and (ea >= EDGE_MIN or ea <= EDGE_MIN / 3):
                edge = ("b" if ea >= EDGE_MIN else "a", abs(ea - EDGE_MIN / 2))
            elif eb is not None and ea is None and (eb >= EDGE_MIN or eb <= EDGE_MIN / 3):
                edge = ("a" if eb >= EDGE_MIN else "b", abs(eb - EDGE_MIN / 2))
        if cue != "edge" and sa.sum() >= 10 and sb.sum() >= 10:
            if depth is not None:
                d_r, d_a, d_b = (float(np.median(depth[m])) for m in (reg, sa, sb))
                da, db = abs(d_a - d_r), abs(d_b - d_r)
            else:
                lab = lambda m, k: colour.srgb_to_lab(flat[sample(m, k)], scale="byte")
                r = lab(reg, 600)
                da = float(np.median(cKDTree(lab(sa, 800)).query(r)[0]))
                db = float(np.median(cKDTree(lab(sb, 800)).query(r)[0]))
            if abs(da - db) >= (COLOUR_MARGIN if depth is None else 1e-3):
                near = ("a" if da < db else "b", abs(da - db))
        vote = edge or near      # with both cues: the edge decides, colour only where the edge cannot
        if vote:
            row.update(front=vote[0], margin=round(vote[1], 4))
        if cue == "both":
            row["agree"] = bool(edge and near and edge[0] == near[0])
        out.append(row)
    return out


def colour_pairs(rgb, top, cue="colour"):
    """Pair decisions from region votes (`cue`), as `depth_order` gives from depth (pixel-weighted majority)."""
    import numpy as np
    from checks import colour

    masks = [r["mask"] > 0.5 for r in top]
    boxes = [_mask_box(m) for m in masks]
    lab_img = None
    pairs = []
    for i in range(len(top)):
        bi = boxes[i]
        if bi is None:
            continue
        for j in range(i + 1, len(top)):
            ov = _overlap_slice(bi, boxes[j])
            if ov is None:
                continue
            shared_px = int((masks[i][ov] & masks[j][ov]).sum())
            if shared_px < MIN_OVERLAP:
                continue
            if lab_img is None and cue in ("edge", "both"):
                lab_img = colour.srgb_to_lab(rgb.reshape(-1, 3), scale="byte").reshape(rgb.shape)
            votes = region_votes(rgb, masks[i], masks[j], cue=cue, _lab_img=lab_img)
            fa = sum(v["px"] * v["margin"] for v in votes if v["front"] == "a")
            fb = sum(v["px"] * v["margin"] for v in votes if v["front"] == "b")
            if fa == fb:
                continue
            front, back = (i, j) if fa > fb else (j, i)
            pairs.append({"front": top[front]["name"], "back": top[back]["name"], "shared_px": shared_px,
                          "margin": round(abs(fa - fb) / max(1, shared_px), 4), "_f": front, "_b": back})
    return pairs


def _apply_pairs(top, order, pairs):
    # Strongest evidence first; a pair already satisfied, or one that would undo a stronger pair, is skipped.
    for p in sorted(pairs, key=lambda p: (-p["margin"], p["front"], p["back"])):
        pos = {k: n for n, k in enumerate(order)}
        if pos[p["_b"]] < pos[p["_f"]]:
            continue
        order.remove(p["_b"])
        order.insert(order.index(p["_f"]), p["_b"])
    for p in pairs:
        p.pop("_f"), p.pop("_b")
    return order


def strata_splits(rgb, top, depth=None, cue="colour"):
    """Elements the source shows both in front of and behind another (a band around a figure).

    For each overlapping pair, regions vote; when both sides win at least `STRATA_MIN` px and `STRATA_SHARE`
    of the decided pixels, the element (the smaller one if both are elements; never a figure) is split: its
    pixels in the regions where it is in front become `NAME_front`, drawn just above the other
    (`NAME_front2` for a second one).
    Returns [{"element", "over", "front_mask", "front_px", "back_px"}]."""
    import numpy as np
    from checks import colour

    masks = [r["mask"] > 0.5 for r in top]
    boxes = [_mask_box(m) for m in masks]
    lab_img = None
    out = []
    for i in range(len(top)):
        bi = boxes[i]
        if bi is None:
            continue
        ri = top[i]
        for j in range(i + 1, len(top)):
            rj = top[j]
            if ri["role"] == "figure" and rj["role"] == "figure":
                continue
            ov = _overlap_slice(bi, boxes[j])
            if ov is None or int((masks[i][ov] & masks[j][ov]).sum()) < 2 * STRATA_MIN:
                continue
            if lab_img is None and cue in ("edge", "both") and depth is None:
                lab_img = colour.srgb_to_lab(rgb.reshape(-1, 3), scale="byte").reshape(rgb.shape)
            a, b = masks[i], masks[j]
            votes = [v for v in region_votes(rgb, a, b, depth, cue=cue, _lab_img=lab_img) if v.get("agree", True)]
            fa = sum(v["px"] for v in votes if v["front"] == "a")
            fb = sum(v["px"] for v in votes if v["front"] == "b")
            if min(fa, fb) < STRATA_MIN or min(fa, fb) < STRATA_SHARE * (fa + fb):
                continue
            split_i = rj["role"] == "figure" or (ri["role"] != "figure" and a.sum() <= b.sum())
            el, over, side = (ri, rj, "a") if split_i else (rj, ri, "b")
            front = np.any([v["mask"] for v in votes if v["front"] == side], axis=0)
            out.append({"element": el["name"], "over": over["name"], "front_mask": front,
                        "front_px": int(fa if split_i else fb), "back_px": int(fb if split_i else fa)})
    return out


ASK = 3


def order_elements(rows, depth=None, *, rgb=None, cue=None, strata=(), asked=None):
    """Back-to-front list of element rows (figure parts follow their figure; body first among them).

    With a depth map, top-level elements follow `depth_order`; without one, the segment engine's order. With a
    `cue` (`colour`, `edge` or `both`; needs `rgb`), region votes (`colour_pairs`) then reorder pairs, strongest
    first. `strata`
    (from `strata_splits`) puts each split element behind the other and its `_front` row just above it. Questions of `part_order` go into `asked`."""
    top = [r for r in rows if r["role"] not in ("part", "shadow")]
    shadows = [r for r in rows if r["role"] == "shadow"]
    if depth is not None:
        top, _ = depth_order(top, depth)
    else:
        top.sort(key=lambda r: (r.get("segment_layer") if r.get("segment_layer") is not None else 0,
                                -int(r["mask"].sum()), r["name"]))
    if cue and rgb is not None:
        top = [top[k] for k in _apply_pairs(top, list(range(len(top))), colour_pairs(rgb, top, cue))]
    boxes = [_mask_box(r["mask"] > 0.5) for r in top]
    told = [(i, j) if said > 0 else (j, i) for i in range(len(top)) for j in range(i + 1, len(top))
            if (said := _given(top[i], top[j])) and boxes[i] and boxes[j] and _overlap_slice(boxes[i], boxes[j])]
    if told:                            # what is given stands above every measurement
        top = [top[k] for k in _apply_pairs(top, list(range(len(top))), [{"margin": 1, "_f": f, "_b": b, "front": top[f]["name"], "back": top[b]["name"]} for f, b in told])]
    for st in strata:
        names = [r["name"] for r in top]
        el, over = names.index(st["element"]), names.index(st["over"])
        if el > over:
            top.insert(over, top.pop(el))
    out = list(shadows)
    taken = {r["name"] for r in rows}
    for r in top:
        parts = [p for p in rows if p["role"] == "part" and p.get("figure") == r["name"]]
        if parts:
            parts, open_ = part_order(parts, depth, rgb=rgb)
            if asked is not None:
                asked.extend(open_)
            # The body is what no part holds, so it only has to lie before the parts that say they are behind it.
            at = max((k + 1 for k, p in enumerate(parts) if _rank(p) is not None and _rank(p) < BODY_RANK), default=0)
            out.extend([*parts[:at], {**r, "_body": True}, *parts[at:]])
        else:
            out.append(r)
        for st in strata:
            if st["over"] == r["name"]:
                el = next(x for x in top if x["name"] == st["element"])
                name, k = f"{el['name']}_front", 2
                while name in taken:            # an element in front of two others has two front rows
                    name, k = f"{el['name']}_front{k}", k + 1
                taken.add(name)
                out.append({**el, "name": name, "_stratum": el["name"], "_front": st["front_mask"]})
    return out


FLAKE_SHARE = 0.004   # a loose piece is at most this share of the canvas
FLAKE_SIDE = 0.6      # ... with at least this share of its border on one element
FLAKE_STEP = 3.0      # ... and a colour step across that border at most this much (ΔE) above the element's own texture

FLAKE_LOOK = 60       # px around a piece whose colours it is compared with


def mend_masks(rgb, masks):
    """Give loose pieces back to the element they were torn from; returns the pixels each mask gained.

    A finder's mask can miss patches in the middle of a wall or along its edge. Each leaves a hole in the element
    and a flake on the layer behind it. A piece is a flake when it is small, borders mostly on one element, the
    element's surface runs on across that border, and its colours are nearer to that element's than to those of the
    layer it lies on. What shows through a real opening (sky between twigs) stays behind."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from checks import colour

    h, w = rgb.shape[:2]
    owner = np.full((h, w), -1, np.int32)
    for i, m in enumerate(masks):                # the front-most element that covers a pixel shows there
        owner[m > 0.5] = i
    lab, gained = colour.srgb_to_lab(rgb.reshape(-1, 3), scale="byte").reshape(h, w, 3), [0] * len(masks)
    eight = np.ones((3, 3), bool)
    for back in (-1, *range(len(masks) - 1)):
        labels, _ = ndimage.label(owner == back)
        sizes = np.bincount(labels.ravel())
        for k, box in enumerate(ndimage.find_objects(labels), 1):
            if sizes[k] > FLAKE_SHARE * h * w:
                continue
            win = tuple(slice(max(0, b.start - RING), b.stop + RING) for b in box)
            piece, near = labels[win] == k, owner[win]
            ring = ndimage.binary_dilation(piece, structure=eight) & ~piece
            fronts = near[ring]
            front = int(np.bincount(fronts[fronts > back], minlength=1).argmax()) if (fronts > back).any() else -1
            if front <= back or (fronts == front).mean() < FLAKE_SIDE:
                continue
            around = near == front
            across, inside = _steps(lab[win], around, piece), _steps(lab[win], around, around)
            if len(across) < 4 or len(inside) < 10 or np.median(across) - np.median(inside) > FLAKE_STEP:
                continue
            wide = tuple(slice(max(0, b.start - FLAKE_LOOK), b.stop + FLAKE_LOOK) for b in box)
            here, own = labels[wide] == k, owner[wide]
            apart = ~ndimage.binary_dilation(here, structure=eight, iterations=3)      # its own soft edge says nothing
            colours, like = lab[wide], []
            for side in (front, back):
                other = colours[(own == side) & apart]
                if len(other) >= 30:
                    some = colours[here][::max(1, sizes[k] // 400)]
                    like.append(float(np.median(cKDTree(other[::max(1, len(other) // 3000)]).query(some)[0])))
                else:
                    like.append(np.inf)
            if like[0] == np.inf or like[0] > like[1]:
                continue
            grown = ndimage.binary_dilation(piece, structure=eight, iterations=2) & (around | piece)
            masks[front][win][grown] = 1.0
            owner[win][piece] = front
            gained[front] += int(piece.sum())
    return gained


def _is_between_colours(px_rgb, nbr_rgbs, *, seg_tol: float = 18.0, same_tol: float = 16.0) -> bool:
    """True when `px_rgb` matches a touching neighbour or lies on the sRGB segment between two touching neighbours.

    Anti-aliased rims blend linearly in sRGB between touching surfaces; contrasting marks (a bright star,
    wire, dot or small thing on a dark surface) lie far outside both single-neighbour match and pair segments.
    """
    import numpy as np

    if not nbr_rgbs:
        return False
    px = np.asarray(px_rgb, dtype=np.float64)
    pts = [np.asarray(c, dtype=np.float64) for c in nbr_rgbs]
    for a in pts:
        if float(np.linalg.norm(px - a)) <= same_tol:
            return True
    if len(pts) < 2:
        return False
    for i in range(len(pts)):
        a = pts[i]
        for j in range(i + 1, len(pts)):
            b = pts[j]
            ab = b - a
            denom = float(np.dot(ab, ab))
            if denom < 1e-6:
                continue
            t = float(np.dot(px - a, ab)) / denom
            if -0.12 <= t <= 1.12:
                proj = a + np.clip(t, 0.0, 1.0) * ab
                if float(np.linalg.norm(px - proj)) <= seg_tol:
                    return True
    return False


def _absorb_seams(rgb, vis, bg_vis, masks, order, total, *, explicit=None):
    """Give true rims (pixels whose colour lies between touching layers) to a non-explicit neighbour.

    - Never absorbs coverage owed to an `explicit` fractional-alpha layer (that stays as backing).
    - Everything that looks different from all its neighbours stays out of touching layers:
      when named scene layers exist, contrasting unclaimed pieces go into an `"unassigned"` layer
      with a list of pieces (place, size, neighbours) so an agent can name them; a 1-pixel star survives.
    Returns `(bg_vis, unassigned_vis, unassigned_pieces, absorbed_rims)`.
    """
    import numpy as np
    from scipy import ndimage
    from checks import colour

    h, w = bg_vis.shape
    unassigned_vis = np.zeros((h, w), dtype=np.float64)
    unassigned_pieces: list[dict] = []
    absorbed: list[dict] = []
    explicit_set = set(explicit or ())
    if not order or not np.any(bg_vis > 1e-3):
        return bg_vis, unassigned_vis, unassigned_pieces, absorbed
    non_explicit_idxs = [i for i in range(len(order)) if i not in explicit_set]
    scene_idxs = [i for i in non_explicit_idxs if order[i].get("role") in ("scene", "background")]
    rgb_f = rgb.astype(np.float64)

    # 1. Partial soft-edge rim pixels where a NON-explicit layer already owns partial coverage:
    #    give the leftover anti-aliased remainder to the backmost touching non-explicit layer.
    claimed_non_exp = np.zeros((h, w), dtype=np.float64)
    for i in non_explicit_idxs:
        claimed_non_exp += vis[i]
    partial_seam = (bg_vis > 1e-3) & (claimed_non_exp > 1e-3)
    if np.any(partial_seam):
        ys, xs = np.nonzero(partial_seam)
        owner = np.full(len(ys), -1, np.int32)
        for pool in (scene_idxs, non_explicit_idxs):
            for i in pool:
                unset = owner < 0
                if not np.any(unset):
                    break
                hits = (vis[i][ys[unset], xs[unset]] > 1e-6) | (masks[i][ys[unset], xs[unset]] > 1e-3)
                if np.any(hits):
                    idx_u = np.nonzero(unset)[0][hits]
                    owner[idx_u] = i
        valid = owner >= 0
        if np.any(valid):
            for i in np.unique(owner[valid]):
                sel = valid & (owner == i)
                vis[int(i)][ys[sel], xs[sel]] += bg_vis[ys[sel], xs[sel]]
            bg_vis[ys[valid], xs[valid]] = 0.0

    # 2. Remaining unclaimed pixels: separate true colour-between-neighbours rims from contrasting things.
    #    Any pixel covered by an explicit fractional-alpha layer stays in bg_vis as backing!
    claimed_exp = np.zeros((h, w), dtype=np.float64)
    for i in explicit_set:
        claimed_exp += vis[i]
    rem_mask = (bg_vis > 1e-3) & (claimed_exp <= 1e-3)
    if not np.any(rem_mask) or not non_explicit_idxs:
        return bg_vis, unassigned_vis, unassigned_pieces, absorbed

    # Build owner map of non-explicit owned pixels (frontmost solid owner, plus scene fallback).
    own_map = np.full((h, w), -1, np.int32)
    for i in non_explicit_idxs:
        own_map[vis[i] > 1e-3] = i
    if not np.any(own_map >= 0):
        return bg_vis, unassigned_vis, unassigned_pieces, absorbed

    # Only run rim vs unassigned separation when named scene surfaces exist (legacy foreground-only scenes keep "background").
    if not scene_idxs:
        return bg_vis, unassigned_vis, unassigned_pieces, absorbed

    eight = np.ones((3, 3), bool)
    labels, n_comp = ndimage.label(rem_mask, structure=eight)
    if n_comp == 0:
        return bg_vis, unassigned_vis, unassigned_pieces, absorbed
    sizes = np.bincount(labels.ravel())
    slices = ndimage.find_objects(labels)
    _, (iy, ix) = ndimage.distance_transform_edt(own_map < 0, return_indices=True)

    for k in range(1, n_comp + 1):
        sl = slices[k - 1]
        if sl is None:
            continue
        y0, y1 = max(0, sl[0].start - 2), min(h, sl[0].stop + 2)
        x0, x1 = max(0, sl[1].start - 2), min(w, sl[1].stop + 2)
        win_lbl = labels[y0:y1, x0:x1] == k
        ring = ndimage.binary_dilation(win_lbl, structure=eight, iterations=2) & ~win_lbl
        ring_own = own_map[y0:y1, x0:x1][ring]
        nbr_idxs = [int(n) for n in np.unique(ring_own) if n >= 0]
        nbr_rgbs = []
        for ni in nbr_idxs:
            nmask = ring & (own_map[y0:y1, x0:x1] == ni)
            if np.any(nmask):
                nbr_rgbs.append(np.median(rgb_f[y0:y1, x0:x1][nmask], axis=0))
        comp_rgbs = rgb_f[y0:y1, x0:x1][win_lbl]
        med_rgb = np.median(comp_rgbs, axis=0)
        # Check whether the component is a rim (median colour AND majority of pixels lie between/match touching neighbours).
        if len(comp_rgbs) <= 32:
            rim_share = float(np.mean([_is_between_colours(px, nbr_rgbs) for px in comp_rgbs]))
        else:
            step = max(1, len(comp_rgbs) // 32)
            rim_share = float(np.mean([_is_between_colours(px, nbr_rgbs) for px in comp_rgbs[::step]]))
        is_rim = _is_between_colours(med_rgb, nbr_rgbs) and rim_share >= 0.7
        cy, cx = np.nonzero(win_lbl)
        cy, cx = cy + y0, cx + x0
        box = [int(sl[1].start), int(sl[0].start), int(sl[1].stop), int(sl[0].stop)]
        if is_rim:
            # Prefer a touching scene neighbour; else nearest owned pixel.
            nbr_names = [order[ni]["name"] for ni in nbr_idxs]
            rim_kind = "rim or thin line" if len(nbr_idxs) >= 2 else "rim"
            scene_nbrs = [ni for ni in nbr_idxs if ni in scene_idxs]
            if scene_nbrs:
                to_idx = scene_nbrs[0]
                vis[to_idx][cy, cx] += bg_vis[cy, cx]
                bg_vis[cy, cx] = 0.0
                absorbed.append({"to": order[to_idx]["name"], "pixels": int(sizes[k]), "at": box,
                                 "kind": rim_kind, "neighbours": nbr_names})
            else:
                assigned = own_map[iy[cy, cx], ix[cy, cx]]
                ok = assigned >= 0
                for ni in np.unique(assigned[ok]):
                    sel = ok & (assigned == ni)
                    vis[int(ni)][cy[sel], cx[sel]] += bg_vis[cy[sel], cx[sel]]
                bg_vis[cy[ok], cx[ok]] = 0.0
                if np.any(ok):
                    to_idx = int(np.bincount(assigned[ok]).argmax())
                    absorbed.append({"to": order[to_idx]["name"], "pixels": int(sizes[k]), "at": box,
                                     "kind": rim_kind, "neighbours": nbr_names})
        else:
            # Looks different from all its neighbours -> real thing! Keep in "unassigned" layer.
            unassigned_vis[cy, cx] += bg_vis[cy, cx]
            bg_vis[cy, cx] = 0.0
            unassigned_pieces.append({
                "at": box,
                "pixels": int(sizes[k]),
                "neighbours": [order[ni]["name"] for ni in nbr_idxs],
            })
    return bg_vis, unassigned_vis, unassigned_pieces, absorbed


def _apply_explicit_orders(order: list[dict], pairs: list[dict]) -> list[dict]:
    """Delegate explicit/caller ordering to the shared `layer_order.stack_order` resolver."""
    import layer_order

    return layer_order.stack_order(order, {"orders": list(pairs or ())}, group_things=False)


def assemble(source, rows, *, profile="coarse", name="layers", depth=None, cue=None, strata=False, tree=None,
             keep_shadows=True, infer_order=False, pixel_art=None):
    """Steps 1-2: order the elements and partition the visible pixels into a LayerSet.

    Uses `layer_order` as the single shared front-to-back resolver: caller-supplied `tree["orders"]` pairs
    (`by="caller"`) always win; finder orders stay even when contradicting depth (and any contradiction is
    noted with both names). True colour-between-neighbours rims go to touching surfaces; contrasting unclaimed
    pieces survive in `"unassigned"`. Unseparated cast shadows stay in their ground with a note (no blank layer).
    Rest error on the finished stack is returned in `report["rest"]`."""
    import numpy as np
    import layer_cleanup
    import layer_order
    import layerset
    import layer_fields
    import layer_runs
    import pixel_layers
    from scipy import ndimage

    src = np.asarray(source)
    if layer_fields.resolved(rows):
        return layer_fields.assemble(src, rows, profile=profile, name=name, tree=tree)
    h, w = src.shape[:2]
    rgb = src[..., :3].copy()
    total = src[..., 3] / 255.0 if src.shape[2] == 4 else np.ones((h, w))
    asked = []
    shadow_rows = [r for r in rows if r["role"] == "shadow"]
    non_shadow = [r for r in rows if r["role"] != "shadow"]
    explicit_pairs = layer_order.effective_orders(tree) if isinstance(tree, dict) else []
    finder_ordered = bool(
        non_shadow
        and ((isinstance(tree, dict) and tree.get("orders") is not None)
             or all(r.get("order") is not None for r in non_shadow))
    )
    if infer_order and not finder_ordered and non_shadow:
        solids = [{**r, "mask": r["mask"] > .5}
                  for r in non_shadow if r["role"] != "reflection"]
        _, tree = layer_order.resolve(rgb, solids, tree, depth if depth is not None else np.zeros((h, w), np.float32),
                                      divide=False)
        explicit_pairs = [e for e in layer_order.effective_orders(tree)
                          if e["sure"] >= layer_order.RIGHT["likely"]]
    if finder_ordered:
        splits = []
        order = [r for _, r in sorted(
            enumerate(non_shadow),
            key=lambda p: (p[1].get("order") if p[1].get("order") is not None else p[0], p[0]),
        )]
        # Place reflections immediately above the surface they lie on by default, THEN enforce shared orders on top!
        refl = [r for r in order if r.get("role") == "reflection"]
        if refl:
            base_order = [r for r in order if r.get("role") != "reflection"]
            for rf in refl:
                on_name = rf.get("on")
                idx_on = next((idx for idx, r in enumerate(base_order) if r["name"] == on_name), None)
                if idx_on is not None:
                    base_order.insert(idx_on + 1, rf)
                else:
                    base_order.append(rf)
            order = base_order
        if explicit_pairs:
            order = layer_order.stack_order(order, {"parts": (tree or {}).get("parts") or [], "orders": explicit_pairs}, group_things=False)
        pairs = depth_order([r for r in rows if r["role"] not in ("part", "shadow")], depth)[1] if depth is not None else []
    else:
        top = [r for r in rows if r["role"] not in ("part", "shadow")]
        # Strata come from the cue when one is set (depth cannot see both sides of a band), else from depth.
        splits = strata_splits(rgb, top, None if cue else depth, cue=cue or "both") if strata else []
        order = [r for r in order_elements(rows, depth, rgb=rgb, cue=cue, strata=splits, asked=asked) if r["role"] != "shadow"]
        if any(r.get("order") is not None for r in order):
            order = [r for _, r in sorted(enumerate(order), key=lambda p: p[1].get("order") if p[1].get("order") is not None else p[0])]
        if explicit_pairs:
            order = layer_order.stack_order(order, {"parts": (tree or {}).get("parts") or [], "orders": explicit_pairs}, group_things=False)
        pairs = []
        if depth is not None:
            _, pairs = depth_order([r for r in rows if r["role"] not in ("part", "shadow")], depth)

    def sharp(mask):
        # Engine probabilities are not alpha: sharpen them to a narrow anti-aliased edge.
        return np.clip((mask.astype(np.float64) - SOFT_LO) / (SOFT_HI - SOFT_LO), 0, 1)

    # A matted element (`layer_matte`) brings its own edge alpha; its parts follow that edge where it is soft.
    edge_alpha = {r["name"]: layer_fields.mask_alpha(r["alpha"], byte_alpha=True).astype(np.float64)
                  for r in rows if r.get("alpha") is not None}
    part_alpha = {r["name"]: edge_alpha[r["name"]] if r["name"] in edge_alpha else
                  layer_fields.mask_alpha(r["soft"], byte_alpha=True).astype(np.float64)
                  for r in rows if r["role"] == "part" and (r.get("alpha") is not None or r.get("soft") is not None)}

    def part_mask(p):
        if p["name"] in part_alpha:
            return part_alpha[p["name"]].copy()
        m = sharp(p["mask"])
        if p.get("carried_mask"):
            return m
        fig = edge_alpha.get(p.get("figure"))
        if fig is not None:
            soft = fig < 0.98
            m = np.minimum(np.maximum(m, ndimage.grey_dilation(m, size=(7, 7)) * soft), fig)
        return m

    masks = []
    explicit = {}
    for i, r in enumerate(order):
        if r.get("_body"):
            m = edge_alpha.get(r["name"], sharp(r["mask"]))
            parts = [part_mask(p) for p in rows if p["role"] == "part" and p.get("figure") == r["name"]]
            if parts:
                m = np.clip(m - np.max(parts, axis=0), 0, 1)
        elif r["role"] == "part":
            m = part_mask(r)
        else:
            m = edge_alpha.get(r.get("_stratum", r["name"]), sharp(r["mask"]))
            fronts = [st["front_mask"] for st in splits if st["element"] == r["name"]]
            if r.get("_stratum"):     # the front stratum keeps the element's pixels in its front regions (+ edge)
                m = m * ndimage.binary_dilation(r["_front"], iterations=2)
            elif fronts:
                m = m * ~ndimage.binary_dilation(np.any(fronts, axis=0), iterations=2)
        supplied = r["name"] in (part_alpha if r["role"] == "part" else edge_alpha)
        if supplied and not r.get("_body") and not r.get("_stratum"):
            explicit[i] = m.copy()
        masks.append(m)
    mended = mend_masks(rgb, masks)
    # A confirmed cutout owns these pixels even if matting or edge repair
    # extended another layer back across them.
    for i, row in enumerate(order):
        if row.get("carried_mask"):
            owned = row["mask"] > 0.5
            for j, mask in enumerate(masks):
                mask[owned] = float(i == j)
    # Visible partition, front to back.
    below = 1 - total
    remaining = total.copy()
    vis = [None] * len(order)
    conflicts = {}
    for i in reversed(range(len(order))):
        opacity = float(order[i].get("opacity", 1))
        if i in explicit:
            # Where something covers it wholly, the source shows that thing and not this one.
            explicit[i] = np.where((remaining > 1e-6) | (total <= 0), explicit[i], 0)
            requested = explicit[i] * opacity * (below + remaining)
            count = int(np.count_nonzero(requested - remaining > 1 / 255))
            if count:
                conflicts[order[i]["name"]] = count
            vis[i] = np.minimum(requested, remaining)
        else:
            vis[i] = np.minimum(masks[i] * opacity, remaining)
        remaining = remaining - vis[i]
    bg_vis, unassigned_vis, unassigned_pieces, absorbed_seams = _absorb_seams(
        rgb, vis, remaining.copy(), masks, order, total, explicit=explicit
    )
    if style := pixel_layers.measured(rgb, pixel_art):      # a cell of pixel art goes whole to the layer that holds most of it
        pixel_layers.share_out([bg_vis, *vis, unassigned_vis], style)
        for i in explicit:
            explicit[i] = vis[i].copy()
    acc = bg_vis.copy()
    out = layerset.LayerSet(w, h, profile="coarse" if profile == "coarse" else "rig",
                            source={"name": name, "kind": "layerise"})
    # Reserve ALL known IDs (tree reserved_ids, tree group/part IDs, and input row IDs) BEFORE allocating any ID!
    pre_reserved: set[str] = set()
    if isinstance(tree, dict):
        for rid in (tree.get("reserved_ids") or ()):
            if rid:
                pre_reserved.add(str(rid))
        for p in (tree.get("parts") or ()):
            if isinstance(p, dict) and p.get("id"):
                pre_reserved.add(str(p["id"]))
    for r in rows:
        if r.get("id"):
            pre_reserved.add(str(r["id"]))
    for rid in sorted(pre_reserved):
        out.reserve_id(rid)
    if absorbed_seams:
        out.source["absorbed_seams"] = absorbed_seams
        for c in absorbed_seams:
            kind = c.get("kind", "rim")
            nbrs = ", ".join(c.get("neighbours") or ())
            out.source.setdefault("notes", []).append(
                f"Absorbed {kind} ({c['pixels']} px) at {c['at']}"
                + (f" between {nbrs}" if nbrs else "")
                + f" into {c['to']}."
            )
    solid = total >= 1  # Only see-through pixels of the source share their alpha out; the others keep the plain rule.
    has_unnamed_bg = bool(np.any(bg_vis > 1e-3))
    if has_unnamed_bg:
        base = np.zeros((h, w, 4), np.uint8)
        base[..., :3] = rgb
        base[..., 3] = np.where(solid, np.where(bg_vis > 1e-3, 255, 0), np.rint(bg_vis / np.maximum(below + bg_vis, 1e-6) * 255))
        out.add("background", base, role="background", z=0.0, source={"step": "discover"})
    report = {"layers": [], "pairs": pairs,
              "strata": [{k: v for k, v in st.items() if k != "front_mask"} for st in splits],
              "renamed": [], "mended": {}, **({"questions": asked[:ASK], "open_pairs": len(asked)} if asked else {})}
    entries = []
    z = 1.0 if has_unnamed_bg else 0.0
    # Discovery may find one part twice (two left legs). Names in use here or by a later row are not given out.
    taken = {"background"} if has_unnamed_bg else set()
    planned = {r["name"] for r in order}
    # Track IDs claimed by tree groups (without matching raster) and already-placed raster rows so nothing collides.
    tree_group_ids: set[str] = set()
    if isinstance(tree, dict):
        row_names = {r["name"] for r in rows}
        for p in (tree.get("parts") or ()):
            if isinstance(p, dict) and p.get("id") and p.get("name") not in row_names:
                tree_group_ids.add(str(p["id"]))
    used_ids: set[str] = set(tree_group_ids)
    for i, r in enumerate(order):
        acc = acc + vis[i]
        a = (explicit[i] if i in explicit else np.where(
            solid & (acc <= 1e-6), 0.0, vis[i] / np.maximum((below + acc) * float(r.get("opacity", 1)), 1e-6)))
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)
        if not rgba[..., 3].any() and not layer_fields.keep_empty(r):
            continue
        lname = r["name"] + ("_body" if r.get("_body") else "")
        if r.get("_body") and profile == "rig":
            lname = f"{r['name']}_torso" if not any(p.get("part") == "torso" for p in rows) else lname
        renamed_dup = False
        if lname in taken:
            k = 2
            while (new := f"{lname}_{k}") in taken | planned:
                k += 1
            report["renamed"].append({"name": new, "was": lname})
            lname = new
            renamed_dup = True
        elif r.get("was") and not r.get("_stratum"):  # numbered when it was found
            report["renamed"].append({"name": lname, "was": r["was"]})
        taken.add(lname)
        if mended[i]:
            report["mended"][lname] = mended[i]
        group = (r.get("figure") or r["name"],) if (r["role"] == "part" or r.get("_body")) else ()
        raw_role = r["role"]
        role = ("part" if raw_role == "part" else
                "background" if raw_role == "scene" else
                "effect" if raw_role == "reflection" else
                raw_role if raw_role in layerset.ROLES else "element")
        extra = {}
        if r.get("_stratum") or any(st["element"] == r["name"] for st in splits):
            extra["stratum_of"] = r.get("_stratum") or r["name"]
        lid = r.get("id")
        if lid is not None:
            lid = str(lid)
            if renamed_dup or lid in used_ids:
                lid = out.next_id()
            used_ids.add(lid)
            out.reserve_id(lid)
        layer = out.add(lname, rgba, id=lid, group=group, z=z, role=role, side=r.get("side"),
                source={"step": "discover", "score": round(r.get("score") or 0.0, 4)}, extra=extra or None)
        entries.append((layer, r, layer_fields.metadata(layer, r)))
        z += 1.0
        report["layers"].append({"name": lname, **({"id": layer.id} if layer.id else {}),
                                 "role": role, "score": round(r.get("score") or 0.0, 4)})
    # Keep contrasting unclaimed pixels (marks, wires, 1-px stars) in an `"unassigned"` layer with pieces listed!
    if np.any(unassigned_vis > 1e-3):
        acc = acc + unassigned_vis
        ua = np.where(solid & (acc <= 1e-6), 0.0, unassigned_vis / np.maximum(below + acc, 1e-6))
        urgba = np.zeros((h, w, 4), np.uint8)
        urgba[..., :3] = rgb
        urgba[..., 3] = np.rint(np.clip(ua, 0, 1) * 255).astype(np.uint8)
        uname = "unassigned"
        if uname in taken:
            k = 2
            while f"{uname}_{k}" in taken:
                k += 1
            uname = f"{uname}_{k}"
        taken.add(uname)
        uid = out.next_id() if (used_ids or pre_reserved or tree is not None) else None
        if uid:
            used_ids.add(uid)
            out.reserve_id(uid)
        ulayer = out.add(uname, urgba, id=uid,
                         z=z, role="element", source={"step": "discover", "unassigned_pieces": unassigned_pieces})
        entries.append((ulayer, {"name": uname, "role": "object"}, {"say": "unassigned contrasting pieces"}))
        report["layers"].append({"name": uname, **({"id": ulayer.id} if ulayer.id else {}), "role": "element", "score": 0.0})
        report["unassigned"] = unassigned_pieces
        out.source["unassigned"] = unassigned_pieces
        out.source.setdefault("notes", []).append(
            f"{len(unassigned_pieces)} contrasting piece(s) ({sum(p['pixels'] for p in unassigned_pieces)} px) kept in {uname}."
        )
        z += 1.0
    layer_fields.attach_tree(out, entries, tree)
    if keep_shadows and shadow_rows:
        import layer_shadow

        shadow_in = [{**r, "caster": r.get("caster") or r.get("of"), "receiver": r.get("receiver") or r.get("on")}
                     for r in shadow_rows]
        out, sh_report = layer_shadow.split(out, src, shadow_in, mode="layer")
        layer_fields.shadow_fields(out, sh_report)
        # Keep real separated shadows with their stable id/of/on/say; a shadow that could not be measured
        # stays in its ground (no blank white layer) with a one-line note naming its place.
        by_name = {la.name: la for la in out.layers}
        unseparated = []
        for sr in shadow_rows:
            sname = sr["name"]
            sla = by_name.get(sname)
            has_darkening = (
                sla is not None
                and bool((sla.alpha > 0).any())
                and not (sla.blend == "multiply" and bool((sla.rgba[sla.alpha > 0, :3] >= 254).all()))
            )
            if has_darkening:
                if sr.get("id") and not sla.id:
                    sla.id = str(sr["id"])
                if out.tree is not None:
                    trow = next((p for p in out.tree.get("parts", ()) if p["name"] == sname), None)
                    if trow is None:
                        trow = {"name": sname, "role": "shadow", "parent": None}
                        out.tree.setdefault("parts", []).append(trow)
                    trow["role"] = "shadow"
                    for k in ("id", "of", "on", "say", "word", "box", "depth"):
                        if sr.get(k) is not None and not trow.get(k):
                            trow[k] = sr[k]
            else:
                if sla is not None:
                    out.layers = [la for la in out.layers if la.name != sname]
                    by_name.pop(sname, None)
                on_name = sr.get("on") or sr.get("receiver") or "the ground"
                box = sr.get("box")
                if box is None and sr.get("mask") is not None:
                    mb = _mask_box(np.asarray(sr["mask"]) > 0.5)
                    box = [int(mb[2]), int(mb[0]), int(mb[3]), int(mb[1])] if mb else None
                note = f"{sname} stays in {on_name} at {box}: cast shadow could not be separated cleanly."
                unseparated.append({"name": sname, "of": sr.get("of") or sr.get("caster"), "on": on_name, "at": box, "note": note})
                out.source.setdefault("notes", []).append(note)
                if out.tree is not None:
                    out.tree["parts"] = [p for p in out.tree.get("parts", ()) if p.get("name") != sname]
                    out.tree.setdefault("notes", []).append(note)
        out.renumber()
        report["shadows"] = sh_report
        if unseparated:
            report["unseparated_shadows"] = unseparated
            out.source["unseparated_shadows"] = unseparated
    if absorbed_seams:
        report["absorbed_seams"] = absorbed_seams
    # A layer and its tree row have one ID: the tree's, unless something else has it already (two rows given with one ID).
    if out.tree is not None:
        tree_parts = [p for p in out.tree.get("parts", ()) if p.get("id")]
        by_layer = {la.name: la for la in out.layers if la.id}
        for p in tree_parts:
            la = by_layer.get(p["name"])
            if la is None or p["id"] == la.id:
                continue
            if any(o is not p and o["id"] == p["id"] for o in tree_parts) or any(o is not la and o.id == p["id"] for o in out.layers):
                p["id"] = la.id
            else:
                la.id = str(p["id"])
    # Ensure every layer carries a stable id (never renumbering existing ones) and persist reserved_ids.
    if any(la.id for la in out.layers) or (tree is not None) or pre_reserved:
        for la in out.ordered():
            if not la.id:
                la.id = out.next_id()
            out.reserve_id(la.id)
            if out.tree is not None:
                for p in out.tree.get("parts", ()):
                    if p.get("name") == la.name and not p.get("id"):
                        p["id"] = la.id
        if out.tree is not None:
            for p in out.tree.get("parts", ()):
                if isinstance(p, dict) and p.get("id"):
                    out.reserve_id(p["id"])
            if out.source.get("reserved_ids"):
                out.tree["reserved_ids"] = list(out.source["reserved_ids"])
    # Apply authoritative shared orders LAST on the finished stack (reflections, shadows, unassigned included).
    if explicit_pairs:
        before_stack = out.ordered()
        before_zs = {la.name: la.z for la in before_stack}
        before_rest = layer_cleanup.rest_error(out, src)
        reordered = layer_order.stack_order(before_stack, {"parts": (out.tree or {}).get("parts") or [], "orders": explicit_pairs}, group_things=False)
        new_names = [la.name for la in reordered]
        by_name_final = {la.name: la for la in out.layers}
        for idx_z, lname in enumerate(new_names):
            by_name_final[lname].z = float(idx_z)
        out.renumber()
        after_rest = layer_cleanup.rest_error(out, src)
        reverted_for_rest = False
        if before_rest["ok"] and not after_rest["ok"]:
            for lname, old_z in before_zs.items():
                by_name_final[lname].z = old_z
            out.renumber()
            reverted_for_rest = True
        final_pos = {la.name: idx for idx, la in enumerate(out.ordered())}
        unhonored = []
        for p in explicit_pairs:
            if p.get("by") not in ("caller", "inferred"):      # "inferred": written without `by`, so by hand
                continue
            pf, pb = p.get("front"), p.get("behind")
            if pf not in final_pos or pb not in final_pos:
                missing = [n for n in (pf, pb) if n not in final_pos]
                reason = f"layer(s) {', '.join(str(m) for m in missing)} not in finished stack"
            elif final_pos[pf] <= final_pos[pb]:
                reason = ("reordering on finished stack would break exact picture at rest"
                          if reverted_for_rest else "conflicts with another caller order pair (cycle)")
            else:
                continue
            note = f"Caller order ({pf} in front of {pb}) could not be kept: {reason}."
            unhonored.append({"front": pf, "behind": pb, "reason": reason, "note": note})
            out.source.setdefault("notes", []).append(note)
            if out.tree is not None:
                out.tree.setdefault("notes", []).append(note)
        if unhonored:
            report["unhonored_orders"] = unhonored
    # The pieces of one person or thing lie together, as far as what touches them allows.
    # A caller's own full order (every row numbered, without finder `tree["orders"]`) stays untouched; runs are still reported.
    caller_full_order = bool(
        non_shadow
        and all(r.get("order") is not None for r in non_shadow)
        and not (isinstance(tree, dict) and tree.get("orders") is not None)
    )
    found = layer_runs.lay(out, reorder=not caller_full_order)
    if found:
        report["runs"] = found
        for note in layer_runs.notes(found):
            out.source.setdefault("notes", []).append(note)
            if out.tree is not None:
                out.tree.setdefault("notes", []).append(note)
    if conflicts:
        report["opacity_conflicts"] = conflicts
    report["order"] = [la.name for la in out.ordered()]
    # Surface any contradiction between the kept order and depth evidence, naming both layers.
    if pairs:
        pos = {n: idx for idx, n in enumerate(report["order"])}
        contradictions = []
        for p in pairs:
            pf, pb = p.get("front"), p.get("back")
            if pf in pos and pb in pos and pos[pb] > pos[pf]:
                note = (f"Kept order ({pb} in front of {pf}) contradicts depth map "
                        f"({pf} nearer than {pb}, margin {p.get('margin')}).")
                contradictions.append({"kept_front": pb, "kept_behind": pf, "depth_front": pf, "depth_back": pb,
                                       "margin": p.get("margin"), "note": note})
                out.source.setdefault("notes", []).append(note)
                if out.tree is not None:
                    out.tree.setdefault("notes", []).append(note)
        if contradictions:
            report["depth_contradictions"] = contradictions
    report["rest"] = layer_cleanup.rest_error(out, src)
    return out, report


def build(source, rows, *, profile="coarse", shadows="layer", fill_method="auto", extent="hull", clean=True,
          name="layers", depth=None):
    """The whole chain on the CPU: assemble, split shadows, fill, clean, restore exact visible pixels."""
    import numpy as np
    import layer_cleanup
    import layer_fill
    import layer_shadow

    if shadows not in SHADOW_MODES:
        raise ValueError(f"shadows must be one of {SHADOW_MODES}")
    src = np.asarray(source)
    out, report = assemble(src, rows, profile=profile, name=name, depth=depth, keep_shadows=False)
    import layer_fields

    if layer_fields.resolved(rows):
        return out, report
    out, report["shadows"] = layer_shadow.split(out, src, [r for r in rows if r["role"] == "shadow"], mode=shadows)
    layer_fields.shadow_fields(out, report["shadows"])
    out, report["fill"] = layer_fill.fill_layers(out, method=fill_method, extent=extent, threshold=0.5)
    if clean:
        out, report["cleanup"] = layer_cleanup.clean(out, src if src.shape[2] == 4 else src[..., :3].copy())
    report["restored_pixels"] = layer_cleanup.restore_exact(out, src)
    layer_cleanup.mark_hidden(out)
    return out, report



def _root(row, by_name):
    seen = set()
    while row["name"] not in seen:
        seen.add(row["name"])
        mw = row.get("moves_with")
        up = (mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None) or row.get("parent")
        if up not in by_name:
            break
        row = by_name[up]
    return row["name"]


def first(rows, tree):
    """Names of the round that nothing covers. What a thing carries leaves with it. Surfaces wait for all things."""
    import layer_order

    by_name = {p["name"]: p for p in tree.get("parts", ())}
    by_name.update({r["name"]: r for r in rows})
    root = {n: _root(r, by_name) for n, r in by_name.items()}
    covered = {root[b] for f, b in layer_order.pairs(tree)
               if f in root and b in root and root[f] != root[b]}
    things = [r["name"] for r in rows if by_name[root[r["name"]]].get("role") != "scene"]
    pool = things or [r["name"] for r in rows]
    free = [n for n in pool if root[n] not in covered]
    if not free and pool:                     # a ring nobody could break: the nearest group goes first
        free = [n for n in pool if root[n] == root[pool[-1]]]
    return free


def _reaches(claim, find, seen):
    """The part of `claim` that hangs together with what is seen of its thing, inside `find` (all bool)."""
    import numpy as np
    from scipy import ndimage

    slack = max(2, round(max(claim.shape) * 0.004))
    groups, _ = ndimage.label(ndimage.binary_dilation(find | seen, iterations=slack))
    return claim & np.isin(groups, np.setdiff1d(groups[seen], 0))


def owners(before, after, hole, rows, *, depth=None, finds=(), unclear=None):
    """Give the new paint in `hole` to the things still in the scene. `finds` are the same words searched again in the
    new picture. A find that shares its seen part with a row extends it; one that lies in the hole is a thing that came
    into view, also where a little of it already showed on a neighbour. The rest goes to the row whose surface runs on. Rows
    gain `made` (their pixels in the hole). `unclear`: a list that takes the finds nobody could be given, as
    {"word", "at"}."""
    import numpy as np
    import layer_own
    from scipy import ndimage

    after, hole = np.ascontiguousarray(np.asarray(after)[..., :3]), np.asarray(hole, bool)
    if depth is None:
        depth = np.zeros(hole.shape, np.float32)
    rows = [dict(r, mask=r["mask"] & ~hole) for r in rows]
    rows = [r for r in rows if r["mask"].any()]
    if len(rows) == 1 and not finds and (rows[0].get("role") in (None, "scene") or rows[0]["mask"].sum() >= hole.sum()):
        # The watershed and its nearest fallback have only one label to give away.
        row = rows[0]
        row.pop("claim", None)
        h, w = hole.shape
        return [{**row, "mask": np.ones(hole.shape, bool), "made": hole.copy(), "area": hole.size,
                 "box": [0, 0, w, h], "depth": [round(float(np.percentile(depth, q)), 3) for q in (10, 90)]}]
    fresh = []
    for find in sorted(finds, key=lambda f: -f["score"]):
        mask = find["mask"] > .5
        new, seen = mask & hole, mask & ~hole
        if new.sum() < 20:
            continue
        # A road of which only the edges showed is still that road; a second lamp beside the first is not the first.
        share = [np.count_nonzero(r["mask"] & seen) for r in rows]
        k = int(np.argmax(share)) if share else None
        same = [i for i, r in enumerate(rows) if r.get("word") == find["word"] and share[i] >= 20]
        if seen.sum() >= 20 and same and sum(share[i] for i in same) >= .6*seen.sum():
            mine = same                                 # one find over two pieces of a thing: each gets what lies nearer to it
        elif k is not None and share[k] >= max(20, .6*seen.sum()) and find.get("role") == rows[k].get("role") == "scene":
            mine = [k]                                  # a surface that another word found runs on
        elif k is not None and share[k] >= max(20, .6*seen.sum()) and share[k] >= .3*rows[k]["mask"].sum() and new.sum() <= seen.sum():
            mine = [k]                                  # another word for the thing itself
        else:
            mine = []
        left = new
        if mine:
            away = [ndimage.distance_transform_edt(~(rows[i]["mask"] & seen)) for i in mine] if len(mine) > 1 else None
            near = np.argmin(away, axis=0) if away else np.zeros(hole.shape, int)
            for n, i in enumerate(mine):
                part = new & (near == n)
                got = part if rows[i].get("role") == "scene" else _reaches(part, mask, rows[i]["mask"] & seen)
                rows[i]["claim"] = rows[i].get("claim", np.zeros(hole.shape, bool)) | got
                left = left & ~got
            if left.sum() < max(20, .05*new.sum()):
                continue
        if mine or left.sum() > seen.sum():
            if not any(np.count_nonzero(f["mask"] & left) > .5*min(left.sum(), f["mask"].sum()) for f in fresh):
                fresh.append(dict(word=find["word"], source=find["source"], words={find["word"]: find["score"]}, soft=find["mask"],
                                  role=find.get("role"), score=find["score"], mask=left, parent=None, came="into view"))
        elif unclear is not None:
            unclear.append({"word": find["word"], "at": layer_own.box(new)})
    taken = {r["name"] for r in rows}
    for f in fresh:
        base = layer_own.named(f["word"])
        f["name"] = next(n for n in (base, *(f"{base}_{k}" for k in range(2, 999))) if n not in taken)
        taken.add(f["name"])
    every = rows+fresh
    owner = np.full(hole.shape, -1, np.int32)
    for k, r in enumerate(every):
        owner[r["mask"] & ~hole] = k
    # Small things win over the surfaces they stand on; a claim must be connected to what is seen of its thing.
    claims = sorted(((np.count_nonzero(r["mask"]), k, r.get("claim", r["mask"] & hole)) for k, r in enumerate(every)), key=lambda c: -c[0])
    for _, k, claim in claims:
        owner[claim & hole] = k
    if rows:
        owner = layer_own.fill_rest(after, owner, depth)
    elif (unknown := owner < 0).any():
        name = next(n for n in ("unnamed", *(f"unnamed_{k}" for k in range(2, 999))) if n not in taken)
        owner[unknown] = len(every)
        every.append(dict(name=name, word="unnamed", source="unnamed", role=None, parent=None,
                          words={}, score=0., soft=unknown.astype(np.float32)))
    out = []
    for k, r in enumerate(every):
        r.pop("claim", None)
        mask = owner == k
        if mask.any():
            values = depth[mask]
            out.append({**r, "mask": mask, "made": mask & hole, "area": int(mask.sum()), "box": layer_own.box(mask),
                        "depth": [round(float(np.percentile(values, q)), 3) for q in (10, 90)]})
    return out


def _rest_on_ground(out, behind, source, held):
    """Names of new rest layers that show `source` in `held` (bool), each just above the topmost layer of `behind` there, also when
    that is a shade, which would tint what lies beneath it."""
    import numpy as np
    import layer_cleanup

    below = [la for la in behind.ordered() if la.visible and not behind.rest_patch_carrier(la)]
    seen = np.full(held.shape, -1, np.int32)
    for i, la in enumerate(below):
        seen[la.alpha > 0] = i
    made = []
    for i in np.unique(seen[held]):
        owner = out.get(below[max(0, i)].name)
        at = np.nonzero(held & (seen == i))
        patch = layer_cleanup.rest_patch(out, owner, at, source[at], top=True, suffix="ground_rest")
        if out.tree is not None:                        # paint on a shade is no shade itself
            row = next(row for row in out.tree["parts"] if row["name"] == patch.name)
            row["role"] = "object" if owner.blend != "normal" else row["role"]
        order = [la for la in out.ordered() if la is not patch]
        last = max(k for k, la in enumerate(order) if la is owner or out.rest_patch_carrier(la) == owner.name)
        order.insert(last + 1, patch)
        for z, la in enumerate(order):
            la.z = float(z)
        made.append(patch.name)
    return made


def put_front(source, plate, behind, members, *, questions=None, grounded=None):
    """Put accepted front rasters over a finished plate without editing its layers. What differs at rest goes with the member it
    lies beside, but in `grounded` (bool) with what lies there behind the group, so that it stays when a member moves."""
    import numpy as np
    from scipy import ndimage
    import layer_cleanup
    from layer_fill_shared import also_gone
    import layer_tree

    source, plate = (np.asarray(p) for p in (source, plate))
    shape = (behind.height, behind.width)
    if any(p.shape[:2] != shape for p in (source, plate)):
        raise ValueError("P0, P1, and the set behind must share a canvas.")
    if layer_cleanup.rest_error(behind, plate)["max"] != 0:
        raise ValueError("The set behind must reproduce the accepted P1 exactly.")
    if bad := behind.validate():
        raise ValueError(f"The set behind is invalid. {bad[0]}")
    out = behind.copy()
    if out.tree is None:
        out.tree = dict(schema=layer_tree.SCHEMA, width=behind.width, height=behind.height,
                        parts=[dict(name=l.name, id=l.id, role="scene" if l.role == "background" else "object")
                               for l in behind.ordered()])
    known = {p["name"] for p in out.tree["parts"]} | set(out.names())
    names = [m["name"] for m in members]
    for name in names:
        if name in known or names.count(name) != 1:
            raise ValueError(f"Front member {name!r} needs a unique name.")
    order = out.ordered()
    for spec in members:
        name, rgba = spec["name"], np.asarray(spec["rgba"])
        if rgba.shape != (*shape, 4) or rgba.dtype != np.uint8 or not rgba[..., 3].any():
            raise ValueError(f"Front member {name!r} needs a nonempty RGBA on this canvas.")
        parent = spec.get("parent")
        if parent and parent not in known and parent not in names:
            raise ValueError(f"Front member {name!r} names missing parent {parent!r}.")
        layer = out.add(name, rgba.copy(), id=out.next_id(), role="element")
        if cover := spec.get("root_under"):
            if cover not in behind.names():
                raise ValueError(f"Find and order the root cover {cover!r} on P1.")
            order.insert(order.index(out.get(cover)), layer)
        else:
            order.append(layer)
        row = dict(name=name, id=layer.id, role="object", parent=parent, box=layer.bbox())
        if spec.get("piece_of"):
            row["piece_of"] = spec["piece_of"]
        if pivot := spec.get("pivot"):
            x, y = pivot
            if not 0 <= x < behind.width or not 0 <= y < behind.height:
                raise ValueError(f"Front member {name!r} has a pivot outside the picture.")
            row.update(joint=dict(x=x, y=y, by="caller"), motion=dict(kind="turn", range=[-40, 40]))
            if spec.get("bend"):                # cloth gives way: nothing turns at the start of the line, all of it past its end
                row["motion"].update(kind="bend", line=[[float(v) for v in at] for at in spec["bend"]],
                                     **({"beyond": spec["beyond"]} if spec.get("beyond") else {}))
        out.tree["parts"].append(row)
    if any(m.get("root_under") for m in members):
        # Keep every P1 layer in its existing relative order even at tied z.
        for i, layer in enumerate(order):
            layer.z = float(i)
    if bad := layer_tree.problems(out.tree, out):
        raise ValueError(f"Invalid front group. {bad[0]}")

    shown = out.composite()
    if not np.array_equal(source[..., 3], shown[..., 3]):
        raise ValueError("The front group and P1 must reproduce P0's opacity.")
    delta = source[..., :3].astype(np.int16) - shown[..., :3]
    pending = np.any(delta, axis=2)
    if (pending & (source[..., 3] != 255)).any():
        raise ValueError("A signed rest correction requires opaque pixels in P0.")
    if questions is None:
        named = np.logical_or.reduce([m.get("named", m["rgba"][..., 3] > 0) for m in members])
        questions = also_gone(source, plate, named)
    report = dict(front=names, unasked=questions, corrections={})
    if grounded is not None and (held := grounded & pending & ~np.logical_or.reduce([m["rgba"][..., 3] > 0 for m in members])).any():
        report["ground_rest"] = _rest_on_ground(out, behind, source, held)
        pending = pending & ~held
        delta[held] = 0
    if pending.any():
        # The frontmost named member owns overlaps. Unnamed differences get
        # a rest-only carrier and are shown for the caller to decide.
        where = np.nonzero(pending)
        from layer_move import Stack

        stack = Stack(out)
        owner = np.full(shape, -1, np.int32)
        members_by_name = {name: i for i, name in enumerate(names)}
        for layer in out.ordered():
            if layer.name in members_by_name:
                owner[layer.alpha > 0] = members_by_name[layer.name]
        moving = {name for member in members if member.get("pivot") for name in stack.carried(member["name"])}
        donors = np.isin(owner, [i for i, name in enumerate(names) if name in moving])
        if not donors.any():
            donors = owner >= 0
        nearest = ndimage.distance_transform_edt(~donors, return_distances=False, return_indices=True)
        carrier = owner[where].copy()
        unowned = carrier < 0
        carrier[unowned] = owner[nearest[0][where][unowned], nearest[1][where][unowned]]
        # A changed place that touches one member at most goes with one as a whole. Split between two, half of it would change at a turn.
        loose = np.zeros(shape, bool)
        loose[where] = unowned
        # Hairlines of redrawn ground tie everything together, so only what is changed clearly and broadly counts as one place.
        broad = ndimage.binary_opening(loose & (np.abs(delta).max(axis=2) > 24), np.ones((3, 3)))
        places, count = ndimage.label(broad, np.ones((3, 3)))
        beside = ndimage.grey_dilation(np.where(donors, owner, -1), size=(5, 5))
        owners = np.full(shape, -1, np.int32)
        owners[where] = carrier
        for number, box in enumerate(ndimage.find_objects(places), 1):
            box = tuple(slice(max(0, at.start - 3), at.stop + 3) for at in box)
            core = places[box] == number
            inside = ndimage.binary_dilation(core, np.ones((3, 3)), iterations=3) & loose[box]
            taken = np.bincount(owners[box][core])
            if np.count_nonzero(taken) > 1 and len(set(np.unique(beside[box][core])) - {-1}) < 2:
                owners[box][inside] = taken.argmax()
        carrier = owners[where]
        for i, name in enumerate(names):
            at = tuple(coord[carrier == i] for coord in where)
            if not len(at[0]):
                continue
            patch = layer_cleanup.rest_patch(out, out.get(name), at, source[at], top=True, suffix="rest")
            x0, y0, x1, y1 = patch.bbox()
            pixels = np.zeros((y1-y0, x1-x0, 3), np.int16)
            pixels[at[0]-y0, at[1]-x0] = delta[at]
            patch.extra["rest_delta"] = dict(box=[x0, y0, x1, y1], pixels=pixels)
            report["corrections"][name] = dict(layer=patch.name, pixels=len(at[0]))
    return out, report
