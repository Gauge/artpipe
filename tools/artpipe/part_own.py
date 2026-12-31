"""Who owns each pixel of a figure, what moves with what, and where it turns. CPU only.

`own_parts(rgb, figure, parts)` takes the figure's mask and loose part masks from any source (`part_split`,
`layerfind`, an artist) and returns parts that can be moved without leaving anything behind on a neighbour:

1. Explicit parents take priority. Contact supplies a provisional parent for other parts. A caller can fold an
   attached part into its parent with `fold`.
2. Pixels no part claims are the body's only where they form a solid area. Solid areas that touch one part and not
   the body, thin rims and specks go to the part they touch, by contact length and colour.
3. The border between two parts is moved to the nearest colour edge inside a narrow band; segmenter masks are a few
   pixels off, and that offset is the rim that shows when a part moves.
4. A part marked `strands` that passes both behind and in front of the body becomes `NAME_back` and
   `NAME_front` with one parent. A relative depth map decides which side is in front where the two meet.
5. Every row gets `parent` and `joint`: the point where it meets its parent, at the end away from its free tip.

The result is a partition: every figure pixel has exactly one owner. Hidden pixels are not invented here.
"""

from __future__ import annotations

import itertools
import re

import cv2
import numpy as np
from layer_own import grow as _grow, to_lab

HEAD, BODY = "head", "body"
_LIMB_PARTS = frozenset({"limb", "arm", "upper_arm", "forearm", "hand", "leg", "foreleg", "hindleg", "thigh", "shin", "foot", "paw", "tail", "wing", "fin"})
BAND = 0.006         # half width of the zone in which a border may move, share of the figure's diagonal
SPECK = 0.01         # pieces under this share of their part's largest piece are specks
SOLID = 0.002        # unclaimed areas under this share of the figure are never a body of their own
LEFT_OVER = 0.5      # an unclaimed area larger than this share of the part it touches is no leftover of that part
DOUBLE = 0.1         # a part left with less than this share of its mask after overlaps is a duplicate of the others
STRATA_SHARE = 0.1   # hair with less than this on one side stays one part: such a side was scraps, not a lock
OUTLINE_DARK = 12.0  # lightness by which a line between hair and its neighbour is darker than the hair beside it
LINE_MIN = 6.0       # colour difference (Lab) by which a thin strand must stand out from what it crosses
REACH = 0.12         # how far from a strand part its loose strands are looked for, share of the figure's diagonal
FLYING = 0.15        # loose strands beyond the figure, share of the hair; more than that are lines of a drawing
CROSSED = 0.3        # strands over a neighbour against the neighbour's tips: gaps between strands look like tips too
PLAIN = 7.0          # mean colour step (Lab) along a border under which there is no line to follow
STRAY = 0.05         # a piece outside the figure's mask, apart from its part and under this share of it, is backdrop
TIP_REACH = 5        # how far beyond the figure's mask a tip is followed, in band widths
TIP_STEP = 14.0      # colour difference (Lab) by which a tip must stand out from the backdrop
DEEP = 0.2           # depth step (0..1 map) behind which a part is not in front, whatever its strands say
DEPTH_MARGIN = 0.01  # depth step (0..1 map) under which a contact does not vote


def base_word(name, figure=None):
    """`kitten_ear_2` -> `ear`, `arm_l` -> `arm`: the part word without figure, side and number."""
    name = str(name).lower()
    if figure and name.startswith(str(figure).lower() + "_"):
        name = name[len(str(figure)) + 1:]
    return re.sub(r"(_(l|r|left|right|front|back|side_unsure|\d+))+$", "", name)


def part_kind(row):
    """Normalized explicit `part` field (`leg_l` -> `leg`, `face_base` -> `face`), never guessed from `name`."""
    val = row.get("part") if isinstance(row, dict) else None
    return re.sub(r"(_(l|r|left|right|front|back|base|\d+))+$", "", str(val).lower()) if val else ""


def _strands_kind(row, has_sides=False):
    """Explicit strand kind from caller fields: 'lines', 'strands', or None (plainest safe default: not divided)."""
    val = row.get("strands")
    if val == "lines":
        return "lines"
    if val is True or val == "strands" or has_sides:
        return "strands"
    return None


def _short(name, figure):
    """A part's own name; callers may copy the full `kitten_ear_l` from elements.json."""
    return name[len(figure) + 1:] if isinstance(name, str) and name.startswith(figure + "_") else name


def _disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _open(m, r):
    # A border of zeros: the picture's edge must not keep a rim alive.
    p = cv2.copyMakeBorder(m.astype(np.uint8), r + 1, r + 1, r + 1, r + 1, cv2.BORDER_CONSTANT, value=0)
    p = cv2.morphologyEx(p, cv2.MORPH_OPEN, _disk(r))
    return p[r + 1:-r - 1, r + 1:-r - 1] > 0


def _label(m):
    from scipy import ndimage
    return ndimage.label(m, structure=np.ones((3, 3), bool))


def _lab(rgb):
    smooth = cv2.bilateralFilter(np.ascontiguousarray(rgb[..., :3]), 7, 30, 5)
    return smooth, to_lab(smooth)


def _best_owner(piece, owner, lab, r, banned=(-1,)):
    """The label around `piece` it touches and matches best: contact length, less for a different colour."""

    ys, xs = np.nonzero(piece)
    pad = 3 * r + 2
    win = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
    p, o, c = piece[win], owner[win], lab[win]
    touch = _grow(p, 1) & ~p
    near = _grow(p, 2 * r) & ~p
    mine = np.median(c[p], axis=0)
    best = None
    for k in np.unique(o[touch]):
        if k in banned:
            continue
        there = c[near & (o == k)]
        de = float(np.linalg.norm(np.median(there, axis=0) - mine)) if len(there) else 50.0
        score = int((touch & (o == k)).sum()) * float(np.exp(-de / 20))
        if best is None or score > best[1]:
            best = (int(k), score)
    return best[0] if best else None


def _snap(owner, smooth, r, unsure=None):
    """Move the borders between labels to the nearest colour edge within `r` px: flood from every label's core.
    The label `unsure` (what nobody claimed) gives way over twice that width."""
    from scipy import ndimage

    seeds = np.zeros(owner.shape, np.int32)
    labels = [k for k in np.unique(owner) if k >= 0]
    for k in labels:
        m = owner == k
        # Erode only against other labels, not against the outside of the figure.
        foe = cv2.dilate(((owner >= 0) & ~m).astype(np.uint8), _disk(2 * r if k == unsure else r)) > 0
        core = m & ~foe
        lab_m, n = _label(m)
        if n:                                                      # a thin piece without a core keeps its middle line
            has = np.unique(lab_m[core])
            for i in range(1, n + 1):
                if i not in has:
                    piece = lab_m == i
                    d = ndimage.distance_transform_edt(piece)
                    core |= piece & (d >= 0.6 * d.max())
        seeds[core] = k + 2
    seeds[owner < 0] = 1
    out = cv2.watershed(np.ascontiguousarray(smooth), seeds.copy())
    bad = (out <= 1) & (owner >= 0)
    if bad.any():
        ok = out > 1
        iy, ix = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        out = np.where(bad, out[iy, ix], out)
    return np.where(owner >= 0, out - 2, -1)


def _smooth_border(owner, sigma):
    """Take the comb out of the borders between labels; outside pixels stay outside."""
    from scipy import ndimage

    labels = [k for k in np.unique(owner) if k >= 0]
    best, arg = np.full(owner.shape, -1.0, np.float32), owner.copy()
    for k in labels:
        g = ndimage.gaussian_filter((owner == k).astype(np.float32), sigma)
        win = g > best
        best[win], arg[win] = g[win], k
    return np.where(owner >= 0, arg, -1)


def _even_border(owner, lab, r):
    """Where no line or colour edge runs along a border (one fur, two parts), let it run smoothly instead of raggedly."""
    from scipy import ndimage

    step = np.sqrt(sum(ndimage.gaussian_gradient_magnitude(lab[..., c], max(0.8, r / 4)) ** 2 for c in range(3))) * r / 1.6
    inside = owner >= 0
    line = np.zeros(owner.shape, bool)
    for axis in (0, 1):
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        line[tuple(a)] |= (owner[tuple(a)] != owner[tuple(b)]) & inside[tuple(a)] & inside[tuple(b)]
    if not line.any():
        return owner
    # Mean colour step along the border near each pixel, not only at it: a ragged stretch crosses a line now and then.
    n = ndimage.gaussian_filter(line.astype(np.float32), 2 * r)
    along = ndimage.gaussian_filter(np.where(line, step, 0).astype(np.float32), 2 * r) / np.maximum(n, 1e-6)
    return np.where((along < PLAIN) & (n > 1e-6), _smooth_border(owner, 2 * r), owner)


def _tips(raw, figure, owner, r, banned):
    """{label: pixels} just outside the figure that go on from one part to a point: horn tips, claws, twigs.

    They must stand out from a calm backdrop, be thin, hang on by a short contact and end within reach."""
    from scipy import ndimage

    ys, xs = np.nonzero(figure)
    reach = TIP_REACH * r
    pad = 2 * reach
    win = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
    fig, own, lab = figure[win], owner[win], raw[win]
    grown = _grow(fig, 2)
    if grown.all():
        return {}
    iy, ix = ndimage.distance_transform_edt(grown, return_distances=False, return_indices=True)
    size = np.zeros(fig.shape, np.float32)
    k = min(255, 6 * r + 1)
    for c in range(3):
        plane = np.clip(lab[..., c] * 2.55 if c == 0 else lab[..., c] + 128, 0, 255).astype(np.uint8)
        ground = cv2.medianBlur(plane[iy, ix], k).astype(np.float32)
        size += ((plane - ground) / (2.55 if c == 0 else 1)) ** 2
    size = np.sqrt(size)
    noise = cv2.medianBlur(np.clip(size[iy, ix] * 2, 0, 255).astype(np.uint8), k).astype(np.float32) / 2
    dist = ndimage.distance_transform_edt(~fig)
    near = (dist > 0) & (dist <= reach)
    out = near & (size > np.maximum(TIP_STEP, 4 * noise))
    pieces, n = _label(cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, _disk(1)) > 0)
    got = {}
    for i, box in enumerate(ndimage.find_objects(pieces), 1):
        box = tuple(slice(max(0, b.start - 2), b.stop + 2) for b in box)
        m = (pieces[box] == i) & ~fig[box]
        touch = _grow(m, 1) & fig[box]
        far = dist[box][m].max() if m.any() else 0
        if not touch.any() or far < 3 or far >= reach - 1.5 or touch.sum() > 2 * far + 4 or _open(m, max(2, r // 2)).any():
            continue
        owners = own[box][touch]
        k = int(np.bincount(owners[owners >= 0]).argmax()) if (owners >= 0).any() else -1
        if k < 0 or k in banned:
            continue
        # A tip has a colour of its part near it; a shadow or a blade of grass behind the part has not.
        about = tuple(slice(max(0, b.start - 2 * r), b.stop + 2 * r) for b in box)
        there = lab[about][own[about] == k]
        mine = np.median(lab[box][m], axis=0)
        if np.quantile(np.linalg.norm(there - mine, axis=1), 0.05) > 0.4 * np.median(size[box][m]):
            continue
        full = got.setdefault(k, np.zeros(owner.shape, bool))
        full[win][box] |= m
    return got


def _tidy(owner, lab, r, whole):
    """Give rims and specks of every label to the neighbour they touch and match. `whole`: labels of named parts."""

    moved = 0
    for k in [k for k in np.unique(owner) if k >= 0]:
        m = owner == k
        lab_m, n = _label(m)
        if n < 2:
            continue
        sizes = np.bincount(lab_m.ravel())
        sizes[0] = 0
        floor = max(24, SPECK * sizes.max()) if k in whole else max(24, 2 * SPECK * sizes.max())
        for i in np.flatnonzero((sizes > 0) & (sizes < floor)):
            piece = lab_m == i
            to = _best_owner(piece, owner, lab, r, banned=(-1, int(k)))
            if to is not None:
                owner[piece] = to
                moved += int(sizes[i])
    return moved


def _enclosed(child, trunk, y, x, reach):
    """Share of the child's outline near (y, x) that touches the trunk."""

    line = _grow(child, 1) & ~child
    ys, xs = np.nonzero(line)
    near = np.hypot(ys - y, xs - x) <= reach
    return float(trunk[ys[near], xs[near]].mean()) if near.any() else 0.0


def _joint(child, parent, rest, trunk, r):
    """Where `child` turns on `parent`: the contact at the end away from the child's free tip, moved to the middle of
    the child's own width there. `rest` (everything else of the figure) stands in when the two barely touch; `trunk` is
    the rest without the other limbs, because a paw that leans on a leg does not hang from it."""

    ys, xs = np.nonzero(child)
    size = float(np.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1))
    meet, by = child & _grow(parent, r), "contact"
    if meet.sum() < 0.1 * size * r:
        meet, by = child & _grow(rest, r), "neighbours"
    if not meet.any():
        return None
    my, mx = np.nonzero(meet)
    d = np.hypot(ys - my.mean(), xs - mx.mean())
    far = d >= np.quantile(d, 0.98)
    ty, tx = ys[far].mean(), xs[far].mean()
    # A cuff that brushes the hip counts as contact too, so check which end is enclosed: the free tip is the other one.
    e = np.hypot(ys - ty, xs - tx)
    root = e >= np.quantile(e, 0.98)
    ry, rx = ys[root].mean(), xs[root].mean()
    if _enclosed(child, trunk, ry, rx, 0.15 * size) < _enclosed(child, trunk, ty, tx, 0.15 * size):
        ty, tx = ry, rx
    away = np.hypot(my - ty, mx - tx)
    keep = away >= away.max() - 0.15 * size
    y, x = my[keep].mean(), mx[keep].mean()
    near = np.hypot(ys - y, xs - x) <= 0.12 * size
    if near.any():
        ay, ax = (y - ty) / (np.hypot(y - ty, x - tx) + 1e-6), (x - tx) / (np.hypot(y - ty, x - tx) + 1e-6)
        dy, dx = ys[near].mean() - y, xs[near].mean() - x
        across = dx * -ay + dy * ax                         # only across the limb, never along it
        y, x = y + across * ax, x - across * ay
    return {"x": round(float(x), 1), "y": round(float(y), 1), "contact_px": int(meet.sum()), "from": by}


def _parents(rows, given, owner, r, body_label=None):
    """({index: parent index}, questions), -1 for the body. Infer contact where no parent was supplied."""

    names = {row["name"]: i for i, row in enumerate(rows)}
    body_idx = len(rows)
    areas = {i: int((owner == i).sum()) for i in range(len(rows))}
    areas[-1] = int((owner == body_idx).sum())
    out, questions, ranked = {}, [], {}
    for i, row in enumerate(rows):
        if row["name"] in given:
            asked = given[row["name"]]
            out[i] = names.get(asked, -1) if asked else -1
            continue
        if "parent" in row and (row["parent"] in (None, body_label, BODY) or row["parent"] in names):
            asked = row["parent"]
            out[i] = names.get(asked, -1) if asked else -1
            continue
        mine = _grow(owner == i, 3 * r)
        touch = []
        bt = int((mine & (owner == body_idx)).sum())
        if bt:
            touch.append((bt, -1))
        for j in range(len(rows)):
            if j != i:
                t = int((mine & (owner == j)).sum())
                if t:
                    touch.append((t, j))
        touch.sort(key=lambda item: (-item[0], -areas[item[1]]))
        ranked[i] = [j for _, j in touch]
        # Contact with the body keeps the part on the body until the caller confirms another attachment.
        out[i] = -1 if bt or not ranked[i] else ranked[i][0]
        if len(touch) > 1 or (touch and touch[0][1] != -1):
            choices = [body_label if j == -1 else rows[j]["name"] for _, j in touch]
            questions.append({"about": row["name"], "ask": f"Which part carries {row['name']}?",
                              "choices": [c for c in choices if c], "at": _box(owner == i)})
    # Break inferred cycles by attaching the largest member in the cycle to its next-best non-cycle neighbour (or body).
    for _ in range(len(rows)):
        broken = False
        for i in out:
            seen, path, j = {i}, [i], out[i]
            while j != -1:
                if j in seen:
                    cyc = path[path.index(j):]
                    if all(k not in ranked for k in cyc):
                        raise ValueError(f"parents of {rows[i]['name']} form a loop")
                    inferred = [k for k in cyc if k in ranked]
                    pick = max(inferred, key=lambda k: areas[k])
                    out[pick] = -1
                    broken = True
                    break
                seen.add(j)
                path.append(j)
                j = out[j]
            if broken:
                break
        if not broken:
            break
    for i in out:
        seen, j = {i}, out[i]
        while j != -1:
            if j in seen:
                raise ValueError(f"parents of {rows[i]['name']} form a loop")
            seen.add(j)
            j = out[j]
    return out, questions


def _find_strands(lab, mask, where, r, reach, *, lines=False):
    """Thin lines that belong to a strand part but lie outside its mask: fly-away hair, whiskers. Segmenter masks
    miss them. A pixel counts when it differs from its surroundings (a wide median) towards the part's own colour,
    and the line it is on reaches the part. `where`: pixels that may be taken."""

    zone = _grow(mask, reach) & where & ~mask
    ys, xs = np.nonzero(_grow(mask, reach))
    pad = 6 * r
    win = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
    c, m, z = lab[win], mask[win], zone[win]
    k = 4 * r + 1
    ground = np.dstack([cv2.medianBlur(np.clip(c[..., i] * (2.55 if i == 0 else 1) + (0 if i == 0 else 128), 0, 255).astype(np.uint8), k)
                        for i in range(3)]).astype(np.float32)
    ground = np.dstack([ground[..., 0] / 2.55, ground[..., 1] - 128, ground[..., 2] - 128])
    diff = c - ground
    size = np.linalg.norm(diff, axis=-1)
    if lines:                                               # the mask is a loose zone around lines of any colour
        line = (size > LINE_MIN) & _grow(m, 2 * r) & where[win]
        core = m & line & ~_open(line, r)
    else:
        own = np.median(c[m], axis=0)
        to = own - ground
        far = np.linalg.norm(to, axis=-1)
        share = (diff * to).sum(-1) / np.maximum(far, 1e-3) ** 2
        off = np.linalg.norm(diff - share[..., None] * to, axis=-1)
        line = z & (size > LINE_MIN) & (far > 2 * LINE_MIN) & (share > 0.15) & (off < 0.85 * size + 2)
        core = m
    line &= ~_open(line, r)
    joined, n = _label(cv2.morphologyEx((line | core).astype(np.uint8), cv2.MORPH_CLOSE, _disk(2)) > 0)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(joined[core])] = True
    keep[0] = False
    out = np.zeros(mask.shape, bool)
    out[win] = line & keep[joined]
    return out


def _outlines(owner, light, hair, crossing, r):
    """Pixels of strand part `hair` that are the drawn outline of what lies in front of it: {owner: mask}.

    The segmenter's border runs in the middle of a drawn line, so half of a chin's or a horn's outline stays with the hair
    behind it and shows as a dotted line once the head turns. A thin dark line of the hair along a neighbour goes to that
    neighbour, except where loose strands cross over it (`crossing`): there the hair is in front and keeps its line."""

    mask = owner == hair
    wide = max(2, r // 2)
    if not mask.any():
        return {}
    ys, xs = np.nonzero(mask)
    y0, x0, pad = max(0, ys.min() - 3 * r), max(0, xs.min() - 3 * r), 3 * r + 1
    cut = np.s_[y0:ys.max() + pad, x0:xs.max() + pad]
    own, mine, over, value = owner[cut], mask[cut], crossing[cut], light[cut]
    # Only the hair counts; its neighbours pass for light, so that a line along the border is a thin dark line.
    alone = np.where(mine, value, 100).astype(np.float32)
    local = cv2.morphologyEx(alone, cv2.MORPH_CLOSE, _disk(wide))
    around = np.where(mine, value, 0).astype(np.float32)
    around = cv2.GaussianBlur(around, (0, 0), 2 * wide) / np.maximum(cv2.GaussianBlur(mine.astype(np.float32), (0, 0), 2 * wide), 1e-3)
    dark = mine & ~over & (np.minimum(local, around) - value > OUTLINE_DARK)
    out = {}
    for k in np.unique(own[_grow(mine, 1) & ~mine]):
        if k < 0:
            continue
        other = own == k
        line = dark & _grow(other, wide)
        parts, count = _label(line | (other & _grow(line, 1)))
        line &= np.isin(parts, np.unique(parts[other & (parts > 0)]))
        free = _grow(over & _grow(other, r), 2 * r)
        line &= ~free
        pieces, count = _label(line)                               # the end of a hair line that meets the border is no outline
        line &= np.bincount(pieces.ravel(), minlength=count + 1)[pieces] >= 2 * r
        if line.any():
            whole = np.zeros(owner.shape, bool)
            whole[cut] = line
            out[int(k)] = whole
    return out


def _split_strands(mask, crossing, rest, owner, depth, r, given=()):
    """(front, back, votes) of a strand part, or None when all of it passes on one side of the figure.

    Each stretch where the part meets one other owner gets one vote. A `given` point (x, y, front) on the stretch
    decides. Otherwise loose strands drawn over that owner (`crossing`) mean in front, unless the depth map puts the
    part far behind; tips of the owner that stick into the part mean behind; with neither, the depth map decides if
    there is one, else behind. Every pixel of the part then follows its nearest stretch."""
    from scipy import ndimage

    near = _grow(mask, r)
    side = np.zeros(mask.shape, np.int8)
    votes = []
    for k in np.unique(owner[near & rest]):
        other = rest & (owner == k)
        full = other | (crossing & _grow(other, r))
        inner = ~_grow(~full, max(1, r // 2))
        tips = other & ~_open(other, r)
        stretches, n = _label(_grow(mask & _grow(other, r), 2 * r))
        for i in range(1, n + 1):
            here = stretches == i
            meet = here & mask & _grow(other, r)
            if meet.sum() < 4 * r:
                continue
            over, under = int((crossing & inner & _grow(here, 2 * r)).sum()), int((tips & here).sum())
            step = None
            if depth is not None:
                a, b = here & mask & ~_grow(other, 2), here & other & ~_grow(mask, 2)
                step = float(np.median(depth[a]) - np.median(depth[b])) if a.any() and b.any() else 0.0
            asked = [f for x, y, f in given if here[min(max(int(y), 0), here.shape[0] - 1), min(max(int(x), 0), here.shape[1] - 1)]]
            if asked:
                front, by = asked[-1], "caller"
            elif over >= 4 * r and over >= CROSSED * under and (step is None or step > -DEEP):
                front, by = True, "strands"
            elif step is not None and not under >= 4 * r:
                front, by = step > DEPTH_MARGIN, "depth"
            else:
                front, by = False, "tips" if under >= 4 * r else "default"
            side[meet] = 1 if front else -1
            ys, xs = np.nonzero(meet)
            votes.append({"owner": int(k), "at": [int(xs.mean()), int(ys.mean())], "front": bool(front), "by": by,
                          "over_px": over, "under_px": under,
                          "depth_step": None if step is None else round(step, 3)})
    if not votes:
        return None
    iy, ix = ndimage.distance_transform_edt(side == 0, return_distances=False, return_indices=True)
    front = mask & (side[iy, ix] > 0)
    back = mask & ~front
    if min(front.sum(), back.sum()) < STRATA_SHARE * mask.sum():
        return None, None, votes
    return front, back, votes


def own_parts(rgb, figure, parts, *, name="figure", parents=None, fold=(), depth=None, sides_at=None, band=BAND, tips=True):
    """Clean ownership of a figure's pixels. Returns (rows, report).

    rgb: (H, W, 3) uint8. figure: mask in [0, 1] or bool. parts: rows with `name` and `mask`; smaller masks win where
    two overlap. parents: {part name or word: parent name, word or None for the body}, overrides the defaults.
    fold: part names or words to merge into their parent instead of keeping a row. depth: relative map in 0..1,
    larger is nearer; it helps to split strand parts.
    tips: follow horn tips, claws and twigs a little beyond the figure's mask; off where `figure` is itself a part.
    Names may carry the figure's prefix. Names in `parents` and `sides_at` that match no part are in `report["unmatched"]`.
    sides_at: {strand part: {"front": [[x, y]], "back": [[x, y]]}}: points where the part meets a neighbour and is known
    to pass in front of it or behind it; they decide over the evidence (`report["strata"]`).
    Rows: the body first (role "body"), then the parts, each with `mask` (bool), `parent` (row name, None for the
    body), `joint` {"x", "y", "contact_px", "from"} or None, `stratum` "front", "back" or None, `stratum_of`, `moves`
    (all rows that follow it), `box` and `area`.
    """

    rgb = np.asarray(rgb)[..., :3]
    fig = np.asarray(figure) > 0.5
    if fig.shape != rgb.shape[:2] or any(np.asarray(p["mask"]).shape != fig.shape for p in parts):
        raise ValueError("figure and part masks must have the picture's size")
    if not fig.any():
        raise ValueError("the figure mask is empty")
    rows = [dict(p) for p in parts]
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("part names must be unique")
    parents = {_short(k, name): (_short(v, name) if v is not None else None) for k, v in (parents or {}).items()}
    sides_at = {_short(k, name): v for k, v in (sides_at or {}).items()}
    fold_set = {_short(k, name) for k in fold} | set(fold)
    known = {r["name"] for r in rows} | {_short(r["name"], name) for r in rows}
    unmatched = sorted({k for k in [*parents, *sides_at] if k not in known} |
                       {v for v in parents.values() if v and v != BODY and v not in known})
    # Resolve short-name keys in `parents` and `sides_at` onto actual row names
    short_to_full = {_short(r["name"], name): r["name"] for r in rows}
    parents = {short_to_full.get(k, k): (short_to_full.get(v, v) if v else None) for k, v in parents.items()}
    sides_at = {short_to_full.get(k, k): v for k, v in sides_at.items()}
    kinds = [_strands_kind(r, r["name"] in sides_at) for r in rows]
    hard = [np.asarray(p["mask"]) > 0.5 for p in rows]
    zones = {i: m for i, m in enumerate(hard) if kinds[i] == "lines"}
    hard = [np.zeros(fig.shape, bool) if i in zones else m for i, m in enumerate(hard)]
    strays = 0
    for i, m in enumerate(hard):                                  # loose pieces of a mask out in the backdrop
        lab_m, count = _label(m)
        sizes = np.bincount(lab_m.ravel(), minlength=count + 1)[1:]
        inside = np.bincount(lab_m[fig], minlength=count + 1)[1:]
        drop = [k + 1 for k in range(count) if sizes[k] < STRAY * sizes.max() and inside[k] < 0.5 * sizes[k]]
        if drop:
            hard[i] = m & ~np.isin(lab_m, drop)
            strays += int(m.sum() - hard[i].sum())
    fig = fig | np.any(hard, axis=0) if hard else fig
    ys, xs = np.nonzero(fig)
    r = max(2, round(band * float(np.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1))))
    smooth, lab = _lab(rgb)
    raw = to_lab(rgb)
    n = len(rows)
    owner = np.where(fig, n, -1).astype(np.int32)                 # n is the body until the end
    for i in sorted(range(n), key=lambda i: -int(hard[i].sum())):
        owner[hard[i]] = i
    # A mask that others cover almost whole was a second find of the same thing; what is left of it is only a rim.
    doubles = [i for i in range(n) if hard[i].any() and (owner == i).sum() < DOUBLE * hard[i].sum()]
    for i in doubles:
        owner[owner == i] = n
    report = {"unmatched": unmatched, "doubles": [rows[i]["name"] for i in doubles], "band_px": r, "claimed_px": int((owner[fig] < n).sum()), "figure_px": int(fig.sum())}

    # What nobody claimed: solid areas first, then everything thin.
    loose = owner == n
    solid, count = _label(_open(loose, r))
    sizes = np.bincount(solid.ravel(), minlength=count + 1)
    sizes[0] = 0
    keep = [i for i in range(1, count + 1) if sizes[i] >= SOLID * fig.sum()]
    main = int(np.argmax(sizes)) if keep else None
    given = [], []
    for i in keep:
        area = _grow(solid == i, r) & loose
        ring = _grow(area, r) & fig & ~area
        touched = [k for k in np.unique(owner[ring]) if k < n and (owner[ring] == k).sum() >= 0.02 * ring.sum()]
        if i != main and len(touched) == 1 and area.sum() <= LEFT_OVER * (owner == touched[0]).sum():
            owner[area] = touched[0]
            given[0].append({"to": rows[touched[0]]["name"], "px": int(area.sum())})
        else:
            given[1].append(area)
    body = np.any(given[1], axis=0) if given[1] else np.zeros(fig.shape, bool)
    owner[(owner == n) & ~body] = -2                               # rims: owner still to be found
    rim = owner == -2
    report["rim_px"] = int(rim.sum())
    report["areas_given"] = given[0]
    if rim.any() and (owner >= 0).any():
        # Provisional nearest owner; the flood below then settles the exact border by colour.
        from scipy import ndimage
        iy, ix = ndimage.distance_transform_edt(owner < 0, return_distances=False, return_indices=True)
        owner = np.where(rim, owner[iy, ix], owner)
    owner[owner == -2] = n
    owner = _snap(owner, smooth, r, unsure=n)
    owner = _smooth_border(owner, max(1.2, r / 3))
    owner = _even_border(owner, lab, r)
    report["specks_px"] = _tidy(owner, lab, r, set(range(n)))
    report["specks_px"] += _tidy(owner, lab, r, set(range(n)))

    grown = _tips(raw, owner >= 0, owner, r, {n, *(i for i in range(n) if kinds[i] is not None)}) if tips else {}
    for i, m in grown.items():
        owner[m] = i
    report["strays_px"], report["tips_px"] = strays, {rows[i]["name"]: int(m.sum()) for i, m in grown.items()}

    body_name = f"{name}_{BODY}"
    tree, questions = _parents(rows, parents, owner, r, body_label=body_name)
    report["questions"] = questions

    was = {}
    thin, report["strand_px"] = {}, 0
    for i in range(n):
        source = zones.get(i, owner == i)
        if kinds[i] is not None and source.any():
            my_root = _root_idx(i, tree)
            if i in zones:
                taboo = [j for j in range(n) if j != i and (rows[j].get("part") in _LIMB_PARTS)]
            else:
                taboo = [j for j in range(n) if j != i and tree[j] == my_root]
            thin[i] = _find_strands(raw, source, ~np.isin(owner, taboo), r, round(REACH * r / band), lines=(kinds[i] == "lines"))
            out_px, all_px = int((thin[i] & (owner < 0)).sum()), int((thin[i] & ~source).sum())
            if kinds[i] == "strands" and (out_px > FLYING * source.sum() or all_px > 2 * FLYING * source.sum()):
                # So many are the lines of a drawing: none outside the figure, and none on it if that is still too many.
                thin[i] = thin[i] & (owner >= 0) if all_px - out_px <= FLYING * source.sum() else source.copy()
                report["drawn_lines_px"] = report.get("drawn_lines_px", 0) + all_px
            was[i] = thin[i] & (owner >= 0)
            owner[thin[i]] = i
            report["strand_px"] += int(thin[i].sum())
    report["outline_px"] = 0
    for i in thin:                                                # an outline belongs to the shape in front
        if kinds[i] == "strands":
            for k, line in _outlines(owner, raw[..., 0], i, was[i], r).items():
                owner[line & (owner == i)] = k
                report["outline_px"] += int(line.sum())

    report["folded"] = {}
    for i in range(n):
        if (rows[i]["name"] in fold_set or _short(rows[i]["name"], name) in fold_set) and (owner == i).any():
            report["folded"][rows[i]["name"]] = rows[tree[i]]["name"] if tree[i] >= 0 else body_name
            owner[owner == i] = tree[i] if tree[i] >= 0 else n
            for j in tree:
                if tree[j] == i:
                    tree[j] = tree[i]
    alive = [i for i in range(n) if (owner == i).any()]
    report["empty"] = [rows[i]["name"] for i in range(n) if i not in alive and rows[i]["name"] not in report["folded"] and i not in doubles]
    label = {i: rows[i]["name"] for i in range(n)}
    limbs = [i for i in alive if rows[i].get("part") in _LIMB_PARTS]
    out = [{"name": body_name, "role": BODY, "mask": owner == n, "parent": None, "joint": None, "stratum": None}]
    for i in alive:
        up = tree[i]
        while up != -1 and up not in alive:
            up = tree[up]
        mask = owner == i
        behind = owner == (up if up != -1 else n)
        others = (owner >= 0) & ~np.isin(owner, [i, *_below(i, tree)])
        row = dict(rows[i])
        row.update(role="part", mask=mask, parent=label[up] if up != -1 else body_name,
                   joint=_joint(mask, behind, others, others & (behind | ~np.isin(owner, limbs)), r),
                   stratum=row.get("stratum"))
        sides = None
        if kinds[i] == "strands":
            my_parent = up
            siblings = {j for j in alive if j == my_parent or (my_parent != -1 and tree[j] == my_parent)}
            rest = np.isin(owner, [n, *[j for j in alive if j != i and j not in siblings]])
            sides = _split_strands(mask, was[i], rest, owner, depth, r,
                                   [(x, y, side == "front") for side in ("front", "back")
                                    for x, y in (sides_at.get(row["name"]) or {}).get(side, ())])
        if sides:
            report.setdefault("strata", {})[row["name"]] = [
                {**v, "owner": body_name if v["owner"] == n else label[v["owner"]]} for v in sides[2]]
        if sides and sides[0] is not None:
            for side, m in zip(("back", "front"), (sides[1], sides[0])):
                out.append({**row, "name": f"{row['name']}_{side}", "mask": m, "stratum": side, "stratum_of": row["name"]})
        else:
            out.append(row)
    split = {}
    for row in out:
        if row.get("stratum_of"):
            split.setdefault(row["stratum_of"], []).append(row)
    for row in out:                                   # a bow on split hair hangs from the side it touches most
        if row["parent"] in split:
            near = _grow(row["mask"], r)
            row["parent"] = max(split[row["parent"]], key=lambda s: int((near & s["mask"]).sum()))["name"]
    for row in out:
        row["area"] = int(row["mask"].sum())
        row["box"] = _box(row["mask"])
        row["moves"] = _followers(row, out)
    return out, report


def _root_idx(i, tree):
    while tree[i] != -1:
        i = tree[i]
    return i


def _below(i, tree):
    kids = [j for j in tree if tree[j] == i]
    return kids + [k for j in kids for k in _below(j, tree)]


def _followers(row, rows):
    out, todo = [], [row["name"]]
    while todo:
        k = todo.pop()
        for r in rows:
            if k in (r["parent"],) and r["name"] not in out:
                out.append(r["name"])
                todo.append(r["name"])
    return out


def _box(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
