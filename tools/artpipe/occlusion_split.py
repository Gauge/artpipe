"""Conservative local depth from two visible marks and the dressed RGB sheet."""
from itertools import combinations

import cv2 as cv
import numpy as np


_LEAST = 8.         # byte RGB: below this whole levels and compression decide, not paint
_NOISE = 4.         # two paints are apart when they differ by so many times their own scatter


def _sample(rgb, mask):
    core = cv.erode(mask.astype(np.uint8), None) > 0
    return np.median(rgb[core if core.sum() >= 6 else mask], axis=0)


def _contrast(rgb, *masks):
    """How far two paints of this picture must lie apart to be told apart: by what each varies in itself."""
    spreads = []
    for mask in masks:
        core = cv.erode(mask.astype(np.uint8), None) > 0
        paint = rgb[core if core.sum() >= 6 else mask].astype(float)
        spreads.append(np.median(np.linalg.norm(paint - np.median(paint, axis=0), axis=1)) if len(paint) else 0.)
    return max(_LEAST, _NOISE * max(spreads))


def _outline(rgb, inside, a, b, left, right, labelled, contrast):
    """Match an observed crossing outline only if distinguishable from both banks."""
    # Exclude antialiased mixtures of the two interiors from the ink samples.
    axis = right - left
    inks = []
    for mark in (a, b):
        edge = mark & (cv.erode(mark.astype(np.uint8), None) == 0)
        samples = rgb[edge].astype(float)
        fraction = np.clip((samples - left) @ axis / (axis @ axis), 0., 1.)
        residual = np.linalg.norm(samples - left - np.outer(fraction, axis), axis=1)
        pigment = samples[residual >= contrast]
        if len(pigment) < max(8, .2 * len(samples)):
            return np.zeros_like(inside)
        inks.append(np.median(pigment, axis=0))
    separation = min(np.linalg.norm(inks[1] - ref) for ref in (left, right, inks[0]))
    result = np.zeros_like(inside)
    if separation >= contrast:
        # Where both pieces are outlined, a boundary sample can be a blend
        # of the two inks. Keep only the crossing side of that transition.
        axis = inks[1] - inks[0]
        delta = rgb[inside] - inks[0]
        fraction = np.clip(delta @ axis / (axis @ axis), 0., 1.)
        residual = np.linalg.norm(delta - np.outer(fraction, axis), axis=1)
        radius = min(14., .3 * separation)
        pure = np.linalg.norm(delta - axis, axis=1) <= radius
        result[inside] = pure | (labelled & (fraction > .5) & (residual <= radius))
    return result


def _ownership(rgb, obj, cross, support):
    """Learn from singly labelled interiors. A colour match only proposes a crossing."""
    a, b = obj & ~cross, cross & ~obj
    if min(a.sum(), b.sum()) < 4:
        return None
    left, right = _sample(rgb, a), _sample(rgb, b)
    separation = np.linalg.norm(left - right)
    contrast = _contrast(rgb, a, b)
    if separation < contrast:
        return None

    # Allow holes in both marks only inside their joint outline. Do not extend
    # a learned pigment into unmarked background of the same colour.
    outside = cv.dilate(np.pad((obj | cross).astype(np.uint8), 2), None)
    cv.floodFill(outside, None, (0, 0), 2)
    # Ignore tiny dents at exterior corners sealed by the one-pixel dilation.
    envelope = cv.erode((outside != 2).astype(np.uint8), None)[2:-2, 2:-2] > 0
    holes = support & envelope & ~(obj | cross)
    _, labels, stats, _ = cv.connectedComponentsWithStats(holes.astype(np.uint8))
    # A narrow empty seam beside an already marked crossing can also be
    # sealed by dilation. Only infer a hole bounded by separate object edges.
    inside = obj | cross
    for i, (x, y, w, h, size) in enumerate(stats[1:].tolist(), 1):
        if size < 4:
            continue
        box = np.s_[max(0, y-1):y+h+1, max(0, x-1):x+w+1]
        hole = labels[box] == i
        if sum(1 for _ in _contacts(a[box], hole)) >= 2:
            inside[box] |= hole
    colours = rgb[inside].astype(np.float32)
    da = np.linalg.norm(colours - left, axis=1)
    db = np.linalg.norm(colours - right, axis=1)
    both = obj[inside] & cross[inside]
    # At shared edges allow blends. Relabelling single-owner or missing
    # samples needs a much closer match than deciding a duplicate pixel.
    radius = min(36., .25 * separation)
    core = np.zeros_like(obj)
    core[inside] = db <= radius
    rim = cv.dilate(core.astype(np.uint8), None)[inside] > 0
    outline = _outline(rgb, inside, a, b, left, right, (obj | cross)[inside], contrast)
    outline[inside] &= rim
    matches = ((rim | both) & (db + 2 < da) & (db < .55 * separation)) | outline[inside]
    a[inside] = ~matches & (a[inside] | (both & (da + 2 < db) & (da < .55 * separation)))
    # A crossing mark may itself cover an object-coloured interruption.
    # Withhold these pixels rather than asserting either depth order.
    conflict = np.zeros_like(obj)
    conflict[inside] = b[inside] & (da <= radius) & ~outline[inside]
    b[inside] = (b[inside] | matches) & ~conflict[inside]
    return a, b, (core & obj & ~cross) | conflict, outline


def _contacts(obj, part):
    """Find separate stretches of object edge touching this component."""
    edge = (obj & (cv.dilate(part.astype(np.uint8), None) > 0)).astype(np.uint8)
    n, labels, stats, _ = cv.connectedComponentsWithStats(edge)
    # Opposite banks of a diagonal, one-pixel-wide cord can share corners.
    # Keep ordinary slanted edges intact unless this separates a single pair.
    if n == 2:
        count, separate, sizes, _ = cv.connectedComponentsWithStats(edge, connectivity=4)
        if count == 3:
            n, labels, stats = count, separate, sizes
    for i in range(1, n):
        x, y, w, h, size = stats[i]
        if size >= 3:
            v, u = np.nonzero(labels[y:y+h, x:x+w] == i)
            yield np.column_stack((x + u, y + v))


def _frame(p, q):
    """Fit an oblique coordinate frame to the two banks, allowing for taper."""
    centres = np.array([p.mean(0), q.mean(0)])
    offsets = [p - centres[0], q - centres[1]]
    # Equal influence for each bank. A longer edge of a curved, tapering
    # piece would otherwise pull both continuation probes towards itself.
    scatter = sum((d.T @ d) / np.sum(d * d) for d in offsets)
    values, axes = np.linalg.eigh(scatter)
    if values[0] > .10 * values[1]:
        return None
    along = axes[:, 1]
    spans = [np.ptp(d @ along) + 1 for d in offsets]
    across = centres[1] - centres[0]
    length = np.linalg.norm(across)
    if length < 2 or min(spans) < .5 * max(spans):
        return None
    # Judge the projected widths in pixels. Even an acute crossing can have
    # well-resolved edges and long independently observed arms.
    sine = abs(across @ axes[:, 0]) / length
    if sine * min(length, *spans) < 2 or length > 5 * np.mean(spans):
        return None
    return centres.mean(0), across, np.mean(spans) * along


def _arms(frame, a, b):
    """Probe independently marked continuations beyond all four ends."""
    centre, across, along = frame
    step = max(2., .55 * min(np.linalg.norm(across), np.linalg.norm(along)))

    def probe(direction, width, sign, spread, reach):
        depth, side = np.mgrid[.35:1:5j, -spread:spread:5j].reshape(2, -1)
        points = (centre + sign * np.outer(.5 + depth * reach / np.linalg.norm(direction), direction)
                  + np.outer(side, width))
        x, y = np.rint(points).astype(int).T
        valid = (x >= 0) & (x < a.shape[1]) & (y >= 0) & (y < a.shape[0])
        return y[valid], x[valid], side[valid]

    samples = []
    # Probe both object edges across at least half the inferred distance.
    # Shorter probes can match the offset ends of unrelated strips. Sample
    # more centrally on the crossing, which can narrow towards a tip.
    reach = max(step, .5 * np.linalg.norm(across))
    probes = [(across, along, a, .38, 18, reach, 5), (along, across, b, .2, 16, step, 0)]
    for direction, width, mark, spread, need, distance, flank in probes:
        for sign in (-1, 1):
            y, x, side = probe(direction, width, sign, spread, distance)
            hit = mark[y, x]
            if hit.sum() < need or np.unique(y[hit] * mark.shape[1] + x[hit]).size < 3:
                return None
            # Two offset ends can support the centre and just one side of
            # the inferred object. Require continuation on both flanks.
            if flank and min((side[hit] < 0).sum(), (side[hit] > 0).sum()) < flank:
                return None
            samples.append((y[hit], x[hit]))
    return samples


def _cross_section(frame):
    _, across, along = frame
    normal = np.array([-along[1], along[0]]) / np.linalg.norm(along)
    return normal, abs(normal @ across)


def _arm_area(marked, frame):
    """Estimate crossing area from the narrower of two adjacent half spans."""
    centre, across, along = frame
    y, x = np.nonzero(marked)
    points = np.column_stack((x, y)) - centre
    side, depth = (points @ np.linalg.inv([across, along])).T
    near = (abs(side) < .8) & (abs(depth) > .5) & (abs(depth) < 1.)
    return 2 * min((depth[near] > 0).sum(), (depth[near] < 0).sum())


def _bridge(rgb, part, p, q, arms, outline, frame, marked):
    """Interpolate between the two cut edges. Check local colour on both sides."""
    hull = cv.convexHull(np.vstack([p, q]).astype(np.int32))
    zone = cv.fillConvexPoly(np.zeros(part.shape, np.uint8), hull, 1) > 0
    gap = zone & part
    # Exclude the two measured banks themselves from the expected area.
    zone[p[:, 1], p[:, 0]] = zone[q[:, 1], q[:, 0]] = False
    # The rasterized convex hull rounds outwards. Its outer stair steps
    # can fall on the far side of either bank, especially on narrow cords.
    normal, width = _cross_section(frame)
    y, x = np.nonzero(zone)
    between = abs((np.column_stack((x, y)) - frame[0]) @ normal) <= width / 2 + .5
    if gap[y[between], x[between]].sum() < max(4, .80 * between.sum()):
        return None, "broken span"
    # An unresolved outline can leave just the coloured centre, even if
    # every pixel between the apparent banks belongs to the same strand.
    if gap.sum() < (2 / 3) * _arm_area(marked, frame):
        return None, "crossing narrows inside span"
    swatches = np.array([np.median(rgb[index], axis=0) for index in arms])
    obj = swatches[:2].mean(0)
    cross = swatches[2:].mean(0)
    separation = np.linalg.norm(obj - cross)
    spread = max(np.linalg.norm(swatches[i] - swatches[i+1]) for i in (0, 2))
    noise = max(np.median(np.linalg.norm(rgb[index] - swatch, axis=1)) for index, swatch in zip(arms, swatches))
    if separation < max(_LEAST, _NOISE * noise) or spread > .65 * separation:
        return None, "inconsistent arms"
    value = rgb[gap]
    dc = np.linalg.norm(value - cross, axis=1)
    do = np.linalg.norm(value - obj, axis=1)
    material = (dc < do) & (dc < .6 * separation)
    if material.mean() < .4 or (material | outline[gap]).mean() < .75:
        return None, "conflicting centre colour"
    return gap, None


def _trim_forks(channel, along):
    """Interpolate the two sides of a run past a locally wider junction."""
    rows = channel if abs(along[1]) >= abs(along[0]) else channel.T
    y, x = np.nonzero(rows)
    left = np.full(len(rows), rows.shape[1])
    right = np.full(len(rows), -1)
    np.minimum.at(left, y, x)
    np.maximum.at(right, y, x)
    width = right - left + 1
    # A tilted edge can vary by one pixel even on a constant-width piece.
    narrow = np.flatnonzero((width > 0) & (width <= np.median(width[width > 0]) + 1))
    inside = (y > narrow[0]) & (y < narrow[-1])
    low = np.interp(y, narrow, left[narrow])
    high = np.interp(y, narrow, right[narrow])
    rows[y, x] &= ~inside | ((x >= low - .5) & (x <= high + .5))


def _branch(part, gap, frame, extra_contacts):
    """Stop a foreground assignment from flooding into a joined backing piece."""
    centre, _, along = frame
    normal, width = _cross_section(frame)
    y, x = np.nonzero(part)
    offsets = np.column_stack((x, y)) - centre
    length = np.ptp(offsets @ (along / np.linalg.norm(along))) + 1
    if not extra_contacts and len(y) <= 1.5 * length * width:
        return part
    # At a fork keep only the channel that continues the measured cut edges.
    channel = gap.copy()
    channel[y, x] |= abs(offsets @ normal) <= .72 * width
    _trim_forks(channel, along)
    channel |= gap
    _, labels = cv.connectedComponents(channel.astype(np.uint8))
    return np.isin(labels, np.unique(labels[gap]))


def _unresolved(mask):
    """Locate uncertain evidence separately from anything safe to promote."""
    _, labels, regions, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    for i, (x, y, w, h, size) in enumerate(regions[1:].tolist(), 1):
        if size < 4:
            continue
        entry = dict(xywh=[x, y, w, h], pixels=size, reason="unresolved ownership")
        if size <= 1024:
            # Exact small colour islands as [row, first column, exclusive end].
            patch = labels[y:y+h, x:x+w] == i
            edges = np.diff(patch.astype(np.int8), axis=1, prepend=0, append=0)
            row, start = np.nonzero(edges > 0)
            _, end = np.nonzero(edges < 0)
            entry["runs"] = np.column_stack((row+y, start+x, end+x)).tolist()
        yield entry


def split_occlusion(rgb, object_mask, crossing_mask, *, support=None):
    """Split a visible crossing into front and backing, estimating only a footprint.

    Inputs are uint8 RGB and registered boolean masks. Optional support limits
    valid pixels. Only confirmed spans produce front and hidden pixels. Keep
    original marks for fallback when status is uncertain or none.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected HxWx3 uint8 RGB")
    shape = rgb.shape[:2]
    valid = np.ones(shape, bool) if support is None else np.asarray(support)
    obj, cross = map(np.asarray, (object_mask, crossing_mask))
    if any(m.shape != shape or m.dtype != bool for m in (obj, cross, valid)):
        raise ValueError("expected registered boolean masks")
    obj, cross = obj & valid, cross & valid
    front, hidden = np.zeros(shape, bool), np.zeros(shape, bool)
    candidates = []
    evidence = {"overlap_px": int((obj & cross).sum()), "candidates": candidates}

    def result(status, behind, reason):
        evidence["reason"] = reason
        return dict(front=front, behind=behind & ~front, hidden=hidden,
                    status=status, evidence=evidence)

    if not obj.any() or not cross.any():
        return result("none", cross, "empty mark")
    marks = _ownership(rgb, obj, cross, valid)
    if marks is None:
        return result("uncertain", cross & ~obj, "insufficient distinct samples")
    visible, strand, recovered, outline = marks
    object_samples = visible & obj & ~cross
    independent = cross & ~obj
    n, labels, stats, _ = cv.connectedComponentsWithStats(strand.astype(np.uint8))
    for i in range(1, n):
        x, y, w, h, size = map(int, stats[i])
        if size < 4:
            continue
        # Include nearby material for the arm tests.
        pad = max(w, h)
        box = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
        part = labels[box] == i
        entry = dict(xywh=[x, y, w, h], pixels=size)
        marked = part & independent[box]
        if not marked.any():
            if (part & obj[box]).sum() >= 4:
                candidates.append(dict(entry, reason="no independently marked continuation"))
            continue

        edges = list(_contacts(visible[box], part))
        if len(edges) > 12:
            candidates.append(dict(entry, reason="crowded contact"))
            continue
        for p, q in combinations(edges, 2):
            frame = _frame(p, q)
            if frame is None:
                continue
            arms = _arms(frame, object_samples[box], marked)
            if arms is None:
                candidates.append(dict(entry, reason="incomplete continuation"))
                continue
            gap, reason = _bridge(rgb[box], part, p, q, arms, outline[box], frame, marked)
            if gap is None:
                candidates.append(dict(entry, reason=reason))
                continue
            # When a nearly complete object mark continues through the gap,
            # honour its silhouette at the rounded hull fringe. Interior
            # omissions and interrupted marks still use the inferred span.
            if (gap & obj[box]).sum() >= .8 * gap.sum():
                gap &= obj[box] | (cv.erode(gap.astype(np.uint8), None) > 0)
            branch = _branch(part, gap, frame, len(edges) > 2)
            front[box] |= gap | (branch & cross[box])
            hidden[box] |= gap
            candidates.append(dict(entry, reason="continued", hidden_px=int(gap.sum())))
    # A larger component can also contain an unsupported one-sided tip. Keep
    # the location of the contradictory core even when no pair was possible.
    unresolved = (recovered | (obj & cross & ~visible)) & ~front
    candidates.extend(_unresolved(unresolved))
    if hidden.any():
        return result("confirmed", strand & cross, "paired edges and continuous crossing")
    if candidates:
        return result("uncertain", strand & cross, "unresolved contact")
    return result("none", strand & cross, "no interrupted object")
