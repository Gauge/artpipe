"""Continue visible cross sections of a narrow surface through a supplied occlusion."""

import numpy as np
from scipy import ndimage as ndi

import layer_fill


_NEIGHBOURS = np.ones((3, 3), bool)
_BANK = .25  # look so far beyond each end of a gap, as a share of the width of the surface there
_RIM = 2   # avoid carrying the occluder's antialiased border along the object
_LEAST = 2 * _RIM + 4  # and at least so many columns: the rim and enough samples behind it
_TOLERANCE = 24  # per-channel difference from the local median


def _samples(rgb, donors, start, width, fraction, columns, diagonal, fit):
    """Measure the same fractional position across a few neighbouring sections."""
    projected = None
    if fit is None:
        rows = start[columns] + (fraction[:, None] * width[columns]).astype(int)
    else:
        origin, scale = fit
        projected = origin[columns] + fraction[:, None] * scale[columns]
        rows = np.floor(projected).astype(int).clip(start[columns], start[columns] + width[columns] - 1)
    points = rows, columns - rows if diagonal else columns
    valid = donors[points]
    distance = None
    if projected is not None:
        # Nearest pixel centres across the strip, breaking ties by distance
        # along it. A neighbouring column can be half a stripe out of phase.
        offset = np.where(valid, np.abs(rows + .5 - projected), np.inf)
        rank = offset.argsort(axis=1, kind="stable").argsort(axis=1)
        valid &= rank < 3
        distance = offset.min(axis=1)
    else:
        valid &= valid.cumsum(axis=1) <= 3
    # A median suppresses single ink flecks. Keep each side's location as well
    # as its colour so even an asymmetric cut preserves a linear light ramp.
    samples = np.ma.array(rgb[points], mask=np.repeat(~valid[..., None], 3, axis=2))
    colour = np.ma.median(samples, axis=1).filled(0)
    along = np.ma.median(np.ma.array(np.broadcast_to(columns, rows.shape), mask=~valid), axis=1)
    spread = np.abs(samples - colour[:, None]).max(axis=2).filled(255)
    reliable = (spread <= _TOLERANCE).sum(axis=1) >= 2
    return colour, along.filled(0), valid.any(axis=1), reliable, distance


def _fit_sections(start, width, occupied):
    """Estimate fractional centres and widths from the stepped raster outline."""
    def fit(values):
        data = values[occupied]
        line = np.polyval(np.polyfit(occupied, data, 1), occupied)
        result = values.astype(float)
        # Use a line for a straight run within rounding error. Smooth bends locally.
        result[occupied] = (line if np.max(np.abs(line - data)) <= .6
                            else ndi.gaussian_filter1d(data.astype(float), 1.6, mode="nearest"))
        return result

    scale = fit(width)
    return fit(start + width / 2) - scale / 2, scale


def _structure(rgb, donors, start, width, before, after, x, diagonal):
    """Check the entire visible profile for conflicts hidden by the two medians."""
    rows, cols = np.nonzero(donors)
    if diagonal:
        cols += rows
    banks = np.r_[before, after]
    use = np.isin(cols, banks)
    colour = rgb[donors][use].astype(int)
    rows, cols = rows[use], cols[use]
    order = cols.argsort(kind="stable")
    adjacent = (np.diff(cols[order]) == 0) & (np.diff(rows[order]) == 1)
    sharp = (np.abs(np.diff(colour[order], axis=0)[adjacent]) > 2 * _TOLERANCE).any()
    # At the same fractional position, the same material should repeat.
    fraction = (rows - start[cols] + .5) / width[cols]
    order = fraction.argsort()
    groups = np.r_[0, 1 + np.flatnonzero(np.diff(fraction[order]))]
    high = np.maximum.reduceat(colour[order], groups)
    low = np.minimum.reduceat(colour[order], groups)
    conflicts = int(((high - low).max(axis=1) > 2 * _TOLERANCE).sum())
    # A stripe can disappear entirely when only narrower sections are observed.
    full = width[banks][np.bincount(cols, minlength=len(width))[banks] == width[banks]]
    extrapolated = sharp and (not len(full) or width[x].min() < full.min() or width[x].max() > full.max())
    return sharp, conflicts, bool(extrapolated)


def _interpolate(rgb, donors, start, width, before, after, x, fraction, diagonal, fit=None):
    a, u, seen_a, stable_a, da = _samples(rgb, donors, start, width, fraction, before, diagonal, fit)
    b, v, seen_b, stable_b, db = _samples(rgb, donors, start, width, fraction, after, diagonal, fit)
    paired = seen_a & seen_b
    t = (x[paired] - u[paired]) / (v[paired] - u[paired])
    delta = np.abs(a[paired] - b[paired]).max(axis=1)
    conflict = delta > 2 * _TOLERANCE
    if fit is not None and conflict.any():
        # At a colour step favour the side with the closer transverse sample.
        # Equally aligned sides keep the original longitudinal interpolation.
        left = da[paired] * t
        right = db[paired] * (1 - t)
        np.divide(left, left + right, out=t, where=conflict & (left + right > 1e-6))
    values = np.rint(a[paired] * (1 - t[:, None]) + b[paired] * t[:, None]).astype(np.uint8)
    return paired, values, stable_a[paired] & stable_b[paired] & ~conflict, delta


def _profile(rgb, footprint, donors, y, x, *, diagonal=False):
    """Straighten the object in columns. Reject forks and interrupted outlines."""
    rows, cols = np.nonzero(footprint)
    if diagonal:
        # Group the original pixels by x+y without rotating the artwork.
        cols += rows
        x = x + y
    count = np.bincount(cols)
    # Diagonal samples are sqrt(2) pixels apart. A fine cord can lose a
    # whole edge under that subsampling, even when both ends agree.
    if diagonal and np.median(count[x]) < 4:
        return None
    left, right = x.min(), x.max()
    bank = max(_LEAST, round(_BANK * np.median(count[x])))
    lo, hi = max(0, left - bank), right + bank + 1
    occupied = np.flatnonzero(count[lo:hi]) + lo
    before = occupied[occupied < left][::-1]
    after = occupied[occupied > right]
    if not len(before) or not len(after):
        return None
    start = np.full(len(count), len(footprint))
    end = np.zeros_like(start)
    np.minimum.at(start, cols, rows)
    np.maximum.at(end, cols, rows + 1)
    width = end - start
    if (width[occupied] != count[occupied]).any():
        return None

    fraction = (y - start[x] + .5) / width[x]
    # On a taper, register both banks on the finer bank's pixel centres.
    # Rounding independently can put them on opposite sides of a thin stripe.
    resolution = max(width[before[0]], width[after[0]])
    fraction = (np.floor(fraction * resolution) + .5) / resolution
    args = rgb, donors, start, width, before, after, x
    paired, values, strong, delta = _interpolate(*args, fraction, diagonal)
    if not paired.any():
        return None
    # A cut nearly tangent to a bend stretches one section far more than others.
    ratio = width[occupied].min() / width[occupied].max()
    score = (strong.sum() * ratio, paired.sum(), -np.median(width[occupied]), -delta.mean())
    facts = dict(paired=int(paired.sum()), supported=int(strong.sum()),
                 bank_difference=round(float(delta.mean()), 2))

    def refine():
        # Preserve a repeatable raster pattern. Only revisit a disputed profile
        # or a smooth surface where rounding the outline can staircase the light.
        sharp, conflicts, outside = _structure(*args, diagonal)
        facts.update(conflicting_positions=conflicts, width_extrapolated=outside)
        if outside:
            facts["reason"] = "trim outside observed widths"
        if sharp and not conflicts and strong.all():
            return values
        fit = _fit_sections(start, width, occupied)
        origin, scale = fit
        position = (y - origin[x] + .5) / scale[x]
        seen, aligned, stable, _ = _interpolate(*args, position, diagonal, fit)
        if not np.array_equal(seen, paired):
            facts["reason"] = "different support under subpixel alignment"
            return values
        # Measure sensitivity to the pixel grid without any hidden truth.
        # A mean shift catches broad changes, the fraction catches lost lines.
        change = np.abs(values.astype(int) - aligned)
        shifted = (change.max(axis=1) > 32).mean()
        facts.update(alignment_mae=round(float(change.mean()), 3), shifted_fraction=round(float(shifted), 4))
        if change.mean() > 10 or shifted > .1:
            facts["reason"] = "colour sensitive to subpixel alignment"
        if "reason" not in facts and strong.all():
            aligned[~stable] = values[~stable]
        return aligned

    return score, facts, paired, refine


def _stable(rgb, donors):
    """Keep locally coherent material where the silhouette cannot guide a profile."""
    blocks = ndi.binary_erosion(donors, _NEIGHBOURS)
    spread = ndi.maximum_filter(rgb, (3, 3, 1)) - ndi.minimum_filter(rgb, (3, 3, 1))
    blocks &= spread.max(axis=2) <= 20
    return ndi.binary_dilation(blocks, _NEIGHBOURS) if blocks.any() else donors


def _bracketed(footprint, donors, hole):
    """Count only donors reached without crossing an empty pixel."""
    def reaches(surface, samples):
        col = np.arange(surface.shape[1])
        last_sample = np.maximum.accumulate(np.where(samples, col, -1), axis=1)
        last_gap = np.maximum.accumulate(np.where(surface, -1, col), axis=1)
        return last_sample > last_gap

    supported = np.zeros_like(hole)
    for surface, samples, result in ((footprint, donors, supported), (footprint.T, donors.T, supported.T)):
        result |= reaches(surface, samples) & reaches(surface[:, ::-1], samples[:, ::-1])[:, ::-1]
    return hole & supported


def _complete(rgb, visible, donors, hole, rgba, generated):
    # Do not borrow from a disconnected part, even inside the same bounding box.
    labels, _ = ndi.label(visible | hole, _NEIGHBOURS)
    footprint = labels == labels[hole][0]
    donors = donors & footprint
    if not donors.any():
        return dict(method="none", reason="no connected donors")

    clean = layer_fill.sources(donors, hole, rim=_RIM)
    y, x = np.nonzero(hole)
    options = []

    def consider(axis, candidate):
        if candidate:
            score, facts, paired, refine = candidate
            facts["axis"] = axis
            options.append((score, facts, paired, refine))

    consider("x", _profile(rgb, footprint, clean, y, x))
    consider("y", _profile(rgb.swapaxes(0, 1), footprint.T, clean.T, x, y))
    if not any(facts["supported"] == len(y) for _, facts, *_ in options):
        consider("x+y", _profile(rgb, footprint, clean, y, x, diagonal=True))
        consider("x-y", _profile(rgb[::-1], footprint[::-1], clean[::-1], len(rgb) - 1 - y, x, diagonal=True))
    if options:
        _, facts, paired, refine = max(options, key=lambda entry: entry[0])
        rgba[y[paired], x[paired], :3] = refine()
        generated[y[paired], x[paired]] = True
        if (clean & ndi.binary_dilation(hole, iterations=_RIM)).any():
            # layer_fill.sources can retain the rim for lack of interior.
            reason = "too few donors beyond rim"
        elif "reason" in facts:
            reason = facts["reason"]
        elif facts["supported"] == len(y):
            return facts | dict(method="profile")
        else:
            reason = "weak or conflicting banks"
    else:
        facts = {}
        reason = "no continuous profile"

    # Propose a conservative preview only where opposing surface is observed.
    remaining = hole & ~generated
    if remaining.any():
        # Allow a one-pixel alignment error in support, never in sampling.
        near = ndi.binary_dilation(donors, _NEIGHBOURS) & footprint & visible
        fill = _bracketed(footprint, near, remaining)
        if fill.any():
            material = _stable(rgb, clean)
            preview, method = layer_fill.fill_pixels(rgb, material, fill, method="smooth")
            rgba[fill, :3] = preview[fill]
            generated[fill] = True
            facts.update(fallback=method, fallback_pixels=int(fill.sum()))
    return facts | dict(method="profile" if options else facts.get("fallback", "none"), reason=reason)


def complete_occlusion(rgb, visible, hidden, *, support=None):
    """Return an isolated RGBA object, generated mask, status and per-gap evidence.

    Masks are boolean. Optional support restricts colour donors within visible.
    Visible always wins overlaps. An uncertain preview can be partial or empty.
    No pixel generated for one gap becomes evidence for another.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("expected HxWx3 uint8 RGB")
    for mask in (visible, hidden) if support is None else (visible, hidden, support):
        if not isinstance(mask, np.ndarray) or mask.shape != rgb.shape[:2] or mask.dtype != bool:
            raise ValueError("expected matching HxW boolean masks")
    rgba = np.zeros((*visible.shape, 4), np.uint8)
    rgba[visible, :3] = rgb[visible]
    donors = visible if support is None else visible & support
    generated = np.zeros_like(visible)
    labels, count = ndi.label(hidden & ~visible, _NEIGHBOURS)
    gaps = []
    boxes = ndi.find_objects(labels, max_label=count) if count else ()
    for label, box in enumerate(boxes, 1):
        margin = max(_LEAST, *(s.stop - s.start for s in box))
        crop = tuple(slice(max(0, s.start - margin), s.stop + margin) for s in box)
        hole = labels[crop] == label
        facts = _complete(rgb[crop], visible[crop], donors[crop], hole, rgba[crop], generated[crop])
        gaps.append(facts | dict(target=int(hole.sum()), generated=int(generated[crop][hole].sum()),
                                 box=[int(s.start) for s in box] + [int(s.stop) for s in box]))
    rgba[visible | generated, 3] = 255
    overlap = int((visible & hidden).sum())
    status = "complete" if gaps else "none"
    if overlap or any("reason" in gap for gap in gaps):
        status = "uncertain"
    evidence = dict(overlap=overlap, gaps=gaps)
    return dict(rgba=rgba, generated=generated, status=status, evidence=evidence)
