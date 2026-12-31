"""Fit a horizontal contact line and separate a visible mirror image from its caster."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _likeness(top, bottom, valid):
    """Correlation of local detail. Reflection can change tint and reverse edge contrast."""
    a, b = top[valid][::3], bottom[valid][::3]
    if len(a) < 24:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return max(0., float(np.dot(a, b) / scale)) if scale > 1e-4 else 0.


def fit(source, caster, *, contact=None, proposal=None, changed=None):
    """Return a reflected support and the subset that was assigned to the caster.

    `contact` is an optional point on the horizontal mirror line. A candidate
    must resemble the visible subject across that line. When the segmenter
    selected both halves, the second silhouette is independent geometric
    evidence; a proposal or an aligned edit can instead corroborate a clean
    caster silhouette. The operation does not estimate a general water plane.
    """
    subject = np.asarray(caster) >= .5
    shape = source.shape[:2]
    if subject.shape != shape:
        raise ValueError("caster mask must match the source canvas")
    for mask in (proposal, changed):
        if mask is not None and np.shape(mask) != shape:
            raise ValueError("reflection evidence must match the source canvas")
    ys, xs = np.nonzero(subject)
    if len(ys) < 32 or np.ptp(ys) < 8:
        return None
    top, foot = int(ys.min()), int(ys.max()) + 1
    height = foot - top
    pad = max(2, min(16, round(height * .045)))
    x0, x1 = max(0, int(xs.min()) - pad), min(shape[1], int(xs.max()) + pad + 1)
    y0, y1 = max(0, top - pad), min(shape[0], foot + height + 2 * pad)
    roi = np.s_[y0:y1, x0:x1]
    raw = subject[roi]
    picture = source[roi][..., :3].astype(np.float32) / 255
    smooth = ndimage.gaussian_filter(picture, (1.7, 1.7, 0))
    detail = np.linalg.norm(picture - smooth, axis=-1)
    luminance = smooth @ np.array([.2126, .7152, .0722], np.float32)
    proposal = None if proposal is None else np.asarray(proposal)[roi] >= .5
    changed = None if changed is None else np.asarray(changed, dtype=bool)[roi]
    top, foot = top - y0, foot - y0
    lo, hi = top + max(8, round(.25 * height)), min(raw.shape[0] - 5, foot + pad)
    if contact is not None:
        line = round(contact[1]) - y0
        lo, hi = max(lo, line - 2), min(hi, line + 3)
    if lo > hi:
        return None

    def candidate(line, scale):
        length = min(round((line - top + pad) * scale), int(line * scale), raw.shape[0] - line)
        if length < 6:
            return None
        lower = np.s_[line:line + length, :]
        upper = line - 1 - np.floor(np.arange(length) / scale).astype(int)
        projected = raw[upper]
        count = np.count_nonzero(projected)
        if count < 24:
            return None
        observed = raw[lower]
        hits = np.count_nonzero(projected & observed)
        overlap = 2 * hits / (count + np.count_nonzero(observed))
        broad = ndimage.maximum_filter(projected, size=5)
        alike = max(_likeness(detail[upper], detail[lower], broad),
                    _likeness(luminance[upper], luminance[lower], broad))
        edited = float(changed[lower][projected].mean()) if changed is not None else 0.
        suggested = float(proposal[lower][projected].mean()) if proposal is not None else 0.
        outside = ~broad & ~observed
        surround = 0.
        attenuated = False
        if outside.sum() >= 24:
            near_a = picture[upper][outside][::3]
            near_b = picture[lower][outside][::3]
            level_a, level_b = np.median(near_a, axis=0), np.median(near_b, axis=0)
            surround = float(np.linalg.norm(level_a - level_b))
            visible = projected & observed
            if visible.sum() >= 24:
                contrast_a = np.median(np.linalg.norm(picture[upper][visible][::3] - level_a, axis=-1))
                contrast_b = np.median(np.linalg.norm(picture[lower][visible][::3] - level_b, axis=-1))
                attenuated = contrast_a >= .06 and contrast_b < .88 * contrast_a
        edit_above = float(changed[upper][projected].mean()) if changed is not None else 0.
        suggested_above = float(proposal[upper][projected].mean()) if proposal is not None else 0.
        independent = max(edited - edit_above, suggested - suggested_above) >= .30
        # Short crops inside one solid subject can agree by shape alone.
        # Require appearance evidence on both halves, and enough lower mask
        # to make a contaminated silhouette a plausible mirror.
        threshold = .24 if independent else .42 if surround >= .07 else .62
        merged = ((independent or attenuated or surround >= .07) and overlap >= .56
                  and np.count_nonzero(observed) >= max(24, .14 * len(ys))
                  and alike >= threshold)
        near_foot = abs(line - foot) <= max(3, pad)
        # An edit can redraw unrelated texture below an opaque object. If no
        # separate mask or contact corroborates it, require clearer visual
        # agreement than a rough change footprint.
        required = .50 if changed is not None and proposal is None and contact is None else .31
        confirmed = alike >= required and (edited >= .32 or suggested >= .44 or (contact is not None and alike >= .5))
        if not merged and not (near_foot and confirmed):
            return None
        score = alike + .65 * overlap + .30 * max(edited, suggested) - .12 * abs(1 - scale)
        return score, lower, projected, merged, alike, edited

    step = max(1, (hi - lo) // 40)
    trials = range(lo, hi + 1, step)
    # A tilted view of the receiving plane can compress the reflected silhouette.
    # Keep the contact fixed during scale search so objects beyond it never move.
    best, axis, stretch = None, None, 1.
    for line in trials:
        for scale in (.65, .82, 1., 1.18, 1.35):
            result = candidate(line, scale)
            if result is not None and (best is None or result[0] > best[0]):
                best, axis, stretch = result, line, scale
    if best is None:
        return None
    scales = (stretch - .06, stretch, stretch + .06)
    for line in range(max(lo, axis - step), min(hi, axis + step) + 1):
        for scale in scales:
            result = candidate(line, scale)
            if result is not None and result[0] > best[0]:
                best, axis, stretch = result, line, scale
    _, lower, projected, merged, alike, edited = best
    wide = ndimage.binary_dilation(projected, iterations=pad)
    patch = projected.copy()
    if merged:
        patch = raw[lower] & wide
    if proposal is not None:
        patch |= proposal[lower] & wide
    if changed is not None:
        patch |= changed[lower] & wide
    support = np.zeros(shape, bool)
    support[roi][lower] = patch
    if source.shape[2] == 4:
        support &= source[..., 3] == 255
    return {"line": axis + y0, "scale": round(stretch, 3), "support": support, "from_caster": support & subject,
            "likeness": round(alike, 3), "edit_share": round(edited, 3)}
