"""Mend the mask of a figure before it is cut: a segmenter tears large thin areas such as the hem of a cape."""
import math

REACH = 0.03         # widest notch that is looked into, share of the figure's diagonal
PASSES = 3
SPECK = 0.001        # loose pieces under this share of the figure are specks
NEAR = 6             # samples compared on either side
PLACE = 0.25         # weight of a pixel's place against its colour (Lab units per pixel, for a figure of 1000 px)
ALIKE = 0.8          # a pixel is cloth when it is this much closer to the figure's colours than to the backdrop's
UNLIKE = 9.0         # and at least this far (Lab) from every backdrop colour near it
ROUND = 0.35, 5.0    # or this share of the figure right round it has its very colour, give or take so much (Lab),
RARE = 0.4           # the backdrop near it has that colour less than this much as often,
TORN = 0.4           # and no outline runs between: this share of the tear's rim goes over into the figure without a step
INKED = 0.42, 12.0   # a patch is a real gap when this share of its rim is a drawn line, so much (L) darker than both its sides
LINE = 0.006         # half the width of such a line at most, share of the diagonal


def mend(rgb, mask, others=None, alpha=None):
    """`_once` until nothing more closes: what was closed tells about the cloth beside it."""
    facts = {"closed_px": 0, "specks_px": 0}
    for _ in range(PASSES):
        mask, more = _once(rgb, mask, others, alpha)
        facts = {k: v + more[k] for k, v in facts.items()}
        if not more["closed_px"]:
            break
    return mask, facts


def _once(rgb, mask, others, alpha):
    """(mask, facts) with holes and notches closed where the picture goes on as it does in the figure round them, and
    without specks. What looks like the backdrop beside the figure stays open, so does a gap with a drawn outline round
    it, what is see-through (`alpha`) or belongs to somebody else (`others`). facts: {"closed_px", "specks_px"}."""
    import cv2
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree
    import part_own

    mask = np.asarray(mask) > 0.5
    label, n = part_own._label(mask)
    size = np.bincount(label.ravel(), minlength=n + 1)
    small = size < SPECK * mask.sum()
    small[0] = False
    specks = small[label]
    facts = {"closed_px": 0, "specks_px": int(specks.sum())}
    mask = mask & ~specks
    if not mask.any():
        return mask, facts
    ys, xs = np.nonzero(mask)
    diagonal = math.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1)
    r = max(3, round(REACH * diagonal))
    y0, y1, x0, x1 = max(0, ys.min() - 3 * r), ys.max() + 3 * r + 1, max(0, xs.min() - 3 * r), xs.max() + 3 * r + 1
    box = (slice(y0, y1), slice(x0, x1))
    own = mask[box]
    free = np.ones_like(own) if others is None else ~(np.asarray(others)[box] > 0.5)
    if alpha is not None:
        free &= np.asarray(alpha)[box] > 127
    pad = np.pad(own, r + 1)
    wide = ndimage.distance_transform_edt(~pad) <= r
    closed = (ndimage.distance_transform_edt(wide) > r)[r + 1:-r - 1, r + 1:-r - 1]
    open_ = ndimage.binary_fill_holes(closed) & ~own & free
    away = ~closed & ~own & free & (ndimage.distance_transform_edt(~own) > 2) & (ndimage.distance_transform_edt(~own) <= 3 * r)
    if not open_.any() or not away.any():
        return mask, facts
    lab = part_own._lab(cv2.GaussianBlur(np.ascontiguousarray(rgb[box]), (3, 3), 0))[1]
    place = PLACE * 1000 / diagonal

    def samples(where, most=60000):
        y, x = np.nonzero(where)
        step = max(1, len(y) // most)
        y, x = y[::step], x[::step]
        return np.column_stack([lab[y, x], y * place, x * place])
    # The rim of a mask holds some of the backdrop, so the figure is read a little further in.
    inner = own & (ndimage.distance_transform_edt(own) > 2) & ndimage.binary_dilation(open_, iterations=r)
    if not inner.any():
        return mask, facts
    y, x = np.nonzero(open_)
    at = np.column_stack([lab[y, x], y * place, x * place])

    def far(where):
        known = samples(where)
        _, i = cKDTree(known).query(at, k=min(NEAR, len(known)))
        return np.linalg.norm(known[i.reshape(len(at), -1), :3] - at[:, None, :3], axis=2).mean(axis=1)
    like = np.zeros(own.shape, np.float32)
    behind = far(away)

    def share(where, reach):
        """Share of `where` within `reach` px of each doubtful pixel that has its colour."""
        known, mine = samples(where, 6000), at[doubt]
        for v in (known, mine):
            v[:, :3] /= ROUND[1]
            v[:, 3:] /= reach * place
        both, near, colour = (cKDTree(known[:, k]).query_ball_point(mine[:, k], 1, p=np.inf, return_length=True)
                              for k in (slice(None), slice(3, None), slice(3)))
        return np.where(near > 0, both / np.maximum(1, near), colour / len(known))         # none near: all there is
    sure = (behind > UNLIKE) & (far(inner) < ALIKE * behind)
    doubt = np.flatnonzero(~sure)
    if len(doubt):
        cloth = share(inner, r / 2)
        torn = np.zeros(own.shape, bool)
        torn[y[doubt], x[doubt]] = (cloth > ROUND[0]) & (share(away, 2 * r) < RARE * cloth)
        gap, (ny, nx) = ndimage.distance_transform_edt(~own, return_indices=True)
        rim = torn & (gap < 1.5)
        even = rim & (np.linalg.norm(lab - lab[ny, nx], axis=2) < ROUND[1])
        label, n = part_own._label(torn)
        rims, evens = (np.bincount(label[m], minlength=n + 1) for m in (rim, even))
        sure[doubt] = (evens > TORN * np.maximum(1, rims))[label[y[doubt], x[doubt]]] & torn[y[doubt], x[doubt]]
    like[y, x] = sure
    # The open pixels round each vote, so neither lace nor crumbs are made.
    vote = ndimage.uniform_filter(like, 5) > 0.5 * ndimage.uniform_filter(open_.astype(np.float32), 5)
    new = open_ & vote
    w = max(2, round(LINE * diagonal))
    light = lab[..., 0].astype(np.float32)
    ink = cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w + 1,) * 2)) - light
    label, n = part_own._label(new)
    gap, (ny, nx) = ndimage.distance_transform_edt(~new, return_indices=True)
    rim = own & (gap > 0) & (gap < 2.5)
    rims, inks = (np.bincount(label[ny, nx][m], minlength=n + 1) for m in (rim, rim & (ink > INKED[1])))
    new &= (inks <= INKED[0] * np.maximum(1, rims))[label]
    label, n = part_own._label(new | own)
    keep = np.unique(label[own])
    new &= np.isin(label, keep[keep > 0])
    holes, n = part_own._label(~(own | new))
    if n:                                               # pinholes that are left inside the cloth
        count = np.bincount(holes.ravel())
        tiny = count < max(12, SPECK * own.sum() / 4)
        ny, nx = ndimage.distance_transform_edt(~(own | new), return_distances=False, return_indices=True)
        step = np.bincount(holes.ravel(), np.linalg.norm(lab - lab[ny, nx], axis=2).ravel()) / np.maximum(1, count)
        tiny |= (count < SPECK * own.sum()) & (step < ROUND[1])                  # and small ones in its very colour
        tiny[0] = False
        new |= tiny[holes] & free & ~own
    out = mask.copy()
    out[box] |= new
    facts["closed_px"] = int(new.sum())
    return out, facts
