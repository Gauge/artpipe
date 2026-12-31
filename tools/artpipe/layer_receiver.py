"""Refine ownership of a receiver on the picture after its cover lifts."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def reoutline(picture, previous, rows, found, hole, cut, pixel_art=False):
    """Re-cut identified receivers in newly exposed paint, keeping the seen ownership."""
    import layer_own
    import pixel_layers

    ground = [r for r in rows if r.get("role") == "scene"]
    if not ground:
        return
    by_name = {r["name"]: r for r in rows}
    available = np.logical_or.reduce([r["mask"] for r in ground])
    style = pixel_layers.measured(picture, pixel_art) if pixel_art else None
    cells = pixel_layers.Cells(style, hole.shape) if style else None
    asks = []
    for index, hint in found.items():
        old = previous[index]
        row = by_name.get(old["name"])
        if row is None or row.get("role") == "scene" or not np.any((hint | row["made"]) & hole):
            continue
        x, y, u, v = layer_own.box(hint | (old["mask"] & ~hole))
        h, w = hole.shape
        pad = max(6, round(.04 * max(u-x, v-y)))
        at = np.s_[max(0, y-pad):min(h, v+pad), max(0, x-pad):min(w, u+pad)]
        asks.append((row, old["mask"] & ~hole, hint, at))
    if not asks:
        return
    mattes = cut([picture[at] for _, _, _, at in asks])
    if mattes is None:
        return
    for (row, seen, hint, at), matte in zip(asks, mattes):
        if matte is None or matte.shape != picture[at].shape[:2]:
            continue
        ids, n = ndimage.label((matte >= .5) & hint[at], np.ones((3, 3)))
        votes = np.bincount(ids[seen[at]], minlength=n+1)
        votes[0] = 0
        if votes.max() < max(20, .45 * seen[at].sum()):
            continue
        outline = np.zeros_like(hole)
        outline[at] = ids == votes.argmax()
        if cells:
            outline = cells.whole(outline)
        before = row["mask"]
        gained = outline & hole & available
        # Ownership can already have grown across the edge of the hole.
        # Only paint that the receiver actually owned before is seen paint.
        lost = before & ~seen & ~outline
        if not gained.any() and not lost.any():
            continue
        _set_mask(row, (before | gained) & ~lost, hole, layer_own.box)
        # Only the scene can give or receive paint at this edge. A fitted
        # outline cannot take a different named layer's pixels.
        border = ndimage.binary_dilation(lost)
        recipient = max(ground, key=lambda r: np.count_nonzero(r["mask"] & border))
        for r in ground:
            revised = r["mask"] & ~gained
            if r is recipient:
                revised |= lost
            if not np.array_equal(revised, r["mask"]):
                _set_mask(r, revised, hole, layer_own.box)
        available = (available | lost) & ~gained


def _set_mask(row, mask, hole, box):
    row.update(mask=mask, made=mask & hole, area=int(mask.sum()),
               box=box(mask) if mask.any() else [0, 0, 0, 0])
