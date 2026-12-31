"""Attribute observed casts across occlusions and material boundaries."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from light_split import caster_contact_region


def _foot(mask, point, radius):
    y, x = np.nonzero(mask)
    height = np.ptp(y) + 1
    toe = y >= y.max() - max(2, min(radius, height * .12))
    width = float(np.ptp(x[toe]) + 1)
    if point is None:
        point = (float(np.median(x[toe])), float(y.max()))
    return np.asarray(point, dtype=float), max(radius, width * .55), max(height, width)


def _separate_origins(patch, box, contacts, feet, away, radius):
    """Check whether the feet launch distinct lanes before a shared dark area."""
    points = np.array([feet[name][0] for _, name, _ in contacts])
    origin = np.array([box[1].start, box[0].start])
    # Nearby penumbrae and soft source masks may shift a lane by a few pixels.
    near = ndimage.binary_dilation(patch, iterations=max(1, radius // 2))

    def inside(at, field):
        x, y = np.rint(at - origin).astype(int)
        return 0 <= x < patch.shape[1] and 0 <= y < patch.shape[0] and field[y, x]

    for i, a in enumerate(points):
        for b in points[i + 1:]:
            if abs((a - b) @ np.array([-away[1], away[0]])) < 3 * radius:
                continue
            for travel in (2 * radius, 4 * radius, 6 * radius):
                shift = away * travel
                if inside(a + shift, near) and inside(b + shift, near) and not inside((a + b) / 2 + shift, patch):
                    return True
    return False


def _contact_axes(regions, feet, radius):
    """Measure the strongest attached stretch of a cast for each contacted foot."""
    votes = {}
    for box, patch, x, y, contacts in regions:
        if not contacts:
            continue
        if len(contacts) > 1 and contacts[0][0] >= 2.5 * contacts[1][0]:
            contacts = contacts[:1]
        points = np.column_stack([x, y])
        distances = (np.array([np.linalg.norm(points - feet[n][0], axis=1) for _, n, _ in contacts])
                     if len(contacts) > 1 else None)
        nearest = distances.argmin(axis=0) if distances is not None else None
        for i, (count, name, _) in enumerate(contacts):
            point, _, extent = feet[name]
            start = points if nearest is None else points[(nearest == i) & (distances[i] <= max(8 * radius, extent))]
            if len(start) < max(8, 2 * radius):
                continue
            offset = start.mean(axis=0) - point
            length = np.linalg.norm(offset)
            if length < 2 * radius:
                continue
            axis = offset / length
            if nearest is not None and not _separate_origins(patch, box, contacts, feet, axis, radius):
                continue
            if name not in votes or count > votes[name][0]:
                votes[name] = (count, axis)
    return {name: axis for name, (_, axis) in votes.items()}


def _direction(votes):
    """Find a consensus from casts independently attached to different feet."""
    if len(votes) < 2:
        return None
    axes = np.array(list(votes.values()))
    agrees = axes @ axes.T >= .76
    winner = np.argmax(agrees.sum(axis=1))
    common = agrees[winner]
    if common.sum() < max(2, .6 * len(axes)):
        return None
    center = axes[common].mean(axis=0)
    return center / np.linalg.norm(center)


def assign(support, casters, *, direction=None, minimum=1):
    """Return disjoint supports by caster, leaving unsupported ownership explicit.

    A known or independently observed direction continues a cast from its
    ground contacts even when the cast has gaps. Where several directions from
    different feet can account for one piece, a directional distance divides
    the piece. Off-axis regions remain anonymous.
    """
    from layer_shadow import _split_component, light_direction

    radius = max(2, round(min(support.shape) * .012))
    feet, bands = {}, {}
    for name, mask, point in casters:
        loc = _foot(mask, point, radius)
        feet[name] = loc
        if point is None:
            # Lower edges or legs can be spread across several ground contacts.
            bands[name] = caster_contact_region(mask, radius * 3, lower_fraction=.72) & ~mask
        else:
            bands[name] = caster_contact_region(mask, radius * 3, point=point) & ~mask

    labels, _ = ndimage.label(support, np.ones((3, 3), bool))
    regions = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        patch = labels[box] == index
        yy, xx = np.nonzero(patch)
        if len(xx) < minimum:
            continue
        contacts = []
        for name, band in bands.items():
            seed = band[box] & patch
            count = int(np.count_nonzero(seed))
            if count >= max(2, radius // 2):
                contacts.append((count, name, seed))
        contacts.sort(key=lambda c: (-c[0], c[1]))
        regions.append((box, patch, xx + box[1].start, yy + box[0].start, contacts))

    away = light_direction(direction)
    local_axes = _contact_axes(regions, feet, radius) if away is None else {}
    away = _direction(local_axes) if away is None else away / np.linalg.norm(away)
    joined, anonymous = {}, []
    for box, patch, x, y, contacts in regions:
        pieces = _split_component(patch, contacts, minimum) if len(contacts) > 1 else None
        if ((away is None and (contacts or not local_axes)) or (pieces is not None and
                (len(pieces) > 1 or not _separate_origins(patch, box, contacts, feet, away, radius)))):
            # A single broad dark patch can touch several feet. A witnessed
            # split into contact cores also accounts for the necks between them.
            pieces = pieces if pieces is not None else _split_component(patch, contacts, minimum)
        else:
            names = []
            best = np.full(len(x), np.inf)
            owner = np.full(len(x), -1, dtype=np.int32)
            attached = {name for _, name, _ in contacts}
            for name, (point, width, extent) in feet.items():
                axis = away if away is not None else local_axes.get(name)
                if axis is None:
                    continue
                dx, dy = x - point[0], y - point[1]
                along = dx * axis[0] + dy * axis[1]
                cross = np.abs(dx * axis[1] - dy * axis[0])
                width = width + np.maximum(along, 0) * .13
                plausible = (along >= -radius) & (along <= max(7 * radius, 4 * extent)) & (cross <= width + radius)
                # A disconnected patch needs more than a chance intersection with a projected ray.
                if plausible.mean() < (.05 if name in attached else .40):
                    continue
                rank = cross / width + .18 * np.maximum(along, 0) / max(extent, radius)
                rank += .12 if name not in attached else 0
                better = plausible & (rank < best)
                index = len(names)
                names.append(name)
                best[better], owner[better] = rank[better], index
            pieces = []
            if len(names) == 1 and (names[0] in attached or np.isfinite(best).mean() >= .68):
                # Preserve the full contour when only one ray plausibly explains it.
                pieces = [(names[0], patch)]
            elif names:
                for i, name in enumerate(names):
                    part = np.zeros_like(patch)
                    part[patch] = owner == i
                    if part.any():
                        pieces.append((name, part))
                rest = np.zeros_like(patch)
                rest[patch] = owner < 0
                if rest.any():
                    pieces.append((None, rest))
            else:
                pieces = [(None, patch)]
        for name, part in pieces:
            if name is None:
                mask = np.zeros_like(support)
                mask[box] = part
                anonymous.append((None, mask))
            else:
                if name not in joined:
                    joined[name] = np.zeros_like(support)
                joined[name][box] |= part
    return [*joined.items(), *anonymous], away
