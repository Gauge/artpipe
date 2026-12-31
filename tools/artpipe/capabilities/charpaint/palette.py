"""A drawing owns a visible patch. Use the model colour as a lookup only in blind spots."""

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from .projection import camera, SIZE
from . import lining
from .seams import match, feather


def clusters(samples, count):
    subset = samples[:: max(1, len(samples) // 40000)].astype("f").copy()
    if len(subset) < 2:
        return subset
    centers = cv.kmeans(
        subset, min(count, len(subset)), None, (3, 35, 0.2), 3, cv.KMEANS_PP_CENTERS
    )[2]
    return np.unique(centers, axis=0)


def breaks(depth):
    """Guard real overlaps, leaving shallow panel details available."""
    kernel = np.ones((3, 3), np.uint8)
    jump = cv.dilate(depth, kernel) - cv.erode(depth, kernel)
    height = cv.boundingRect((depth > -1e4).astype("uint8"))[3]
    return (
        cv.dilate((jump > 0.02 * height).astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    )


def crossing(depth, across, image):
    """Separate a foreground limb by the air gap seen at a right angle."""
    mask = depth > -1e4
    _, top, _, height = cv.boundingRect(mask.astype("uint8"))
    near = np.zeros_like(mask)
    radius = max(2, round(0.03 * height))
    # The perpendicular view runs from far to near. Require a substantial
    # central trunk behind the gap, and a smaller outer strip in front.
    for y in range(top + height // 5, top + 2 * height // 3):
        spans = np.flatnonzero(np.diff(np.r_[False, across[y], False])).reshape(-1, 2)
        if len(spans) < 2:
            continue
        i = np.argmax(spans[:, 1] - spans[:, 0])
        a, b = spans[i]
        if (
            i == len(spans) - 1
            or b - a < 2 * radius
            or abs((a + b) / 2 - SIZE / 2) > 0.12 * height
        ):
            continue
        c = spans[i + 1, 0]
        if c - b < radius * 0.5 or spans[-1, 1] - c > 0.18 * height:
            continue
        fg = depth[y] > (b + c - SIZE) / 2
        if fg.sum() < mask[y].sum() * 0.74 and fg.sum() >= radius * 0.35:
            near[y] = fg
    # Reject isolated runs, including fingers separated from a lone hand.
    near = cv.morphologyEx(
        near.astype("uint8"), cv.MORPH_OPEN, np.ones((radius, 3), "uint8")
    )
    if not near.any():
        return None
    dist = cv.distanceTransform(1 - near, cv.DIST_L2, 5)
    # The fingertips and their shadows often extend below the last
    # separable scan line.
    band = dist <= radius
    band |= (
        cv.dilate(
            near,
            np.ones((radius * 2 + 1, radius * 2 + 1), "uint8"),
            anchor=(radius, radius * 2),
        )
        > 0
    )
    if not np.any(mask & band & (near == 0) & (dist < radius * 0.5)):
        return None
    # Follow contiguous glove or sleeve colour past the margin. Bound
    # growth so matching cloth elsewhere cannot suppress a whole view.
    seed = near.astype(bool)
    _, ids = cv.distanceTransformWithLabels(
        1 - near, cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    alike = np.linalg.norm(image.astype("f") - image[seed][ids - 1], axis=2) < 32
    _, labels = cv.connectedComponents(
        (mask & (dist <= 2 * radius) & alike).astype("uint8")
    )
    extra = np.isin(labels, np.unique(labels[seed]))
    # Only the stable core can still paint the near surface.
    core = cv.distanceTransform(near, cv.DIST_L2, 5) > radius * 0.42
    return mask & (band | extra) & ~core, seed


def observations(
    points, normals, views, *, owners=None, piece=None, tones=None, hidden=None
):
    weight = np.zeros(len(points), "f")
    colour = np.zeros_like(points)
    ink = np.zeros(len(points), "f")
    for angle, (depth, image) in views.items():
        basis = camera(angle)
        u, v, d = (points @ basis).T
        x, y = [np.clip((a + SIZE / 2).astype(int), 0, SIZE - 1) for a in (u, v)]
        facing = normals @ basis[:, 2]
        visible = (facing > 0.22) & (
            np.abs(d - depth[y, x]) < 1.1 / np.maximum(facing, 0.18)
        )
        if owners is not None:
            visible &= owners[angle][y, x] == piece
        blocked = None
        side = (angle - 90) % 360
        if side in views and owners is None:
            blocked = crossing(depth, views[side][0] > -1e4, image)
            if blocked is not None:
                blocked, arm = blocked
                if hidden is not None:
                    hidden |= (
                        (facing > 0.2)
                        & (blocked[y, x] | arm[y, x])
                        & ((d < depth[y, x] - 4) | ~arm[y, x])
                    )
                visible &= ~blocked[y, x]
        select = visible & (facing > weight)
        weight[select] = facing[select]
        colour[select] = image[y[select], x[select]]
        grey = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
        dark = cv.dilate(grey, np.ones((9, 9), np.uint8)) - grey
        ink[select] = dark[y[select], x[select]]
        guarded = breaks(depth)
        ink[select & guarded[y, x]] = -1
        if tones is not None:
            # Average only broad light, away from silhouettes and depth jumps.
            if blocked is not None:
                guarded |= blocked
            valid = (~guarded).astype("f")
            blur = cv.GaussianBlur(grey * valid, (0, 0), 5)
            blur /= np.maximum(cv.GaussianBlur(valid, (0, 0), 5), 1e-5)
            idx = np.flatnonzero(visible & ~guarded[y, x] & (facing > 0.25))
            tones.append(
                (
                    idx,
                    select[idx],
                    facing[idx],
                    blur[y[idx], x[idx]],
                    image[y[idx], x[idx]],
                )
            )
    return weight, colour, ink


def smooth(points, normals, base, labels, weight, palette):
    # Smooth on the surface across UV islands. Give nearby samples of the
    # same model material priority over a differently coloured neighbour.
    space = np.c_[points, normals * 9, base * 0.055]
    tree = cKDTree(space)
    k = min(17, len(space))
    winner = np.empty_like(labels)
    for start in range(0, len(space), 32000):
        batch = slice(start, start + 32000)
        ids = tree.query(space[batch], k=list(range(1, k + 1)), eps=0.2)[1]
        tally = np.zeros((len(ids), len(palette)), "f")
        np.add.at(
            tally,
            (np.arange(len(ids))[:, None], labels[ids]),
            np.maximum(weight[ids], 0.15),
        )
        winner[batch] = tally.argmax(1)
    return winner


def flat_labels(points, normals, base, labels, weight, palette, source):
    seen = weight > 0
    # A thin stripe often slides sideways between two drawings. Use
    # its local patch of constant model colour to carry the vote.
    # Sample sparse neighbourhoods by source swatch. Interpolate
    # their votes so a patch has no axis-aligned boundaries.
    for group in np.unique(source):
        ids = np.flatnonzero(source == group)
        observed = ids[seen[ids]]
        if len(observed) < 2:
            continue
        tree = cKDTree(points[observed])
        assignment = np.empty(len(ids), int)
        for start in range(0, len(ids), 16000):
            j = ids[start : start + 16000]
            dist, neighbours = tree.query(points[j], k=min(64, len(observed)), eps=0.3)
            rows = observed[neighbours]
            tally = np.zeros((len(j), len(palette)), "f")
            np.add.at(
                tally,
                (np.arange(len(j))[:, None], labels[rows]),
                weight[rows] ** 4 * (dist <= dist[:, :1] + 24),
            )
            assignment[start : start + len(j)] = tally.argmax(1)
        labels[ids] = assignment
    return smooth(points, normals, base, labels, weight, palette)


def shaded_labels(
    drawn,
    points,
    normals,
    base,
    labels,
    weight,
    palette,
    source,
    votes,
    lookup,
    protected,
):
    seen = weight > 0
    # Carry the nearest interior swatch of this material to the edge,
    # never the shadow or line belonging to a foreground surface.
    # Sum neighbouring shades before judging how consistent the
    # observed material is. One fabric may occupy several swatches.
    light = palette.mean(1)
    dominant = votes[lookup].argmax(1)
    middle = light[dominant]
    support = (votes[lookup] * (np.abs(light[None, :] - middle[:, None]) < 46)).sum(1)
    reliable = support / np.maximum(votes[lookup].sum(1), 1e-6) > 0.67
    # Fine raised details may have real drawn ink. Keep shades that
    # recur within this surface colour, even when darker than its median.
    frequencies = votes[lookup] / np.maximum(votes[lookup].sum(1)[:, None], 1e-6)
    supported = frequencies @ (np.abs(light[:, None] - light[None, :]) < 28)
    foreign = reliable[source] & (supported[source, labels] < 0.045)
    shadow = foreign & (np.linalg.norm(drawn - palette[dominant[source]], axis=1) > 64)
    protected |= seen & shadow
    for group in np.unique(source[protected]):
        edge = np.flatnonzero(protected & (source == group))
        inside = np.flatnonzero(seen & ~protected & (source == group))
        if len(inside):
            tree = cKDTree(points[inside])
            for start in range(0, len(edge), 16000):
                batch = edge[start : start + 16000]
                _, near = tree.query(
                    points[batch], k=list(range(1, min(len(inside), 24) + 1))
                )
                neighbours = inside[near]
                tally = np.zeros((len(batch), len(palette)), "f")
                np.add.at(
                    tally,
                    (np.arange(len(batch))[:, None], labels[neighbours]),
                    weight[neighbours],
                )
                labels[batch] = tally.argmax(1)
    winner = smooth(points, normals, base, labels, weight, palette)
    # Do not reintroduce an outlying dark neighbour in the final vote.
    stray = (
        reliable[source]
        & (supported[source, winner] < 0.045)
        & (light[winner] < middle[source] - 57)
    )
    winner[stray] = dominant[source[stray]]
    protected |= stray
    return winner


def shade(points, normals, base, result, drawn, weight, protected, tones):
    """Keep fine marks from one view, sharing only low-frequency light."""
    mix = np.clip((weight - 0.25) / 0.25, 0, 1)
    # The local material vote may choose a neighbouring shade. A large colour
    # jump is more likely a different garment sliding across this surface.
    distance = np.linalg.norm(drawn - result, axis=1)
    mix *= np.clip((80 - distance) / 32, 0, 1)
    mix[protected] = 0

    broad = np.zeros_like(weight)
    total = np.zeros_like(weight)
    primary = np.zeros_like(weight)
    for idx, best, facing, low, rgb in tones:
        same = np.clip((80 - np.linalg.norm(rgb - result[idx], axis=1)) / 32, 0, 1)
        w = np.maximum(facing - 0.25, 0) ** 2 * same
        total[idx] += w
        broad[idx] += low * w
        primary[idx[best]] = low[best]
    delta = broad / np.maximum(total, 1e-6) - primary
    delta[np.abs(delta) < 1e-4] = 0
    target = drawn + np.clip(delta, -20, 20)[:, None]
    match(points, tones, target, protected)

    # Interpolate the fallback across texture islands, but not across
    # opposed surfaces or dissimilar materials. Work in bounded batches.
    missing = np.flatnonzero(mix < 1)
    if len(missing):
        space = np.c_[points, normals * 9, base * 0.055]
        tree = cKDTree(space)
        fallback = result.copy()
        for start in range(0, len(missing), 16000):
            batch = missing[start : start + 16000]
            dist, ids = tree.query(
                space[batch], k=list(range(1, min(len(space), 17) + 1)), eps=0.2
            )
            offsets = fallback[ids] - fallback[batch, None]
            w = np.exp(-np.sum(offsets**2, axis=2) / 2400 - dist**2 / 64)
            result[batch] += np.einsum("ij,ijk->ik", w, offsets) / np.maximum(
                w.sum(1)[:, None], 1e-6
            )
    result += mix[:, None] * (target - result)


def transfer(points, normals, base, views, flat, *, garment=False):
    cv.setRNGSeed(190)
    tones = None if flat else []
    hidden = np.zeros(len(points), bool)
    weight, drawn, ink = observations(
        points, normals, views, tones=tones, hidden=hidden
    )
    alpha = None
    if garment and not flat:
        alpha = lining.layers(points, normals, views)
        lining.balance(tones, drawn, alpha)
    seen = weight > 0
    if not seen.any():
        raise ValueError(
            "No visible samples. Check the figure's orientation and outward normals."
        )
    palette = clusters(drawn[seen], 8 if flat else 20)
    labels = cKDTree(palette).query(drawn)[1]
    groups = clusters(base, 36)
    source = cKDTree(groups).query(base)[1]
    votes = np.zeros((len(groups), len(palette)), "f")
    np.add.at(votes, (source, labels), weight**4)
    # For a wholly hidden source colour, inherit from its closest observed group.
    active = np.flatnonzero(votes.sum(1))
    lookup = active[cKDTree(groups[active]).query(groups)[1]]
    labels[~seen] = votes[lookup[source[~seen]]].argmax(1)
    original = labels.copy()
    protected = (ink < 0) & seen
    if flat:
        winner = flat_labels(points, normals, base, labels, weight, palette, source)
    else:
        winner = shaded_labels(
            drawn,
            points,
            normals,
            base,
            labels,
            weight,
            palette,
            source,
            votes,
            lookup,
            protected,
        )
    result = np.zeros_like(points)
    swatches = []
    for i in np.unique(winner):
        patch = winner == i
        ref = drawn[seen & (original == i)]
        mid = np.median(ref, axis=0)
        swatches.append(mid.astype(int).tolist())
        result[patch] = mid
        if not flat:
            lo, hi = np.percentile(ref.mean(1), [10, 90])
            lum = base[patch].mean(1)
            a, b, c = np.percentile(lum, [10, 50, 90])
            tone = np.clip((lum - b) / max(c - a, 8), -0.7, 0.7) * (hi - lo)
            tone[protected[patch]] = 0
            result[patch] += tone[:, None]
            inside = patch & seen & ~protected & (original == i)
            result[inside] += 0.35 * (drawn[inside] - mid)
    if not flat:
        shade(points, normals, base, result, drawn, weight, protected, tones)
    # One camera supplies any one line, even at a corner.
    line = (ink > 40) & (weight > 0.62) & (drawn.mean(1) < result.mean(1) - 30)
    if flat:
        line = (
            (ink > 7)
            & (weight > 0.58)
            & (drawn.mean(1) < result.mean(1) - 6)
            & (np.linalg.norm(drawn - result, axis=1) < 105)
        )
    result[line & ~protected] = drawn[line & ~protected]
    holes = hidden & (weight < 0.45)
    donor = (weight > 0.5) & ~protected & ~line & ~hidden
    if holes.any() and donor.any():
        # Borrow from the outside of the same garment, following horizontal
        # bands around its side across UV seams.
        space = np.c_[
            points, points[:, 1] * (3 if flat else 1.1), normals * 52, base * 0.35
        ]
        ids = np.flatnonzero(donor)
        tree = cKDTree(space[ids])
        for batch in np.array_split(np.flatnonzero(holes), holes.sum() // 8000 + 1):
            _, ii = tree.query(space[batch], k=list(range(1, min(len(ids), 72) + 1)))
            cols = result[ids[ii]]
            if flat:
                result[batch] = np.median(cols, axis=1)
            else:
                loss = np.sum((base[batch, None] - base[ids[ii]]) ** 2, axis=2)
                w = np.exp((loss.min(axis=1, keepdims=True) - loss) / 3000)
                result[batch] = np.einsum("ij,ijk->ik", w, cols) / w.sum(1)[:, None]
    if not flat:
        feather(points, normals, base, result, weight, tones, line)
        if alpha is not None:
            lining.join(tones, result, protected)
            lining.fill(result, alpha, drawn, weight, protected, points, normals)
    return result, dict(
        guarded_fraction=float(protected.mean()),
        observed_fraction=float(seen.mean()),
        palette_rgb=swatches,
    )
