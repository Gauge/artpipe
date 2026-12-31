"""Measure the waist, crossing and hanging ends from registered band labels."""

import cv2 as cv
import numpy as np


from scipy import ndimage as nd


def runs(flags):
    starts, ends = np.where(np.diff(np.r_[0, flags, 0]))[0].reshape(-1, 2).T
    return zip(starts, ends)


def visible_waist(image):
    rgb = image[:, :, :3]
    mask = image[:, :, 3] > 127
    if not mask.any():
        raise ValueError("The waist is hidden in front.")
    # Separate adjacent belts by following the top visible strip.
    line = []
    for x in np.where(mask.any(0))[0]:
        bands = [(y, z) for y, z in runs(mask[:, x]) if z - y >= 5]
        if bands:
            y, z = bands[0]
            line.append((x, (y + z - 1) / 2, z - y))
    if len(line) < 12:
        raise ValueError("Too little leather is exposed to trace the waist.")
    x, y, w = np.asarray(line).T
    width = float(np.median(w))
    valid = (abs(y - np.median(y)) < width) & (abs(w - width) < 0.42 * width)
    if valid.sum() < width * 2:
        raise ValueError("No continuous waist strip could be measured.")
    x, y, w = x[valid].astype(int), y[valid], w[valid]
    width = float(np.median(w))
    # Search for the physical edges within the soft removal mask.
    light = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(float)
    grad = abs(nd.gaussian_filter(light, (0.85, 1.5), order=(1, 0)))
    edges = []
    for sign in (-1, 1):
        rows = (
            np.rint(y[:, None] + sign * w[:, None] * np.linspace(0.32, 0.54, 13))
            .astype(int)
            .clip(0, len(light) - 1)
        )
        edges.append(rows[np.arange(len(x)), grad[rows, x[:, None]].argmax(1)])
    width = float(np.median(edges[1] - edges[0]))
    return x, y, w, width


def swatch(rgb, mask):
    pixels = rgb[mask].astype(float)
    median = np.median(pixels, axis=0)
    spread = np.maximum(10, 1.4826 * np.median(abs(pixels - median), axis=0))
    return median, spread


def rails(rgb, mask, branch=False):
    if not mask.any():
        return []
    centre, spread = swatch(rgb, mask)
    reach = max(5, round(np.ptp(np.where(mask)[1]) * (0.24 if branch else 0.085)))
    zone = cv.dilate(
        mask.astype("uint8"), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    )

    light = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    height, width = light.shape
    raw = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(light)[0]
    if raw is None:
        return []
    lines = raw.reshape(-1, 2, 2).astype(float)
    mid = lines.mean(axis=1)
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    lines = lines[
        (lengths > height * 0.012)
        & (zone[mid[:, 1].astype(int), mid[:, 0].astype(int)] > 0)
    ]
    output = []
    for i, (a, b) in enumerate(lines):
        t = (b - a) / np.linalg.norm(b - a)
        n = t[::-1] * [-1, 1]
        if np.linalg.norm(a - b) < height * 0.024:
            continue
        for j in range(len(lines)):
            if i == j:
                continue
            line = lines[j] - a
            d = line @ n
            size = abs(d.mean())
            if not height * 0.003 < size < height * 0.035:
                continue
            lo, hi = sorted(line @ t)
            if np.ptp(d) > 0.16 * (hi - lo):
                continue
            lo = max(0, lo)
            hi = min(np.linalg.norm(b - a), hi)
            if hi - lo < max(12, size * 0.64):
                continue
            trace = a + d.mean() / 2 * n + np.linspace(lo, hi, 17)[:, None] * t
            patch = (
                trace[:, None] + np.linspace(-0.28, 0.28, 5)[None, :, None] * size * n
            )
            col = cv.remap(
                rgb,
                np.float32(patch[:, :, 0]),
                np.float32(patch[:, :, 1]),
                cv.INTER_LINEAR,
            )
            tone = np.median(col.reshape(-1, 3), axis=0)
            if np.max(abs(tone - centre) / spread) > 3.5:
                continue
            if hi - lo < size and size < 10:
                continue
            output.append(
                (
                    round(hi - lo),
                    *np.round(trace.mean(0)).astype(int),
                    round(size),
                    round(np.degrees(np.arctan2(t[1], t[0])) % 180),
                )
            )
    result = []
    for length, x, y, w, a in sorted(output, reverse=True):
        if any(np.hypot(x - z[1], y - z[2]) < 5 and abs(w - z[3]) < 4 for z in result):
            continue
        result.append(list(map(int, (length, x, y, w, a))))
    return result


def track(rgb, seed, top):
    _, x, y, w, _ = seed
    grey = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(float)
    starts = [[x, y, 255]]
    for step in [-1, 1]:
        a = x
        points = []
        for row in range(
            y + step * 2, top - 1 if step < 0 else min(y + 175, len(rgb) - 2), step * 2
        ):
            strip = grey[row - 1 : row + 2].mean(0)
            options = []
            for u in range(a - 2, a + 3):
                for width in range(max(4, w - 2), w + 4):
                    left = u - width // 2
                    right = left + width
                    if left < 2 or right + 2 >= len(strip):
                        continue
                    score = (
                        abs(strip[left - 1] - strip[left + 1])
                        + abs(strip[right - 1] - strip[right + 1])
                        - 5 * abs(u - a)
                        - 3 * abs(w - width)
                    )
                    options.append((score, u))
            score, a = max(options)
            points.append([a, row, score])
        if step < 0:
            starts = points[::-1] + starts
        else:
            starts.extend(points)
    # Stop at the disappearance of both edges or their dark cast shadow.
    limit = 0.53 * np.median([q[2] for q in starts if abs(q[1] - y) < 16])
    for i, q in enumerate(starts):
        if q[1] > y + 12 and np.median([v[2] for v in starts[i : i + 3]]) < limit:
            starts = starts[:i]
            break
    return [v[:2] for v in starts[:-1:4]] + [starts[-1][:2]]


def crossing(rgb, rows, waist, axis):
    # Fit both rear diagonals through the well separated upper and lower branches.
    lines = []
    for sign in [1, -1]:
        group = [
            r
            for r in rows
            if (r[4] < 90) == (sign > 0)
            and 33 < min(r[4], 180 - r[4]) < 68
            and r[2] < waist
            and r[3] >= 12
        ]
        if len(group) < 3:
            return {}
        pts = np.array(group)
        x, y = pts[:, 1:3].T
        if np.ptp(y) < 70 and not lines:
            return {}
        # Keep the long diagonals across the torso, not a short shoulder
        # branch. If only a flank survives, reflect the opposite shoulder
        # as a weak direction prior and fit the lower visible stations.
        upper = y < np.min(y) + 0.2 * np.ptp(y)
        lower = y > np.max(y) - 0.2 * np.ptp(y)
        top = np.array([np.median(y[upper]), np.median(x[upper])])
        bottom = np.array([np.median(y[lower]), np.median(x[lower])])
        if lines and np.ptp(x) < 0.14 * rgb.shape[1]:
            high = lines[0][2][0]
            top = [high[1], 2 * axis - high[0]]
        fit = np.polyfit([top[0], bottom[0]], [top[1], bottom[1]], 1)
        ok = abs(np.polyval(fit, y) - x) < 20
        if ok.sum() >= 3 and np.ptp(y[ok]) > 85:
            fit = np.polyfit(y[ok], x[ok], 1)
        stations = [
            [round(np.polyval(fit, t)), round(t)]
            for t in np.linspace(top[0], bottom[0], 17)
        ]
        lines.append((fit, np.median(pts[ok, 3] if ok.any() else pts[:, 3]), stations))
    m, b = lines[0][0] - lines[1][0]
    if abs(m) < 0.1:
        return {}
    y = -b / m
    x = np.polyval(lines[0][0], y)
    if not 0 < x < rgb.shape[1] or not 0 < y < waist:
        return {}
    scores = []
    for (slope, offset), width, _ in lines:
        d = np.array([slope, 1]) / np.hypot(1, slope)
        n = d[::-1] * [1, -1]
        cent = [x, y] + np.arange(-12, 13)[:, None] * d
        pix = cent[:, None, :] + n * np.arange(-26, 27)[None, :, None]
        img = cv.remap(
            rgb, np.float32(pix[:, :, 0]), np.float32(pix[:, :, 1]), cv.INTER_LINEAR
        ).astype(float)
        # Both long sides must carry a coherent edge across the other strap.
        contrast = abs(img[:, 3:] - img[:, :-3]).mean(2)
        profile = np.median(contrast, axis=0)
        best = max(
            (min(profile[i], profile[j]), i, j)
            for i in range(10, 33)
            for j in range(i + 1, len(profile))
            if abs(j - i - width) < 4
        )
        scores.append(float(best[0]))
    return dict(
        xy=[round(x), round(y)],
        paths=[path for _, _, path in lines],
        widths=[round(w) for _, w, _ in lines],
        scores=np.round(scores, 1).tolist(),
        top="AB"[int(np.argmax(scores))],
    )


def outer_width(rgb, rail):
    # Start at the paired inside edges, then follow each normal through
    # the dark ink up to its outside boundary. Reject short isolated folds.
    length, x, y, width, angle = rail
    direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    normal = direction[::-1] * [-1, 1]
    pts = [x, y] + np.linspace(-length * 0.44, length * 0.44, max(3, length // 5))[
        :, None
    ] * direction
    sample = pts[:, None, :] + np.arange(-30, 31)[None, :, None] * normal
    strips = cv.remap(
        rgb, np.float32(sample[:, :, 0]), np.float32(sample[:, :, 1]), cv.INTER_LINEAR
    ).astype(float)
    brightness = strips.mean(2)
    widths = []
    for row in brightness:
        edge = []
        for sign in (-1, 1):
            line = row[30::sign]
            left, right = round(0.4 * width), round(0.5 * width) + 5
            k = left + int(np.argmin(line[left:right]))
            # Stop at an ink trough. In a dark surround use the first
            # transition into darkness, not an unrelated trough beyond it.
            level = np.median(line[:left])
            drop = np.where(line[left:right] < 0.58 * level)[0]
            if len(drop):
                k = left + int(drop[0])
            if line[k] > 0.85 * level:
                k = round(width / 2)
            edge.append(k)
        if abs(edge[0] - edge[1]) <= 6:
            widths.append(sum(edge) + 1)
    return widths


def scan(images, belts, chest):
    measured = {a: rails(rgb, belts[a]) for a, rgb in images.items()}
    shoulder = {a: rails(images[a], chest[a]) for a in ("000", "180")}
    m = belts["000"]
    if not m.any():
        raise ValueError("No visible waist label")
    y, x = np.where(m)
    support = m.sum(1)
    substantial = np.where(support > 0.60 * support.max())[0]
    level = np.median(substantial)
    span = max(1, np.ptp(x))
    axis = images["000"].shape[1] / 2
    low = level - 0.24 * span
    high = level + 0.29 * span
    votes = {}
    for a, rows in measured.items():
        strips = [
            r
            for r in rows
            if min(r[4], 180 - r[4]) < 32
            and low < r[2] < high
            and 8 < r[3] < 32
            and r[0] >= 24
        ]
        groups = []
        for r in strips:
            if not any(abs(r[2] - v[2]) < 31 for v in groups):
                groups.append(r)
        votes[a] = sorted(groups, key=lambda z: z[2])
    rear = crossing(images["180"], shoulder["180"], level, axis)
    front_crossing = crossing(images["000"], shoulder["000"], level, axis)
    upper = []
    if not front_crossing:
        for side in (0, 1):
            points = [
                r
                for r in shoulder["000"]
                if 66 < r[4] < 112
                and r[2] < level - 0.42 * span
                and (r[1] > axis) == side
                and r[3] > 9
                and r[0] > 25
            ]
            if points:
                upper.append(points[0])
    primary = votes["000"]
    if not primary:
        col = int(np.median(np.where(m[int(level)])[0]))
        primary = [[int(support.max()), col, int(level), len(substantial), 0]]
        votes["000"] = primary
    waist = []
    for i, (_, x, y, w, angle) in enumerate(primary):
        matches = {
            a: min(q, key=lambda z: abs(z[2] - y))
            for a, q in votes.items()
            if q and min(abs(z[2] - y) for z in q) < 27
        }
        if (
            len(primary) == 1
            and len(votes["180"]) == 1
            and abs(votes["180"][0][2] - y) < 45
        ):
            matches["180"] = votes["180"][0]
        front = [
            r
            for r in measured["000"]
            if abs(r[2] - y) < 14
            and 9 <= r[3] < 32
            and min(r[4], 180 - r[4]) < 25
            and r[0] >= 23
        ]
        # Prefer the broad front face, reject grazing sides and very short grooves.
        near = [r for r in front if abs(r[1] - axis) < 0.34 * span]
        if near:
            w = round(np.median([r[3] for r in near]))
            matches["000"] = min(near, key=lambda r: abs(r[3] - w))
        samples = {
            a: outer_width(images[a], q)
            for a, q in matches.items()
            if 0.72 * w <= q[3] <= 1.33 * w
        }
        vals = [val for part in samples.values() for val in part]
        waist.append(
            dict(
                views=matches,
                width_px=round(np.median(vals)) if vals else w,
                outer_px=samples,
                open_back="180" not in matches,
            )
        )
    # Folds may make a wide sash look like several narrow strips.
    if (
        len(waist) == 1
        and len(substantial) < 0.55 * span
        and np.ptp(substantial) < 1.2 * len(substantial)
        and waist[0]["width_px"] < 0.7 * len(substantial)
    ):
        waist[0]["width_px"] = len(substantial)
        waist[0]["views"]["000"][2:4] = [int(level), len(substantial)]
    vertical = [
        r
        for r in measured["000"]
        if 78 < r[4] < 104
        and abs(r[1] - axis) < 0.40 * span
        and r[2] > primary[0][2] + 20
        and r[0] > 34
        and 5 <= r[3] < 25
    ]
    tail = track(images["000"], vertical[0], primary[0][2]) if vertical else []
    if tail:
        tail = [
            min(waist, key=lambda q: abs(q["views"]["000"][2] - tail[0][1]))["views"][
                "000"
            ][2],
            tail,
        ]
    review = []
    for i, strip in enumerate(waist):
        strip["visible_segments"] = {}
        for view, (length, x, y, _, angle) in strip["views"].items():
            vector = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            strip["visible_segments"][view] = (
                np.round(np.array([x, y]) + np.array([[-1], [1]]) * length * vector / 2)
                .astype(int)
                .tolist()
            )
    for view, data in [("000", front_crossing), ("180", rear)]:
        if data and max(data["scores"]) - min(data["scores"]) < 8:
            review.append(
                f"The crossing in {view} has less than eight levels of edge contrast."
            )
            data["top"] = None
    return dict(
        waist=waist,
        back=rear,
        front=front_crossing,
        shoulders=upper,
        tail=tail,
        open=review,
    )
