"""Extract cap, lock, band and limb placement measurements from registered layer masks.

The source tree is immutable. All points, including widths, use original sheet
pixels. A lock station is shared by relative height, with null for occlusion.
"""

import argparse
import sys
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.morphology import skeletonize

ANGLES = ("000", "090", "180", "270")
FRONT, LEFT, BACK, RIGHT = ANGLES


def _image(path):
    im = cv.imread(str(path), cv.IMREAD_UNCHANGED) if path.is_file() else None
    if im is None:
        raise ValueError(f"Cannot read {path.name}")
    return im


def _mask(path):
    im = _image(path)
    if im.ndim == 3:
        if im.shape[2] != 4:
            raise ValueError(f"{path.name} needs alpha or a greyscale mask")
        im = im[:, :, 3]
    return im > 127


def _save(path, im):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), im):
        raise ValueError(f"Cannot write {path.name}")


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def _box(m):
    return cv.boundingRect(m.astype(np.uint8))


def _parts(mask, minimum=0.02):
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    ids = sorted(range(1, n), key=lambda i: -stats[i, 4])
    return [
        labels == i for i in ids if stats[i, 4] >= max(8, minimum * stats[ids[0], 4])
    ]


def _main(mask):
    parts = _parts(mask)
    return parts[0] if parts else mask


def _sample(im, m):
    # Largest inscribed square with no surrounding skin or background.
    dist = cv.distanceTransform(np.pad(m, 1).astype(np.uint8), cv.DIST_C, 3)[1:-1, 1:-1]
    _, radius, _, (x, y) = cv.minMaxLoc(dist)
    r = int(min(radius, min(m.shape) // 2))
    if r < 2:
        raise ValueError("No interior for a colour swatch")
    return cv.copyMakeBorder(
        im[y - r + 1 : y + r, x - r + 1 : x + r], 2, 2, 2, 2, cv.BORDER_CONSTANT
    )


def _rgba(im, m):
    return np.dstack((im[:, :, :3], m.astype(np.uint8) * 255))


def _cross_section(mask, axis, level, centre, reach):
    """One contiguous perpendicular chord, avoiding adjacent strands."""
    line = mask[level] if axis else mask[:, level]
    if centre is None:
        return None
    mid = int(centre)
    if not line[mid]:
        return None
    lo = max(0, mid - reach)
    hi = min(len(line), mid + reach + 1)
    gaps = np.flatnonzero(~line[lo:hi]) + lo
    a = max([lo - 1, *gaps[gaps < mid]]) + 1
    b = min([hi, *gaps[gaps > mid]])
    return int((a + b) // 2), int(b - a)


def _stations(mask, n=7):
    """Trace the thickest medial branch in each height bin."""
    x, y, w, h = _box(mask)
    m = mask[y : y + h, x : x + w]
    dist = cv.distanceTransform(np.pad(m, 1).astype(np.uint8), cv.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    spine = skeletonize(m)
    result = []
    for t in np.linspace(0.03, 0.97, n):
        row = round(t * (h - 1))
        if not m[row].any():
            result.append(None)
            continue
        band = spine[max(0, row - h // (2 * n)) : row + 1 + h // (2 * n)].any(axis=0)
        mid = np.argmax(dist[row] * (1 + 0.5 * band))
        u, width = _cross_section(m, True, row, mid, w)
        result.append([x + u, y + row, width])
    if sum(p is not None for p in result) < 2:
        raise ValueError("A hair branch has fewer than two measured stations")
    return result


def _lobe(mask, side, front_width):
    # A bun projects beyond the skull. Require an independent peak of the
    # inscribed radius, so a wide head alone does not create a false tie.
    m = mask if side == LEFT else mask[:, ::-1]
    x, y, w, h = _box(m)
    d = cv.distanceTransform(m.astype(np.uint8), cv.DIST_L2, 5)
    size = max(3, round(0.13 * front_width))
    peaks = (d == cv.dilate(d, np.ones((size, size), np.uint8))) & (
        d > 0.10 * front_width
    )
    v, u = np.nonzero(peaks)
    selected = np.where((u > x + 0.68 * w) & (u > x + 0.85 * front_width))[0]
    if not len(selected):
        return None
    i = selected[np.argmax(u[selected])]
    cx, cy = int(u[i]), int(v[i])
    r = float(d[cy, cx])
    yy, xx = np.indices(m.shape)
    lobe = m & (((xx - cx) / r) ** 2 + ((yy - cy) / (r * 1.25)) ** 2 <= 1.1)
    return lobe if side == LEFT else lobe[:, ::-1]


def _split_strands(mask, image, points):
    """Find a persistent internal valley in a hanging branch."""
    light = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY).astype(float)
    wide = []
    fine = []
    for pt in points:
        if pt is None or pt[2] < 9:
            wide.append(pt)
            fine.append(None)
            continue
        x, y, width = pt
        start = x - width // 2
        stripe = light[y, start : start + width]
        margin = max(2, width // 5)
        # A visible gap also counts when two strands fan apart.
        profile = np.where(mask[y, start : start + width], stripe, 0)
        i = int(np.argmin(profile[margin:-margin])) + margin
        if min(profile[:i].max(), profile[i + 1 :].max()) - profile[i] < 14:
            wide.append(pt)
            fine.append(None)
            continue
        segments = sorted(
            [(i, start + i // 2), (width - i - 1, start + (width + i + 1) // 2)]
        )
        for line, (span, u) in zip((fine, wide), segments):
            line.append([u, y, span])
    # A local highlight can swap the narrower half between stations.
    # Keep the fine branch on one side instead of zigzagging across hair.
    offsets = [a[0] - b[0] for a, b in zip(fine, wide) if a and b]
    if offsets:
        sign = np.sign(np.median(offsets))
        for i, (a, b) in enumerate(zip(fine, wide)):
            if a and b and (a[0] - b[0]) * sign < 0:
                fine[i] = None
                wide[i] = points[i]
    count = sum(v is not None for v in fine)
    if count >= 2:
        return wide, fine, 0.6 * count / len(points)
    return None


def _hair(ms, images, out, assess):
    cap = {a: _main(m) for a, m in ms.items()}
    if any(not m.any() for m in cap.values()):
        raise ValueError("The hair mask is empty in a required view")
    # The front bounds give skull width even if a ponytail extends far down.
    x, y, w, h = _box(cap[FRONT])
    _, _, rw, rh = _box(cap[BACK])
    yy, xx = np.indices(ms[FRONT].shape)
    locks = {}
    side_width = np.median([_box(ms[a])[2] for a in (LEFT, RIGHT)])
    tail = {}
    lobes = {a: _lobe(ms[a], a, w) for a in (LEFT, RIGHT)}
    if rh > w * 1.55 and side_width > w * 1.3:
        # Behind a tie a narrow neck separates the cap and the falling hair.
        # The profile mask may have a real gap at that point.
        for a in (LEFT, RIGHT):
            m = ms[a]
            u, v, mw, mh = _box(m)
            turns = m if a == LEFT else m[:, ::-1]
            start = _box(turns)[0]
            cols = turns[:, start : start + mw].sum(0)
            low, high = int(0.34 * mw), int(0.72 * mw)
            split = start + low + int(np.argmin(cols[low:high]))
            edge = split if a == LEFT else m.shape[1] - split
            after = xx >= edge if a == LEFT else xx < edge
            tail[a] = _main(m & after)
            cap[a] = _main(m & ~after)
        u, v, bw, bh = _box(ms[BACK])
        root = v + round(0.23 * bh)
        # Restrict the rear root to the central strand rather than including
        # the two hanging side locks in the first diameter.
        core = np.clip(0.11 * bw + (yy - root) * 0.24, 0.11 * bw, 0.27 * bw)
        tail[BACK] = _main(ms[BACK] & (yy >= root) & (abs(xx - u - bw / 2) < core))
        cap[BACK] &= yy < v + round(0.64 * w)
        lower = ms[FRONT] & (yy >= y + int(0.52 * w))
        cap[FRONT] &= ~lower
        locks["tail"] = dict(
            views={a: _stations(m) for a, m in tail.items()}, height_view=BACK
        )
        for side, a, half in [
            ("left", LEFT, xx > x + w / 2),
            ("right", RIGHT, xx < x + w / 2),
        ]:
            strip = _main(lower & half)
            if _box(strip)[3] < w * 0.17:
                continue
            # A strand hidden in profile must not be mistaken for the tail.
            # Only add a profile actually traced in the hair pixels.
            side_mask = ms[a] & ~tail[a]
            bottom = _box(cap[a])[1] + int(0.67 * w)
            visible = _main(side_mask & (yy >= bottom))
            if _box(visible)[3] < w * 0.13:
                assess(
                    a, "lock", 0, "No second projection of the hanging lock is visible."
                )
                continue
            # Trace the corresponding outer branch beside the main rear lock.
            opposite = (xx < u + bw / 2) if side == "left" else (xx > u + bw / 2)
            rear = _main(
                ms[BACK]
                & opposite
                & (yy > v + 0.57 * w)
                & (abs(xx - u - bw / 2) > 0.30 * bw)
            )
            views = {FRONT: _stations(strip), a: _stations(visible)}
            if _box(rear)[3] > 0.12 * w:
                views[BACK] = _stations(rear)
            # Use an intensity trough inside wide chords as evidence of a
            # second strand. A single silhouette alone cannot split a lock.
            split = _split_strands(strip, images[FRONT], views[FRONT])
            if split:
                broad, fine, quality = split
                # Where the strands overlap in projection only their joint
                # span is measurable. Allocate it in the observed front ratio.
                ratio = float(
                    np.median(
                        [q[2] / (q[2] + r[2]) for q, r in zip(fine, broad) if q and r]
                    )
                )

                def scaled(path, fraction):
                    return [
                        [p[0], p[1], max(1, round(p[2] * fraction))] if p else None
                        for p in path
                    ]

                drape = {key: scaled(path, 1 - ratio) for key, path in views.items()}
                drape[FRONT] = broad
                locks["drape_" + side] = dict(views=drape)
                views = {key: scaled(path, ratio) for key, path in views.items()}
                views[FRONT] = fine
                assess(
                    FRONT,
                    "split_" + side,
                    quality,
                    "The two branches overlap in profile.",
                )
            else:
                assess(
                    FRONT,
                    "split_" + side,
                    0.45,
                    "Only one distinct side branch could be traced.",
                )
            locks[side] = dict(views=views)
    elif side_width > 1.12 * w and all(
        m is not None and _box(m)[2] > 0.31 * w for m in lobes.values()
    ):
        # A compact bun is an outlying lobe of the profile silhouette.
        for a in (LEFT, RIGHT):
            tail[a] = lobes[a]
            cap[a] = _main(ms[a] & ~tail[a])
        u, v, bw, bh = _box(ms[BACK])
        _, t, _, length = _box(tail[LEFT])
        level = t + length / 2 - _box(ms[LEFT])[1] + v
        radius = min(0.32 * bw, length * 0.51)
        tail[BACK] = ms[BACK] & ((xx - u - bw / 2) ** 2 + (yy - level) ** 2 < radius**2)
        cap[BACK] &= (
            (yy > v + radius * 0.53)
            if level < v + bh / 2
            else (yy < v + bh - radius * 0.6)
        )
        if level < v + bh / 2:
            cap[FRONT] &= yy >= y + int(radius * 0.55)
        locks["bun"] = dict(views={a: _stations(m, 5) for a, m in tail.items()})
        # A cap with detached tips on either side of a low bun may have
        # loose strands missing entirely from the segmentation.
        fragments = _parts(ms[BACK], 0.001)[1:]
        if fragments:
            assess(
                BACK,
                "wisps",
                0.3,
                "Check isolated hair tips beside the bun for missing profile strands.",
            )
        assess(
            BACK,
            "bun",
            min(1, w / (2 * length)),
            "The bun overlaps the skull in the back view.",
        )
    for a, m in cap.items():
        _save(out / f"outline_{a}.png", _rgba(images[a], m))
        _save(out / f"object_{a}.png", _rgba(images[a], ms[a]))
    _save(out / "cap.png", _sample(_rgba(images[LEFT], cap[LEFT]), cap[LEFT]))
    strand = tail.get(BACK, cap[BACK])
    _save(out / "lock.png", _sample(_rgba(images[BACK], strand), strand))
    line = dict(combing="tie", locks=locks)
    if not locks:
        # A centre part is a fallback when no tie was found.
        mid = x + w // 2
        rows = np.flatnonzero(cap[FRONT][:, mid])
        if len(rows) < 2:
            raise ValueError("The cap lacks a visible centre part")
        line.update(
            combing="part", part={FRONT: [[mid, int(rows[-1])], [mid, int(rows[0])]]}
        )
    _json(out / "line.json", line)


def _shoe_box(mask, shape):
    """Match one straight shoe, tolerating a second shoe behind the near sole."""
    # Disjoint feet can be matched independently of the stride.
    parts = _parts(mask, 0.30)
    if len(parts) == 2:
        mask = max(parts, key=lambda part: sum(_box(part)[1::2]))
    x, y, w, h = _box(mask)
    i, j, sw, sh = _box(shape)
    if not sw or not w:
        raise ValueError("The shoe or its straight drawing is empty")
    region = mask[y : y + h, x : x + w].astype(np.float32)
    candidates = []
    for scale in np.linspace(0.58, 1, 18):
        height = round(h * scale)
        width = round(height * sw / sh)
        if not 2 <= width <= w or height < 2:
            continue
        model = cv.resize(
            shape[j : j + sh, i : i + sw].astype(np.float32),
            (width, height),
            interpolation=cv.INTER_AREA,
        )
        hit = cv.matchTemplate(region, model, cv.TM_CCORR)
        # Intersection over the union penalises templates that cover only
        # a toe. The lower footprint normally belongs to the near shoe.
        score = hit / (region.sum() + model.sum() - hit + 1e-6)
        score *= np.linspace(0.55, 1, len(score))[:, None]
        _, best, _, (u, v) = cv.minMaxLoc(score)
        candidates.append((best, [x + u, y + v, width, height]))
    return max(candidates, default=(0, [x, y, w, h]))


def _far_foot(mask, shape, near):
    """Fit the exposed remainder while allowing overlap behind the near shoe."""
    x, y, w, h = near
    i, j, sw, sh = _box(shape)
    template = shape[j : j + sh, i : i + sw].astype(np.float32)
    visible = mask.copy()
    visible[y : y + h, x : x + w] &= cv.resize(template, (w, h)) < 0.5
    if visible.sum() < 0.08 * mask.sum():
        return 0, None
    u, v, b, d = _box(mask)
    # Fit translation by correlation with the residual. Penalise pixels
    # outside both feet, but not those occluded by the first match.
    scene = visible[v : v + d, u : u + b].astype(np.float32) - 1.5 * (
        ~mask[v : v + d, u : u + b]
    )
    candidates = []
    for scale in (0.55, 0.65, 0.75, 0.84, 0.90, 0.96, 1):
        width, height = round(scale * w), round(scale * h)
        if min(width, height) < 2:
            continue
        model = cv.resize(template, (width, height), interpolation=cv.INTER_AREA)
        hits = cv.matchTemplate(scene.astype(np.float32), model, cv.TM_CCORR)
        hits = hits[: max(1, y + h - v - height)]
        if not hits.size:
            continue
        _, best, _, (dx, dy) = cv.minMaxLoc(hits)
        rect = [u + dx, v + dy, width, height]
        if abs(rect[0] - x) + abs(rect[1] - y) < 0.08 * min(w, h):
            continue
        candidates.append((best / max(1, visible.sum()), rect))
    return max(candidates, default=(0, None))


def _limb(ms, row, source, out, assess):
    views = {}
    floor = _box(ms[FRONT])[1] + _box(ms[FRONT])[3] > 0.85 * ms[FRONT].shape[0]
    openings = row.get("openings", ["top"] if floor else ["top", "bottom"])
    if (
        not isinstance(openings, list)
        or not openings
        or set(openings) - {"top", "bottom"}
    ):
        raise ValueError("The opening must be top, bottom, or both")
    for a, m in ms.items():
        parts = _parts(m, 0.13)[:2]
        if not parts:
            raise ValueError(f"The limb is hidden at {a}, so its placement is unknown")
        if a in (LEFT, RIGHT):
            parts = [max(parts, key=lambda p: _box(p)[1] + _box(p)[3])]
        else:
            parts.sort(key=lambda p: _box(p)[0], reverse=a == FRONT)
        rects = [list(_box(p)) for p in parts]
        x, y, w, h = rects[0]
        top, bottom = 0.10, 0.43
        if "bottom" in openings:
            bottom = 0.82
        body = parts[0][y : y + h, x : x + w]
        mid = []
        for j in range(int(top * h), int(bottom * h)):
            xs = np.flatnonzero(body[j])
            if len(xs) > 1:
                mid.append([j, (xs[0] + xs[-1]) / 2])
        if len(mid) < 3:
            raise ValueError(f"The limb axis at {a} is too short to measure")
        tilt = float(np.degrees(np.arctan(np.polyfit(*np.array(mid).T, 1)[0])))
        # Below ankle height a row slope measures the toe box, not leg
        # rotation. Store yaw separately from in-plane shaft tilt.
        if openings == ["top"] and h < 0.13 * m.shape[0]:
            tilt = 0.0
        entry = dict(placed_rects_xywh=rects, turn_back_clockwise_deg=round(tilt, 2))
        path = source / "_straight" / f"{a}.png"
        if path.is_file():
            shape = _mask(path)
            entry["shape_box_xywh"] = list(_box(shape))
            if floor and a in (LEFT, RIGHT):
                score, rect = _shoe_box(m, shape)
                if score > 0.28:
                    entry["near_xywh"] = rect
                    residual, far = _far_foot(m, shape, rect)
                    if far is not None and residual > 0.15:
                        entry["far_xywh"] = far
                        if a == RIGHT:
                            # The left item is behind the right in this view.
                            rect = far
                        score = min(
                            score, float(residual), far[3] / entry["near_xywh"][3]
                        )
                    elif a == RIGHT and row.get("pair", False):
                        score = min(score, 0.55)
                assess(
                    a,
                    "footprint",
                    score,
                    "The straight drawing overlaps too little of the profile or the feet overlap.",
                )
                if "near_xywh" in entry:
                    entry["placed_rects_xywh"] = [rect]
        elif floor and a in (LEFT, RIGHT):
            assess(a, "footprint", 0, "A straight profile is missing.")
        views[a] = entry
    if floor and "near_xywh" in views[LEFT] and "near_xywh" in views[RIGHT]:
        # One straight item has one scale. The exposed far toe is useful
        # for alignment, but its cropped fragment is not the full shoe.
        right = views[RIGHT]
        nx, ny, nw, nh = right["near_xywh"]
        far = right.get("far_xywh")
        left = views[LEFT]
        lx, ly, lw, lh = left["near_xywh"]
        if far and abs(far[0] - nx) > 0.6 * nw:
            # A large stride contradicts a side-by-side front. Retain the
            # observed boxes above but use a shared sagittal plane for fitting.
            centre = round((nx + nw / 2 + far[0] + far[2] / 2) / 2)
            right["placed_rects_xywh"] = [[centre - lw // 2, ny + nh - lh, lw, lh]]
            assess(
                RIGHT,
                "stance",
                0,
                "Check the common foot plane because the profile has a large stride.",
            )
        elif far or left.get("far_xywh"):
            # Transfer far toe and sole observations from the opposite
            # profile when they are hidden, preserving full shoe length.
            if far:
                fx, fy, fw, fh = far
                toe = fx + fw
            else:
                fx, fy, fw, fh = left["far_xywh"]
                toe = ms[RIGHT].shape[1] - fx
                fy += ny + nh - ly - lh
            right["placed_rects_xywh"] = [
                [max(0, toe - lw), max(0, fy + fh - lh), lw, lh]
            ]
    placement = dict(
        camera="../../../1-sheet/camera.json",
        axis="upright",
        side="left",
        views=views,
        openings=openings,
        wall_mm=row.get("wall_mm", 3),
    )
    if floor:
        # Approximate toe-out from the apparent footprint. The support
        # function of an elliptical sole varies quadratically with yaw.
        def width(a):
            return views[a]["placed_rects_xywh"][0][2]

        length = np.median([width(LEFT), width(RIGHT)])
        fr = views[FRONT].get("shape_box_xywh")
        side = views[LEFT].get("shape_box_xywh")
        if fr and side and side[2] > fr[2] > 0:
            sole = length * fr[2] / side[2]
            ratio = (width(FRONT) ** 2 - sole**2) / (length**2 - sole**2)
            placement["turn_outwards_deg_approx"] = round(
                float(np.degrees(np.arcsin(np.sqrt(np.clip(ratio, 0, 1))))), 1
            )
    _json(out / "_straight" / "placement.json", placement)


def _trace_band(mask, lower, crossed):
    """Return strips on a medial skeleton, allowing a hanging end or crossing."""
    x, y, w, h = _box(mask)
    if min(w, h) < 3:
        return [], []
    m = mask[y : y + h, x : x + w]
    dist = cv.distanceTransform(np.pad(m, 1).astype(np.uint8), cv.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    v, u = np.nonzero(skeletonize(m) & (dist > 1))
    if len(u) < 3:
        return [], []
    strip = max(2, float(np.median(dist[v, u])) * 2)
    paths = []
    widths = []

    def sample(along, across, keep, vertical):
        if keep.sum() < 3:
            return
        line = []
        for start in range(
            int(along[keep].min()), int(along[keep].max()) + 1, max(3, int(strip / 3))
        ):
            good = keep & (along >= start) & (along < start + max(3, int(strip / 3)))
            if not good.any():
                continue
            a = int(np.median(along[good]))
            b = int(np.median(across[good]))
            i, j = (b, a) if vertical else (a, b)
            if not m[j, i]:
                continue
            line.append([i + x, j + y])
            widths.append(float(2 * dist[j, i]))
        if len(line) > 1:
            paths.append(line)

    if crossed:
        # The two diagonals have opposite slopes. Fit the densest line of
        # each sign, then follow the curved skeleton near that line.
        for sign in (1, -1):
            best = 0
            keep = np.zeros_like(u, dtype=bool)
            for slope in sign * np.linspace(0.3, 1.45, 24):
                offset = u - slope * v
                bins = np.rint(offset / strip).astype(int)
                centre = np.median(
                    offset[bins == np.bincount(bins - bins.min()).argmax() + bins.min()]
                )
                inlier = abs(offset - centre) < 1.25 * strip
                score = inlier.sum()
                if score > best:
                    best, keep = score, inlier
            if best > 4 and np.ptp(v[keep]) > 0.34 * h:
                sample(v, u, keep, True)
    else:
        # Separate overlapping upper/lower strips by row support. Exclude
        # vertical pendant ends from the vote for the waistband.
        support = m.sum(axis=1).astype(float)
        # A wide sash can have a long tail whose width exceeds half of
        # the waistband. The waist is where support is greatest.
        if h > w * 1.6 and support.max() > 0.7 * w:
            band = support > 0.72 * support.max()
            peak = int(np.argmax(support))
            a = b = peak
            while a > 0 and band[a - 1]:
                a -= 1
            while b + 1 < h and band[b + 1]:
                b += 1
            if b - a >= 4:
                mid = (a + b) // 2
                line = []
                for col in range(0, w, max(2, w // 18)):
                    ys = np.flatnonzero(m[a : b + 1, col]) + a
                    if len(ys) > 0:
                        line.append([x + col, y + int(np.median(ys))])
                if len(line) > 1:
                    paths.append(line)
                    widths.append(float(b - a + 1))
                    sample(v, u, v > b + strip * 0.15, True)
                    return paths, widths[:1]

        peaks = []
        while support.max() >= 0.53 * w:
            mid = int(support.argmax())
            a = b = mid
            while a > 0 and support[a - 1] > 0.35 * w:
                a -= 1
            while b + 1 < h and support[b + 1] > 0.35 * w:
                b += 1
            peaks.append((a + b) / 2)
            support[a : b + 1] = 0
        mid = (max(peaks) if lower else min(peaks)) if peaks else float(np.median(v))
        keep = abs(v - mid) < max(6, 0.86 * strip)
        sample(u, v, keep, False)
        if lower and h - mid > strip * 2 and h > w * 0.55:
            sample(v, u, v > mid + strip * 0.65, True)
    return paths, widths


def _fittings(image, mask, paths, strip, source, scale, crossed):
    """Locate visible hardware by local brightness, contrast and low chroma."""
    h, w = image.shape[:2]
    rgb = image[:, :, :3].astype(np.float32)
    light = rgb.mean(axis=2)
    span = np.ptp(rgb, axis=2)
    size = max(3, round(strip * 0.65))
    # Do not score the white ground outside a cut-out as silver.
    inside = mask.astype(np.float32)
    local = cv.GaussianBlur(inside, (0, 0), size)
    base = cv.GaussianBlur(light * inside, (0, 0), size) / np.maximum(local, 0.001)
    metal = (
        np.maximum(light - base, 0) * np.maximum(light - 60, 0) / (span + 16) * inside
    )
    score = cv.GaussianBlur(metal, (0, 0), max(1, size * 0.39))
    at = []
    for path in paths:
        zone = np.zeros((h, w), np.uint8)
        cv.polylines(zone, [np.int32(path)], False, 1, max(2, round(strip * 0.7)))
        target = score * zone * inside
        threshold = max(4.0, float(target.max()) * 0.45)
        for _ in range(3):
            _, peak, _, (x, y) = cv.minMaxLoc(target)
            if peak < threshold:
                break
            if all(np.hypot(x - i, y - j) > 1.6 * strip for i, j in at):
                at.append([x, y])
            cv.circle(target, (x, y), round(1.6 * strip), 0, -1)
    if not crossed and at:
        # A hanging end joins its buckle at the waist, not midway down the
        # free tail. Otherwise use the centroid of the bright buckle rims.
        if len(paths) > 1:
            root = paths[1][0]
            pos = min(paths[0], key=lambda pt: abs(pt[0] - root[0]))
            candidates = [
                p for p in at if np.hypot(p[0] - pos[0], p[1] - pos[1]) < 1.65 * strip
            ]
            at = (
                [min(candidates, key=lambda p: abs(p[1] - root[1]))]
                if candidates
                else [pos]
            )
        else:
            x, y = max(at, key=lambda p: score[p[1], p[0]])
            yy, xx = np.ogrid[:h, :w]
            weight = metal * ((xx - x) ** 2 + (yy - y) ** 2 <= (strip * 1.75) ** 2)
            if weight.sum():
                x = round(float((weight * xx).sum() / weight.sum()))
                y = round(float((weight * yy).sum() / weight.sum()))
            at = [[x, y]]
    if not at:
        return None
    height = round(strip * scale * 1.18, 1)

    def size_mm(a):
        _, _, bw, bh = _box(_mask(source / f"fitting_{a}.png"))
        if bh < 1:
            raise ValueError("The fitting drawing is empty")
        return round(height * bw / bh, 1)

    return dict(
        at=at, width_mm=size_mm(FRONT), height_mm=height, depth_mm=size_mm(LEFT)
    )


def _profile_straps(mask, strip):
    """Trace separate visible arcs, never project an X across an arm."""
    result = []
    for part in _parts(mask, 0.09):
        x, y, w, h = _box(part)
        if max(w, h) < strip:
            continue
        # A fold can connect two runs at one end. Track each contiguous
        # chord independently along the dominant axis.
        vertical = h > w * 1.45
        region = part[y : y + h, x : x + w]
        if not vertical:
            region = region.T
        tracks = []
        for i in range(0, len(region), max(2, round(strip / 4))):
            active = set()
            for lo, hi in np.flatnonzero(np.diff(np.r_[0, region[i], 0])).reshape(
                -1, 2
            ):
                if hi - lo < 0.2 * strip:
                    continue
                centre = int((lo + hi - 1) // 2)
                gap, k = min(
                    (
                        (abs(line[-1][1] - centre), k)
                        for k, line in enumerate(tracks)
                        if k not in active and i - line[-1][0] <= strip
                    ),
                    default=(np.inf, -1),
                )
                if gap > strip:
                    k = len(tracks)
                    tracks.append([])
                active.add(k)
                tracks[k].append((i, centre))
        for line in tracks:
            if len(line) >= 3:
                result.append(
                    [[x + j, y + i] if vertical else [x + i, y + j] for i, j in line]
                )

    # A long horizontal sliver between the two runs often belongs to
    # the armband. Prefer vertical span and separate pieces of evidence.
    def span(path):
        return np.ptp(np.array(path)[:, 1]) + len(path)

    return sorted(result, key=span, reverse=True)[:2]


def _band(ms, images, row, source, out, scale, assess):
    x, y, w, h = _box(ms[FRONT])
    if not w:
        raise ValueError("The band needs a visible front")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The sheet must have a positive camera scale")
    # A high crossing has little horizontal support. A sash with a loose
    # vertical end has a broad horizontal top.
    crossed = h > 0.72 * w and ms[FRONT].sum(axis=1).max() < 0.55 * w
    lower = row.get("lower", False) or (h > 0.72 * w and not crossed)
    paths = {}
    widths = []
    estimates = []
    for a, m in ms.items():
        if crossed and a in (LEFT, RIGHT):
            paths[a] = _profile_straps(m, float(np.median(widths)))
            span = sum(np.linalg.norm(np.subtract(run[0], run[-1])) for run in paths[a])
            assess(a, "straps", span / (2 * h), "The arm hides part of the strap run.")
            continue
        if not crossed and a != FRONT and paths[FRONT]:
            # Occlusion can leave isolated patches on another level. Constrain
            # the search to the height of the strip visible in front.
            level = float(np.median(np.array(paths[FRONT][0])[:, 1]))
            radius = max(20, float(np.median(widths)) * 1.7)
            rows = np.arange(m.shape[0])[:, None]
            if h < 1.6 * w:
                nearby = m & (abs(rows - level) < radius)
                if lower and a != BACK and nearby.any() and _box(m)[3] < h * 0.72:
                    # On the rear a loose belt end can disappear. Keep
                    # the lower strip and discard the neighbouring waistband.
                    nearby &= rows > level - 1.05 * float(np.median(widths))
                if lower and nearby.any():
                    # Preserve a vertical tail connected to the lower strip.
                    if _box(m)[3] > h * 0.72:
                        nearby |= m & (rows > level)
                m = nearby
        paths[a], samples = _trace_band(m, lower, crossed)
        if samples:
            estimates.append(float(np.median(samples)))
        if a == FRONT:
            widths = samples
            if not samples or not paths[a]:
                raise ValueError("No centre line could be traced across the front")
        if not paths[a] and ms[a].any():
            assess(
                a,
                "trace",
                0,
                "The visible mask does not support a line at this height.",
            )
    strip = float(np.median(widths))
    if not crossed and h < 1.6 * w:
        # Measure complete vertical chords across the band. The medial
        # radius collapses near holes, stitching and a second belt.
        spans = []
        for a, lines in paths.items():
            if not lines:
                continue
            level = np.median(np.array(lines[0])[:, 1])
            chords = []
            for col in np.flatnonzero(ms[a].any(0)):
                edges = np.flatnonzero(
                    np.diff(np.r_[False, ms[a][:, col], False])
                ).reshape(-1, 2)
                for lo, hi in edges:
                    if (
                        abs((lo + hi) / 2 - level) < strip
                        and 0.55 * strip < hi - lo < 1.9 * strip
                    ):
                        chords.append(hi - lo)
            if len(chords) > 0.15 * w:
                spans.append(float(np.median(chords)))
        if spans:
            strip = float(np.median(spans))
    # Variation can indicate a fitting, fraying or a second band.

    assess(
        FRONT,
        "width",
        min(estimates) / max(estimates) if len(estimates) > 1 else 0.4,
        "Strip thickness is inconsistent or only visible once.",
    )
    data = dict(
        paths=paths,
        views={a: lines[0] if lines else [] for a, lines in paths.items()},
        strip_width_mm=round(strip * scale, 1),
    )
    if (source / "fitting_000.png").exists() or (source / "fitting_090.png").exists():
        fit = _fittings(
            images[FRONT],
            ms[FRONT],
            paths[FRONT],
            float(np.median(widths)),
            source,
            scale,
            crossed,
        )
        if not fit:
            raise ValueError("The fitting cannot be located in the front")
        if crossed and len(fit["at"]) >= 2:
            # An asymmetrically occluded shoulder fitting can have a matching
            # highlight across the chest. Require support from the drawing.
            pts = fit["at"]
            px, py = min(pts, key=lambda t: t[1])
            target = [2 * x + w - px, py]
            if all(np.linalg.norm(np.subtract(target, q)) > strip for q in pts):
                u, v = target
                r = max(2, int(strip))
                patch = images[FRONT][max(0, v - r) : v + r, max(0, u - r) : u + r, :3]
                if patch.size and np.ptp(patch.mean(2)) > 45:
                    fit["candidates"] = [target]
                assess(
                    FRONT,
                    "fitting",
                    0.25,
                    "Check the unmatched shoulder fitting against the other strap.",
                )
        data["fitting"] = fit
    _json(out / "line.json", data)


def _load(folder, masks, name, a):
    path = masks / a / f"{name}.png"
    seen = masks / name / f"seen_{a}.png"
    if not seen.is_file():
        seen = folder / "1-sheet" / f"view_{a}.png"
    image = _image(seen)
    if path.is_file():
        mask = _mask(path)
    elif seen.name.startswith("seen_"):
        mask = _mask(seen)
    else:
        mask = np.zeros(image.shape[:2], bool)
    if mask.shape != image.shape[:2] or image.ndim != 3:
        raise ValueError(f"The mask and sheet must share a colour camera frame at {a}")
    return mask, image


def _state_pair(folder, masks, previous, name, a):
    def lookup(key):
        if not key:
            return folder / "1-sheet" / f"view_{a}.png"
        options = [
            base / key / f"without_{a}.png" for base in (masks, folder / "2-layers")
        ]
        return next((p for p in options if p.is_file()), None)

    before, after = lookup(previous), lookup(name)
    if not before or not after or not before.is_file():
        return None
    return _image(before)[:, :, :3], _image(after)[:, :, :3]


def _evidence(pair, mask, form, a, assess):
    before, after = pair
    if before.shape != after.shape or before.shape[:2] != mask.shape:
        raise ValueError("The removal states must share the mask frame")
    delta = cv.absdiff(before, after).max(2) > 16
    if not mask.any():
        return mask
    support = (mask & delta).sum() / mask.sum()
    if support < 0.25:
        assess(a, "removal", support, "The removal barely changed the labelled layer.")
        return mask
    # Keep unchanged stitching inside the segmented region. Only grow
    # locally into connected high-change pixels, excluding unrelated edits.
    if form in ("limb", "hair") and support > 0.6:
        # Remove unchanged neighbours, but retain enclosed highlights
        # and small strokes that have the same colour on the next layer.
        changed = cv.dilate(delta.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if form == "hair":
            mask = mask & changed
        else:
            for component in _parts(mask):
                if not changed[component].any():
                    mask = mask & ~component
    if form == "band" and a in (LEFT, RIGHT) and _box(mask)[3] > 0.5 * _box(mask)[2]:
        # Discard unrelated unchanged islands without punching holes
        # through an arc where the two cloth colours happen to match.
        for component in _parts(mask):
            if delta[component].mean() < 0.15:
                mask = mask & ~component
    elif form == "band" and a in (LEFT, RIGHT):
        near = cv.dilate(mask.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        mask = mask | (near & delta)
    return mask


def fill(folder, layers, masks, out):
    """Measure ordered layers in a separate, fresh run directory.

    Read ANGLE/ID.png masks and optional ID/{seen,without}_ANGLE.png
    from masks. Adjacent without images supply before/after evidence.
    Return hard failures. _review.json lists local checks on [0,1],
    with scores below 0.65 requesting inspection. They measure support
    for a hypothesis, not a calibrated probability of correctness.
    """
    folder, masks, out = map(Path, (folder, masks, out))
    if out.resolve().is_relative_to(folder.resolve()) or out.resolve().is_relative_to(
        masks.resolve()
    ):
        raise ValueError("Write the results outside the source folders")
    faults = []
    scores = []
    previous = None

    def assess(angle, feature, score, reason):
        score = round(float(np.clip(score, 0, 1)), 3)
        scores.append(
            dict(
                id=name,
                view=angle,
                feature=feature,
                score=score,
                review=score < 0.65,
                reason=reason if score < 0.65 else "",
            )
        )

    for row in layers:
        prior = previous
        row = {**row, **row.get("row", {})}
        previous = row.get("id")
        name = row.get("id")
        form = row.get("form")
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name in (".", "..")
        ):
            raise ValueError("Expected a layer name")
        if form not in ("hair", "limb", "band"):
            continue
        source = folder / "2-layers" / name
        dest = out / name
        try:
            ms, images = {}, {}
            isolated_hair = form == "hair" and (source / "_work/isolation.json").is_file()
            for a in ANGLES:
                if isolated_hair:
                    artwork = source / f"object_{a}.png"
                    ms[a] = _mask(artwork)
                    images[a] = cv.imread(str(artwork))
                    continue
                ms[a], images[a] = _load(folder, masks, name, a)
                pair = _state_pair(folder, masks, prior, name, a)
                if pair is not None:
                    ms[a] = _evidence(pair, ms[a], form, a, assess)
                    images[a] = pair[0]
                elif (
                    form == "band" and prior and (masks / a / f"{prior}.png").is_file()
                ):
                    # A loose accessory can be labelled as part of a belt
                    # in the dressed image. Remove it only if most of that
                    # smaller item is shared, keeping the belt's main body.
                    other = _mask(masks / a / f"{prior}.png")
                    if (
                        other.shape == ms[a].shape
                        and 0 < other.sum() < 0.65 * ms[a].sum()
                        and ms[a][other].mean() > 0.75
                    ):
                        cut = (
                            cv.dilate(other.astype(np.uint8), np.ones((5, 5), np.uint8))
                            > 0
                        )
                        ms[a] = _main(ms[a] & ~cut)
            if len({m.shape for m in ms.values()}) != 1:
                raise ValueError("All sheet views must have the same dimensions")
            if form == "hair":
                _hair(ms, images, dest, assess)
            elif form == "limb":
                _limb(ms, row, source, dest, assess)
            else:
                cam = json.loads((folder / "1-sheet" / "camera.json").read_text())
                focal = cam["views"]["0"]["focal_pixels"]
                if focal <= 0:
                    raise ValueError("A positive focal length is required")
                scale = 1000 * cam["distance_m"] / focal
                _band(ms, images, row, source, dest, scale, assess)
        except (ValueError, KeyError, OSError, cv.error) as exc:
            assess(None, "extraction", 0, str(exc))
            faults.append(f"{name} could not be measured because {exc}.")
    # Bundle questions for the same view of a layer into one inspection.
    groups = {}
    for check in scores:
        if check["review"]:
            key = check["id"], check["view"]
            question = groups.setdefault(
                key, dict(id=key[0], view=key[1], score=1, features=[])
            )
            question["score"] = min(question["score"], check["score"])
            question["features"].append(check["feature"])
    _json(
        out / "_review.json",
        dict(
            threshold=0.65,
            checks=scores,
            requests=list(groups.values()),
            count=len(groups),
        ),
    )
    return faults


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["folder", "layers", "masks", "out"]:
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    from owned_paths import empty_folder
    empty_folder(args.out)
    data = json.loads(args.layers.read_text())
    errors = fill(
        args.folder,
        data["layers"] if isinstance(data, dict) else data,
        args.masks,
        args.out,
    )
    report = json.loads((args.out / "_review.json").read_text())
    print(json.dumps(dict(ok=not errors, faults=errors, review_count=report["count"])))
    sys.exit(int(bool(errors)))
