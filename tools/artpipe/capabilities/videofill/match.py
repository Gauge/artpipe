"""Join painted parts to a film: match their colour along the border, measure the step that is left, find things that come
from nowhere, and lend a frame what other frames of a moving camera show there.

Films are byte arrays (frames, h, w, 3), `edit` is (frames, h, w) and above 0 where the picture was painted.
"""
import cv2
import numpy as np

EVEN = 10.0            # px: how smooth the even part of the correction is
REACH = 10.0           # px: how far the exact error at the border reaches into the painted part
STEADY = 1.5           # frames: the correction may not change faster, or it flickers
WILD = 20.0            # levels: a larger error is a misplaced edge or another picture, not a colour shift
PIECE = 24             # px of border that are judged together
VISIBLE = 1.5          # levels a step may have on even ground
BESIDE = 9  # px to the lines the border is compared with
NEW = 13.0             # Lab distance: a piece of a painted part that no earlier or later frame explains
FLASH = 25.0           # mean luma levels on both sides of a one-frame change


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def local_flashes(source, result, edit):
    """Measure local frame jumps and one-frame reversals beyond the source's nearby change."""
    _, h, w = edit.shape
    half = min((min(w, h) - 1) // 2, max(2, round(7 * min(w, h) / 480)))
    side = 2 * half + 1
    local, surround = (side, side), (4 * side + 1, 4 * side + 1)
    film = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) for frame in source]
    joined = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) for frame in result]
    jumps, reversals = [], []
    previous, previous_scope = None, None

    def peak(value, frame):
        y, x = np.unravel_index(value.argmax(), value.shape)
        return {"frame": frame, "levels": round(float(value[y, x]), 1),
                "box": [int(x - half), int(y - half), side, side]}

    for i in range(1, len(edit)):
        changed = (edit[i - 1] > 0) | (edit[i] > 0)
        same = ~changed
        if not same.any():
            previous, previous_scope = None, None
            continue
        raw = film[i] - film[i - 1]
        baseline = float(np.median(raw[same]))
        count = cv2.boxFilter(same.astype(np.float32), -1, surround)
        # A subject just outside a mask must not dominate the estimate of scene lighting.
        reference = cv2.boxFilter(np.clip(raw, baseline - 16, baseline + 16) * same, -1, surround)
        expected = np.where(count >= .18, reference / np.maximum(count, .18), baseline)
        delta = cv2.boxFilter(joined[i] - joined[i - 1], -1, local) - expected
        scope = cv2.dilate(changed.astype(np.uint8), np.ones(local, np.uint8)) > 0
        if half:
            scope[:half] = scope[-half:] = False
            scope[:, :half] = scope[:, -half:] = False
        if scope.any():
            jumps.append(peak(np.where(scope, np.abs(delta), -1), i))
        if previous is not None and (previous_scope | scope).any():
            reversal = (previous * delta < 0) & (previous_scope | scope)
            strength = np.minimum(np.abs(previous), np.abs(delta))
            if reversal.any():
                reversals.append(peak(np.where(reversal, strength, -1), i - 1))
        previous, previous_scope = delta, scope
    return {"patch_px": side, "max_jump": max(jumps, key=lambda row: row["levels"], default=None),
            "max_flash": max(reversals, key=lambda row: row["levels"], default=None),
            "frames": reversals}


def _over_time(n, sigma):
    t = np.arange(n)
    k = np.exp(-.5 * ((t[:, None] - t[None]) / sigma) ** 2)
    return k / k.sum(1, keepdims=True)


def _mix(rows, share):
    return sum(row.astype(np.float32) * float(k) for row, k in zip(rows, share) if k > .003)


def _spread(value, weight):
    """Pull-push: keep what is known, fill the rest from ever coarser averages of it."""
    h, w = weight.shape
    if min(h, w) <= 2:
        mean = (value * weight[..., None]).sum((0, 1)) / max(float(weight.sum()), 1e-6)
        return np.where(weight[..., None] > 0, value, mean).astype(np.float32)
    size = (w + 1) // 2, (h + 1) // 2
    less = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
    mean = cv2.resize(value * weight[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(less, 1e-6)[..., None]
    low = _spread(mean.astype(np.float32), np.minimum(1, less * 4).astype(np.float32))
    up = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    return (value * weight[..., None] + up * (1 - weight[..., None])).astype(np.float32)


def _nearest(values, hole):
    """For every pixel the value at the nearest one outside the hole."""
    _, labels = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(~hole)
    at = np.zeros((labels.max() + 1, 2), np.int32)
    at[labels[ys, xs]] = np.stack([ys, xs], 1)
    at = at[labels]
    return values[at[..., 0], at[..., 1]]


def matched(film, drawn, edit):
    """Yield `drawn` in the colours of the film, frame by frame. The model drew the known film too, and its error there continues
    smoothly into the painted part: exact at the border, even further in, steady over time."""
    n, h, w = edit.shape
    small = max(1, w // 4), max(1, h // 4)
    even, even_w, fine, fine_w, sure = [], [], [], [], []
    for a, b, inside in zip(film, drawn, edit > 0):
        full, known = a.astype(np.float32) - b, (~inside).astype(np.float32)
        error = np.clip(full, -WILD, WILD)
        w_even = known / (1 + (np.abs(full).max(-1) / WILD) ** 4)      # a misplaced edge says nothing about the colour
        sure.append(float(w_even.sum() / max(known.sum(), 1)))         # nor does a model that did not draw this film
        even.append(cv2.resize(_blur(error * w_even[..., None], EVEN), small, interpolation=cv2.INTER_AREA))
        even_w.append(cv2.resize(_blur(w_even, EVEN), small, interpolation=cv2.INTER_AREA))
        fine.append(_blur(error * known[..., None], 1.5).astype(np.float16))
        fine_w.append(_blur(known, 1.5).astype(np.float16))
    slow, quick = _over_time(n, STEADY), _over_time(n, STEADY / 2)
    for i, inside in enumerate(edit > 0):
        out = drawn[i].astype(np.float32)
        if inside.any() and not inside.all():
            weight = _mix(even_w, slow[i])
            base = _spread(_mix(even, slow[i]) / np.maximum(weight, 1e-4)[..., None], np.clip(weight * 4, 0, 1))
            base = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
            near = _mix(fine, quick[i]) / np.maximum(_mix(fine_w, quick[i]), 1e-4)[..., None]
            near = _blur(_nearest(near, inside), 2.0)
            depth = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
            out += (base + np.exp(-depth / REACH)[..., None] * (near - base)) * inside[..., None] * sure[i]
        yield np.clip(np.round(out), 0, 255).astype(np.uint8)


def _camera(a, b, known_a, known_b):
    """The move of the whole picture from frame a to b as a 2 x 3 matrix, or None when there is no common one."""
    points = cv2.goodFeaturesToTrack(a, 600, .01, 7, mask=known_a)
    if points is None or len(points) < 20:
        return None
    there, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(b, a, there, None)
    good = (ok.ravel() > 0) & (ok_back.ravel() > 0) & (np.abs(points - back).reshape(-1, 2).max(1) < .7)
    if good.sum() < 20:
        return None
    matrix, same = cv2.estimateAffinePartial2D(points[good], there[good], ransacReprojThreshold=1.5)
    return matrix if matrix is not None and same.mean() > .4 else None


def moving_background(film, edit):
    """Look for camera motion in several short pairs with the edited foreground excluded."""
    n, h, w = edit.shape
    if n < 3:
        return False
    span = min(4, n - 1)
    anchors = np.array([[w / 4, h / 4, 1], [3 * w / 4, 3 * h / 4, 1],
                        [w / 2, h / 2, 1]], dtype=np.float32)
    votes = 0
    for a in sorted({0, (n - 1 - span) // 2, n - 1 - span}):
        b = a + span
        left, right = (cv2.cvtColor(film[i], cv2.COLOR_RGB2GRAY) for i in (a, b))
        solid = [(edit[i] == 0).astype(np.uint8) * 255 for i in (a, b)]
        matrix = _camera(left, right, *solid)
        if matrix is not None and np.linalg.norm(anchors @ matrix.T - anchors[:, :2], axis=1).max() >= 1.5:
            votes += 1
    return votes >= (2 if n > span + 1 else 1)


def lend(film, edit, reach=16, agree=8.0):
    """Fill what a moving camera shows in another frame: (film, edit) with those pixels in place and no longer to be painted.

    A frame lends only where its picture, moved by the camera, agrees with the film next to that place."""
    n, h, w = edit.shape
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in film]
    known = [(e <= 0).astype(np.uint8) for e in edit]
    solid = [cv2.erode(np.pad(k, 1), np.ones((9, 9), np.uint8))[1:-1, 1:-1] for k in known]
    source, film, edit = film, film.copy(), edit.copy()
    for i in range(n):
        for j in sorted(range(n), key=lambda j: abs(i - j))[1:]:
            hole = edit[i] > 0
            if not hole.any():
                break
            matrix = _camera(grey[i], grey[j], solid[i] * 255, solid[j] * 255)
            if matrix is None:
                break       # further frames agree even less
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            there = cv2.warpAffine(solid[j], matrix, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            if (there & hole).sum() < 64:
                continue
            moved = cv2.warpAffine(source[j], matrix, (w, h), flags=flags)
            both = there & (known[i] > 0)
            weight = _blur(both.astype(np.float32), reach / 2)
            off = np.abs(moved.astype(np.float32) - film[i]).max(-1) * both
            off = np.where(weight > .02, _blur(off, reach / 2) / np.maximum(weight, .02), 255)
            near = _nearest(np.where(both, off, 255), ~both) if both.any() else np.full((h, w), 255.0)
            take = there & hole & (near < agree)
            film[i][take] = moved[take]
            edit[i][take] = 0
    return film, edit


def _steps(film, edit, shift=0):
    """(step beyond the natural slope, does it show) for every pixel of the border, or of the line `shift` px further in."""
    n, h, w = edit.shape
    total, slope, count = (np.zeros((h, w), np.float32) for _ in range(3))
    box = (PIECE, PIECE)
    for frame, inside in zip(film.mean(-1).astype(np.float32), edit > 0):
        if not inside.any() or inside.all():
            continue
        into = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
        away = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
        if shift:
            depth = np.where(inside, into - .5, .5 - away) - shift
            into, away = np.maximum(depth + .5, 0), np.maximum(.5 - depth, 0)
            into[depth <= 0], away[depth > 0] = 0, 0
        mean = []
        for d in (into, away):
            for low, high in ((0, 3.2), (3.2, 6.4)):
                band = ((d > low) & (d <= high)).astype(np.float32)
                weight = cv2.blur(band, box)
                mean.append(np.where(weight > 1e-3, cv2.blur(frame * band, box) / np.maximum(weight, 1e-3), np.nan))
        in1, in2, out1, out2 = mean
        a, b = out1 - out2, in2 - in1
        line = (into > 0) & (into <= 1.2) & np.isfinite(in1 + in2 + out1 + out2)
        total[line] += (in1 - out1 - (a + b) / 2)[line]
        slope[line] += (np.abs(a) + np.abs(b))[line] / 2
        count[line] += 1
    still = count >= .8 * n
    step, slope = np.abs(total[still] / count[still]), slope[still] / count[still]
    return step - slope, step > VISIBLE + slope


def border_step(film, edit):
    """The step along borders that stand still, beyond the slope the picture has there anyway.

    Returns {step, share, visible}: the largest step of a piece in levels, the share of the border with a visible one. Grain and
    other texture have steps everywhere, so the border is visible only when it has clearly more than the lines beside it."""
    step, seen = _steps(film, edit)
    if not len(step):
        return {"step": 0.0, "share": 0.0, "visible": False}
    beside = [found.mean() for _, found in (_steps(film, edit, shift) for shift in (-BESIDE, BESIDE)) if len(found)]
    share = float(seen.mean())
    return {"step": round(float(np.percentile(step, 99).clip(0)), 2), "share": round(share, 3),
            "beside": round(float(max(beside, default=0)), 3), "visible": bool(share - max(beside, default=0) > .1)}


def tracked_border(film, edit):
    """Use the seam test in each frame's own coordinates so a moving edge cannot average away."""
    frames = [border_step(film[i:i + 1], edit[i:i + 1]) for i in range(len(film))]
    visible = [i for i, row in enumerate(frames) if row["visible"]]
    return {"frames": frames, "visible_frames": visible, "ok": not visible}


def removal_reference(film, cores, edit):
    """Sample tracked foreground colours distinguishable from nearby untouched background."""
    from scipy.spatial import cKDTree

    reference = []
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    for frame, core, mask in zip(film, cores, edit, strict=True):
        ys, xs = np.nonzero(core >= 128)
        known = (cv2.dilate((mask > 0).astype(np.uint8), band_kernel) > 0) & (mask == 0)
        ny, nx = np.nonzero(known)
        if len(xs) < 32 or len(nx) < 32:
            reference.append(None)
            continue
        take = slice(None, None, max(1, (len(xs) + 2047) // 2048))
        near = slice(None, None, max(1, (len(nx) + 4095) // 4096))
        ys, xs = ys[take], xs[take]
        pixels = np.concatenate((frame[ys, xs], frame[ny[near], nx[near]]))
        lab = cv2.cvtColor(pixels[None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0]
        foreground, background = lab[:len(xs)], lab[len(xs):]
        other = cKDTree(background)
        distinctive = other.query(foreground)[0] >= 18
        if distinctive.sum() < max(32, len(xs) * .25):
            reference.append(None)
            continue
        reference.append((ys[distinctive], xs[distinctive], cKDTree(foreground[distinctive]), other))
    return reference


def retained_foreground(reference, result):
    """Report substantial same-location retention of tracked foreground after a removal."""
    frames, visible = [], []
    for i, (signature, frame) in enumerate(zip(reference, result, strict=True)):
        if signature is None:
            frames.append(None)
            continue
        ys, xs, original, background = signature
        lab = cv2.cvtColor(frame[ys, xs][None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0]
        old = original.query(lab)[0]
        new = background.query(lab)[0]
        share = float(((old <= 11) & (new >= old + 10)).mean())
        frames.append(round(share, 3))
        if share >= .45:
            visible.append(i)
    return {"frames": frames, "visible_frames": visible, "max_share": max((x for x in frames if x is not None), default=0),
            "ok": not visible}


def light(frame):
    return _blur(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32), 3)


def exposure(source, edit):
    """Fit one gain and offset per frame on common pixels that stay beyond the edit."""
    guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    untouched = cv2.dilate(np.any(edit > 0, axis=0).astype(np.uint8), guard) == 0
    points = np.flatnonzero(untouched)
    if len(points) < 128:
        return None
    points = points[::max(1, (len(points) + 4095) // 4096)]
    reference = light(source[0]).ravel()[points]
    lo, hi = np.percentile(reference, [20, 80])
    dark_ref, light_ref = reference <= lo, reference >= hi
    span = np.median(reference[light_ref]) - np.median(reference[dark_ref])
    gains = []
    for frame in source:
        same = light(frame).ravel()[points]
        gain = (np.median(same[light_ref]) - np.median(same[dark_ref])) / span if span >= 12 else 1
        offset = np.median(same - gain * reference)
        if not .5 <= gain <= 2 or np.median(np.abs(same - gain * reference - offset)) > 8:
            return None
        gains.append((gain, offset))
    return gains


def retained_shadow(source, joined, edit, shadows):
    """Locate tracked shade that stays dimmer than the floor seen in other frames of a fixed shot."""
    frames = [None] * len(edit)
    empty = {"frames": frames, "visible_frames": []}
    if len(edit) < 3 or not any(mask.any() for mask in shadows):
        return empty
    gains = exposure(source, edit)
    if gains is None:
        return empty
    # Keep samples clear of both the edit border and the blur used to average fine grain.
    guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    count = np.zeros(edit.shape[1:], np.uint8)
    total = np.zeros(edit.shape[1:], np.float32)
    squares = np.zeros_like(total)
    for frame, mask, (gain, offset) in zip(source, edit, gains, strict=True):
        clear = cv2.dilate((mask > 0).astype(np.uint8), guard) == 0
        values = (light(frame) - offset) / gain
        count += clear
        total += values * clear
        squares += values ** 2 * clear
    samples = np.maximum(count, 1)
    floor = total / samples
    reliable = (count >= 3) & (squares / samples - floor ** 2 <= 12 ** 2)
    darker = np.maximum(16, .16 * floor)
    for i, (original, result, mask, shadow, (gain, offset)) in enumerate(zip(source, joined, edit, shadows, gains, strict=True)):
        scope = reliable & (mask > 0) & shadow
        if not scope.any():
            continue
        deficit = floor - (light(result) - offset) / gain
        dim = scope & (floor - (light(original) - offset) / gain >= darker) & (deficit >= darker)
        dim = cv2.morphologyEx(dim.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        if dim.sum() >= max(64, .15 * shadow.sum()):
            frames[i] = {"at": list(cv2.boundingRect(dim.astype(np.uint8))), "pixels": int(dim.sum()),
                         "levels": round(float(np.median(deficit[dim])), 1)}
    steady = [i for first, end in _runs(np.array([row is not None for row in frames]))
              if end - first >= 3 for i in range(first, end)]
    return {"frames": frames, "visible_frames": steady}


def _runs(flags):
    edges = np.flatnonzero(np.diff(np.pad(flags.astype(np.int8), 1)))
    return edges.reshape(-1, 2)


def _edge_strip(gray, x, y, cosine, sine):
    normal = np.arange(-7, 8, dtype=np.float32)[:, None]
    return cv2.remap(gray, x.astype(np.float32)[None] + cosine * normal,
                     y.astype(np.float32)[None] + sine * normal, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _profile(gray, x, y, cosine, sine):
    strip = _edge_strip(gray, x, y, cosine, sine)
    rim = (strip[:3].mean(0) + strip[-3:].mean(0)) / 2
    center = strip[4:11]
    return np.stack([rim - center.min(0), center.max(0) - rim])


def _shifted_edge(source, result, x, y, c, s, sides, start, stop, limit):
    """Judge a strong step only when both sides show the same edge and polarity."""
    rims = [np.median(np.diff(_edge_strip(source, x[side], y[side], c, s), axis=0), axis=1) for side in sides]
    left, right = (int(np.abs(rim).argmax()) for rim in rims)
    a, b = rims[0][left], rims[1][right]
    if abs(left - right) > limit or a * b <= 0 or min(abs(a), abs(b)) < 8:
        return np.zeros(stop - start, bool)
    painted = np.diff(_edge_strip(result, x[start:stop], y[start:stop], c, s), axis=0) * np.sign(a)
    expected = np.linspace(left, right, stop - start)
    return ((np.abs(painted.argmax(axis=0) - expected) > limit) |
            (painted.max(axis=0) < .4 * min(abs(a), abs(b))))


def line_breaks(source, joined, edit, *, max_shift=None):
    """Find gaps in straight edges with visible, aligned continuations on both sides of an edit."""
    frames, hits = [], []
    for i, (before, after, mask) in enumerate(zip(source, joined, edit, strict=True)):
        inside = mask > 0
        h, w = inside.shape
        gap = None
        if inside.any() and not inside.all():
            before_gray, after_gray = (cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in (before, after))
            old = cv2.Canny(before_gray, 12, 32, L2gradient=True)
            old[cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
            lines = cv2.HoughLines(old, 1, np.pi / 360, max(24, min(w, h) // 16))
            if lines is not None:
                old = cv2.dilate(old, np.ones((3, 3), np.uint8)) > 0
                before_gray, after_gray = (image.astype(np.float32) for image in (before_gray, after_gray))
                for rho, theta in lines.reshape(-1, 2)[:48]:
                    c, s = np.cos(theta), np.sin(theta)
                    if abs(s) >= abs(c):
                        x = np.arange(w)
                        y = np.rint((rho - x * c) / s).astype(int)
                    else:
                        y = np.arange(h)
                        x = np.rint((rho - y * s) / c).astype(int)
                    in_frame = (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
                    x, y = x[in_frame], y[in_frame]
                    source_edge = old[y, x]
                    for start, stop in _runs(inside[y, x]):
                        if start < 16 or len(x) - stop < 16 or stop - start < 12:
                            continue
                        sides = slice(start - 16, start - 5), slice(stop + 5, stop + 16)
                        if min(source_edge[side].mean() for side in sides) < .65:
                            continue
                        profiles = [_profile(before_gray, x[side], y[side], c, s) for side in sides]
                        strength = np.min([np.median(profile, axis=1) for profile in profiles], axis=0)
                        polarity = int(strength.argmax())
                        if strength[polarity] < 8:
                            continue
                        result = _profile(after_gray, x[start:stop], y[start:stop], c, s)[polarity]
                        broken = result < .4 * strength[polarity]
                        if max_shift is not None:
                            broken |= _shifted_edge(before_gray, after_gray, x, y, c, s, sides, start, stop, max_shift)
                        for left, right in _runs(broken):
                            if right - left >= max(8, .08 * (stop - start)) and (gap is None or right - left > gap["pixels"]):
                                gap = {"pixels": int(right - left), "at": [int(x[start + left]), int(y[start + left])]}
        frames.append(gap)
        if gap:
            hits.append(i)
    minimum = max(24, min(edit.shape[1:]) // 4)
    long = [i for i in hits if frames[i]["pixels"] >= minimum]
    return {"frames": frames, "visible_frames": hits, "ok": not hits,
            "long_gap_frames": long, "persistent": len(long) * 2 >= len(frames)}


def _surround(inside):
    ring = cv2.dilate(inside.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    return ring & ~inside


def dark_patch(film, drawn, edit):
    """Find coherent near-black holes on a light surface, even if one travels steadily with a mask."""
    hits = []
    for i, (frame, proposal, alpha) in enumerate(zip(film, drawn, edit, strict=True)):
        inside = alpha > 0
        context = frame[_surround(inside)]
        if len(context) < 32 or np.percentile(context.max(-1), 10) < 80:
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats((inside & (proposal.max(-1) < 32)).astype(np.uint8))
        area = int(stats[1:count, cv2.CC_STAT_AREA].max(initial=0))
        if area >= max(64, .02 * inside.sum()):
            hits.append({"frame": i, "pixels": area, "share": round(area / int(inside.sum()), 3)})
    return {"found": bool(hits), "frames": hits, "max_share": max((row["share"] for row in hits), default=0.0)}


def smooth_background(film, edit):
    """A conservative backup for removal on a plain surface. Keep a single method across the shot."""
    from layer_fill import fill_pixels

    work = []
    for frame, alpha in zip(film, edit, strict=True):
        inside = alpha > 0
        if not inside.any():
            work.append(frame)
            continue
        pixels = frame[_surround(inside)]
        if len(pixels) < 32:
            return None
        low, high = np.percentile(pixels, (10, 90), axis=0)
        if (high - low).max() > 35:
            return None
        work.append(fill_pixels(frame, ~inside, inside, method="smooth")[0])
    return np.stack(work)


def newcomers(film, edit, gap=2):
    """The place in the painted part that the frames before and after explain worst: something appears, melts or smears.

    Every frame is compared with the one `gap` later and back, each moved onto the other by optical flow."""
    n, h, w = edit.shape
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in film]
    # A two-frame gap leaves the middle of three frames unchecked, and skips a pair altogether.
    gap = min(gap, max(1, n // 2))
    # DIS builds a patch pyramid and can crash on tiny frames. Extend only the flow inputs.
    if min(h, w) < 64:
        grey = [cv2.copyMakeBorder(f, 0, max(0, 64 - h), 0, max(0, 64 - w), cv2.BORDER_REPLICATE) for f in grey]
    lab = [_blur(cv2.cvtColor((f / 255).astype(np.float32), cv2.COLOR_RGB2LAB), 2) for f in film]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ys, xs = np.mgrid[:h, :w].astype(np.float32)
    worst = {"distance": 0.0}
    for i in range(n - gap):
        for a, b in ((i, i + gap), (i + gap, i)):
            move = flow.calc(grey[a], grey[b], None)[:h, :w]
            x, y = xs + move[..., 0], ys + move[..., 1]
            seen = (x > 2) & (x < w - 3) & (y > 2) & (y < h - 3) & (edit[a] > 0)
            off = np.linalg.norm(cv2.remap(lab[b], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - lab[a], axis=-1)
            off = cv2.blur((off * seen).astype(np.float32), (21, 21))
            if off.max() > worst["distance"]:
                at = np.unravel_index(off.argmax(), off.shape)
                worst = {"distance": round(float(off.max()), 1), "frame": a, "at": [int(at[1]), int(at[0])]}
    return {**worst, "found": worst["distance"] > NEW}
