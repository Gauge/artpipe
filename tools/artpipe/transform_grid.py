"""Pixel-grid snap for the transform block: detect a pixel-art grid, sample one colour per cell with
binary alpha (optional defringe), and exact integer nearest upscale. Moved verbatim from pixelize."""

import math

DEFAULT_AUTO_SIZE = 64
DOUBTFUL = .65          # a grid read with less than this score is said to be faint: wrong ones on plaids reach .61, true even ones begin at .72


def _is_int(value):
    return type(value) is int


def _axis_step_score(profile, lo, hi, step):
    """Best (score, offset) of one given step on one edge profile, scored as _detect_axis_period does."""
    import numpy as np

    sig = np.asarray(profile[lo:hi], dtype=np.float64)
    length = len(sig)
    centered = sig - sig.mean()
    norm = float(np.linalg.norm(centered))
    if length < 12 or norm < 1e-9 or step < 2 or step > length // 2:
        return -1.0, 0
    pad = (step - length % step) % step
    z_mat = np.pad(centered, (0, pad)).reshape(-1, step)
    s_mat = np.pad(sig, (0, pad)).reshape(-1, step)
    counts = np.full(step, z_mat.shape[0], dtype=np.float64)
    if pad:
        counts[step - pad:] -= 1.0
    denom = norm * np.sqrt(counts * (length - counts) / length)
    scores = np.where(denom > 1e-12, z_mat.sum(axis=0) / np.maximum(denom, 1e-12), -1.0)
    scores[(s_mat > sig.mean() + 0.5 * sig.std()).sum(axis=0) < 4] = -1.0
    phase = int(np.argmax(scores))
    return float(scores[phase]), (lo + phase + 1) % step


def _detect_axis_period(profile, lo, hi, min_score=0.45):
    """Detect periodic pixel-grid step and phase offset along one 1D edge profile."""
    import numpy as np

    sig = np.asarray(profile[lo:hi], dtype=np.float64)
    length = len(sig)
    if length < 12:
        return None
    mean = float(sig.mean())
    centered = sig - mean
    norm = float(np.linalg.norm(centered))
    if norm < 1e-9:
        return None

    std = float(sig.std())
    spike_cutoff = mean + 0.5 * std
    max_step = min(64, length // 6)
    if max_step < 2:
        return None

    best_score = -1.0
    best_step = None
    best_offset = 0

    for step in range(2, max_step + 1):
        rem = length % step
        pad = (step - rem) % step
        z_pad = np.pad(centered, (0, pad), mode="constant")
        s_pad = np.pad(sig, (0, pad), mode="constant")
        rows = len(z_pad) // step
        z_mat = z_pad.reshape(rows, step)
        s_mat = s_pad.reshape(rows, step)

        counts = np.full(step, rows, dtype=np.float64)
        if pad:
            counts[step - pad :] -= 1.0

        denom = norm * np.sqrt(counts * (length - counts) / length)
        valid = denom > 1e-12
        scores = np.full(step, -1.0, dtype=np.float64)
        scores[valid] = z_mat.sum(axis=0)[valid] / denom[valid]

        # Require at least 4 distinct positive boundary spikes so simple shapes never fake a grid.
        hits = (s_mat > spike_cutoff).sum(axis=0)
        scores[hits < 4] = -1.0

        phase = int(np.argmax(scores))
        score = float(scores[phase])
        if score > best_score + 1e-12:
            best_score = score
            best_step = step
            best_offset = (lo + phase + 1) % step

    if best_step is None or best_score < min_score:
        return None
    return best_step, best_offset, best_score


def _fourier(profile, lo, hi, freqs):
    """Normalised Fourier magnitude and phase of the edge profile at the given frequencies."""
    import numpy as np

    s = np.asarray(profile[lo:hi], dtype=np.float64)
    x = np.arange(len(s)) + lo + 1.0  # profile index i is the boundary between pixels i and i+1
    total = max(float(s.sum()), 1e-12)
    freqs = np.atleast_1d(np.asarray(freqs, dtype=np.float64))
    out = np.empty(len(freqs), complex)
    for i in range(0, len(freqs), 256):
        out[i:i + 256] = np.exp(-2j * np.pi * np.outer(freqs[i:i + 256], x)) @ s
    return np.abs(out) / total, np.angle(out)


def _step_score(profile, lo, hi, step):
    """(score, offset) of a grid with this real step."""
    import numpy as np
    sc, ph = _fourier(profile, lo, hi, [1.0 / step])
    return float(sc[0]), float((-ph[0] / (2 * np.pi) * step) % step)


def _fractional_period(profile, lo, hi, min_score=0.45):
    """(step, offset, score) of a grid with any real step from the edge profile's normalised Fourier
    magnitude, or None. Blur and resampling spread each cell boundary but keep the fundamental, and a
    non-integer step (a grid resampled by a non-integer factor) needs no folding. A sharp grid also
    scores at its harmonics (step / k): a larger step within 80% of the best score is taken only when
    the best is one of its harmonics. The step must repeat at least 8 times inside the profile and be at
    least 2.5 px."""
    import numpy as np

    s = np.asarray(profile[lo:hi], dtype=np.float64)
    n = len(s)
    if n < 16 or float(s.sum()) <= 1e-9:
        return None
    pmax = min(64.0, n / 8.0)
    if pmax < 2.0:
        return None
    df = 1.0 / (4 * n) if n <= 1024 else 1.0 / (2 * n)
    fs = np.arange(1.0 / pmax, 0.5 + 1e-12, df)
    sc, _ = _fourier(profile, lo, hi, fs)
    b = int(sc.argmax())
    pick = b
    for i in range(1, len(fs) - 1):
        if fs[i] < fs[pick] and sc[i] >= sc[i - 1] and sc[i] >= sc[i + 1] and sc[i] >= 0.8 * sc[b]:
            k = fs[b] / fs[i]
            if k >= 1.9 and abs(k - round(k)) <= 0.04 * round(k):
                pick = i
    ff = np.linspace(fs[pick] - df, fs[pick] + df, 41)
    v, ph = _fourier(profile, lo, hi, ff)
    k = int(v.argmax())
    step, score = 1.0 / ff[k], float(v[k])
    if score < min_score or step < 2.5:  # below 2.5 px the fundamental nears the sampling limit and aliases
        return None
    offset = float((-ph[k] / (2 * np.pi) * step) % step)
    return round(step, 4), round(offset, 3), round(score, 4)


def _finer_divisor(found, profile, lo, hi):
    """An integer step whose whole divisor folds nearly as well (>= 85%) and has the stronger Fourier
    fundamental is two or three cells read as one (the fold scores of a cell and its double can tie on
    noisy content); a true cell folds at about 70% at half its step."""
    if found is None:
        return None
    step, offset, score = found
    for k in (2, 3):
        d = step / k
        if d < 2 or not float(d).is_integer():
            continue
        fold, off = _axis_step_score(profile, lo, hi, int(d))
        if fold >= 0.85 * score and _step_score(profile, lo, hi, d)[0] > _step_score(profile, lo, hi, step)[0]:
            return int(d), int(off), fold
    return found


def _merge_fractional(legacy, frac):
    """Keep the integer detection when the fractional step agrees with it; use the fractional one when
    the integer pass found nothing or a whole multiple of a strong finer step."""
    if frac is None:
        return legacy
    if legacy is None:
        return frac
    step = legacy[0]
    if abs(frac[0] - step) <= 0.05 * step:
        return legacy
    k = step / frac[0]
    if k >= 1.9 and abs(k - round(k)) <= 0.05 * round(k):
        return frac
    return legacy


PART = 1536             # px: a larger picture is searched for its exact cell in the middle
EXACT = 16              # px: the largest exact cell that `flat_pixel` tries
STRIP = 256             # rows looked at in one go, so that a large picture needs little memory
HARD, FULL = 20, 120    # levels: a smaller step is noise, a larger one counts no more
FOUND = .45             # least score of a grid: true ones reach .46 even when blurred, wrong square steps stay under .38
ONLY = .9               # share of the edges on every second (third, fourth) boundary that makes the others empty


def _steps(rgba, flatten=lambda part: part):
    """Strip by strip: (first boundary between rows, |step| to the pixel on the left, |step| to the pixel above), uint8."""
    import cv2

    apart = lambda a, b: cv2.absdiff(a, b) if a.size else a  # noqa: E731
    for top in range(0, len(rgba), STRIP):
        first = max(0, top - 1)
        part = flatten(rgba[first:top + STRIP])
        yield first + 1, apart(part[top - first:, 1:], part[top - first:, :-1]), apart(part[1:], part[:-1])


def _on_grey(part):
    import numpy as np

    if (part[..., 3] == 255).all():
        return part
    alpha = part[..., 3:].astype(np.uint16)
    return np.dstack([(part[..., :3] * alpha + 128 * (255 - alpha) + 127) // 255, alpha]).astype(np.uint8)


def edge_lines(rgba):
    """For x and for y: (strength, count) of the hard edges at every boundary; entry c lies between pixels c - 1 and c."""
    import numpy as np

    height, width = rgba.shape[:2]
    x_lines, y_lines = np.zeros((2, width + 1)), np.zeros((2, height + 1))
    for row, *both in _steps(rgba, _on_grey):
        for axis, step in enumerate(both):
            step = np.maximum(np.maximum(step[..., 0], step[..., 1]), np.maximum(step[..., 2], step[..., 3]))
            hard = step >= HARD
            facts = np.stack([np.where(hard, np.minimum(step, FULL), 0).sum(axis), hard.sum(axis)])
            if axis:
                y_lines[:, row:row + facts.shape[1]] = facts
            else:
                x_lines[:, 1:width] += facts
    return x_lines, y_lines


def _coarser(lines, step, offset):
    """(factor, class): how many steps are one true cell and which boundary is a real one. At a half or a third of the
    cell only every second or third boundary carries edges."""
    import numpy as np

    strength = lines[0]
    drawn = np.nonzero(strength)[0]
    if not len(drawn):
        return 1, 0
    near = strength + np.r_[0, strength[:-1]] + np.r_[strength[1:], 0]
    held = near[np.clip(np.rint(np.arange(offset % step, len(strength), step)).astype(int), 0, len(strength) - 1)]
    for times in (4, 3, 2):
        kinds = [held[k::times].sum() for k in range(times)]
        real = int(np.argmax(kinds))
        if np.count_nonzero(held[real::times]) >= 8 and kinds[real] >= ONLY * held.sum():
            return times, real
    return 1, 0


def detect_grid(rgba):
    """Detect effective pixel-art grid (w, h, offset_x, offset_y, cell_w, cell_h, detected)."""
    import numpy as np

    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    fg = alpha > 0
    if np.any(fg):
        ys, xs = np.nonzero(fg)
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
        x_min, x_max = int(xs.min()), int(xs.max()) + 1
    else:
        y_min, y_max, x_min, x_max = 0, h, 0, w

    # Mean step of the colours plus step of the alpha at every boundary, inside the subject's box.
    px, py = np.zeros(max(0, w - 1)), np.zeros(max(0, h - 1))
    for row, across, down in _steps(rgba[y_min:y_max]):
        px += across[..., :3].sum((0, 2), dtype=np.int64) / 3 + across[..., 3].sum(0, dtype=np.int64)
    for row, across, down in _steps(rgba[:, x_min:x_max]):
        py[row - 1:row - 1 + len(down)] = down[..., :3].sum((1, 2), dtype=np.int64) / 3 + down[..., 3].sum(1, dtype=np.int64)
    px, py = px / (y_max - y_min), py / (x_max - x_min)

    x_lo, x_hi = max(0, x_min - 1), min(len(px), x_max)
    y_lo, y_hi = max(0, y_min - 1), min(len(py), y_max)

    lx = _finer_divisor(_detect_axis_period(px, x_lo, x_hi), px, x_lo, x_hi)
    ly = _finer_divisor(_detect_axis_period(py, y_lo, y_hi), py, y_lo, y_hi)
    fx, fy = _fractional_period(px, x_lo, x_hi), _fractional_period(py, y_lo, y_hi)
    # A step only the Fourier pass found must be confirmed on both axes (square cells): stripes, ramps
    # and regular layouts repeat along one axis or at different steps, a pixel grid repeats on both.
    square = fx is not None and fy is not None and abs(fx[0] - fy[0]) <= 0.05 * min(fx[0], fy[0])
    dx = _merge_fractional(lx, fx if square else None)
    dy = _merge_fractional(ly, fy if square else None)
    if dx is not None and dy is not None and abs(dx[0] - dy[0]) > 0.05 * min(dx[0], dy[0]):
        k = max(dx[0], dy[0]) / min(dx[0], dy[0])
        if not float(dx[0]).is_integer() or not float(dy[0]).is_integer() or abs(k - round(k)) > 1e-9:
            # Steps disagree and are not whole multiples (that case follows below): cells are square
            # when the stronger axis's step also scores on the other axis.
            strong, weak, prof = (dx, "y", (py, y_lo, y_hi)) if dx[2] >= dy[2] else (dy, "x", (px, x_lo, x_hi))
            score, off = _step_score(*prof, strong[0])
            if score >= FOUND:
                fixed = (strong[0], round(off, 3), round(score, 4))
                dx, dy = (dx, fixed) if weak == "y" else (fixed, dy)

    if (dx is not None and dy is not None and dx[0] != dy[0] and float(dx[0]).is_integer()
            and float(dy[0]).is_integer() and max(dx[0], dy[0]) % min(dx[0], dy[0]) == 0):
        # Harmonic: one axis found a whole multiple of the other's step. Prefer the finer
        # square cell, but use the Fourier score when flat neighbours make the axis score weak.
        small = int(min(dx[0], dy[0]))
        larger_x = dx[0] > small
        profile = (px, x_lo, x_hi) if larger_x else (py, y_lo, y_hi)
        score, off = _axis_step_score(*profile, small)
        if score < FOUND:
            score, off = _step_score(*profile, small)
        if score >= FOUND:
            fixed = (small, off, score)
            if larger_x:
                dx = fixed
            else:
                dy = fixed

    if dx is not None and dy is not None and abs(dx[0] - dy[0]) > 0.05 * min(dx[0], dy[0]):
        # A detected pixel grid is square by default. Retain the stronger step, but
        # measure the other axis' phase on its own profile; copying the stronger tuple
        # would also copy its offset and silently move the weaker axis' grid.
        if dx[2] >= dy[2]:
            strong, profile = dx, (py, y_lo, y_hi)
            weak_is_y = True
        else:
            strong, profile = dy, (px, x_lo, x_hi)
            weak_is_y = False
        step = strong[0]
        score, off = ((-1.0, 0) if not float(step).is_integer()
                      else _axis_step_score(*profile, int(step)))
        if score < FOUND:
            score, off = _step_score(*profile, step)
        fixed = (step, round(off, 3), round(score, 4))
        if weak_is_y:
            dy = fixed
        else:
            dx = fixed

    axes = tuple(axis for axis in (dx, dy) if axis is not None)
    current = tuple(int(round(float(axis[0]))) for axis in axes)
    score = min((axis[2] for axis in axes), default=0)
    if (axes and all(abs(float(axis[0]) - round(float(axis[0]))) <= 0.05 for axis in axes)
            and score < 0.9 and max(current) <= 2 * EXACT):
        # Flat sprites can make a harmonic look stronger than the real cell. Reuse
        # the exact-grid detector only for a weak, immediate (2x), phase-compatible
        # divisor; high-confidence and larger harmonics stay untouched.
        from flat_pixel import _detect_exact_grid

        # The middle of a large picture is enough.
        left, top = (max(0, (low + high - PART) // 2) for low, high in ((x_min, x_max), (y_min, y_max)))
        part = rgba[top:top + PART, left:left + PART]
        rgb = part[..., :3].copy()
        rgb[part[:, :, 3] == 0] = 0
        exact_step, (exact_ox, exact_oy), _, _ = _detect_exact_grid(rgb)
        exact_ox, exact_oy = (((ox + at) % exact_step for ox, at in ((exact_ox, left), (exact_oy, top)))
                              if exact_step else (0, 0))
        if (exact_step >= 2 and exact_step < min(current)
                and max(current) <= 2 * exact_step and score < 0.9
                and all(step % exact_step == 0 for step in current)):
            phase_ok = True
            phase_tolerance = max(0.05, 0.01 * exact_step)
            for axis, exact_off in ((dx, exact_ox), (dy, exact_oy)):
                if axis is None:
                    continue
                delta = (float(axis[1]) - exact_off) % exact_step
                if min(delta, exact_step - delta) > phase_tolerance:
                    phase_ok = False
            if phase_ok:
                dx = (exact_step, exact_ox, score)
                dy = (exact_step, exact_oy, score)

    if min((axis[2] for axis in (dx, dy) if axis is not None), default=0) < FOUND:
        dx = dy = None
    if dx is not None and dy is not None:
        lines = edge_lines(rgba)
        found = [_coarser(line, step, offset) for line, (step, offset, _) in zip(lines, (dx, dy))]
        if found[0][0] == found[1][0] > 1:          # a half or a third of the cell: every other boundary is empty
            dx, dy = ((step * times, (offset % step + kind * step) % (step * times), score)
                      for (times, kind), (step, offset, score) in zip(found, (dx, dy)))
        sx, ox, scx = dx
        sy, oy, scy = dy
        target_w = max(1, round(w / sx))
        target_h = max(1, round(h / sy))
        return {
            "w": int(target_w),
            "h": int(target_h),
            "offset_x": ox,
            "offset_y": oy,
            "cell_w": float(sx),
            "cell_h": float(sy),
            "detected": True,
            "score": round(min(scx, scy), 4),
        }

    if dx is not None or dy is not None:
        step, offset, score = dx if dx is not None else dy
        ox = offset if dx is not None else 0
        oy = offset if dy is not None else 0
        target_w = max(1, round(w / step))
        target_h = max(1, round(h / step))
        return {
            "w": int(target_w),
            "h": int(target_h),
            "offset_x": ox,
            "offset_y": oy,
            "cell_w": float(step),
            "cell_h": float(step),
            "detected": True,
            "score": round(score, 4),
        }

    # Fallback when no periodic pixel grid is present: fit longest side into DEFAULT_AUTO_SIZE.
    longest = max(w, h)
    if longest <= DEFAULT_AUTO_SIZE:
        target_w, target_h = w, h
    elif w >= h:
        target_w = DEFAULT_AUTO_SIZE
        target_h = max(1, round(h * DEFAULT_AUTO_SIZE / w))
    else:
        target_h = DEFAULT_AUTO_SIZE
        target_w = max(1, round(w * DEFAULT_AUTO_SIZE / h))
    return {
        "w": int(target_w),
        "h": int(target_h),
        "offset_x": 0,
        "offset_y": 0,
        "cell_w": round(w / target_w, 4),
        "cell_h": round(h / target_h, 4),
        "detected": False,
        "score": 0.0,
    }


def reading_note(grid, result, instead):
    """What the reading of a grid found, how sure it is, and which field sets the grid `instead`."""
    faint = f" from faint signs (score {grid['score']:.2f}): compare {result} with the source" if grid.get("score", 1) < DOUBTFUL else ""
    return (f"Cells of {grid['cell_w']:g} x {grid['cell_h']:g} px were read, {grid['w']} x {grid['h']} in all{faint}. If that is wrong, or "
            f"stripes, tiles or a plaid were taken for pixel art, name {instead}: it sets the grid and switches the reading off.")


def resolve_target_grid(rgba, size):
    """Resolve explicit target size or auto-detect the effective pixel grid."""
    h, w = rgba.shape[:2]
    if size is None:
        return detect_grid(rgba)
    if _is_int(size):
        if w >= h:
            target_w = size
            target_h = max(1, round(h * size / w))
        else:
            target_h = size
            target_w = max(1, round(w * size / h))
    else:
        target_w, target_h = size
    return {
        "w": int(target_w),
        "h": int(target_h),
        "offset_x": 0,
        "offset_y": 0,
        "cell_w": round(w / target_w, 4),
        "cell_h": round(h / target_h, 4),
        "detected": False,
        "score": 0.0,
    }


def _defringe_rgb(rgba, alpha_threshold, max_passes):
    """Replace semi-transparent edge RGB with nearest solid-core RGB via canonical `cutout.defringe_rgba`."""
    import numpy as np
    import cutout

    alpha = rgba[:, :, 3]
    max_alpha = int(alpha.max())
    if max_alpha < alpha_threshold:
        empty = np.zeros_like(alpha, dtype=bool)
        return rgba[:, :, :3].copy(), empty, empty.copy()

    solid_cutoff = max(alpha_threshold, min(250, max_alpha))
    solid = alpha >= solid_cutoff
    out, edge = cutout.defringe_rgba(
        rgba, alpha_threshold=alpha_threshold, solid_cutoff=solid_cutoff,
        connected_only=True, max_distance=float(max_passes), with_edge=True,
    )
    return out[:, :, :3], solid, solid | edge


def _sample_cell_color(pixels, sampler):
    """Pick a representative uint8 RGB triplet from (N, 3) foreground cell pixels."""
    import numpy as np

    if len(pixels) == 1:
        return pixels[0]
    if sampler == "median":
        med = np.median(pixels, axis=0)
        return np.floor(med + 0.5).astype(np.uint8)

    # Binned 5-bit mode resists diffusion/AA jitter while staying sharp across boundaries.
    q = pixels.astype(np.int32) >> 3
    buckets = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    uniq_b, counts_b = np.unique(buckets, return_counts=True)
    # Deterministic tie-break: np.unique sorts ascending, argmax picks first max.
    win_bucket = uniq_b[int(np.argmax(counts_b))]
    members = pixels[buckets == win_bucket]
    if len(members) == 1:
        return members[0]

    exact_keys = (
        (members[:, 0].astype(np.int32) << 16)
        | (members[:, 1].astype(np.int32) << 8)
        | members[:, 2].astype(np.int32)
    )
    uniq_e, counts_e = np.unique(exact_keys, return_counts=True)
    best_i = int(np.argmax(counts_e))
    if int(counts_e[best_i]) >= 2:
        k = int(uniq_e[best_i])
        return np.array([(k >> 16) & 255, (k >> 8) & 255, k & 255], dtype=np.uint8)

    med = np.median(members, axis=0)
    return np.floor(med + 0.5).astype(np.uint8)


def cell_start(src_len, target_len, offset, step):
    """(start, step) of the first grid cell on one axis. A detected phase is kept: the first cell starts
    at the offset, or one step earlier (a partial first cell) when that is nearer or when starting at
    the offset would push the last cell past the end. Without a phase the cells split the length evenly."""
    if not (offset > 0 and step >= 1.0):
        return 0.0, src_len / target_len
    near, far = (float(offset - step), float(offset)) if offset > step * 0.5 else (float(offset), float(offset - step))
    for cand in (near, far):
        if cand + (target_len - 1) * step < src_len and cand + target_len * step > 0:
            return cand, float(step)
    return 0.0, float(step)


def _cell_bounds(src_len, target_len, offset, step):
    """Compute non-empty half-open [start, end) pixel spans for each grid cell."""
    bounds = []
    start_base, use_step = cell_start(src_len, target_len, offset, step)
    for i in range(target_len):
        a = int(math.floor(start_base + i * use_step))
        b = int(math.floor(start_base + (i + 1) * use_step))
        a = max(0, min(src_len - 1, a))
        b = max(a + 1, min(src_len, b))
        bounds.append((a, b))
    return bounds


def downscale_grid(rgba, grid, sampler="mode", alpha_threshold=128, defringe=True):
    """Downscale RGBA to grid (w, h) using per-cell mode/median sampling and binary alpha."""
    import numpy as np

    h, w = rgba.shape[:2]
    tw, th = grid["w"], grid["h"]
    y_bounds = _cell_bounds(h, th, grid["offset_y"], grid["cell_h"])
    x_bounds = _cell_bounds(w, tw, grid["offset_x"], grid["cell_w"])
    if "x_edges" in grid:
        import uneven_grid

        x_bounds, y_bounds = ([uneven_grid.inner(span) for span in grid[key]] for key in ("x_edges", "y_edges"))

    alpha = rgba[:, :, 3]
    if defringe:
        max_passes = max(4, min(32, int(math.ceil(max(w / tw, h / th))) + 2))
        clean_rgb, solid_mask, valid_mask = _defringe_rgb(rgba, alpha_threshold, max_passes)
    else:
        clean_rgb = rgba[:, :, :3]
        solid_mask = alpha >= alpha_threshold
        valid_mask = solid_mask

    out = np.zeros((th, tw, 4), dtype=np.uint8)
    for gy, (y0, y1) in enumerate(y_bounds):
        a_row = alpha[y0:y1]
        rgb_row = clean_rgb[y0:y1]
        solid_row = solid_mask[y0:y1]
        valid_row = valid_mask[y0:y1]
        for gx, (x0, x1) in enumerate(x_bounds):
            cell_a = a_row[:, x0:x1]
            if float(np.median(cell_a)) < alpha_threshold:
                continue
            cell_solid = solid_row[:, x0:x1]
            if np.any(cell_solid):
                fg_pixels = rgb_row[:, x0:x1][cell_solid]
            else:
                cell_valid = valid_row[:, x0:x1]
                if not np.any(cell_valid):
                    # Detached semi-transparent fringe with no solid core nearby.
                    continue
                fg_pixels = rgb_row[:, x0:x1][cell_valid]
            out[gy, gx, :3] = _sample_cell_color(fg_pixels, sampler)
            out[gy, gx, 3] = 255
    return out


def upscale_nearest(rgba, factor):
    """Exact integer nearest-neighbor upscale of an (H, W, 4) uint8 RGBA array."""
    import numpy as np

    if not _is_int(factor) or factor < 1:
        raise ValueError("upscale factor must be an integer >= 1")
    if factor == 1:
        return rgba.copy()
    return np.repeat(np.repeat(rgba, factor, axis=0), factor, axis=1)
