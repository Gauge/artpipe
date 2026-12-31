"""Reuse the exposed floor of a fixed shot, in each frame's exposure."""
from dataclasses import dataclass

import cv2
import numpy as np

from . import match

DONOR_MARGIN = 32      # keep out of soft shade beyond the tracked edit
EDGE_REACH = 18        # bring the exposed rim's lighting into the edit, then taper to the plate


@dataclass
class RecordedFloor:
    pixels: np.ndarray
    known: np.ndarray
    exposure: list


@dataclass
class Recovery:
    donor: tuple[np.ndarray, np.ndarray, np.ndarray]
    masks: np.ndarray
    growth: list
    interpolated: int
    recorded: RecordedFloor | None = None


def _grow(mask, margin):
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return cv2.dilate(mask.astype(np.uint8), shape) > 0


def _scene_change(gray, clear, edit, exposure=None):
    """Reject shifted scene features, changing surfaces and strong changes in the visible light."""
    n, h, w = edit.shape
    span = min(5, n - 1)
    near = [(i, min(i + span, n - 1)) for i in range(0, n - 1, span)]
    far = [(0, n // 2), (n // 2, n - 1), (0, n - 1)]
    positions = np.array([[w / 4, h / 4, 1], [3 * w / 4, 3 * h / 4, 1], [w / 2, h / 2, 1]])
    for i, j in near + far:
        matrix = match._camera(gray[i], gray[j], clear[i].astype(np.uint8) * 255, clear[j].astype(np.uint8) * 255)
        if matrix is not None and np.linalg.norm(positions @ matrix.T - positions[:, :2], axis=1).max() > 1.5:
            return "camera motion"
    untouched = ~_grow(np.any(edit, axis=0), 40)
    window = (32, 32)
    anchors = cv2.blur(untouched.astype(np.float32), window) > .8
    corrected, texture = {}, {}
    for i in sorted({i for pair in near + far for i in pair}):
        gain, offset = exposure[i] if exposure is not None else (1, 0)
        brightness = (gray[i].astype(np.float32) - offset) / gain
        low = match._blur(brightness, 3)
        corrected[i] = low
        texture[i] = match._blur(brightness, .8) - match._blur(brightness, 4)
    for i, j in near if exposure is not None else near + far:
        shared = clear[i] & clear[j]
        if shared.any() and np.mean(np.abs(corrected[i][shared] - corrected[j][shared]) > 12) > .065:
            return "moving background or uneven lighting"
    for i, j in near + far:
        changed = (np.abs(texture[i] - texture[j]) > 8) & untouched
        if anchors.any() and cv2.blur(changed.astype(np.float32), window)[anchors].max() > .45:
            return "moving background texture"
    return None


def _floor(film, gray, clear, exposure):
    """Choose a recorded pixel near the brighter consensus, rather than averaging unrelated texture."""
    normalized = np.stack([np.clip(np.rint((a.astype(np.float32) - offset) / gain), 0, 255).astype(np.uint8)
                           for a, (gain, offset) in zip(gray, exposure, strict=True)])
    count = clear.sum(axis=0).astype(np.int16)
    ordered = np.sort(np.where(clear, normalized, 255), axis=0)

    def quantile(q):
        at = np.maximum(0, np.rint((count - 1) * q)).astype(np.intp)
        return np.take_along_axis(ordered, at[None], axis=0)[0].astype(np.int16)

    center = quantile(.67)
    close = (np.abs(normalized.astype(np.int16) - center) <= 8) & clear
    stable = (count >= 3) & (close.sum(axis=0) >= np.maximum(3, .3 * count))
    floor = np.zeros_like(film[0], dtype=np.float32)
    best = np.full(stable.shape, np.inf, np.float32)
    for i in range(len(film) - 1, -1, -1):
        gain, offset = exposure[i]
        error = np.abs(normalized[i].astype(np.int16) - center) + (len(film) - 1 - i) * .1
        take = stable & close[i] & (error < best)
        floor[take] = film[i][take]
        floor[..., :3][take] = (floor[..., :3][take] - offset) / gain
        best[take] = error[take]
    return floor, stable


def _strict_missing(film, active, exposure, plate, stable):
    """After the fixed-scene check, trust exact agreement in the remaining clear views."""
    wanted = active.any(axis=0) & ~stable
    if not wanted.any():
        return
    count = np.zeros(stable.shape, np.uint8)
    first = np.zeros_like(film[0])
    agreed = wanted.copy()
    for pixels, inside, (gain, offset) in zip(film, active, exposure, strict=True):
        seen = agreed & ~inside
        sample = seen & (count == 0)
        agreed &= ~seen | sample | np.all(pixels == first, axis=-1)
        first[sample] = pixels[sample]
        plate[sample] = pixels[sample]
        plate[..., :3][sample] = (plate[..., :3][sample] - offset) / gain
        count += seen
    stable |= agreed & (count >= 3)


def _finish_edge(source, plate, inside, valid, shadow=None):
    """Keep the recorded texture and ease only its brightness to the unedited rim."""
    edge = ~inside & valid & _grow(inside, 9)
    if shadow is not None and shadow.any():
        # A fading shadow is not an exposure reference for the clean side of the join.
        floor = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY)
        drop = floor - cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        edge &= ~(_grow(shadow > 0, 9) & _soft_shade(plate, source, drop, floor))
    if not edge.any():
        return plate
    difference = np.clip(source.astype(np.float32) - plate, -70, 70)
    weight = match._blur(edge.astype(np.float32), 2)
    light = match._blur(difference * edge[..., None], 2) / np.maximum(weight[..., None], 1e-6)
    near = match._blur(match._nearest(light, ~edge), 2.5)
    depth = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    t = np.clip((depth - 1) / EDGE_REACH, 0, 1)
    return plate + (1 - t * t * (3 - 2 * t))[..., None] * near


def _small_holes(plate, stable, wanted):
    """Interpolate isolated pinholes in a recorded plate, without touching open regions or picture edges."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~stable).astype(np.uint8), connectivity=8)
    h, w = stable.shape
    area = stats[:, cv2.CC_STAT_AREA]
    x, y, width, height = stats[:, :4].T
    tiny = (area <= 16) & (width <= 6) & (height <= 6) & (x > 0) & (y > 0) & (x + width < w) & (y + height < h)
    tiny[0] = False
    used = np.zeros(count, bool)
    used[labels[wanted]] = True
    holes = (tiny & used)[labels]
    if holes.any():
        # A few neighbouring samples are sufficient for pinholes, including a thin gap in a grout line.
        mask = holes.astype(np.uint8)
        plate = np.stack([cv2.inpaint(channel, mask, 2, cv2.INPAINT_NS) for channel in plate.transpose(2, 0, 1)], axis=2)
    return plate, holes


def _attached_shade(inside, plausible):
    """Grow only raw shade touching each supplied island, with reach set by that island."""
    h, w = inside.shape
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8), connectivity=8)
    reachable = np.zeros_like(inside)
    touching = np.zeros((h, w), np.float32)
    for tag in range(1, count):
        x, y, width, height, _ = boxes[tag]
        reach = min(round(.90 * min(width, height)), round(.25 * min(h, w)))
        if reach < 2:
            continue
        region = np.s_[max(0, y - reach):min(h, y + height + reach),
                       max(0, x - reach):min(w, x + width + reach)]
        island = labels[region] == tag
        distance = cv2.distanceTransform((~island).astype(np.uint8), cv2.DIST_L2, 5)
        weight = np.clip((reach - distance) / max(3, .12 * reach), 0, 1)
        near = plausible[region] & (weight > 0)
        n, groups = cv2.connectedComponents((island | near).astype(np.uint8), connectivity=8)
        marked = np.zeros(n, bool)
        marked[groups[island]] = True
        connected = np.where(near & marked[groups], weight, 0)
        np.maximum(touching[region], connected, out=touching[region])
        reachable[region] |= weight > 0
    return reachable, touching


def _soft_shade(prime, actual, raw, floor):
    """A slight drop on the same surface, with a saturated highlight treated as clipped."""
    usable = (prime < 246) | (actual < 246)
    loss = prime - actual
    total = np.maximum((prime * usable).sum(axis=-1), 1)
    fraction = (loss * usable).sum(axis=-1) / total
    colour_error = (np.abs(loss - prime * fraction[..., None]) * usable).max(axis=-1)
    darker = (loss.min(axis=-1) >= -3) & ((loss >= 1.5).sum(axis=-1) >= 2)
    return (darker & (colour_error <= np.clip(.60 * raw, 3, 8)) &
            (raw > 2.5) & (raw <= np.maximum(12, .095 * floor)))


def _soft_tail(inside, allowed, delta, floor, reach):
    """Feather softly shaded pixels joined by raw evidence within a short band."""
    distance = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
    allowed = allowed & (distance > 0) & (distance < reach)
    if not allowed.any():
        return np.zeros_like(delta)
    count, labels = cv2.connectedComponents((inside | allowed).astype(np.uint8), connectivity=8)
    roots = np.zeros(count, bool)
    roots[labels[inside]] = True
    contact = allowed & roots[labels]
    if not (contact & (delta > np.maximum(5, .024 * floor))).any():
        return np.zeros_like(delta)
    strength = np.clip((delta - 2.5) / np.maximum(3, .025 * floor), 0, 1)
    taper = np.clip((reach - distance) / max(3, reach / 2), 0, 1)
    return np.where(contact, strength * strength * (3 - 2 * strength) * taper * taper * (3 - 2 * taper), 0)


def _shadow_growth(film, gray, plate, stable, active, exposure, *, witnessed_clear=None):
    """Follow darkening near the moving edit when other frames show the same place clean."""
    n, h, w = active.shape
    bounds = [cv2.boundingRect(mask.astype(np.uint8)) for mask in active]
    present = [(x + width / 2, y + height / 2) for x, y, width, height in bounds if width and height]
    scale = np.median([min(width, height) for _, _, width, height in bounds if width and height])
    if len(present) < 3 or np.ptp(present, axis=0).max() < max(5, .12 * scale):
        return np.zeros(active.shape, np.uint8)

    prime = plate[..., :3]
    floor = cv2.cvtColor(prime, cv2.COLOR_RGB2GRAY)
    darkness, near, raw_contacts, soft = [], [], [], []
    seen_clear, dark_far, seen_far = (np.zeros((h, w), np.uint8) for _ in range(3))
    far_darkest = np.zeros((h, w), np.float32)
    for frame, g, mask, (gain, offset) in zip(film, gray, active, exposure, strict=True):
        outside = stable & ~mask
        if film.shape[-1] == 4:
            outside &= (frame[..., 3] == 255) & (plate[..., 3] == 255)
        # Compare like texture on the rim. Neither the object nor holes in the plate inform the blur.
        raw = floor - (g.astype(np.float32) - offset) / gain
        actual = (frame[..., :3].astype(np.float32) - offset) / gain
        expected = prime * (1 - raw / np.maximum(floor, 1))[..., None]
        # Allow a small RGB residual for quantization and colour noise in a dim shadow.
        proportional = np.abs(actual - expected).max(axis=-1) <= np.maximum(8, .10 * floor)
        darker = (prime - actual).min(axis=-1) >= -2
        raw_shade = outside & darker & (raw > np.maximum(2, .018 * floor))
        reachable, contact = _attached_shade(mask, raw_shade)
        raw_contacts.append((contact > 0) & proportional)
        near.append(contact)
        weight = match._blur(outside.astype(np.float32), 3)
        delta = match._blur(raw * outside, 3) / np.maximum(weight, .1)
        soft.append(outside & reachable & _soft_shade(prime, actual, raw, floor) & (np.abs(raw - delta) <= 5))
        seen_clear += outside & (np.abs(delta) <= 3)
        far = outside & ~reachable
        seen_far += far
        dark_far += far & (delta > np.maximum(5, .05 * floor))
        np.maximum(far_darkest, delta, where=far, out=far_darkest)
        darkness.append(delta)
    if witnessed_clear is not None:
        seen_clear = np.maximum(seen_clear, witnessed_clear)
    intermittent = stable & (seen_clear >= 3)
    # A floor tile can already be a few levels darker when the subject is far away. Count
    # only extra darkening past that reference where the difference was repeatedly visible.
    far_baseline = np.where(dark_far > np.maximum(1, seen_far * .18), far_darkest, 0)
    darkness = [delta - far_baseline for delta in darkness]
    connected = [intermittent & contact & (delta > np.maximum(3, .03 * floor))
                 for delta, contact in zip(darkness, raw_contacts, strict=True)]
    soft = [sample & intermittent & (delta > 2.5) for sample, delta in zip(soft, darkness, strict=True)]

    masks = np.zeros(active.shape, np.uint8)
    tail_reach = max(3, round(.026 * min(h, w)))
    for i, (candidate, delta, scope) in enumerate(zip(connected, darkness, near, strict=True)):
        previous = i - 1 if i else 1
        following = i + 1 if i + 1 < n else n - 2
        # A tracking hole can expose a piece of the shadow for one frame. In its
        # neighbours that same patch may be covered by the supplied mask already.
        neighbours = connected[previous] | active[previous] | connected[following] | active[following]
        keep = candidate & _grow(neighbours, max(2, round(.04 * scale)))
        grown = np.zeros_like(delta)
        if (keep & (delta > np.maximum(7, .065 * floor))).any():
            strength = np.clip((delta - np.maximum(3, .03 * floor)) / np.maximum(4, .036 * floor), 0, 1)
            fade = strength * strength * (3 - 2 * strength)
            grown = np.where(keep, fade * scope, 0)
        rolling = soft[previous] | active[previous] | soft[following] | active[following]
        fringe = soft[i] & _grow(rolling, max(2, round(.04 * scale)))
        tail = _soft_tail(active[i] | (grown > 0), fringe, delta, floor, tail_reach)
        masks[i] = np.rint(np.maximum(grown, tail) * 255).astype(np.uint8)
    return masks


def recover(film, edit, *, grow_shadow=False, keep_floor=False):
    """Return a fixed source plate and its remaining model mask, or the reason the plate was refused."""
    active = edit > 0
    if len(film) < 3 or not active.any():
        return None, "too few views of the background"
    rgb = film[..., :3]
    exposure = match.exposure(rgb, edit)
    if exposure is None:
        return None, "no consistent exposure reference"
    gains, offsets = np.asarray(exposure).T
    if np.ptp(gains) > .18 or np.ptp(offsets) > 14:
        return None, "large changes in exposure"
    margin = max(1, round(DONOR_MARGIN * min(edit.shape[1:]) / 480))
    clear = np.stack([~_grow(mask, margin) for mask in active])
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb])
    if reason := _scene_change(gray, clear, active, exposure):
        return None, reason
    plate, stable = _floor(film, gray, clear, exposure)
    _strict_missing(film, active, exposure, plate, stable)
    if not (active & stable).any():
        return None, "the edit has too few agreeing clean views"
    extension = _shadow_growth(film, gray, plate, stable, active, exposure) if grow_shadow else np.zeros_like(edit)
    masks = np.maximum(edit, extension)
    changed = masks > 0
    plate, holes = _small_holes(plate, stable, changed.any(axis=0))
    justified = changed & stable
    borrowed = changed & (stable | holes)
    guide = film.copy()
    for i, (gain, offset) in enumerate(exposure):
        floor = _finish_edge(rgb[i], plate[..., :3] * gain + offset, changed[i], stable, extension[i])
        guide[i, ..., :3][borrowed[i]] = np.clip(np.rint(floor[borrowed[i]]), 0, 255).astype(np.uint8)
        if film.shape[-1] == 4:
            guide[i, ..., 3][borrowed[i]] = np.clip(np.rint(plate[..., 3][borrowed[i]]), 0, 255).astype(np.uint8)
    recorded = RecordedFloor(plate[..., :3], stable | holes, exposure) if keep_floor else None
    return Recovery((guide, np.where(borrowed, np.uint8(0), masks), borrowed), masks,
                    [int(np.count_nonzero(mask)) for mask in extension], int(borrowed.sum() - justified.sum()),
                    recorded), None


def outline_recovery(film, edit, rectangle, *, grow_shadow, keep_floor=False):
    """Use the tighter shape only when the recorded floor and the borders support it."""
    outline, _ = recover(film, edit, grow_shadow=grow_shadow, keep_floor=keep_floor)
    if outline is None:
        return None
    old = rectangle.donor[1] > 0
    remaining = np.count_nonzero(outline.donor[1])
    # Require a substantial reduction and enough recorded floor to judge the narrower edit.
    if remaining > .8 * old.sum() or outline.donor[2].sum() < .5 * remaining:
        return None
    if remaining and not (outline.donor[2] & old).any():
        return None
    if _drops_visible_detail(film, rectangle, outline):
        return None
    new_flashes = _donor_flashes(film, outline)
    if new_flashes:
        old_flashes = _donor_flashes(film, rectangle)
        if any(level > old_flashes.get(frame, 0) + 1 for frame, level in new_flashes.items()):
            return None
    return outline


def _outline_noise(film, masks):
    """Measure small-patch RGB variation between adjacent clear views."""
    samples = []
    stride = max(1, (len(film) - 1) // 8)
    for i in range(0, len(film) - 1, stride):
        a, b = film[i:i + 2]
        clear = (masks[i] == 0) & (masks[i + 1] == 0)
        if a.shape[-1] == 4:
            clear &= (a[..., 3] == 255) & (b[..., 3] == 255)
        clear = cv2.erode(clear.astype(np.uint8), np.ones((5, 5), np.uint8))
        points = np.flatnonzero(clear)
        if points.size < 128:
            continue
        points = points[::max(1, points.size // 2048)]
        change = a[..., :3].astype(np.float32) - b[..., :3]
        shift = np.median(change.reshape(-1, 3)[points], axis=0)
        noise = cv2.blur(np.abs(change - shift), (5, 5)).reshape(-1, 3)[points]
        samples.append(float(np.percentile(noise.max(axis=1), 95)))
    return float(np.median(samples)) if samples else 0.0


def _drops_visible_detail(film, rectangle, outline):
    """Keep the wider edit where a clear donor shows a visible difference."""
    guide, _, borrowed = rectangle.donor
    limit = 6.0
    measured_noise = False
    for source, floor, was, now, copied in zip(film, guide, rectangle.masks, outline.masks, borrowed, strict=True):
        lost = copied & (was > now)
        if film.shape[-1] == 4:
            lost &= (source[..., 3] == 255) & (floor[..., 3] == 255)
        if not lost.any():
            continue
        rgb = cv2.absdiff(floor[..., :3], source[..., :3]).astype(np.float32)
        strength = np.where(lost, was.astype(np.float32) - now, 0) / 255
        peak = cv2.blur(rgb * strength[..., None], (5, 5)).max()
        if peak < limit:
            continue
        if not measured_noise:
            # Leave a margin above the clear-view noise, with a ceiling so it
            # cannot excuse an obvious attachment.
            limit = min(14.0, max(limit, _outline_noise(film, rectangle.masks) + 2.0))
            measured_noise = True
        if peak >= limit:
            return True
    return False


def unverified_outline(rectangle, outline):
    """Locate material the outline leaves as filmed where the rectangle had no donor."""
    frames = []
    for i, (wide, narrow, pending) in enumerate(zip(rectangle.masks, outline.masks, rectangle.donor[1], strict=True)):
        dropped = (pending > 0) & (narrow == 0)
        count = int(np.count_nonzero(dropped))
        minimum = max(25, min(128, round(.01 * np.count_nonzero(wide))))
        if count >= minimum:
            x, y, w, h = cv2.boundingRect(dropped.astype(np.uint8))
            frames.append({"frame": i, "box": [x, y, w, h], "pixels": count})
    return frames


def _donor_flashes(film, recovery):
    guide, _, borrowed = recovery.donor
    applied = np.where(borrowed, recovery.masks, 0)
    rgb = film[..., :3]
    joined = np.empty_like(rgb)
    for i, (source, floor, alpha) in enumerate(zip(rgb, guide[..., :3], applied, strict=True)):
        share = alpha[..., None].astype(np.uint16)
        joined[i] = (source * (255 - share) + floor * share + 127) // 255
    check = match.local_flashes(rgb, joined, applied)
    return {row["frame"]: row["levels"] for row in check["frames"] if row["levels"] >= match.FLASH}


def stable_legacy_views(film, edit):
    """Allow the older strict colour consensus when motion checks can use the raw views."""
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in film])
    active = edit > 0
    return len(film) >= 3 and _scene_change(gray, ~active, active) is None
