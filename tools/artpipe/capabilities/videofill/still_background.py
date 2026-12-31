"""Finish a checked fixed-shot removal with one still plate."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import fixed_background as fixed, match
from .plan import repaint_step

OVERLAP = 3
VISIBLE_GRAIN = 1.25


@dataclass
class StillFill:
    image: np.ndarray
    hole: np.ndarray


def prepare(film, recovery):
    """Return one plate and its persistent hole after the fixed-shot and local-light checks."""
    if film.shape[-1] != 3:
        return None, "still fill requires an opaque source"
    if recovery is None or recovery.recorded is None:
        return None, "no stable recorded floor"
    hole = (recovery.donor[1] > 0).any(axis=0)
    if not hole.any():
        return None, "the recorded floor already covers the edit"

    record = recovery.recorded
    if (hole & record.known).any():
        return None, "the still mask overlaps reliable recorded pixels"
    guard = max(4, round(fixed.DONOR_MARGIN * min(hole.shape) / 480))
    rim = fixed._grow(hole, guard * 3) & record.known & ~hole
    window = (15, 15)
    witnessed = 0
    for frame, mask, (gain, offset) in zip(film, recovery.masks, record.exposure, strict=True):
        shown = rim & ~fixed._grow(mask > 0, guard)
        if np.count_nonzero(shown) < 128:
            continue
        witnessed += 1
        corrected = (frame.astype(np.float32) - offset) / gain
        delta = corrected - record.pixels
        available = cv2.blur(shown.astype(np.float32), window)
        enough = available >= .75
        # A shifted fine edge can have opposite errors on either side. Local light
        # and colour shifts persist in the mean, while moving texture has large variation.
        coherent = np.abs(cv2.blur(delta * shown[..., None], window)).max(axis=-1)
        texture = cv2.blur(np.abs(delta).max(axis=-1) * shown, window)
        if ((coherent[enough] > 10 * available[enough]) |
                (texture[enough] > 16 * available[enough])).any():
            return None, "light, reflection or texture changes near the hole"
    if witnessed < 3:
        return None, "too few clear views around the hole"

    gain, offset = record.exposure[0]
    first = (film[0].astype(np.float32) - offset) / gain
    base = np.where(record.known[..., None], record.pixels, first)
    return StillFill(np.clip(np.rint(base), 0, 255).astype(np.uint8), hole), None


def stand_in(still):
    """Complete the same hole once with CPU inpaint, as a placeholder for a still model."""
    return cv2.inpaint(still.image, still.hole.astype(np.uint8), 3, cv2.INPAINT_NS)


def model_mask(still):
    """Allow the model to draw across a short overlap for matching, without delivering it."""
    side = 2 * OVERLAP + 1
    return cv2.dilate(still.hole.astype(np.uint8), np.ones((side, side), np.uint8)) > 0


def _rim_offset(delta, rim, painted):
    """Carry the colour at the rim into the hole without averaging across a drawn edge."""
    if not rim.any():
        return np.zeros_like(delta)
    h, w = rim.shape
    size = (max(2, (w + 3) // 4), max(2, (h + 3) // 4))
    weight = cv2.resize(rim.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    samples = cv2.resize(delta * rim[..., None], size, interpolation=cv2.INTER_AREA)
    samples /= np.maximum(weight[..., None], 1e-6)
    anchor = weight > 0
    draw = cv2.resize(painted, size, interpolation=cv2.INTER_AREA)
    value = match._nearest(samples, ~anchor)
    # Run at quarter size so changes travel much farther than a pixel while the
    # original draw, including any thin lines or grain, stays at native size.
    right = np.exp(-np.abs(np.diff(draw, axis=1)).max(axis=-1) / 12) + .02
    down = np.exp(-np.abs(np.diff(draw, axis=0)).max(axis=-1) / 12) + .02
    total = np.zeros(anchor.shape, np.float32)
    total[:, 1:] += right
    total[:, :-1] += right
    total[1:] += down
    total[:-1] += down
    for _ in range(96):
        blend = np.zeros_like(value)
        blend[:, 1:] += value[:, :-1] * right[..., None]
        blend[:, :-1] += value[:, 1:] * right[..., None]
        blend[1:] += value[:-1] * down[..., None]
        blend[:-1] += value[1:] * down[..., None]
        value = np.where(anchor[..., None], samples, blend / total[..., None])
    return cv2.resize(value, (w, h), interpolation=cv2.INTER_LINEAR)


def join(still, painted, known):
    """Ease the painted pixels towards recorded colour inside the remaining hole."""
    if painted.shape != still.image.shape or painted.dtype != np.uint8:
        raise ValueError("The filled still must be a same-size 8-bit RGB image")
    drawn = painted.astype(np.float32)
    rim = model_mask(still) & ~still.hole & known
    offset = still.image - drawn
    rim &= np.abs(offset).max(axis=-1) <= 72
    weight = cv2.GaussianBlur(rim.astype(np.float32), (0, 0), 3)
    ease = cv2.GaussianBlur(offset * rim[..., None], (0, 0), 3) / np.maximum(weight[..., None], .025)
    depth = cv2.distanceTransform(still.hole.astype(np.uint8), cv2.DIST_L2, 5)
    broad = _rim_offset(offset, rim, drawn)
    local = np.clip(weight * 8, 0, 1)[..., None]
    drawn += ease * local + broad * (1 - local)
    blend = np.clip(depth / 4, 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    edge = stand_in(still)
    completed = np.clip(np.rint(edge * (1 - blend[..., None]) + drawn * blend[..., None]), 0, 255).astype(np.uint8)
    return np.where(still.hole[..., None], completed, still.image)


def extend_shadow(film, recovery, *, tracked=None):
    """Use only separately confirmed bright views to ease out the fixed-shot shadow fringe."""
    active = recovery.masks > 0
    record = recovery.recorded
    width = max(6, round(.11 * min(active.shape[1:])))
    ring = np.stack([fixed._grow(mask, width) & ~mask for mask in active])
    target = ring.any(axis=0) & ~record.known
    if not target.any():
        return recovery
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in film])
    # The broad donor guard can hide a fringe that is clear in several views.
    # A small second search still needs agreement in all three channels.
    avoid = active if tracked is None else tracked
    near, supported = fixed._floor(film, gray, ~avoid & target, record.exposure)
    clear = np.zeros(target.shape, np.uint8)
    for source, mask, (gain, offset) in zip(film, avoid, record.exposure, strict=True):
        normal = (source.astype(np.float32) - offset) / gain
        clear += supported & ~mask & (np.abs(near - normal).max(axis=-1) <= 5)
    trusted = supported & (clear >= 3)
    confirmed = record.known | trusted
    plate = np.where(record.known[..., None], record.pixels, near)
    if not confirmed.any():
        return recovery
    # Reuse the removal gates for contact, colour, travel, repeated clear views
    # and separation from nearby objects. Restrict this second pass to the rim.
    fade = fixed._shadow_growth(film, gray, plate, confirmed, active, record.exposure, witnessed_clear=clear)
    for mask, edge in zip(active, fade, strict=True):
        distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        taper = np.clip((width - distance) / (width / 2), 0, 1)
        edge[:] = np.rint(edge * taper * taper * (3 - 2 * taper)).astype(np.uint8)
    masks = np.maximum(recovery.masks, fade)
    if np.array_equal(masks, recovery.masks):
        return recovery
    guide, need, old = recovery.donor
    copied, added = guide.copy(), masks > recovery.masks
    for i, (gain, offset) in enumerate(record.exposure):
        copied[i, added[i]] = np.clip(np.rint(plate[added[i]] * gain + offset), 0, 255).astype(np.uint8)
    growth = [before + int(extra.sum()) for before, extra in zip(recovery.growth, added, strict=True)]
    return fixed.Recovery((copied, need, old | added), masks, growth, recovery.interpolated, record)


def grain_level(film, recovery, still):
    """Estimate temporal luma noise beside the edit, excluding structure and motion."""
    record = recovery.recorded
    luma = cv2.cvtColor(record.pixels, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(luma, (0, 0), 1.25)
    rim = fixed._grow(still.hole, 40) & ~still.hole & record.known & (np.abs(smooth - luma) <= 2)
    differences = []
    previous, previous_clear = None, None
    for frame, mask, (gain, offset) in zip(film, recovery.masks, record.exposure, strict=True):
        clear = rim & ~fixed._grow(mask > 0, 16)
        brightness = (cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) - offset) / gain
        if previous is not None:
            common = np.flatnonzero(clear & previous_clear)
            if len(common) >= 256:
                delta = brightness - previous
                high = delta - cv2.GaussianBlur(delta, (0, 0), 1.2)
                differences.append(high.ravel()[common[::max(1, (len(common) + 4095) // 4096)]])
        previous, previous_clear = brightness, clear
    if len(differences) < 3:
        return 0.0
    samples = np.concatenate(differences)
    return float(1.4826 * np.median(np.abs(samples - np.median(samples))) / np.sqrt(2))


def guides(recovery, still, painted, *, grain=0, seed=0):
    """Supply the missing visits from the one still, adjusted to each frame's exposure."""
    if painted.shape != still.image.shape or painted.dtype != np.uint8:
        raise ValueError("The filled still must be a same-size 8-bit RGB image")
    rng = np.random.default_rng(seed) if grain >= VISIBLE_GRAIN else None
    stored, remaining, _ = recovery.donor
    result = stored.copy()
    for guide, todo, (gain, offset) in zip(result, remaining, recovery.recorded.exposure, strict=True):
        needed = (todo > 0) & still.hole
        fill = painted[needed] * gain + offset
        if rng is not None:
            fill += rng.normal(0, grain * gain, (len(fill), 1))
        guide[needed] = np.clip(np.rint(fill), 0, 255).astype(np.uint8)
    return result


def assemble(film, recovery, still, painted, *, grain=0, seed=0, feather=False):
    if feather:
        painted = join(still, painted, recovery.recorded.known)
    guide = guides(recovery, still, painted, grain=grain, seed=seed)
    return composite(film, guide, recovery.masks)


def composite(film, guide, masks):
    result = np.empty_like(film)
    for i, (source, filled, mask) in enumerate(zip(film, guide, masks, strict=True)):
        share = mask[..., None].astype(np.uint16)
        result[i] = (source * (255 - share) + filled * share + 127) // 255
    return result


def quality(still, completed):
    """Check the completed join and any supported straight line crossing the hole."""
    import repaint

    edit = still.hole.astype(np.uint8) * 255
    check = repaint.paste_check(completed, still.image, edit, check_outside=True, seam_ref_outer=True)
    lines = match.line_breaks(still.image[None], completed[None], edit[None], max_shift=1)
    reasons = list(check["reasons"])
    if not lines["ok"]:
        reasons.append("a straight edge is interrupted at the still fill")
    return {"ok": not reasons, "reasons": reasons, "rim": check, "lines": lines}


def complete(film, recovery, step, scratch, render, reference, *, tracked=None):
    """Render the persistent hole once. Give VACE the original recovery if a check refuses."""
    import repaint

    still, reason = prepare(film, recovery)
    if still is None:
        return None, recovery, {"reason": reason}
    scratch.mkdir()
    image, mask = scratch / "plate.png", scratch / "missing.png"
    Image.fromarray(stand_in(still)).save(image)
    Image.fromarray(model_mask(still).astype(np.uint8) * 255).save(mask)
    job = repaint_step(step, image=image, mask=mask)
    painted = repaint.run_repaint(job, scratch, Path, render)
    with Image.open(painted) as frame:
        complete_plate = join(still, np.asarray(frame.convert("RGB")), recovery.recorded.known)
    check = quality(still, complete_plate)
    facts = {"hole_pixels": int(still.hole.sum()), "quality": check}
    if not check["ok"]:
        return None, recovery, {**facts, "reason": "; ".join(check["reasons"])}
    expanded = extend_shadow(film, recovery, tracked=tracked) if step.get("grow_shadow") else recovery
    noise = grain_level(film, expanded, still)
    fill = guides(expanded, still, complete_plate, grain=noise, seed=step["seed"])
    finished = composite(film, fill, expanded.masks)
    border = facts["tracked_border"] = match.tracked_border(finished, expanded.masks)
    if border["visible_frames"]:
        frame = border["visible_frames"][0]
        return None, recovery, {**facts, "reason": f"the painted border still shows in frame {frame}"}
    if reference is not None:
        retained = match.retained_foreground(reference, finished)
        facts["retained"] = retained
        if not retained["ok"]:
            return None, recovery, {**facts, "reason": "the tracked object may still be visible in the still fill"}
    return fill, expanded, {**facts, "reason": "fixed shot with reliable surroundings and a checked still join",
                            "grain_luma_rms": round(noise, 3), "grain_added": noise >= VISIBLE_GRAIN}
