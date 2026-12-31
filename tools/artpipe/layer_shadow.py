"""Separate cast shadows as editable Multiply layers and recover their receivers."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy import ndimage

from checks import colour
from light_split import backdrop_like, caster_contact_region, fill_nearest, mask_box, masked_blur

MODES = ("layer", "remove")
LUMA = np.array([0.2126, 0.7152, 0.0722])
_SRGB_LUT = colour.srgb_to_linear(np.arange(256, dtype=np.float32) / 255, scale="unit")


def _srgb_linear(source):
    arr = source[..., :3]
    if arr.dtype == np.uint8:
        return _SRGB_LUT[arr]
    return colour.srgb_to_linear(arr.astype(np.float32) / 255, scale="unit")


def _decode(rgb, space):
    unit = np.asarray(rgb, dtype=np.float32) / 255
    return colour.srgb_to_linear(unit, scale="unit") if space == "linear" else unit


def _encode(rgb, space):
    unit = colour.linear_to_srgb_unit(rgb) if space == "linear" else rgb
    return np.rint(np.clip(unit, 0, 1) * 255).astype(np.uint8)


def shadow_mask(row, shape):
    """Decode a segmentation support or an explicitly declared optical opacity."""
    mask = np.asarray(row["mask"], dtype=np.float32)
    if mask.shape != shape or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise ValueError("shadow masks must match the canvas and lie in [0, 1]")
    kind = row.get("mask_kind", "support")
    if kind == "opacity":
        return mask
    if kind != "support":
        raise ValueError("shadow mask_kind must be support or opacity")
    return (mask >= .5).astype(np.float32)


def _penumbra_profile(loss, inner, inset):
    """Pool texture across pixels at comparable distances from a soft boundary."""
    distances = inset[inner]
    if not distances.size or distances.max() < 5:
        return loss
    # The distance bins are measured in pixels. Wide shadows need fewer bins,
    # so noisy receiver texels cannot dominate a thin bin at the shadow's core.
    step = max(1, int(distances.max() / 24))
    bands = (inset / step).astype(np.int32)
    ys, xs = np.nonzero(inner)
    sample_bands = bands[ys, xs]
    samples = loss[ys, xs]
    indices = np.flatnonzero(np.bincount(sample_bands) >= 12)
    if indices.size < 5:
        return loss
    curve = np.array([np.median(samples[sample_bands == b], axis=0) for b in indices])
    curve = ndimage.median_filter(curve, size=(3, 1), mode="nearest")
    transmission_loss = curve @ LUMA
    near = float(np.median(transmission_loss[:2]))
    core = float(np.quantile(transmission_loss, .8))
    # A sharp edge or a material edge inside the mask is insufficient evidence
    # for a penumbra. Require darkening through several distance bands.
    if core - near < max(.035, .35 * core) or transmission_loss[indices.size // 2] < near + .02:
        return loss
    stronger = np.argsort(transmission_loss)[-max(2, len(curve) // 4):]
    colour = np.maximum(np.median(curve[stronger], axis=0), 0)
    intensity = np.maximum.accumulate(np.clip(transmission_loss, 0, core))
    profile = np.interp(inset, (indices + .5) * step, intensity) / max(float(colour @ LUMA), .03)
    # The ratio profile should remove the illumination ramp, not the receiver's
    # texture. Keep local deviations where the same distance spans varied light.
    regularized = profile[..., None] * colour
    return np.where(inner[..., None], .82 * regularized + .18 * loss, loss)


def _continued(rgb, known, sigmas):
    """The colour of the known pixels carried on over the others, from near neighbours first. Every pixel mixes many
    neighbours: copying the nearest one would leave fans with hard edges where two neighbours differ."""
    total, weight = np.zeros_like(rgb), np.zeros(known.shape, np.float32)
    share = known.astype(np.float32)
    for sigma in sigmas:
        seen = ndimage.gaussian_filter(share, sigma, truncate=2.5)
        value = ndimage.gaussian_filter(rgb * share[..., None], (sigma, sigma, 0), truncate=2.5)
        gain = np.clip(1 - weight, 0, 1) * np.clip(seen * 4, 0, 1)
        total += gain[..., None] * value / np.maximum(seen, 1e-5)[..., None]
        weight += gain
    return np.where(weight[..., None] > 1e-3, total / np.maximum(weight, 1e-4)[..., None],
                    np.median(rgb[known], axis=0)).astype(np.float32)


def _without_dark_things(rgb, known, inner, radius):
    """The known pixels without things as dark as the shadow beside them, such as a chair's legs standing in it.
    Taken for lit ground they would leave a dark smudge of shadow around themselves."""
    lum = np.maximum(masked_blur(rgb, known, radius / 2) @ LUMA, 1e-4)
    dusk = np.maximum(_continued(rgb, inner, (radius * 4, radius * 12)) @ LUMA, 1e-4)
    near = known & (ndimage.distance_transform_edt(~inner) <= radius * 6)
    if near.sum() < 16:
        return known
    gap = np.log(lum / dusk)
    usual = float(np.median(gap[near]))
    if usual < .1:                                          # hardly darker than its ground: nothing to tell apart
        return known
    dark = ndimage.binary_dilation(known & (gap < usual / 2), iterations=2)
    kept = known & ~dark
    return kept if (kept & near).sum() > .3 * near.sum() else known


def _sample_receiver(rgb, wall, support, blocked, mask, soft):
    """Estimate transmission from same-surface samples on either side of the boundary."""
    known = wall & ~blocked & ~support
    if not known.any():
        return None, None
    radius = max(2, min(9, round(min(wall.shape) * .015)))
    inset = ndimage.distance_transform_edt(support | ~wall)
    inner = support & wall & ~blocked
    if not inner.any():
        return None, None
    known = known if soft else _without_dark_things(rgb, known, inner, radius)
    outside = ndimage.distance_transform_edt(~known)
    clear = _continued(rgb, known, (radius / 2, radius * 1.5, radius * 4, radius * 12))
    if soft:
        lit = clear
        # Average the receiver texture while keeping the supplied optical matte sharp.
        shadow = masked_blur(rgb, inner, radius / 2)
        density = masked_blur(mask, inner, radius / 2)
        matched = inner & (density >= .18) & (outside <= max(radius * 3, 4))
        loss = 1 - shadow / np.maximum(lit, 1e-4)
        return loss[matched] / density[matched, None], None

    # A hard outline can be ink or paint in the mask's outermost pixels. Estimate just inside it.
    shadow = masked_blur(rgb, inner, radius / 2)
    core = inner & (inset >= 2)
    pairs = core & (outside <= radius + 2)
    if not pairs.any():
        pairs = inner & (outside <= radius + 2)
    if not pairs.any():
        return None, None
    loss = 1 - shadow / np.maximum(clear, 1e-4)
    loss = _penumbra_profile(loss, inner, inset)
    # If a binary outline encloses a soft shadow, the boundary samples can all
    # lie in the penumbra. Use the stronger interior pixels to fit its tint.
    boundary = loss[pairs]
    values = loss[core] if core.any() else loss[inner]
    strength = values @ LUMA
    upper = np.quantile(strength, .8)
    if upper > max(.055, 1.5 * float(np.median(boundary @ LUMA))):
        boundary = values[(strength >= upper) & (strength <= np.quantile(strength, .97))]
        if not len(boundary):
            boundary = values[strength >= upper]
    return boundary, loss


def multiply_rgba(before, after, where):
    """The Multiply layer (H, W, 4) uint8 that laid over clean plate `after` gives `before` inside `where`, down to black: what shines through is
    taken out of the plate beneath by the exact rest, and shows as a hole in it when the layer moves."""
    light = np.where(where[..., None], np.clip(before / np.maximum(after, 1), 0, 1), 1).astype(np.float32)
    a = np.ceil((1 - light.min(axis=2)) * 255) / 255
    rgb = np.clip(np.rint(255 * (light - 1 + a[..., None]) / np.maximum(a, 1 / 255)[..., None]), 0, 255)
    out = np.dstack([rgb, np.rint(a * 255)]).astype(np.uint8)
    out[a <= 0] = 0
    return out


def shadow_evidence(before, after, support, *, whole_pixels=None):
    """Separate dimmed receiver pixels from paint that disagrees with a lit plate.

    Compare RGB in byte space, where the Multiply layer is stored. One attenuation
    must explain all three channels and remain locally smooth inside the proposed
    cast. Across its boundary use only samples inside the cast, so a sharp cel
    shadow can meet lit ground without being mistaken for a new edge in the paint.
    """
    import cv2 as cv
    import layer_own

    support = np.asarray(support, bool)
    shadow, paint = np.zeros_like(support), np.zeros_like(support)
    win = layer_own.window(support, support.shape, 12)
    if win is None:
        return shadow, paint
    old, lit = (np.asarray(im)[win][..., :3].astype(np.float32) for im in (before, after))
    place = support[win]
    light = LUMA.astype(np.float32)
    brightness, old_value = lit @ light, old @ light
    attenuation = (old * lit).sum(axis=2) / np.maximum((lit * lit).sum(axis=2), 36)
    darker = brightness - old_value
    sample = place & (brightness > 6) & (darker > 1)
    weights = sample.astype(np.float32)
    local = cv.GaussianBlur(weights, (0, 0), 2.1)
    smooth = cv.GaussianBlur(attenuation * weights, (0, 0), 2.1) / np.maximum(local, 1e-5)
    colour = np.max(np.abs(old - lit * attenuation[..., None]), axis=2)
    detail = np.abs(attenuation - smooth) * brightness
    # The byte floors accommodate rounding in dark sources and small subpixel differences in aligned drafts.
    steady_colour = colour <= 3.5 + .035 * brightness
    # Lights can differ in colour. A modest, spatially consistent tint can
    # accompany dimming, including on a coloured receiver such as warm paving.
    neutral = (np.ptp(lit, axis=2) <= .15 * brightness) & (np.ptp(old, axis=2) <= .17 * brightness)
    tint = old - lit * attenuation[..., None]
    tint_mean = cv.GaussianBlur(tint * weights[..., None], (0, 0), 2.1) / np.maximum(local[..., None], 1e-5)
    tint_variation = np.max(np.abs(tint - tint_mean), axis=2)
    steady_colour |= neutral & (tint_variation <= 4)
    steady_colour |= (colour <= .085 * brightness) & (tint_variation <= 2.5)
    dark = sample & (darker >= 5)
    labels, _ = ndimage.label(dark, structure=np.ones((3, 3), bool))
    counts = np.bincount(labels[dark])
    if counts.size > 1:
        # A stronger tint needs agreement across the cast, not small patches
        # of incidental colour match in an otherwise unrelated dark region.
        tinted = dark & (colour > .085 * brightness) & (colour <= .115 * brightness) & (tint_variation <= 2.5)
        consistent = dark & (colour <= .115 * brightness) & (tint_variation <= 2.5)
        votes = np.bincount(labels[consistent], minlength=counts.size)
        steady_colour |= tinted & (votes > .55 * counts)[labels]
    steady_detail = detail <= 4.5 + .025 * brightness
    # A deep cast has very little signal of its own. Where the draft has
    # readable texture, require the same texture in the source, even if faint.
    source_grain = old_value - cv.GaussianBlur(old_value, (0, 0), 1.1)
    plate_grain = brightness - cv.GaussianBlur(brightness, (0, 0), 1.1)
    window = lambda m: cv.GaussianBlur(m, (0, 0), 3)  # noqa: E731
    grain_power = window(plate_grain**2)
    correlation = window(source_grain * plate_grain) / np.maximum(np.sqrt(window(source_grain**2) * grain_power), .05)
    steady_detail &= ~((local > .95) & (attenuation < .4) & (grain_power > .16) & (correlation < .32))
    black = sample & (old_value <= 8)
    # A sizeable blackout has no readable source texture to compare. Keep its connected
    # core; thin black strokes on a receiver cannot establish such a core.
    blackout = black & layer_own.grow(cv.erode(black.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, 4)
    core = (sample & steady_colour & steady_detail) | blackout
    # A matching penumbra may vary more rapidly than the flat part of a cast.
    # Its weaker attenuation must lead into an already measured shadow.
    rim = place & ~(cv.erode(place.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0)
    fade = sample & steady_colour & (rim | (darker <= 10)) & layer_own.grow(core, 6)
    shadow[win] = core | fade
    total = support.size if whole_pixels is None else int(whole_pixels)
    # Isolated small seams can be excluded pixel by pixel. In a large patch
    # with mostly contradictory evidence, isolated matches cannot establish
    # a cast: they are often the flat parts of an object or a replacement lawn.
    if counts.size > 1:
        accepted = np.bincount(labels[dark & shadow[win]], minlength=counts.size)
        poor = (counts >= max(80, round(total * .003))) & (accepted < .46 * counts)
        inner = cv.erode(dark.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ink = (np.abs(source_grain - plate_grain * attenuation) > 6) & (np.abs(source_grain) > 1.15 * np.abs(plate_grain) + 2)
        interiors = np.bincount(labels[inner], minlength=counts.size)
        new_edges = np.bincount(labels[inner & ink], minlength=counts.size)
        poor |= (interiors >= 80) & (new_edges >= .085 * interiors)
        poor[0] = False
        shadow[win] &= ~poor[labels]
    # An edited surface can have scattered accidental matches. A cast with
    # an even hard or soft edge has continuous support between those samples.
    confirmed = shadow[win]
    if confirmed.any():
        joined = cv.morphologyEx(confirmed.astype(np.uint8), cv.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0
        patches, _ = ndimage.label(joined, structure=np.ones((3, 3), bool))
        areas = np.bincount(patches[joined])
        solid = np.bincount(patches[confirmed], minlength=areas.size)
        scattered = (areas >= max(96, round(total * .0002))) & (2 * solid < areas)
        confirmed &= ~scattered[patches]
    paint[win] = dark & ~shadow[win]
    return shadow, paint


def _estimate(src, below_vis, mask, regions, *, opacity, clean_plate, blocked, space, ceiling, plate_share):
    """Return a fitted Multiply layer, its stored transmission and any failure reason."""
    visible = below_vis > .01
    support = (mask > 0) & visible
    if not support.any():
        reason = "no_visible_receiver" if mask.any() else "empty_shadow_support"
        return None, None, reason
    rgb = _decode(src, space)
    walls = [vis > .5 for vis in regions] or [visible]
    losses, local = [], []
    if clean_plate is None:
        blocked = np.zeros_like(support) if blocked is None else blocked
        for wall in walls:
            if not (wall & support).any():
                continue
            samples, loss = _sample_receiver(rgb, wall, support, blocked, mask, opacity)
            if samples is not None and len(samples):
                losses.append(samples)
                local.append((wall, samples, loss))
        if not losses:
            return None, None, "no_lit_receiver_samples"
        # Nearby scene paint and dark texels contribute outliers to the ratio fit.
        fit = np.clip(np.median(np.concatenate(losses), axis=0), 0, .98)
        strength = float(fit @ LUMA)
        if strength < .025:
            return None, None, "no_measurable_attenuation"
        tint = np.broadcast_to(_encode(1 - fit, space), rgb.shape).copy()
        alpha = mask.copy()
        for wall, samples, measured in local:
            on = wall & support
            own = np.clip(np.median(samples, axis=0), 0, .98)
            if len(samples) >= 16 and own @ LUMA >= .025:
                tint[on] = _encode(1 - own, space)
            if not opacity:
                # A binary support may enclose a penumbra. Preserve a hard edge when the
                # boundary ratio agrees with the core, and retain low-frequency texture.
                loss = 1 - _decode(tint[on], space)
                numerator = np.sum(measured[on] * loss, axis=-1)
                alpha[on] = np.clip(numerator / np.maximum(np.sum(loss ** 2, axis=-1), 1e-6), 0, 1)
        loss = 1 - _decode(tint, space)
    else:
        lit = _decode(clean_plate, space)
        transmission = np.clip(rgb / np.maximum(lit, 1e-6), 0, 1)
        transmission = np.where(lit > 1e-6, transmission, 1)
        loss = 1 - transmission ** plate_share
        alpha = np.maximum(mask if opacity else 0, loss.max(axis=-1))
        alpha = np.ceil(alpha * 255) / 255
        tint = _encode(1 - loss / np.maximum(alpha[..., None], 1e-6), space)
        loss = 1 - _decode(tint, space)

    # Every drawable receiver must remain within gamut after undoing the stored Multiply.
    room = np.min((1 - ceiling) / np.maximum(loss, 1e-6), axis=-1)
    a8 = np.where(support & (loss.max(axis=-1) > 0),
                  np.minimum(np.rint(alpha * 255), np.floor(room * 255 + 1e-4)), 0)
    a8 = np.clip(a8, 0, 255).astype(np.uint8)
    if not a8.any():
        reason = "receiver_gamut_exhausted" if (loss[support] > 0).any() else "no_measurable_attenuation"
        return None, None, reason
    rgba = np.empty((*mask.shape, 4), np.uint8)
    rgba[..., :3] = tint
    rgba[..., 3] = a8
    return rgba, 1 - (a8[..., None] / 255) * loss, None


def estimate(src, below_vis, mask, under=(), regions=(), *, clean_plate=None, blocked=None,
             space="srgb", ceiling=None, plate_share=1, mask_kind="support"):
    """Fit a Multiply layer from support, or from opacity when explicitly requested."""
    if ceiling is None:
        ceiling = _decode(src, space)
    for layer in under:
        ceiling = np.maximum(ceiling, np.where(layer[..., 3:4] > 0, _decode(layer[..., :3], space), 0))
    mask = shadow_mask({"mask": mask, "mask_kind": mask_kind}, src.shape[:2])
    rgba, factor, _ = _estimate(
        src, below_vis, mask, regions, opacity=mask_kind == "opacity", clean_plate=clean_plate,
        blocked=blocked, space=space, ceiling=ceiling, plate_share=plate_share,
    )
    return rgba, factor


def _receivers(layers, row):
    """Return the Multiply plane and the normal layers beneath it."""
    explicit = row.get("receiver")
    if explicit is not None:
        receiver = next((l for l in layers.layers if l.name == explicit or l.extra.get("id") == explicit), None)
        if receiver is None or receiver.blend != "normal" or not receiver.visible:
            raise ValueError(f"unknown visible receiver {explicit!r}")
        z = receiver.z
        top = min((l.z for l in layers.layers if l.z > z), default=z + 1)
    else:
        receiver = None
        figures = [l.z for l in layers.layers if l.blend == "normal" and l.role in ("figure", "part")]
        top = min(figures, default=min((l.z for l in layers.layers if l.role != "background"), default=1.0))
    under = [l for l in layers.ordered() if l.blend == "normal" and l.visible and l.z < top]
    z = (under[-1].z + top) / 2 if under else top
    return z, under, receiver


def on_receivers(layers, rows):
    """Give each visible piece of a cast the draw order of its receiving surface."""
    visible = layers.visible_masks()
    receivers = [layer for layer in layers.ordered() if layer.visible and layer.blend == "normal" and layer.role == "background"]
    shape = (layers.height, layers.width)
    out = []
    for row in rows:
        row = {**row, "cast_id": row.get("cast_id", row["name"])}
        if row.get("receiver"):
            out.append(row)
            continue
        mask = shadow_mask(row, shape)
        pieces = [(layer.name, mask * (visible[layer.name] > .01)) for layer in receivers]
        pieces = [(name, part) for name, part in pieces if part.any()]
        for i, (name, part) in enumerate(pieces, 1):
            key = row["name"] if len(pieces) == 1 else f"{row['name'][:53]}_{i}"
            out.append({**row, "name": key, "receiver": name, "mask": part})
        if not pieces:
            out.append(row)  # Preserve the unresolved support in the report.
    return out


def attach_tree(layers, report, *, role="shadow", movement="auto"):
    """Record each separated layer at its receiver, linked to a known caster if present."""
    import layer_fields
    import layer_tree

    fact_map = {row["name"]: row for row in report}
    if layers.tree is None:
        layers.tree = {"schema": layer_tree.SCHEMA, "width": layers.width, "height": layers.height, "parts": []}
    parts = layer_tree.row_map(layers.tree)
    identities = {layer.extra.get("id"): layer.name for layer in layers.layers if layer.extra.get("id")}
    for layer in layers.ordered():
        if layer.name not in parts:
            kind = {"background": "scene", "figure": "character", "shadow": "shadow", "effect": "effect"}.get(layer.role, "object")
            parts[layer.name] = {"name": layer.name, "role": kind, "box": layer.bbox(), "parent": None}
            layers.tree["parts"].append(parts[layer.name])
    for name, fact in fact_map.items():
        layer = layers.get(name)
        caster = identities.get(fact.get("caster"), fact.get("caster"))
        receiver = fact.get("receiver")
        if layers.tree.get("parts") and receiver not in parts:
            receiver = None
        over = [n for n in fact["on"] if n in parts]
        if role == "effect":
            caster = None
        parts[name].update(role=role, of=caster if caster in parts else None, on=receiver, over=over, box=layer.bbox())
        if role == "shadow":
            parts[name]["shadow_move"] = movement
            parts[name]["cast_id"] = fact.get("cast_id", name)
        else:
            layer_fields.metadata(layer, {"name": name, "role": role, "blend": layer.blend, "facts": fact,
                                          "caster": parts[name]["of"], "receiver": receiver})
            if role == "reflection" and "mirror_line" in fact:
                parts[name]["mirror_line"] = fact["mirror_line"]
            if role == "reflection" and caster in parts and fact.get("reassigned_pixels"):
                cut = layers.get(caster)
                parts[caster].update(box=cut.bbox(), area=int(np.count_nonzero(cut.alpha)))
    if role == "shadow":
        layer_fields.shadow_fields(layers, report)


def poor_ground(clean, masks):
    """Names of the casts whose ground did not come back: a nearly black shadow keeps no colour that a division
    could restore, so the ground inside differs from the ground beside it."""
    lab = colour.srgb_to_lab(clean[..., :3], scale="byte")
    every = np.any(list(masks.values()), axis=0) if masks else None
    poor = []
    for name, mask in masks.items():
        reach = max(4, round(min(mask.shape) * .02))
        ring = ndimage.binary_dilation(mask, iterations=2 * reach) & ~ndimage.binary_dilation(
            every, iterations=_edge_width(mask.shape, 3))
        inside = mask & ndimage.binary_dilation(ring, iterations=2 * reach) & ndimage.binary_erosion(
            mask, iterations=_edge_width(mask.shape, 2))
        if inside.sum() < 50 or ring.sum() < 50:
            continue
        gap = np.median(lab[inside], axis=0) - np.median(lab[ring], axis=0)
        if np.linalg.norm(gap[1:]) > 10 or abs(gap[0]) > 14:
            poor.append(name)
    return poor


STILL_BLACK = .1     # share of a cast that may stay darker than nearly all ground beside it


def still_black(clean, mask):
    """True when a part of the cast kept no light at all, so dividing left a black patch in its ground."""
    lum = ndimage.gaussian_filter(colour.srgb_to_lab(clean[..., :3], scale="byte")[..., 0], 2)
    reach = max(4, round(min(mask.shape) * .02))
    ring = ndimage.binary_dilation(mask, iterations=reach) & ~ndimage.binary_dilation(
        mask, iterations=_edge_width(mask.shape, 3))
    return bool(ring.sum() >= 50 and (lum[mask] < np.quantile(lum[ring], .05)).mean() > STILL_BLACK)


def none_touches(supports, things, shape):
    """True when there are objects and no shadow lies at any of them."""
    things = [np.asarray(t) >= .5 for t in things]
    if not supports or not any(t.any() for t in things):
        return False
    near = ndimage.binary_dilation(np.any(things, axis=0), iterations=max(4, round(min(shape) * .03)))
    return not any((near & (shadow_mask(row, shape) > 0)).any() for row in supports)


SAME_TEXTURE = 2.2       # an added piece with more detail than this many times the shadow's own is a thing, not ground
TOO_LARGE = .3           # share of the canvas from which an addition is the ground itself


def _halves(values):
    """Level between the dark and the lit half of some log light."""
    level = float(values.mean())
    for _ in range(20):
        low, high = values[values < level], values[values >= level]
        if not low.size or not high.size:
            break
        middle = float(low.mean() + high.mean()) / 2
        if abs(middle - level) < 1e-3:
            break
        level = middle
    return level


_CROSS = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))


def _erode(mask, iterations=1):
    return cv.erode(np.asarray(mask, np.uint8), _CROSS, iterations=iterations, borderType=cv.BORDER_CONSTANT, borderValue=0) > 0


def _dilate(mask, iterations=1):
    return cv.dilate(np.asarray(mask, np.uint8), _CROSS, iterations=iterations, borderType=cv.BORDER_CONSTANT, borderValue=0) > 0


def _open(mask, iterations=1):
    m = cv.erode(np.asarray(mask, np.uint8), _CROSS, iterations=iterations, borderType=cv.BORDER_CONSTANT, borderValue=0)
    return cv.dilate(m, _CROSS, iterations=iterations, borderType=cv.BORDER_CONSTANT, borderValue=0) > 0


def _close(mask, iterations=1):
    m = cv.dilate(np.asarray(mask, np.uint8), _CROSS, iterations=iterations, borderType=cv.BORDER_CONSTANT, borderValue=0)
    return cv.erode(m, _CROSS, iterations=iterations, borderType=cv.BORDER_CONSTANT, borderValue=0) > 0


def more_shadow(source, support, things=()):
    """What a finder missed: (areas that belong to the shadow, areas of the shadow of things it left out, things,
    areas farther off that fit the shadow but are not taken).

    A shadow takes the same share of each colour channel from the ground everywhere. That share is learned where
    the found shadow meets lit ground, and nearby areas that lost the same share are added. For a thing without a
    shadow at its foot the share is learned from the dark and the lit ground around the foot. A piece with much
    more detail than the shadowed ground is a thing (third mask), such as steps at the foot of a tower."""
    rgb = _srgb_linear(source).astype(np.float32)
    side, shape = min(support.shape), support.shape
    named = np.zeros(shape, bool)
    for thing in things:
        thing = np.asarray(thing) >= .5
        if (thing & support).sum() <= .3 * support.sum() or not support.any():
            named |= thing
    ground = ~named & (_without_things(source, support, things) if support.any() else True)
    if source.shape[2] == 4:
        ground &= source[..., 3] == 255
    light = np.maximum(masked_blur(rgb, ground, max(1, side * .003)), .002)
    level = np.log(light @ LUMA)
    empty = np.zeros(shape, bool)
    found, foot, other, left = empty.copy(), empty.copy(), empty.copy(), empty.copy()
    far = ndimage.distance_transform_edt(~support) if support.any() else np.full(shape, np.inf)
    jobs = [(True, (far < side * .06) & ground, support, far < side * .12)] if support.any() else []
    labels, _ = ndimage.label(named)
    r_far = int(np.ceil(side * .12)) + 2
    r_near = side * .03
    r_zone = side * .12
    h_img, w_img = shape
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        by0, by1 = box[0].start, box[0].stop
        bx0, bx1 = box[1].start, box[1].stop
        if int((labels[box] == i).sum()) < .004 * side * side:
            continue
        wy0, wy1 = max(0, by0 - r_far), min(h_img, by1 + r_far)
        wx0, wx1 = max(0, bx0 - r_far), min(w_img, bx1 + r_far)
        win = (slice(wy0, wy1), slice(wx0, wx1))
        away_w = ndimage.distance_transform_edt(labels[win] != i)
        near_w = away_w < r_near
        if (near_w & support[win]).any():
            continue
        low_y = int(by0 + .6 * (by1 - by0))
        low_start = max(0, low_y - wy0)
        zone = np.zeros(shape, bool)
        reach = np.zeros(shape, bool)
        g_w = ground[win]
        z_w = (away_w < r_zone) & g_w
        r_w = near_w & g_w
        if low_start > 0:
            z_w[:low_start] = False
            r_w[:low_start] = False
        zone[win] = z_w
        reach[win] = r_w
        jobs.append((False, zone, None, reach))
    top_base = None
    top_cache = {}
    for known, zone, seed, reach in jobs:
        if known:       # nothing darker than the shadow itself teaches its share
            zone &= level > np.quantile(level[support], .02) - .3
        if zone.sum() < 200:
            continue
        cut = _halves(level[zone])
        dark = zone & (level < cut) & (seed if known else True)
        lit = zone & (level >= cut) & ~support
        if dark.sum() < 100 or lit.sum() < 100:
            continue
        ys_d = np.flatnonzero(dark.any(axis=1))
        xs_d = np.flatnonzero(dark[ys_d[0] : ys_d[-1] + 1].any(axis=0))
        r_lit = int(np.ceil(side * .08)) + 2
        dy0, dy1 = max(0, int(ys_d[0]) - r_lit), min(h_img, int(ys_d[-1]) + 1 + r_lit)
        dx0, dx1 = max(0, int(xs_d[0]) - r_lit), min(w_img, int(xs_d[-1]) + 1 + r_lit)
        dwin = (slice(dy0, dy1), slice(dx0, dx1))
        beside = np.zeros(shape, bool)
        beside[dwin] = dark[dwin] & (ndimage.distance_transform_edt(~lit[dwin]) < side * .08)
        beside = beside if beside.sum() >= 100 else dark
        sig_b = side * .05
        pad_b = int(np.ceil(4.0 * sig_b)) + 4
        ys_b = np.flatnonzero(beside.any(axis=1))
        xs_b = np.flatnonzero(beside[ys_b[0] : ys_b[-1] + 1].any(axis=0))
        by0_b, by1_b = max(0, int(ys_b[0]) - pad_b), min(h_img, int(ys_b[-1]) + 1 + pad_b)
        bx0_b, bx1_b = max(0, int(xs_b[0]) - pad_b), min(w_img, int(xs_b[-1]) + 1 + pad_b)
        bwin = (slice(by0_b, by1_b), slice(bx0_b, bx1_b))
        lit_blur_b = masked_blur(light[bwin], lit[bwin], sig_b)
        lost = np.log(light[bwin][beside[bwin]] / np.maximum(lit_blur_b[beside[bwin]], .002))
        share = np.median(lost, axis=0)
        total = float(share @ LUMA)
        if total > np.log(.8):
            continue
        spread = float(np.clip(2.5 * 1.48 * np.median(np.abs(lost - share), axis=0).max(), .12, .6))
        # The lit ground at every pixel: the light near it that is nearer to the brightest there than to a shadow.
        if known not in top_cache:
            if top_base is None:
                top_base = ndimage.gaussian_filter(np.where(ground, np.exp(level), 0), side * .004)
            top_cache[known] = ndimage.gaussian_filter(
                ndimage.maximum_filter(top_base, size=round(side * (.14 if known else .4)) | 1), side * .02
            )
        top = top_cache[known]
        open_ground = (level - np.log(np.maximum(top, .002)) > total * .55) & ground & ~support
        lost = np.log(light / np.maximum(masked_blur(light, open_ground, side * (.05 if known else .12)), .002))
        dim = lost @ LUMA
        hue = np.abs((lost - dim[..., None]) - (share - total)).max(axis=-1)
        surely = (dim < total * .7) & (dim > total - spread - .3) & (hue < spread) & ground
        maybe = (dim < total * .4) & (dim > total - spread - .8) & (hue < 1.5 * spread) & ground
        # The rim of something darker than the shadow blends through the shadow's own shade.
        darker = _open(dim < total - spread - .8)
        maybe &= ~_dilate(darker | ~ground, iterations=2) | support
        core = _open(surely & maybe, iterations=max(2, round(side * .003)))
        if not known and not (core & reach).any():
            continue
        parts, _ = ndimage.label(_open(maybe | support, iterations=2 if known else max(3, round(side * .008))))
        hit = np.unique(parts[core & reach])
        added = np.isin(parts, hit[hit > 0]) & ~support
        if known:       # apart from the shadow only a piece with some width counts, not the line along an edge
            own = np.isin(parts, np.unique(parts[support]))
            alone, _ = ndimage.label(added & ~own)
            wide = np.unique(alone[_open(added & ~own, iterations=max(2, round(side * .003)))])
            added &= own | np.isin(alone, wide[wide > 0])
        if not known:
            added = _close(added, iterations=max(3, round(side * .008))) & ground
            added = ndimage.binary_fill_holes(added) & ground
        if known:
            rest = np.isin(parts, np.setdiff1d(np.unique(parts[core & (far < side * .2)]), hit)) & ~support
            left |= _open(rest, iterations=max(4, round(side * .01)))
        if not added.any():
            continue
        if added.mean() > TOO_LARGE:
            left |= added
            continue
        if known:
            fine = np.log(np.maximum(rgb @ LUMA, .002))
            dim_area = _erode(support | added, iterations=2)      # the lit rim is no detail
            fine -= masked_blur(fine[..., None], dim_area, max(2, side * .01))[..., 0]
            inner = support & dim_area
            usual = fine[inner if inner.sum() >= 100 else support].std()
            pieces, _ = ndimage.label(_open(added, iterations=3))
            for i, box in enumerate(ndimage.find_objects(pieces), 1):
                piece = pieces == i
                look = piece & dim_area
                if look.sum() >= .0002 * side * side and fine[look].std() > SAME_TEXTURE * usual + .02:
                    whole = _dilate(piece, iterations=5) & added
                    other |= whole
            spoiled = np.unique(parts[other & ~own])       # an area apart from the shadow is one thing or none
            found |= added & ~other & ~(np.isin(parts, spoiled[spoiled > 0]) & ~own)
        else:
            foot |= added
    return found, foot & ~found, other, left & ~found & ~foot & ~other


def snug(source, thing):
    """The mask of a thing grown by the few pixels a finder left out along its edge: those nearer to the thing's own
    colour there than to the colour beside it. Pixels are never taken away."""
    solid = np.asarray(thing) >= .5
    side = min(solid.shape)
    reach = max(3, round(side * .005))
    core, beside = ndimage.binary_erosion(solid, iterations=2), ~ndimage.binary_dilation(solid, iterations=2 * reach)
    if not core.any() or not beside.any():
        return solid
    lab = colour.srgb_to_lab(source[..., :3], scale="byte").astype(np.float32)
    own, other = masked_blur(lab, core, side * .008), masked_blur(lab, beside, side * .012)
    band = ndimage.distance_transform_edt(~solid) <= reach
    more = band & (np.linalg.norm(own - other, axis=-1) > 10)
    more &= np.linalg.norm(lab - own, axis=-1) < .7 * np.linalg.norm(lab - other, axis=-1)
    grown = ndimage.binary_propagation(solid, mask=solid | more)
    # Narrow notches, such as grass in front of a hull, belong to the drawn edge; single spikes do not.
    notch = max(2, round(side * .006))
    wide = np.pad(grown, notch)
    closed = ndimage.binary_closing(wide, iterations=notch)[notch:-notch, notch:-notch] & (band | solid)
    return solid | ((ndimage.gaussian_filter(closed.astype(np.float32), max(1, side * .002)) > .5) & (band | solid))


def _edge_width(shape, at_1024):
    """Round a width specified as a share of the picture's longer side."""
    return max(1, round(max(shape) * at_1024 / 1024))


def seam(source, plate, area, things, *, fallback=None):
    """(plate, area) with the drawn edge of a thing kept where new ground meets it.

    A pixel on that edge is a blend of the thing and the shadow behind it. Only the shadow's part of the blend is
    exchanged for the new ground, so no dark line and no hard step stays."""
    solid = np.any([np.asarray(t) >= .5 for t in things] or [np.zeros(area.shape, bool)], axis=0)
    if not solid.any():
        return plate, area
    inside, outside = (_edge_width(area.shape, w) for w in (2, 3))
    deep, out = ndimage.distance_transform_edt(solid), ndimage.distance_transform_edt(~solid)
    ground = area & (out > outside)
    band = (deep <= inside) & (out <= outside) & ndimage.binary_dilation(ground, iterations=2 * outside)
    if not band.any() or not (deep > outside).any():
        if fallback is not None:
            fallback.append("insufficient_caster_edge_samples")
        return plate, area
    old, new = source[..., :3].astype(np.float32), plate[..., :3].astype(np.float32)
    dark = ground & ((new - old) @ LUMA > 8)         # the filled area reaches past the shadow onto lit ground
    if not dark.any():
        if fallback is not None:
            fallback.append("no_shadow_samples_at_caster_edge")
        return plate, area
    own = masked_blur(old, deep > inside, inside)
    shade = masked_blur(old, dark, inside)
    fresh = masked_blur(new, ground, .75 * inside)
    way = own - shade
    clear = np.linalg.norm(way, axis=-1) > 24           # apart enough to read the blend from the colour
    share = np.where(clear, ((old - shade) * way).sum(-1) / np.maximum((way ** 2).sum(-1), 1),
                     ndimage.gaussian_filter(solid.astype(np.float32), max(.5, inside / 2)))
    share = np.clip(np.where(solid, np.maximum(share, deep / (inside + 1)),
                            np.minimum(share, 1 - out / (outside + 1))), 0, 1)
    mixed = np.clip(old + (1 - share[..., None]) * (fresh - shade), 0, 255)
    # Ground beside the shadow's end is lit already: it is no blend with the shadow, and the new ground there is right.
    band &= (share < .98) & (np.linalg.norm(old - shade - share[..., None] * way, axis=-1) < 36)
    band &= ~solid | (np.linalg.norm(old - own, axis=-1) > 4)
    if not band.any():
        if fallback is not None:
            fallback.append("caster_edge_blend_not_measurable")
        return plate, area
    plate = plate.copy()
    plate[..., :3][band] = np.rint(mixed[band])
    return plate, area | band


def without_lit(source, support, things=()):
    """A deep shadow's mask without the lit ground a finder took along: areas inside it that are nearly as bright as
    the ground around it. A mask that is mostly such ground stays as it is."""
    side = min(support.shape)
    ground = np.ones(support.shape, bool)
    for thing in things:
        thing = np.asarray(thing) >= .5
        if (thing & support).sum() <= .3 * support.sum():
            ground &= ~thing
    if not support.any():
        return support
    ys_s = np.flatnonzero(support.any(axis=1))
    xs_s = np.flatnonzero(support[ys_s[0] : ys_s[-1] + 1].any(axis=0))
    r_ar = int(np.ceil(side * .06)) + 2
    h_img, w_img = support.shape
    wy0, wy1 = max(0, int(ys_s[0]) - r_ar), min(h_img, int(ys_s[-1]) + 1 + r_ar)
    wx0, wx1 = max(0, int(xs_s[0]) - r_ar), min(w_img, int(xs_s[-1]) + 1 + r_ar)
    win = (slice(wy0, wy1), slice(wx0, wx1))
    far_w = ndimage.distance_transform_edt(~support[win])
    around = np.zeros(support.shape, bool)
    around[win] = ground[win] & (far_w > 3) & (far_w < side * .06)
    if around.sum() < 200:
        return support
    sig_l = max(1, side * .003)
    sig_b = side * .05
    pad_w = int(np.ceil(4.0 * sig_b)) + int(np.ceil(4.0 * sig_l)) + 8
    sy0, sy1 = max(0, int(ys_s[0]) - pad_w), min(h_img, int(ys_s[-1]) + 1 + pad_w)
    sx0, sx1 = max(0, int(xs_s[0]) - pad_w), min(w_img, int(xs_s[-1]) + 1 + pad_w)
    # Include around's bbox so `lit` over `around` is evaluated identically.
    ay0, ay1 = min(sy0, wy0), max(sy1, wy1)
    ax0, ax1 = min(sx0, wx0), max(sx1, wx1)
    lwin = (slice(ay0, ay1), slice(ax0, ax1))
    luma_w = _srgb_linear(source[lwin]) @ LUMA[:, None]
    light_w = masked_blur(luma_w, ground[lwin], sig_l)[..., 0]
    level_w = np.log(np.maximum(light_w, .002))
    around_w = around[lwin]
    lit_w = around_w & (level_w >= _halves(level_w[around_w]))
    blur_w = masked_blur(np.maximum(light_w, .002)[..., None], lit_w, sig_b)[..., 0]
    lost_w = level_w - np.log(np.maximum(blur_w, .002))
    sup_w = support[lwin]
    usual = float(np.median(lost_w[sup_w]))
    if usual > np.log(.5):
        return support
    # Lit ground lost next to nothing: a lighter second shadow in the same mask is no lit ground.
    bright_w = _open(sup_w & (lost_w > max(.4 * usual, np.log(.8))), iterations=max(3, round(side * .006)))
    if not bright_w.any() or bright_w.sum() > .4 * sup_w.sum():
        return support
    bright_w = ndimage.binary_propagation(bright_w, mask=sup_w & (lost_w > max(.5 * usual, np.log(.75))))
    out = np.zeros(support.shape, bool)
    out[lwin] = _open(sup_w & ~bright_w, iterations=2)
    return out


def own_shadows(rows, things, direct=()):
    """(rows without the shade that belongs to the room, share of the canvas left alone).

    A shadow belongs to an object when it touches the object's foot, lies close to such a shadow, or lies in the same
    direction from the object. Where no shadow touches a foot, nothing tells them apart and all stay."""
    if not rows:
        return rows, 0
    shape = np.shape(rows[0]["mask"])
    side = min(shape)
    support = np.any([shadow_mask(row, shape) > 0 for row in rows], axis=0)
    near = max(4, round(side * .02))
    parts, _ = ndimage.label(ndimage.binary_dilation(support, iterations=max(2, near // 4)))
    own, ways = np.zeros(shape, bool), []
    for thing in things:
        thing = np.asarray(thing) >= .5
        if not .004 * side * side < thing.sum() < .5 * thing.size:
            continue
        # Every lower end that no other end beside it goes below is a foot: a table has one at each leg.
        end = np.where(thing.any(axis=0), shape[0] - 1 - np.argmax(thing[::-1], axis=0), -1)
        lowest = (end >= 0) & (end >= ndimage.maximum_filter1d(end, 2 * round(side * .1) + 1) - max(2, round(side * .012)))
        rows_of = np.arange(shape[0])[:, None]
        feet, count = ndimage.label(thing & lowest[None] & (rows_of > end[None] - side * .03))
        for i in range(1, count + 1):
            foot = feet == i
            if foot.sum() < near:
                continue
            # The strongest contact counts: the shade of a wall can brush a foot as well.
            beside = ndimage.binary_dilation(foot, iterations=near) & support & ~thing
            votes = np.bincount(parts[beside], minlength=2)
            votes[0] = 0
            if votes.max() < 2 * near:
                continue
            at = np.array([a.mean() for a in np.nonzero(foot)])
            for label in np.nonzero(votes > .3 * votes.max())[0]:
                mine = (parts == label) & support
                own |= mine
                way = np.array([a.mean() for a in np.nonzero(mine)]) - at
                ways.append((at, way / max(np.linalg.norm(way), 1)))
    if not own.any():
        return rows, 0
    # Only inferred growth needs corroboration. Leave the measured masks alone when growth was refused.
    guard = bool(direct) and any("added" in row for row in rows)
    at_foot = own.copy() if guard else None
    close = ndimage.binary_dilation(own, iterations=near)
    for label in np.setdiff1d(np.unique(parts[support]), np.unique(parts[own])):
        piece = (parts == label) & support
        middle = np.array([a.mean() for a in np.nonzero(piece)])
        if (piece & close).any() or any(np.dot(middle - at, way) > .8 * np.linalg.norm(middle - at) for at, way in ways):
            own |= piece
    # A passer-by can touch a whole street's shade. When SAM also identified a cast at
    # an object's foot, keep its connected extensions but leave separate surface shade alone.
    if guard:
        cast = np.any([mask >= .5 for mask in direct], axis=0)
        if (at_foot & cast).any():
            own &= np.isin(parts, np.unique(parts[own & cast]))
    kept = [{**row, "mask": np.where(own, row["mask"], 0).astype(np.float32)} for row in rows]
    return [row for row in kept if (row["mask"] > 0).any()], round(float((support & ~own).mean()), 4)


LEFT = .0005     # share of the canvas from which an area that fits the shadow and stays is worth a word


def complete(source, rows, things=()):
    """The rows of a finder with `more_shadow` added: (rows, things to keep, share of the canvas that fits the shadow
    and stays). An added area joins the nearest row; the shadow at a thing's foot becomes a row of its own."""
    shape = source.shape[:2]
    masks = [without_lit(source, shadow_mask(row, shape) > 0, things) for row in rows]
    rows = [{**row, "mask": mask.astype(np.float32)} for row, mask in zip(rows, masks)]
    support = np.any(masks, axis=0) if masks else np.zeros(shape, bool)
    found, foot, other, left = more_shadow(source, support, things)
    # In busy scenes a single patch of matching shade can grow through many unrelated objects.
    # If most of the proposed removal would be inferred, keep the measured mask and protect
    # the doubtful additions from the later ground reconstruction as well.
    extra = found | foot
    if support.any() and extra.sum() > support.sum():
        limited = [{**row, "growth_limited": True} for row in rows]
        return limited, [(other | extra).astype(np.float32)], round(float((left | extra).mean()), 4)
    rows = [dict(row) for row in rows]
    if found.any():
        near = np.argmin([ndimage.distance_transform_edt(~mask) for mask in masks], axis=0)
        for i, row in enumerate(rows):
            mine = found & (near == i)
            if mine.any():
                row.update(mask=(masks[i] | mine).astype(np.float32), added=round(float(mine.mean()), 4))
    if foot.any():
        names = {row["name"] for row in rows}
        name = next(f"cast_shadow_{i}" for i in range(1, len(rows) + 2) if f"cast_shadow_{i}" not in names)
        rows.append({"name": name, "role": "shadow", "mask": foot.astype(np.float32), "caster": None,
                     "source": "measured", "added": round(float(foot.mean()), 4)})
    return rows, [other.astype(np.float32)] if other.any() else [], round(float(left.mean()), 4)


FOREIGN = 10     # Lab distance from the shades between the shadow and the lit ground at which a pixel is something else


def _foreign(rgb, support):
    """Things beside a shadow: pixels outside it whose colour is neither the shadow, the lit ground nor between them.
    Thin lines, such as joints between tiles, belong to the ground."""
    side = min(support.shape)
    lab = colour.srgb_to_lab(np.clip(ndimage.gaussian_filter(rgb, (1, 1, 0)), 0, 1), scale="unit").astype(np.float32)
    far = ndimage.distance_transform_edt(~support)
    dark = masked_blur(lab, ndimage.binary_erosion(support, iterations=2), side * .03)
    ring = (far > side * .02) & (far < side * .08)
    if ring.any() and support.any():          # a dark thing beside the shadow is not lit ground
        ring &= lab[..., 0] > (np.median(lab[..., 0][ring]) + np.median(lab[..., 0][support])) / 2
    lit = masked_blur(lab, ring, side * .05)
    way = lit - dark
    along = np.clip(((lab - dark) * way).sum(-1) / np.maximum((way * way).sum(-1), 1), -.15, 1.3)
    off = np.linalg.norm(lab - (dark + along[..., None] * way), axis=-1)
    found = ndimage.binary_opening((off > FOREIGN) & ~support & (far < side * .1), iterations=2)
    core = ndimage.binary_erosion(found, iterations=max(3, round(side * .007)))
    return ndimage.binary_dilation(ndimage.binary_propagation(core, mask=found), iterations=3) & ~support


def _without_things(source, support, things):
    """Pixels that belong to no object: the masks in `things`, or where none of them touches the shadow, whatever
    does not have the ground's colour (`_foreign`)."""
    free, touched = np.ones(support.shape, bool), False
    near = ndimage.binary_dilation(support, iterations=max(4, round(min(support.shape) * .02)))
    for thing in things:
        thing = np.asarray(thing) >= .5
        if (thing & support).sum() <= .3 * support.sum():
            free &= ~thing
            touched |= bool((thing & near).any())
    return free if touched else free & ~_foreign(source[..., :3].astype(np.float32) / 255, support)


REDRAW_FROM = 3.0    # `edge_left` of rebuilt ground from which it is drawn: rebuilt ground keeps the joints and stones that
#                      the shadow still shows, a drawing always invents others
EDGE = 3.0       # `edge_left` from which the ground is built again
SHOWS = np.array([2, 2, 2, 5]), np.array([1.3, 1.3, 1.3, 2])     # a trace shows above this step (L, a, b, grain), and
#                  above this many times the step that five sixths of the ground beside it stay under


def edge_left(clean, support, free):
    """The size of `trace`."""
    return trace(clean, support, free)[0]


LINE = 3         # Lab steps by which a line along the old outline must exceed the lines the ground has elsewhere


def outline_drawn(light, signed, free, block):
    """How much stronger a thin line runs along the outline (`signed` distance 0) than the ground has lines farther out:
    a drawing likes to turn the old edge into a crack or a kerb. Lab units, 0 when there is none."""
    side = min(light.shape)
    unit = max(1, side * .001)
    zone = (np.abs(signed) < 72 * unit) & free
    if not zone.any():
        return 0.0
    at, value = (signed[zone] - np.sign(signed[zone]) / 2) / unit, light[zone]      # no gap at the outline itself
    ys, xs = np.nonzero(zone)
    key = (ys // block) * (light.shape[1] // block + 1) + xs // block
    size = int(key.max()) + 1

    def mean(low, high):
        take = (at > low) & (at < high)
        many = np.bincount(key[take], minlength=size)
        return np.bincount(key[take], value[take], size) / np.maximum(many, 1), many > block

    def ridge(middle):
        best = np.full(size, np.nan)
        for shift in range(-8, 9, 2):
            here = middle + shift
            (line, a), (inner, b), (outer, c) = mean(here - 1.6, here + 1.6), mean(here - 9, here - 4), mean(here + 4, here + 9)
            height = np.maximum(np.maximum(np.minimum(inner, outer) - line, line - np.maximum(inner, outer)), 0)
            best = np.fmax(best, np.where(a & b & c, height, np.nan))
        return best[~np.isnan(best)]

    old, usual = ridge(0), [r for r in map(ridge, (22, 32, 42, 52)) if r.size >= 4]
    if old.size < 4 or not usual:
        return 0.0
    return max(0.0, float(np.quantile(old, .84) - max(np.quantile(r, .84) for r in usual)))


def trace(clean, support, free):
    """(size, whether it shows) of what is left of a removed shadow; it shows where it exceeds what the ground beside
    it varies by itself, so a pattern is no trace.

    How strongly a removed shadow still shows, in Lab units. The larger of two: the median step in colour or in
    grain from just inside its outline to just outside, less the step ground beside it has anyway; and how far the
    ground inside differs from the ground around it, less what that ground differs from itself. A line along the outline
    counts as well (`outline_drawn`). (None, False) when too little of the outline lies on ground."""
    side = min(support.shape)
    lab = colour.srgb_to_lab(clean[..., :3], scale="byte").astype(np.float32)
    fine = lab[..., 0] - ndimage.gaussian_filter(lab[..., 0], 2)
    grain = 6 * np.log2(np.sqrt(np.maximum(ndimage.gaussian_filter(fine ** 2, 4), 0)) + .7)
    seen = np.dstack([lab, grain])
    signed = np.where(support, -ndimage.distance_transform_edt(support), ndimage.distance_transform_edt(~support))
    gap, band, block = side * .004, side * .02, max(8, round(side * .06))
    h, w = support.shape
    key = (np.arange(h) // block)[:, None] * (w // block + 1) + (np.arange(w) // block)[None]
    size = int(key.max()) + 1

    def step(inner, outer):
        """Median size of the step between two bands over blocks along the outline, and what a sixth of them exceed."""
        a, b = ((signed > lo) & (signed < hi) & free for lo, hi in (inner, outer))
        many = np.bincount(key[a], minlength=size), np.bincount(key[b], minlength=size)
        ok = (many[0] > block) & (many[1] > block)
        if ok.sum() < 4:
            return None
        gaps = [(np.bincount(key[a], c[a], size) / np.maximum(many[0], 1)
                 - np.bincount(key[b], c[b], size) / np.maximum(many[1], 1))[ok] for c in np.moveaxis(seen, -1, 0)]
        return np.quantile(np.abs(gaps), (.5, .84), axis=1)

    outside = (gap, gap + band)
    steps = [step((-gap - (i + 1) * band, -gap - i * band), outside) for i in range(3)]
    usual = step((gap + 2 * band, gap + 3 * band), (gap + 3 * band, gap + 4 * band))
    steps = [s[0] for s in steps if s is not None]
    if not steps:
        return None, False
    most = np.max(steps, axis=0)
    own, wide = (0, 0) if usual is None else usual
    left, shows = float(np.max(most - own)), bool((most > np.maximum(SHOWS[0], SHOWS[1] * wide)).any())
    around = (signed > gap) & (signed < 4 * band) & free
    if around.any():
        away = np.abs(seen - masked_blur(seen, around, side * .1))

        def spread(area):
            """Difference that a sixth of the blocks in an area exceed."""
            many = np.bincount(key[area], minlength=size)
            ok = many > block * 4
            if ok.sum() < 4:
                return None
            return np.stack([np.quantile((np.bincount(key[area], c[area], size) / np.maximum(many, 1))[ok], .84)
                             for c in np.moveaxis(away, -1, 0)])
        inside, usual = spread(support & free), spread(around)
        if inside is not None and usual is not None:
            left = max(left, float(np.max(inside - 1.5 * usual)))
            shows |= bool((inside - 1.5 * usual > SHOWS[0] + 1).any())
    line = outline_drawn(lab[..., 0], signed, free, max(8, round(side * .047)))
    if line > LINE:
        left, shows = max(left, line), True
    return round(max(left, 0), 1), shows


UNLIKE = {"tone": (4, 2), "grain": (4, 1.5), "colour": (1.8, 1.25)}   # Lab units by which new ground must differ from
#           the lit ground beside it, and how many times that ground's own spread, before a word is said


def unlike(clean, support, free):
    """In what the ground under a removed shadow does not match the lit ground beside it, {what: Lab units}.

    `tone` is the mean colour, `grain` the contrast of its brightness and `colour` the contrast of its hues (grey stones
    among coloured ones). Each is taken per block, so the lit blocks tell how much that ground varies by itself. What an
    outline shows is the matter of `trace`."""
    side, (h, w) = min(support.shape), support.shape
    lab = colour.srgb_to_lab(clean[..., :3], scale="byte").astype(np.float32)
    away, gap = ndimage.distance_transform_edt(~support), side * .008
    ring = (away > gap) & (away < side * .09) & free
    inside = (ndimage.distance_transform_edt(support) > gap) & free
    if not ring.any() or not inside.any():
        return {}
    fine, wide = side * .0015, side * .012
    band = ndimage.gaussian_filter(lab, (fine, fine, 0)) - ndimage.gaussian_filter(lab, (wide, wide, 0))
    off = lab - masked_blur(lab, ring, side * .06)
    block = max(8, round(side * .047))
    key = (np.arange(h) // block)[:, None] * (w // block + 1) + (np.arange(w) // block)[None]
    size = int(key.max()) + 1

    def blocks(area):
        many = np.bincount(key[area], minlength=size)
        ok = many > block * block * .4
        mean = [np.bincount(key[area], v[area], size)[ok] / many[ok] for v in
                (*np.moveaxis(off, -1, 0), band[..., 0] ** 2, (band[..., 1:] ** 2).sum(axis=-1))]
        return np.stack(mean[:3]), np.sqrt(mean[3]), np.sqrt(mean[4])

    new, lit = blocks(inside), blocks(ring)
    if new[1].size < 3 or lit[1].size < 6:
        return {}
    found = {"tone": (np.linalg.norm(np.median(new[0], axis=1) - np.median(lit[0], axis=1)),
                      np.linalg.norm(np.std(lit[0], axis=1)))}
    for name, a, b in (("grain", new[1], lit[1]), ("colour", new[2], lit[2])):
        low, middle, high = np.quantile(b, (.16, .5, .84))
        gap = float(np.median(a) - middle)
        found[name] = abs(gap), middle - low if gap < 0 else high - middle
    return {name: round(float(size), 1) for name, (size, own) in found.items()
            if size > UNLIKE[name][0] and size > UNLIKE[name][1] * own}


def _outlines(source, supports, things):
    """(name, mask, ground to compare) of every support that has an outline; one given as an opacity has none."""
    shape = source.shape[:2]
    masks = {row["name"]: shadow_mask(row, shape) > 0 for row in supports if row.get("mask_kind") != "opacity"}
    every = np.any(list(masks.values()), axis=0) if masks else None
    for name, mask in masks.items():
        if not mask.any():
            continue
        free = ndimage.binary_erosion(_without_things(source, mask, things),
                                     iterations=_edge_width(shape, 3), border_value=1) & (mask | ~every)
        if source.shape[2] == 4:
            free &= source[..., 3] == 255
        yield name, mask, free


def lost_detail(source, clean, support):
    """Count strong interior edges erased when lifting the shadow, excluding its boundary."""
    inside = ndimage.binary_erosion(support, iterations=_edge_width(support.shape, 3))
    if not inside.any():
        return 0

    def contrast(image):
        light = image[..., :3].astype(np.float32) @ LUMA
        size = 2 * _edge_width(support.shape, 1) + 1
        return ndimage.maximum_filter(light, size) - ndimage.minimum_filter(light, size)

    before = contrast(source)
    lost = inside & (before >= 32) & (contrast(clean) < before / 4)
    return int(lost.sum()) if lost.sum() >= max(16, .01 * inside.sum()) else 0


def edges_left(source, clean, supports, things=()):
    """{support name: `trace`} for outlines given as supports."""
    return {name: trace(clean, mask, free) for name, mask, free in _outlines(source, supports, things)}


def grounds_unlike(source, clean, supports, things=()):
    """{support name: `unlike`} for outlines given as supports."""
    return {name: unlike(clean, mask, free) for name, mask, free in _outlines(source, supports, things)}


def _grown(rgb, support, free):
    """The support with the touching pixels that are as dark as it: a mask that stops short leaves a dark rim."""
    reach = max(4, round(min(support.shape) * .03))
    lum = ndimage.gaussian_filter(rgb @ LUMA, 2)
    outside = ~ndimage.binary_dilation(support, iterations=max(3, reach // 4)) & free
    dark = masked_blur(lum[..., None], support, reach)[..., 0]
    lit = masked_blur(lum[..., None], outside, 2 * reach)[..., 0]
    near = ndimage.distance_transform_edt(~support) <= reach
    more = (lum < dark + .35 * (lit - dark)) & (lit - dark > .03) & near & free
    return ndimage.binary_opening(ndimage.binary_propagation(support, mask=support | more)) | support


def _lit_ground(rgb, wide, free, side):
    """Pixels around a shadow that look like the ground it lies on; things on that ground are left out."""
    away = ndimage.distance_transform_edt(~wide)
    ring = (away > 0) & (away <= side * .06) & free
    if ring.sum() < 50:
        return None
    lab = colour.srgb_to_lab(np.clip(ndimage.gaussian_filter(rgb, (side * .004, side * .004, 0)), 0, 1), scale="unit")
    centre = np.median(lab[ring], axis=0)
    spread = np.median(np.abs(lab[ring] - centre), axis=0) * 1.48 + 2
    like = (away > 0) & (away <= side * .35) & free & (np.abs((lab - centre) / spread).max(axis=-1) < 3)
    like = ndimage.binary_opening(like, iterations=_edge_width(wide.shape, 2))
    return like if like.sum() >= 50 else None


def _ground_texture(ratio, wide, like, side, seed=0):
    """Overlapping patches of the lit ground's detail laid over the shadow, each chosen to fit its neighbours."""
    h, w = like.shape
    size = min(max(24, round(side * .06)), h, w)
    lap = size // 3
    # A patch may be used from every corner where the whole square is lit ground.
    full = ndimage.minimum_filter(like.astype(np.uint8), size=size, origin=-(size // 2), mode="constant") > 0
    full[h - size + 1:] = False
    full[:, w - size + 1:] = False
    corners = np.argwhere(full)
    if len(corners) < 20:
        return None
    rng = np.random.default_rng(seed)
    ramp = np.clip(np.minimum(np.arange(size) + 1, size - np.arange(size)) / lap, 0, 1).astype(np.float32)
    window = np.outer(ramp, ramp)
    out, weight = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    ys, xs = np.nonzero(wide)
    for top in range(max(0, ys.min() - lap), ys.max() + 1, size - lap):
        for left in range(max(0, xs.min() - lap), xs.max() + 1, size - lap):
            y, x = min(top, h - size), min(left, w - size)
            at = np.s_[y:y + size, x:x + size]
            if not wide[at].any():
                continue
            # Perspective: ground at the same height in the picture has the same grain.
            odds = np.exp(-((corners[:, 0] - y) / (side * .05)) ** 2 - ((corners[:, 1] - x) / (side * .4)) ** 2) + 1e-9
            have = weight[at] > 0
            now = out[at] / np.maximum(weight[at], 1e-4)[..., None]
            best = None
            for cy, cx in corners[rng.choice(len(corners), 24, p=odds / odds.sum())]:
                patch = ratio[cy:cy + size, cx:cx + size]
                miss = ((patch - now)[have] ** 2).mean() if have.any() else 0
                if best is None or miss < best[0]:
                    best = miss, patch
            out[at] += best[1] * window[..., None]
            weight[at] += window
    return np.where(weight[..., None] > 0, out / np.maximum(weight, 1e-4)[..., None], 1)


OWN_DETAIL = (8 / 255, 24 / 255)     # a shadow this dark has lost its own detail (left) or still holds it (right)


def rebuild_ground(source, support, free):
    """(picture with the ground under `support` built again, the support it used), or None without lit ground.

    The colour continues from the lit ground around the shadow. The detail is the shadow's own where it is
    bright enough to hold any, and copied from that ground where it is black. Pixels outside `free` stay."""
    rgb = source[..., :3].astype(np.float32) / 255
    side = min(support.shape)
    support = _grown(rgb, support & free, free)
    wide = ndimage.binary_dilation(support, iterations=max(3, round(side * .006))) & free
    like = _lit_ground(rgb, wide, free, side) if wide.any() else None
    if like is None:
        return None
    grain = side * .012
    ratio = np.where(like[..., None], rgb / np.maximum(masked_blur(rgb, like, grain), .02), 1)
    copied = _ground_texture(ratio, wide, like, side)
    # Near its edge a shadow mixes with lit ground, so only the deep part shows its own detail.
    depth = ndimage.distance_transform_edt(support)
    level = masked_blur(rgb, depth > grain / 2, grain)
    # The shadow's own detail is brightness only and at most as strong as that of the lit ground, its bright and its dark
    # side each by itself (sunlit asphalt has dark pits, not white stones): more of it is noise that the dark raised, or
    # the shape of the shadow itself.
    lit = np.log(np.clip(ratio[like] @ LUMA, .25, 4))
    own = np.log(np.clip((rgb @ LUMA) / np.maximum(level @ LUMA, .02), .25, 4))
    deep = depth > grain
    if deep.sum() >= 50:
        ranks = np.linspace(.005, .995, 100)
        like_lit = np.interp(own, np.maximum.accumulate(np.quantile(own[deep], ranks) + 1e-6 * np.arange(100)),
                             np.quantile(lit, ranks))
        own = np.where(own > 0, np.clip(like_lit, 0, np.maximum(own, 0)), np.clip(like_lit, np.minimum(own, 0), 0))
    own = np.clip(own, *np.quantile(lit, (.01, .99)))
    # The hues of the grain: how they go with its brightness is learned from the lit ground (sunlit faces warm, the
    # rest cold); the shadow's own hues are added, raised to the strength they have in the light.
    def hues(log):
        return log - (log @ LUMA)[..., None]

    tint = hues(np.log(np.clip(ratio[like], .25, 4)))
    slope = (tint * (lit - lit.mean())[:, None]).mean(axis=0) / max(lit.var(), 1e-4)
    rest = hues(np.log(np.clip(ndimage.gaussian_filter(rgb, (1, 1, 0)) / np.maximum(level, .02), .25, 4)))
    if deep.sum() >= 50:
        there = rest[deep]
        rest = rest - np.median(there, axis=0)
        # Along the lit ground's own axes of colour, each at its own strength: warm to cold there is no pink to green here.
        power, axes = np.linalg.eigh(np.cov((tint - slope * (lit - lit.mean())[:, None]).T))
        gain = np.sqrt(np.maximum(power, 0)) / np.maximum((there @ axes).std(axis=0), 1e-3)
        rest = (rest @ axes) * np.minimum(gain, 2.5) @ axes.T
        rest = np.clip(rest, *np.quantile(tint, (.01, .99), axis=0))
    else:
        rest = np.zeros_like(rgb)
    own = np.exp(own[..., None] * (1 + slope) + rest)
    low, high = OWN_DETAIL
    keep = np.clip(((level @ LUMA) - low) / (high - low), 0, 1) * np.clip(depth / grain - 1, 0, 1)
    detail = keep[..., None] * own + (1 - keep[..., None]) * (1 if copied is None else copied)
    ground = np.clip(_continued(rgb, like, (side * .012, side * .03, side * .07, side * .2)) * detail, 0, 1)
    soft = max(2, side * .004)
    edge = ndimage.gaussian_filter(ndimage.binary_dilation(support, iterations=max(2, round(soft))).astype(np.float32), soft)
    edge = (np.clip(edge * 1.3, 0, 1) * wide)[..., None]
    plate = source.copy()
    ground = np.where((ground @ LUMA > rgb @ LUMA)[..., None], ground, rgb)      # never darker than it was
    plate[..., :3] = np.rint(255 * (rgb + (ground - rgb) * edge))
    return plate, wide


def drawn_thing(picture, area, free):
    """Share of the canvas a drawing filled with colours that the ground around `area` does not have: an object."""
    from scipy.spatial import cKDTree

    side = min(area.shape)
    lab = colour.srgb_to_lab(picture[..., :3], scale="byte").astype(np.float32)
    lab = ndimage.gaussian_filter(lab, (side * .003, side * .003, 0))
    away = ndimage.distance_transform_edt(~area)
    around = lab[(away > 2) & (away < side * .25) & free]
    if len(around) < 200:
        return 0.0
    around = around[np.random.default_rng(0).choice(len(around), min(len(around), 6000), replace=False)]
    strange = np.zeros(area.shape, bool)
    strange[area] = cKDTree(around).query(lab[area], k=3)[0][:, -1] > STRANGE
    return float(ndimage.binary_opening(strange, iterations=2).mean())


STRANGE = 7      # Lab distance to every colour of the ground around at which a drawn pixel is no ground
DREW_THING = .00055       # `drawn_thing` from which a drawing is thrown away


def redrawn_ground(source, clean, support, free, redraw, *, fallback=None):
    """(clean picture with the ground under `support` drawn again, the area it covers), or None without a drawing.

    `redraw(picture, area)` gets the brightened picture and returns it with the area drawn, or None if it
    cannot. The drawing fades in at the rim. Pixels outside `free` stay."""
    rgb = source[..., :3].astype(np.float32) / 255
    side = min(support.shape)
    grown = _grown(rgb, support & free, free)
    area = ndimage.binary_dilation(grown, iterations=max(6, round(side * .015))) & free
    if not area.any():
        if fallback is not None:
            fallback.append("no_receiver_area_to_redraw")
        return None
    start = clean[..., :3].astype(np.float32) / 255
    drawn = redraw(clean[..., :3], area)
    if drawn is None:
        if fallback is not None:
            fallback.append("redraw_returned_no_image")
        return None
    drawn = np.asarray(drawn)[..., :3].astype(np.float32) / 255
    if drawn.shape != start.shape:
        raise ValueError("the redrawn ground must keep the size of the picture")
    soft = max(2, side * .004)
    edge = np.clip(ndimage.distance_transform_edt(area | ~free) / (2 * soft), 0, 1) * area
    plate = clean.copy()
    plate[..., :3] = np.rint(255 * np.clip(start + (drawn - start) * edge[..., None], 0, 1))
    return plate, area


def split(layers, source, shadow_rows, *, mode="layer", clean_plate=None, unresolved=None, things=(), redraw=None,
          redraw_from=None):
    """Undo cast shadows in-place, optionally retaining one Multiply layer per caster row.

    Where dividing a deep shadow out does not bring the ground back (`poor_ground`), or the outline still shows
    (`edge_left`), the ground is built again from the lit ground around it (`rebuild_ground`). `things` are masks of objects that must not change then.
    `redraw`, a drawing function, draws the ground under every cast again after that (`redrawn_ground`). With
    `redraw_from` it does so only where `edge_left` is at least that, and the drawing stays only if less shows then.
    A drawing with an object in it (`drawn_thing`) is made once more and then dropped (`drew_object` in the report)."""
    before = list(layers.layers), {l.name: (l.rgba, l.z) for l in layers.layers}
    missing = []
    out, report = _split(layers, source, shadow_rows, mode=mode, clean_plate=clean_plate, unresolved=missing)
    if clean_plate is None and report:
        source = np.asarray(source)
        clean = _without_shadows(out).composite()
        shape = source.shape[:2]
        # Rows without an effect carry no name in the report, so match casts by name. A cast whose layer got another
        # name, because a picture layer has its own already, keeps it in support_name.
        masks = {row["name"]: shadow_mask(row, shape) > 0 for row in shadow_rows
                 if row["name"] in {_cast_name(r) for r in report}}
        soft = {row["name"] for row in shadow_rows if row.get("mask_kind") == "opacity"}
        poor = [n for n in poor_ground(clean, masks) if n not in soft and _light_left(source, masks, n) < DEEP]
        drew_objects = set()
        fallbacks = {name: [] for name in masks}
        plate, rows, fixed, drawn = clean.copy(), list(shadow_rows), [], []

        def restart():
            layers.layers = before[0]
            for l in layers.layers:
                l.rgba, l.z = before[1][l.name]
            missing.clear()
            return _split(layers, source, rows, mode=mode, clean_plate=plate, unresolved=missing)

        # A deep shadow that did not come back is built again. So is one whose outline still shows, where that helps.
        shown = {}
        for name in masks:
            if name not in soft and name not in poor:
                near = _without_things(source, masks[name], things) & ~np.any(
                    [m for n, m in masks.items() if n != name] or [np.zeros(shape, bool)], axis=0)
                left = edge_left(clean, masks[name], near)
                if left is None:
                    fallbacks[name].append("outline_measurement_has_no_free_receiver_samples")
                if left is not None and left >= EDGE:
                    shown[name] = left, near
        if poor or shown or redraw is not None:
            union = np.any(list(masks.values()), axis=0)
            vis = _without_shadows(out).visible_masks()
            free = np.isclose(sum((vis[l.name] for l in before[0] if l.blend == "normal" and l.role not in
                                   ("figure", "part", "element")), np.zeros(shape)), 1)
            if source.shape[2] == 4:
                free &= source[..., 3] == 255
            free &= _without_things(source, union, things)
            for name in [*poor, *shown]:
                others = np.any([m for n, m in masks.items() if n != name] or [np.zeros(shape, bool)], axis=0)
                built = rebuild_ground(source, masks[name], free & ~others)
                if built is None:
                    fallbacks[name].append("rebuild_has_no_lit_receiver_samples")
                    continue
                if name in shown and (edge_left(built[0], masks[name], shown[name][1]) or 0) >= shown[name][0]:
                    fallbacks[name].append("rebuild_did_not_reduce_outline")
                    continue
                plate[built[1]] = built[0][built[1]]
                rows = [{**r, "mask": built[1].astype(np.float32), "mask_kind": "support"} if r["name"] == name else r
                        for r in rows]
                fixed.append(name)
        if redraw is not None:
            names = [n for n in masks if n not in soft]
            support = np.any([masks[n] for n in names] or [np.zeros(shape, bool)], axis=0)
            free_here = _without_things(source, support, things) & free if support.any() else free
            redraw_fallback = []
            before_it = None
            if redraw_from is not None and support.any():
                before_it = edge_left(plate, support, free_here)
                if before_it is None:
                    redraw_fallback.append("redraw_gate_has_no_free_receiver_samples")
                    before_it = 0
            made, drew = None, False
            if support.any() and (before_it is None or before_it >= redraw_from):
                for _ in range(2):      # the drawing function takes another seed the second time
                    made = redrawn_ground(source, plate, support, free, redraw, fallback=redraw_fallback)
                    drew = made is not None and drawn_thing(*made, free_here) >= DREW_THING
                    if not drew:
                        break
                    redraw_fallback.append("redraw_contained_an_object")
                    made = None
                if made is not None and before_it is not None and (edge_left(made[0], support, free_here) or 0) >= before_it:
                    redraw_fallback.append("redraw_did_not_reduce_outline")
                    made = None
            for name in names:
                fallbacks[name].extend(redraw_fallback)
            if made is not None:
                plate, area = made
                # Every pixel of the area belongs to the nearest cast.
                near = np.argmin([ndimage.distance_transform_edt(~masks[n]) for n in names], axis=0)
                rows = [{**r, "mask": (area & (near == names.index(r["name"]))).astype(np.float32),
                         "mask_kind": "support"} if r["name"] in names else r for r in rows]
                drawn = names
            if drew:
                drew_objects.update(names)
        if fixed or drawn:
            made = np.any([shadow_mask(r, shape) > 0 for r in rows if r["name"] in {*fixed, *drawn}], axis=0)
            seam_fallback = []
            plate, whole = seam(source, plate, made, things, fallback=seam_fallback)
            for name in {*fixed, *drawn}:
                fallbacks[name].extend(seam_fallback)
            if (rim := whole & ~made).any():
                names = [r["name"] for r in rows if r["name"] in {*fixed, *drawn}]
                near = np.argmin([ndimage.distance_transform_edt(shadow_mask(r, shape) <= 0) for r in rows
                                  if r["name"] in names], axis=0)
                rows = [{**r, "mask": ((shadow_mask(r, shape) > 0) | (rim & (near == names.index(r["name"])))).astype(
                    np.float32)} if r["name"] in names else r for r in rows]
            out, report = restart()
            for row in report:
                row["rebuilt"] = _cast_name(row) in fixed
                row["redrawn"] = _cast_name(row) in drawn
        for row in report:
            if _cast_name(row) in drew_objects:
                row["drew_object"] = True
        for row in [*report, *missing]:
            if messages := fallbacks.get(_cast_name(row)):
                row["fallbacks"] = messages
    if unresolved is not None:
        unresolved.extend(missing)
    return out, report


DEEP = .45      # a cast that keeps less of the light than this may be built again; a lighter one still holds its ground


def _cast_name(row):
    return row.get("support_name", row["name"])


def _light_left(source, masks, name):
    lum = source[..., :3] @ LUMA
    reach = max(4, round(min(lum.shape) * .02))
    rim = _edge_width(lum.shape, 3)
    every = ndimage.binary_dilation(np.any(list(masks.values()), axis=0), iterations=rim)
    ring = ndimage.binary_dilation(masks[name], iterations=reach + rim) & ~every
    return float(np.median(lum[masks[name]]) / max(np.median(lum[ring]), 1)) if ring.any() else 1.0


def _without_shadows(layers):
    bare = layers.copy()
    bare.layers = [l for l in layers.layers if l.role != "shadow"]
    return bare


def _split(layers, source, shadow_rows, *, mode="layer", clean_plate=None, unresolved=None):
    if mode not in MODES:
        raise ValueError(f"shadows must be one of {MODES}")
    src = np.asarray(source)
    shape = (layers.height, layers.width)
    if src.shape[:2] != shape or (clean_plate is not None and clean_plate.shape[:2] != shape):
        raise ValueError("source, clean plate and layer set must match the canvas")
    if not shadow_rows:
        return layers, []
    rgb = src[..., :3]
    vis = layers.visible_masks()
    # Multiply adds coverage outside an opaque receiver. Keep transparent pixels source-locked.
    coverage = sum((vis[l.name] for l in layers.layers if l.blend == "normal"), np.zeros(shape))
    opaque = np.isclose(coverage, 1)
    if src.shape[2] == 4:
        opaque &= src[..., 3] == 255
    masks = [shadow_mask(row, shape) for row in shadow_rows]
    if clean_plate is not None:
        for row, mask in zip(shadow_rows, masks, strict=True):
            if row.get("measured_shadow") or row.get("mask_kind") == "opacity":
                continue
            paper, foreign = shadow_evidence(rgb, clean_plate, mask > 0)
            if foreign.any() and unresolved is not None:
                unresolved.append({"name": row["name"], "reason": "paint_outside_shadow", "pixels": int(foreign.sum())})
            mask *= paper
    occupancy = np.sum([mask > 0 for mask in masks], axis=0)
    if clean_plate is not None:
        total_density = np.maximum(np.sum(masks, axis=0), 1e-6)
    restored = {}
    report = []
    dimmed = np.ones((*shape, 3), np.float32)
    for row, mask in zip(shadow_rows, masks, strict=True):
        z, under, receiver_layer = _receivers(layers, row)
        if not under:
            if unresolved is not None:
                unresolved.append({"name": row["name"], "reason": "no_visible_receiver"})
            continue
        below = np.sum([vis[l.name] for l in under], axis=0)
        # The composite underneath the Multiply must be opaque even at an occluder's antialiased edge.
        coverage = 1 - np.prod([1 - l.alpha / 255.0 * l.opacity for l in under], axis=0)
        below *= opaque & np.isclose(coverage, 1)
        if receiver_layer is not None:
            below *= vis[receiver_layer.name] > .01
        cap = np.zeros((*shape, 3), np.float32)
        for l in under:
            if l.name not in restored:
                restored[l.name] = _decode(l.rgba[..., :3], layers.space)
            cap = np.maximum(cap, np.where(l.alpha[..., None] > 0, restored[l.name], 0))
        rgba, factor, reason = _estimate(
            rgb, below, mask, [vis[l.name] for l in under], opacity=row.get("mask_kind") == "opacity",
            clean_plate=clean_plate[..., :3] if clean_plate is not None else None,
            blocked=occupancy > (mask > 0), space=layers.space, ceiling=cap,
            plate_share=(mask / total_density)[..., None] if clean_plate is not None else 1,
        )
        if rgba is None:
            if unresolved is not None:
                unresolved.append({"name": row["name"], "reason": reason})
            continue
        touched = rgba[..., 3] > 0
        dimmed[touched] *= factor[touched]
        for l in under:
            restored[l.name][touched] /= np.maximum(factor[touched], 1e-6)
        name = row["name"]
        if name in vis or any(r["name"] == name for r in report):
            stem, suffix = name, 2
            while name in vis or any(r["name"] == name for r in report):
                name = f"{stem}_{suffix}"
                suffix += 1
        on = [l.name for l in under if (vis[l.name][touched] > .01).any()]
        alpha = rgba[..., 3][touched] / 255
        caster = row.get("caster")
        receiver = row.get("receiver") or (on[0] if len(on) == 1 else None)
        facts = {"name": name, "mode": mode, "pixels": int(touched.sum()), "on": on,
                 "caster": caster, "receiver": receiver, "cast_id": row.get("cast_id", row["name"]),
                 "colour": np.rint(np.median(rgba[touched, :3], axis=0)).astype(int).tolist(),
                 "strength": round(float(np.max((1 - factor[touched]) @ LUMA)), 4),
                 "softness": round(float(np.mean((alpha > .1) & (alpha < .9 * alpha.max()))), 4),
                 "source": row.get("source", "support"), "confidence": row.get("confidence"),
                 **({"added": row["added"]} if "added" in row else {})}
        if name != row["name"]:
            facts["support_name"] = row["name"]
        report.append(facts)
        if mode == "layer":
            layers.add(name, rgba, z=z, role="shadow", blend="multiply", source={"step": "shadow", **facts})
    if report:
        if clean_plate is not None:
            # Black times anything is black: dividing loses the plate there, so take the plate itself wherever
            # the shadow layer darkens it to the source.
            lit = _decode(clean_plate[..., :3], layers.space)
            same = np.abs(_encode(lit * dimmed, layers.space).astype(int) - rgb.astype(int)).max(axis=-1) <= 1
            same &= (dimmed < 1).any(axis=-1)
            for name in restored:
                restored[name] = np.where((same & (vis[name] > .99))[..., None], lit, restored[name])
        for name, rgb_work in restored.items():
            l = layers.get(name)
            l.rgba = l.rgba.copy()
            l.rgba[..., :3] = _encode(rgb_work, layers.space)
        layers.renumber()
    return layers, report


SHADOW_PROMPTS = {
    "cast": ["cast shadow", "shadow cast by an object"],
    "surface": ["shadow on the ground", "shadow on the wall"],
}


THINGS = ("person", "animal", "shoe", "object standing on the ground")


def sam_proposals(images, workdir):
    """Batch SAM 3 prompts by picture and keep each prompt's support separate."""
    return [shadows for shadows, _, _ in sam_scene(images, workdir, things=())]


def sam_scene(images, workdir, *, things=THINGS):
    """Per picture ([shadow masks], [masks of things that can cast one], [direct cast masks]) from one SAM 3 batch."""
    from pathlib import Path

    from PIL import Image

    import segment

    parts = {f"{name}_{i}": {"phrases": [prompt]} for name, prompts in SHADOW_PROMPTS.items()
             for i, prompt in enumerate(prompts)}
    parts.update({f"thing_{i}": {"phrases": [prompt]} for i, prompt in enumerate(things)})
    batch = [{"image": str(image), "parts": parts, "out": str(Path(workdir) / f"{i:03d}")}
             for i, image in enumerate(images)]
    docs = segment.segment_batch(batch, engine="sam3", mask_mode="soft", overlap="allow",
                                 clip_foreground="none", priority=1)
    masks = []
    for row, doc in zip(batch, docs):
        found = ([], [], [])
        for item in doc["parts"]:
            if item.get("found") and item.get("mask"):
                with Image.open(Path(row["out"]) / item["mask"]) as image:
                    mask = np.asarray(image.convert("L")) / 255
                name = item.get("name", "")
                found[name.startswith("thing_")].append(mask)
                if name.startswith("cast_"):
                    found[2].append(mask)
        masks.append(found)
    return masks


def is_dimmed(source, support, blocked=None):
    """False when a proposed support is plainly no shadow: along much of its edge the inside is the brighter side.
    A whole floor, or the dark half of a pattern, looks like that. A real shadow darkens what it falls on nearly
    everywhere, so a faint or blurred edge still counts as one."""
    ys, xs = np.nonzero(support & ~ndimage.binary_erosion(support, border_value=1))
    if len(ys) < 60:
        return True
    lum = ndimage.gaussian_filter(source[..., :3].astype(np.float32) / 255 @ LUMA, 1.5)
    signed = np.where(support, ndimage.distance_transform_edt(support), -ndimage.distance_transform_edt(~support))
    gy, gx = np.gradient(ndimage.gaussian_filter(signed, 2))
    length = np.maximum(np.hypot(gy, gx), 1e-3)
    ny, nx = (gy / length)[ys, xs], (gx / length)[ys, xs]
    h, w = support.shape
    sides, use = [], np.ones(len(ys), bool)
    for step in (5, -7):
        y, x = ys + step * ny, xs + step * nx
        use &= (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
        at = np.rint(y).clip(0, h - 1).astype(int), np.rint(x).clip(0, w - 1).astype(int)
        if blocked is not None:
            use &= ~blocked[at]
        sides.append(lum[at])
    if use.sum() < 60:
        return True
    loss = 1 - sides[0][use] / np.maximum(sides[1][use], .02)
    return not ((loss < -.05).mean() > .33 and (loss > .12).mean() < .5)


def _contacts(mask, casters, direction, *, soft=False, ground=False):
    """Rank parts of the shadow boundary that touch supplied caster silhouettes."""
    radius = max(2, round(min(mask.shape) * (.02 if soft else .012)))
    scores = []
    for name, shape, point in casters:
        lower = .75 if ground and direction is None else 0.
        band = caster_contact_region(shape, radius, point=point, lower_fraction=lower) & ~shape
        overlap = mask & band
        n = int(overlap.sum())
        if n < max(3, radius):
            continue
        scores.append((n, name, overlap))
    ranked = sorted(scores, key=lambda item: (-item[0], item[1]))
    return _oriented_contacts(mask, ranked, direction)


def _offset(mask, seed):
    y, x = np.nonzero(mask)
    yy, xx = np.nonzero(seed)
    return np.array([x.mean() - xx.mean(), y.mean() - yy.mean()])


def _oriented_contacts(mask, contacts, direction):
    if direction is None:
        return contacts
    aligned = []
    length = np.linalg.norm(direction)
    for votes, name, seed in contacts:
        offset = _offset(mask, seed)
        if np.dot(offset, direction) >= .2 * length * np.linalg.norm(offset):
            aligned.append((votes, name, seed))
    return aligned


def associate(mask, casters, direction):
    scores = _contacts(mask, casters, direction)
    if not scores or (len(scores) > 1 and scores[0][0] < 1.4 * scores[1][0]):
        return None
    return scores[0][1]


def _image_contacts(rgb, opaque):
    """Find distinctly coloured objects against a locally dominant surface colour."""
    chroma = rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), .2)
    border = np.concatenate([chroma[0], chroma[-1], chroma[:, 0], chroma[:, -1]])
    ground = np.median(border, axis=0)
    chroma_gap = np.max(np.abs(chroma - ground), axis=-1)
    distinct = opaque & (chroma_gap > .14) & (rgb.max(axis=-1) > .22)
    labels, _ = ndimage.label(ndimage.binary_opening(distinct, iterations=2))
    casters = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        local = labels[box] == i
        if not rgb.shape[0] * rgb.shape[1] * .008 < local.sum() < rgb.shape[0] * rgb.shape[1] * .20:
            continue
        if box[0].start == 0 or box[0].stop == rgb.shape[0]:
            continue
        ys, xs = np.nonzero(local)
        feet = ys >= ys.max() - max(2, int(np.ptp(ys) * .08))
        casters.append((f"colour_{i}", labels == i,
                        [float(xs[feet].mean()) + box[1].start, int(ys.max()) + box[0].start]))
    return casters


def light_direction(direction):
    if direction is None:
        return None
    direction = np.asarray(direction, dtype=np.float32)
    if direction.shape != (2,) or not np.isfinite(direction).all() or not direction.any():
        raise ValueError("light_direction must be a finite, nonzero [dx, dy]")
    return direction


def caster_hints(elements, shape):
    casters = []
    for row in elements:
        if row.get("role") not in ("figure", "element", "object", "character", "item"):
            continue
        mask = np.asarray(row["mask"])
        if mask.shape != shape:
            raise ValueError("element masks must match the source canvas")
        point = row.get("contact")
        if point is not None and (np.shape(point) != (2,) or not np.isfinite(point).all()):
            raise ValueError("caster contact must be a finite [x, y]")
        solid = mask >= .5
        if solid.any() and (point is not None or not backdrop_like(solid)):
            casters.append((row.get("id") or row["name"], solid, point))
    return casters


def _split_component(part, contacts, minimum):
    """Partition a joined mask only when separated cores lead to different contacts."""
    if len(contacts) > 1 and part.any():
        y0, y1, x0, x1 = mask_box(part, pad=0)
        roi = np.s_[y0:y1, x0:x1]
        local = part[roi]
        erosion = max(2, round(min(local.shape) * .045))
        cores, count = ndimage.label(ndimage.binary_erosion(local, iterations=erosion))
        seeds = [(name, seed[roi]) for _, name, seed in contacts]
        owned = {}
        size = local.sum()
        for i in range(1, count + 1):
            core = cores == i
            if np.count_nonzero(core) < max(minimum, size * .08):
                continue
            nearby = ndimage.binary_dilation(core, iterations=erosion + 2)
            votes = sorted(((int((nearby & seed).sum()), name) for name, seed in seeds), reverse=True)
            if votes[0][0] >= max(4, 1.5 * votes[1][0]):
                name = votes[0][1]
                owned[name] = owned.get(name, False) | core
        if len(owned) >= 2:
            distances = [ndimage.distance_transform_edt(~core) for core in owned.values()]
            assignment = np.argmin(distances, axis=0)
            pieces = []
            for i, name in enumerate(owned):
                mask = np.zeros_like(part)
                mask[roi] = local & (assignment == i)
                pieces.append((name, mask))
            return pieces
    name = contacts[0][1] if contacts and (len(contacts) == 1 or contacts[0][0] >= 1.4 * contacts[1][0]) else None
    return [(name, part)]


def is_ground(support):
    """True for a proposal that runs along most of the picture's rim: that is the ground or the wall itself.

    Even when all of it is dim there is no lit ground beside it to compare with, only other things."""
    rim = np.concatenate([support[0], support[-1], support[:, 0], support[:, -1]])
    return bool(ndimage.maximum_filter1d(rim, 5).mean() > .5)


LARGE_SUPPORT = .01     # share of the canvas from which a proposal's edge is checked (`is_dimmed`)


def model_support(source, proposals, elements=(), *, direction=None, method="sam3"):
    """Union duplicate prompt supports and partition only against supplied caster masks."""
    from layer_shadow_casters import assign

    shape = source.shape[:2]
    casters = caster_hints(elements, shape)
    direction = light_direction(direction)
    support = np.zeros(shape, dtype=bool)
    for proposal in proposals:
        proposal = np.asarray(proposal)
        if proposal.shape != shape:
            raise ValueError("proposal masks must match the source canvas")
        support |= proposal >= .5
    if source.shape[2] == 4:
        support &= source[..., 3] == 255
    for _, caster, _ in casters:
        support &= ~caster
    blocked = np.any([caster for _, caster, _ in casters], axis=0) if casters else None
    labels, _ = ndimage.label(support, structure=np.ones((3, 3)))
    for i, area in enumerate(np.bincount(labels.ravel())[1:], 1):
        if area > LARGE_SUPPORT * support.size and (
                is_ground(ndimage.binary_dilation(labels == i, iterations=max(2, min(shape) // 100)))
                or not is_dimmed(source, labels == i, blocked)):
            support &= labels != i
    if not support.any():
        return []
    by_caster = {}
    if not casters:
        by_caster[None] = support
    else:
        labels, _ = ndimage.label(support, structure=np.ones((3, 3)))
        minimum = max(16, round(support.size * .0003))
        for i, area in enumerate(np.bincount(labels.ravel())[1:], 1):
            if area < minimum and not _contacts(labels == i, casters, None, soft=True):
                # Tiny isolated pieces without a caster contact are segmentation noise.
                support &= labels != i
        pieces, _ = assign(support, casters, direction=direction)
        for name, piece in pieces:
            if name is not None or piece.sum() >= minimum:
                by_caster[name] = by_caster.get(name, False) | piece
    return [{"name": f"cast_shadow_{i}", "role": "shadow", "mask": mask.astype(np.float32),
             "caster": name, "source": method}
            for i, (name, mask) in enumerate(by_caster.items(), 1) if mask.any()]


def detect(source, elements=(), *, direction=None, proposals=(), proposal_source="model"):
    """Propose cast supports from darkening, boundary evidence and optional model or caster hints.

    `direction` points away from the light in image coordinates. The CPU path abstains on
    edge-only dark regions without a visible caster contact. When a supplied caster has
    no contact or direction, the CPU path searches near its lower silhouette. Candidate
    masks are binary supports; separation estimates their optical alpha separately.
    """
    rgb = np.asarray(source)[..., :3].astype(np.float32) / 255
    shape = rgb.shape[:2]
    direction = light_direction(direction)
    casters = caster_hints(elements, shape)
    opaque = source[..., 3] == 255 if source.shape[2] == 4 else np.ones(shape, bool)
    inferred = not casters
    if inferred:
        casters = _image_contacts(rgb, opaque)
    anchored = set() if inferred else {name for name, _, point in casters if point is not None}
    occluders = np.logical_or.reduce([m for _, m, _ in casters]) if casters else np.zeros(shape, bool)
    valid = opaque & ~occluders
    # Fill only the proposal image where a supplied object would otherwise introduce an
    # intensity edge. No filled pixels enter the recovered receiver or shadow raster.
    valid_area = int(valid.sum())
    if not valid_area or min(shape) < 8:
        return []
    field = ndimage.gaussian_filter(fill_nearest(rgb, valid), (1, 1, 0))
    lum = field @ LUMA
    min_area = max(16, round(lum.size * .0003))
    rows = []
    claimed = np.zeros(shape, dtype=bool)
    candidates = [(np.asarray(p) >= .5, proposal_source, field, False) for p in proposals]
    for fraction in (.28, .14, .07):
        radius = max(5, round(min(shape) * fraction) | 1)
        # Morphological closing estimates a local lit envelope for shadows narrower than this scale.
        clear = ndimage.grey_closing(lum, size=(radius, radius))
        loss = (clear - lum) / np.maximum(clear, .10)
        candidates.append(((loss > .15) & (clear - lum > .035), "cpu", field, False))
    if casters and not inferred:
        # Penumbrae often have weaker edges than the texture underneath them.
        # Look for a continuous dimming in a smoother image and require caster
        # contact before accepting that evidence.
        sigma = max(2, min(shape) * .007)
        broad = ndimage.gaussian_filter(field, (sigma, sigma, 0))
        broad_lum = broad @ LUMA
        for fraction in (.24, .12):
            width = max(5, round(min(shape) * fraction) | 1)
            envelope = ndimage.grey_closing(broad_lum, size=(width, width))
            fade = envelope - broad_lum
            candidates.append(((fade > .018) & (fade > .085 * envelope), "cpu", broad, True))
    for raw, method, evidence, soft in candidates:
        if raw.shape != shape:
            raise ValueError("proposal masks must match the source canvas")
        labels, _ = ndimage.label(raw & valid)
        for label, box in enumerate(ndimage.find_objects(labels), 1):
            if box is None or np.prod([s.stop - s.start for s in box]) < min_area:
                continue
            mask = labels == label
            area = int(mask.sum())
            if area < min_area or area > valid_area * .35:
                continue
            covered = int((mask & claimed).sum())
            if covered > .3 * area:
                continue
            contacts = _contacts(mask, casters, direction, soft=soft, ground=method == "cpu")
            if method == "cpu" and not contacts:
                continue
            width = max(3, round(min(shape) * .015)) if soft else 3
            window = tuple(slice(max(0, s.start - width), min(n, s.stop + width))
                           for s, n in zip(box, shape, strict=True))
            local = mask[window]
            inside = local & ~ndimage.binary_erosion(local, iterations=width - 1)
            outside = ndimage.binary_dilation(local, iterations=width) & valid[window] & ~local
            if not outside.any() or not inside.any():
                continue
            # Casting attenuates the texture on both sides of an edge. A distinct hue
            # boundary, or a dark receiver with no locally brighter comparison, is weak evidence.
            patch = evidence[window]
            lit = fill_nearest(patch, outside, inside)[inside]
            dark = patch[inside]
            loss_rgb = 1 - dark / np.maximum(lit, .04)
            attenuation = loss_rgb @ LUMA
            fit = np.median(loss_rgb, axis=0)
            edge = .025 if soft else .05
            consistent = (attenuation > edge) & (np.max(np.abs(loss_rgb - fit), axis=-1) < .22)
            contrast = .06 if any(name in anchored for _, name, _ in contacts) else .07
            minimum_agreement = .55 if inferred and method == "cpu" else .35
            if soft:
                contrast, minimum_agreement = .035, .55
            if float(fit @ LUMA) < contrast or fit.min() < -.12 or consistent.mean() < minimum_agreement:
                continue
            mask &= ~claimed
            pieces = [(None, mask)] if inferred else _split_component(mask, contacts, min_area)
            for caster, piece in pieces:
                if piece.sum() < min_area:
                    continue
                rows.append({"name": f"cast_shadow_{len(rows) + 1}", "role": "shadow",
                             "mask": piece.astype(np.float32), "caster": caster, "source": method,
                             "confidence": round(float(consistent.mean()), 4)})
                claimed |= piece
    return rows


# -- by difference: what changes beside a thing once it is gone (design/LAYERS.md) ---------------------
CHANGE = 2.5          # dE from which a pixel counts as changed by the edit
MIRROR = .6           # least likeness of a reflection to the thing it repeats


def by_difference(before, after, thing):
    """What `thing` (bool mask) threw on its surroundings, from the picture with it and the one without it.

    Returns (shadow, reflection, rest): `shadow` is the share of light it takes, float 0 to 1; `reflection` how much of a
    pixel belongs to the mirrored thing, 0 to 1; `rest` a bool mask of every other change, which an edit made on its own
    and nobody should take over. A shadow darkens and keeps the ground's pattern. A reflection repeats the thing upside
    down. Both must begin within half the thing's size from it."""
    import cv2 as cv
    import layer_own

    old, new = (np.ascontiguousarray(np.asarray(p)[..., :3]) for p in (before, after))
    thing = np.asarray(thing) > .5
    shape = thing.shape
    shadow, reflection = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    diff_any = np.any(old != new, axis=2)
    if not diff_any.any():
        return shadow, reflection, diff_any
    around = ~layer_own.grow(thing, 2)
    levels = np.arange(256, dtype=np.float32) / 255

    def blur(p):
        rgb = cv.LUT(p, levels) if p.dtype == np.uint8 else p.astype(np.float32) / 255
        return cv.GaussianBlur(rgb, (0, 0), 1.2)

    def lab_crop(arr, y0, y1, x0=0, x1=shape[1]):
        py0, py1 = max(0, y0 - 6), min(shape[0], y1 + 6)
        px0, px1 = max(0, x0 - 6), min(shape[1], x1 + 6)
        la = cv.cvtColor(blur(arr[py0:py1, px0:px1]), cv.COLOR_RGB2LAB)
        return la[y0 - py0:y1 - py0, x0 - px0:x1 - px0]

    # When over half of `around` is untouched (e.g. a tight crop), drift and median noise are strictly 0,
    # so we only touch the padded window of actual pixel changes.
    diff_win = layer_own.window(diff_any, shape, 8)
    n_around = int(around.sum())
    n_in = int(around[diff_win].sum())
    if n_around - n_in > n_around // 2:
        dy, dx = diff_win
        la_w = lab_crop(old, dy.start, dy.stop, dx.start, dx.stop)
        lb_w = lab_crop(new, dy.start, dy.stop, dx.start, dx.stop)
        ch_w = np.linalg.norm(lb_w - la_w, axis=2)
        del la_w, lb_w
        changed = np.zeros(shape, bool)
        chg_sub = around[diff_win] & (ch_w > CHANGE)
        changed[diff_win] = cv.morphologyEx(chg_sub.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        change = np.zeros(shape, np.float32)
        change[diff_win] = ch_w
        del ch_w, chg_sub
    else:
        change = np.empty(shape, np.float32)
        hist = np.zeros((3, 12001), np.int64)
        n_stable = 0
        for y in range(0, shape[0], 256):
            y1 = min(shape[0], y + 256)
            strip = slice(y, y1)
            la_s, lb_s = lab_crop(old, y, y1), lab_crop(new, y, y1)
            d_s = lb_s - la_s
            ch_s = np.linalg.norm(d_s, axis=2)
            change[strip] = ch_s
            st = around[strip] & (ch_s < 6)
            if st.any():
                n_stable += int(st.sum())
                for c in range(3):
                    idx = np.clip(np.rint((d_s[..., c][st] + 6.0) * 1000.0).astype(np.int32), 0, 12000)
                    hist[c] += np.bincount(idx, minlength=12001)
            del la_s, lb_s, d_s, ch_s, st
        if n_stable:
            mid = (n_stable - 1) // 2
            drift = np.array([(int(np.searchsorted(np.cumsum(hist[c]), mid + 1)) / 1000.0) - 6.0 for c in range(3)], np.float32)
            if np.max(np.abs(drift)) < 0.0015:
                drift = np.zeros(3, np.float32)
        else:
            drift = np.zeros(3, np.float32)
        if drift.any():
            for y in range(0, shape[0], 256):
                y1 = min(shape[0], y + 256)
                la_s, lb_s = lab_crop(old, y, y1), lab_crop(new, y, y1)
                change[y:y1] = np.linalg.norm(la_s + drift - lb_s, axis=2)
                del la_s, lb_s
        noise = float(np.percentile(change[around], 50))
        changed = around & (change > max(CHANGE, 3*noise))
        changed = cv.morphologyEx(changed.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if np.count_nonzero(changed) < 40:
        return shadow, reflection, changed
    rest = changed.copy()
    # Another thing can stand between a thing and its shadow, and a flying one never touches it: reach is enough.
    ys, xs = np.nonzero(thing)
    reach = max(np.ptp(ys), np.ptp(xs))+1 if len(ys) else 0
    # Each forward/backward chamfer step costs at least its horizontal or vertical displacement.
    # A point outside the extended bounds therefore cannot be within reach.
    win = layer_own.window(thing, shape, int(np.ceil(.5 * reach)) + 2)
    near = changed[win] & (layer_own.from_mask(thing[win]) <= .5 * reach)
    if not near.any():
        return shadow, reflection, rest
    cwin = layer_own.window(changed, shape, 6)
    _, groups = cv.connectedComponents(cv.morphologyEx(changed[cwin].astype(np.uint8), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    cy0, cx0 = cwin[0].start, cwin[1].start
    iy0, iy1 = max(win[0].start, cy0), min(win[0].stop, cwin[0].stop)
    ix0, ix1 = max(win[1].start, cx0), min(win[1].stop, cwin[1].stop)
    close = np.unique(groups[iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0][near[iy0 - win[0].start:iy1 - win[0].start, ix0 - win[1].start:ix1 - win[1].start]]) if iy1 > iy0 and ix1 > ix0 else np.empty(0, np.int32)
    touching = np.zeros(shape, bool)
    touching[cwin] = changed[cwin] & np.isin(groups, close[close > 0])
    del groups
    if touching.sum() < 40:
        return shadow, reflection, rest
    # Each stretch of the change is judged by itself: darker with the ground's pattern kept, or a mirror image.
    height = int(np.ptp(ys)) + 1 if len(ys) else 0
    mwin = layer_own.window(thing | touching, shape, max(6, height // 30 + 2))
    my, mx = mwin
    la_m = lab_crop(old, my.start, my.stop, mx.start, mx.stop)
    lb_m = lab_crop(new, my.start, my.stop, mx.start, mx.stop)
    mirror_sub = _mirror(la_m, lb_m, thing[mwin], touching[mwin])
    del la_m, lb_m
    if mirror_sub is not None:
        mirror = np.zeros(shape, bool)
        mirror[mwin] = mirror_sub
        reflection[mirror] = np.clip(change[mirror]/max(8., float(np.percentile(change[mirror], 75))), 0, 1)
    # Taken light is only used on a touching component and the nine pixels of its fade.
    win = layer_own.window(touching, shape, 9)
    light = np.array([.2126, .7152, .0722], np.float32)
    y, x = win
    sy, sx = max(0, y.start-6), max(0, x.start-6)
    surround = np.s_[sy:y.stop+6, sx:x.stop+6]
    use = np.s_[y.start-sy:y.stop-sy, x.start-sx:x.stop-sx]
    la, lb = ((np.where(p > .04045, ((p+.055)/1.055)**2.4, p/12.92) @ light)
              for p in (blur(old[surround])[use], blur(new[surround])[use]))
    taken = np.zeros(shape, np.float32)
    taken[win] = np.clip(1-(la+.003)/(lb+.003), -1, 1)
    dark = touching & (taken > .03) & (reflection == 0)
    if not dark.any():
        return shadow, reflection, rest & (reflection == 0)
    envelope = layer_own.grow(dark, 9) & around & (taken > .004) & (reflection == 0)
    measured, _ = shadow_evidence(old, new, envelope)
    shadow[measured] = taken[measured]
    return shadow, reflection, rest & (shadow == 0) & (reflection == 0)


def _mirror(lab_a, lab_b, thing, touching):
    """Pixels of the change that repeat the thing upside down, about the line that fits best; None without one."""
    ys, xs = np.nonzero(thing)
    top, foot = ys.min(), ys.max()
    height = foot-top+1
    gone = (lab_a-lab_b)[..., 0]
    best, line = 0., None
    y, x = np.nonzero(touching)
    if len(y) > 40000:
        pick = np.random.default_rng(0).choice(len(y), 40000, replace=False)
        y, x = y[pick], x[pick]
    for at in range(foot-height//4, min(foot+height//6, thing.shape[0]-1)):
        up = 2*at-y
        hit = (y > at) & (up >= 0)
        hit[hit] = thing[up[hit], x[hit]]
        if hit.sum() < max(150, .25*(y > at).sum()):
            continue
        # The thing's lights against the bare surface, as they stand in what the edit took away.
        p, q = gone[y[hit], x[hit]], lab_a[up[hit], x[hit], 0]-lab_b[y[hit], x[hit], 0]
        if p.std() < 1 or q.std() < 1:
            continue
        r = float(np.corrcoef(p, q)[0, 1])*min(1., hit.sum()/max(1, (y > at).sum())/.7)
        if r > best:
            best, line = r, at
    if best < MIRROR:
        return None
    y, x = np.nonzero(touching)
    up = 2*line-y
    ok = (y > line) & (up >= 0)
    out = np.zeros(thing.shape, bool)
    import layer_own
    wide = layer_own.grow(thing, max(3, height//30))
    ok[ok] = wide[up[ok], x[ok]]
    out[y[ok], x[ok]] = True
    return out
