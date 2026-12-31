"""Compare an aligned edit with its source and isolate changes supported by the pixels."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from layer_cleanup import front_colour
from layer_shadow import LUMA, _decode, _encode, caster_hints, shadow_evidence
from layer_shadow_casters import assign
from light_split import masked_blur


def match(source, edited, reference=None):
    """Match the edit's tone on stable pixels, returning the plate and an estimate of residual noise."""
    if source.shape[:2] != edited.shape[:2]:
        raise ValueError("the edited plate must match the picture canvas")
    before = source[..., :3].astype(np.float32)
    after = edited[..., :3].astype(np.float32)
    if reference is None:
        reference = np.ones(source.shape[:2], bool)
    if source.shape[2] == 4:
        reference = reference & (source[..., 3] == 255)
    if edited.shape[2] == 4:
        reference = reference & (edited[..., 3] == 255)
    if reference.sum() < 32:
        return after, 0.0
    x, y = after[reference][::4], before[reference][::4]
    gain, offset = np.ones(3), np.median(y - x, axis=0)
    for channel in range(3):
        a, b = x[:, channel], y[:, channel]
        for _ in range(4):
            delta = b - (gain[channel] * a + offset[channel])
            close = np.abs(delta) <= max(3, np.quantile(np.abs(delta), .65))
            low, high = np.quantile(a[close], [.1, .9])
            if high - low >= 24:
                xc, yc = a[close], b[close]
                slope = np.mean((xc - xc.mean()) * (yc - yc.mean())) / xc.var()
                gain[channel] = np.clip(slope, .7, 1.4)
            offset[channel] = np.clip(np.median(b[close] - gain[channel] * a[close]), -40, 40)
    noise = float(np.median(np.abs((y - (x * gain + offset)) @ LUMA)))
    return np.clip(after * gain + offset, 0, 255).astype(np.float32), noise


def _components(core, rim, minimum, seeds):
    """Keep weak penumbra joined to a measured core, including across receiver boundaries."""
    connected = rim | ndimage.binary_closing(rim, iterations=2)
    labels, _ = ndimage.label(connected, np.ones((3, 3), bool))
    count = np.bincount(labels[core], minlength=labels.max() + 1)
    keep = count >= minimum
    if seeds is not None:
        hits = np.bincount(labels[seeds & rim], minlength=len(keep))
        keep &= hits > 0
    keep[0] = False
    return rim & keep[labels]


def shadows(source, edited, elements=(), *, proposal=None, direction=None, removed_caster=None):
    """Find cast supports from source against an aligned empty edit using linear-light smooth ratio.

    A proposal can seed the search without limiting its outline. Caster masks bound the
    search and associate casts. A plate with one caster removed attributes only its cast.
    """
    shape = source.shape[:2]
    if shape != edited.shape[:2]:
        raise ValueError("the edited plate must match the picture canvas")
    casters = caster_hints(elements, shape)
    blocked = np.logical_or.reduce([mask for _, mask, _ in casters]) if casters else np.zeros(shape, bool)
    if removed_caster is not None:
        names = {name for name, _, _ in casters}
        if removed_caster not in names:
            raise ValueError(f"removed_caster {removed_caster!r} needs a visible caster mask")
        for row in elements:
            if (row.get("id") or row.get("name")) in names:
                blocked |= np.asarray(row["mask"]) > 0
    valid = ~blocked
    for image in (source, edited):
        if image.shape[2] == 4:
            valid &= image[..., 3] == 255
    seeds = None if proposal is None else np.asarray(proposal) >= .5
    if seeds is not None and seeds.shape != shape:
        raise ValueError("the proposal must match the picture canvas")
    aligned, noise = match(source, edited, valid if seeds is None else valid & ~seeds)
    old = source[..., :3].astype(np.float32)
    old_l, new_l = old @ LUMA, aligned @ LUMA
    diff = aligned - old
    smoothed = masked_blur(diff, valid, 1.2)
    lift = smoothed @ LUMA
    # Shift-immune smoothed luma drop + dipole rejection keeps real cast shadows and rejects shifted lines.
    old_sm = ndimage.gaussian_filter(old_l, 1.4)
    new_sm = ndimage.gaussian_filter(new_l, 1.4)
    shift_dark = np.maximum(0.0, ndimage.minimum_filter(new_sm, size=5) - old_sm)
    nearby_bright = ndimage.maximum_filter(np.maximum(0.0, old_sm - ndimage.maximum_filter(new_sm, size=5)), size=17)
    not_dipole = shift_dark > 1.25 * nearby_bright + max(2.5, noise)
    colour_agrees = smoothed.min(axis=-1) >= -np.maximum(3.0, .20 * np.maximum(lift, 0.0))
    core = valid & colour_agrees & not_dipole & (shift_dark > max(6.0, 3.0 * noise))
    rim = valid & colour_agrees & (lift > max(2.0, 1.4 * noise))
    core = ndimage.binary_opening(core, iterations=1)
    support = _components(core, rim, max(9, round(core.size * .00006)), seeds)
    measured, foreign = shadow_evidence(source, aligned, support)
    assigned, away = assign(support, casters, direction=direction)
    assigned = [(caster, confirmed) for caster, piece in assigned if (confirmed := piece & measured).any()]
    kept = np.any([m for _, m in assigned], axis=0) if assigned else np.zeros_like(support)
    rejected = 0
    if removed_caster is not None:
        assigned = [(owner, piece) for owner, piece in assigned if owner == removed_caster]
        kept = assigned[0][1] if assigned else np.zeros_like(support)
        rejected = int(np.count_nonzero(support & ~kept))
    support = kept
    observed = [{"name": f"cast_shadow_{i}", "role": "shadow", "caster": caster,
                 "source": "caster_removal" if removed_caster is not None else "edit_difference",
                 "mask": piece.astype(np.float32), "measured_shadow": True}
                for i, (caster, piece) in enumerate(assigned, 1)]
    plate = source.copy()
    plate[support, :3] = np.clip(np.rint(aligned[support]), 0, 255).astype(np.uint8)
    evidence = {"alignment_noise": round(noise, 3), "pixels": int(support.sum()),
                "paint_outside_shadow_px": int(foreign.sum()),
                "cast_direction": None if away is None else np.round(away, 4).tolist()}
    if removed_caster is not None:
        evidence.update(removed_caster=removed_caster, rejected_pixels=rejected)
    return observed, plate, evidence


def normal_pixels(drawn, clean, support, *, space="srgb", opacity=None):
    """Factor an opaque before/after pair into a plate and a sparse normal layer."""
    old, base = (_decode(im[..., :3], space) for im in (drawn, clean))
    delta = old - base
    # Smallest alpha that can reproduce the difference without clipping the front.
    alpha = np.max(np.where(delta >= 0, delta / np.maximum(1 - base, 1e-6),
                            -delta / np.maximum(base, 1e-6)), axis=-1)
    if opacity is not None:
        alpha = np.maximum(alpha, opacity)
    local = support & np.any(delta != 0, axis=-1)
    alpha = np.where(local, np.ceil(alpha * 255) / 255, 0)
    front = front_colour(old[local] * 255, alpha[local], base[local] * 255) / 255
    rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
    rgba[local, :3] = _encode(front, space)
    rgba[local, 3] = np.rint(alpha[local] * 255).astype(np.uint8)
    return rgba, local


def reflections(source, edited, elements, *, proposal=None, removed_caster=None):
    """Extract observed mirror changes and use one aligned edit for the receiver."""
    from layer_mirror import fit

    if edited is None or source.shape[:2] != edited.shape[:2]:
        raise ValueError("reflection requires a clean_plate aligned to the source canvas")
    shape = source.shape[:2]
    if proposal is not None:
        proposal = np.asarray(proposal) >= .5
        if proposal.shape != shape:
            raise ValueError("reflection proposal must match the source canvas")
    casters = caster_hints(elements, shape)
    targets = [entry for entry in casters if removed_caster in (None, entry[0])]
    if removed_caster is not None and not targets:
        raise ValueError(f"removed_caster {removed_caster!r} needs a visible caster mask")
    blocked = np.logical_or.reduce([mask for _, mask, _ in casters]) if casters else np.zeros(shape, bool)
    opaque = np.ones(shape, bool)
    for image in (source, edited):
        if image.shape[2] == 4:
            opaque &= image[..., 3] == 255
    reference = opaque & ~blocked
    if proposal is not None:
        reference &= ~proposal
    preliminary, noise = match(source, edited, reference)
    old = source[..., :3].astype(np.float32)
    change = np.max(np.abs(preliminary - old), axis=-1)
    changed = ndimage.gaussian_filter(change, 1) > max(7, 2.5 * noise)
    plate = source.copy()
    claimed = np.zeros(shape, bool)
    rows, offers = [], []
    for caster, mask, point in targets:
        mirror = fit(source, mask, contact=point, proposal=proposal, changed=changed)
        yy = np.flatnonzero(mask.any(axis=1))
        foot = int(yy[-1] + 1)
        separate = False
        if proposal is not None and point is None:
            xx = np.flatnonzero(mask.any(axis=0))
            pad = round((foot - yy[0]) * .45)
            outside = (proposal & changed)[foot:, max(0, xx[0] - pad):xx[-1] + pad + 1]
            observed_rows = np.count_nonzero(outside.any(axis=1))
            if observed_rows >= max(6, (foot - yy[0]) / 3):
                # A distinct reflected silhouette beyond the mask gives better
                # evidence than matching two similarly shaped parts of the caster.
                merged_px = np.count_nonzero(mirror["from_caster"]) if mirror is not None else 0
                separate = np.count_nonzero(outside) > merged_px
                if separate:
                    mirror = None
        line = mirror["line"] if mirror is not None else foot
        merged = mirror is not None
        if mirror is None:
            if point is not None:
                line = round(point[1])
                merged = line <= yy[-1]
            elif proposal is not None and not separate:
                overlap = (proposal & mask & changed).sum(axis=1)
                joins = np.flatnonzero(overlap >= max(3, .12 * overlap.max()))
                if len(joins) >= 6 and yy[0] < joins[0] < yy[-1]:
                    # A measured mirror proposal can split a merged mask even
                    # when distorted ripples do not fit a reflected outline.
                    above = np.arange(shape[0])[:, None] < joins[0]
                    share = np.count_nonzero(mask & above) / mask.sum()
                    if .20 <= share <= .85 and not np.any(proposal[:yy[0]]):
                        line, merged = int(joins[0]), True
        height = max(8, line - int(yy[0]))
        below = np.arange(shape[0])[:, None] >= line
        actor = mask & ~below if merged else mask
        others = [m for name, m, _ in casters if name != caster]
        protected = np.logical_or.reduce([actor, *others])
        domain = opaque & ~claimed & ~protected & below
        anchor = mirror["support"].copy() if mirror is not None else np.zeros(shape, bool)
        if proposal is not None:
            xx = np.flatnonzero(actor.any(axis=0))
            if xx.size:
                x = np.arange(shape[1])
                y = np.arange(shape[0])[:, None]
                anchor |= (proposal & (x >= xx[0] - height * .45) & (x <= xx[-1] + height * .45)
                           & (y <= line + height * 2))
        anchor &= domain
        name = None
        aligned, local_noise = preliminary, noise
        if (anchor & changed).any():
            # Follow corroborated change beyond the projected silhouette,
            # without accepting unrelated edits far away.
            reach = max(4, round(height * .065))
            near = ndimage.distance_transform_edt(~anchor) <= reach
            variation = domain & near & changed
            region = ndimage.binary_propagation(anchor & changed, mask=variation) | anchor
            region = (ndimage.binary_fill_holes(ndimage.binary_closing(region, iterations=2)) | region) & domain
            stable = reference & ~ndimage.binary_dilation(region, iterations=reach)
            aligned, local_noise = match(source, edited, stable)
            # The edit supplies the whole affected area. Fade to measured
            # source pixels outside it to absorb differences in model grain.
            distance = ndimage.distance_transform_edt(~region)
            weight = np.clip(1 - distance / max(3, reach / 2), 0, 1) * domain
            support = weight > 0
            plate[support, :3] = np.rint(old[support] + (aligned[support] - old[support])
                                         * weight[support, None]).astype(np.uint8)
            claimed |= support
            name = f"reflection_{len(rows) + 1}"
            row = {"name": name, "role": "reflection", "caster": caster,
                   "source": "edit_difference", "mask": support.astype(np.float32), "from_caster": support & mask,
                   "mirror_line": line, "receiver_fill": "aligned_edit"}
            if mirror is not None:
                row.update(mirror_scale=mirror["scale"], mirror_likeness=mirror["likeness"])
            rows.append(row)
        if caster == removed_caster:
            delta = np.max(np.abs(aligned - old), axis=-1)
            footprint = opaque & actor
            if footprint.any() and np.median(delta[footprint]) > max(8, 3 * local_noise):
                # SAM can leave a thin bright edge or an interior pinhole.
                # A local, confirmed difference at the caster edge belongs to
                # the movable caster, while the clean edit goes underneath it.
                edge = opaque & ~below & ~protected & ~claimed & (delta > max(7, 3 * local_noise))
                edge &= ndimage.binary_dilation(footprint, iterations=max(2, round(height * .009)))
                footprint |= edge
                offer = np.zeros((*shape, 4), np.uint8)
                offer[footprint, :3] = np.rint(aligned[footprint]).astype(np.uint8)
                offer[footprint, 3] = 255
                offers.append({"name": name, "caster": caster, "hidden_offer": offer, "caster_edge": edge})
    return rows, plate, offers


def _rehome_reflection(owners, stacked, tinted, row, source, clean):
    """Move already observed mixed pixels out of the caster and onto its receiver.

    The transfer exactly preserves the composite first. Normal separation then
    subtracts the supplied or reconstructed receiver below these same pixels.
    Pixels crossed by another layer stay owned where they were.
    """
    if row.get("from_caster") is None or row.get("caster") is None:
        return None
    caster = next((layer for layer in owners if row["caster"] in (layer.name, layer.extra.get("id"))), None)
    if caster is None:
        return None
    donor = stacked.index(caster)
    available = row["from_caster"] & (caster.alpha > 0) & ~tinted
    if row.get("receiver_fill") != "aligned_edit":
        available &= (source[..., :3] != clean[..., :3]).any(axis=-1) | row.get("receiver_open", False)
    for image in (source, clean):
        if image.shape[2] == 4:
            available &= image[..., 3] == 255
    for layer in stacked[donor + 1:]:
        available &= layer.alpha == 0
    reassigned = np.zeros_like(available)
    explicit = row.get("receiver")
    fallback = None
    for below in reversed(stacked[:donor]):
        eligible = below in owners and below.opacity == 1 and (
            explicit in (below.name, below.extra.get("id")) if explicit is not None else below.role == "background")
        if eligible and available.any():
            landing = available if explicit is not None else available & (below.alpha > 0)
            fallback = (below, available & ~landing)
            if landing.any():
                below.rgba = below.rgba.copy()
                below.rgba[landing, :3] = source[landing, :3]
                below.rgba[landing, 3] = 255
                reassigned |= landing
        available &= below.alpha == 0
    if fallback is not None:
        below, holes = fallback
        holes &= ~reassigned
        if holes.any():
            below.rgba = below.rgba.copy()
            below.rgba[holes, :3] = source[holes, :3]
            below.rgba[holes, 3] = 255
            reassigned |= holes
    if reassigned.any():
        caster.rgba = caster.rgba.copy()
        caster.rgba[reassigned] = 0
        if caster.completed is not None:
            caster.completed = caster.completed & ~reassigned
        if caster.made is not None:
            caster.made = np.where(reassigned, 0, caster.made)
    return reassigned if reassigned.any() else None


def handoff_hidden(layers, paint_offers, facts, dest, origin):
    """Save editable paint offers and consume a uniquely identified opaque receiver hole."""
    from PIL import Image

    offers = []
    for row in paint_offers:
        offer = row["hidden_offer"]
        linked = {fact["receiver"] for fact in facts if fact["support_name"] == row["name"]}
        receiver = next(iter(linked)) if len(linked) == 1 else None
        folder = dest / "hidden_offers"
        folder.mkdir(parents=True, exist_ok=True)
        filename = f"{len(offers) + 1:03}.png"
        Image.fromarray(offer).save(folder / filename)
        applied = edge_pixels = 0
        target = layers.get(receiver) if receiver else None
        caster = next((l for l in layers.layers if row["caster"] in (l.name, l.extra.get("id"))), None)
        if (target is not None and caster is not None and caster.visible and caster.opacity == 1
                and caster.blend == "normal" and target.z < caster.z and len(target.ways) < 254):
            hole = (offer[..., 3] == 255) & (caster.alpha == 255) & (target.alpha == 0)
            if hole.any():
                prior = target.completed if target.completed is not None else np.zeros_like(hole)
                made = target.made.copy() if target.made is not None else np.zeros(hole.shape, np.uint8)
                if target.made is None and prior.any():
                    target.ways.append({"way": "prior_completion"})
                    made[prior] = len(target.ways)
                target.ways.append(dict(origin))
                target.rgba = target.rgba.copy()
                target.rgba[hole] = offer[hole]
                made[hole] = len(target.ways)
                target.made = made
                target.completed = prior | hole
                applied = int(hole.sum())
            edge = row["caster_edge"] & (caster.alpha == 0)
            edge &= layers.visible_masks()[target.name] >= .9999
            if edge.any():
                front, touched = normal_pixels(target.rgba, offer, edge, space=layers.space)
                target.rgba = target.rgba.copy()
                caster.rgba = caster.rgba.copy()
                target.rgba[touched, :3] = offer[touched, :3]
                caster.rgba[touched] = front[touched]
                edge_pixels = int(touched.sum())
        offers.append({"image": f"hidden_offers/{filename}", "caster": row["caster"], "receiver": receiver,
                       "pixels": int(np.count_nonzero(offer[..., 3])), "applied_pixels": applied,
                       "caster_edge_pixels": edge_pixels, "origin": origin})
    return offers


def split_normal(layers, source, clean, rows, *, mode="layer"):
    """Place mirrored layers at their receivers and moving particles at the front.

    Only pixels with a single opaque owner can take a matched replacement. At an
    antialiased occluder edge there is no unique attribution to either surface.
    """
    from layer_shadow import shadow_mask

    if source.shape[:2] != clean.shape[:2]:
        raise ValueError("the clean plate must match the picture canvas")
    if mode not in ("layer", "remove"):
        raise ValueError("mode must be layer or remove")
    shape = source.shape[:2]
    report, unresolved = [], []
    owners = [layer for layer in layers.ordered() if layer.visible and layer.blend == "normal"]
    visible = layers.visible_masks()
    # Other blend layers already applied at this pixel cannot be inverted here.
    tinted = np.zeros(shape, bool)
    for layer in layers.layers:
        if layer.visible and layer.blend != "normal" and layer.opacity > 0:
            tinted |= layer.alpha > 0
    for row in rows:
        reassigned = None
        if row["role"] == "reflection":
            stacked = [layer for layer in layers.ordered() if layer.visible and layer.opacity > 0]
            reassigned = _rehome_reflection(owners, stacked, tinted, row, source, clean)
            if reassigned is not None:
                visible = layers.visible_masks()
        mask = shadow_mask(row, shape)
        support = (mask > 0) & ~tinted
        if source.shape[2] == 4:
            support &= source[..., 3] == 255
        if clean.shape[2] == 4:
            support &= clean[..., 3] == 255
        receiver = row.get("receiver")
        eligible = [layer for layer in owners if receiver is None or receiver in (layer.name, layer.extra.get("id"))]
        if row["role"] == "reflection" and receiver is None:
            eligible = [layer for layer in eligible if layer.role == "background"]
        regions = [(layer, support & (visible[layer.name] >= .9999)) for layer in eligible]
        occupied = np.logical_or.reduce([r for _, r in regions]) if regions else np.zeros(shape, bool)
        front, touched = normal_pixels(source, clean, occupied, space=layers.space,
                                       opacity=mask if row.get("mask_kind") == "opacity" else None)
        opened = occupied & row.get("receiver_open", False)
        front[opened, :3] = source[opened, :3]
        front[opened, 3] = 255
        touched |= opened
        if not touched.any():
            unresolved.append({"name": row["name"], "reason": "no_visible_change_on_receiver"})
            continue
        below = [layer.name for layer, region in regions if (region & touched).any()]
        if row["role"] == "reflection" and len(below) > 1:
            # Each reflected fragment must occupy the receiving surface's draw order.
            for layer, region in regions:
                if (region & touched).any():
                    fragment = {**row, "name": f"{row['name'][:53]}_{len(report) + 1}",
                                "receiver": layer.name, "mask": mask * region, "from_caster": None}
                    found, missing = split_normal(layers, source, clean, [fragment], mode=mode)
                    for fact in found:
                        fact["support_name"] = row["name"]
                        fact["reassigned_pixels"] = int(np.count_nonzero(reassigned & region)) if reassigned is not None else 0
                    report.extend(found)
                    unresolved.extend(missing)
            continue
        for layer, region in regions:
            if (region & touched).any():
                layer.rgba = layer.rgba.copy()
                layer.rgba[region & touched, :3] = clean[region & touched, :3]
                unpainted = region & opened
                layer.rgba[unpainted] = 0
                if unpainted.any() and layer.completed is not None:
                    layer.completed = layer.completed & ~unpainted
                if unpainted.any() and layer.made is not None:
                    layer.made = np.where(unpainted, 0, layer.made)
        name, suffix = row["name"], 2
        existing = {layer.name for layer in layers.layers}
        while name in existing:
            name = f"{row['name'][:56]}_{suffix}"
            suffix += 1
        on = below[0] if row["role"] == "reflection" else None
        facts = {"name": name, "support_name": row["name"], "role": row["role"], "on": below, "receiver": on,
                 "caster": row.get("caster"), "source": row.get("source", "support"), "pixels": int(touched.sum()),
                 "occluded_pixels": int(np.count_nonzero(support & ~occupied))}
        if row["role"] == "reflection":
            facts.update(reassigned_pixels=int(np.count_nonzero(reassigned)) if reassigned is not None else 0,
                         open_pixels=int(np.count_nonzero(opened)), **{key: row[key] for key in
                         ("mirror_line", "mirror_scale", "mirror_likeness", "receiver_fill") if key in row})
        if mode == "layer":
            if on is None:
                z = None
            else:
                lower = layers.get(on).z
                upper = min((layer.z for layer in layers.layers if layer.z > lower), default=lower + 1)
                z = (lower + upper) / 2
            layers.add(name, front, role="effect", source={"step": "shadow", **facts}, **({"z": z} if z is not None else {}))
        report.append(facts)
        tinted |= touched
    layers.renumber()
    return report, unresolved


def falling(source, *, proposal=None, colour=(255, 255, 255)):
    """Recover small bright particles on a textured picture with local background samples.

    A caller-supplied support can also cover longer streaks or darker leaves. In those
    areas the same local fill is used, without requiring the particles to be bright.
    """
    import cv2 as cv

    rgb = source[..., :3]
    if proposal is None:
        light = (rgb @ LUMA).astype(np.uint8)
        width = max(5, (min(light.shape) // 85) | 1)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (width, width))
        residual = cv.morphologyEx(light, cv.MORPH_TOPHAT, kernel)
        distance = np.linalg.norm(rgb.astype(np.float32) - colour, axis=-1)
        core = (residual >= 38) & (distance < 100)
        rim = (residual >= 12) & (distance < 220)
        labels, n = ndimage.label(rim, np.ones((3, 3), bool))
        sizes = np.bincount(labels.ravel())
        hits = np.bincount(labels[core], minlength=n + 1)
        good = (hits >= 2) & (sizes <= width * width * 2) & (hits >= .12 * sizes)
        good[0] = False
        support = good[labels]
    else:
        support = np.asarray(proposal) >= .5
        if support.shape != rgb.shape[:2]:
            raise ValueError("the proposal must match the picture canvas")
    if source.shape[2] == 4:
        support &= source[..., 3] == 255
    plate = source.copy()
    # A dense mask can describe the whole scene (for example, the stairs behind
    # rain). Local fill needs more visible receiver than hole to work from.
    if support.any() and support.mean() <= .5:
        filled = cv.inpaint(np.ascontiguousarray(rgb), support.astype(np.uint8), 3, cv.INPAINT_TELEA)
        plate[support, :3] = filled[support]
    return plate, support
