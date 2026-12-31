"""Fixed parents, rounded roots, and containment checks for guarded joints."""

import math

import numpy as np
from scipy import ndimage

import layer_motion

GROUNDS = {"white": (255, 255, 255), "black": (0, 0, 0), "magenta": (255, 0, 255), "grey": (128, 128, 128)}


def parent_lock(rest, posed, pivot, width):
    """Count changed visible pixels outside the root, including outline movement."""
    y, x = np.ogrid[:rest.shape[0], :rest.shape[1]]
    outside = (x - pivot[0]) ** 2 + (y - pivot[1]) ** 2 > (.75 * width) ** 2
    occupied = (rest[..., 3] > 0) | (posed[..., 3] > 0)
    return {"parent_px": int((outside & occupied & np.any(rest != posed, axis=2)).sum()),
            "parent_outline_px": int((outside & ((rest[..., 3] >= 128) != (posed[..., 3] >= 128))).sum())}


def _round_base(source, parent, pivot, width, front):
    """Alpha and colour for a local concealed root or a soft skirt in parent colour."""
    y, x = np.ogrid[:source.shape[0], :source.shape[1]]
    radius = .5 * width
    distance = np.hypot(x - pivot[0], y - pivot[1])
    feather = np.clip((radius + .5 - distance) / max(2, .12 * radius), 0, 1)
    alpha = np.where((source[..., 3] == 0) & (parent[..., 3] == 255),
                     np.rint(feather * 255), 0).astype(np.uint8)
    if front:
        return alpha, parent[..., :3]
    own = source[..., 3] >= 224
    if not own.any():
        return np.zeros_like(alpha), source[..., :3]
    nearest = ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True)
    return alpha, source[tuple(nearest)][..., :3]


def _patch_parent(parent, child, pivot, width):
    """Fill only the part of a local parent recess hidden by opaque foreground."""
    y, x = np.ogrid[:parent.shape[0], :parent.shape[1]]
    near = (x - pivot[0]) ** 2 + (y - pivot[1]) ** 2 <= (.70 * width) ** 2
    surface = parent[..., 3] >= 224
    sizes = [max(2, round(.24 * width)), max(2, round(.24 * width))]
    closed = ndimage.binary_fill_holes(ndimage.maximum_filter(surface, size=sizes))
    closed = ndimage.minimum_filter(closed, size=sizes)
    fill = near & closed & (parent[..., 3] == 0) & (child[..., 3] == 255)
    if not fill.any():
        return fill, None
    nearest = ndimage.distance_transform_edt(~surface, return_distances=False, return_indices=True)
    colour = parent[tuple(nearest)][..., :3]
    return fill, ndimage.gaussian_filter(colour.astype(np.float32), (max(1, .035 * width),) * 2 + (0,))


def closed_contact(cover, part, width, local):
    """Close narrow gaps at the contact, with an inset for the silhouette antialiasing."""
    import cv2

    a, b = cover >= 128, part >= 128
    union = a | b
    reach = max(2, round(.11 * width))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    sealed = cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    near_both = (ndimage.distance_transform_edt(~a) <= reach) & (ndimage.distance_transform_edt(~b) <= reach)
    outline = union | (sealed & near_both & local)
    inside = (ndimage.distance_transform_edt(np.pad(outline, 1))[1:-1, 1:-1] >= 2) & near_both & local
    return outline, inside


def _ground_counts(rgba, inside):
    """Compare each coloured-ground plate under the rendered contact."""
    alpha = rgba[..., 3].astype(np.uint16)
    transmits = 255 - alpha
    # Black is the common reference; compare it to both nonblack plates.
    colour = rgba[..., :3].astype(np.uint16) * alpha[..., None]
    black = (colour + 127) // 255
    counts = {}
    for name, bg in GROUNDS.items():
        if name == "black":
            counts[name] = int((inside & (transmits > 0)).sum())
        else:
            plate = (colour + transmits[..., None] * np.asarray(bg, np.uint16) + 127) // 255
            counts[name] = int((inside & np.any(plate != black, axis=2)).sum())
    return counts


def _contact(source, tree, row):
    """Where a joint is looked at: pivot, width, the pixels nearer to it than to a neighbouring joint, and
    a three-degree sweep of its range. None where the two sides bend as one, or a layer is not plainly drawn."""
    child_name, parent_name = row["name"], row["parent"]
    if not all(layer.visible and layer.blend == "normal" and layer.opacity == 1
               for layer in (source.get(child_name), source.get(parent_name))):
        return None
    pin = row["joint"]
    pivot = np.array([pin["x"], pin["y"]], dtype=float)
    width = max(8., 2 * float(pin.get("half") or 16))
    group = layer_motion.bend_members(tree).get(child_name)
    if group and group["driver"] == child_name:
        pivot = np.asarray(group["pivot"])
        width = np.linalg.norm(np.diff(group["zone"], axis=0)[0])
    if group and parent_name in group["members"]:
        return None  # The shared bend already closes this joint.
    # The sweep is local, but account for the motion of every added pixel.
    y, x = np.ogrid[:source.height, :source.width]
    distance = np.hypot(x - pivot[0], y - pivot[1])
    local = np.full(distance.shape, True)
    for other in tree["parts"]:
        pin = other.get("joint")
        if (other["name"] != child_name and pin and other.get("motion")
                and {other["name"], other.get("parent")} & {child_name, parent_name}):
            local &= distance <= np.hypot(x - pin["x"], y - pin["y"])
    lo, hi = row["motion"]["range"]
    angles = np.unique(np.r_[np.linspace(lo, hi, max(2, math.ceil((hi-lo)/3) + 1)), 0])
    return pivot, width, local, angles


def _depth_behind(layers, tree, names):
    """A free depth right behind `names`. Layers that share a bend are drawn as one, so nothing goes between them."""
    groups, order = layer_motion.bend_members(tree), layers.ordered()
    at = min(i for i, layer in enumerate(order) if layer.name in names)
    while at and order[at].name in groups and groups.get(order[at-1].name) is groups[order[at].name]:
        at -= 1
    if not at:
        return float(order[0].z - 1)
    low, high = order[at-1].z, order[at].z
    if not low < low + (high - low) / 2 < high:
        for i, layer in enumerate(order):
            layer.z = float(2 * i)
        low, high = order[at-1].z, order[at].z
    return float(low + (high - low) / 2)


def line(source, result, tree, row, *, root, render, record, model_paint=None, source_path=None):
    """Under-paint what opens at one joint via `joint_under`, then close any residual gap behind both parts.

    `source` is the set as cut and `result` the set as painted. For rotational/bending joints,
    `joint_under` continues the measured outlines of the behind-part and moving root into hidden
    rest space (and runs masked generation when `model_paint` is supplied). Any remaining opening
    (such as a narrow slide joint) receives a parented lining layer behind both parts and any
    shared bend group. Audits on white, black, magenta and mid-grey.
    """
    import joint_under

    contact = _contact(source, tree, row)
    if contact is None:
        return {}
    pivot, width, local, angles = contact
    child, cover = row["name"], row["parent"]
    motion_kind = (row.get("motion") or {}).get("kind")

    under_px = 0
    under_way = None
    under_rejected = None
    if motion_kind in ("turn", "swing", "bend") and row.get("joint") and (row.get("motion") or {}).get("range"):
        hidden, rep = joint_under.run_joint(source, tree, child, step=5.0)
        target_name = (rep.get("shape") or {}).get("target_layer")
        if target_name and target_name in result.names():
            src_la = hidden.get(target_name)
            dst_la = result.get(target_name)
            apply_m = local & (src_la.alpha > 0) & (source.get(target_name).alpha == 0)
            if apply_m.any():
                before = result.composite()
                previous = dst_la.rgba[apply_m].copy()
                dst_la.rgba[apply_m] = src_la.rgba[apply_m]
                if not np.array_equal(result.composite(), before):
                    dst_la.rgba[apply_m] = previous
                    under_rejected = ["rest composite changed"]
                else:
                    kind = (rep.get("shape") or {}).get("joint_kind", "divided")
                    record(dst_la, apply_m, {
                        "way": "source_cap" if kind == "divided" else "redraw",
                        "engine": "joint_under",
                        "from": kind,
                        "why": f"under-painted {kind} for {child}",
                    })
                    under_px = int(apply_m.sum())
                    under_way = "source_cap" if kind == "divided" else "redraw"

    order = [layer.name for layer in source.ordered()]
    # Under-paint is clipped to the contact; retain the established fallback
    # for long foreground drapes and for paint rejected at rest.
    drape = root and order.index(child) > order.index(cover)
    x, y = pivot
    radius = .85 * width
    left, top = np.maximum(0, np.floor([x-radius, y-radius]).astype(int))
    right, bottom = np.minimum((source.width, source.height), np.ceil([x+radius, y+radius]).astype(int) + 1)
    box = int(left), int(top), int(right), int(bottom)
    area = np.s_[top:bottom, left:right]
    scope = local[area] & (np.hypot(*np.meshgrid(np.arange(left, right) - x,
                                                 np.arange(top, bottom) - y)) <= .72 * width)
    allowed = scope.copy()
    needed = np.zeros_like(allowed)
    poses = []
    names = {child, cover}
    source_names = source.names()
    existing_liners = [row["name"] for row in tree["parts"]
                       if row["name"] in source_names and row.get("parent") in names
                       and row["name"].startswith(f"{child[:44]}_")
                       and any(way.get("engine") == "joint_guard" and way.get("why", "").endswith("lining behind contact")
                               for way in source.get(row["name"]).ways)]
    rest = render(source, tree, {child: 0}, names=names, box=box)
    source_fringe = (rest[..., 3] > 0) & (rest[..., 3] < 255)
    for value in angles:
        values = {child: float(value)}
        parent_alpha = render(result, tree, values, names={cover}, box=box)[..., 3]
        child_alpha = render(result, tree, values, names={child}, box=box)[..., 3]
        pair = render(result, tree, values, names=names | set(existing_liners), box=box)
        outline, inside = closed_contact(parent_alpha, child_alpha, width, scope)
        inside &= ~source_fringe
        needed |= inside & (pair[..., 3] < 255)
        allowed &= outline
        poses.append((values, pair, inside, outline))
    # Repainting only beneath opaque source pixels preserves the exact rest plate.
    allowed &= rest[..., 3] == 255
    patch = ndimage.binary_dilation(needed & allowed) & allowed
    donor = source.get(cover).rgba
    opaque = donor[..., 3] >= 224
    names_added = []
    pixels_added = 0

    def add_liner(which, paint):
        nonlocal pixels_added
        existing = result.names()
        stem = f"{child[:44]}_{which}_lining"
        name = next(candidate for i in range(len(result.layers) + 1)
                    if (candidate := stem if i == 0 else f"{stem}_{i+1}") not in existing)
        nearest = ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
        colour = donor[tuple(nearest)][..., :3]
        tone = ndimage.gaussian_filter(colour.astype(np.float32), (1.2, 1.2, 0))
        rgba = np.zeros_like(donor)
        rgba[paint, :3] = np.rint(tone[paint] * (1 if root else .64)).astype(np.uint8)
        rgba[paint, 3] = 255
        lining = result.add(name, rgba, z=_depth_behind(result, tree, {child, cover}), role="part")
        carrier = next(r for r in tree["parts"] if r["name"] == (child if which == "moving" else cover))
        tree["parts"].append({"name": name, "parent": carrier["name"],
                              **{key: carrier[key] for key in ("role", "material") if key in carrier}})
        record(lining, paint, {"way": "continue", "engine": "joint_guard", "why": f"{which} lining behind contact"})
        names_added.append(name)
        pixels_added += int(paint.sum())

    def full_mask(mask):
        paint = np.zeros((source.height, source.width), dtype=bool)
        paint[area] = mask
        return paint

    drape_px = 0
    behind_drape = np.zeros_like(patch)
    if drape and opaque.any():
        import cv2

        reach = max(2, round(width / 4))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
        closed = cv2.morphologyEx(opaque.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        under = closed & ~opaque & (source.get(child).alpha == 255) & local
        under &= ndimage.distance_transform_edt(~opaque) <= reach
        under[area] &= ~scope
        if under.any():
            add_liner("drape", under)
            drape_px = int(under.sum())
            behind_drape[:] = under[area]
    if patch.any() and opaque.any():
        add_liner("fixed", full_mask(patch))
    elif not opaque.any():
        patch.fill(False)
    if (needed & ~patch).any() and opaque.any():
        sy, sx = np.nonzero(scope & (rest[..., 3] == 255))
        xy = np.column_stack([sx + left, sy + top])
        safe = np.ones(len(xy), dtype=bool)
        helps = np.zeros_like(safe)
        for values, pair, inside, outline in poses:
            at = layer_motion.points(tree, child, values, xy) - [left, top]
            coords = [at[:, 1], at[:, 0]]
            distance = ndimage.distance_transform_edt(np.pad(outline, 1))[1:-1, 1:-1]
            safe &= ndimage.map_coordinates(distance, coords, order=1, mode="constant") >= 2
            want = inside & (pair[..., 3] < 255) & ~patch
            helps |= ndimage.map_coordinates(ndimage.binary_dilation(want), coords, order=0, mode="constant")
        mobile = np.zeros_like(patch)
        mobile[sy[safe & helps], sx[safe & helps]] = True
        if mobile.any():
            add_liner("moving", full_mask(mobile))
            moving_name = names_added[-1]
            # Filtered texture alpha must also remain inside the closed envelope.
            if any(np.any((render(result, tree, values, names={moving_name}, box=box)[..., 3] >= 128) & ~outline)
                   for values, _, _, outline in poses):
                result.layers.remove(result.get(moving_name))
                tree["parts"].pop()
                names_added.pop()
                pixels_added -= int(mobile.sum())

    def audit():
        maxima = dict.fromkeys(GROUNDS, 0)
        before = failed = spill = 0
        for values, pair, inside, outline in poses:
            before = max(before, int((inside & (pair[..., 3] < 255)).sum()))
            final = (render(result, tree, values, names=names | set(existing_liners) | set(names_added), box=box)
                     if names_added else pair)
            spill = max(spill, int(((final[..., 3] >= 128) & (pair[..., 3] < 128) & ~(outline | behind_drape)).sum()))
            counts = _ground_counts(final, inside)
            failed += bool(max(counts.values()))
            for ground, count in counts.items():
                maxima[ground] = max(maxima[ground], count)
        return before, maxima, failed, spill

    before, maxima, failed, spill = audit()
    if spill and names_added and "_moving_lining" in names_added[-1]:
        name = names_added.pop()
        lining = result.get(name)
        pixels_added -= int((lining.alpha > 0).sum())
        result.layers.remove(lining)
        tree["parts"].pop()
        before, maxima, failed, spill = audit()
    out = {"lining_layers": names_added, "under_painted_px": under_px, "under_way": under_way,
           "lining_px": pixels_added, "drape_lining_px": drape_px, "ground_before_px": before,
           "ground_px": maxima, "poses_with_ground": failed, "lining_spill_px": spill}
    if under_rejected:
        out["under_rejected"] = under_rejected
    return out


def finish(source, result, tree, row, *, root, render, record):
    """Retain only hidden paint that fits the posed outline on a three-degree sweep."""
    child_name, parent_name = row["name"], row["parent"]
    child, parent = (source.get(n) for n in (child_name, parent_name))
    moved, cover = (result.get(n) for n in (child_name, parent_name))
    contact = _contact(source, tree, row)
    if contact is None:
        return None
    pivot, width, local, angles = contact
    group = layer_motion.bend_members(tree).get(child_name)
    order = [part.name for part in source.ordered()]
    front = order.index(child_name) > order.index(parent_name)
    originals = {child_name: child, parent_name: parent}
    targets = {child_name: moved, parent_name: cover}
    parent_rest = np.where(local[..., None], parent.rgba, cover.rgba) if root else None
    for name, output in targets.items():
        original = originals[name]
        # Start a root from the source, clearing older extensions on its side
        # of the cut. Other joints retain their own painted overlap.
        preserve = local if root else (original.alpha > 0) & local
        output.rgba[preserve] = original.rgba[preserve]
    skirt_px = 0
    if root:
        alpha, colour = _round_base(child.rgba, parent.rgba, pivot, width, front)
        skirt = (alpha > 0) & local
        moved.rgba[skirt, :3] = colour[skirt]
        moved.rgba[skirt, 3] = alpha[skirt]
        # In front the skirt repeats what the picture shows of the carrier there: seen paint, so not `made`.
        if front:
            skirt_px = int(skirt.sum())
        else:
            record(moved, skirt, {"way": "continue", "engine": "joint_guard", "why": "round root skirt"})
    if root and front:
        fill, colour = _patch_parent(parent.rgba, child.rgba, pivot, width)
        fill &= local
        if fill.any():
            cover.rgba[fill, :3] = np.rint(colour[fill]).astype(np.uint8)
            cover.rgba[fill, 3] = 255
            record(cover, fill, {"way": "continue", "engine": "joint_guard", "why": "parent surface behind root"})
    ref = source.copy()
    # Repaired parent belongs to the fixed body, so it is part of the allowed union.
    if root:
        ref.get(parent_name).rgba[:] = cover.rgba
    lo, hi = row["motion"]["range"]
    candidates = {}
    for name, output in targets.items():
        y, x = np.where(local & (originals[name].alpha == 0) & (output.alpha > 0))
        if root and name == parent_name:
            continue
        if len(x):
            other = parent if name == child_name else child
            candidates[name] = [y, x, np.column_stack([x, y]), other.alpha[y, x] == 255]
    box = (0, 0, source.width, source.height)
    if candidates:
        low, high = [], []
        for angle in angles:
            for name, (_, _, points, _) in candidates.items():
                xy = layer_motion.points(tree, name, {child_name: float(angle)}, points)
                low.append(xy.min(axis=0))
                high.append(xy.max(axis=0))
        left, top = np.maximum(0, np.floor(np.min(low, axis=0)).astype(int) - 4)
        right, bottom = np.minimum((source.width, source.height), np.ceil(np.max(high, axis=0)).astype(int) + 5)
        box = (left, top, right, bottom)
        if left >= right or top >= bottom:
            return None
    trimmed = 0
    mesh_bounds = {child_name: moved.bbox()} if group and moved.bbox() else None
    for angle in angles if candidates else ():
        values = {child_name: float(angle)}
        envelope = render(ref, tree, values, names={child_name, parent_name}, box=box, bend_bounds=mesh_bounds)[..., 3]
        interior = ndimage.distance_transform_edt(np.pad(envelope >= 128, 1))[1:-1, 1:-1]
        for name, (_, _, points, keep) in candidates.items():
            xy = layer_motion.points(tree, name, values, points) - [box[0], box[1]]
            margin = ndimage.map_coordinates(interior, [xy[:, 1], xy[:, 0]], order=1, mode="constant", cval=0)
            keep &= margin >= 1.5
    for name, (y, x, _, keep) in candidates.items():
        removed = y[~keep], x[~keep]
        targets[name].rgba[removed] = originals[name].rgba[removed]
        trimmed += int((~keep).sum())
    for output in targets.values():
        if output.made is not None:
            output.made[output.alpha == 0] = 0
            output.completed = output.made > 0
    fixed = {**parent_lock(parent_rest, cover.rgba, pivot, width), "skirt_px": skirt_px} if root else {}
    def spill(sample_angles):
        peak = 0
        # Compare the two masks on the posed part's actual mesh. A texture
        # bounds change alone can otherwise move an interpolated edge pixel.
        bounds = {child_name: moved.bbox()} if group and moved.bbox() else None
        for angle in sample_angles:
            values = {child_name: float(angle)}
            silhouette = render(ref, tree, values, names={child_name, parent_name}, box=box, bend_bounds=bounds)[..., 3]
            final = render(result, tree, values, names={child_name, parent_name}, box=box, bend_bounds=bounds)[..., 3]
            peak = max(peak, int(((final >= 128) & (silhouette < 128)).sum()))
        return peak

    before_peak = after_peak = spill(angles) if candidates else 0
    if root:
        # The fixed parent uses no motion driven by this joint. Check both ends
        # independently of the child's cap coverage.
        for angle in (lo, hi):
            values = {child_name: float(angle)}
            posed_parent = render(result, tree, values, names={parent_name})
            fixed_now = parent_lock(cover.rgba, posed_parent, pivot, width)
            for key, count in fixed_now.items():
                fixed[key] = max(fixed[key], count)
    if after_peak:
        # Sampling can spread alpha beyond even a conservatively trimmed analytic cap.
        # Fall back to the original ownership for the affected added paint.
        for name, (y, x, _, keep) in candidates.items():
            targets[name].rgba[y, x] = originals[name].rgba[y, x]
            trimmed += int(keep.sum())
            if targets[name].made is not None:
                targets[name].made[y, x] = 0
                targets[name].completed = targets[name].made > 0
        after_peak = spill(angles)
    return {"driver": child_name, "cover": parent_name, "root": root, "trimmed_px": trimmed,
            "tested_poses": len(angles), "raster_fallback_px": before_peak,
            "shard_px": after_peak, **fixed}
