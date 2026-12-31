"""Fit a known-background photo rim in normal sections of an ordered contour."""
from __future__ import annotations

LINE = 24 / 255         # a line at the rim lies at least this far from every mix of the ground and the paint inside it


def _arcs(points):
    """Split a closed contour at persistent turns, ignoring single-pixel stairs."""
    import numpy as np

    if len(points) < 16:
        return [(np.arange(len(points)), "wrap")]
    before = points - np.roll(points, 4, axis=0)
    after = np.roll(points, -4, axis=0) - points
    turn = (before * after).sum(axis=1) / np.maximum(
        np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1), 1)
    corners = []
    for i in np.argsort(turn):
        if turn[i] > .45:
            break
        if all(min(abs(i - j), len(points) - abs(i - j)) > 8 for j in corners):
            corners.append(i)
    if not corners:
        return [(np.arange(len(points)), "wrap")]
    ends = sorted(corners)
    return [(np.arange(lo, hi) % len(points), "nearest")
            for lo, hi in zip(ends, ends[1:] + [ends[0] + len(points)])]


def _one_line(width, least, mode):
    """The width (px) along an arc without jumps, 0 for each stretch of line that is nowhere wider than `least`: a line whose width
    lies near that limit is followed as a whole or not at all."""
    import numpy as np
    from scipy import ndimage as ndi

    on = ndi.binary_closing(np.pad(width > 0, 8, mode="wrap" if mode == "wrap" else "edge"), np.ones(9))[8:-8]
    ids, count = ndi.label(on)
    if mode == "wrap" and count > 1 and on[0] and on[-1]:
        ids[ids == ids[-1]] = ids[0]
    most = ndi.maximum(width, ids, range(count + 1)) if count else np.zeros(1)
    line = on & (np.asarray(most)[ids] > least)
    share = ndi.gaussian_filter1d((line & (width > 0)).astype(float), 4, mode=mode)
    even = ndi.gaussian_filter1d(np.where(line, width, 0.), 4, mode=mode) / np.maximum(share, 1e-6)
    return np.where(line, even, 0)


def seen_ink(picture, plate, reach):
    """bool (H, W): the ink of drawn lines at most `reach` px wide. It is far darker than the paint on either side and than `plate`,
    the picture without the thing: a line that `plate` shows too is that of a hand on the thing."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi

    light = np.ascontiguousarray(picture[..., :3]).mean(axis=2, dtype=np.float32)
    ink = light < .5 * cv2.morphologyEx(light, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach + 3,) * 2))
    return ink if plate is None else ink & (light < .5 * ndi.minimum_filter(plate[..., :3].mean(axis=2, dtype=np.float32), 3))


def outer_line(picture, plate, mark, reach, least=0):
    """bool (H, W): what `mark` leaves out of the dark line round it (`drawn_line`)."""
    return drawn_line(picture, plate, mark, reach, least)[1]


def _rim(on):
    """The outermost pixels of `on`, without those at the picture's own edge."""
    import numpy as np
    from scipy import ndimage as ndi

    return on & ~ndi.binary_erosion(on, np.ones((3, 3)), border_value=1)


def drawn_line(picture, plate, mark, reach, least=0):
    """(inside, outside), bool (H, W): the dark line round `mark`, as far as it lies in it and what it leaves out. Section by section the line runs outward as long as its
    paint does, at most `reach` px, and the usual width along the outline counts: a joint of the wall that meets the line, or
    dark cloth beside it, does not widen it. It has less than half the light of `plate`, the
    picture without the thing: a shade has more, and paint that both show is not its line.
    A line that ends within `least` px all along is left to the caller. Only a stretch that runs on and shows ink (`seen_ink`) is one:
    the dark tip of a feather and a dark doorway behind a rock are not."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi

    has, out = np.zeros((2, *mark.shape), bool)
    if min(mark.shape) < 2 or not mark.any() or mark.all():
        return has, out
    rows, cols = np.flatnonzero(mark.any(axis=1)), np.flatnonzero(mark.any(axis=0))
    win = tuple(slice(max(0, int(v[0]) - reach - 9), int(v[-1]) + reach + 10) for v in (rows, cols))
    on, seen = mark[win], picture[win][..., :3].astype(np.float32) / 255
    drawn = seen_ink(picture[win], None if plate is None else plate[win], reach)
    drawn &= cv2.distanceTransform((~_rim(on)).astype(np.uint8), cv2.DIST_L2, 5) <= reach + 2
    if not drawn.any():
        return has, out
    outward, nearest = ndi.distance_transform_edt(~on, return_indices=True)
    distance = ndi.gaussian_filter((ndi.distance_transform_edt(on) - outward).astype(np.float32), 1)
    dy, dx = np.gradient(distance)
    span = np.arange(-reach - 2, 7)
    zero = int(np.flatnonzero(span == 0)[0])
    width, depth = np.zeros((2, *on.shape), np.float32)
    ink = np.zeros((*on.shape, 3), np.float32)
    for contour in cv2.findContours(on.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        points = contour[:, 0, ::-1]
        if len(points) < 16:
            continue
        at = tuple(points.T)
        norm = np.stack((dy[at], dx[at]))
        norm /= np.maximum(np.linalg.norm(norm, axis=0), 1e-5)
        coords = points.T[:, :, None] + norm[:, :, None] * span
        lay = lambda raster: np.stack([ndi.map_coordinates(c, coords, order=1, mode="nearest") for c in np.moveaxis(raster, -1, 0)], axis=-1)  # noqa: E731
        paint = lay(seen)
        light = paint.mean(axis=-1)
        near = slice(zero - 2, zero + 3)
        start = zero - 2 + light[:, near].argmin(axis=1)
        line = paint[np.arange(len(points)), start]
        lined = light[:, zero + 4:].max(axis=1) - line.mean(axis=1) > LINE
        same = (np.abs(paint - line[:, None]).max(axis=-1) < LINE)
        within = np.array([np.argmin(np.append(row[at_:], False)) for row, at_ in zip(same, start)])      # px inward, likewise
        if plate is not None:
            same &= light < .5 * lay(plate[win][..., :3].astype(np.float32) / 255).mean(axis=-1)
        run = np.array([np.argmin(np.append(row[at_::-1], False)) for row, at_ in zip(same, start)])      # px outward from the line's middle
        wide = zero - start + run - 1.0
        known = lined & (run > 0) & (wide <= reach)
        if known.any():         # much more than the line's width elsewhere: what is as dark beside it is a shadow or dark cloth
            full = run + within - 1
            wide = np.where(known & (full > 2 * np.median(full[known])), np.maximum(np.median(full[known]) - (full - wide), 0), wide)
        for arc, mode in _arcs(points):
            around = np.lib.stride_tricks.sliding_window_view(np.pad(np.where(known[arc], wide[arc], np.nan), 8, mode="wrap" if mode == "wrap" else "edge"), 17)
            enough = np.isfinite(around).mean(axis=1) >= .6
            usual = np.nanmedian(np.where(enough[:, None], around, 0), axis=1)
            usual[~lined[arc]] = 0
            width[at[0][arc], at[1][arc]] = _one_line(usual, least, mode)
            deep = np.where(known[arc], (start - zero + within)[arc], np.nan)
            around = np.lib.stride_tricks.sliding_window_view(np.pad(deep, 8, mode="wrap" if mode == "wrap" else "edge"), 17)
            depth[at[0][arc], at[1][arc]] = np.where(lined[arc] & enough, np.nanmedian(np.where(enough[:, None], around, 0), axis=1), 0)
        ink[at] = line
    here = tuple(nearest)
    inked = np.abs(seen - ink[here]).max(axis=-1) < 2 * LINE
    has[win] = on & inked & (distance <= depth[here] + .5)
    inky = ~on & inked
    line = inky & (outward <= width[here] + .5)
    line |= inky & (outward <= reach) & ndi.binary_closing(line, np.ones((5, 5)))       # no nick where a turn parts the sections
    # The soft step from the mark's own paint to a line that lies all outside it goes along, or a slit opens between the two.
    out[win] = line | ~on & (outward <= np.minimum(width[here] - .5, 2.5)) & ndi.binary_dilation(line, np.ones((5, 5)))
    both = has[win] | out[win]
    near = cv2.dilate(both.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach + 1,) * 2))       # over short breaks
    ids, count = ndi.label(near, np.ones((3, 3)))
    ids[~both] = 0
    long = [at is not None and max(e.stop - e.start for e in at) >= 6 * reach for at in ndi.find_objects(ids, count)]
    share = np.bincount(ids[drawn], minlength=count + 1)[1:] / np.maximum(np.bincount(ids.ravel(), minlength=count + 1)[1:], 1)
    runs = np.array([False, *(np.array(long, bool) & (share >= .25))])[ids]
    has[win] &= runs
    out[win] &= runs
    return has, out


def fit(picture, plate, mark, learned, guide, band, blend_space, told=None):
    """Fit the centre and width of a monotone alpha ramp along each marked rim."""
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from checks.colour import linear_to_srgb_unit, srgb_to_linear

    def rgb(raster):
        a = raster[..., :3].astype(np.float32) / 255
        return srgb_to_linear(a).astype(np.float32) if blend_space == "linear" else a

    out = np.dstack((picture[..., :3], np.where(mark, 255, 0).astype(np.uint8)))
    out[guide == 0] = 0
    rim = guide == 128
    h, w = mark.shape
    if h < 2 or w < 2 or not rim.any() or not mark.any() or mark.all():
        return out
    reach = max(3, min(band, 16))
    ry, rx = np.nonzero(rim)
    pad = max(band, reach) + reach + 8
    y0, y1 = max(0, int(ry.min()) - pad), min(h, int(ry.max()) + pad + 1)
    x0, x1 = max(0, int(rx.min()) - pad), min(w, int(rx.max()) + pad + 1)
    win = np.s_[y0:y1, x0:x1]
    source, backing = rgb(picture[win]), rgb(plate[win])
    mark_w, learned_w, rim_w = mark[win], learned[win], rim[win]
    outside = ~mark_w
    distance = ndi.distance_transform_edt(mark_w) - ndi.distance_transform_edt(outside)
    distance -= .5 * np.sign(distance)
    # Filtering the signed distance dequantizes the half-pixel contour
    # before it is rasterized. Keep the offset anchored to each corner.
    distance = ndi.gaussian_filter(distance.astype(np.float32), .7)
    dy, dx = np.gradient(distance)
    contours, _ = cv2.findContours(mark_w.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    real_edge = mark_w & ~ndi.binary_erosion(mark_w, border_value=1)
    lookup = np.full(mark_w.shape, -1, np.int32)
    offsets, widths, paints, strands, thin, lines = [], [], [], [], [], []
    span = np.arange(-reach, reach + 4, dtype=np.float32)
    limit = min(7, max(2, band // 2))
    centre_grid = np.arange(-limit, limit + .25, .5)
    width_grid = np.unique(np.clip([1.3, 1.8, 2.5, 3.5, 5, 7, 10, 14, 20], 1, 2 * reach))
    for contour in contours:
        points = contour[:, 0, ::-1]
        n = len(points)
        at = tuple(points.T)
        norm = np.stack((dy[at], dx[at]))
        norm /= np.maximum(np.linalg.norm(norm, axis=0), 1e-5)
        origin = points.T - norm * distance[at]
        coords = origin[:, :, None] + norm[:, :, None] * span

        def sample(channel):
            return ndi.map_coordinates(channel, coords, order=1, mode="nearest")

        seen = np.stack([sample(channel) for channel in np.moveaxis(source, -1, 0)], axis=-1)
        ground = np.stack([sample(channel) for channel in np.moveaxis(backing, -1, 0)], axis=-1)
        prior = np.clip(sample(learned_w), 0, 1)
        own = sample(mark_w.astype(np.float32))
        heard = np.ones(n, bool) if told is None else sample(told[win].astype(np.float32))[:, :reach + 1].min(axis=1) >= 1
        inside = (span >= 2) & (sample(distance) >= 1.25)
        inside &= np.logical_and.accumulate((span < 1) | (own >= .9), axis=1)
        sure = inside & (prior >= .96)
        has_anchor = inside.any(axis=1)
        anchor = np.where(sure.any(axis=1), sure.argmax(axis=1),
                          np.where(has_anchor, inside.argmax(axis=1), own.argmax(axis=1)))
        deeper = np.minimum(anchor + 1, len(span) - 1)
        anchor = np.where(inside[np.arange(n), deeper], deeper, anchor)
        paint = seen[np.arange(n), anchor]
        mix = seen - ground

        def explain():
            axis = paint[:, None] - ground
            energy = np.sum(axis**2, axis=-1)
            share = np.clip(np.sum(mix * axis, axis=-1) / np.maximum(energy, 1e-6), 0, 1)
            return energy, share, np.linalg.norm(mix - share[..., None] * axis, axis=-1)

        energy, share, residual = explain()
        # A drawn line is neither the ground nor the paint two pixels in, nor a
        # mix of both. Then the edge has the line's paint, not what it encloses.
        # Where the cutout does not vouch for it, it is darker than both.
        darker = np.minimum(ground, paint[:, None]).mean(axis=-1) - seen.mean(axis=-1) > LINE
        apart = residual * (((prior >= .5) | darker) & (span <= span[anchor, None]) & has_anchor[:, None])
        peak = apart.max(axis=1)
        inked = peak > LINE
        first = (apart >= .85 * peak[:, None]).argmax(axis=1)
        # Over ground as dark as itself a line does not show. It runs on
        # there as it does before and after, if the picture is as dark.
        dim = ((paint[:, None].mean(axis=-1) - seen.mean(axis=-1) > LINE) & (np.abs(span) <= 2)).any(axis=1)
        for arc, mode in _arcs(points):
            def near(values, sigma):
                return ndi.gaussian_filter1d(values.astype(np.float32), sigma=sigma, mode=mode)
            sound = inked[arc] & (near(inked[arc], 4) > .5)
            usual = near(sound * first[arc], 8) / np.maximum(near(sound, 8), 1e-6)
            through = ~sound & dim[arc] & has_anchor[arc] & (near(sound, 8) > .2)
            first[arc] = np.where(through, np.rint(usual), first[arc])
            inked[arc] = sound | through
        anchor = np.where(inked, first, anchor)
        paint = np.where(inked[:, None], seen[np.arange(n), anchor], paint)
        energy, share, residual = explain()
        cut, prior = prior, np.where(inked[:, None] & (span >= span[anchor, None]), 1, prior)
        weight = energy / (energy + .01) / (1 + (residual / .06)**2)
        weight *= (span <= span[anchor, None]) & has_anchor[:, None]
        # A line that runs on into a shadow or cloth as dark as itself does not end here: its neighbours or the mark tell where.
        weight[inked & (np.abs(seen - paint[:, None]).max(axis=-1) < LINE)[:, :reach + 1].all(axis=1)] = 0
        outside_samples = (span >= -reach) & (span <= -max(3, reach // 2))
        ground_error = np.median(np.abs(mix[:, outside_samples]).max(axis=-1), axis=1)
        # Detail with repeated transitions within this part is not a single ramp.
        # Ignore exits out the far side of a narrow part such as a strap tip.
        in_part = np.logical_and.accumulate((span < 1) | (own >= .5), axis=1)
        reversals = ((np.diff(prior, axis=1) < -.17) & in_part[:, :-1] & in_part[:, 1:]).sum(axis=1)
        detail = reversals >= 2
        unresolved = ~has_anchor
        center, width, cleaner = np.zeros(n, np.float32), np.full(n, 1.8, np.float32), np.zeros(n, bool)
        for arc, mode in _arcs(points):
            def along(values):
                return ndi.gaussian_filter1d(values, sigma=4, axis=0, mode=mode)
            w, observed, learn = weight[arc], share[arc], prior[arc]
            support = along(w.sum(axis=1))
            uncertain = support < 1.2
            # A differently painted exterior cannot support a broad band.
            # Fold its disagreement into the width fit along the whole arc.
            drift = along(ground_error[arc])
            edge_step = np.maximum(0, observed[:, 2:] - observed[:, :-2])
            sharpness = along(np.max(edge_step, axis=1))
            unbacked = (span < np.where(inked[arc], span[anchor[arc]] - 1, 0)[:, None]) & (learn < .05)
            best = np.full(len(arc), np.inf)
            for shift in centre_grid:
                for size in width_grid:
                    ramp = np.clip(.5 + (span - shift) / size, 0, 1)
                    err = np.minimum((observed - ramp)**2, .16)
                    loss = along(np.sum(w * err, axis=1)) / np.maximum(support, 1e-6)
                    hint = along(np.mean(np.minimum((learn - ramp)**2, .25), axis=1))
                    loss += .1 * hint + (.006 + .15 * drift) * (shift / limit)**2
                    loss += .35 * along(np.sum(unbacked * ramp**2, axis=1))
                    loss += .14 * along((1 - ramp[anchor[arc]])**2 * has_anchor[arc])
                    excess = max(0., size - 2.)
                    loss += excess**2 * (.45 * drift**2 + .025 * np.maximum(0, sharpness - .6)**2)
                    wins = (loss < best) & ~uncertain
                    center[arc[wins]], width[arc[wins]], best[wins] = shift, size, loss[wins]
            known = (~uncertain).astype(np.float32)
            norm_w = along(known)
            center[arc] = along(center[arc] * known) / np.maximum(norm_w, 1e-6)
            width[arc] = np.where(norm_w > 1e-5, along(width[arc] * known) / np.maximum(norm_w, 1e-6), 1.8)
            smoothed = along(paint[arc] * known[:, None]) / np.maximum(norm_w[:, None], 1e-6)
            paint[arc] = np.where(norm_w[:, None] > 1e-5, smoothed, paint[arc])
            detail[arc] = along(detail[arc].astype(np.float32)) > .5
            ramp = np.clip(.5 + (span - center[arc, None]) / width[arc, None], 0, 1)
            wrong, cut_wrong = (along(np.sum(w * np.abs(observed - v), axis=1)) for v in (ramp, cut[arc]))
            cleaner[arc] = inked[arc] & heard[arc] & ~uncertain & (cut_wrong <= wrong)
            unresolved[arc] &= norm_w < 1e-5

        keep = real_edge[at]
        if keep.any():
            base = len(offsets)
            lookup[points[keep, 0], points[keep, 1]] = np.flatnonzero(keep) + base
            offsets.extend(center)
            widths.extend(width)
            paints.extend(paint)
            strands.extend(detail)
            thin.extend(unresolved)
            lines.extend(cleaner)
    if not offsets or not (lookup >= 0).any():
        return out
    nearest = ndi.distance_transform_edt(lookup < 0, return_indices=True, return_distances=False)
    owner = lookup[tuple(nearest[:, rim_w])]
    center = np.asarray(offsets)[owner]
    width = np.asarray(widths)[owner]
    a = np.clip(.5 + (distance[rim_w] - center) / width, 0, 1)
    pigment = np.asarray(paints)[owner]
    detail = np.asarray(strands)[owner]
    detail |= np.asarray(thin)[owner] & (distance[rim_w] >= -1)
    a[detail] = learned_w[rim_w][detail]
    # Along a drawn line the cutout may know the edge better than a ramp over
    # the stairs of the mark. What lies inside the line is solid either way.
    cut_out = np.asarray(lines)[owner] & ~detail
    solid = distance[rim_w] > center + width / 2 + 2
    a[cut_out] = np.where(solid | (learned_w[rim_w] > .96), 1, learned_w[rim_w])[cut_out]
    # The profile supplies straight foreground paint. Unmix the learned
    # strands with their own coverage, which can vary across one section.
    if detail.any():
        s, b = source[rim_w][detail], backing[rim_w][detail]
        fraction = a[detail, None]
        pigment[detail] = np.clip((s - (1 - fraction) * b) / np.maximum(fraction, 1 / 255), 0, 1)
    if blend_space == "linear":
        pigment = linear_to_srgb_unit(pigment)
    recolour = (a > 0) & ((a < 1) | ~mark_w[rim_w])
    out_w = out[win]
    colour = out_w[..., :3][rim_w]
    colour[recolour] = np.rint(np.clip(pigment[recolour], 0, 1) * 255).astype(np.uint8)
    out_w[..., :3][rim_w] = colour
    out_w[..., 3][rim_w] = np.rint(a * 255).astype(np.uint8)
    out_w[out_w[..., 3] == 0] = 0
    return out
