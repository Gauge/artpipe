"""Take one part off a thing in a picture so that it can turn: a limb off a person, a lid off a chest, a wheel off a cart.

`make_part` cuts along the outline it is given, keeps every seen pixel, lets both sides run on beneath each other at the joint and
fills what the part lay over from a chosen draft. Every call hands back the picture, the thing and the notes for the next call.
Nothing here knows a name: what runs on, and how far, comes from the outline, the pivot and the range of the turn.
`correction` gives a whole set of parts the source back at rest. CPU only, unless `draw` asks the shared fill for drafts.
"""

from __future__ import annotations

KINDS = ("same", "cover", "axle", "hinge")
FIELDS = ("at", "kind", "front", "range", "across", "from", "plane", "size", "radius")
RANGE = (-15, 15)
RIM = 2             # px beside a seam whose colour may belong to the other side
SCRAP = .02         # a loose piece under this share of its part is not of that part
SURFACE = 26        # colour distance within which a pixel can be of the surface that a seam lies on
GROUND_STEP = 14    # colour step from the empty ground that counts as something standing there
_WINDOW_ENABLED = True
_WINDOW_EXTRA = 0   # extra window padding (px) for proving window-widening byte-invariance


def _expand(y0, x0, y1, x1, pad, h, w):
    return max(0, int(y0) - pad), max(0, int(x0) - pad), min(h, int(y1) + pad), min(w, int(x1) + pad)


def _layer(rgb, alpha):
    import numpy as np

    if alpha.dtype == np.bool_:
        if not alpha.any():
            return np.zeros((*alpha.shape, 4), np.uint8)
        out = np.zeros((*alpha.shape, 4), np.uint8)
        out[alpha, :3] = rgb[alpha]
        out[alpha, 3] = 255
        return out
    a = alpha if alpha.dtype == np.uint8 else np.rint(np.clip(alpha, 0, 1)*255).astype(np.uint8)
    out = np.dstack([rgb, a])
    out[a == 0] = 0
    return out


def over(base, *layers):
    """Straight-alpha layers over an opaque picture, back to front."""
    import numpy as np

    if not layers:
        return np.clip(np.rint(base[..., :3]), 0, 255).astype(np.uint8) if base.dtype != np.uint8 else base[..., :3].copy()
    if base.dtype == np.uint8 and all(la.dtype == np.uint8 for la in layers):
        out = base[..., :3].copy()
        soft = np.zeros(out.shape[:2], bool)
        for la in layers:
            a = la[..., 3]
            full = a == 255
            if full.any():
                out[full] = la[full, :3]
                soft[full] = False
            part = (a > 0) & ~full
            if part.any():
                soft |= part
        if soft.any():
            cur = base[soft, :3].astype(np.float64)
            for la in layers:
                a = la[soft, 3:]/255.
                cur = la[soft, :3]*a + cur*(1 - a)
            out[soft] = np.clip(np.rint(cur), 0, 255).astype(np.uint8)
        return out
    out = base[..., :3].astype(np.float64)
    for la in layers:
        a = la[..., 3:]/255.
        out = la[..., :3]*a + out*(1 - a)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def cut(picture, mask, behind=None, *, hard=False):
    """The thing under `mask` with a soft rim whose colour is its own, solved against `behind` where that is known."""
    import layer_matte
    import numpy as np
    from scipy import ndimage

    if hard or not mask.any():
        return _layer(picture, mask)
    r = 2
    y0, x0, y1, x1 = _box(mask, 8)
    at = np.s_[y0:y1, x0:x1]
    m_sub = mask[at]
    guide = np.full(m_sub.shape, 128, np.uint8)
    guide[ndimage.binary_erosion(m_sub, iterations=r)] = 255
    guide[~ndimage.binary_dilation(m_sub, iterations=r)] = 0
    a_sub = layer_matte.cpu_alpha(picture[at], guide, m_sub.astype(np.float32), plate=None if behind is None else behind[at])
    # What stands out from the picture behind it no further than its grain is not of the thing.
    a_sub[a_sub < .04] = 0
    a_sub[a_sub > .96] = 1
    pic_sub = picture[at]
    rgb_sub = pic_sub.copy()
    soft = (a_sub > 0) & (a_sub < 1)
    if soft.any():
        iy, ix = ndimage.distance_transform_edt(a_sub < 1, return_distances=False, return_indices=True)
        rgb_sub[soft] = pic_sub[iy, ix][soft]
    out = np.zeros((*mask.shape, 4), np.uint8)
    out[at] = _layer(rgb_sub, a_sub)
    return out


def _box(mask, pad):
    import numpy as np

    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return max(0, int(rows[0]) - pad), max(0, int(cols[0]) - pad), min(mask.shape[0], int(rows[-1]) + pad + 1), min(mask.shape[1], int(cols[-1]) + pad + 1)


def _carried_on_core(pic_s, known_s, want_s):
    import numpy as np
    from scipy import ndimage

    both_s = known_s | want_s
    iy, ix = ndimage.distance_transform_edt(~known_s, return_distances=False, return_indices=True)
    yy, xx = np.ogrid[:known_s.shape[0], :known_s.shape[1]]
    my, mx = np.clip(2*iy - yy, 0, known_s.shape[0]-1), np.clip(2*ix - xx, 0, known_s.shape[1]-1)
    at = np.where(known_s[my, mx][..., None], pic_s[my, mx], pic_s[iy, ix]).astype(np.float32)
    # The nearest edge jumps from pixel to pixel, so a mirrored colour is evened a little.
    even = ndimage.gaussian_filter(np.where(both_s[..., None], np.where(known_s[..., None], pic_s, at), 0).astype(np.float32), (1.2, 1.2, 0))
    share = ndimage.gaussian_filter(both_s.astype(np.float32), 1.2)[..., None]
    return np.clip(np.rint(even/np.maximum(share, 1e-3)), 0, 255).astype(np.uint8)[want_s]


def carried_on(picture, known, want):
    """Colours for `want` from the surface `known`, mirrored at its nearest edge, so that folds and light run on."""
    import numpy as np
    from scipy import ndimage

    if not known.any() or not want.any():
        return picture.copy()
    h, w = known.shape
    if _WINDOW_ENABLED:
        qy0, qx0, qy1, qx1 = _box(want, 6)
        pad = 40 + _WINDOW_EXTRA
        y0, x0, y1, x1 = _expand(qy0, qx0, qy1, qx1, pad, h, w)
        sl = np.s_[y0:y1, x0:x1]
        known_s = known[sl]
        if known_s.any():
            sh, sw = known_s.shape
            dist, (iy, ix) = ndimage.distance_transform_edt(~known_s, return_indices=True)
            qsl = np.s_[qy0 - y0:qy1 - y0, qx0 - x0:qx1 - x0]
            dq = dist[qsl]
            iyq, ixq = iy[qsl], ix[qsl]
            yyq, xxq = np.ogrid[qy0 - y0:qy1 - y0, qx0 - x0:qx1 - x0]
            ok = True
            if y0 > 0:
                ok = bool((dq < yyq).all() and (2*iyq - yyq >= 0).all())
            if ok and x0 > 0:
                ok = bool((dq < xxq).all() and (2*ixq - xxq >= 0).all())
            if ok and y1 < h:
                ok = bool((dq < (sh - 1) - yyq).all() and (2*iyq - yyq < sh).all())
            if ok and x1 < w:
                ok = bool((dq < (sw - 1) - xxq).all() and (2*ixq - xxq < sw).all())
            if ok:
                pic_s, want_s = picture[sl], want[sl]
                both_s = known_s | want_s
                yy, xx = np.ogrid[:sh, :sw]
                my, mx = np.clip(2*iy - yy, 0, sh - 1), np.clip(2*ix - xx, 0, sw - 1)
                at = np.where(known_s[my, mx][..., None], pic_s[my, mx], pic_s[iy, ix]).astype(np.float32)
                even = ndimage.gaussian_filter(np.where(both_s[..., None], np.where(known_s[..., None], pic_s, at), 0).astype(np.float32), (1.2, 1.2, 0))
                share = ndimage.gaussian_filter(both_s.astype(np.float32), 1.2)[..., None]
                out = picture.copy()
                out[sl][want_s] = np.clip(np.rint(even/np.maximum(share, 1e-3)), 0, 255).astype(np.uint8)[want_s]
                return out
        y0, x0, y1, x1 = _box(known | want, 8 + _WINDOW_EXTRA)
        sl = np.s_[y0:y1, x0:x1]
        out = picture.copy()
        out[sl][want[sl]] = _carried_on_core(picture[sl], known[sl], want[sl])
        return out
    out = picture.copy()
    out[want] = _carried_on_core(picture, known, want)
    return out


def width_across(limb, at, *, y0=0, x0=0):
    """The narrowest way across a limb through a point: its middle and half its length."""
    import numpy as np
    from scipy import ndimage

    x, y = int(round(at[0])) - x0, int(round(at[1])) - y0
    if not (0 <= y < limb.shape[0] and 0 <= x < limb.shape[1]) or not limb[y, x]:
        iy, ix = ndimage.distance_transform_edt(~limb, return_distances=False, return_indices=True)
        y, x = min(max(y, 0), limb.shape[0]-1), min(max(x, 0), limb.shape[1]-1)
        y, x = int(iy[y, x]), int(ix[y, x])
    best = None
    for t in np.arange(0, np.pi, np.pi/36):
        ends = []
        for s in (1, -1):
            k = 0
            while True:
                px, py = int(round(x + s*k*np.cos(t))), int(round(y + s*k*np.sin(t)))
                if not (0 <= py < limb.shape[0] and 0 <= px < limb.shape[1]) or not limb[py, px]:
                    break
                k += 1
            ends.append(k)
        if best is None or sum(ends) < best[0]:
            m = (ends[0] - ends[1])/2
            best = (sum(ends), x + x0 + m*np.cos(t), y + y0 + m*np.sin(t))
    return (best[1], best[2]), best[0]/2


def _seam(back, front):
    from scipy import ndimage

    return back & ndimage.binary_dilation(front, iterations=2)


def _ink(picture, there, *, area=None, roi=None):
    """The drawn lines of a picture: dark and much darker than what lies on both sides, at most about a fiftieth of the thing wide."""
    import cv2
    import numpy as np

    if not there.any():
        return np.zeros(there.shape, bool)
    total = int(there.sum()) if area is None else int(area)
    n = 2*int(np.clip(.012*np.sqrt(max(total, 1))*2, 2, 6)) + 1
    if roi is not None:
        ry0, rx0, ry1, rx1 = roi
        y0, x0, y1, x1 = _expand(ry0, rx0, ry1, rx1, n, there.shape[0], there.shape[1])
    else:
        y0, x0, y1, x1 = _box(there, n)
    sl = np.s_[y0:y1, x0:x1]
    light = picture[sl].astype(np.float32).mean(axis=2)
    k = np.ones((n, n), np.uint8)
    sides = cv2.erode(cv2.dilate(light, k, borderType=cv2.BORDER_REFLECT), k, borderType=cv2.BORDER_REFLECT)
    out = np.zeros(there.shape, bool)
    out[sl] = there[sl] & (light < 75) & (sides - light > np.maximum(30, .5*sides))
    return out


def _ink_wide(ink):
    import numpy as np
    from scipy import ndimage

    if not ink.any():
        return None
    y0, x0, y1, x1 = _box(ink, 2)
    sub = ink[y0:y1, x0:x1]
    return float(np.clip(np.rint(2*np.percentile(ndimage.distance_transform_edt(sub)[sub], 90)), 2, 8))


def _lines(own, picture, front, apart, *, ink=None, wide=None):
    """Whose the drawn lines along the seam are: the line between the two is the front one's, and a piece of line that hangs
    on one side only by its end while it runs along the other is the other's. `apart` is where the two are not one surface."""
    import numpy as np
    from scipy import ndimage

    if ink is None:
        ink = _ink(picture, own[1] | own[2])
    if not ink.any():
        return own
    own = {k: v.copy() for k, v in own.items()}
    if wide is None:
        wide = _ink_wide(ink)
    yy, xx = np.indices(ink.shape)
    near, way = {}, {}
    for k in (1, 2):
        body = ndimage.binary_opening(own[k] & ~ink, iterations=1)
        if not body.any():
            return own
        near[k], (iy, ix) = ndimage.distance_transform_edt(~body, return_indices=True)
        way[k] = np.stack([iy - yy, ix - xx])/np.maximum(near[k], 1e-6)
    facing = (way[1]*way[2]).sum(axis=0) < -.3          # the one lies on this side of the pixel, the other on that
    new = {k: ink & own[3-k] & apart & (near[3-k] > wide) & (near[k] <= wide + 1) & ~facing for k in (1, 2)}
    new[front] |= ink & own[3-front] & apart & facing & (near[front] <= wide + 2) & (near[3-front] <= wide + 2)
    for k in (1, 2):
        ids, n = ndimage.label(new[k], np.ones((3, 3)))
        size = np.bincount(ids.ravel())
        take = new[k] & (size >= 4)[ids]
        own[k] |= take
        own[3-k] &= ~take
    return own


def _dist_to_interior_edge(sh, sw, y0, x0, y1, x1, h, w):
    import numpy as np

    d = np.full((sh, sw), float(max(h, w) + 1), np.float64)
    yy, xx = np.ogrid[:sh, :sw]
    if y0 > 0:
        d = np.minimum(d, yy)
    if x0 > 0:
        d = np.minimum(d, xx)
    if y1 < h:
        d = np.minimum(d, (sh - 1) - yy)
    if x1 < w:
        d = np.minimum(d, (sw - 1) - xx)
    return d


def _shares_core(person, part, picture, kind, part_front, hard, sure, apart, *, own=None, ink_solid=None, wide=None, ink_there=None,
                 edge_dist=None, check_edge=False):
    import numpy as np
    from scipy import ndimage

    there = person[..., 3] > 0
    solid = person[..., 3] > 127
    if own is None:
        own = {1: part & solid, 2: solid & ~part}
    else:
        own = {1: own[1].copy(), 2: own[2].copy()}
    given = own[1].copy()
    if not sure and own[1].any() and own[2].any():
        if ink_solid is None:
            ink_solid = _ink(picture, solid)
        if ink_solid.any():
            ap = there if apart is None else apart & there
            if check_edge and edge_dist is not None:
                body1 = ndimage.binary_opening(own[1] & ~ink_solid, iterations=1)
                body2 = ndimage.binary_opening(own[2] & ~ink_solid, iterations=1)
                if not body1.any() or not body2.any():
                    return None
                if wide is None:
                    wide = _ink_wide(ink_solid)
                near1, (iy1, ix1) = ndimage.distance_transform_edt(~body1, return_indices=True)
                near2, (iy2, ix2) = ndimage.distance_transform_edt(~body2, return_indices=True)
                cand1 = ink_solid & own[2] & ap & (near1 <= wide + 2)
                if cand1.any() and not (near2[cand1] < edge_dist[cand1] - 2).all():
                    return None
                yy, xx = np.indices(ink_solid.shape)
                way1 = np.stack([iy1 - yy, ix1 - xx])/np.maximum(near1, 1e-6)
                way2 = np.stack([iy2 - yy, ix2 - xx])/np.maximum(near2, 1e-6)
                near, way = {1: near1, 2: near2}, {1: way1, 2: way2}
                front = 1 if part_front else 2
                facing = (way[1]*way[2]).sum(axis=0) < -.3
                new = {k: ink_solid & own[3-k] & ap & (near[3-k] > wide) & (near[k] <= wide + 1) & ~facing for k in (1, 2)}
                new[front] |= ink_solid & own[3-front] & ap & facing & (near[front] <= wide + 2) & (near[3-front] <= wide + 2)
                for k in (1, 2):
                    ids, n = ndimage.label(new[k], np.ones((3, 3)))
                    size = np.bincount(ids.ravel())
                    take = new[k] & (size >= 4)[ids]
                    own[k] |= take
                    own[3-k] &= ~take
            else:
                own = _lines(own, picture, 1 if part_front else 2, ap, ink=ink_solid, wide=wide)
    if not hard:
        # A strip of a pixel or two between one side and the empty ground is the rim of that side.
        beyond = ndimage.binary_dilation(person[..., 3] <= 127, iterations=2)
        pieces, _ = ndimage.label(own[1], np.ones((3, 3)))
        for k in (2,) if sure else (1, 2):      # a cutout says itself what is its own
            thin = own[k] & ~ndimage.binary_opening(own[k], iterations=2)
            ids, n = ndimage.label(thin & ndimage.binary_dilation(own[3-k], iterations=5), np.ones((3, 3)))
            for i in range(1, n + 1):
                strip = ids == i
                if k == 1 and np.isin(pieces, np.unique(pieces[strip])).sum() == strip.sum():
                    continue            # a piece by itself
                if beyond[strip].mean() > .6 and (ndimage.binary_dilation(own[3-k], iterations=2)[strip]).mean() > .4:
                    own[k][strip] = False
                    own[3-k][strip] = True
    if not own[1].any():        # a part of a few pixels is still a part
        own = {1: given, 2: solid & ~given}
        hard = True
    label = own[1] + 2*own[2].astype(np.uint8)
    if check_edge and edge_dist is not None:
        dist_v, (iy, ix) = ndimage.distance_transform_edt(label == 0, return_indices=True)
        chk = there & (label == 0)
        if chk.any():
            near_part = ndimage.binary_dilation(own[1], iterations=16)
            if (chk & near_part).any() and not (dist_v[chk & near_part] < edge_dist[chk & near_part]).all():
                return None
    else:
        iy, ix = ndimage.distance_transform_edt(label == 0, return_distances=False, return_indices=True)
    label = np.where(there, label[iy, ix], 0)
    deep, far = {1: solid & False, 2: solid & False}, {}
    if kind == "cover":
        # The shaded rim of a cover and the thing beneath it meet in a few pixels: each goes to the side whose colour it has.
        near = {k: ndimage.binary_dilation(label == 3-k, iterations=RIM) & (label == k) for k in (1, 2)}
        deep = {k: (label == k) & ~ndimage.binary_dilation(label == 3-k, iterations=2*RIM) & solid for k in (1, 2)}
        if check_edge and edge_dist is not None and deep[1].any() and not deep[2].any():
            return None
        if deep[1].any() and deep[2].any():
            smooth = ndimage.median_filter(picture, (3, 3, 1)).astype(np.float32)
            px = picture.astype(np.float32)
            for k in (1, 2):
                if check_edge and edge_dist is not None and k == 2:
                    d2, (iy, ix) = ndimage.distance_transform_edt(~deep[k], return_indices=True)
                    chk_f = near[1] | near[2] | (ndimage.binary_dilation(label == 1, iterations=RIM + 2) & ndimage.binary_dilation(label == 2, iterations=RIM + 2))
                    if chk_f.any() and not (d2[chk_f] < edge_dist[chk_f] - 4).all():
                        return None
                else:
                    iy, ix = ndimage.distance_transform_edt(~deep[k], return_distances=False, return_indices=True)
                far[k] = np.abs(px - smooth[iy, ix]).sum(axis=2)
            under = 2 if part_front else 1      # in doubt a pixel is the cover's: a rim of it on the thing beneath shows as a line at every turn
            swap = {k: near[k] & (far[k] > (.6*far[3-k] + 8 if k == under else 2*far[3-k] + 10)) for k in (1, 2)}
            if not sure:        # a drawn line has neither colour; it is where it belongs already
                it = _ink(picture, there) if ink_there is None else ink_there
                swap = {k: v & ~it for k, v in swap.items()}
            one, was = label == 1, label.copy()
            for k in (1, 2):
                one[swap[k]] = k == 2
            even = ndimage.uniform_filter(np.where(label > 0, one, .5).astype(np.float32), 5) > .5      # no lone pixels
            label = np.where((swap[1] | swap[2]) & (even == one), np.where(one, 1, 2), was)
    if hard or sure:
        return label == 1, label == 2
    line = ndimage.binary_dilation(label == 1, iterations=3) & ndimage.binary_dilation(label == 2, iterations=3) & (label > 0)
    a, b = (ndimage.gaussian_filter((label == k).astype(np.float32), 1.5) for k in (1, 2))
    even = np.where(line, np.where(a > b, 1, 2), label)
    ids, n = ndimage.label(label == 1, np.ones((3, 3)))
    even[(ids > 0) & ~np.isin(ids, np.unique(ids[even == 1]))] = 1       # nothing given is smoothed away
    label = even
    if far:     # what is still mixed with the cover right beside it goes with the cover
        top, low = (1, 2) if part_front else (2, 1)
        mixed = (label == low) & ndimage.binary_dilation(label == top, iterations=RIM + 1) & (far[low] > 40) & (far[top] < 3*far[low])
        near = (label == low) & ndimage.binary_dilation(label == top, iterations=RIM + 1)
        label = np.where(near & (ndimage.uniform_filter(((label == top) | mixed).astype(np.float32), 5) > .5), top, label)
    # A crumb that only this sorting broke off goes back to the side around it.
    whole, _ = ndimage.label(part, np.ones((3, 3)))
    size = np.bincount(whole.ravel())
    ids, n = ndimage.label(label == 1, np.ones((3, 3)))
    if n > 1:
        most = ndimage.maximum(size[whole]*(whole > 0), ids, np.arange(n + 1))
        crumb = np.bincount(ids.ravel()) < SCRAP*np.maximum(most, 1)
        crumb[0] = False
        label = np.where(crumb[ids], 2, label)
    return label == 1, label == 2


def _shares(person, part, picture, kind, part_front=True, hard=False, sure=False, apart=None):
    """Which pixels are the part's and which are the rest's: loose scraps and soft rims go to what they hang on."""
    import cv2
    import numpy as np
    from scipy import ndimage

    there = person[..., 3] > 0
    solid = person[..., 3] > 127
    own = {1: part & solid, 2: solid & ~part}
    for k in () if sure else (2,):      # loose pieces that the caller gave to the part stay with it
        ids, n = ndimage.label(own[k], np.ones((3, 3)))
        if n > 1:
            size = np.bincount(ids.ravel())
            size[0] = 0
            if _WINDOW_ENABLED and own[3-k].any():
                by0, bx0, by1, bx1 = _box(own[3-k], 4)
                bsl = np.s_[by0:by1, bx0:bx1]
                beside_b = ndimage.binary_dilation(own[3-k][bsl], iterations=2)
                ids_b = ids[bsl]
                hit = np.unique(ids_b[beside_b & (ids_b > 0)])
                take_ids = hit[size[hit] < SCRAP*size.max()]
                if len(take_ids):
                    mv = np.isin(ids, take_ids)
                    own[k][mv] = False
                    own[3-k][mv] = True
            else:
                loose = (size < SCRAP*size.max())[ids] & (ids > 0)
                beside = ndimage.binary_dilation(own[3-k], iterations=2)
                for i in np.unique(ids[loose & beside]):
                    own[k][ids == i] = False
                    own[3-k][ids == i] = True
    h, w = part.shape
    if _WINDOW_ENABLED and own[1].any():
        pad = 48 + _WINDOW_EXTRA
        y0, x0, y1, x1 = _box(own[1] | part, pad)
        if y0 > 0 or x0 > 0 or y1 < h or x1 < w:
            # Verify every soft-rim pixel outside W_sh is closer to own[2] (<= 8px) than to own[1] (>= 48px).
            soft_out = there & ~solid
            soft_out[y0:y1, x0:x1] = False
            near2_ok = True
            if soft_out.any():
                k17 = np.ones((17, 17), np.uint8)
                near2 = cv2.dilate(own[2].astype(np.uint8), k17) > 0
                near2_ok = bool((~soft_out | near2).all())
            if near2_ok:
                sl = np.s_[y0:y1, x0:x1]
                ink_s, wide = None, None
                if not sure and own[1].any() and own[2].any():
                    ink_full = _ink(picture, solid)
                    wide = _ink_wide(ink_full)
                    ink_s = ink_full[sl]
                ink_t = None
                if kind == "cover" and not sure:
                    ink_t = _ink(picture, there, area=int(there.sum()), roi=(y0, x0, y1, x1))[sl]
                ed = _dist_to_interior_edge(y1 - y0, x1 - x0, y0, x0, y1, x1, h, w)
                got = _shares_core(
                    person[sl], part[sl], picture[sl], kind, part_front, hard, sure,
                    None if apart is None else apart[sl],
                    own={1: own[1][sl], 2: own[2][sl]}, ink_solid=ink_s, wide=wide, ink_there=ink_t,
                    edge_dist=ed, check_edge=True,
                )
                if got is not None:
                    o1 = np.zeros((h, w), bool)
                    o2 = there.copy()
                    o1[sl] = got[0]
                    o2[sl] = got[1]
                    return o1, o2
    return _shares_core(person, part, picture, kind, part_front, hard, sure, apart, own=own)


def _hidden_rest(draft, ground, part, rest, given, *, rest_area=None, rest_full=None, origin=(0, 0), edge_dist=None):
    """Where the thing goes on beneath the part, in a draft without the part."""
    import cv2
    import numpy as np
    from scipy import ndimage

    if given is not None:
        # A crack in the outline, where two things on the draft meet, is no hole if the draft shows no ground there.
        shut = ndimage.binary_closing(np.pad(given | rest, 6), iterations=RIM + 2)[6:-6, 6:-6]
        if edge_dist is not None:
            dist_g, (iy, ix) = ndimage.distance_transform_edt(~(given | rest), return_indices=True)
            if part.any() and not (dist_g[part] < edge_dist[part]).all():
                return None
        else:
            iy, ix = ndimage.distance_transform_edt(~(given | rest), return_distances=False, return_indices=True)
        like = np.abs(draft.astype(int) - draft[iy, ix]).max(axis=2) < 3*SURFACE
        inside = part & (given | shut & like & (_step(draft, ground) > GROUND_STEP))
    else:
        inside = part & (_step(draft, ground) > GROUND_STEP)
    inside &= ndimage.binary_opening(inside | rest, iterations=1)       # with what is seen beside it: a cable covers only a few pixels
    ids, n = ndimage.label(inside | rest)
    held = np.unique(ids[rest])
    inside &= np.isin(ids, held[held > 0])
    ids, n = ndimage.label(inside)
    if n:
        size = np.bincount(ids.ravel())
        inside = (size >= max(30, .05*size[1:].max()))[ids] & (ids > 0)
    # Where the draft leaves a dent in the side, the side runs straight from where it is last seen to where it is seen again.
    # Only there: empty ground in the draft is an answer too, and no narrow crack stays between what is seen and what was hidden.
    crack = ndimage.binary_closing(np.pad(inside | rest, 4), iterations=2)[4:-4, 4:-4] & part & ~inside
    dent = crack.copy()
    invented = ndimage.binary_opening(part & ~inside & ~crack & (_step(draft, ground) > 3*GROUND_STEP), iterations=2)      # more than a shade on the ground
    ids, n = ndimage.label(ndimage.binary_dilation(part))
    yy = np.arange(part.shape[0])[:, None]
    oy, ox = origin
    for k in range(1, n + 1):
        here = inside & (ids == k)
        if not here.any() or not (invented & (ids == k)).any():
            continue
        r0, r1 = int(np.nonzero(here)[0].min()), int(np.nonzero(ids == k)[0].max() + 6)
        if rest_full is not None:
            fr0, fr1 = max(0, r0 + oy), min(rest_full.shape[0] - 1, r1 + oy)
            pts_h = np.argwhere(here)[:, ::-1]
            s_ys, s_xs = np.nonzero(rest_full[fr0:fr1 + 1])
            pts_s = np.column_stack([s_xs - ox, s_ys + fr0 - oy])
            pts = np.vstack([pts_h, pts_s]).astype(np.int32) if len(pts_s) else pts_h.astype(np.int32)
        else:
            span = rest & (yy >= r0) & (yy <= r1)
            pts = np.argwhere(here | span)[:, ::-1].astype(np.int32)
        hull = np.zeros(part.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
        bay, m = ndimage.label(ndimage.binary_opening(part & (ids == k) & (hull > 0) & ~inside, iterations=1))
        for i in range(1, m + 1):
            if invented[bay == i].mean() > .4:
                dent |= bay == i
    ids, n = ndimage.label(inside | dent | rest)
    if n:
        thresh = .02*max(1, int(rest.sum()) if rest_area is None else int(rest_area))
        sizes = np.bincount(ids.ravel())
        if edge_dist is not None:
            touched = np.unique(ids[inside | dent])
            touched = touched[touched > 0]
            small_t = touched[sizes[touched] < thresh]
            if len(small_t):
                border = edge_dist == 0
                if np.isin(small_t, ids[border]).any():
                    return None
        ids = np.where(sizes[ids] >= thresh, ids, 0)
        inside, dent = inside & (ids > 0), dent & (ids > 0)
    return inside, dent


def _unshaded(paint, inside, seen, ground, reach, *, edge_dist=None, tone_pad=0):
    """Where the draft put something else beside the thing, their contact is a dark line. There the thing's own surface runs on.

    Returns the paint and the places that border on such a thing.
    """
    import numpy as np
    from scipy import ndimage

    mine = inside | seen
    other = ndimage.binary_opening(~mine & ndimage.binary_dilation(inside, iterations=4*RIM) & (_step(paint, ground) > GROUND_STEP), iterations=1)
    if not other.any() or not inside.any():
        return paint, np.zeros_like(inside)
    # A draft may have taken the last strip of the other thing for this one, beyond the line itself.
    far_other = ndimage.distance_transform_edt(~other)
    band = inside & (far_other <= reach)
    if edge_dist is not None and inside.any() and not (edge_dist[inside] > reach + 16).all():
        return None
    light = ndimage.gaussian_filter(paint.astype(np.float32).mean(axis=2), 1)
    deep = mine & ~ndimage.binary_dilation(band, iterations=1)
    if not band.any() or not deep.any():
        return paint, band
    if edge_dist is not None:
        dist_d, (iy, ix) = ndimage.distance_transform_edt(~ndimage.binary_erosion(deep, iterations=1), return_indices=True)
        if not (dist_d[band] < edge_dist[band] - 2).all():
            return None
        if not (edge_dist[iy[band], ix[band]] >= 28 + tone_pad).all():
            return None
    else:
        iy, ix = ndimage.distance_transform_edt(~ndimage.binary_erosion(deep, iterations=1), return_distances=False, return_indices=True)
    usual = ndimage.gaussian_filter(light, 3)[iy, ix]
    share = np.maximum(ndimage.gaussian_filter(deep.astype(np.float32), 6), 1e-3)     # a pattern has dark lines of its own
    mean = ndimage.gaussian_filter(light*deep, 6)/share
    grain = np.sqrt(np.maximum(ndimage.gaussian_filter(light*light*deep, 6)/share - mean*mean, 0))[iy, ix]
    dark = band & (light < np.minimum(.7*usual, usual - 2.5*grain))
    if not dark.any():
        return paint, band
    # From the line outward everything is taken from farther in.
    far = far_other
    _, (jy, jx) = ndimage.distance_transform_edt(~dark, return_indices=True)
    out = band & (far <= far[jy, jx] + 2*RIM) & (np.hypot(*(np.mgrid[:band.shape[0], :band.shape[1]] - np.array([jy, jx]))) <= reach)
    return carried_on(paint, mine & ~ndimage.binary_dilation(out, iterations=2), out), band


def _toned(draft, seen, where):
    """The draft with its light and tone led over to what is seen beside it; its drawing stays."""
    import numpy as np
    from scipy import ndimage

    off = np.where(where[..., None], seen.astype(np.float32) - draft, 0)
    alike = where & (np.abs(ndimage.gaussian_filter(off, (3, 3, 0))).max(axis=2) < 2*SURFACE)
    near = ndimage.gaussian_filter(alike.astype(np.float32), 10)[..., None]
    lead = ndimage.gaussian_filter(np.where(alike[..., None], off, 0), (10, 10, 0))/(near + .05)
    return np.clip(np.rint(draft + lead), 0, 255).astype(np.uint8)


def _step(a, b):
    """The colour step between two pictures, without their grain."""
    import numpy as np
    from scipy import ndimage

    return np.abs(ndimage.gaussian_filter(a[..., :3].astype(np.float32) - b[..., :3].astype(np.float32), (1, 1, 0))).max(axis=2)


def _mouth(back, seam, at, *, y0=0, x0=0, edge_dist=None):
    """Where a limb goes in beneath a cover: the middle of its mouth, the way in, and half its width across that way."""
    import numpy as np
    from scipy import ndimage

    pts = np.argwhere(seam)[:, ::-1] + np.array([x0, y0])
    mid = pts[np.hypot(*(pts - at).T).argmin()].astype(float)
    ys, xs = np.nonzero(back)
    ys, xs = ys + y0, xs + x0
    limb = ndimage.binary_closing(np.pad(back, 4), iterations=2)[4:-4, 4:-4]
    sh, sw = limb.shape
    half, u = 20., np.array([0., -1.])
    for _ in range(3):              # the way and the width settle each other
        if edge_dist is not None:
            my_l, mx_l = int(round(mid[1] - y0)), int(round(mid[0] - x0))
            if not (0 <= my_l < sh and 0 <= mx_l < sw) or edge_dist[my_l, mx_l] <= 4*half + 24:
                return None
        close = np.hypot(xs - mid[0], ys - mid[1]) <= 2*half
        u = mid - np.array([xs[close].mean(), ys[close].mean()]) if close.any() else np.array([0., -1.])
        u = u/max(np.hypot(*u), 1e-6)
        n = np.array([-u[1], u[0]])
        rows = []
        for back_off in (4, 8, 12, 16):
            c = mid - u*back_off
            t = np.arange(-4*half, 4*half + 1)
            x, y = np.rint(c[0] + n[0]*t).astype(int) - x0, np.rint(c[1] + n[1]*t).astype(int) - y0
            on = (x >= 0) & (x < sw) & (y >= 0) & (y < sh)
            on[on] = limb[y[on], x[on]]
            ids, m = ndimage.label(ndimage.binary_closing(np.pad(on, 5), iterations=3)[5:-5])       # a hairline does not end a limb
            on &= ids > 0
            if on.any():
                k = ids[np.flatnonzero(on)[np.abs(t[on]).argmin()]]
                rows.append((t[ids == k].min(), t[ids == k].max()))
        if not rows:
            return mid, u, half
        lo, hi = np.median(rows, axis=0)
        half, mid = max(3., (hi - lo + 1)/2), mid + n*(lo + hi)/2
    return mid, u, half


def _swept(mid, u, half, at, shape, *, y0=0, x0=0):
    """The limb gone straight on from its mouth, as wide as it is there, and rounded about the pivot."""
    import numpy as np

    yy, xx = np.ogrid[y0:y0 + shape[0], x0:x0 + shape[1]]
    far = max(0., float((np.array(at) - mid) @ u))
    along, off = (xx - mid[0])*u[0] + (yy - mid[1])*u[1], np.abs((yy - mid[1])*u[0] - (xx - mid[0])*u[1])
    end = np.hypot(along - far, off) <= half
    return (along >= -half) & (along <= far) & (off <= half) | end | (np.hypot(xx - at[0], yy - at[1]) <= half)


def _one_surface(picture, seam, front, beside, r):
    """The part of `beside` that is the surface the seam lies on: joined to the seam, in colours that the front has along it."""
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree

    along = front & ndimage.binary_dilation(seam, iterations=max(3, int(.35*r)))
    if not along.any():
        return np.zeros_like(beside)
    even = ndimage.median_filter(picture, (3, 3, 1)).astype(np.float32)
    known = even[along]
    tree = cKDTree(known[::max(1, len(known)//1500)])
    like = np.zeros_like(beside)
    like[beside] = tree.query(even[beside], distance_upper_bound=SURFACE)[0] < SURFACE
    like = ndimage.binary_closing(np.pad(ndimage.binary_opening(like | seam, iterations=1), 4), iterations=2)[4:-4, 4:-4] & beside
    ids, n = ndimage.label(like | seam)
    held = np.unique(ids[seam])
    return like & np.isin(ids, held[held > 0])


def within(outline, at, radius, turn, *, y0=0, x0=0):
    """Where a run-on may lie: at every angle of `turn` it stays inside the outline at rest or the disc about the pivot.

    The angles are those by which the side that runs on turns against the side in front of it, clockwise as the picture is seen.
    """
    import cv2
    import numpy as np

    h, w = outline.shape
    yy, xx = np.ogrid[y0:y0 + h, x0:x0 + w]
    room = (outline | (np.hypot(xx - at[0], yy - at[1]) <= radius)).astype(np.uint8)
    out = np.ones((h, w), bool)
    for angle in np.linspace(*turn, 7):
        m = cv2.getRotationMatrix2D((float(at[0]), float(at[1])), -float(angle), 1)
        if x0 or y0:
            m[0, 2] = m[0, 0]*x0 + m[0, 1]*y0 + m[0, 2] - x0
            m[1, 2] = m[1, 0]*x0 + m[1, 1]*y0 + m[1, 2] - y0
        out &= cv2.warpAffine(room, m, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    return out


def _edt_at_point(mask, x, y, limit=None):
    """distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1][y, x], windowed when `limit` caps the value."""
    import math
    import numpy as np
    from scipy import ndimage

    h, w = mask.shape
    x, y = min(max(int(x), 0), w - 1), min(max(int(y), 0), h - 1)
    if not mask[y, x]:
        return 0.0
    if _WINDOW_ENABLED and limit is not None:
        pad = int(math.ceil(limit)) + 4 + _WINDOW_EXTRA
        y0, x0, y1, x1 = _expand(y, x, y + 1, x + 1, pad, h, w)
        if y0 > 0 or x0 > 0 or y1 < h or x1 < w:
            sub = mask[y0:y1, x0:x1]
            # Pad exterior edges with 0 (canvas boundary) and interior edges with 1 (handled by distance check).
            padded = np.pad(sub, 1, constant_values=False)
            if y0 > 0:
                padded[0, 1:-1] = True
            if y1 < h:
                padded[-1, 1:-1] = True
            if x0 > 0:
                padded[1:-1, 0] = True
            if x1 < w:
                padded[1:-1, -1] = True
            d = float(ndimage.distance_transform_edt(padded)[y - y0 + 1, x - x0 + 1])
            d_edge = float(min(
                y - y0 if y0 > 0 else h + w,
                x - x0 if x0 > 0 else h + w,
                (y1 - 1 - y) if y1 < h else h + w,
                (x1 - 1 - x) if x1 < w else h + w,
            ))
            if d >= limit or d < d_edge:
                return d
    return float(ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1][y, x])


def _reach_ends(j, part, rest, there, *, y0=0, x0=0):
    import numpy as np
    from scipy import ndimage

    ends = _seam(rest, part) & ndimage.binary_dilation(~there, iterations=2)
    ids, n = ndimage.label(ndimage.binary_dilation(ends, iterations=2))
    hits = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(ends & (ids == i))
        ys_f, xs_f = ys + y0, xs + x0
        off = np.hypot(xs_f - j["at"][0], ys_f - j["at"][1])
        k = int(off.argmax())
        if off[k] <= 3*j["radius"]:
            hits.append((float(off[k]), float(np.arctan2(ys_f[k] - j["at"][1], xs_f[k] - j["at"][0]))))
    return hits


def _reach_eval(j, shape, free_at, hits, *, y0=0, x0=0):
    import numpy as np

    h, w = shape
    yy, xx = np.ogrid[y0:y0 + h, x0:x0 + w]
    dx, dy = xx - j["at"][0], yy - j["at"][1]
    wide = np.full((h, w), float(j["radius"]))
    free = np.minimum(wide, free_at)
    if hits:
        way, turn = np.arctan2(dy, dx), np.radians(min(max(abs(v) for v in j["range"]), 60) + 5)
        for off_k, ang_k in hits:
            gap = np.abs((way - ang_k + np.pi) % (2*np.pi) - np.pi)
            t = np.clip(1 - (gap - turn)/np.radians(45), 0, 1)
            t = t*t*(3 - 2*t)
            wide, free = np.maximum(wide, wide + (off_k + 1 - wide)*t), np.maximum(free, free + (off_k + 1 - free)*t)
    return wide, free


def _reach(j, part, rest, person, *, y0=0, x0=0, full_shape=None, free_at=None):
    """How far the joint reaches from its pivot, in every direction, and the farthest that it may without standing out.

    Where the seam comes out at the edge of the thing it can lie farther off than the limb is wide. There the reach runs out to it
    and back again in one curve, so that the outline goes on from the one side to the other at every angle.
    """
    h, w = part.shape
    there = person[..., 3] > 127
    if free_at is None:
        fh, fw = (h, w) if full_shape is None else full_shape
        x = min(max(int(round(j["at"][0])), 0), fw - 1) - x0
        y = min(max(int(round(j["at"][1])), 0), fh - 1) - y0
        free_at = _edt_at_point(there, x, y, limit=float(j["radius"])) if 0 <= y < h and 0 <= x < w else 0.0
    hits = _reach_ends(j, part, rest, there, y0=y0, x0=x0)
    return _reach_eval(j, (h, w), free_at, hits, y0=y0, x0=x0)


def _room(outline, person, j, part_front, free):
    """`within` for the side that lies behind at this joint, with the disc as wide as it can be without standing out."""
    import numpy as np
    from scipy import ndimage

    outline = ndimage.binary_closing(np.pad(outline & (person[..., 3] > 127), 4), iterations=2)[4:-4, 4:-4]
    lo, hi = j["range"]
    return within(outline, j["at"], free, (-hi, -lo) if part_front else (lo, hi))


def _room_at(outline_p, solid_p, j, part_front, free_at, hits, want_sub, wy0, wx0, py0, px0, h_full, w_full):
    """Windowed `_room` evaluated on `want_sub` (located at `(wy0, wx0)` in full-canvas coords), bit-exact with full canvas."""
    import math
    import numpy as np
    from scipy import ndimage

    if not want_sub.any():
        return np.zeros_like(want_sub)
    ys, xs = np.nonzero(want_sub)
    ys_f, xs_f = ys + wy0, xs + wx0
    d_max = int(math.ceil(float(np.hypot(xs_f - j["at"][0], ys_f - j["at"][1]).max())))
    pad = 12 + _WINDOW_EXTRA
    ry0 = min(int(ys_f.min()), int(math.floor(j["at"][1])) - d_max) - pad
    rx0 = min(int(xs_f.min()), int(math.floor(j["at"][0])) - d_max) - pad
    ry1 = max(int(ys_f.max()) + 1, int(math.ceil(j["at"][1])) + d_max + 1) + pad
    rx1 = max(int(xs_f.max()) + 1, int(math.ceil(j["at"][0])) + d_max + 1) + pad
    ry0, rx0, ry1, rx1 = max(0, ry0), max(0, rx0), min(h_full, ry1), min(w_full, rx1)
    rh, rw = ry1 - ry0, rx1 - rx0
    py1, px1 = py0 + outline_p.shape[0], px0 + outline_p.shape[1]
    base = np.zeros((rh, rw), bool)
    oy0, ox0, oy1, ox1 = max(ry0, py0), max(rx0, px0), min(ry1, py1), min(rx1, px1)
    if oy0 < oy1 and ox0 < ox1:
        base[oy0 - ry0:oy1 - ry0, ox0 - rx0:ox1 - rx0] = (
            outline_p[oy0 - py0:oy1 - py0, ox0 - px0:ox1 - px0] & solid_p[oy0 - py0:oy1 - py0, ox0 - px0:ox1 - px0]
        )
    closed = ndimage.binary_closing(np.pad(base, 4), iterations=2)[4:-4, 4:-4]
    _, free_r = _reach_eval(j, (rh, rw), free_at, hits, y0=ry0, x0=rx0)
    lo, hi = j["range"]
    res_r = within(closed, j["at"], free_r, (-hi, -lo) if part_front else (lo, hi), y0=ry0, x0=rx0)
    out = np.zeros_like(want_sub)
    iy0, ix0 = max(wy0, ry0), max(wx0, rx0)
    iy1, ix1 = min(wy0 + want_sub.shape[0], ry1), min(wx0 + want_sub.shape[1], rx1)
    out[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = res_r[iy0 - ry0:iy1 - ry0, ix0 - rx0:ix1 - rx0]
    return out


def _even(mask, keep, soft=1.2):
    """A mask without steps and corners finer than a few pixels; `keep` stays in it."""
    import numpy as np
    from scipy import ndimage

    return ndimage.gaussian_filter((mask | keep).astype(np.float32), soft) > .5


def _settle(joint, part, rest, *, y0=0, x0=0, full_shape=None):
    """The joint with every number filled in, measured on the outline."""
    import difflib
    import math
    import numpy as np
    from scipy import ndimage

    for name in joint:
        if name not in FIELDS:
            near = difflib.get_close_matches(str(name), FIELDS, 1, .5)
            raise ValueError(f"joint has no field {name!r}" + (f"; did you mean {near[0]!r}?" if near else "") + f" Fields: {', '.join(FIELDS)}")
    j = {"kind": "same", "front": "part", **joint}
    if j["kind"] not in KINDS:
        raise ValueError(f"joint.kind must be one of {', '.join(KINDS)}; got {j['kind']!r}")
    if j["front"] not in ("part", "rest"):
        raise ValueError(f"joint.front must be 'part' or 'rest'; got {j['front']!r}")
    at = j.get("at")
    pair = lambda v: isinstance(v, (list, tuple, np.ndarray)) and len(v) == 2 and all(isinstance(n, (int, float, np.number)) and math.isfinite(n) for n in v)
    if not pair(at):
        raise ValueError("joint.at must be [x, y], the point the part turns about")
    turn = RANGE if j.get("range") is None else j["range"]
    if not pair(turn):
        raise ValueError("joint.range must be [lo, hi] in degrees")
    lo, hi = (float(v) for v in turn)
    if not -180 <= lo <= hi <= 180:
        raise ValueError("joint.range must be [lo, hi] in degrees")
    j.update(at=[float(v) for v in at], range=[lo, hi])
    if j["kind"] in ("axle", "hinge"):
        return j
    back, front = (rest, part) if j["front"] == "part" else (part, rest)
    if _WINDOW_ENABLED and part.any():
        sy0, sx0, sy1, sx1 = _box(part, 4)
        ssl = np.s_[sy0:sy1, sx0:sx1]
        seam_sub = _seam(back[ssl], front[ssl])
        has_seam = bool(seam_sub.any())
    else:
        sy0, sx0, sy1, sx1 = 0, 0, part.shape[0], part.shape[1]
        ssl = np.s_[sy0:sy1, sx0:sx1]
        seam_sub = _seam(back, front)
        has_seam = bool(seam_sub.any())
    if not has_seam:
        j["radius"] = 0.
        return j
    if j.get("radius") is not None:
        if not isinstance(j["radius"], (int, float, np.number)) or not 0 < j["radius"] < math.inf:
            raise ValueError("joint.radius must be a number of pixels above 0: how far from the pivot the thing goes on beneath")
        j.update(radius=float(j["radius"]), given=True)
        return j
    if j.get("across") is not None:
        if not pair(j["across"]):
            raise ValueError("joint.across must be [x, y], the point where the width of the limb is measured")
        j["radius"] = round(width_across(back if j["kind"] == "cover" else part, j["across"], y0=y0, x0=x0)[1] + 1, 1)
        return j
    if j["kind"] == "same":
        limb = ndimage.binary_closing(np.pad(part | rest, 4), iterations=2)[4:-4, 4:-4]
        mid, r = width_across(limb, j["at"], y0=y0, x0=x0)
        py0_p, px0_p, py1_p, px1_p = _box(part, 2) if _WINDOW_ENABLED else (0, 0, part.shape[0], part.shape[1])
        cy, cx = np.argwhere(part[py0_p:py1_p, px0_p:px1_p]).mean(axis=0) + np.array([py0_p + y0, px0_p + x0])
        way = np.array([cx, cy]) - j["at"]
        way = way/max(np.hypot(*way), 1)
        pt_in = np.array(j["at"]) + way*.6*r
        if _WINDOW_ENABLED:
            iy0 = min(py0_p, max(0, int(round(pt_in[1])) - y0 - 2))
            ix0 = min(px0_p, max(0, int(round(pt_in[0])) - x0 - 2))
            iy1 = max(py1_p, min(part.shape[0], int(round(pt_in[1])) - y0 + 3))
            ix1 = max(px1_p, min(part.shape[1], int(round(pt_in[0])) - x0 + 3))
            _, inner = width_across(part[iy0:iy1, ix0:ix1], pt_in, y0=y0 + iy0, x0=x0 + ix0)
        else:
            _, inner = width_across(part, pt_in, y0=y0, x0=x0)
        if inner < .85*r:       # the part hangs on something broader than itself
            fh, fw = limb.shape if full_shape is None else full_shape
            x = min(max(int(round(j["at"][0])), 0), fw - 1) - x0
            y = min(max(int(round(j["at"][1])), 0), fh - 1) - y0
            deep = _edt_at_point(limb, x, y, limit=1.7*inner + 1) if 0 <= y < limb.shape[0] and 0 <= x < limb.shape[1] else 0.0
            j["radius"] = round(min(max(inner + 1, deep), 1.7*inner), 1)       # up to the outline, or its corner opens as a notch
        else:
            j.update(at=[round(float(v), 1) for v in mid], radius=round(r + 1, 1))
        return j
    if j.get("from") is not None:
        frm = np.asarray(j["from"]) > 0
        if frm.shape != back.shape:
            frm = frm[y0:y0 + back.shape[0], x0:x0 + back.shape[1]]
        if (back & frm).any():
            back = back & frm
            seam_sub = _seam(back[ssl], front[ssl])
    if _WINDOW_ENABLED:
        my0, mx0, my1, mx1 = _expand(sy0, sx0, sy1, sx1, 120 + _WINDOW_EXTRA, back.shape[0], back.shape[1])
        msl = np.s_[my0:my1, mx0:mx1]
        seam_m = np.zeros((my1 - my0, mx1 - mx0), bool)
        seam_m[sy0 - my0:sy1 - my0, sx0 - mx0:sx1 - mx0] = seam_sub
        ed_m = _dist_to_interior_edge(my1 - my0, mx1 - mx0, my0, mx0, my1, mx1, back.shape[0], back.shape[1])
        got_m = _mouth(back[msl], seam_m, j["at"], y0=y0 + my0, x0=x0 + mx0, edge_dist=ed_m)
        if got_m is not None:
            j["radius"] = round(float(got_m[2]) + 1, 1)
            return j
    seam_full = np.zeros(back.shape, bool)
    seam_full[ssl] = seam_sub
    j["radius"] = round(float(_mouth(back, seam_full, j["at"], y0=y0, x0=x0)[2]) + 1, 1)
    return j


def _place(mask, *, y0=0, x0=0):
    import numpy as np

    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return [int(cols[0]) + x0, int(rows[0]) + y0, int(cols[-1]) + 1 + x0, int(rows[-1]) + 1 + y0]


def _fit(picture, draft, hole):
    """How far a draft is off the picture right at the edge of the hole."""
    import numpy as np
    from scipy import ndimage

    ring = ndimage.binary_dilation(hole, iterations=3) & ~hole
    iy, ix = ndimage.distance_transform_edt(~ndimage.binary_erosion(hole, iterations=1), return_distances=False, return_indices=True)
    return float(np.abs(picture[ring].astype(float) - draft[iy, ix][ring]).mean()) if ring.any() else 0.


def _drawn(person, hole, draw):
    """Drafts of the thing without the part: it is shown alone and large on an even ground, so that nothing beside it is asked for.

    Each draft comes back on the full canvas as {id, picture, rest, edge_step, notes}; `picture` with `rest` is what `behind` takes.
    """
    import layer_fill_shared
    import numpy as np
    from joint_under import _cand_full_image

    seen = person[person[..., 3] > 127][:, :3].astype(np.float32)[::7]
    grounds = np.array([(200, 200, 200), (120, 120, 120), (150, 185, 205), (165, 195, 150), (225, 205, 175)], np.float32)
    even = grounds[int(np.argmax([np.percentile(np.abs(seen - g).max(axis=1), 3) for g in grounds]))].astype(np.uint8)
    y0, x0, y1, x1 = _box(person[..., 3] > 0, 24)
    at = np.s_[y0:y1, x0:x1]
    flat = np.broadcast_to(even, person[at][..., :3].shape)
    alone = over(flat, person[at])
    seed, way = int(draw.get("seed", 17)), draw.get("way", "hole")
    # The part stays painted out for a caller's own hole prompt. The wider crop includes the remaining figure without putting that part back.
    context = (person[at][..., 3] > 127) & ~hole[at] if draw.get("wide") else None
    res = layer_fill_shared.fill_behind(
        alone, hole[at], draw.get("thing", "covered place"), behind=draw["words"], prompt=draw.get("prompt") if way == "words" else None, seeds=(seed, seed+1),
        show_target=way, hole_prompt=draw.get("hole_prompt"), crop_context=context,
        edit_model=draw.get("model", "flux3-klein"), runner=draw.get("runner"), stage=draw.get("folder"),
        priority=draw.get("priority", 3), pixel_art=draw.get("pixel_art"))
    rows = []
    for c in res.get("candidates") or ():
        full = _cand_full_image(c, alone)
        if full is None:
            continue
        canvas = np.empty(person.shape[:2] + (3,), np.uint8)
        canvas[:] = even
        canvas[at] = full
        rows.append(dict(id=c.get("id"), picture=canvas, rest=_step(canvas, np.broadcast_to(even, canvas.shape)) > GROUND_STEP,
                         edge_step=round(_fit(alone, full, hole[at]), 1), notes=c.get("notes") or []))
    return res, sorted(rows, key=lambda row: row["edge_step"])


def _disc_at(j, free_at, hits, sy0, sx0, sy1, sx1):
    import numpy as np

    if not (j and j.get("radius")):
        return np.zeros((sy1 - sy0, sx1 - sx0), bool)
    yy, xx = np.ogrid[sy0:sy1, sx0:sx1]
    if j["kind"] == "same":
        wide, _ = _reach_eval(j, (sy1 - sy0, sx1 - sx0), free_at, hits, y0=sy0, x0=sx0)
        return np.hypot(xx - j["at"][0], yy - j["at"][1]) <= wide
    return np.hypot(xx - j["at"][0], yy - j["at"][1]) <= j["radius"]


def make_part(picture, person, part, joint, ground, *, behind=None, draw=None, hard=False):
    """One part off a thing, with what lies beneath it and the run-ons at its joint.

    `picture`: H x W x 3, everything in front of the part already gone. `person`: the whole thing with the part, a mask or the layer of an
    earlier call. `part`: its seen outline, a mask or a cutout. `joint`: {at, kind, front, range, across, from} or None for a thing that is
    held or only lies there. `ground`: the picture with the whole thing gone. `behind`: a chosen draft without the part, or {picture, rest}
    with the outline of what is left of the thing in that draft. `draw`: {words, thing, model, seed, folder, runner, way, prompt}: only drafts
    come back, and the one the caller chooses goes in as `behind`. `way`: "hole" paints the part out before the model sees it, "words" shows it
    and takes `prompt`. A returned part or rest does as `person` for the next call.
    Returns part, rest, picture, at_rest, made, joint, covered, order, needs_drawing, notes and drafts.
    """
    import cv2
    import math
    import numpy as np
    from scipy import ndimage
    from scipy.spatial import cKDTree

    picture, ground, person, part = (np.asarray(a) for a in (picture, ground, person, part))
    if picture.ndim != 3 or picture.shape[2] not in (3, 4):
        raise ValueError(f"picture must be height x width x 3 or 4; got {picture.shape}")
    h, w = picture.shape[:2]
    if joint is not None and not isinstance(joint, dict):
        raise ValueError('joint must be {"at": [x, y], "kind": ..., "front": ..., "range": [lo, hi]} or None')
    draft = behind if not isinstance(behind, dict) else behind.get("picture")
    if isinstance(behind, dict) and draft is None:
        raise ValueError("behind must be a picture or {picture, rest}")
    outline = behind.get("rest") if isinstance(behind, dict) else None
    source = (joint or {}).get("from")
    for name, a, ways in (("ground", ground, (3, 4)), ("person", person, (0, 4)), ("part", part, (0, 3, 4)), ("behind", draft, (3, 4)),
                          ("behind.rest", outline, (0,)), ("joint.from", source, (0,))):
        if a is None:
            continue
        a = np.asarray(a)
        if a.ndim not in (2, 3) or (a.shape[2] if a.ndim == 3 else 0) not in ways:
            raise ValueError(f"{name} must be " + " or ".join("a mask (height x width)" if n == 0 else f"height x width x {n}" for n in ways) + f"; got {a.shape}")
        if a.shape[:2] != (h, w):
            raise ValueError(f"{name} is {a.shape[1]} x {a.shape[0]}, the picture {w} x {h}")
    notes = []
    say_full = lambda text, where=None: notes.append({"text": text, "box": None if where is None else _place(where)})
    clear = picture[..., 3] if picture.shape[2] == 4 else None
    if ground.shape[2] == 4 and (ground[..., 3] < 255).any():
        say_full("The ground is see-through here; it is taken as solid in the colour it holds.", ground[..., 3] < 255)
    picture = picture[..., :3].astype(np.uint8, copy=False)
    ground = ground[..., :3].astype(np.uint8, copy=False)
    cutout = part if part.ndim == 3 and part.shape[2] == 4 else None
    seen = part[..., 3] > 127 if cutout is not None else part > 0 if part.ndim == 2 else part[..., 0] > 127
    person_any = person > 0 if person.ndim == 2 else person[..., 3] > 0
    if not person_any.any() or not seen.any():
        raise ValueError("The outline of the part does not lie on the thing.")

    if _WINDOW_ENABLED:
        support = person_any | seen
        if outline is not None:
            support = support | (np.asarray(outline) > 0)
        py0, px0, py1, px1 = _box(support, 0)
        if joint:
            for k in ("at", "across"):
                pt = joint.get(k)
                if isinstance(pt, (list, tuple, np.ndarray)) and len(pt) == 2 and all(isinstance(n, (int, float, np.number)) and math.isfinite(n) for n in pt):
                    px_i, py_i = int(round(float(pt[0]))), int(round(float(pt[1])))
                    py0, px0 = min(py0, py_i), min(px0, px_i)
                    py1, px1 = max(py1, py_i + 1), max(px1, px_i + 1)
        pad_p = 80 + _WINDOW_EXTRA
        py0, px0, py1, px1 = _expand(py0, px0, py1, px1, pad_p, h, w)
    else:
        py0, px0, py1, px1 = 0, 0, h, w
    psl = np.s_[py0:py1, px0:px1]
    ph, pw = py1 - py0, px1 - px0
    say = lambda text, where=None, dy=0, dx=0: notes.append({"text": text, "box": None if where is None else _place(where, y0=py0 + dy, x0=px0 + dx)})

    pic_p = picture[psl]
    gnd_p = ground[psl]
    clear_p = None if clear is None else clear[psl]
    cutout_p = None if cutout is None else cutout[psl]
    seen_p = seen[psl]
    person_p = person[psl]
    if person_p.ndim == 2:
        person_p = cut(pic_p, person_p > 0, gnd_p, hard=hard)
        if clear_p is not None:       # what the picture shows half through stays so
            person_p[..., 3] = np.minimum(person_p[..., 3], clear_p)
            person_p[person_p[..., 3] == 0] = 0
    if not (seen_p & (person_p[..., 3] > 127)).any():
        raise ValueError("The outline of the part does not lie on the thing.")
    if cutout_p is not None:      # what the outline of the thing left out of a part that is cut out by itself
        cy0, cx0, cy1, cx1 = _box(cutout_p[..., 3] > 127, RIM + 4) if (cutout_p[..., 3] > 127).any() else (0, 0, 0, 0)
        if cy1 > cy0:
            csl = np.s_[cy0:cy1, cx0:cx1]
            gone = ndimage.binary_opening((cutout_p[csl][..., 3] > 127) & (person_p[csl][..., 3] <= 127), iterations=1)
            lost = (cutout_p[csl][..., 3] > person_p[csl][..., 3]) & ndimage.binary_dilation(gone, iterations=RIM + 1)
            if lost.any():
                person_p = person_p.copy()
                person_p[csl][lost] = cutout_p[csl][lost]
    kind = (joint or {}).get("kind", "same") if joint else None
    solid_all = person_p[..., 3] > 127
    apart = None
    if kind == "same":          # near its pivot the two are one surface, whose lines run across the seam
        near = _settle(joint, seen_p & solid_all, ~seen_p & solid_all, y0=py0, x0=px0, full_shape=(h, w))
        yy_p, xx_p = np.ogrid[py0:py1, px0:px1]
        apart = np.hypot(yy_p - near["at"][1], xx_p - near["at"][0]) > 1.3*near["radius"]
    own, rest_own = _shares(person_p, seen_p, pic_p, kind, not joint or joint.get("front", "part") == "part", hard, cutout is not None, apart)
    if joint and joint.get("front") == "rest" and behind is not None:
        say("The part lies beneath the rest here, so it covers nothing of it and `behind` was not used.")
    sy0, sx0, sy1, sx1 = _box(seen_p, 2) if _WINDOW_ENABLED else (0, 0, ph, pw)
    ssl = np.s_[sy0:sy1, sx0:sx1]
    seen_s = seen_p[ssl]
    solid_s = solid_all[ssl]
    moved_s = seen_s & solid_s & ~own[ssl]
    if ndimage.binary_opening(moved_s, iterations=1).any() or cutout is None and moved_s.sum() > .02*seen_s.sum():
        say("Thin strips along the outline of the part were left with the rest, whose rim they are.", moved_s, sy0, sx0)
    ids_s, _ = ndimage.label(seen_s & solid_s, np.ones((3, 3)))
    small = np.flatnonzero(np.bincount(ids_s.ravel())[1:] < 30) + 1
    if len(small):
        say(f"{len(small)} piece{'s' if len(small) > 1 else ''} of the part of fewer than 30 pixels: too small to cut cleanly, kept with the part as given.",
            np.isin(ids_s, small), sy0, sx0)
    solid = lambda m: m & solid_all
    j = _settle(joint, solid(own), solid(rest_own), y0=py0, x0=px0, full_shape=(h, w)) if joint else None
    part_front = j is None or j["front"] == "part"
    look = pic_p.copy()
    has_p = person_p[..., 3] > 0
    look[has_p] = person_p[has_p, :3]       # what earlier calls completed counts as the thing's own
    free_at, hits = 0.0, []
    if j and j.get("radius"):
        x_at = min(max(int(round(j["at"][0])), 0), w - 1) - px0
        y_at = min(max(int(round(j["at"][1])), 0), h - 1) - py0
        free_at = _edt_at_point(solid_all, x_at, y_at, limit=float(j["radius"])) if 0 <= y_at < ph and 0 <= x_at < pw else 0.0
        ey0, ex0, ey1, ex1 = _box(own, 8) if (_WINDOW_ENABLED and own.any()) else (0, 0, ph, pw)
        esl = np.s_[ey0:ey1, ex0:ex1]
        hits = _reach_ends(j, solid(own)[esl], solid(rest_own)[esl], solid_all[esl], y0=py0 + ey0, x0=px0 + ex0)
    draft_arr = None if draft is None else np.asarray(draft)[..., :3].astype(np.uint8, copy=False)
    if part_front and draft_arr is not None and not hard:
        # Beside the part a few pixels are mixed with it or lie in its shade. Where the draft kept the thing a little farther out,
        # a pixel that differs from it here is of the part: it goes with it, and the thing beneath takes the draft there.
        ty0, tx0, ty1, tx1 = _box(own, 72 + _WINDOW_EXTRA) if _WINDOW_ENABLED else (0, 0, ph, pw)
        tsl = np.s_[ty0:ty1, tx0:tx1]
        own_t, rest_t, solid_t, look_t = own[tsl], rest_own[tsl], solid_all[tsl], look[tsl]
        disc_t = _disc_at(j, free_at, hits, py0 + ty0, px0 + tx0, py0 + ty1, px0 + tx1)
        dil2 = ndimage.binary_dilation(own_t, iterations=RIM + 2)
        rim = dil2 & rest_t & ~disc_t
        ring = ndimage.binary_dilation(own_t, iterations=RIM + 6) & (rest_t & solid_t) & ~dil2
        if ring.any():
            draft_t = draft_arr[py0 + ty0:py0 + ty1, px0 + tx0:px0 + tx1]
            iy, ix = ndimage.distance_transform_edt(~ring, return_distances=False, return_indices=True)
            draft_t = _toned(draft_t, look_t, (rest_t & solid_t) & ~dil2)
            usual = ndimage.gaussian_filter(_step(look_t, draft_t)[iy, ix], 3)
            mixed = rim & (usual <= 2*SURFACE) & (np.abs(look_t.astype(int) - draft_t).max(axis=2) > 8 + 2*usual)
            # Mixed is what lies between the two colours, or is the thing's colour in shade. Any other colour is a mark of the thing itself.
            so_t = own_t & solid_t
            inner = ndimage.binary_erosion(so_t, iterations=RIM + 1)
            iy, ix = ndimage.distance_transform_edt(~(inner if inner.any() else so_t), return_distances=False, return_indices=True)
            low, seen_here = draft_t.astype(np.float32), look_t.astype(np.float32)
            way = ndimage.median_filter(look_t, (3, 3, 1)).astype(np.float32)[iy, ix] - low
            t = np.clip(((seen_here - low)*way).sum(axis=2)/np.maximum((way*way).sum(axis=2), 1), 0, 1)[..., None]
            shade = np.clip((seen_here*low).sum(axis=2)/np.maximum((low*low).sum(axis=2), 1), .3, 1)[..., None]
            mixed &= np.minimum(np.abs(low + t*way - seen_here).max(axis=2), np.abs(low*shade - seen_here).max(axis=2)) < SURFACE
            mixed = rim & (ndimage.uniform_filter((own_t | mixed).astype(np.float32), 5) > .5)      # no lone pixels on either side
            ids_m, _ = ndimage.label(own_t | mixed)
            mixed &= np.isin(ids_m, np.unique(ids_m[own_t]))
            if mixed.any():
                own = own.copy()
                rest_own = rest_own.copy()
                own[tsl] |= mixed
                rest_own[tsl] &= ~mixed
    P_p = np.zeros_like(person_p)
    R_p = np.zeros_like(person_p)
    P_p[own] = person_p[own]
    R_p[rest_own] = person_p[rest_own]
    made_part_p = np.zeros((ph, pw), bool)
    made_rest_p = np.zeros((ph, pw), bool)
    body = solid(own)
    solid_rest = solid(rest_own)

    # What the part lay over. The joint itself is left out: there the thing's own pixels run on.
    cy0, cx0, cy1, cx1 = _box(own, 8) if (_WINDOW_ENABLED and own.any()) else (0, 0, ph, pw)
    csl = np.s_[cy0:cy1, cx0:cx1]
    covered_p = np.zeros((ph, pw), bool)
    if part_front:
        cov_c = ndimage.binary_dilation(own[csl], iterations=2) & ~solid_rest[csl]
        if j and j["kind"] in ("same", "cover"):
            cov_c &= ~_disc_at(j, free_at, hits, py0 + cy0, px0 + cx0, py0 + cy1, px0 + cx1)
        covered_p[csl] = cov_c
    given_arr = None
    behind_arr = behind
    if isinstance(behind, dict):
        given_arr, behind_arr = behind.get("rest"), behind["picture"]
        given_arr = None if given_arr is None else np.asarray(given_arr) > 0
    # A part beside the thing touches it at the joint; one that lies over it has the thing along its side as well.
    own_c = own[csl]
    side_c = own_c & ~ndimage.binary_erosion(own_c, iterations=1)
    if j and j.get("radius"):
        yy_c, xx_c = np.ogrid[py0 + cy0:py0 + cy1, px0 + cx0:px0 + cx1]
        side_c &= np.hypot(xx_c - j["at"][0], yy_c - j["at"][1]) > 1.5*j["radius"]
    over_it_c = side_c & ndimage.binary_dilation(solid_rest[csl], iterations=RIM + 1)
    needs = bool(part_front and behind_arr is None and over_it_c.sum() > .15*max(1, side_c.sum()))
    if draw:
        if not covered_p.any():
            raise ValueError("The part lies over nothing of the thing; there is nothing to draw.")
        covered_full = np.zeros((h, w), bool)
        covered_full[psl] = covered_p
        person_full = np.zeros((h, w, 4), np.uint8)
        person_full[psl] = person_p
        res, rows = _drawn(person_full, covered_full, draw)
        return {"part": None, "rest": None, "picture": None, "at_rest": None, "made": None, "joint": j, "covered": covered_full, "order": None,
                "needs_drawing": True, "notes": notes, "drafts": rows, "fill": res}
    if part_front and behind_arr is None and (j is None or j["kind"] in ("axle", "hinge")):
        # What wears a thing goes on beneath it between the places where it is seen. What it looks like there is for a draft to say.
        hull = np.zeros((ph, pw), np.uint8)
        pts = np.argwhere(solid_rest)[:, ::-1].astype(np.int32)
        if len(pts):
            if j and j["kind"] == "axle":       # what bears an axle reaches it
                pts = np.vstack([pts, np.rint([[j["at"][0] - px0, j["at"][1] - py0]]).astype(np.int32)])
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
        hidden = own & (hull > 0) & ~solid_rest
        if ndimage.binary_opening(hidden, iterations=RIM).any():
            needs = True
            say("Something of the rest may lie hidden here. It was left empty; pass a draft as `behind`.", hidden)
    if part_front and behind_arr is not None:
        behind_p = np.asarray(behind_arr)[psl][..., :3].astype(np.uint8, copy=False)
        given_p = None if given_arr is None else given_arr[psl]
        rest_area = int(solid_rest.sum())
        reach_un = max(8, .04*np.sqrt(rest_area))
        pad_b = max(96, int(math.ceil(reach_un)) + 84) + _WINDOW_EXTRA
        if _WINDOW_ENABLED:
            by0, bx0, by1, bx1 = _box(own, pad_b)
        else:
            by0, bx0, by1, bx1 = 0, 0, ph, pw
        bsl = np.s_[by0:by1, bx0:bx1]
        is_sub_b = by0 > 0 or bx0 > 0 or by1 < ph or bx1 < pw
        ed_b = _dist_to_interior_edge(by1 - by0, bx1 - bx0, by0, bx0, by1, bx1, ph, pw) if is_sub_b else None
        part_beh_b = covered_p[bsl] & (body[bsl] | ndimage.binary_dilation(own[bsl], iterations=2))
        hr = _hidden_rest(
            behind_p[bsl], gnd_p[bsl], part_beh_b, solid_rest[bsl],
            None if given_p is None else given_p[bsl],
            rest_area=rest_area, rest_full=solid_rest if is_sub_b else None,
            origin=(by0, bx0), edge_dist=ed_b,
        )
        if hr is None:
            by0, bx0, by1, bx1 = 0, 0, ph, pw
            bsl = np.s_[by0:by1, bx0:bx1]
            is_sub_b, ed_b = False, None
            part_beh_b = covered_p & (body | ndimage.binary_dilation(own, iterations=2))
            inside_b, dent_b = _hidden_rest(behind_p, gnd_p, part_beh_b, solid_rest, given_p)
        else:
            inside_b, dent_b = hr
        foreign_b = np.zeros_like(inside_b)
        if given_p is None and inside_b.any() and rest_own.any():
            seen_rest = look[solid_rest].astype(np.float32)
            strange_b = np.zeros_like(inside_b)
            strange_b[inside_b] = cKDTree(seen_rest[::max(1, len(seen_rest)//3000)]).query(behind_p[bsl][inside_b].astype(np.float32))[0] > 3*SURFACE
            strange_b = ndimage.binary_opening(strange_b, iterations=2)
            if strange_b.any():
                strange_b = ndimage.binary_dilation(strange_b, iterations=2) & inside_b
                inside_b, dent_b = inside_b & ~strange_b, dent_b & ~strange_b
                foreign_b = strange_b
                say("The draft shows something here in colours the rest does not have. It was left out; if it is of the rest, pass `behind` with `rest`.",
                    strange_b, by0, bx0)
        behind_b = behind_p[bsl]
        look_b = look[bsl]
        own_b, rest_b, solid_rest_b = own[bsl], rest_own[bsl], solid_rest[bsl]
        paint_b = behind_b.copy() if hard else _toned(behind_b, look_b, solid_rest_b & ~ndimage.binary_dilation(own_b, iterations=RIM))
        beside_b = np.zeros_like(inside_b)
        if not hard:
            un = _unshaded(paint_b, inside_b, solid_rest_b, gnd_p[bsl], reach_un, edge_dist=ed_b, tone_pad=52)
            if un is None:
                paint_full = _toned(behind_p, look, solid_rest & ~ndimage.binary_dilation(own, iterations=RIM))
                ins_full = np.zeros((ph, pw), bool)
                ins_full[bsl] = inside_b
                paint_full, beside_full = _unshaded(paint_full, ins_full, solid_rest, gnd_p, reach_un)
                paint_b, beside_b = paint_full[bsl], beside_full[bsl]
            else:
                paint_b, beside_b = un
        base_b = np.where(rest_b[..., None], look_b, behind_b).astype(np.uint8)
        whole_b = ndimage.binary_closing(np.pad(solid_rest_b | inside_b | dent_b, 4), iterations=2)[4:-4, 4:-4]
        whole_b &= ~foreign_b
        dent_b |= whole_b & ~inside_b & (R_p[bsl][..., 3] < 255) & ndimage.binary_dilation(own_b, iterations=RIM + 1)      # no crack along the old edge
        if dent_b.any():
            known_b = ndimage.binary_erosion(solid_rest_b, iterations=2) | ndimage.binary_erosion(inside_b, iterations=2)
            # If known_b might not contain the nearest known pixels of dent_b inside W_beh, carried_on handles full P_win fallback cleanly.
            if is_sub_b:
                known_p = ndimage.binary_erosion(solid_rest, iterations=2)
                known_p[bsl] |= ndimage.binary_erosion(inside_b, iterations=2)
                dent_p = np.zeros((ph, pw), bool)
                dent_p[bsl] = dent_b
                base_p = np.where(rest_own[..., None], look, behind_p).astype(np.uint8)
                paint_b = np.where(dent_b[..., None], carried_on(base_p, known_p, dent_p)[bsl], paint_b)
            else:
                paint_b = np.where(dent_b[..., None], carried_on(base_b, known_b, dent_b), paint_b)
            if ndimage.binary_opening(dent_b, iterations=2).any():
                say("The draft shows no body here; its side was carried on straight from what is seen above and below.", dent_b, by0, bx0)
        fill_b = (inside_b | dent_b) & (R_p[bsl][..., 3] < 255)
        if j and j.get("radius"):       # nothing of it may stand out beside the joint when the part turns away
            yy_b, xx_b = np.ogrid[py0 + by0:py0 + by1, px0 + bx0:px0 + bx1]
            near_b = np.hypot(xx_b - j["at"][0], yy_b - j["at"][1]) <= 3*j["radius"]
            if (fill_b & near_b & ~solid_rest_b).any():
                rm_b = _room_at(own | rest_own, solid_all, j, True, free_at, hits, fill_b & near_b & ~solid_rest_b,
                                py0 + by0, px0 + bx0, py0, px0, h, w)
                fill_b &= ~near_b | rm_b | solid_rest_b
        # Check for disconnected crumbs of fill_b.
        if fill_b.any():
            ids_f, n_f = ndimage.label(fill_b | solid_rest_b, np.ones((3, 3)))
            if n_f > 1:
                held_f = np.unique(ids_f[solid_rest_b])
                loose_f = fill_b & ~np.isin(ids_f, held_f[held_f > 0])
                if loose_f.any():
                    if is_sub_b:
                        fill_p = np.zeros((ph, pw), bool)
                        fill_p[bsl] = fill_b
                        ids_fp, n_fp = ndimage.label(fill_p | solid_rest, np.ones((3, 3)))
                        if n_fp > 1:
                            size_fp = np.bincount(ids_fp.ravel())
                            crumb_fp = (size_fp < SCRAP*size_fp[1:].max()) & ~np.isin(np.arange(n_fp + 1), ids_fp[solid_rest])
                            fill_b &= ~crumb_fp[ids_fp[bsl]]
                    else:
                        size_f = np.bincount(ids_f.ravel())
                        crumb_f = (size_f < SCRAP*size_f[1:].max()) & ~np.isin(np.arange(n_f + 1), ids_f[solid_rest_b])
                        fill_b &= ~crumb_f[ids_f]
        if fill_b.any():
            fill_p = np.zeros((ph, pw), bool)
            fill_p[bsl] = fill_b
            whole = ndimage.binary_closing(np.pad(solid_rest | fill_p, 4), iterations=2)[4:-4, 4:-4]
            fill_p[bsl] |= ndimage.binary_erosion(whole, iterations=RIM)[bsl] & (R_p[bsl][..., 3] < 255) & ndimage.binary_dilation(own_b, iterations=2*RIM + 1)
            fill_b = fill_p[bsl]
            if hard:
                soft = whole.astype(np.float32)
            else:                       # its outer rim is as soft as the draft shows it against the empty ground
                whole = _even(whole, solid_rest, 2.5)
                src_p = look.copy()
                src_p[bsl][fill_b] = paint_b[fill_b]
                soft = cut(src_p, whole, gnd_p)[..., 3]/255.
                fy0, fx0, fy1, fx1 = _box(fill_p, 8)
                fsl = np.s_[fy0:fy1, fx0:fx1]
                beside_p = np.zeros((ph, pw), bool)
                beside_p[bsl] = beside_b
                blunt_f = ndimage.binary_dilation(beside_p[fsl], iterations=2)       # the draft has no empty ground there to measure against
                wf = whole[fsl].astype(np.float32)
                sf = np.where(blunt_f, ndimage.gaussian_filter(wf, 1), soft[fsl])
                soft[fsl] = np.minimum(np.maximum(sf, ndimage.gaussian_filter(wf, .8) - .35), 1)
            deep = ndimage.binary_erosion(whole, iterations=RIM)
            soft[deep] = 1
            R_p[bsl][fill_b, :3] = paint_b[fill_b]
            R_p[..., 3] = np.where(fill_p | deep & (R_p[..., 3] > 127), np.maximum(np.rint(soft*255), R_p[..., 3]), R_p[..., 3]).astype(np.uint8)
            made_rest_p |= fill_p

    # The run-ons at the joint.
    shared_p = np.zeros((ph, pw), bool)
    if j and j["kind"] in ("same", "cover") and j.get("radius"):
        back, front = (R_p, P_p) if part_front else (P_p, R_p)
        b_own, f_own = (rest_own, own) if part_front else (own, rest_own)
        at, r = j["at"], j["radius"]
        lo, hi = j["range"]
        most = max(abs(lo), abs(hi))
        if _WINDOW_ENABLED:
            oy0, ox0, oy1, ox1 = _box(own, 32 + _WINDOW_EXTRA)
            rad_j = int(math.ceil(max(4.8*r + 20, 3.5*r + 28))) + _WINDOW_EXTRA
            ay_l, ax_l = int(round(at[1])) - py0, int(round(at[0])) - px0
            jy0, jx0 = max(0, min(oy0, ay_l - rad_j)), max(0, min(ox0, ax_l - rad_j))
            jy1, jx1 = min(ph, max(oy1, ay_l + rad_j + 1)), min(pw, max(ox1, ax_l + rad_j + 1))
        else:
            jy0, jx0, jy1, jx1 = 0, 0, ph, pw
        jsl = np.s_[jy0:jy1, jx0:jx1]
        is_sub_j = jy0 > 0 or jx0 > 0 or jy1 < ph or jx1 < pw
        ed_j = _dist_to_interior_edge(jy1 - jy0, jx1 - jx0, jy0, jx0, jy1, jx1, ph, pw) if is_sub_j else None
        b_own_j, f_own_j = b_own[jsl], f_own[jsl]
        per_j = person_p[jsl]
        b_seen_j = b_own_j & (per_j[..., 3] > 127)
        f_sure_j = f_own_j & (per_j[..., 3] == 255)
        seam_j = _seam(b_seen_j, f_sure_j)
        if not seam_j.any():
            say("The part does not touch the rest at this joint, so nothing runs on.")
        else:
            disc_j = _disc_at(j, free_at, hits, py0 + jy0, px0 + jx0, py0 + jy1, px0 + jx1)
            reach_j = disc_j.copy()
            frm_p = None if j.get("from") is None else (np.asarray(j["from"])[psl] > 0)
            limb_seen_j = b_seen_j if frm_p is None else b_seen_j & frm_p[jsl]
            if not made_rest_p.any():
                # Beside the joint each place of the seam opens as far as it lies from the pivot.
                # Far from it the two only lie side by side: there the run-on tapers out.
                gap, (iy, ix) = ndimage.distance_transform_edt(~seam_j, return_indices=True)
                off = np.hypot(ix + px0 + jx0 - at[0], iy + py0 + jy0 - at[1])
                reach_j |= gap <= np.minimum(off*np.sin(np.radians(min(most, 90))), .6*r)*np.clip(3 - off/r, 0, 1) + 1.5
            if limb_seen_j.any():
                got_m = _mouth(limb_seen_j, seam_j, at, y0=py0 + jy0, x0=px0 + jx0, edge_dist=ed_j)
                if got_m is None:
                    b_seen_p = b_own & solid_all
                    limb_seen_p = b_seen_p if frm_p is None else b_seen_p & frm_p
                    seam_p = np.zeros((ph, pw), bool)
                    seam_p[jsl] = seam_j
                    mid, u, half = _mouth(limb_seen_p, seam_p, at, y0=py0, x0=px0)
                else:
                    mid, u, half = got_m
            else:
                mid, u, half = np.array(at), np.array([0., -1.]), r
            half = min(half, r) if j.get("given") else half
            if j["kind"] == "cover":
                reach_j = (reach_j & ~disc_j) & (not j.get("given")) | _swept(mid, u, half, at, reach_j.shape, y0=py0 + jy0, x0=px0 + jx0)
            back_j, front_j = back[jsl], front[jsl]
            beneath_j = reach_j & f_sure_j & (back_j[..., 3] < 255)
            # No slit between the limb and its run-on, not at the ends of the seam either, where the front has its soft rim.
            shut_j = ndimage.binary_closing(np.pad(b_seen_j | beneath_j, 6), iterations=3)[6:-6, 6:-6]
            beneath_j |= shut_j & f_own_j & (per_j[..., 3] > 0) & (back_j[..., 3] < 255) & ndimage.binary_dilation(seam_j, iterations=8)
            room_j = _room_at(own | rest_own, solid_all, j, part_front, free_at, hits, beneath_j,
                              py0 + jy0, px0 + jx0, py0, px0, h, w)
            if j["kind"] == "cover":        # with the pivot deep beneath the cover the limb goes on to it as wide as it is; its sides stay in line
                deep_d = float((np.array(at) - mid) @ u)
                if deep_d > .5*r:
                    yy_j, xx_j = np.ogrid[py0 + jy0:py0 + jy1, px0 + jx0:px0 + jx1]
                    along, off_l = (xx_j - mid[0])*u[0] + (yy_j - mid[1])*u[1], np.abs((yy_j - mid[1])*u[0] - (xx_j - mid[0])*u[1])
                    room_j = room_j | (along >= -half) & (along <= deep_d) & (off_l <= half)
            beneath_j &= room_j
            clear_rim_j = f_own_j & (per_j[..., 3] > 0) & (per_j[..., 3] < 255)
            held_j = b_seen_j | (back_j[..., 3] > 127)
            if not hard:
                beneath_j &= _even(beneath_j, held_j) | ndimage.binary_dilation(seam_j, iterations=2)
            look_j = look[jsl]
            if j["kind"] == "same":
                paint_j = look_j
            else:
                known_j = ndimage.binary_erosion(b_own_j & (per_j[..., 3] == 255), iterations=2)
                if frm_p is not None:
                    known_j &= frm_p[jsl]
                yy_j, xx_j = np.ogrid[py0 + jy0:py0 + jy1, px0 + jx0:px0 + jx1]
                close_j = known_j & (np.hypot(xx_j - at[0], yy_j - at[1]) <= 3.5*r)
                if close_j.any():
                    known_j = close_j
                    ink_j = _ink(look, b_own, area=int(b_own.sum()), roi=(jy0, jx0, jy1, jx1))[jsl]
                    plain_j = known_j & ~ndimage.binary_dilation(ink_j, iterations=1)
                    known_j = plain_j if plain_j.sum() > .2*known_j.sum() else known_j
                    paint_j = carried_on(look_j, known_j, beneath_j)
                else:
                    known_p = ndimage.binary_erosion(b_own & (person_p[..., 3] == 255), iterations=2)
                    if frm_p is not None:
                        known_p &= frm_p
                    plain_p = known_p & ~ndimage.binary_dilation(_ink(look, b_own), iterations=1)
                    known_p = plain_p if plain_p.sum() > .2*known_p.sum() else known_p
                    if not known_p.any():
                        say("There is no surface to carry on at this joint; the colours of the part in front were taken.", seam_j, jy0, jx0)
                    beneath_p = np.zeros((ph, pw), bool)
                    beneath_p[jsl] = beneath_j
                    paint_j = carried_on(look, known_p, beneath_p)[jsl]
            back_j[beneath_j, :3] = paint_j[beneath_j]
            soft_j = np.ones(beneath_j.shape) if hard else ndimage.gaussian_filter((beneath_j | held_j).astype(np.float32), .8)
            soft_j[ndimage.binary_dilation(seam_j, iterations=1)] = 1
            back_j[beneath_j, 3] = np.maximum(np.minimum(np.rint(soft_j*255), per_j[..., 3]), back_j[..., 3])[beneath_j]
            (made_rest_p if part_front else made_part_p)[jsl] |= beneath_j
            shared_p[jsl] = beneath_j & clear_rim_j
            if j["kind"] == "same":     # one surface: the front one fades out over the back one
                flat_j = disc_j & b_own_j & (per_j[..., 3] == 255) & (front_j[..., 3] == 0)
                flat_j = _one_surface(look_j, seam_j & disc_j if (seam_j & disc_j).any() else seam_j, f_sure_j, flat_j, r)
                if flat_j.any():
                    far_j = ndimage.distance_transform_edt(~f_own_j)
                    # Close to the outline it fades only just before the disc ends, or the outline would sink in at the seam.
                    rim_j = ndimage.distance_transform_edt(disc_j | (per_j[..., 3] == 0))
                    deep_raw = ndimage.distance_transform_edt(per_j[..., 3] > 127)
                    need_full_f = False
                    if is_sub_j and ed_j is not None:
                        if ((far_j[flat_j] < max(r, 1)) & (far_j[flat_j] >= ed_j[flat_j])).any():
                            need_full_f = True
                        if ((deep_raw[flat_j] < max(.35*r, 1.5)) & (deep_raw[flat_j] >= ed_j[flat_j])).any():
                            need_full_f = True
                    if need_full_f:
                        far_j = ndimage.distance_transform_edt(~f_own)[jsl]
                        deep_raw = ndimage.distance_transform_edt(solid_all)[jsl]
                    deep_j = np.clip(deep_raw, 1.5, max(.35*r, 1.5))
                    t_j = np.clip(np.minimum(1 - far_j/max(r, 1), rim_j/deep_j), 0, 1)
                    t_j = (t_j > .5).astype(float) if hard else t_j*t_j*(3 - 2*t_j)
                    front_j[flat_j, :3] = look_j[flat_j]
                    front_j[flat_j, 3] = np.rint(255*t_j)[flat_j]
                    front_j[front_j[..., 3] == 0] = 0
                    (made_part_p if part_front else made_rest_p)[jsl] |= flat_j & (front_j[..., 3] > 0)
            if beneath_j.any() and most > 0:
                wide_s = np.hypot(*(np.argwhere(seam_j) + np.array([py0 + jy0, px0 + jx0]) - np.array(at)[::-1]).T).max()
                if wide_s > 4*r and j["kind"] == "cover":
                    say("The two touch far from the joint; look there at both ends of the turn.", seam_j, jy0, jx0)

    # A part in front of its own thing has a rim against what was filled in beneath it.
    p_nz = P_p[..., 3] > 0
    ay0, ax0, ay1, ax1 = _box(p_nz | own, 12 + _WINDOW_EXTRA) if (_WINDOW_ENABLED and (p_nz | own).any()) else (0, 0, ph, pw)
    asl = np.s_[ay0:ay1, ax0:ax1]
    after_a = over(gnd_p[asl], R_p[asl])
    if part_front and made_rest_p.any() and not hard:
        own_a = own[asl]
        P_a, R_a, per_a = P_p[asl], R_p[asl], person_p[asl]
        disc_a = _disc_at(j, free_at, hits, py0 + ay0, px0 + ax0, py0 + ay1, px0 + ax1)
        alone_a = cutout_p[asl] if cutout_p is not None else cut(pic_p[asl], own_a, after_a)
        side_a = own_a & ~disc_a if j and j["kind"] in ("same", "cover") else own_a
        inner_a = side_a & (R_a[..., 3] > 0)
        rim_a = (inner_a | ndimage.binary_dilation(own_a, iterations=RIM) & ~own_a & (R_a[..., 3] > 0) & ~disc_a) & (P_a[..., 3] == 0) | inner_a
        rim_a &= own_a | (per_a[..., 3] == 0) | (per_a[..., 3] == 255)      # a half clear pixel that stays has no second owner
        was_a = P_a[..., 3].copy()
        P_a[rim_a] = alone_a[rim_a]
        P_a[..., 3] = np.where((was_a > 0) & (per_a[..., 3] < 255), np.minimum(was_a, P_a[..., 3]), P_a[..., 3])      # what was half clear gets no denser
        if cutout_p is not None:
            P_a[side_a & (cutout_p[asl][..., 3] > 0)] = cutout_p[asl][side_a & (cutout_p[asl][..., 3] > 0)]
        P_a[P_a[..., 3] == 0] = 0
    if shared_p.any():        # a half clear pixel is shared out: the two together are as clear at rest, and of its own colour
        a = np.arange(256)/255
        pairs = 1 - (1 - a[:, None])*(1 - a[None])
        share = np.array([np.unravel_index(np.argmin(np.abs(pairs - v) + 1e-4*np.abs(a[:, None] - a[None])), pairs.shape) for v in a], np.uint8)
        now = person_p[..., 3][shared_p]
        for layer, k in ((P_p, 0), (R_p, 1)):
            layer[shared_p, :3], layer[shared_p, 3] = look[shared_p], share[now, k]
    foot_a = ndimage.binary_dilation(P_p[asl][..., 3] > 0, iterations=3)
    after = picture.copy()
    after[psl][asl][foot_a] = after_a[foot_a]

    if py0 == 0 and px0 == 0 and py1 == h and px1 == w:
        P, R = P_p, R_p
        made = {"part": made_part_p, "rest": made_rest_p}
        covered = covered_p
    else:
        P = np.zeros((h, w, 4), np.uint8)
        R = np.zeros((h, w, 4), np.uint8)
        P[psl] = P_p
        R[psl] = R_p
        made_part = np.zeros((h, w), bool)
        made_rest = np.zeros((h, w), bool)
        made_part[psl] = made_part_p
        made_rest[psl] = made_rest_p
        made = {"part": made_part, "rest": made_rest}
        covered = np.zeros((h, w), bool)
        covered[psl] = covered_p
    layers_p = (R_p, P_p) if part_front else (P_p, R_p)
    if clear is None:
        off = (ground != picture).any(axis=2)
        off[psl] = (over(gnd_p, *layers_p) != pic_p).any(axis=2)
        fix = _layer(picture, off) if off.any() else None
    else:
        layers = (R, P) if part_front else (P, R)
        fix_arr = correction(_layer(picture, clear), ground, layers)
        fix = fix_arr if fix_arr[..., 3].any() else None
    return {"part": P, "rest": R, "picture": after, "at_rest": fix, "made": made, "joint": j, "covered": covered,
            "order": "part over rest" if part_front else "rest over part", "needs_drawing": needs, "notes": notes, "drafts": None}


def carried_behind(picture, person, front, behind=None, ground=None, depth=None):
    """The thing with what of it goes on behind something that stays in the picture, so that it ends whole and not at that edge.

    picture: height x width x 3. person: the thing as RGBA or a mask. front: a mask of what stands before it and stays.
    behind: a picture without `front` and the outline of the thing in it, {"picture": RGB, "rest": mask}; the outline is taken as it is.
    What lies before `front` itself (an arm over the bowl, a held thing) comes off the thing first, or its rim there is made anew too.
    Without `behind` the thing is carried on straight, `depth` pixels in (a quarter of its width when left out), and a note says so.
    Returns {"person": RGBA, "made": mask, "notes": [...]}. Seen pixels stay as they are; a rim that `front` shades is made anew.
    """
    import numpy as np
    from scipy import ndimage

    h, w = picture.shape[:2]
    front = np.asarray(front) > 0
    for name, a in (("person", person), ("front", front), *((("behind.picture", behind["picture"]), ("behind.rest", behind["rest"])) if behind else ())):
        if a.shape[:2] != (h, w):
            raise ValueError(f"{name} is {a.shape[1]} x {a.shape[0]}, the picture {w} x {h}")
    if person.ndim == 2:
        person = cut(picture, person > 0, ground)
    out, notes = person.copy(), []
    person_any = person[..., 3] > 0
    if not person_any.any():
        return {"person": out, "made": np.zeros((h, w), bool), "notes": [{"text": "The thing does not reach what stands before it; nothing goes on there.", "box": None}]}
    ey0, ex0, ey1, ex1 = _box(person_any, RIM + 4) if _WINDOW_ENABLED else (0, 0, h, w)
    esl = np.s_[ey0:ey1, ex0:ex1]
    sure_e = (person[esl][..., 3] > 127) & ~front[esl]
    edge_e = sure_e & ndimage.binary_dilation(front[esl], iterations=RIM + 1)        # its rim there holds the colour of what stands before it
    if not edge_e.any():
        return {"person": out, "made": np.zeros((h, w), bool), "notes": [{"text": "The thing does not reach what stands before it; nothing goes on there.", "box": None}]}
    rest_full = None
    deep = 0
    if behind:
        rest_full = np.asarray(behind["rest"]) > 0
        if _WINDOW_ENABLED:
            wy0, wx0, wy1, wx1 = _box(person_any | rest_full, 72 + _WINDOW_EXTRA)
        else:
            wy0, wx0, wy1, wx1 = 0, 0, h, w
    else:
        cols = np.nonzero(edge_e.any(axis=0))[0]
        deep = int(depth or max(8, .25*(cols[-1] - cols[0] + 1)))
        if _WINDOW_ENABLED:
            wy0, wx0, wy1, wx1 = _box(person_any, max(72, deep + 16) + _WINDOW_EXTRA)
        else:
            wy0, wx0, wy1, wx1 = 0, 0, h, w
    wsl = np.s_[wy0:wy1, wx0:wx1]
    pic_w = picture[wsl][..., :3]
    per_w = person[wsl]
    front_w = front[wsl]
    sure = (per_w[..., 3] > 127) & ~front_w
    edge = sure & ndimage.binary_dilation(front_w, iterations=RIM + 1)
    known = sure & ~edge
    if rest_full is not None:
        rest = rest_full[wsl]
        # A cutout may stop a little short of what stands before it: the draft closes that gap too, or a pale line stays there.
        inside = rest & (front_w | (per_w[..., 3] < 255) & ndimage.binary_dilation(front_w, iterations=RIM + 1))
        ids, _ = ndimage.label(inside | edge, np.ones((3, 3)))
        inside &= np.isin(ids, np.unique(ids[edge]))        # only what hangs on the seen thing
        paint = _toned(behind["picture"][wsl][..., :3].astype(np.uint8, copy=False), pic_w, ndimage.binary_erosion(known, iterations=2) & rest)
        lone = edge & ~ndimage.binary_erosion(rest, iterations=1)       # where the drawn thing is narrower than the seen one, the seen cloth goes on
        if lone.any() and known.any():
            paint = np.where(lone[..., None], carried_on(pic_w, ndimage.binary_erosion(known, iterations=1) if known.sum() > 50 else known, lone), paint)
        if not inside.any():
            notes.append({"text": "The outline in `behind` shows nothing of the thing behind what stands before it.", "box": _place(edge, y0=wy0, x0=wx0)})
    else:
        dist, (iy, ix) = ndimage.distance_transform_edt(~edge, return_indices=True)
        inside = front_w & (dist <= deep)
        ys, xs = np.nonzero(inside)
        # Straight on: as far to each side as the thing is wide at the edge, no fan around its corners.
        cy, cx = (np.argwhere(edge).mean(axis=0) - np.argwhere(known).mean(axis=0)) if known.any() else (1., 0.)
        n = max(np.hypot(cy, cx), 1e-6)
        side = np.array([-cx, cy])/n
        span = np.argwhere(edge) @ side
        inside[ys, xs] = (np.stack([ys, xs], 1) @ side >= span.min()) & (np.stack([ys, xs], 1) @ side <= span.max())
        paint = carried_on(pic_w, ndimage.binary_erosion(known, iterations=1) if known.any() else sure, inside | edge)
        notes.append({"text": "No draft was given: the thing was carried on straight behind what stands before it, and its far end is not drawn.", "box": _place(inside, y0=wy0, x0=wx0)})
    fresh = inside | edge
    soft = ndimage.gaussian_filter((fresh | sure).astype(np.float32), .8)
    out_w = out[wsl]
    out_w[fresh, :3] = paint[fresh]
    out_w[fresh, 3] = np.maximum(np.rint(255*np.clip(1.6*soft - .3, 0, 1)), np.where(edge, per_w[..., 3], 0))[fresh]
    out_w[out_w[..., 3] == 0] = 0
    made_full = np.zeros((h, w), bool)
    made_full[wsl] = fresh
    return {"person": out, "made": made_full, "notes": notes}


def correction(source, ground, layers):
    """What a set of layers, back to front, lacks of the source: a layer that is shown only while nothing of the thing has moved.

    A source with opacity is measured as it looks over the ground.
    """
    source = over(ground, source) if source.shape[2] == 4 else source
    off = (over(ground, *layers) != source).any(axis=2)
    return _layer(source, off)
