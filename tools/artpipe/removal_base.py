"""Keep the draft at the removal and return matching source paint away from it."""
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import seam_cut


def _blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _rgb(lab):
    return np.rint(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).clip(0, 1) * 255).astype(np.uint8)


def _tone(source, raw, sample):
    """Fit a smooth contrast curve and a separate affine correction for each chroma."""
    h, w = sample.shape
    a, b = _lab(source), _lab(raw)
    stride = max(1, int(np.sqrt(sample.size / 26000)))
    sniff = sample[::stride, ::stride]
    aa, bb = a[::stride, ::stride][sniff], b[::stride, ::stride][sniff]
    if len(aa) < 40:
        return raw.copy(), {"anchors": len(aa)}
    # Iteratively reject pairs that are not the same paint. Ridge keeps
    # narrow-range samples from extrapolating wild contrast into the edit.
    inliers = np.ones(len(aa), bool)
    scale = np.ones(3)
    shift = np.median(aa - bb, axis=0)
    for _ in range(4):
        diff = aa - (bb * scale + shift)
        error = np.linalg.norm(diff, axis=1)
        inliers = error <= max(6, np.quantile(error, .68) * 1.55)
        x, y = bb[inliers], aa[inliers]
        centre, reference = x.mean(axis=0), y.mean(axis=0)
        var = ((x - centre) ** 2).mean(axis=0)
        cov = ((x - centre) * (y - reference)).mean(axis=0)
        scale = np.clip((cov + 32) / (var + 32), .72, 1.32)
        shift = reference - scale * centre
    corrected = (b * scale + shift).astype(np.float32)
    # Smooth low-frequency contrast beyond a linear gain, without flattening
    # local grain or fitting a separate curve to each part of the picture.
    residual = (aa - (bb * scale + shift))[inliers]
    lv = bb[inliers, 0]
    anchors = []
    for value in np.arange(0, 101, 10):
        near = np.abs(lv - value) < 9
        if near.sum() >= 36:
            anchors.append((value, float(np.clip(np.median(residual[near, 0]), -4, 4))))
    if len(anchors) >= 3:
        levels, values = zip(*anchors)
        corrected[..., 0] += np.interp(b[..., 0], levels, values, left=0, right=0)
    # Strong shrinkage where a coarse tile has no same-paint evidence.
    delta = a - corrected
    good = sample & (np.linalg.norm(delta, axis=2) < 10)
    dims = (max(4, round(22 * w / max(h, w))), max(4, round(22 * h / max(h, w))))
    mass = _blur(cv2.resize(good.astype(np.float32), dims, interpolation=cv2.INTER_AREA), 1.35)
    field = _blur(cv2.resize(delta * good[..., None], dims, interpolation=cv2.INTER_AREA), 1.35)
    field /= mass[..., None] + .38
    corrected += cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    strong = np.mean(np.abs(residual), axis=0)
    return _rgb(corrected), {"anchors": int(inliers.sum()), "lab_gain": scale.round(3).tolist(),
                              "lab_offset": shift.round(2).tolist(), "anchor_error": strong.round(2).tolist()}


def _body_boxes(rgb):
    from fastdiag_body import faces
    from fastdiag_hands import load

    h, w = rgb.shape[:2]
    found = [("face", tuple(box)) for box in (faces(SimpleNamespace(w=w, h=h, get=lambda _: rgb)) or [])]
    if model := load():
        hits = model.detect(rgb)
        boxes = []
        for hit in hits["orig"] + hits["flip"]:
            points = np.asarray(hit["keypoints"])
            lo, hi = points.min(axis=0), points.max(axis=0)
            middle = (lo + hi) / 2
            pad = np.maximum(3, .12 * (hi - lo))
            if not any(a <= middle[0] <= c and b <= middle[1] <= d for a, b, c, d in boxes):
                boxes.append(tuple(map(int, np.rint([*(lo-pad), *(hi+pad)]))))
        found.extend(("hand", box) for box in boxes)
    seen = []
    for kind, (x0, y0, x1, y1) in found:
        box = (max(0,x0), max(0,y0), min(w,x1), min(h,y1))
        if box[2] - box[0] >= 8 and box[3] - box[1] >= 8:
            seen.append((kind, box))
    return seen


def _match_part(source, draft, box, limit):
    x0, y0, x1, y1 = box
    h, w = source.shape[:2]
    if min(x0, y0, w-x1, h-y1) < limit:
        return 0., 0, 0
    # Search translated fine and mid-frequency structure, independent of tint.
    def feature(im):
        grey = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return _blur(grey, .8) - _blur(grey, 3)
    a = feature(source[y0:y1, x0:x1])
    b = feature(draft[y0-limit:y1+limit, x0-limit:x1+limit])
    matrix = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx,dy) = cv2.minMaxLoc(matrix)
    return float(score), int(dx-limit), int(dy-limit)


def _keep_parts(source, picture, target, zone, available, source_boxes):
    changed = picture.copy()
    questions, facts = [], []
    limit = 3 if max(target.shape) < 1500 else 4
    draft_boxes = _body_boxes(picture)
    for kind, box in source_boxes:
        x0,y0,x1,y1=box
        h,w = y1-y0,x1-x0
        win=np.s_[y0:y1,x0:x1]
        if target[win].mean() > .33:
            continue
        if not available[win].any():
            continue
        # The border of a detector rectangle is allowed to include background.
        yy, xx = np.ogrid[-1:1:complex(h), -1:1:complex(w)]
        radius = np.sqrt(xx**2 + yy**2)
        shape = radius < .91
        touching = bool((shape & zone[win]).sum() > max(4, .04 * shape.sum()))
        near = [r for name,r in draft_boxes if name == kind and abs((r[0]+r[2]-x0-x1)/2) < .55*w
                and abs((r[1]+r[3]-y0-y1)/2) < .5*h]
        moved = not near or min(np.hypot((r[0]+r[2]-x0-x1)/2, (r[1]+r[3]-y0-y1)/2) for r in near) > max(5., .09*w)
        score,dx,dy = _match_part(source,picture,box,limit)
        cutoff = .59 if kind == "face" else .66
        if touching or moved or score < cutoff:
            reason = "touches the removal" if touching else "moved or could not be matched"
            questions.append({"box":box, "kind":kind, "reason":reason,
                              "correlation":round(score,3)})
            continue
        # An interior area stays original. Ease over the remaining width
        # rather than ending it on the fine edge of the detected rectangle.
        alpha = np.clip((1.03-radius)/.52,0,1)
        alpha = alpha**2 * (3-2*alpha)
        dst=np.s_[y0+dy:y1+dy,x0+dx:x1+dx]
        alpha[zone[dst] | ~available[dst]]=0
        blend=alpha[...,None]
        changed[dst]=np.rint(changed[dst]*(1-blend)+source[win]*blend).astype(np.uint8)
        facts.append({"kind":kind,"box":box,"shift":[dx,dy],"correlation":round(score,3)})
    return changed,questions,facts


def _edge_closing(mask, size):
    """Binary closing with edge padding so picture borders are never treated as outside."""
    r = size // 2
    return ndi.binary_closing(np.pad(mask, r, mode="edge"), structure=np.ones((size, size), bool))[r:-r, r:-r]


def _envelope(source, draft, target, available, *, limit=None):
    """Grow the place through connected changes including a shadow or reflection."""
    h, w = target.shape
    if limit and max(h, w) > limit:
        scale = limit / max(h, w)
        size = max(1, round(w * scale)), max(1, round(h * scale))

        def reduced(mask):
            return cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0

        linked, change = _envelope(
            cv2.resize(source, size, interpolation=cv2.INTER_AREA),
            cv2.resize(draft, size, interpolation=cv2.INTER_AREA),
            reduced(target), reduced(available),
        )
        linked, change = (cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                          for mask in (linked, change))
        return (linked & available) | target, change
    delta = _lab(source) - _lab(draft)
    fine = np.linalg.norm(delta,axis=2)
    broad = np.linalg.norm(_blur(delta,1.65),axis=2)
    quiet = available & ~target
    noise = np.quantile(broad[quiet],.38) if quiet.any() else 0
    changes = ((broad > max(9, noise*1.65)) & (fine > 7)) | (fine > max(18, noise*2.55))
    growth = _edge_closing(changes | target, 5) | target
    linked = ndi.binary_propagation(target,structure=np.ones((3,3),bool),mask=(growth & available) | target)
    return linked, changes


def _far_fade(source, picture, zone, changes, available, hold):
    from scipy.ndimage import distance_transform_edt
    length = max(source.shape[:2])
    start = max(15, round(.033 * length))
    spread = max(32, round(.125 * length))
    outer_edge = start + 1.35 * spread
    # Keep an unregistered face or hand all on the draft side. If a held
    # part bridges the transition, the distance field goes around it.
    zone |= hold
    distance = distance_transform_edt(~zone)
    # Keep a displaced object whole where it straddles the transition.
    # Grow the draft side through the component, then rebuild one smooth ramp.
    crossing = changes & available & ~zone
    parts, _ = ndi.label(_edge_closing(crossing, 9))
    for i, win in enumerate(ndi.find_objects(parts),1):
        if win is None:
            continue
        patch = parts[win]==i
        dist=distance[win][patch]
        if len(dist) < max(90, round(.00012*distance.size)):
            continue
        inner = dist.min()
        outer = dist.max()
        # Keep a mismatched component on the draft side wherever the fade
        # would have mixed two depictions of it.
        crosses = inner < outer_edge and outer > start
        if crosses:
            zone[win] |= patch
    distance = distance_transform_edt(~zone)
    far = available & (distance >= outer_edge)
    if not far.any():
        return picture, (~available).astype(np.float32)

    def ease(values):
        t = np.clip(values, 0, 1)
        return t * t * (3 - 2 * t)

    # Where an irregular or cropped margin cannot reach the exact-source
    # field across a broad stretch, leave the local draft-base answer there.
    to_far = distance_transform_edt(~far)
    room = ease((1.8 * spread - to_far) / (.45 * spread))[..., None]
    low = ease((distance - start) / (outer_edge - start))[..., None] * room
    high = ease((distance - start - spread * .18) / (spread * .62))[..., None] * room
    s, d = [im.astype(np.float32) for im in (source, picture)]
    s_low, d_low = [_blur(im, max(2.5, .004 * length)) for im in (s, d)]
    # Leave room for fine linework in a disrupted stretch before handing over.
    strong = _edge_closing(crossing, 5)
    blur = _blur(strong.astype(np.float32),spread*.22)[...,None]
    high *= 1 - .55*blur*(1-low)
    low[~available]=1
    high[~available]=1
    blend=d_low+(s_low-d_low)*low+(d-d_low)+((s-s_low)-(d-d_low))*high
    out = np.clip(np.rint(blend), 0, 255).astype(np.uint8)
    exact = (low[..., 0] == 1) & (high[..., 0] == 1)
    out[exact] = source[exact]
    return out, low[..., 0]


def contact(target, neighbours, shade=None):
    """Measured contact, including the cast shade reaching a separate mask."""
    reach = max(2, round(.004 * max(target.shape)))
    target_size = int(target.sum())
    nearby = ndi.distance_transform_edt(~target) <= reach
    contacts = []
    for name, mask in neighbours:
        size = int(mask.sum())
        if not size or np.count_nonzero(mask & target) > .80 * min(size, target_size):
            continue  # another search result of the target itself
        contact_pixels = max(8, min(45, round(.006 * size)))
        if np.count_nonzero(mask & nearby) >= contact_pixels:
            contacts.append({"name": name, "by": "outline"})
        elif shade is not None and np.count_nonzero(mask & shade) >= contact_pixels:
            contacts.append({"name": name, "by": "shade"})
    return contacts


def _load_plate(source, candidate, pixel_art):
    h, w = source.shape[:2]
    with Image.open(candidate.get("toned_path") or candidate["raw_path"]) as im:
        raw = im.convert("RGB")
    available = np.ones((h, w), bool)
    resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    box = candidate.get("draft_box")
    if not box:
        return np.asarray(raw.resize((w, h), resample)), available
    x0, y0, x1, y1 = box
    plate = source.copy()
    plate[y0:y1, x0:x1] = raw.resize((x1-x0, y1-y0), resample)
    available[:] = False
    available[y0:y1, x0:x1] = True
    return plate, available


def _named_losses(source, matched, output, target, neighbours, available):
    from layer_fill_shared import _check_neighbours_lost

    visible = [(name, mask) for name, mask in neighbours
               if (mask & available).sum() >= .9 * mask.sum()]
    _, evidence = _check_neighbours_lost(source, matched, target, visible, output_rgb=output)
    for finding in evidence:
        if not finding["gone_in_draft"]:
            continue
        name, mask = visible[finding["item"]]
        y, x = np.nonzero(mask)
        yield {"kind": "missing", "name": name,
               "box": [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1],
               "kept": not finding["gone_in_output"]}


def _missing_places(source, matched, output, removal, target, neighbours, available):
    from layer_fill_shared import also_gone

    places = list(_named_losses(source, matched, output, target, neighbours, available))
    # A whole omitted source thing need not have been named. Measure missing
    # registered edges on the actual draft, even outside the source-base join.
    for part in also_gone(source, matched, removal, excluded=~available):
        if part.get("dark") or part.get("lit"):
            continue
        x0, y0, x1, y1 = part["box"]
        if any(max(x0, p["box"][0]) < min(x1, p["box"][2]) and
               max(y0, p["box"][1]) < min(y1, p["box"][3]) for p in places):
            continue
        window = np.s_[y0:y1, x0:x1]
        same = np.max(np.abs(output[window].astype(np.int16) - source[window]), axis=2) <= 5
        places.append({"kind": "missing", "box": part["box"], "kept": bool(same.mean() > .86)})
    return places


def _seam_tone(source, plate, zone, available, changes, protected=None, *, feather=None):
    """Adjust `plate` by a smooth harmonic tone offset that agrees with kept `source` along the seam of `zone`."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    h, w = zone.shape
    paint = zone & available
    if protected is not None:
        paint = paint & ~protected
    if not paint.any():
        return plate
    if feather is None:
        feather = max(2, round(.003 * max(h, w))) + 1
    work = paint if feather <= 0 else ((ndi.distance_transform_edt(~paint) <= feather) & available)
    if protected is not None:
        work = work & ~protected
    outside = (~work) & available & ~changes
    if protected is not None:
        outside = outside & ~protected
    ring = (ndi.distance_transform_edt(~work) <= 5) & outside
    if not ring.any():
        return plate
    delta = source.astype(np.float32) - plate.astype(np.float32)
    delta_s = _blur(delta, 1.0)
    r_f = ring.astype(np.float32)
    n5 = cv2.boxFilter(r_f, -1, (5, 5))
    mean5 = cv2.boxFilter(delta_s * r_f[..., None], -1, (5, 5)) / np.maximum(n5, 1e-4)[..., None]
    # Pure tone offsets vary smoothly along the seam; edges of staying objects, shadows, and AA halos do not.
    flat = ring & (n5 > 0.15) & (np.abs(delta_s - mean5).max(axis=2) <= 4.0) & (np.abs(delta_s).max(axis=2) <= 22.0)
    if not flat.any() or float(np.abs(delta_s[flat]).max()) < 0.5:
        return plate
    f_f = flat.astype(np.float32)
    anchor_val = cv2.boxFilter(delta * f_f[..., None], -1, (5, 5)) / np.maximum(cv2.boxFilter(f_f, -1, (5, 5)), 1e-4)[..., None]

    out = plate.copy()
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(work.astype(np.uint8), connectivity=4)
    for cid in range(1, n_cc):
        x, y, cw, ch, _ = stats[cid]
        pad = 8
        wy0, wy1 = max(0, y - pad), min(h, y + ch + pad)
        wx0, wx1 = max(0, x - pad), min(w, x + cw + pad)
        win = np.s_[wy0:wy1, wx0:wx1]
        m_w = labels[win] == cid
        edge_w = m_w & ndi.binary_dilation(~m_w)
        b_w = flat[win] & ndi.binary_dilation(m_w, iterations=2) & ~m_w
        if int(b_w.sum()) < max(8, round(0.05 * int(edge_w.sum()))):
            continue
        step = max(1, int(np.ceil(np.sqrt(max(1, int(m_w.sum())) / 55_000))))
        if step > 1:
            sh, sw = (wy1 - wy0 + step - 1) // step, (wx1 - wx0 + step - 1) // step
            ph, pw = sh * step, sw * step
            pm = np.zeros((ph, pw), bool)
            pm[:m_w.shape[0], :m_w.shape[1]] = m_w
            pb = np.zeros((ph, pw), np.float32)
            pb[:b_w.shape[0], :b_w.shape[1]] = b_w
            pv = np.zeros((ph, pw, 3), np.float32)
            pv[:b_w.shape[0], :b_w.shape[1]] = anchor_val[win] * b_w[..., None]
            den = pb.reshape(sh, step, sw, step).sum(axis=(1, 3))
            b_s = den > 0
            b_val = pv.reshape(sh, step, sw, step, 3).sum(axis=(1, 3)) / np.maximum(den, 1e-6)[..., None]
            m_s = pm.reshape(sh, step, sw, step).any(axis=(1, 3)) & ~b_s
        else:
            b_s = b_w
            b_val = anchor_val[win]
            m_s = m_w & ~b_s
        if not m_s.any() or not b_s.any():
            continue
        dom = m_s | b_s
        ys, xs = np.nonzero(m_s)
        idx = np.full(m_s.shape, -1, np.int32)
        idx[m_s] = np.arange(len(ys))
        diag = np.full(len(ys), 1e-5, np.float64)
        rhs = np.zeros((len(ys), 3), np.float64)
        rr, cc = [], []
        sh, sw = m_s.shape
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < sh) & (xx >= 0) & (xx < sw)
            ok[ok] &= dom[yy[ok], xx[ok]]
            diag += ok
            k = np.flatnonzero(ok)
            to = idx[yy[k], xx[k]]
            rr.append(k[to >= 0])
            cc.append(to[to >= 0])
            bnd = to < 0
            if bnd.any():
                rhs[k[bnd]] += b_val[yy[k[bnd]], xx[k[bnd]]]
        rr = np.concatenate(rr)
        cc = np.concatenate(cc)
        ev = np.arange(len(ys))
        mat = sparse.csc_matrix(
            (np.concatenate([diag, -np.ones(len(rr))]), (np.concatenate([ev, rr]), np.concatenate([ev, cc]))),
            shape=(len(ys), len(ys)),
        )
        sol = splu(mat).solve(rhs)
        field_s = np.where(b_s[..., None], b_val, 0.0).astype(np.float32)
        field_s[m_s] = sol
        if step > 1:
            if (~dom).any():
                near = ndi.distance_transform_edt(~dom, return_distances=False, return_indices=True)
                field_s[~dom] = field_s[tuple(near[:, ~dom])]
            field = cv2.resize(field_s, (sw * step, sh * step), interpolation=cv2.INTER_LINEAR)[:wy1 - wy0, :wx1 - wx0]
        else:
            field = field_s
        out[win][m_w] = np.clip(np.rint(plate[win][m_w].astype(np.float32) + field[m_w]), 0, 255).astype(np.uint8)
    return out


def _connected_weight(source, zone, changes, available, pixel_art, *, feather=None):
    width = max(2, round(.003 * max(zone.shape))) if feather is None else feather
    if pixel_art:
        import pixel_layers

        if style := pixel_layers.measured(source, pixel_art):
            zone = pixel_layers.Cells(style, zone.shape).whole(zone)
        return (zone & available).astype(np.float32)
    other = changes & ~zone
    distance = ndi.distance_transform_edt(~zone)
    weight = np.clip(1 - distance / (width + 1), 0, 1).astype(np.float32)
    weight[other | ~available] = 0
    return weight


def _connected_plate(source, picture, zone, changes, available, pixel_art):
    """Keep the removal and its connected differences. Cross over only near agreement."""
    # Close tiny registration gaps before growing the strong changes. Ease
    # into the source immediately outside their support, where both agree.
    weight = _connected_weight(source, zone, changes, available, pixel_art)
    out = np.rint(source * (1 - weight[..., None]) + picture * weight[..., None]).astype(np.uint8)
    return out, 1 - weight


def _lost_outline(source, draft, visible, available):
    """The drawing has lost part of the shape, even if some of its paint is still there."""
    region = visible & available
    if region.sum() < 24:
        return False
    y, x = np.nonzero(region)
    h, w = region.shape
    win = np.s_[max(0, y.min()-4):min(h, y.max()+5), max(0, x.min()-4):min(w, x.max()+5)]
    region = region[win]
    old, new = _lab(source[win]), _lab(draft[win])
    changed = (np.linalg.norm(old - new, axis=2) > 14) & region
    if changed.sum() < max(24, .13 * region.sum()):
        return False
    ring = ndi.binary_dilation(region, iterations=2) & ~ndi.binary_erosion(region, iterations=2, border_value=1)
    lost = ndi.binary_dilation(changed, iterations=3)

    def edge(lab):
        lab = _blur(lab, .75)
        dx, dy = [cv2.Sobel(lab, cv2.CV_32F, i, 1-i, scale=.125) for i in (0, 1)]
        return np.sqrt((dx**2 + dy**2).sum(axis=2))

    before, after = edge(old), ndi.maximum_filter(edge(new), size=5)
    rim = ring & (before > 4)
    return bool(rim.any() and np.count_nonzero(rim & lost & (after < .48 * before)) >= max(8, .16 * rim.sum()))


def _on_lift(mask, target):
    """A whole object lies inside the mark or has its bottom supported by it."""
    if (mask & target).sum() * 2 >= mask.sum():
        return True
    feet = mask & ~ndi.shift(mask, (-1, 0), order=0, prefilter=False)
    lower = np.nonzero(mask)[0]
    feet[:int(np.quantile(lower, .67))] = False
    support = ndi.maximum_filter1d(target, size=max(5, round(.01 * max(mask.shape))) | 1, axis=0)
    y, x = np.nonzero(feet)
    below = y < mask.shape[0] - 2
    return bool(below.any() and 2 * support[y[below]+2, x[below]].sum() >= len(y))


def _people_lost(source, draft, target, available, neighbours, source_boxes, cut):
    """Use the face and hand observations to ask for an actual source cutout."""
    if cut is None:
        return
    h, w = target.shape
    known = np.logical_or.reduce([m for _, m in neighbours]) if neighbours else np.zeros_like(target)
    people = np.zeros_like(target)
    anchors = sorted(source_boxes, key=lambda part: part[0] != "face")
    if not any(kind == "face" for kind, _ in anchors):
        from fastdiag_body import poses

        # Pose evidence also covers a figure turning away from the camera.
        if np.count_nonzero(np.any(source != draft, axis=2) & ~target & ~known & available) > .025 * target.size:
            for xy, confidence in poses(SimpleNamespace(get=lambda name: source if name == "work" else (None, None))) or ():
                joints = xy[confidence >= .6] * (w, h)
                if len(joints) >= 8:
                    lo, hi = joints.min(axis=0), joints.max(axis=0)
                    pad = max(8, .14 * (hi[1]-lo[1]))
                    x, y = np.maximum(0, np.floor(lo-pad)).astype(int)
                    u, v = np.minimum((w, h), np.ceil(hi+pad)).astype(int)
                    anchors.insert(0, ("body", (x, y, u, v)))
    for kind, (x0, y0, x1, y1) in anchors:
        anchor = np.s_[y0:y1, x0:x1]
        if (target[anchor] | known[anchor] | people[anchor]).mean() > .30 or available[anchor].mean() < .18:
            continue
        hh = y1-y0
        pad = round(1.35 * hh) if kind == "face" else round(.30 * hh) if kind == "hand" else 0
        x, y = max(0, x0-pad), max(0, y0-round(.58*hh) if kind == "face" else y0-pad)
        u, v = min(w, x1+pad), min(h, y1+round(6.0*hh) if kind == "face" else y1+pad)
        win = np.s_[y:v, x:u]
        score, _, _ = _match_part(source, draft, (x0, y0, x1, y1), 3)
        difference = np.linalg.norm(_lab(source[anchor]) - _lab(draft[anchor]), axis=2)
        anchor_lost = kind != "body" and score < .58 and (difference > 15).mean() >= .20
        pocket = np.abs(source[win].astype(np.int16) - draft[win]).max(axis=2) > 22
        if not anchor_lost and (kind == "hand" or pocket.mean() < .16):
            continue
        mattes = cut([source[win]])
        if not mattes or mattes[0] is None or mattes[0].shape != target[win].shape:
            continue
        labels, count = ndi.label(mattes[0] >= .22, np.ones((3, 3), bool))
        ids = np.bincount(labels[y0-y:y1-y, x0-x:x1-x].ravel(), minlength=count+1)
        ids[0] = 0
        if not ids.max():
            continue
        visible = np.zeros_like(target)
        visible[win] = labels == ids.argmax()
        if not anchor_lost and not _lost_outline(source, draft, visible & ~target, available):
            continue
        people |= visible
        yield ("person" if kind in ("body", "face") else kind), visible


def _unoutlined_gap(source, visible, target):
    """A near-black opening runs through the proposed outline into the lift's surround."""
    from layer_leftovers import _hull_mask

    black = np.max(source, axis=2) <= 17
    if np.count_nonzero(visible & black) < .9 * visible.sum():
        return False
    rim = ndi.binary_dilation(visible, iterations=4) & ~visible
    return (np.count_nonzero(rim & black) > .6 * rim.sum()
            and np.any(rim & target)
            and np.count_nonzero(_hull_mask(target) & visible) >= .45 * visible.sum())


def _connected_losses(source, matched, target, available, neighbours, cut, pixel_art, goes=None, source_boxes=(),
                      revealed=None, keep_names=()):
    """Classify missing shapes before deciding which of them leave."""
    from layer_fill_shared import also_gone, check_old_thing_gone
    from layer_leftovers import cut_losses

    kept = np.zeros(target.shape, bool)
    places, outlines = [], []

    def record(name, visible, must_stay=False, review=None, prefer_draft=False):
        leaves = (goes is not None and np.any(visible & goes)) or (not must_stay and (prefer_draft or _on_lift(visible, target)))
        if not leaves:
            kept[visible] = True
        y, x = np.nonzero(visible)
        place = {"kind": "missing", "name": name, "box": [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)],
                 "kept": not leaves, "joined_loss": True, "number": len(places)+1}
        if review:
            place["reason"] = review
        places.append(place)
        outlines.append((name, visible, leaves))
        return leaves

    for name, mask in neighbours:
        visible = mask & ~target
        if not _lost_outline(source, matched, visible, available):
            continue
        anchored = any(visible[y:v, x:u].mean() > .3 for _, (x, y, u, v) in source_boxes)
        must_keep = name in keep_names or anchored
        if revealed is not None and _unoutlined_gap(source, visible, target):
            review = "only dark paint could be seen here. Decide whether it is part of the opening or a thing that stays"
            if record(name, visible, must_stay=must_keep, review=review, prefer_draft=True):
                revealed |= visible & available
            continue
        unsupported = (revealed is not None and not must_keep and _on_lift(visible, target)
                       and check_old_thing_gone(source, matched, visible & available).get("gone"))
        if unsupported:
            revealed |= visible & available
            record(name, visible, review="the drawing lost this whole thing and its support. Only the part visible in the source could be pasted back. Decide from the numbered picture")
        else:
            record(name, visible, must_stay=True)
    for name, mask in _people_lost(source, matched, target, available, neighbours, source_boxes, cut):
        record(name, mask, must_stay=True)
    named = np.logical_or.reduce([m for _, m in neighbours], axis=0) if neighbours else np.zeros_like(target)
    blocked = named | kept
    proposals = []
    for part in also_gone(source, matched, target, excluded=blocked | ~available, masks=True):
        if part.get("dark") or part.get("lit"):
            continue
        x0, y0, x1, y1 = part["box"]
        proposal = np.zeros_like(target)
        proposal[y0:y1, x0:x1] = part["mask"]
        proposals.append(proposal)
    if proposals and cut is None:
        # A caller can run without a cutout model. Keep coherent omitted
        # source paint in that case unless the whole region stands on the lift.
        for proposal in proposals:
            if pixel_art:
                import pixel_layers

                if style := pixel_layers.measured(source, pixel_art):
                    proposal = pixel_layers.Cells(style, target.shape).whole(proposal)
            if proposal.any():
                record("a source thing", proposal)
    elif proposals:
        import pixel_layers

        style = pixel_layers.measured(source, pixel_art) if pixel_art else None
        for outline in cut_losses(source, matched, proposals, available, blocked, cut, style):
            evidence = check_old_thing_gone(source, matched, outline & available)
            record("a source thing", outline, must_stay=evidence.get("gone") is False)
    return kept, places, outlines


def compose(source, candidate, target, removal, neighbours, source_boxes, *, pixel_art=False, protected=None,
            connected=False, cut=None, gone_answer=None, accounted=None, keep_names=()):
    from layer_fill_shared import check_old_thing_gone

    raw, available = _load_plate(source, candidate, pixel_art)
    dist = ndi.distance_transform_edt(~removal)
    fit = available & (dist > max(13, round(.03 * max(target.shape))))
    fit &= seam_cut.tone_pairs(source, raw, fit)
    matched, tone = _tone(source, raw, fit)
    matched[~available] = source[~available]
    zone, changes = _envelope(source, matched, removal, available)
    joined_losses, whole_losses = [], []
    source_only = protected
    revealed = None
    if connected:
        source_only = np.zeros_like(target) if protected is None else protected.copy()
        examined = available & ~source_only
        if accounted is not None:
            examined &= ~accounted
        revealed = np.zeros_like(target)
        held, joined_losses, whole_losses = _connected_losses(source, matched, target, examined, neighbours,
                                                              cut, pixel_art, gone_answer, source_boxes, revealed, keep_names)
        source_only |= held
        if source_only.any() or revealed.any():
            zone, changes = _envelope(source, matched, (removal | revealed) & ~source_only, available & ~source_only)
    part_zone = removal | (zone & (dist <= max(10, .022 * max(target.shape))))
    local, questions, restored = _keep_parts(source, matched, target, part_zone, available, source_boxes)
    held = np.zeros(target.shape, bool)
    for row in questions:
        x0, y0, x1, y1 = row["box"]
        held[y0:y1, x0:x1] = True
    if connected:
        if not pixel_art:
            # Tone-match once on the initial zone to expose thin removed-thing rims right
            # outside `zone` that fit neither the toned draft nor the kept outer ground.
            probe = _seam_tone(source, local, zone, available, changes, source_only)
            thin = seam_cut.thin_seam_rim(source, probe, zone, available, protect=source_only, pixel_art=False)
            if thin.any():
                zone = zone | thin
                changes = changes | thin
        weight = _connected_weight(source, zone, changes, available, pixel_art)
        if not pixel_art:
            base_out = np.rint(source * (1 - weight[..., None]) + local * weight[..., None]).astype(np.uint8)
            exact_kept = ~target & ~removal & ~zone & (base_out == source).all(axis=2)
            local = _seam_tone(source, local, zone, available, changes, source_only)
            if exact_kept.any():
                weight = np.where(exact_kept, 0.0, weight)
        output = np.rint(source * (1 - weight[..., None]) + local * weight[..., None]).astype(np.uint8)
        fade = 1 - weight
    else:
        output, fade = _far_fade(source, local, zone.copy(), changes, available, held)
    if source_only is not None:
        output[source_only] = source[source_only]
        fade[source_only] = 1
    reported = available & ~accounted if accounted is not None else available
    if revealed is not None:
        reported = reported & ~revealed
    missing = _missing_places(source, matched, output, removal, target, neighbours, reported)
    if connected:
        missing = [p for p in missing if not any(
            max(p["box"][0], q["box"][0]) < min(p["box"][2], q["box"][2]) and
            max(p["box"][1], q["box"][1]) < min(p["box"][3], q["box"][3])
            for q in joined_losses)]
    places = [*questions, *joined_losses, *missing]
    old = check_old_thing_gone(source, matched, target, op="remove")
    old["draft_changed_share"] = round(float(
        (np.linalg.norm(source[target].astype(np.float32) - matched[target], axis=1) > 25).mean()), 3)
    if connected and old.get("largest_blob_share", 0) >= .025 and (box := old.get("largest_blob_box")):
        places.append({"kind": "target_remnant", "box": box, "reason": "part of the marked thing still stands in this drawing"})
        old["gone"] = False
    mask = np.rint((1 - fade) * 255).astype(np.uint8)
    if connected:
        mask[~np.any(output != source, axis=2)] = 0
    mask[(mask == 0) & np.any(output != source, axis=2)] = 1
    return output, mask, {
        **({"whole_losses": whole_losses} if connected else {}),
        "tone": tone, "restored_parts": restored, "places": places, "raw_target": old,
    }
