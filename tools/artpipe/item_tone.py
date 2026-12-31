"""Match each material to measured sheet colours and compare edge landmarks."""
import cv2 as cv
import numpy as np


def ink(image):
    grey = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
    scale = max(1, round(max(image.shape[:2])*.008))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*scale+1,)*2)
    mask = cv.erode(image[:, :, 3], kernel) > 200
    dark = (cv.morphologyEx(grey, cv.MORPH_BLACKHAT, kernel) > 28) & mask
    distance = cv.distanceTransform(dark.astype('uint8'), cv.DIST_L2, 5)
    if dark.sum() < 16:
        return 0., dark
    return float(2*np.percentile(distance[dark], 75)/max(image.shape[:2])), dark


def match(image, sample):
    """Soft separation of coloured cloth and neutral trim. Retain shadow hues."""
    result = image.copy()
    src = sample[sample[:, :, 3] > 200, :3]
    visible = image[:, :, 3] > 0
    rgb = image[visible, :3]
    if len(src) < 16 or not len(rgb):
        return result

    def saturation(a):
        return np.ptp(a, axis=1) / np.maximum(a.max(1), 40)

    def remap(a, b):
        output = np.empty_like(rgb, dtype=float)
        for c in range(3):
            levels = [3, 15, 50, 85, 97]
            x, y = [np.percentile(v[:, c], levels) for v in (a, b)]
            if np.ptp(y) < 4 or np.ptp(x) < 4:
                output[:, c] = rgb[:, c] + (y[2]-x[2])
            else:
                xp, idx = np.unique(x, return_index=True)
                output[:, c] = np.interp(rgb[:, c], xp, y[idx])
        return output

    a, b = saturation(rgb), saturation(src)
    if all(.06 < (s < .18).mean() < .94 for s in (a, b)):
        factor = np.clip((a[:, None]-.11)/.14, 0, 1)
        mapped = (1-factor)*remap(rgb[a < .18], src[b < .18])
        mapped += factor*remap(rgb[a >= .18], src[b >= .18])
    else:
        mapped = remap(rgb, src)
    result[visible, :3] = np.clip(mapped, 0, 255)
    target, _ = ink(sample)
    width, lines = ink(result)
    if target and width > 1.25*target:
        radius = min(6, max(1, round((width-target)*max(image.shape[:2])/2)))
        lighter = cv.dilate(result[:, :, :3], cv.getStructuringElement(
            cv.MORPH_ELLIPSE, (2*radius+1,)*2))
        result[lines, :3] = .25*result[lines, :3]+.75*lighter[lines]
    return result


def _cloths(rgba, k=10):
    """[(Lab colour, share)] of the materials of a garment: its palette, with light and shade of one hue taken together."""
    import recolour

    lab = lambda rgb: cv.cvtColor(np.float32(rgb).reshape(-1, 1, 3)/255, cv.COLOR_RGB2LAB)[:, 0]
    rgb = rgba[rgba[..., 3] == 255][:, :3]
    if len(rgb) < 16:
        return []
    seen, tones = lab(rgb), lab(recolour.fit_palette(rgb, k, accents=True))
    near = np.linalg.norm((seen[:, None]-tones[None])*(.5, 1, 1), axis=2).argmin(1)
    groups = []
    for i in sorted(range(len(tones)), key=lambda i: -(near == i).sum()):
        own = near == i
        if own.sum() < .01*len(rgb) or tones[i][0] < 14:                 # a black line is nobody's cloth
            continue
        mid = np.median(seen[own], 0)
        # Shade keeps the hue and loses colour in step with its light: compare both as if equally light.
        like = [g for g in groups if np.hypot(*(mid[1:]*g[0][0]/max(mid[0], 1)-g[0][1:])) < 9 and .45 < mid[0]/g[0][0] < 1.5]
        if like:
            like[0][1] |= own
        else:
            groups.append([mid, own])
    return [(np.median(seen[own], 0), own.mean()) for _, own in groups]


def colours(rgba):
    """(n, 3) RGB of the materials of a garment, a black line is none"""
    found = np.float32([mid for mid, _ in _cloths(rgba)]).reshape(-1, 1, 3)
    return cv.cvtColor(found, cv.COLOR_LAB2RGB)[:, 0]*255 if len(found) else found[:, 0]


def hold(rgba, sample):
    """RGBA garment with the colour of each material as `sample`, the same garment in its first view, has it. Its own light,
    shade and lines stay. A material that the first view does not show stays as it is."""
    want, have = _cloths(sample), _cloths(rgba)
    if not want or not have:
        return rgba.copy()
    lab = cv.cvtColor(np.float32(rgba[..., :3])/255, cv.COLOR_RGB2LAB)
    moved, weight = np.zeros((*lab.shape[:2], 2), np.float32), np.full(lab.shape[:2], 1e-3, np.float32)
    for mid, part in have:
        away = [np.linalg.norm((mid-other)*(.5, 1, 1)) for other, _ in want]
        main = int(np.argmax([share for _, share in want]))
        same = part > .6 and want[main][1] > .6 and away[main] < 40      # a garment of one cloth can only be that cloth, however near its shade in the first view is
        like = main if same else int(np.argmin(away))
        step = want[like][0][1:]*1.-mid[1:] if same or away[like] < 22 else np.zeros(2)
        share = lab[..., 0]/mid[0]                                       # a shaded place has less colour to move
        near = np.exp(-(np.hypot(*np.moveaxis(lab[..., 1:]-mid[1:]*np.clip(share, 0, 1.3)[..., None], 2, 0))/8)**2)
        moved += (near*np.clip(share, 0, 1.3))[..., None]*step
        weight += near
    lab[..., 1:] += moved/weight[..., None]
    out = rgba.copy()
    out[..., :3] = np.where((rgba[..., 3] > 0)[..., None], np.rint(cv.cvtColor(lab, cv.COLOR_LAB2RGB).clip(0, 1)*255), rgba[..., :3])
    return out


def features(image, right):
    """Strong transverse seams approaching a silhouette, in hundredths of height."""
    data = cv.resize(image, (192, 200), interpolation=cv.INTER_AREA)
    light = cv.cvtColor(data[:, :, :3], cv.COLOR_BGR2GRAY)
    valid = data[:, :, 3] >= 192
    if right:
        valid, light = valid[:, ::-1], light[:, ::-1]
    start = valid.argmax(1)
    x = np.minimum(start[:, None]+np.arange(4, 24), 191)
    band = np.take_along_axis(light, x, axis=1).astype(float)
    good = np.take_along_axis(valid, x, axis=1).all(1)
    gradient = np.median(abs(band[4:]-band[:-4]), axis=1)
    peak = cv.dilate(gradient[:, None], np.ones((9, 1), np.uint8)).ravel()
    mask = (gradient >= peak) & (gradient > 36) & good[4:] & good[:-4]
    mask[:8] = mask[-8:] = False
    return ((np.flatnonzero(mask)+2)//2).tolist()


def compare(images, sources):
    """Flag new seam ends unaccounted for by either neighbour or the sheet."""
    order = ("000", "090", "180", "270")
    faults, positions = [], {}
    front = features(images["000"], True)+features(images["000"], False)
    for a, b in zip(order, order[1:]+order[:1]):
        first, second = features(images[a], True), features(images[b], False)
        positions[a+"-"+b] = [first, second]
        for k, right, own, other in ((a, True, first, second), (b, False, second, first)):
            expected = other + features(sources[k], right) + (front if k != "000" else [])
            missing = [x for x in own if not any(abs(x-y) <= 3 for y in expected)]
            if missing:
                faults.append(f"View {k} has an unmatched edge feature at {missing[0]}% of height.")
    return positions, faults


def anchor(image, sample, limb):
    """Restore visible pigment, fading to the edit wherever peel left a gap."""
    h, w = image.shape[:2]
    valid = sample[:, :, 3] >= 230
    if not valid.any() or sample[valid, :3].std(0).max() < 3:
        return image
    source = cv.resize(sample, (w, h), interpolation=cv.INTER_CUBIC)
    mask = (source[:, :, 3] > 240) & (image[:, :, 3] > 240)
    # A filled occlusion is one exact colour, often the median of the
    # exposed patch. Do not bring the broad flat fill back into the drawing.
    light = cv.cvtColor(source[:, :, :3], cv.COLOR_BGR2GRAY)
    size = max(5, int(h*.014) | 1)
    spread = cv.morphologyEx(light, cv.MORPH_GRADIENT, np.ones((size, size), np.uint8))
    high = mask & (spread > 2)
    confidence = cv.distanceTransform(np.pad(high.astype('uint8'), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    weight = np.clip(confidence/max(3, h*.012), 0, 1)
    if limb:
        # Upright cuffs and toes move relative to the sheet. Keep the
        # straight construction and only correct broad colour here.
        source = cv.GaussianBlur(source, (0, 0), h*.012)
        weight *= .38
    else:
        weight *= .9
    result = image.copy()
    result[:, :, :3] = np.clip(image[:, :, :3]*(1-weight[:, :, None]) +
                               source[:, :, :3]*weight[:, :, None], 0, 255)
    return result


def matte_uppers(images, references):
    """Share the measured upper colour, preserving dark soles and eyelet detail."""
    def upper(a):
        rgb = a[:, :, :3]
        mask = a[:, :, 3] > 200
        x, y, w, h = cv.boundingRect(mask.astype("uint8"))
        mask[y+round(.79*h):] = False
        mask &= rgb.min(2) < 240
        return mask

    samples = []
    for k, ref in references.items():
        visible = ref[upper(ref), :3]
        if len(visible) >= 16:
            samples.extend([np.percentile(visible, [50, 90], axis=0)]*(2 if k == "000" else 1))
    if not samples:
        return
    target, high = np.mean(samples, axis=0)
    for image in images.values():
        mask = upper(image)
        rgba = image[:, :, :3].astype(np.float32)
        if not mask.any():
            continue
        median = np.median(rgba[mask], axis=0)
        # Compress specular peaks above lit leather. Below this shoulder
        # leave the actual laces, dark tread and edge lines intact.
        # Broad patches of reflected light sit well above the surrounding
        # upper. Estimate their level without the dark sole or backdrop.
        radius = max(2, round(len(image)*.045))
        light = rgba.mean(2).astype("float32")
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1,)*2)
        # Evaluate the broad light field at quarter scale. Dark seams
        # and small highlights do not dictate the level of the surface.
        size = (max(2, light.shape[1]//4), max(2, len(light)//4))
        reduced = cv.resize(light, size, interpolation=cv.INTER_AREA)
        reduced[cv.resize(image[:, :, 3], size) < 128] = np.median(median)
        reduced = cv.medianBlur(reduced, 5)
        base = cv.morphologyEx(reduced, cv.MORPH_OPEN, kernel)
        peak = cv.resize(reduced-base, light.shape[::-1], interpolation=cv.INTER_LINEAR)
        weight = np.clip((light-median.mean()*.58)/max(4., .45*median.mean()), 0, 1)
        shine = np.maximum(peak-3, 0)*weight
        tint = median-median.mean()
        rgba -= (.65*shine)[:, :, None]
        rgba += (tint-(rgba-rgba.mean(2, keepdims=True)))*np.clip(shine/35, 0, .8)[:, :, None]
        median = np.median(rgba[mask], axis=0)
        delta = rgba-median
        shoulder = max(5., np.mean(high-target)*.65)
        light = delta.mean(2)
        gain = np.maximum(light-shoulder, 0)
        glow = gain - .4*shoulder*np.tanh(gain/(.4*shoulder))
        rgba -= glow[:, :, None]
        weight = np.clip(rgba.mean(2)/max(1., median.mean()*.85), 0, 1)
        if np.ptp(target) > 15:
            weight *= np.clip(np.ptp(rgba, axis=2)/max(1., .55*np.ptp(median)), 0, 1)
        rgba += (target-median)*weight[:, :, None]
        image[:, :, :3] = np.clip(np.rint(rgba), 0, 255).astype("uint8")
