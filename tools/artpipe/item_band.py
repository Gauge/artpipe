"""Measure a band and isolate its hardware from a full sheet reference."""
import cv2 as cv
import numpy as np


def strip(image):
    """Choose a continuous run of the strap interior away from the fastening."""
    visible = image[:, :, 3] > 127
    x, y, w, h = cv.boundingRect(visible.astype('uint8'))
    widths = visible[:, x:x+w].sum(0)
    width = np.median(widths[widths > 0])
    tiles = []
    for i in range(x, x+w):
        ys = np.flatnonzero(visible[:, i])
        if len(ys) < 3:
            continue
        run = max(np.split(ys, np.flatnonzero(np.diff(ys) > 1)+1), key=len)
        if not .55*width <= len(run) <= 1.45*width:
            continue
        margin = max(1, int(.24*len(run)))
        if len(run) <= 2*margin:
            continue
        tiles.append((i, cv.resize(image[run[margin:-margin], i, :3][:, None], (1, 32))))
    if not tiles:
        raise ValueError("000 cannot measure a continuous strap")
    xs, samples = zip(*tiles)
    values = np.hstack(samples).astype(float)
    pos = (np.array(xs)-x)/w
    away = (abs(pos-.5) > .19) & (abs(pos-.5) < .4)
    if not away.any():
        away[:] = True
    middle = np.median(values[:, away], axis=(0, 1))
    error = np.linalg.norm(values-middle, axis=2)
    # Exclude ink, holes, belt loops and the background on either side.
    valid = away & (np.percentile(error, 90, axis=0) < 34)
    if not valid.any():
        raise ValueError("000 has no plain leather sample clear of the fitting")
    indices = np.flatnonzero(valid)
    group = max(np.split(indices, np.where(np.diff(np.array(xs)[indices]) > 1)[0]+1), key=len)
    tile = values[:, group]
    tile[error[:, group] > 32] = middle
    tile = np.clip(tile + middle - np.median(tile, axis=(0, 1)), 0, 255)
    tile = tile.astype("uint8")
    return cv.resize(tile, (2048, 128)), width


def reference(front, sheet, width):
    """Measure separate top highlights across the buckle, ignoring the end loops."""
    visible = front[:, :, 3] > 127
    x, y, w, h = cv.boundingRect(visible.astype('uint8'))
    cx = x+w//2
    cy = int(np.median(np.nonzero(visible)[0]))
    yy, xx = np.indices(visible.shape)
    area = visible & (abs(xx-cx) < min(width*1.22, w*.21)) & (abs(yy-cy) < width*.85)
    if sheet is None:
        sheet = front[:, :, :3]
    light = sheet.mean(2)
    if not area.any():
        raise ValueError("000 no visible buckle in the middle of the band")
    bright = area & (light >= max(110, np.percentile(light[area], 65)))
    # A brass rim is yellow even in the half tones. Exclude red-brown leather.
    blue, green, red = sheet.astype(float).transpose(2, 0, 1)
    yellow = (green-blue > 16) & (red-green < (green-blue)*.9)
    brass = bright.any() and yellow[bright].mean() > .22
    if brass:
        bright &= yellow
    else:
        bright &= np.ptp(sheet, axis=2) < 36
    _, marks, stats, _ = cv.connectedComponentsWithStats(bright.astype('uint8'))
    # A reflection on the leather flap often sits right next to a ring.
    # It keeps a warm cast and lacks the sharp neutral metal highlight.
    if not brass and bright.any():
        strongest = np.percentile(light[bright], 95)
        for i, rect in enumerate(stats[1:], 1):
            if rect[2] < .42*width:
                continue
            region = marks == i
            if (np.percentile(light[region], 95) < .8*strongest and
                    np.ptp(np.median(sheet[region], axis=0)) > 7):
                bright[region] = False
        _, _, stats, _ = cv.connectedComponentsWithStats(bright.astype('uint8'))
    peaks = [a for a in stats[1:] if a[2] >= .42*width and a[1] < cy and a[4] > .04*width**2]
    centers = []
    for a in sorted(peaks, key=lambda a: -a[4]):
        loc = a[0]+a[2]/2
        if all(abs(loc-other) > .56*width for other in centers):
            centers.append(loc)
    expected = len(centers)
    if centers:
        cx = int(np.mean(centers))
    r = max(3, round(width*(1.23 if expected > 1 else .88)))
    v = max(3, round(width*.96))
    patch = sheet[max(0,cy-v):cy+v, max(0,cx-r):cx+r]
    patch = cv.cvtColor(patch, cv.COLOR_BGR2BGRA)
    return patch, sheet[bright], expected, bool(brass)


def holes(image):
    mask = (image[:, :, 3] > 127).astype('uint8')
    labels, _, stats, _ = cv.connectedComponentsWithStats(1-np.pad(mask, 1))
    return sum(1 for i in range(2, labels) if stats[i, 4] > .035*mask.size)


def finish(image, samples, brass):
    """Keep the rim, excluding leather inside it. Restore measured metal tint."""
    result = image.copy()
    b, g, r = result[:, :, :3].astype(float).transpose(2, 0, 1)
    intensity = (b+g+r)/3
    metal = (np.ptp(result[:, :, :3], axis=2) < np.maximum(18, .21*intensity))
    if brass:
        metal |= (g-b > 10) & (r-g < .92*(g-b))
    # White highlights and dark engraved lines are part of the metal.
    # Clear only sizeable continuous openings in an achromatic drawing.
    solid = image[:, :, 3] >= 128
    if solid.any() and metal[solid].mean() > .97:
        _, zones, sizes, _ = cv.connectedComponentsWithStats((solid & (intensity >= 246)).astype("uint8"))
        openings = (sizes[:, 4] > .035*solid.size) & (sizes[:, 4] > .35*sizes[:, 2]*sizes[:, 3])
        keep = solid & ~((zones > 0) & openings[zones])
        result[:, :, 3] = keep*255
        if len(samples) and keep.any():
            target = np.median(samples, axis=0)
            value = intensity[keep]
            normalized = target+(value-np.median(value))[:, None]*.55
            result[keep, :3] = np.clip(normalized, 0, 255)
        return result
    keep = metal & (intensity > 28) & (image[:, :, 3] > 127) & (intensity < 246)
    radius = max(1, int(min(b.shape)*.006))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (radius*2+1,)*2)
    mask = cv.morphologyEx(keep.astype('uint8'), cv.MORPH_OPEN, disk)
    _, marks, stats, _ = cv.connectedComponentsWithStats(mask)
    keep = (marks > 0) & (stats[marks, 4] >= max(4, .035*mask.sum()))
    result[:, :, 3] = keep*255
    if keep.any() and len(samples):
        target = np.median(samples, axis=0)
        tone = intensity[keep]/max(1, np.percentile(intensity[keep], 75))
        result[keep, :3] = np.clip(tone[:, None]*target, 0, 255)
    return result


def leather_strip(folder, row):
    """Unroll clear runs from the four views. Leave clasps to the fittings."""
    import item_profile
    import item_review
    key = row["id"]
    if "leather" not in (row.get("material") or "").lower():
        return None
    blocked = (set(row.get("_near",())) | set(row.get("_attached",()))
               | {"hand","hair","forearm","skin"}) - {key,*(row.get("over") or ())}
    runs, targets = [], []
    for k in item_profile.ANGLES:
        image = item_profile.sheet(folder, k)
        directory = item_profile.labels(folder, k)
        mask = item_profile.mask_at(directory/f"{key}.png")
        if image is None or mask is None or not mask.any():
            continue
        if row.get("_horizontal_band") or row.get("lies") in ("round","hangs"):
            # Joint belt labels may cover both a horizontal band and
            # the lower hanging one. Divide the duplicate evidence once.
            for name in item_profile.bands_at(folder,row,k):
                other = item_profile.mask_at(name)
                if name.stem != key and other is not None and (mask & other).sum() > .8*mask.sum():
                    upper = item_review.belt_span(mask)
                    if upper is not None:
                        mask &= ~upper if row.get("lies")=="hangs" else upper
                    break
        for part in sorted(blocked):
            other = item_profile.mask_at(directory/f"{part}.png")
            if other is not None:
                mask &= ~other
        lab = cv.cvtColor(image.astype(np.float32)/255, cv.COLOR_BGR2LAB)
        inside = cv.erode(mask.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
        plain = inside & (lab[:, :, 1] > 6) & (lab[:, :, 2] > 6)
        # A brown fitting must not set the colour of a cool or black strap.
        if plain.sum() < .25*inside.sum():
            plain = inside
        if plain.sum() < 32:
            continue
        colour = np.median(image[plain], axis=0)
        lit = plain & (lab[:, :, 0] >= np.median(lab[:, :, 0][plain]))
        target = np.median(lab[lit], axis=0)
        if row.get("_horizontal_band") or row.get("lies")=="round":
            # The lower edge of a waist band often lies in cast shadow.
            # Use the eroded label for light only, excluding peak glare.
            light = lab[:, :, 0][inside]
            low, high = np.percentile(light, [75, 95])
            bright = light[(light >= low) & (light <= high)]
            if bright.size:
                target[0] = bright.mean()
        targets.extend([target]*(2 if k == "000" else 1))
        for pixels, good in ((image, plain), (image.transpose(1, 0, 2), plain.T)):
            samples = []
            for i in np.flatnonzero(good.any(0)):
                ids = np.flatnonzero(good[:, i])
                segment = max(np.split(ids, np.flatnonzero(np.diff(ids)>1)+1), key=len)
                strip_pixels = pixels[segment, i].astype("float32")
                if len(segment) < 5 or np.ptp(strip_pixels.mean(1)) > 64:
                    continue
                column = cv.resize(strip_pixels[:, None], (1, 32))[:, 0]
                samples.append((i, segment.mean(), len(segment), column))
            if not samples:
                continue
            indices = np.array([s[:3] for s in samples])
            breaks = np.any(np.abs(np.diff(indices, axis=0)) > [1, 3, 4], axis=1)
            for group in np.split(np.arange(len(samples)), np.flatnonzero(breaks)+1):
                thickness = np.median(indices[group, 2])
                if len(group) < max(9, 1.3*thickness):
                    continue
                patch = np.stack([samples[i][3] for i in group], axis=1)
                if np.linalg.norm(np.median(patch, axis=(0, 1))-colour) < 55:
                    runs.append((patch, thickness))
    if not runs or not targets:
        return None
    base = np.mean(targets, axis=0)
    # Join calm samples in their measured direction. Fade ends instead of
    # mirroring them. The lateral profile carries the worn welt and grain.
    height, length = 128, 2048
    grain = np.zeros((height, length), np.float32)
    weight = np.zeros(length, np.float32)
    cursor = 0
    for i in range(length):
        patch, thickness = runs[i % len(runs)]
        width = min(length, round(height*patch.shape[1]/thickness))
        values = patch.mean(2)
        values -= cv.GaussianBlur(values, (0, 0), max(1., thickness*.45))
        sample = cv.resize(values, (width, height), interpolation=cv.INTER_CUBIC)
        fade = np.minimum(1, np.minimum(np.arange(width)+1, width-np.arange(width))/(width*.18))
        idx = np.arange(cursor, cursor+width) % length
        grain[:, idx] += fade*sample
        weight[idx] += fade
        cursor += round(width*.8)
        if cursor >= length:
            break
    grain /= np.maximum(weight, .01)
    # Scuffs crossing the full width are normally cast by another
    # strap. Suppress crosswise strokes while retaining lengthwise grain.
    grain -= np.median(grain, axis=0)
    grain = cv.GaussianBlur(grain, (0, 0), height*.15, sigmaY=.8)
    grain = np.clip(grain, -11, 11)
    grain += .36*np.roll(grain, (height//6, length//3), axis=(0, 1))
    # Fine fibres break up the enlarged pixels. Resample actual residuals
    # along the strip at different scales with a stable seed.
    rng = np.random.default_rng(0)
    detail = np.concatenate([(patch.mean(2)-cv.GaussianBlur(patch.mean(2), (0, 0), 1.5)).ravel()
                             for patch, _ in runs])
    fibres = rng.choice(np.clip(detail, -8, 8), size=grain.shape)
    grain += cv.GaussianBlur(fibres, (0, 0), 2.3, sigmaY=.38)*1.3
    grain += cv.resize(rng.choice(np.clip(detail, -6, 6), size=(height//2, length//10)),
                       (length, height), interpolation=cv.INTER_CUBIC)*.7
    y = np.arange(height)[:, None]
    edge = np.minimum(y, height-1-y)/height
    # The dark rim occupies about two of 24 transverse samples. Keep
    # the narrow light welt continuous inside it, even at figure scale.
    rim = 1-.52*np.clip((.092-edge)/.03, 0, 1)+.20*np.exp(-((edge-.103)/.014)**2)
    tile = np.broadcast_to(base, (height, length, 3)).copy()
    tile[:, :, 0] = np.clip(base[0]*rim + .42*grain, 0, 100)
    bgr = cv.cvtColor(tile, cv.COLOR_LAB2BGR)
    return np.rint(bgr*255).clip(0, 255).astype("uint8")


def write_strip(folder, row, target):
    tile = leather_strip(folder, row)
    if tile is None:
        return False
    frame = cv.copyMakeBorder(cv.cvtColor(tile, cv.COLOR_BGR2BGRA), 4, 4, 4, 4, cv.BORDER_CONSTANT)
    target.mkdir(exist_ok=True, parents=True)
    if not cv.imwrite(str(target/"strip.png"), frame):
        raise OSError(target)
    return True


if __name__ == "__main__":
    import argparse
    import item_profile
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Refresh a strip without replacing existing hardware")
    parser.add_argument("root", type=Path)
    parser.add_argument("layer")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    from owned_paths import component, unused
    unused(args.destination / "strip.png")
    source = args.root/"2-layers"/component(args.layer)
    ok = write_strip(source, item_profile.inventory(source)[args.layer], args.destination)
    print(json.dumps(dict(ok=ok, files=["strip.png"] if ok else [])))
    raise SystemExit(0 if ok else 1)
