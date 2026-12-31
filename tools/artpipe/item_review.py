"""Compare four full-size item drawings before reconstructing a solid.

The source cut-outs must contain just the registered item. Material tests
compare observed appearance (chroma, highlights and contrast), not names.
"""
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import item_profile


def open_panels(mask, bgr, lining=False):
    """Sample outer cloth when a continuous dark lining reaches the hem."""
    x, y, w, h = cv.boundingRect(mask)
    # A lining explicitly visible through the opening can end above a
    # split or ragged hem. Verify the dark centre between both outer
    # panels over the body instead of relying on a continuous lower edge.
    low, high = (0, 1) if lining else (.64, .93)
    ys = slice(y + int(low*h), y + int(high*h))
    rows = mask[ys]
    left = rows.argmax(1)
    width = rows.shape[1] - rows[:, ::-1].argmax(1) - left
    t = (np.arange(rows.shape[1]) - left[:, None]) / width[:, None]
    light = cv.cvtColor(bgr[ys], cv.COLOR_BGR2Lab)[:, :, 0]
    bands = [((t > a) & (t < b) & (rows > 0))
             for a, b in ((.04, .24), (.38, .62), (.76, .96))]
    dark = 0
    sample = range(len(rows)//5, 4*len(rows)//5) if lining else range(len(rows))
    for i in sample:
        if all(b[i].sum() >= 3 for b in bands):
            left_light, mid, right_light = [np.median(light[i, b[i]]) for b in bands]
            dark += mid + 40 < min(left_light, right_light)
    if dark < .80 * len(sample) or not dark:
        return None
    keep = np.zeros_like(mask, bool)
    keep[ys] = bands[0] | bands[2]
    return keep


def measure(path, detail=True, *, front=False, lining=False):
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is not None and image.dtype == np.uint16:
        image = (image // 257).astype(np.uint8)
    if image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError(f"Expected an RGBA cut-out in {path}.")
    mask = (image[:, :, 3] >= 128).astype(np.uint8)
    x, y, w, h = cv.boundingRect(mask)
    if min(w, h) < 2:
        raise ValueError(f"The cut-out in {path} is empty or too thin.")
    # Use the outer span even where the garment has an opening.
    spans = []
    for band in np.array_split(mask[y:y+h, x:x+w], 3):
        rows = band[band.any(axis=1)]
        if not len(rows):
            raise ValueError(f"An entire third is empty in {path}.")
        span = w - rows.argmax(1) - rows[:, ::-1].argmax(1)
        spans.append(float(np.median(span) / h))
    bgr = image[:, :, :3]
    inner = cv.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
    panels = open_panels(mask, bgr, lining) if front else None
    if panels is not None:
        inner &= panels
    lab = cv.cvtColor(bgr[inner if inner.any() else mask.astype(bool)].reshape(-1, 1, 3),
                      cv.COLOR_BGR2Lab)[:, 0]
    light = np.percentile(lab[:, 0], [10, 50, 96])
    data = dict(width=w, height=h, spans=spans, colour=np.median(lab, axis=0).tolist(),
                highlight=float(light[2]-light[1]), contrast=float(light[2]-light[0]))
    if detail:
        # Exclude alpha and its fringe. A sharp cut around a blurred image
        # must not make the fabric itself pass the resolution check.
        grey = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32)
        inside = cv.erode(mask, np.ones((13, 13), np.uint8)).astype(bool)
        if inside.sum() < 256:
            raise ValueError(f"There is too little interior for full-size review in {path}.")
        def energy(sigma):
            diff = np.abs(grey-cv.GaussianBlur(grey, (0, 0), sigma))[inside]
            return float(np.percentile(diff, 98))
        data['detail'] = energy(1) / max(energy(3), .1)
        # Nearest-neighbour enlargement leaves flat runs between jumps.
        step = np.maximum(np.abs(np.diff(grey, axis=0, prepend=grey[:1])),
                          np.abs(np.diff(grey, axis=1, prepend=grey[:, :1])))
        data['flat'] = float(np.mean(step[inside] == 0))
    return data


def mirrored(a, b):
    """Compare painted interiors after horizontal reflection and box alignment."""
    def small(path):
        image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if image.dtype == np.uint16:
            image = (image // 257).astype(np.uint8)
        x, y, w, h = cv.boundingRect((image[:, :, 3] >= 128).astype("uint8"))
        return cv.resize(image[y:y+h, x:x+w], (192, 192), interpolation=cv.INTER_AREA)

    front, rear = small(a), small(b)[:, ::-1]
    ma, mb = front[:, :, 3] >= 128, rear[:, :, 3] >= 128
    both = ma & mb
    if both.sum() < .97 * (ma | mb).sum() or not both.any():
        return False
    delta = np.abs(front[both, :3].astype(float) - rear[both, :3])
    return bool(np.percentile(delta, 95) <= 5)


def review(paths, originals, *, symmetric=False, sheet_scale=None):
    """Read front, left, back, right RGBA views and matching source cut-outs."""
    if len(paths) != 4 or len(originals) != 4:
        raise ValueError("Expected four drawings and four registered cut-outs")
    try:
        views = [measure(p) for p in paths]
        sources = [measure(p, False) for p in originals]
        # Confirm the opening on the figure before discounting a dark centre.
        metadata = Path(originals[0]).parent / "item.json"
        entries = (json.loads(metadata.read_text()).get("not_cloth_outside_the_figure", [])
                   if metadata.is_file() else [])
        lining = any(isinstance(part, dict) and part.get("view") == "000" and
                     "lining" in str(part.get("what", "")).lower() for part in (entries or []))
        outer = measure(originals[0], False, front=True, lining=lining)
        if outer != sources[0]:
            sources[0] = outer
            views[0] = measure(paths[0], front=True, lining=lining)
    except ValueError as exc:
        return dict(ok=False, faults=[str(exc)])
    faults = []
    for angle, path in zip(("000", "090", "180", "270"), paths):
        if tiled_file(path):
            faults.append(f"{angle} repeated or mirrored texture inside one piece")
    if not symmetric and mirrored(paths[0], paths[2]):
        faults.append("The rear copies the front in a mirror. Supply the opposite face.")
    heights = [v['height'] for v in views]
    warnings = []
    if min(heights) < .92 * max(heights):
        if sheet_scale is None:
            faults.append('The four heights differ by more than 8%.')
        else:
            warnings.append(f'Cut heights at common sheet scale {sheet_scale:.4f} differ by over 8% ({heights}).')
    for part, a, b in zip(('top', 'middle', 'bottom'), views[0]['spans'], views[2]['spans']):
        # Thresholding two antialiased edges rounds each by up to half a pixel.
        pixel = 1.0 / max(heights[0], heights[2])
        if min(a, b) + pixel < .80 * max(a, b):
            faults.append(f'The front and rear widths differ by more than 20% at the {part}.')
    # Shape views may have lifted shadows. Allow a bounded lighting shift
    # shared across the set, without discounting a change of hue.
    def shift(key, limit):
        delta = [np.subtract(v[key], s[key]) for v, s in zip(views, sources)]
        return np.clip(np.median(delta, axis=0), -limit, limit)

    lift = shift("colour", 20)[0]
    highlights = shift("highlight", 25)
    contrast = shift("contrast", 30)
    for i, (view, source) in enumerate(zip(views, sources)):
        label = f'{90*i:03d}'
        if max(view['height'], view['width']) < 640 or view['detail'] < .24 or view['flat'] > .75:
            faults.append(f'View {label} has insufficient native detail.')
        for other, name in ((source, 'source'), (views[0], 'front')):
            dl, da, db = np.subtract(view['colour'], other['colour'])
            original = name == "source"
            if original:
                dl -= lift
            if abs(dl) > 40 or np.hypot(da, db) > 15:
                faults.append(f'The main colour of view {label} differs from the {name}.')
            if (abs(view['highlight'] - other['highlight'] - original * highlights) > 65 or
                    abs(view['contrast'] - other['contrast'] - original * contrast) > 90):
                faults.append(f'The material contrast of view {label} differs from the {name}.')
    result = dict(measurements=views, sources=sources, warnings=warnings)
    folder = Path(originals[0]).parent
    if folder.parent.name == "2-layers" and all(
            Path(path) == folder/f"object_{k}.png" for path, k in zip(originals, item_profile.ANGLES)):
        profile = item_profile.widths(folder)
        faults.extend(profile["faults"])
        result["widths"] = profile["views"]
    return dict(ok=not faults, faults=faults, **result)


def belt_span(mask):
    """The upper belt crosses the waist. The hanging and oblique parts lie below it."""
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    if h < 3 or w < 3:
        return None
    broad = mask.sum(1) > .55*w
    ids = np.flatnonzero(broad)
    if not len(ids):
        return None
    first = np.split(ids, np.flatnonzero(np.diff(ids)>1)+1)[0]
    if len(first) < 3 or first[0] > y+.35*h:
        return None
    rows = np.arange(len(mask))[:, None]
    return (rows >= first[0]) & (rows <= first[-1])


def exposed(seen, labels, key, covered=None, layers=None, *, row=None):
    """Keep the interior of the layer before it came off, excluding overlapping words."""
    mask = seen[:, :, 3] >= 128
    row = row or {}
    if covered is not None:
        mask &= covered < 128
    if labels and (labels/f"{key}.png").is_file():
        own = cv.imread(str(labels/f"{key}.png"), 0) >= 128
        mask &= own
        for path in labels.glob("*.png"):
            if path.stem in (key, "figure") or (layers is not None and path.stem not in layers):
                continue
            other = cv.imread(str(path), 0) >= 128
            if (row.get("form")=="band" and path.stem in row.get("_bands",()) and
                    (other & own).sum() > .8 * own.sum()):
                upper = belt_span(own)
                if upper is None:
                    mask[:] = False
                else:
                    mask &= ~upper if row.get("lies")=="hangs" else upper
            else:
                mask &= ~other
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.erode(mask.astype('uint8'), disk) > 0
    grey = cv.cvtColor(seen[:, :, :3], cv.COLOR_BGR2GRAY)
    ink = cv.morphologyEx(grey, cv.MORPH_BLACKHAT, disk) > 24
    return mask & ~ink


def visible_match(seen, placed, covered=None, *, opening=True, core=None, tone=True):
    """Compare in sheet coordinates. An occluded surface supplies no evidence."""
    if seen.shape != placed.shape or seen.ndim != 3 or seen.shape[2] != 4:
        raise ValueError("Expected two RGBA drawings in the same sheet camera.")
    visible = seen[:, :, 3] >= 128
    known = np.ones_like(visible) if covered is None else covered < 128
    visible &= known
    if core is None:
        core = visible
    if not core.any():
        raise ValueError("Empty visible reference.")
    mask = placed[:, :, 3] >= 128
    _, _, _, h = cv.boundingRect(visible.astype('uint8'))
    gap = cv.distanceTransform((~mask).astype('uint8'), cv.DIST_L2, 5)
    miss = float(np.percentile(gap[core], 90))/h
    metrics = dict(miss=round(miss, 4), coverage=round(float(mask[core].mean()), 4))
    faults = []
    if miss > .03:
        faults.append(f"visible outline misses {miss:.1%} of height, coverage {metrics['coverage']:.1%}")
    # Test the negative space between panels. Measured lining is cloth,
    # whereas exposed background or another layer in the opening stays free.
    rows = visible.any(1)
    left = visible.argmax(1)
    right = visible.shape[1]-1-visible[:, ::-1].argmax(1)
    x = np.arange(visible.shape[1])
    center = (right+left)[:, None]/2
    radius = np.maximum(1, (right-left)[:, None]*.06)
    empty = (abs(x-center) <= radius) & known & ~visible & rows[:, None]
    open_rows = empty.sum(1) >= 1.4*radius[:, 0]
    top, bottom = np.flatnonzero(rows)[[0, -1]]
    blocked = np.flatnonzero(~open_rows & rows)
    long_gap = max(blocked[0]-top, bottom-blocked[-1]) if len(blocked) else h
    if opening and long_gap > .14*h and open_rows.sum() > .14*h:
        closed = float(mask[empty & open_rows[:, None]].mean())
        metrics["opening_filled"] = round(closed, 3)
        if closed > .25 and open_panels(mask.astype("uint8"), placed[:, :, :3]) is None:
            faults.append(f"opening filled {closed:.0%}")
    inside = core & mask
    if not inside.any() or not tone:
        return metrics, faults
    a, b = seen[inside, :3].astype(float), placed[inside, :3].astype(float)
    # Use the source labels for both images. Reclassifying the output would
    # let a missing material disappear from the comparison.
    neutral = np.ptp(a, axis=1) <= np.maximum(8, a.max(1)*.18)
    warm = ~neutral & (a[:, 2] >= a[:, 0])
    metrics["materials"] = {}
    for name, group in (("neutral", neutral), ("warm", warm), ("cool", ~neutral & ~warm)):
        if group.sum() < max(12, .05*len(a)):
            continue
        light = a.mean(1)
        lit = group & (light >= np.percentile(light[group], 35)) & (light <= np.percentile(light[group], 96))
        if not lit.any():
            continue
        target, got = [np.median(rgb[lit, ::-1], axis=0) for rgb in (a, b)]
        change = float(abs(target-got).max())
        metrics["materials"][name] = dict(sheet=target.tolist(), placed=got.tolist(), delta=change)
        if change > 12:
            faults.append(f"{name} tone off by {change:g}")
    return metrics, faults


def metal_parts(image, visible):
    """Count substantial metallic islands on a nonmetal field, ignoring glints."""
    b, g, r = image[:, :, :3].astype(float).transpose(2, 0, 1)
    neutral = np.ptp(image[:, :, :3], axis=2) < 22
    brass = (g-b > 22) & (r-g < .9*(g-b))
    bright = (neutral | brass) & (g > 115) & visible & (image[:, :, 3] >= 128)
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(bright.astype('uint8'), cv.MORPH_CLOSE, disk)
    stats = cv.connectedComponentsWithStats(mask)[2][1:]
    return int((stats[:, 4] >= max(18, visible.sum()*.005)).sum())


def tiled_file(path):
    tile = cv.imread(str(path), -1)
    if tile is None or tile.ndim != 3 or tile.shape[2] not in (3, 4):
        return False
    if tile.dtype == np.uint16:
        tile = (tile//257).astype("uint8")
    if tile.shape[2] == 3:
        tile = cv.cvtColor(tile, cv.COLOR_BGR2BGRA)
    return tiled(tile)


def tiled(image):
    """Find repeated textured patches inside a single continuous piece."""
    grey = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
    mask = (image[:, :, 3] >= 128).astype("uint8")
    x, y, w, h = cv.boundingRect(mask)
    if min(w, h) < 32:
        return False
    scale = min(1., 512/max(w, h))
    grey, mask = [cv.resize(v[y:y+h, x:x+w], None, fx=scale, fy=scale,
                            interpolation=cv.INTER_AREA) for v in (grey, mask)]
    n = min(32, min(grey.shape)//3)
    if n < 10:
        return False
    _, parts = cv.connectedComponents(mask)
    inside = cv.erode(mask, np.ones((n, n), np.uint8), borderValue=0)
    high = grey.astype("float32")-cv.GaussianBlur(grey, (0, 0), 3).astype("float32")
    count = 0
    half = n//2
    ys, xs = np.nonzero(inside)
    for y, x in zip(ys[::max(1, len(ys)//48)], xs[::max(1, len(xs)//48)]):
        a, b = y-half, x-half
        patch = high[a:a+n, b:b+n]
        if patch.std() < 6 or min(np.diff(patch, axis=i).std() for i in (0, 1)) < .35*patch.std():
            continue
        for tile in (patch, patch[:, ::-1], patch[::-1]):
            corr = cv.matchTemplate(high, tile, cv.TM_CCOEFF_NORMED)
            corr[max(0, a-n):a+n+1, max(0, b-n):b+n+1] = 0
            yy, xx = np.nonzero(corr > .955)
            if any(inside[i+half, j+half] and parts[i+half, j+half] == parts[y, x]
                   for i, j in zip(yy, xx)):
                count += 1
                break
        if count >= 3:
            return True
    return False


def sheet_review(folder, row, source=None, previous=None, overlay=None):
    """Review the placed drawings without using one generated view to judge another."""
    import item_band
    source = source or folder
    views, faults = {}, []
    audit = folder/"_work"/"isolation.json"
    isolation = json.loads(audit.read_text()) if audit.is_file() else {}
    if (folder/"strip.png").exists() and tiled_file(folder/"strip.png"):
        faults.append("repeated or mirrored texture inside strip")
    for k in ("000", "090", "180", "270"):
        observed = isolation.get(k,{})
        if observed.get("status")=="unseen":
            views[k] = {"unseen":True,"reason":observed["reason"],"donors":observed.get("donors",[]),
                        "drawing":observed.get("drawing"),"drawing_reason":observed.get("drawing_reason")}
            continue
        for directory in ("_large", "_straight"):
            large = folder/directory/f"{k}.png"
            if large.exists() and tiled_file(large):
                faults.append(f"{k} repeated or mirrored texture inside {directory}")
        protected = folder/"_work"/f"observed_{k}.png"
        direct = observed.get("status")=="observed" and protected.is_file()
        path = protected if direct else source/f"seen_{k}.png"
        obj = folder/f"object_{k}.png"
        if not obj.exists():
            if row.get("form") == "beard" and k == "180":      # it is never drawn from behind
                continue
            faults.append(f"{k} missing drawing")
            continue
        if not path.exists():
            views[k] = {"unseen": True}
            continue
        seen, placed = [cv.imread(str(f), -1) for f in (path, obj)]
        if seen is None or placed is None:
            faults.append(f"{k} unreadable drawing")
            continue
        if placed.dtype == np.uint16:
            placed = (placed//257).astype('uint8')
        if seen.dtype == np.uint16:
            seen = (seen//257).astype('uint8')
        registered = (item_profile.legs(row) or row.get("with") or row.get("_registered")) and not direct
        if registered:
            label = item_profile.mask_at(item_profile.labels(folder, k)/f"{row['id']}.png")
            drawing = item_profile.sheet(folder, k)
            if label is not None and drawing is not None:
                if k in item_profile.SIDES and item_profile.legs(row):
                    label, _ = item_profile.near(label, drawing)
                seen = np.dstack([drawing, label.astype("uint8")*255])
            else:
                registered = False
        if not (seen[:, :, 3] >= 128).any():
            views[k] = {"unseen": True}
            continue
        original = seen.copy()
        labels = previous/"labels"/k if previous else None
        cover = source/f"covered_{k}.png"
        covered = cv.imread(str(cover), 0) if cover.exists() else None
        layer_keys = {p.name for p in source.parent.iterdir() if p.is_dir() and not p.name.startswith("_")}
        if registered or direct:
            labels = None
            covered = None
        core = exposed(seen, labels, row["id"], covered, layer_keys,row=row)
        if labels and (labels/(row["id"]+".png")).is_file():
            own = cv.imread(str(labels/(row["id"]+".png")), 0) >= 128
            support = (own & (seen[:, :, 3] >= 128)).sum()
            if core.sum() < .05*support and row.get("form") != "band":
                views[k] = {"ambiguous": True}
                continue
        if core.sum() < 12:
            views[k] = {"unseen": True}
            continue
        try:
            material = observed.get("placement_audit",{}).get("tone",{})
            turn_tone = bool(material.get("reference_views"))
            data, issues = visible_match(seen, placed, covered, core=core,
                opening=k == "000" and row.get("form", "object") == "object",tone=not turn_tone)
            if turn_tone:
                data["material_tone"] = material
                if material["status"]=="fail":
                    issues.append("material tone exceeds the shared sheet or neighbour limit")
        except ValueError as exc:
            faults.append(f"{k} {exc}")
            continue
        views[k] = data
        visible = core
        data["samples"] = int(core.sum())
        if row.get("form") == "band" and k == "000" and (folder/"fitting_000.png").exists():
            try:
                # The buckle may be labelled separately from its strap.
                # Restrict to the dominant horizontal component on the sheet.
                _, labels, stats, _ = cv.connectedComponentsWithStats((original[:, :, 3] >= 128).astype("uint8"))
                main = 1+stats[1:, 2].argmax()
                original[labels != main, 3] = 0
                _, width = item_band.strip(original)
                _, metal, expected, brass = item_band.reference(original, None, width)
                fit = cv.imread(str(folder/"fitting_000.png"), -1)
                if fit.dtype == np.uint16:
                    fit = (fit//257).astype("uint8")
                shape = cv.boundingRect((fit[:, :, 3] > 127).astype('uint8'))
                x, y, w, h = shape
                count = item_band.holes(fit[y:y+h, x:x+w])
                data["rings"] = [expected, count]
                if expected and count != expected:
                    issues.append(f"{count} openings for {expected} metal frames")
                if len(metal) and (fit[:, :, 3] > 127).any():
                    rgb = fit[fit[:, :, 3] > 127, :3].astype(float)
                    measured = np.median(rgb, axis=0)
                    if brass != bool(measured[1]-measured[0] > 16):
                        issues.append("fitting metal tint differs")
            except ValueError as exc:
                issues.append(str(exc))
        elif row.get("kind") == "hard" and row.get("form") != "band":
            parts = [metal_parts(view, visible) for view in (seen, placed)]
            data["metal"] = parts
            if parts[0] and parts[0] != parts[1]:
                issues.append(f"metal regions {parts[0]} to {parts[1]}")
        if overlay:
            sheet = source.parents[1]/"1-sheet"/f"view_{k}.png"
            if previous and (previous/f"without_{k}.png").exists():
                sheet = previous/f"without_{k}.png"
            canvas = cv.imread(str(sheet)) if sheet.exists() else seen[:, :, :3].copy()
            hit = visible & (placed[:, :, 3] >= 128)
            canvas[hit] = placed[hit, :3]
            canvas[visible & ~hit] = (45, 30, 240)
            overlay.mkdir(parents=True, exist_ok=True)
            cv.imwrite(str(overlay/f"{k}.png"), canvas)
        faults.extend(f"{k} {issue}" for issue in issues)
    widths = item_profile.widths(folder, row)
    faults.extend(widths["faults"])
    return dict(ok=not faults, faults=faults, views=views, widths=widths["views"])
