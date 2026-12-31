"""Reconcile visible layers against source edges, colours and optional measured depths."""

from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from . import look, mark, measure


def _candidate(key, kind, pixels, layer, name, source):
    x, y, w, h = cv2.boundingRect(pixels.astype("uint8"))
    return dict(id=key, name=name, kind=kind, count=1, front=layer, held_by=source,
                box=[x, y, x+w, y+h], votes=0, measured=True)


def _closed(gray, mask, box):
    """Follow a whole internal edge loop, refusing a broken or already cut boundary."""
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    closing = max(3, round(.012*min(w, h)) | 1)
    crop = gray[y:y+h, x:x+w]
    edges = cv2.Canny(cv2.GaussianBlur(crop, (5, 5), .9), 12, 34)
    near = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((closing, closing), "uint8"))
    options = []
    for path in cv2.findContours(near, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(path)
        if not .18*w*h < area < .90*w*h:
            continue
        path += [x, y]
        u, v, a, b = cv2.boundingRect(path)
        score = look.iou([u, v, u+a, v+b], box)
        if score < .64:
            continue
        ink = np.zeros_like(gray)
        cv2.fillPoly(ink, [path], 1)
        share = (ink & mask).sum()/mask.sum()
        if .25 < share < .90:
            options.append((score, ink > 0))
    if options:
        return max(options, key=lambda item: item[0])[1]
    # A crossbar can cut the closed edge into two paths. Require four long,
    # parallel boundaries close to the suggested seam before joining them.
    corners = []
    for data, low, high in ((crop, box[0]-x, box[2]-x), (crop.T, box[1]-y, box[3]-y)):
        support = (abs(np.gradient(data.astype(float), axis=1)) > 9).mean(0)
        peaks = find_peaks(support, distance=max(2, round(.01*len(support))), height=.32)[0]
        peaks = peaks[(peaks > .025*len(support)) & (peaks < .975*len(support))]
        if len(peaks) < 2:
            return None
        sides = [int(peaks[abs(peaks-z).argmin()]) for z in (low, high)]
        if max(abs(np.array(sides)-[low, high])) > .1*len(support) or sides[1]-sides[0] < len(support)*.55:
            return None
        corners.append(sides)
    (l, r), (t, b) = corners
    region = np.zeros_like(mask)
    region[y+t:y+b, x+l:x+r] = True
    # Recover the measured corner arcs wherever a visible contour reaches the seam.
    candidates = []
    for path in cv2.findContours(near, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if .12*w*h < cv2.contourArea(path) < .72*w*h:
            points = path.reshape(-1, 2)
            valid = (points[:, 0] >= l) & (points[:, 0] <= r) & (points[:, 1] >= t) & (points[:, 1] <= b)
            candidates.extend(points[valid])
    if len(candidates) > 5:
        hull = cv2.convexHull(np.asarray(candidates, dtype="int32"))
        if cv2.contourArea(hull) > .76*(r-l)*(b-t):
            ink = np.zeros_like(gray)
            cv2.fillPoly(ink, [hull+[x, y]], 1)
            return ink > 0
    return region


def _straight(gray, mask, box, vertical):
    """Fit a straight seam only when a continuous dark line crosses most of a segment."""
    if not vertical:
        return _straight(gray.T, mask.T, np.array(box)[[1, 0, 3, 2]], True).T
    x0, y0, x1, y1 = map(round, box)
    x, _, w, _ = cv2.boundingRect(mask.astype("uint8"))
    centre = (x0+x1)//2
    radius = max(5, round(.04*w))
    low, high = max(x+2, centre-radius), min(x+w-2, centre+radius)
    if high-low <= 2 or y1-y0 <= 5:
        return np.zeros_like(mask)
    stripe = gray[y0:y1, low:high].astype(float)
    dark = gaussian_filter1d(stripe, max(1, radius/3), axis=1)-stripe
    support = mask[y0:y1, low:high]
    scores = ((dark > 8) & support).sum(0)
    if scores.max() < .44*support.sum(0).max():
        return np.zeros_like(mask)
    edge = low+int(scores.argmax())
    return np.broadcast_to(np.arange(mask.shape[1]) < edge, mask.shape) == (edge < x+.5*w)


def seams(gray, parts, masks, replies):
    """A model suggests the existence of a seam. Only image evidence determines the cut."""
    extras = []
    for p in parts:
        answer = replies.get(p["id"])
        if not isinstance(answer, dict) or not isinstance(answer.get("seams"), list):
            continue
        u, v, r, b = p["visible_box"]
        for seam in answer["seams"]:
            if not isinstance(seam, dict) or seam.get("type") not in ("split", "inset", "ring"):
                continue
            raw = seam.get("box")
            if not isinstance(raw, list) or len(raw) != 4 or not all(isinstance(t, (float, int)) for t in raw):
                continue
            box = np.tile([u, v], 2) + np.clip(raw, 0, 1000)/1000*np.tile([r-u, b-v], 2)
            original = masks[p["id"]]
            direction = seam.get("direction")
            if direction == "closed":
                region = _closed(gray, original, box)
                if region is None:
                    continue
            elif direction in ("vertical", "horizontal"):
                region = _straight(gray, original, box, direction == "vertical")
            else:
                continue
            inside = region & original
            if not .04 < inside.sum()/original.sum() < .94:
                continue
            key = f"seam{len(extras):03d}"
            extras.append(_candidate(key, p["kind"], inside, p["front"]+1, "inset" if direction == "closed"
                                     else "end section", p["id"]))
            masks[key] = inside
            masks[p["id"]] = original & ~region
    parts.extend(extras)


def _channels(gray, mask, backing, front_depth=None):
    """Colour-consistent openings must have a supporting edge. Depth vetoes nearer material."""
    kernel = np.ones((5, 5), "uint8")
    around = cv2.dilate(mask.astype("uint8"), kernel, iterations=4).astype(bool) & backing
    if around.sum() < 15:
        return np.zeros_like(mask)
    reference = np.median(gray[around], 0)
    differences = np.linalg.norm(gray.astype("f")-reference, axis=2)
    limit = np.clip(2*np.median(differences[around]), 8., 28.)
    same = differences <= limit
    if front_depth is not None and np.isfinite(front_depth[around]).any():
        depths = front_depth[around & np.isfinite(front_depth)]
        same &= abs(front_depth-np.median(depths)) <= max(1., np.ptp(np.percentile(depths, [10, 90])))
    inner = cv2.erode(mask.astype("uint8"), kernel, iterations=2).astype(bool)
    edges = cv2.Canny(cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY), 20, 45)
    barrier = cv2.dilate(edges, np.ones((3, 3), "uint8")) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask & ~barrier).astype("uint8"))
    take = np.zeros(n, bool)
    x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
    axis = labels[y+h//2, x+w//2]
    area = mask.sum()
    matches = np.bincount(labels[same], minlength=n)
    interior = np.bincount(labels[inner], minlength=n)
    for i in range(1, n):
        l, t, a, b, size = stats[i]
        if i == axis or (l <= x+w/2 <= l+a and t <= y+h/2 <= t+b):
            continue
        if .006*area < size < .22*area:
            take[i] = matches[i] > .60*size and interior[i] > .94*size
    return take[labels]


def holes(rgb, parts, masks, front_depth=None):
    for p in parts:
        if p["kind"] not in ("wheel", "disc", "lever/handle", "housing", "plate"):
            continue
        own = masks[p["id"]]
        x, y, a, b = p.get("visible_box", p["box"])
        if p["kind"] == "lever/handle" and (min(a-x, b-y) < .6*max(a-x, b-y) or own.sum() < .45*(a-x)*(b-y)):
            continue
        options = [(int(masks[q["id"]][y:b, x:a].sum()), q) for q in parts if q["front"] < p["front"]]
        if not options:
            continue
        _, back = max(options, key=lambda t: t[0])
        other = masks[back["id"]]
        space = _channels(rgb, own, other, front_depth)
        own[space] = False
        other[space] = True


def process(folder, dest, proposals, front_depth=None):
    folder, dest = Path(folder), Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    original = json.loads((folder/"parts.json").read_text())
    parts = original["parts"]
    with Image.open(folder/"front.png") as source:
        source.save(dest/"front.png")
        image = source.convert("RGB")
    with Image.open(folder/"subject.png") as alpha:
        alpha.save(dest/"subject.png")
        subject = np.asarray(alpha) >= 128
    masks = {p["id"]: np.array(Image.open(folder/p["mask"])) > 127 for p in parts}
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    merge_heads(parts, masks)
    join_lines(gray, parts, masks)
    holes(rgb, parts, masks, front_depth)
    radial_members(rgb, parts, masks, front_depth)
    seams(gray, parts, masks, proposals)
    return mark.review(image, subject, parts, masks, dest, extend=False)


def _radial(gray, center, radius):
    """Find a hub, annular rim and a periodic set of thin connecting strokes."""
    if radius < 15:
        return None
    polar = measure.polar(gray, center, int(radius*1.1), 720)
    strength = abs(np.gradient(polar, axis=0)).mean(1)
    lo = int(.12*radius)
    hub = lo+int(strength[lo:int(.47*radius)].argmax())
    lo = int(.66*radius)
    rim = lo+int(strength[lo:int(.91*radius)].argmax())
    if min(strength[hub], strength[rim]) < 4:
        return None
    if rim <= hub+6:
        return None
    signal = polar[hub+3:rim-3].mean(0)
    amplitude = abs(np.fft.rfft(signal))
    n = 3+int(amplitude[3:21].argmax())
    if amplitude[n] < max(2.5*np.median(amplitude[2:21]), len(signal)*3):
        return None
    step = len(signal)/n
    width = max(2, round(.13*step))
    angle = np.arange(len(signal))
    smooth = gaussian_filter1d(signal, width/2, mode="wrap")
    local = smooth-.5*(np.roll(smooth, width*2)+np.roll(smooth, -width*2))
    first = int(np.argmax([np.mean(abs(local[np.rint(k+np.arange(n)*step).astype(int) % len(signal)]))
                           for k in range(round(step))]))
    rays = []
    for k in range(n):
        near = np.rint(first+k*step+np.arange(-width, width+1)).astype(int) % len(signal)
        idx = near[abs(local[near]).argmax()]
        if abs(local[idx]) < 6:
            continue
        rays.append(2*np.pi*idx/len(angle))
    if len(rays) < .75*n:
        return None
    return hub, rim, rays


def _spoke_groups(parts, masks, wheel, centre, radius, rays):
    """Split a sparse second wheel mask only where disconnected rays cross a real rim."""
    groups = []
    for q in parts:
        if q is wheel or q["kind"] != "wheel" or q.get("front") != wheel["front"]:
            continue
        ink = masks[q["id"]]
        x, y, u, v = q["visible_box"]
        if ink.sum() > .23*(u-x)*(v-y) or max(u-x, v-y) < 2.2*radius:
            continue
        iy, ix = np.nonzero(ink)
        points = np.column_stack((ix, iy))-centre
        delta = np.arctan2(points[:, 1], points[:, 0])[:, None]-rays
        best = np.cos(delta).argmax(1)
        extent = np.linalg.norm(points, axis=1)
        candidates = []
        for index, angle in enumerate(rays):
            across = points @ [-np.sin(angle), np.cos(angle)]
            take = (best == index) & (abs(across) < .28*radius)
            inside, beyond = take & (extent < .85*radius), take & (extent > radius)
            if min(inside.sum(), beyond.sum()) < .025*radius**2:
                continue
            if np.ptp(extent[take]) < .85*radius:
                continue
            width = [np.ptp(np.percentile(across[area], [10, 90])) for area in (inside, beyond)]
            if min(width) < .45*max(width):
                continue
            candidates.append(take)
        if len(candidates) >= 2 and np.logical_or.reduce(candidates).mean() > .8:
            groups.append((q, [(iy[t], ix[t]) for t in candidates]))
    return groups


def radial_members(rgb, parts, masks, front_depth=None):
    """Test individual rays against colour and line support before reassigning pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    added = []
    retired = set()
    for p in list(parts):
        if p["kind"] != "wheel" or p["id"] in retired:
            continue
        x, y, u, v = p["visible_box"]
        radius = .25*(u-x+v-y)
        if min(u-x, v-y) < 1.7*radius:
            continue
        centre = np.array([(x+u-1)/2, (y+v-1)/2])
        found = _radial(gray, centre, radius)
        if not found:
            continue
        hub, rim, rays = found
        wheel = masks[p["id"]]
        # Look through the wheel only onto the largest visible backing surface.
        behind = [q for q in parts if q["front"] <= p["front"] and masks[q["id"]].sum() > wheel.sum()]
        if not behind:
            continue
        back = masks[max(behind, key=lambda q: masks[q["id"]].sum())["id"]]
        for extra, groups in _spoke_groups(parts, masks, p, centre, radius, rays):
            old = masks[extra["id"]]
            retired.add(extra["id"])
            for indices in groups:
                key = f"spoke{len(added):03d}"
                member = np.zeros_like(wheel)
                member[indices] = True
                old[indices] = False
                masks[key] = member
                added.append(_candidate(key, "rod", member, p["front"], "bar", p["id"]))
            back[old] = True
        rods = []
        for q in parts + added:
            if q["kind"] != "rod":
                continue
            pts = np.argwhere(masks[q["id"]])[:, ::-1]-centre
            angle = np.arctan2(*np.median(pts, axis=0)[::-1])
            lengths = np.linalg.norm(pts, axis=1)
            direction = np.array([np.cos(angle), np.sin(angle)])
            if lengths.min() < rim and lengths.max() > radius:
                across = pts @ np.array([-direction[1], direction[0]])
                rods.append((q, angle, float(lengths.max()), float(np.percentile(across, 90)-np.percentile(across, 10))))
        width = np.median([r[3] for r in rods]) if rods else .13*radius
        width = float(np.clip(width, .06*radius, .23*radius))
        yy, xx = np.indices(gray.shape, dtype="f")
        xx -= centre[0]
        yy -= centre[1]
        rad = np.hypot(xx, yy)
        zone = (rad > hub+1) & (rad < rim-1)
        open_area = zone & wheel
        for theta in rays:
            # Refine the orientation with nearby strokes already separated from the hub.
            peer = min(rods, key=lambda r: 1-np.cos(theta-r[1])) if rods else None
            if peer and np.cos(theta-peer[1]) > .97:
                theta = peer[1]
            axis = np.array([np.cos(theta), np.sin(theta)])
            along = xx*axis[0]+yy*axis[1]
            cross = -xx*axis[1]+yy*axis[0]
            inside = (along > 0) & (abs(cross) < width*.64)
            open_area &= ~inside
            if not peer:
                continue
            # A missing counterpart needs image evidence beyond the rim.
            if np.cos(theta-peer[1]) <= .97:
                opposite = min(rods, key=lambda r: 1+np.cos(theta-r[1]))
                # If both ends are occluded, use peers of the same inclination.
                # The candidate still needs two visible edges and the peer colour.
                if np.cos(theta-opposite[1]) > -.96:
                    opposite = min(rods, key=lambda row: abs(abs(np.sin(theta))-abs(np.sin(row[1]))))
                    if abs(abs(np.sin(theta))-abs(np.sin(opposite[1]))) > .18:
                        continue
                end = opposite[2]
                expose = (along > radius+3) & (along < end)
                if expose.sum() < width**2:
                    continue
                offsets = np.linspace(-2*width, 2*width, 61)
                angles = theta+np.linspace(-.16, .16, 41)
                ray = np.column_stack((np.cos(angles), np.sin(angles)))
                grid = centre + ray[:, None, None, :]*np.linspace(radius+3, end, 60)[None, :, None, None]
                grid = grid+ray[:, None, None, ::-1]*[-1, 1]*offsets[None, None, :, None]
                bands = cv2.remap(gray, grid.astype("f").reshape(-1, len(offsets), 2), None,
                                  cv2.INTER_LINEAR).reshape(len(angles), 60, -1).astype("f")
                edges = abs(np.gradient(bands, axis=2))
                support = np.minimum(edges[:, :, 17:26].max(2), edges[:, :, 35:44].max(2))
                best = int(np.argmax((support > 5).mean(1)))
                if (support[best] > 5).mean() < .5:
                    continue
                axis = ray[best]
                along = xx*axis[0]+yy*axis[1]
                cross = -xx*axis[1]+yy*axis[0]
                member = (along > radius) & (along < end) & (abs(cross) < width*.55) & back
                source = masks[opposite[0]["id"]]
                if not member.any() or abs(np.median(gray[member])-np.median(gray[source])) > 35:
                    continue
                key = f"ray{len(added):03d}"
                added.append(_candidate(key, "rod", member, p["front"], "bar", p["id"]))
                masks[key] = member
                back[member] = False
                other = masks[key]
            else:
                other = masks[peer[0]["id"]]
            inside = (along > 0) & (abs(cross) < width*.55)
            claim = inside & zone & wheel
            other[claim] = True
            wheel[claim] = False
            open_area &= ~inside
        outside = (rad > radius+2) & (rad < radius*1.22) & back
        if outside.any():
            # Chroma survives the cast shadow much better than brightness.
            chroma = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1:].astype("f")
            open_area &= np.linalg.norm(chroma-np.median(chroma[outside], 0), axis=2) < 10
            if front_depth is not None and np.isfinite(front_depth[outside]).any():
                lo, hi = np.percentile(front_depth[outside & np.isfinite(front_depth)], [5, 95])
                open_area &= np.isfinite(front_depth) & (front_depth >= lo-.1*(hi-lo))
            wheel[open_area] = False
            back[open_area] = True
    parts[:] = [p for p in parts if p["id"] not in retired] + added


def join_lines(gray, parts, masks):
    """Join exposed sections by a shared centre line, width and tone across occlusions."""
    for p in parts:
        if p["kind"] not in ("screw thread", "rod", "column", "spring"):
            continue
        own = masks[p["id"]]
        x, y, u, v = p["visible_box"]
        if max(u-x, v-y) < 2.3*min(u-x, v-y):
            continue
        horizontal = u-x > v-y
        image = gray.T if horizontal else gray
        source = own.T if horizontal else own
        widths = source.sum(1)
        visible = np.flatnonzero(widths > .55*widths.max())
        if len(visible) < 4:
            continue
        width = np.median(widths[visible])
        centre = int(np.median(np.nonzero(source[visible])[1]))
        l, r = max(0, round(centre-.53*width)), round(centre+.53*width)
        strip = image[:, l:r].astype("f")
        texture = np.mean(abs(np.gradient(strip, axis=0)), 1)
        value = np.median(strip, 1)
        tone = np.median(value[visible])
        # A threaded surface must continue to show its high-frequency bands.
        frequency = np.median(texture[visible])
        match = abs(value-tone) < max(26., np.percentile(abs(value[visible]-tone), 90))
        near = np.zeros(len(match), bool)
        near[max(0, round(visible[0]-3*width)):round(visible[-1]+3*width)] = True
        if frequency > 4:
            match &= gaussian_filter1d(texture, 1.) > .43*frequency
        for q in parts:
            if p is q or q["kind"] == "bolt/nut":
                continue
            other = masks[q["id"]]
            test = other.T if horizontal else other
            observed = test[:, l:r].sum(1)
            full = test.sum(1)
            good = near & match & (observed > .65*width) & (full < 1.4*width)
            good = cv2.morphologyEx(good.astype("uint8").reshape(-1, 1), cv2.MORPH_CLOSE,
                                    np.ones((3, 1), "uint8"))[:, 0] > 0
            cuts = np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2)
            for a, b in cuts:
                if b-a < max(3, .25*width):
                    continue
                claim = test[a:b, l:r]
                source[a:b, l:r] |= claim
                test[a:b, l:r] = False


def merge_heads(parts, masks):
    """Keep the better-supported instance where two small-head boxes locate the same feature."""
    picked = []
    duplicates = set()
    for p in sorted(parts, key=lambda row: -row["pixels"]):
        if p["kind"] != "bolt/nut":
            continue
        x, y, r, b = p["visible_box"]
        centre = np.array([x+r, y+b])*.5
        diameter = min(r-x, b-y)
        same = next((key for key, location, d in picked
                     if np.linalg.norm(centre-location) < .96*max(d, diameter)), None)
        if same is not None:
            masks[same] |= masks[p["id"]]
            duplicates.add(p["id"])
        else:
            picked.append((p["id"], centre, diameter))
    parts[:] = [p for p in parts if p["id"] not in duplicates]
    return sorted(duplicates)
