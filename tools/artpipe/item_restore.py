"""Complete only covered cloth, in the camera of the peel."""
import cv2 as cv
import numpy as np

import item_profile
from mask_distance import precise_distance

ANGLES = ("000", "090", "180", "270")
ARM = {"arm", "forearm", "hand"}
SKIN = {"face", "skin", "neck"} | ARM


def label_files(folder, row, angle):
    names = set(row.get("take_off", {}).get("parts", {})) | SKIN | {row["id"],*row.get("_attached",())}
    labels = folder.parent / row["_before"] / "labels" / angle
    sheet = folder.parent/"_work/00-dressed/labels"/angle
    paths = [p for p in sorted(labels.glob("*.png")) if p.stem in names]
    if sheet != labels:
        paths += [p for p in sorted(sheet.glob("*.png")) if p.stem in names | {"lining"}]
    return paths


def contact_shadow(rgb, visible, hole, rim):
    """Grow only into dark cloth connected to a crossing on the same panel."""
    light = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY).astype(np.float32)
    distance = precise_distance(hole)
    _, panels = cv.connectedComponents(visible.astype("uint8"))
    result = rim.copy()
    for i in np.unique(panels[rim]):
        panel = (panels == i) & visible
        sample = panel & (distance >= 40) & (distance <= 60)
        if not sample.any():
            continue
        # A robust blur discounts stitch lines and folds in the reference band.
        lo, hi = np.percentile(light[sample], (25, 75))
        weight = sample.astype(np.float32)
        def smooth(field):
            return cv.blur(field, (121, 121))
        level = smooth(weight*np.clip(light, lo, hi))/np.maximum(smooth(weight), 1.e-6)
        dark = panel & (distance <= 45) & (cv.medianBlur(light, 5) < .88*level)
        _, groups = cv.connectedComponents((dark | rim).astype("uint8"))
        result |= dark & np.isin(groups, np.unique(groups[rim]))
    return result


def panel_gap(rgb, visible, missing, rim):
    """Round the occluder, keeping the drawn seams that enter the gap."""
    shadow = contact_shadow(rgb, visible, missing, rim)
    cloth = (visible | missing).astype("uint8")
    # A dark hem at an open side isn't a cast shadow. Require connected
    # dark material away from the outside edge before extending the gap.
    inner = cv.distanceTransform(cloth, cv.DIST_L2, 5) > 10
    dark = cv.morphologyEx((shadow & inner & ~rim).astype("uint8"), cv.MORPH_OPEN,
                           cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13)))
    core = missing | (dark > 0)
    distance = cv.distanceTransform((~core).astype("uint8"), cv.DIST_L2, 5)
    region = cv.GaussianBlur((distance <= 10).astype("float32"), (45, 45), 7) > .45
    # Preserve ink in contact with the unmasked cloth. The silhouette
    # itself isn't a seam, so find edges only inside visible material.
    protect = np.zeros_like(cloth)
    grey = cv.cvtColor(extend(rgb, visible), cv.COLOR_BGR2GRAY)
    segments = cv.createLineSegmentDetector().detect(grey)[0]
    if segments is not None:
        segments = segments.reshape(-1, 2).clip(0, np.array(cloth.shape[::-1])-1)
        for x, y, u, v in np.rint(segments.reshape(-1, 4)).astype(int):
            crosses = not region[y, x] or not region[v, u] or abs(v-y) < 5
            if crosses and np.hypot(u-x, v-y) >= 18 and visible[y, x] and visible[v, u]:
                cv.line(protect, (x, y), (u, v), 1, 5)
    closed = cv.morphologyEx(cloth, cv.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    _, patches = cv.connectedComponents((region & (protect == 0) & (closed > 0)).astype("uint8"))
    return np.isin(patches, np.unique(patches[missing])) & (patches > 0)


def limb_cover(visible, covered, limb):
    """Bridge only measured edges that enter and leave the same arm label."""
    linked = covered.copy()
    around = cv.dilate(limb.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
    for mask, arm, fill in ((visible, around, linked), (visible[:, ::-1], around[:, ::-1], linked[:, ::-1])):
        rows = np.arange(len(mask))
        edge = mask.shape[1]-1-mask[:, ::-1].argmax(1)
        touch = arm[rows, edge] & mask.any(1)
        for run in np.split(rows[touch], np.where(np.diff(rows[touch]) > 1)[0]+1):
            if not len(run):
                continue
            lo, hi = run[0]-1, run[-1]+1
            if lo < 0 or hi >= len(mask) or not mask[[lo, hi]].any(1).all():
                continue
            t = (run-lo)/(hi-lo)
            stop = np.rint(edge[lo]+(edge[hi]-edge[lo])*t*t*(3-2*t)).astype(int)
            for y, end in zip(run, stop):
                fill[y, edge[y]+1:end+1] |= arm[y, edge[y]+1:end+1]
    # Include contact shadows only on the cloth side of a genuine occlusion.
    shadow = gaps(visible, linked) & around
    shadow = cv.morphologyEx(shadow.astype("uint8"), cv.MORPH_OPEN,
                             cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))) > 0
    if not shadow.any():
        return visible, linked, np.zeros_like(visible)
    rim = cv.dilate(shadow.astype("uint8"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))) > 0
    erase = rim & visible
    return visible, linked, erase


def neckline(rgb, mask, neck, collar=False):
    """Select skin contiguous with the neck, leaving warm cloth elsewhere alone."""
    if not mask.any() or not (neck.any() or collar):
        return mask
    b, g, r = cv.split(rgb.astype(np.int16))
    warmth = r - g
    # A sheet label can end at the neckline rather than include exposed skin.
    skin = mask & (warmth > max(10, np.median(warmth[mask])+8)) & (r > b)
    known = neck & ~mask & (warmth > 10) & (r > b)      # not the ground or hair that such a mark also holds
    if known.any() and skin.any():
        # Light folds of a red or brown cloth are warm too: the skin seen in this view decides.
        # Colour against light, as shade takes from both.
        lab = cv.cvtColor(rgb.astype(np.float32)/255, cv.COLOR_BGR2Lab)
        tint = lab[..., 1:]/np.maximum(lab[..., :1], 8)
        off = lambda region: np.linalg.norm(tint-np.median(tint[region], axis=0), axis=2)
        skin &= off(known) < off(mask)
    near = cv.dilate(neck.astype("uint8"), np.ones((9, 9), np.uint8)) > 0
    upper = np.arange(len(mask))[:, None] == mask.argmax(0)
    _, components = cv.connectedComponents(skin.astype("uint8"))
    top = mask.any(1).argmax()
    at_opening = upper & ((np.cumsum(neck, axis=0) > 0) | (collar & (np.arange(len(mask))[:, None] <= top+4)))
    seeds = np.unique(components[skin & (near | at_opening)])
    return mask & ~np.isin(components, seeds)


def lining(mask):
    """An isolated lining in an open front lies between two outer panels."""
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    inner = np.zeros_like(mask)
    if count > 3:
        order = 1 + np.argsort(-stats[1:, cv.CC_STAT_AREA])
        a, b = sorted(order[:2], key=lambda i: stats[i, cv.CC_STAT_LEFT])
        left = stats[a, 0]+stats[a, 2]
        right = stats[b, 0]
        for i in order[2:]:
            x, _, width, _, _ = stats[i]
            if left <= x and x+width <= right:
                inner |= labels == i
    return inner


def tidy(mask, registered, inside):
    """Use the independent dressed label to protect genuine detached parts."""
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    if n <= 2:
        return mask
    _, _, w, h = cv.boundingRect(mask.astype("uint8"))
    supported = cv.dilate((registered | inside).astype("uint8"), np.ones((3, 3), np.uint8))
    keep = stats[:, cv.CC_STAT_AREA] >= .01*w*h
    keep[np.unique(labels[supported > 0])] = True
    keep[1+stats[1:, cv.CC_STAT_AREA].argmax()] = True
    keep[0] = False
    return keep[labels]


def overhang(folder, layer, k):
    path = folder.parent/layer/f"removed_{k}.png"
    if path.exists():
        return path
    return item_profile.labels(folder, k)/f"{layer}.png"


def garment_trim(seen, own, neck, row):
    """Recover contrasting collar and cuff fabric lost to the skin filter."""
    if not ({"neck","wrist","front"}&set(row.get("openings") or ()) or row.get("_upper_panel")):
        return None
    cloth = own & (seen[:, :, 3] > 127)
    if not cloth.any():
        return None
    # Learn the base cloth chroma on the panel. Distinct, connected trim
    # with the same registration on both sides of the peel is still fabric.
    lab = cv.cvtColor(seen[:, :, :3], cv.COLOR_BGR2Lab).astype(float)
    base = np.median(lab[cloth, 1:], axis=0)
    delta = np.linalg.norm(lab[:, :, 1:]-base, axis=2)
    trim = cloth & (delta > max(7, 2*np.median(delta[cloth])))
    # Disallow skin and white undershirt scraps along a neck opening.
    trim &= lab[:, :, 0] < np.percentile(lab[cloth, 0], 98)
    trim &= ~neck
    joined = cv.morphologyEx(trim.astype("uint8"), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, ids, stats, _ = cv.connectedComponentsWithStats(joined)
    large = stats[:, cv.CC_STAT_AREA] > max(12, .002*cloth.sum())
    large[0] = False
    rim = cv.dilate(large[ids].astype("uint8"), np.ones((5, 5), np.uint8))
    return cloth & (rim > 0) & ~neck


def keep_trim(frame, source, mask):
    """Preserve a registered material through lighting and hand-gap completion."""
    frame[mask] = source[mask]
    alpha = frame[:, :, 3] > 127
    _, ids, stats, _ = cv.connectedComponentsWithStats(alpha.astype("uint8"))
    specks = stats[ids, cv.CC_STAT_AREA] < max(4, .0005*alpha.sum())
    frame[alpha & specks & ~mask] = 0


def neckband(folder, row):
    """A short standing band follows the sheet right up to the jaw.

    Join boundaries across fine strands of hair. A concealed nape continues
    the rear portions of both profiles, without copying a front fastening.
    """
    if not item_profile.neck_band(row):
        return None
    frames, edges = {}, {}
    for k in ANGLES:
        directory = item_profile.labels(folder, k)
        own = item_profile.mask_at(directory/f"{row['id']}.png")
        photo = item_profile.sheet(folder, k)
        if own is None or photo is None or not own.any():
            continue
        hair = item_profile.mask_at(directory/"hair.png")
        if hair is not None:
            own &= ~(cv.dilate(hair.astype("uint8"), np.ones((5, 5), np.uint8)) > 0)
        if not own.any():
            continue
        x, y, w, h = cv.boundingRect(own.astype("uint8"))
        mask = own[y:y+h, x:x+w]
        cols = np.arange(w)
        keep = mask.any(0)
        if k in item_profile.SIDES:
            # A strand crosses diagonally. Its two sides taper before the
            # first wholly hidden column, so anchor on full-width sections.
            widths = mask.sum(0)
            anchors = widths > .9*np.median(widths[keep])
            if anchors.any():
                keep &= anchors | (cols < cols[anchors][0]) | (cols > cols[anchors][-1])
        top = np.interp(cols, cols[keep], mask.argmax(0)[keep]).round().astype(int)
        end = np.interp(cols, cols[keep], (h-mask[::-1].argmax(0))[keep]).round().astype(int)
        rows = np.arange(h)[:, None]
        span = ((rows >= top) & (rows < end)) | mask
        if k in item_profile.SIDES:
            edges[k] = (x, y, top, end)
        else:
            span &= cv.morphologyEx(mask.astype("uint8"), cv.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        patch = photo[y:y+h, x:x+w].copy()
        # Fill only gaps between measured boundaries, following the curved rim.
        if k in item_profile.SIDES:
            # Some fine strands are represented only by a gap in the
            # garment label. Exclude their pale antialiasing rim as well.
            gap = span & ~mask
            rim = cv.dilate(gap.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
            clean = cols[keep & ~rim.any(0)]
            if clean.size >= 2:
                rim[:, :clean[0]+1] = False
                rim[:, clean[-1]:] = False
                mask = mask & ~rim
                keep &= ~rim.any(0)
        known = cols[keep]
        for i in cols[(span & ~mask).any(0)]:
            left = known[known < i]
            right = known[known > i]
            if not left.size or not right.size:
                continue
            a, b = left[-1], right[0]
            missing = np.flatnonzero(span[:, i] & ~mask[:, i])
            v = (missing-top[i]+.5)/(end[i]-top[i])
            def sample(j):
                at = np.flatnonzero(mask[:, j])
                return patch[at[np.minimum((v*len(at)).astype(int), len(at)-1)], j].astype(float)
            patch[missing, i] = (sample(a)*(b-i)+sample(b)*(i-a))/(b-a)
        frame = np.zeros((*own.shape, 4), np.uint8)
        frame[y:y+h, x:x+w] = np.dstack([patch, span.astype("uint8")*255])
        frame[frame[..., 3] == 0] = 0
        frames[k] = frame
    if "000" not in frames or len(edges) != 2:
        return None
    if "180" not in frames:
        x, _, width, _ = cv.boundingRect(frames["000"][:, :, 3])
        panels, starts, heights = [], [], []
        for k in ("270", "090"):
            left, y, top, bottom = edges[k]
            runs = np.arange(len(top))
            if k == "090":
                runs = runs[::-1]
            runs = runs[max(1, len(top)//12):len(top)//3]
            if not len(runs):
                return None
            starts.append(y+np.median(top[runs]))
            heights.append(np.median(bottom[runs]-top[runs]))
            strips = [cv.resize(frames[k][y+top[i]:y+bottom[i], left+i:left+i+1], (1, 100)) for i in runs]
            panels.append(np.hstack(strips))
        rear = np.zeros_like(frames["000"])
        x = rear.shape[1]-x-width
        h, start = round(np.mean(heights)), round(np.mean(starts))
        if h < 2 or start+h > len(rear):
            return None
        # Crossfade both rim profiles across the middle third.
        n = round(width*2/3)
        a = cv.resize(panels[0][:, ::-1], (n, h), interpolation=cv.INTER_CUBIC)
        b = cv.resize(panels[1], (n, h), interpolation=cv.INTER_CUBIC)
        overlap = 2*n-width
        blend = np.linspace(0, 1, overlap)[None, :, None]
        blend = blend*blend*(3-2*blend)
        seam = a[:, -overlap:]*(1-blend)+b[:, :overlap]*blend
        rear[start:start+h, x:x+width] = np.hstack((a[:, :-overlap], seam, b[:, overlap:]))
        frames["180"] = rear
    row["_registered"] = True
    return frames


def inputs(folder, row):
    if (row.get("form", "object") != "object" or row.get("views", "four") != "four"
            or row.get("pair") or row.get("with")):
        return None
    sources = {}
    for k in ANGLES:
        paths = folder/f"seen_{k}.png", folder/f"covered_{k}.png"
        if not all(p.is_file() for p in paths):
            return None
        seen = cv.imread(str(paths[0]), -1)
        cover = cv.imread(str(paths[1]), 0)
        if seen is None or seen.ndim != 3 or seen.shape[2] != 4 or cover is None or cover.shape != seen.shape[:2]:
            raise ValueError(f"{k} requires registered RGBA peel and cover")
        if seen.dtype == np.uint16:
            seen = (seen//257).astype("uint8")
        visible = seen[:, :, 3] > 127
        garment = np.zeros_like(visible)
        skin = np.zeros_like(visible)
        opening = np.zeros_like(visible)
        registered = np.zeros_like(visible)
        inserts = np.zeros_like(visible)
        parts = set(row.get("take_off", {}).get("parts", {})) - SKIN - {row["id"]}
        inside = np.zeros_like(visible)
        limb = np.zeros_like(visible)
        for path in label_files(folder, row, k):
            label = cv.imread(str(path), 0)
            if label is None or label.shape != visible.shape:
                raise ValueError(f"{k} misregistered {path.stem} label")
            if path.stem in ARM:
                limb |= label > 127
            if path.stem == "lining":
                inside |= label > 127
            if path.stem in parts and path.parent.parent.parent.name == "00-dressed":
                inserts |= label > 127
            if path.stem == row["id"] and path.parent.parent.parent.name == "00-dressed":
                registered |= label > 127
            if path.parent.parent.parent != folder.parent/row["_before"]:
                continue
            if path.stem in SKIN:
                skin |= label > 127
                if path.stem in {"face", "neck"}:
                    opening |= label > 127
            else:
                garment |= label > 127
        # Peel sometimes removes the forearm together with a rolled sleeve.
        visible &= ~skin | garment
        trim = garment_trim(seen, registered & visible, opening, row)
        if inserts.any():
            sheet = item_profile.sheet(folder, k)
            if sheet is not None:
                seen = seen.copy()
                seen[inserts, :3] = sheet[inserts]
                seen[inserts, 3] = 255
                trim = inserts if trim is None else trim | inserts
        if trim is not None and trim.any():
            row.setdefault("_trim", {})[k] = seen, trim
        collar = item_profile.neck_band(row) or "neck" in (row.get("openings") or ())
        visible = neckline(seen[:, :, :3], visible, opening, collar)
        if k == "000" and "lining" in row.get("take_off", {}).get("parts", {}):
            inside |= lining(visible)
        visible = tidy(visible, registered, inside)
        if (inside & visible).any():
            row.setdefault("_inside", {})[k] = cv.boundingRect((inside & visible).astype("uint8"))
        if not visible.any():
            return None
        covered = (cover > 127) & ~opening
        if limb.any():
            visible, covered, crossed = limb_cover(visible, covered, limb)
            if crossed.any():
                row.setdefault("_crossings", {})[k] = crossed
        if k == "000" and registered.any():
            row["_front_hem"] = registered
        for layer in row.get("_outer", ()):
            mask = item_profile.mask_at(overhang(folder, layer, k))
            if mask is not None and mask.any():
                row.setdefault("_overhang", {}).setdefault(k, []).append(mask)
        hand = item_profile.mask_at(item_profile.labels(folder, k)/"hand.png")
        if hand is not None and hand.any():
            row.setdefault("_hands", {})[k] = hand
        sources[k] = seen[:, :, :3].copy(), visible, covered
    item_profile.registered(folder, row, sources)
    return sources


def gaps(visible, covered):
    """Require surrounding cloth on opposite sides. Preserve unmarked openings."""
    inside = np.zeros_like(visible)
    for axis in (0, 1):
        line = np.moveaxis(visible, axis, 0)
        span = np.maximum.accumulate(line) & np.maximum.accumulate(line[::-1])[::-1]
        inside |= np.moveaxis(span, 0, axis)
    missing = inside & covered & ~visible
    # Suppress slivers only in proposed additions. Thin visible collars survive.
    return cv.morphologyEx(missing.astype("uint8"), cv.MORPH_OPEN,
                           cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))).astype(bool)


def extend(rgb, visible):
    """Extend edge colours through transparent pixels for interpolation and context."""
    _, labels = cv.distanceTransformWithLabels((~visible).astype("uint8"), cv.DIST_L2, 5,
                                               labelType=cv.DIST_LABEL_PIXEL)
    return rgb[visible][labels-1]


def material_fill(local, visible, mask, result):
    """Keep the edit's detail and bring each inserted patch to its rim tone."""
    count, labels = cv.connectedComponents(mask.astype("uint8"))
    output = result.copy()
    corrected = 0
    for i in range(1, count):
        region = labels == i
        rim = visible & (cv.dilate(region.astype("uint8"), np.ones((7, 7), np.uint8)) > 0)
        if not rim.any():
            continue
        difference = np.median(result[region], 0) - np.median(local[rim], 0)
        if np.max(np.abs(difference)) > 12:
            corrected += 1
            output[region] = np.clip(result[region]-difference, 0, 255)
    return output, corrected


def boundary_score(local, visible, mask, proposal):
    """Find drawn lines that point into the gap, in sheet coordinates."""
    depth = cv.distanceTransform((~visible).astype("uint8"), cv.DIST_L2, 5)
    near = cv.distanceTransform((~mask).astype("uint8"), cv.DIST_L2, 5)
    outside = visible & (near <= 4)
    inside = mask & (depth <= 4)
    if not outside.any() or not inside.any():
        raise ValueError("No visible cloth at the mask boundary")
    # Ignore lines running *along* the boundary. Detect continuations on
    # the inserted side alone so a paste edge cannot register as a seam.
    ends = np.zeros(mask.shape, np.uint8)
    grey = cv.cvtColor(extend(local, visible), cv.COLOR_BGR2GRAY)
    segments = cv.createLineSegmentDetector().detect(grey)[0]
    if segments is not None:
        for a, b in segments.reshape(-1, 2, 2):
            length = np.linalg.norm(b-a)
            if length < 8:
                continue
            steps = np.arange(-4, length+5)
            path = a+(b-a)*steps[:, None]/length
            x, y = np.rint(path.clip(0, np.array(mask.shape[::-1])-1)).astype(int).T
            for coords in (np.arange(len(x)), np.arange(len(x))[::-1]):
                hit = mask[y[coords], x[coords]]
                starts = visible[y[coords], x[coords]]
                # Require several samples of real line leading to a gap.
                for i in np.flatnonzero(hit[1:] & ~hit[:-1])+1:
                    if i >= 6 and starts[i-6:i].all():
                        ends[y[coords[i]], x[coords[i]]] = 1
    lines = inside & (cv.Canny(extend(proposal, mask), 30, 70) > 0)
    distance = cv.distanceTransform((~lines).astype("uint8"), cv.DIST_L2, 5)
    broken = int(((ends > 0) & (distance > 3)).sum())
    # Pair adjacent edge samples rather than comparing two different
    # mixtures of dark seams and light cloth.
    edge = mask & (depth <= 1.5)
    # Include local high-contrast breaks as well as median illumination.
    diff = np.abs(extend(local, visible)[edge].astype(float)-proposal[edge])
    tone, peak = np.percentile(diff, (50, 95))

    def warmth(pixels):
        b, g, r = pixels.astype(float).T
        return np.minimum(r-g, (r-b)*.6)
    skin = int((warmth(proposal[mask]) > max(15, np.percentile(warmth(local[outside]), 98)+7)).sum())
    loss = 40*broken/max(1, int(ends.sum())) + tone + peak + min(150, skin/5)
    return dict(missed=broken, ends=int(ends.sum()), skin=skin, tone=float(tone), peak=float(peak), loss=float(loss))


def share_pocket(frames, sources, patches, scores):
    """Share the winning patch only across a symmetric band in the front."""
    if not {"090", "270"} <= patches.keys() or "000" not in sources:
        return
    lead, other = sorted(("090", "270"), key=lambda k: scores[k]["loss"])
    front = sources["000"][1]
    x, _, w, _ = cv.boundingRect(front.astype("uint8"))
    band = front[(patches[lead] | patches[other]).any(1), x:x+w]
    if not band.any() or (band & band[:, ::-1]).sum() < .76*(band | band[:, ::-1]).sum():
        return
    # Match the two registered profiles in sheet space without scaling.
    a, b = patches[lead], patches[other]
    offset = round(np.nonzero(a)[1].mean()+np.nonzero(b)[1].mean()) + 1 - a.shape[1]
    src, dst = frames[lead][:, ::-1], frames[other]
    transform = np.float32([[1, 0, offset], [0, 1, 0]])

    def reflect(image):
        return cv.warpAffine(image, transform, a.shape[::-1], flags=cv.INTER_NEAREST)

    common = b & (reflect(a[:, ::-1].astype("uint8")) > 0)
    if common.sum() >= .75*max(a.sum(), b.sum()):
        donor = reflect(src)
        take = b & (donor[:, :, 3] > 127)
        dst[take, :3] = donor[take, :3]
        scores[other]["mirrored_from"] = lead
        return other, common


def match_rim(image, visible, mask):
    """Diffuse only a low-frequency colour offset from the contact inwards."""
    # Pair each edge texel with its nearest visible neighbour. Limit the
    # influence of dark ink where a seam crosses the edge.
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    box = np.s_[max(0, y-4):y+h+4, max(0, x-4):x+w+4]
    cloth, gap, rgb = visible[box], mask[box], image[box][:, :, :3]
    if not cloth.any():
        return
    distance = cv.distanceTransform((~cloth).astype("uint8"), cv.DIST_L2, 5)
    edge = gap & (distance <= 2)
    if not edge.any():
        return
    residual = np.zeros(rgb.shape, np.float32)
    residual[edge] = (extend(rgb, cloth)[edge].astype(float)-rgb[edge]).clip(-42, 42)
    # Each wider kernel carries changes further from the rim. Normalising
    # by the sampled area excludes transparent openings and missing cloth.
    offset = np.zeros_like(residual)
    for radius in (64, 32, 16, 8):
        def smooth(a):
            return cv.GaussianBlur(a, (0, 0), radius, borderType=cv.BORDER_CONSTANT)
        field = smooth(residual)/np.maximum(smooth(edge.astype("float32")), 1.e-8)[:, :, None]
        mix = np.clip(2-distance/radius, 0, 1)
        offset += (field-offset)*mix[:, :, None]
    rgb[gap] = np.rint(rgb[gap]+offset[gap]).clip(0, 255)


def hand_light(image, support, hole, hand):
    """Remove the connected cast shadow using the unshadowed panel as a light reference."""
    seed = hand & hole & support
    if not seed.any():
        return
    x, y, w, h = cv.boundingRect(seed.astype("uint8"))
    radius = max(8, min(w, h))
    box = np.s_[max(0, y-radius):y+h+radius*2, max(0, x-2*radius):x+w+2*radius]
    cloth, seed, rgb = support[box], seed[box], image[box]
    distance = cv.distanceTransform((~seed).astype("uint8"), cv.DIST_L2, 5)
    # A cast shadow can extend farther below the fingertips than to either side.
    below = np.maximum(np.arange(len(seed))-np.where(seed)[0].max(), 0)[:, None]
    distance = np.sqrt(np.maximum(distance**2 - .65*below**2, 0))
    sample = cloth & (distance > .6*radius) & (distance < 1.5*radius)
    if not sample.any():
        return
    light = cv.cvtColor(rgb, cv.COLOR_BGR2GRAY).astype("float32")
    level = np.percentile(light[sample], 65)
    near = distance < .09*radius
    shade = cloth & (distance < 1.25*radius) & (cv.medianBlur(light, 5) < .88*level)
    _, group = cv.connectedComponents((near | shade).astype("uint8"))
    area = cloth & (near | (shade & np.isin(group, np.unique(group[near]))))
    outside = cloth & ~area
    if not outside.any():
        return
    def blur(field):
        return cv.GaussianBlur(field.astype("float32"), (0, 0), radius*.4)
    ref = blur(rgb*outside[:, :, None])/np.maximum(blur(outside), .001)[:, :, None]
    ref = np.maximum(ref, np.median(rgb[sample], axis=0)*.92)
    detail = rgb.astype("float32")-cv.GaussianBlur(rgb, (0, 0), 2)
    feather = cv.GaussianBlur(area.astype("float32"), (0, 0), max(1., radius*.12))
    weight = np.clip(feather*1.5, 0, 1)*cloth*np.clip(1.5-distance/radius, 0, 1)
    lifted = np.maximum(ref + detail*.45, rgb)
    # The old occluder outline must not survive as a ring of sharp ink.
    seam = cv.morphologyEx(seed.astype("uint8"), cv.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
    blend = cv.GaussianBlur(seam.astype("float32"), (0, 0), 2)[:, :, None]
    lifted += blend*(cv.GaussianBlur(lifted, (0, 0), 4)-lifted)
    rgb[:] = np.clip(rgb + weight[:, :, None]*(lifted-rgb), 0, 255)


def complete_leg(visible, covered):
    """Connect both waistband edges across the arm without filling the crotch."""
    points = cv.findNonZero(visible.astype("uint8"))
    hull = np.zeros_like(visible, np.uint8)
    cv.fillConvexPoly(hull, cv.convexHull(points), 1)
    top = np.flatnonzero(visible.any(1))
    upper = (hull > 0) & ~visible & (np.arange(len(visible))[:, None] < np.mean(top))
    _, regions = cv.connectedComponents(upper.astype("uint8"))
    # Reject outside slivers that merely touch a hand at the hip.
    touched = regions[covered & upper]
    large = np.flatnonzero(np.bincount(touched) > .01*visible.sum())
    return upper & np.isin(regions, large)


def finish_hem(image, support):
    """Continue each leg down to its corners where a shoe cut into the hem."""
    n, ids, stats, _ = cv.connectedComponentsWithStats(support.astype("uint8"))
    for index in range(1, n):
        x, y, w, h, count = stats[index]
        if count < .1*support.sum():
            continue
        bottom = y+h
        foot = ids[bottom-max(2, h//8):bottom, x:x+w] == index
        ends = foot.shape[0]-foot[::-1].argmax(0)
        full = foot.any(0) & (ends > .2*len(foot))
        cols = np.flatnonzero(full)
        for run in np.split(cols, np.where(np.diff(cols) > 1)[0]+1):
            if len(run) < 6:
                continue
            left, right = run[:len(run)//2], run[len(run)//2:]
            i, j = left[ends[left].argmax()], right[ends[right].argmax()]
            if j-i < len(run)*.35:
                continue
            for col in range(i, j):
                old = ends[col]
                new = round(ends[i]+(ends[j]-ends[i])*(col-i)/(j-i))
                if new <= old or old < 2:
                    continue
                start = bottom-len(foot)
                # Extend the fabric, then restore the dark edge at the hem.
                target = image[start:start+new, x+col]
                target[old:new] = target[old-1]
                target[old-1:new-1] = target[old-2-np.arange(new-old)%(old-1)]
                support[start+old:start+new, x+col] = True


def hanging_shadow(frame, cover):
    """Recover the light profile across a hanging edge, retaining fold detail."""
    alpha = frame[:, :, 3] > 127
    h, w = alpha.shape
    if cover.shape != alpha.shape:
        raise ValueError("Cover and cloth need the same camera")
    # Measure in the local coordinates of the occluder's hem. Avoid vertical
    # edges and short unsupported fragments at the sides of the garment.
    reach = max(6, round(.09*h))
    bottom = h-cover[::-1].argmax(0)
    cols = np.flatnonzero(cover.any(0) & alpha[np.minimum(bottom, h-1), np.arange(w)]
                          & (bottom >= reach) & (bottom < h-reach))
    if len(cols) < max(6, alpha.any(0).sum()*.15):
        return
    median = np.median(bottom[cols])
    cols = cols[abs(bottom[cols]-median) < reach*.35]
    if len(cols) < 6:
        return
    x = np.arange(max(0, cols.min()-2*reach), min(w, cols.max()+2*reach+1))
    edge = np.interp(x, cols, bottom[cols]).round().astype(int)
    dy = np.arange(-reach//2, reach+1)
    y = edge[None, :] + dy[:, None]
    valid = alpha[y, x]
    pixels = frame[y, x, :3].astype(float)
    light = pixels.mean(2)
    good = valid.sum(1) > len(cols)*.4
    if not good[-reach//5:].all() or not good[:reach//6].any():
        return
    profile = np.array([np.median(line[m]) if ok else 0 for line, m, ok in zip(light, valid, good)])
    profile = np.interp(dy, dy[good], profile[good])
    before = np.median(profile[:reach//6])
    after = np.median(profile[-reach//5:])
    near = abs(dy) <= reach*.32
    if np.percentile(profile[near], 8) > .86*after:
        return
    # A cast shadow darkens lightness across the panel. Lift the common
    # component only. All three channels get the same offset.
    trend = np.interp(dy, [dy[0], 0, dy[-1]], [before, .5*(before+after), after])
    lift = np.clip(trend-profile, 0, .95*max(before, after))
    lift = cv.GaussianBlur(lift[None], (0, 1), .5)[0]
    lift *= np.clip(np.minimum(dy-dy[0], dy[-1]-dy)/(reach*.15), 0, 1)
    weight = np.clip(1-np.maximum(cols[0]-x, x-cols[-1])/reach+.65, 0, 1)
    # Limit the low-frequency lift by the same panel on either side of
    # the shadow, retaining the original fine texture and colour.
    smooth = max(2, reach*.07)
    def mean(a):
        return cv.GaussianBlur(a.astype(float), (0, 1), smooth)
    local = mean(light*valid)/np.maximum(mean(valid), .01)
    side = np.maximum(local[:reach//6].mean(0), local[-reach//5:].mean(0))
    ceiling = np.minimum(trend[:, None]*1.07, side[None, :])
    change = np.rint(np.minimum(lift[:, None], np.maximum(0, ceiling-local))*weight*valid)
    frame[y, x, :3] = np.clip(pixels+change[:, :, None], 0, 255)
    # The ink can lie just below the peeled edge. Interpolate along the
    # fall of the cloth only where both ends belong to this same panel.
    pen = max(1, round(.0025*h))
    offset = np.arange(-pen, 3*pen+1)
    lines = edge[None, :]+offset[:, None]
    keep = alpha[lines, x].all(0) & np.isin(x, cols)
    start, end = frame[lines[[0, -1]], x, :3].astype(float)
    for j, t in enumerate(np.linspace(0, 1, len(lines))[1:-1], 1):
        mix = (1-t)*start[keep]+t*end[keep]
        frame[lines[j, keep], x[keep], :3] = np.floor(mix+.5)


def waistband_gaps(frame):
    """Find empty spans or opaque backdrop blocks between the two waist seams."""
    mask = frame[:, :, 3] > 127
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    result = np.zeros_like(mask)
    if min(w, h) < 16:
        return result
    top = mask[:, x:x+w].argmax(0)
    good = top[(top >= y) & (top < y+.1*h)]
    if not len(good):
        return result
    start = int(np.median(good))
    band = np.s_[start:min(y+round(.24*h), len(frame)), x:x+w]
    support = mask[band]
    inside = np.maximum.accumulate(support, 1) & np.maximum.accumulate(support[:, ::-1], 1)[:, ::-1]
    colour = frame[band][:, :, :3]
    gaps = inside & ~support
    if support.any() and np.median(colour[support]) < 210:
        white = inside & (colour.min(2) > 238)
        _, labels, stats, _ = cv.connectedComponentsWithStats(white.astype("uint8"))
        for i, (_, _, width, height, area) in enumerate(stats[1:], 1):
            if min(width, height) >= 4 and area > .75*width*height:
                gaps |= labels == i
    result[band] = gaps
    return result


def mend_waist(frame):
    gaps = waistband_gaps(frame)
    if gaps.any():
        # Extend the nearest true cloth colour before inpainting so the empty
        # area cannot bleed backdrop colours into either side of the seam.
        donors = (frame[:, :, 3] > 127) & ~gaps
        if not donors.any():
            return
        _, nearest = cv.distanceTransformWithLabels((~donors).astype("uint8"), cv.DIST_L2, 5,
                                                     labelType=cv.DIST_LABEL_PIXEL)
        filled = frame[:, :, :3][donors][nearest-1]
        clean = cv.inpaint(filled, gaps.astype("uint8"), 4, cv.INPAINT_TELEA)
        frame[gaps, :3] = clean[gaps]
        frame[gaps, 3] = 255


def level_waist(frame):
    """Align the waistband between its two side seams, preserving the loops."""
    mask = frame[:, :, 3] > 127
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    reach = round(.08*h)
    if reach < 6 or y+2*reach >= len(frame):
        return
    top = mask.argmax(0)
    cols = np.flatnonzero(mask[y+reach] & (top < y+reach))
    if len(cols) < w*.45:
        return
    # A leather strip inside the opening has a different chroma from the
    # garment below. Measure its common bottom before aligning the top edge.
    rows = top[cols]+np.arange(reach)[:, None]
    slab = frame[rows, cols, :3].astype(float)
    warmth = slab[:, :, 2]-slab[:, :, 0]
    signal = np.median(warmth, axis=1)
    excess = signal-np.median(signal[-reach//4:])
    pocket = np.flatnonzero(excess > 5)
    trim = 0
    if len(pocket) > reach*.14 and pocket[-1] < .72*reach:
        trim = int(pocket[-1]+2)
    level = int(np.median(top[cols]))+trim
    stop = y+2*reach
    for col in np.flatnonzero(mask[y:stop].any(0)):
        start = top[col]+trim
        if start >= stop:
            continue
        if top[col] >= y+reach:
            continue
        strip = frame[start:stop, col:col+1]
        frame[level:stop, col] = cv.resize(strip, (1, stop-level))[:, 0]
        frame[y:level, col] = 0


def level_cuffs(frames, front):
    """Use the exposed front corners for the drop, leaving both legs separate."""
    if front is None or not front.any():
        return
    ends = len(front)-front[::-1].argmax(0)
    target = int(np.percentile(ends[front.any(0)], 95))
    for frame in frames.values():
        alpha = frame[:, :, 3] > 127
        y, x = np.where(alpha)
        reach = round(.1*np.ptp(y))
        if reach < 4 or abs(y.max()+1-target) >= reach:
            continue
        # Above the shoe notch both legs have their full width. Keep that
        # cross section down to the hem, without joining the legs.
        bottom = y.max()+1
        start = min(target, bottom)-reach
        if start < 0:
            continue
        span = alpha[start:bottom]
        widths = span.sum(1)
        broad = np.flatnonzero(widths >= .94*widths.max())
        last = broad[-1]
        cut = min(start+last, target-1)
        if cut <= start or not alpha[cut].any():
            continue
        data = frame[cut:bottom].copy()
        frame[cut:bottom] = 0
        for col in np.flatnonzero(alpha[cut]):
            stop = np.count_nonzero(np.logical_and.accumulate(span[cut-start:, col]))
            frame[cut:target, col] = cv.resize(data[:stop, col:col+1],
                                               (1, target-cut))[:, 0]


def restore(sources, row, paint):
    frames, notes = {}, []
    patches, scores, boxes = {}, {}, {}
    inventory = row.get("take_off", {}).get("parts", {})
    parts = [value for key, value in inventory.items() if key not in SKIN]
    instruction = f"Continue the neighbouring material of {row['name']}. " + ", ".join(map(str, parts))
    over_shoe = item_profile.legs(row) and row.get("_covered_by_foot")
    for k, (rgb, visible, covered) in sources.items():
        missing = gaps(visible, covered)
        if over_shoe and k in item_profile.SIDES:
            missing |= complete_leg(visible, covered)
            # Include residual skin and the contact line bordering the gap.
            rim = cv.dilate(missing.astype("uint8"), np.ones((9, 9), np.uint8)) > 0
            missing |= visible & rim
            visible = visible & ~missing
        support = visible | missing
        crossing = k in row.get("_crossings", {})
        if crossing:
            area = panel_gap(rgb, visible, missing, row["_crossings"][k])
            if k in row.get("_observed", {}):
                area &= ~row["_observed"][k]
            if not (visible & ~area).any():
                raise ValueError(f"{k} has no panel context outside the crossing")
            missing |= area
            support |= area
            visible = visible & ~area
        image = rgb.copy()
        if missing.any():
            x, y, w, h = cv.boundingRect(support.astype("uint8"))
            box = np.s_[y:y+h, x:x+w]
            local = extend(rgb[box], visible[box])
            if not over_shoe:
                local[~support[box]] = 230
            mask = missing[box]
            if not crossing and mask.sum() < .006 * visible.sum():
                result = cv.inpaint(local, mask.astype("uint8"), 3, cv.INPAINT_TELEA)
            else:
                words = instruction
                if crossing:
                    words = f"{row.get('material', row['name'])} falling straight. Continue the pocket, belt and seam lines of image two only where they enter this gap."
                    local[mask] = np.median(local[visible[box]], axis=0)
                    options = [paint(k, local, mask, words, attempt) for attempt in range(2)]
                    metrics = [boundary_score(local, visible[box], mask, option) for option in options]
                    chosen = min(range(2), key=lambda i: metrics[i]["loss"])
                    patches[k], boxes[k] = missing, box
                    scores[k] = dict(chosen=chosen, loss=metrics[chosen]["loss"], candidates=metrics)
                    result = options[chosen]
                else:
                    result = paint(k, local, mask, words)
                    result, count = material_fill(local, visible[box], mask, result)
                    if count:
                        notes.append(f"View {k} matched the patch to the neighbouring material.")
            image[missing] = result[mask, :3]
        # Fill one-pixel gaps between mask boundaries locally, never with
        # a second edit. Leave the actual silhouette and open front alone.
        edge = covered.copy()
        if k in row.get("_crossings", {}) or item_profile.legs(row):
            edge |= cv.dilate(missing.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
        residual = (edge & ~support) & (cv.morphologyEx(
            support.astype("uint8"), cv.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0)
        if residual.any():
            image[residual] = extend(image, support)[residual]
            support |= residual
        if item_profile.legs(row) and missing.any():
            match_rim(image, visible, support & ~visible)
        unresolved = int((covered & ~support).sum())
        if unresolved > .006 * visible.sum():
            notes.append(f"View {k} has {unresolved} covered pixels outside the supported spans.")
        if k in row.get("_limits", {}):
            # Remove far-leg remnants from the peel only on measured rows.
            left, right = item_profile.bounds(row["_observed"][k])
            x = np.arange(support.shape[1])
            support &= (~row["_limits"][k][:, None] | ((x >= left[:, None]) & (x < right[:, None])))
        if k in row.get("_hands", {}):
            hand_light(image, support, missing, row["_hands"][k])
        if item_profile.legs(row) and k in item_profile.SIDES:
            # Ignore narrow peeled remnants above the first broad waistband row.
            spans = support.sum(1)
            start = np.argmax(spans >= .45*spans.max())
            support[:start] = False
            support |= row.get("_observed", {}).get(k, False)
            _, components, stats, _ = cv.connectedComponentsWithStats(support.astype("uint8"))
            support &= stats[components, cv.CC_STAT_AREA] >= max(2, .001*support.sum())
        if over_shoe and k not in item_profile.SIDES:
            finish_hem(image, support)
        image[~support] = 0
        frames[k] = np.dstack([image, support.astype("uint8")*255])
    mirror = share_pocket(frames, sources, patches, scores)
    row["_scores"] = scores
    for k, mask in patches.items():
        visible = sources[k][1] & ~mask
        patch = mirror[1] if mirror and mirror[0] == k else mask
        match_rim(frames[k], ~patch & (frames[k][:, :, 3] > 127), patch)
        box = boxes[k]
        final = boundary_score(sources[k][0][box], visible[box], mask[box], frames[k][box][:, :, :3])
        scores[k]["final"] = final
        if final["missed"] or final["skin"] or final["tone"] > 12:
            notes.append(f"View {k} missed {final['missed']} of {final['ends']} seam ends "
                         f"with {final['skin']} warm pixels and a border tone gap of {final['tone']:.1f}.")
    for k, masks in row.get("_overhang", {}).items():
        for mask in masks:
            hanging_shadow(frames[k], mask)
    if over_shoe:
        level_cuffs(frames, row.get("_front_hem"))
        for frame in frames.values():
            level_waist(frame)
    if item_profile.legs(row):
        for frame in frames.values():
            mend_waist(frame)
    for k, (source, trim) in row.get("_trim", {}).items():
        keep_trim(frames[k], source, trim)
    return frames, notes


def enlarge(image, scale, size, smooth=False):
    """Fit a smooth implicit contour in sheet space, then sample at output size."""
    mask = image[:, :, 3] > 127
    x, y, w, h = cv.boundingRect(mask.astype("uint8"))
    pad = 2
    cut = np.pad(image[y:y+h, x:x+w], ((pad, pad), (pad, pad), (0, 0)))
    alpha = (cut[:, :, 3] > 127).astype("uint8")
    shape = (round(scale*w), round(scale*h))
    # A signed distance field smooths stair steps without merging distinct
    # components. Clamp its sign at pixel centres to keep thin lines and slits.
    field = cv.distanceTransform(alpha, cv.DIST_L2, 5) - cv.distanceTransform(1-alpha, cv.DIST_L2, 5)
    curve = cv.GaussianBlur(field, (5, 5), .85)
    if not smooth:
        curve = np.where(alpha, np.maximum(curve, .25), np.minimum(curve, -.25))
    rgb = extend(cut[:, :, :3], alpha > 0)
    out = np.zeros((size, size, 4), np.uint8)
    left, top = (size-shape[0])//2, (size-shape[1])//2
    transform = np.array([[scale, 0, left + (.5-pad)*scale-.5],
                          [0, scale, top + (.5-pad)*scale-.5]])
    out[:, :, :3] = cv.warpAffine(rgb, transform, (size, size), flags=cv.INTER_CUBIC)
    distance = cv.warpAffine(curve, transform, (size, size), borderMode=cv.BORDER_REPLICATE, flags=cv.INTER_LINEAR)
    out[:, :, 3] = np.clip(.5 + distance*scale, 0, 1)*255
    return out
