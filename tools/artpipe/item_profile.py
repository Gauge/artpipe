"""Registered sheet evidence for drawing and checking near silhouettes."""
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np

from six_steps import front_fitting  # noqa: F401  other item steps take it from here

ANGLES = ("000", "090", "180", "270")
SIDES = ("090", "270")


def hair_edge(sheet, label, *, preserve_crown=False):
    """Remove skin fringes connected to the hairline, keeping interior pigment."""
    if not label.any():
        return label
    b, g, r = cv.split(sheet.astype("int16"))
    warm = (r-b > 13) & (r-g > 5) & (g >= b-4)
    # Only apply the colour test when warm pixels are the exception.
    # Red and brown hair can share the skin's hue over the whole crown.
    if warm[label].mean() < .28:
        rim = cv.erode(label.astype("uint8"), np.ones((3, 3), np.uint8)) == 0
        _, groups = cv.connectedComponents((label & warm).astype("uint8"))
        touching = groups[rim & label & warm]
        cut = label & np.isin(groups, np.unique(touching))
        if preserve_crown:
            rows = np.flatnonzero(label.any(1))
            line = rows[0]+.33*np.ptp(rows)
            cut[:int(line)+1] = False
        label &= ~cut
    return label


def labels(folder, k):
    work = folder.parent/"_work"
    for root in (work, work/"auto/2-layers/_work"):
        path = root/"00-dressed/labels"/k
        if path.is_dir():
            return path
    return work/"00-dressed/labels"/k


SETTLED = {}        # marks without the things other marks name inside them, by path
KEPT = {"figure", "dummy", "arm", "forearm", "hand", "finger", "skin", "neck", "face", "head", "hair"}


TALL = 1000.        # widths are given for a figure this many pixels high


def unit(figure):
    """How many pixels one thousandth of the figure's height is: all widths follow the picture."""
    rows = np.flatnonzero(np.asarray(figure).any(1))
    return (rows[-1]+1-rows[0])/TALL if rows.size else 1.


def square(width, one=1.):
    """A square for morphology, `width` thousandths of the figure wide and never less than a pixel's surroundings."""
    side = 2*max(1, round((width-1)/2*one))+1
    return np.ones((side, side), np.uint8)


def settle_marks(directory, rows):
    """A mark that lies wholly in a larger one names a thing of its own: the larger one gives it up.

    A finder often marks a glove together with the cuff over it, or a belt together with its
    pouch. `rows` are the layers {id: row}. What is no layer itself, like a cuff, stays with the
    smallest layer that holds it. Every later reading of these marks gets the settled ones."""
    directory = Path(os.path.abspath(directory))
    for key in [key for key in SETTLED if Path(key).parent == directory]:
        del SETTLED[key]
    raw = {p.stem: m for p in sorted(directory.glob("*.png")) if (m := mask_at(p, raw=True)) is not None and m.any()}
    parts = {part: key for key, row in rows.items() for part in row.get("take_off", {}).get("parts", {}) if part not in rows}
    shapes = {m.shape for m in raw.values()}
    if len(shapes) != 1:
        return []
    settled, said = {k: m.copy() for k, m in raw.items()}, []
    one = unit(raw["figure"] if "figure" in raw else np.any(list(raw.values()), axis=0))
    inside = lambda small, big: small.sum() <= .8*big.sum() and (small & big).sum() >= .9*small.sum()
    for name, small in raw.items():
        if name in KEPT:
            continue
        holders = [k for k in raw if k != name and k in rows and inside(small, raw[k])]
        mine = name if name in rows else parts.get(name)
        if mine is None and holders:
            mine = min(holders, key=lambda k: raw[k].sum())
        for k in holders:
            linked = rows[k].get("with") == mine or rows.get(mine, {}).get("with") == k
            if k == mine or parts.get(name) == k or linked:
                continue
            rest = settled[k] & ~small
            # The two outlines never agree to the pixel. What stays as a seam round the thing goes with it.
            near = cv.dilate(small.astype(np.uint8), square(9, one)) > 0
            firm = cv.dilate(cv.morphologyEx(rest.astype(np.uint8), cv.MORPH_OPEN, square(7, one)), square(3, one)) > 0
            settled[k] = rest & (firm | ~near)
            said.append((k, name))
    for k in {k for k, _ in said}:
        path = directory/f"{k}.png"
        SETTLED[str(path)] = path.stat().st_mtime_ns, settled[k]
    return said


def mask_at(path, raw=False):
    if not raw and SETTLED and (known := SETTLED.get(os.path.abspath(path))) is not None:
        try:
            if Path(path).stat().st_mtime_ns == known[0]:
                return known[1].copy()
        except FileNotFoundError:
            return None
    if path.exists():
        image = cv.imread(str(path), 0)
        if image is not None:
            return image > 127
    return None


def sheet_path(folder, k):
    path = folder.parents[1]/"1-sheet"/f"view_{k}.png"
    if not path.exists():
        path = labels(folder, k).parent.parent/f"{k}.png"
    return path


def sheet(folder, k):
    path = sheet_path(folder, k)
    return cv.imread(str(path)) if path.exists() else None


def legs(row):
    return row.get("_paired_lower") or {"waist","ankle"}.issubset(row.get("openings") or ())


def neck_band(row):
    return row.get("_neck_band") or (row.get("lies")=="round" and "neck" in (row.get("openings") or ()))


def bands_at(folder,row,angle):
    """Find peers by their layer form and signed support relation."""
    ids = row.get("_bands")
    if ids is None:
        try:
            ids = [r["id"] for r in inventory(folder).values() if r.get("form")=="band"]
        except (OSError,ValueError):
            ids = []
    return [labels(folder,angle)/f"{key}.png" for key in ids if key!=row["id"]]


def construction(folder,row):
    """Measure the construction properties needed by the drawing runner."""
    evidence = {}
    for angle in ANGLES:
        directory = labels(folder,angle)
        mask = mask_at(directory/f"{row['id']}.png")
        figure = mask_at(directory/"figure.png")
        if mask is not None and figure is not None and mask.any() and figure.any():
            evidence[angle] = mask,figure
    openings = set(row.get("openings") or ())
    form = row.get("form","object")
    neck = upper = lower = separated = plate = arm = False
    hand_cover = "wrist" in openings and form=="close"
    if "000" in evidence:
        front,figure = evidence["000"]
        x,top,w,h = cv.boundingRect(front.astype(np.uint8))
        bx,body_top,bw,body_h = cv.boundingRect(figure.astype(np.uint8))
        neck = (top<body_top+.38*body_h and top>body_top+.10*body_h
                and h<.13*body_h and abs(x+.5*w-bx-.5*bw)<.16*bw
                and form in ("object","band","close"))
        upper = top<body_top+.42*body_h and .18*body_h<=h<=.55*body_h
        arm = form in ("limb","close") and .27*body_h<=top-body_top and top+h<=body_top+.84*body_h
        before = row.get("_before")
        from_peel = mask_at(folder.parent/before/"labels/000"/f"{row['id']}.png") if before else None
        lower_mask = from_peel if from_peel is not None and from_peel.any() else front
        _,lt,lw,lh = cv.boundingRect(lower_mask.astype(np.uint8))
        lower = form=="object" and lt>body_top+.34*body_h and lt+lh>body_top+.70*body_h
        if lower:
            rows = lower_mask[round(lt+.58*lh):round(lt+.94*lh)]
            splits = []
            for line in rows:
                runs = np.split(np.flatnonzero(line),np.flatnonzero(np.diff(np.flatnonzero(line))>1)+1)
                splits.append(sum(len(run)>.12*lw for run in runs)>=2)
            separated = bool(splits) and np.mean(splits)>=.55
        hand = mask_at(labels(folder,"000")/"hand.png")
        if form=="close" and hand is not None and hand.any():
            near_hand = cv.dilate(hand.astype(np.uint8),np.ones((9,9),np.uint8))>0
            hand_cover |= (front&near_hand).sum()>=.30*front.sum()
        if form=="object" and row.get("binding")=="stiff" and row.get("lies")=="on" and not openings:
            sides = [cv.boundingRect(evidence[a][0].astype(np.uint8))[2] for a in SIDES if a in evidence]
            plate = bool(sides) and h<=.13*body_h and max(sides)<=.24*w
    height_shares = []
    if row.get("form")=="limb":
        for angle,(mask,figure) in evidence.items():
            _,top,_,h = cv.boundingRect(mask.astype(np.uint8))
            _,body_top,_,body_h = cv.boundingRect(figure.astype(np.uint8))
            if top>=body_top+.64*body_h and top+h>=body_top+.95*body_h:
                bottom = slice(body_top+round(.965*body_h),body_top+body_h)
                floor = mask[bottom]
                shorter = False
                for key in row.get("_foot_competitors",()):
                    other = mask_at(labels(folder,angle)/f"{key}.png")
                    if other is None or not other.any():
                        continue
                    _,_,_,other_h = cv.boundingRect(other.astype(np.uint8))
                    if other_h<=.67*h and (floor&other[bottom]).sum()>=.75*floor.sum():
                        shorter = True
                        break
                if shorter:
                    continue
                height_shares.append(h/body_h)
    foot = row.get("encloses_foot",len(height_shares)>=2)
    short = foot and bool(height_shares) and float(np.median(height_shares))<=.16
    horizontal = False
    if row.get("form")=="band" and "000" in evidence:
        front,_ = evidence["000"]
        widths = front.sum(0)
        columns = np.flatnonzero(widths>0)
        thickness = np.median(widths[columns])
        columns = columns[(widths[columns]>=.55*thickness)&(widths[columns]<=1.55*thickness)]
        if columns.size>=8:
            top = front[:,columns].argmax(0)
            bottom = len(front)-front[::-1,columns].argmax(0)-1
            middle = .5*(bottom+top)
            span = columns[-1]-columns[0]+1
            scatter = np.ptp(np.percentile(middle,[15,85]))
            horizontal = (span>=2.2*thickness and scatter<=.17*span
                          and np.median(widths[columns]/(bottom-top+1))>=.72)
    reverse = False
    if row.get("form","object")=="object" and "000" in evidence and "180" in evidence:
        front,figure = evidence["000"]
        rear,_ = evidence["180"]
        _,top,_,h = cv.boundingRect(front.astype(np.uint8))
        _,body_top,_,body_h = cv.boundingRect(figure.astype(np.uint8))
        panel = slice(round(top+.52*h),top+h)
        reverse = (top+h>=body_top+.58*body_h and rear.sum()<=.44*front.sum()
                   and rear[panel].sum()<=.25*front[panel].sum())
    return {"_encloses_foot":bool(foot),"_low_foot_opening":bool(short),
            "_rear_lining":bool("back" in openings if row.get("openings") is not None else row.get("open_back",reverse)),
            "_horizontal_band":bool(row.get("horizontal_band",horizontal)),
            "_neck_band":bool(neck and not openings),"_upper_panel":bool(upper),"_lower_panel":bool(lower),
            "_paired_lower":bool(separated),"_hand_cover":bool(hand_cover),"_front_plate":bool(plate),
            "_arm_cover":bool(arm or "wrist" in openings)}


def bounds(mask):
    return mask.argmax(1), mask.shape[1]-mask[:, ::-1].argmax(1)


def near(mask, image=None):
    """Follow the lower, nearer foot up from the split. Don't measure the merged crotch."""
    left, right = bounds(mask)
    split = []
    rows = np.flatnonzero(mask.any(1))
    for y in rows:
        runs = np.flatnonzero(np.diff(np.r_[False, mask[y], False])).reshape(-1, 2)
        runs = [(a, b) for a, b in runs if b-a > .14*(right[y]-left[y])]
        if len(runs) == 2 and runs[1][0]-runs[0][1] > 3:
            split.append((y, runs[0][1], runs[1][0]))
    valid = mask.any(1)
    if not split:
        return mask, valid
    s = np.array(split)
    s = s[s[:, 0] > np.mean(rows)]
    if len(s) < .12*len(rows):
        return mask, valid
    y, a, b = s.T
    centre = (left+right)/2
    keep_right = np.median(centre[rows[-5:]]) >= np.median((a+b)/2)
    # Between the crotch and the first separated row the dividing line is
    # inferred for drawing only. Never score widths against that interpolation.
    start = rows[0]
    x = np.interp(np.arange(len(mask)), np.r_[start, y], np.r_[centre[start], b if keep_right else a])
    valid[:y[-1]+1] = False
    valid[y] = True
    if image is not None:
        # Follow a continuous contrast edge upwards from a real gap. Stop at
        # the first occluder or loss of contrast, rather than extrapolating a width.
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("float32")
        diff = np.abs(gray[:, 4:]-gray[:, :-4])
        edge = int(x[y[0]])
        last = y[0]
        for i in range(y[0]-1, start-1, -1):
            lo, hi = max(2, edge-4), min(mask.shape[1]-2, edge+5)
            if hi <= lo:
                break
            scores = diff[i, lo-2:hi-2]
            best = int(scores.argmax())
            if scores[best] < 10 or not mask[i, lo+best]:
                break
            edge = lo+best
            x[i] = edge
            valid[i] = True
            last = i
        x[start:last] = np.linspace(centre[start], edge, last-start)
    xx = np.arange(mask.shape[1])
    part = mask & ((xx >= x[:, None]) if keep_right else (xx < x[:, None]))
    tail = np.arange(len(mask))[:, None] > y[-1]
    part |= tail & mask & ((xx > a[-1]) if keep_right else (xx < b[-1]))
    return part, valid


def registered(folder, row, sources):
    """Sheet detail wins over peeled pixels. Keep the covered waist from the peel."""
    for k, (rgb, visible, covered) in sources.items():
        label = mask_at(labels(folder, k)/f"{row['id']}.png")
        image = sheet(folder, k)
        if label is None or not label.any() or image is None:
            continue
        if legs(row):
            # Peeling footwear can leave the uncovered foot attached to the leg.
            ys = np.flatnonzero(label.any(1))
            # A short apron can hide one edge all the way to the knee.
            # Never use its hem as a cut through a continuous peeled leg.
            directory = labels(folder, k)
            # Only trim at the shaft when the footwear is OVER
            # the leg. Otherwise the actual hem belongs to the cloth.
            if row.get("_covered_by_foot"):
                for key in ("hand", "forearm", *row.get("_hand_layers",())):
                    hand = mask_at(directory/f"{key}.png")
                    if hand is None:
                        continue
                    label &= ~hand
                    covered |= hand & visible
                    visible &= ~hand
                label &= visible
                # Fade from the sheet into the peeled cloth on the
                # concealed side of the hem. Never continue hand colours.
                if label.any():
                    diff = (image.astype(np.float32)-rgb)*label[..., None]
                    weight = cv.GaussianBlur(label.astype(np.float32), (0, 0), 18)
                    delta = cv.GaussianBlur(diff, (0, 0), 18)/np.maximum(weight[..., None], .05)
                    rgb[visible] = np.clip(rgb[visible]+delta[visible], 0, 255)
                rgb[label] = image[label]
                # The removed cloth can leave a dark line just outside
                # the label. Correct only the masked seam along its hem.
                if label.any():
                    distance = cv.distanceTransform((~label).astype("uint8"), cv.DIST_L2, 5)
                    seam = visible & (distance > 0) & (distance < 18)
                    if seam.any():
                        _, idx = cv.distanceTransformWithLabels((~label).astype("uint8"), cv.DIST_L2, 5,
                                                                labelType=cv.DIST_LABEL_PIXEL)
                        edge = image[label][idx[seam]-1]
                        weight = np.clip(1-distance[seam, None]/18, 0, 1)
                        rgb[seam] = rgb[seam]*(1-weight)+edge*weight
                row.setdefault("_observed", {})[k] = label
                row.get("_crossings", {}).pop(k, None)
                continue
            first = np.minimum(label.argmax(0), ys[0]+int(.12*len(ys)))
            first[~label.any(0)] = ys[0]
            visible &= np.arange(len(label))[:, None] < first
            covered[ys[-1]+1:] = False
            if k in SIDES:
                both = label
                label, measured = near(both, image)
                row.setdefault("_limits", {})[k] = measured & (both != label).any(1)
            for name in ("hand", *row.get("_hand_layers",())):
                hand = mask_at(labels(folder, k)/f"{name}.png")
                if hand is not None:
                    covered |= hand
            row.get("_crossings", {}).pop(k, None)
        elif k not in SIDES:
            continue
        elif row.get("_outer"):
            # A peeled sleeve extends behind the edge of a bib or strap.
            # Do not project the outer layer's ink back onto the clean panel.
            edge = cv.erode(label.astype("uint8"), np.ones((7, 7), np.uint8)) == 0
            label &= ~(edge & visible)
        visible |= label
        rgb[label] = image[label]
        row.setdefault("_observed", {})[k] = label


def attachment(folder, row, paint):
    """A shared removal is not a silhouette. Preserve separately labelled faces."""
    frames, notes = {}, []
    for k in ANGLES:
        mask = mask_at(labels(folder, k)/f"{row['id']}.png")
        image = sheet(folder, k)
        if mask is not None and mask.any() and image is not None:
            frames[k] = np.dstack([image, mask.astype("uint8")*255])
            frames[k][~mask] = 0
    if "000" not in frames:
        return None
    front = frames["000"]
    x, y, w, h = cv.boundingRect(front[:, :, 3])
    patch = front[y:y+h, x:x+w]
    row["_guide"] = front
    if any(k in frames and cv.boundingRect(frames[k][:, :, 3])[2]*2 > w for k in SIDES):
        notes.append("A projected fitting face is wider than half its front. Do not infer thickness from that face.")
    for k in ANGLES:
        if k in frames:
            continue
        width = max(1, w//2) if k in SIDES else w
        area = cv.resize(patch[:, :, 3], (width, h)) > 127
        local = np.full((h, width, 3), 230, np.uint8)
        local[area] = np.median(patch[patch[:, :, 3] > 127, :3], axis=0)
        aspect = "thin side edge" if k in SIDES else "plain back"
        result = paint(k, local, area, f"Only the {aspect} of {row['name']} in picture two. Match its material.")
        # A masked edit can leave its white ground inside the guide outline.
        # For a dark fitting discard only bright pixels connected to that ground.
        if np.median(local[area]) < 180:
            ground = np.pad((~area | (result.min(2) > 222)).astype("uint8"), 1, constant_values=1)
            cv.floodFill(ground, None, (0, 0), 2)
            area &= ground[1:-1, 1:-1] != 2
        # Discard the white matte before resampling the generated silhouette.
        core = cv.erode(area.astype("uint8"), np.ones((3, 3), np.uint8)) > 0
        if core.any():
            _, indices = cv.distanceTransformWithLabels((~core).astype("uint8"), cv.DIST_L2, 5,
                                                         labelType=cv.DIST_LABEL_PIXEL)
            result = result[core][indices-1]
        row.setdefault("_generated", []).append(k)
        frame = np.zeros_like(front)
        u = (frame.shape[1]-width)//2 if k in SIDES else frame.shape[1]-x-w
        frame[y:y+h, u:u+width][area] = np.c_[result[area, :3], np.full(area.sum(), 255)]
        alpha = frame[:, :, 3]
        soft = cv.GaussianBlur(alpha, (5, 5), .8)
        alpha[alpha > 0] = np.maximum(128, soft[alpha > 0])
        frames[k] = frame
        notes.append(f"View {k} hidden. Estimated {aspect} and placement.")
    return frames, notes


def measure(mask, drawing, clear=None):
    """Compare row widths at sheet scale. Translation may change, scale never does."""
    y = np.flatnonzero(drawing.any(1))
    if not len(y):
        return dict(status="not measured", reason="empty drawing")
    height = int(y[-1]-y[0]+1)
    good = mask.any(1) & drawing.any(1)
    if clear is not None:
        good &= clear
    left, right = bounds(mask)
    a, b = bounds(drawing)
    good &= (left > 0) & (right < mask.shape[1])
    count = int(good.sum())
    data = dict(rows=count, height=height)
    if count*3 < height:
        return dict(data, status="not measured", reason="both edges visible on less than one third")
    shift = int(round(np.median((left+right-a-b)[good])/2))
    widths, placed = right-left, b-a
    bad = good & (100*abs(placed-widths) > 8*widths)
    data.update(shift=shift, off=int(bad.sum()))
    if bad.sum()*10 > height:
        n = int(np.flatnonzero(bad)[np.argsort((placed[bad]-widths[bad])/widths[bad])[bad.sum()//2]])
        return dict(data, status="fault", reason=(
            f"width differs by over 8% on {bad.sum()}/{height} rows, "
            f"row {n} sheet {widths[n]} px vs drawing {placed[n]} px (shift {shift:+} px)"))
    return dict(data, status="pass")


def exposed_rows(mask, directory, key):
    """Require ground or a labelled body termination at both ends of each row."""
    figure = mask_at(directory/"figure.png")
    left, right = bounds(mask)
    rows = np.arange(len(mask))
    valid = mask.any(1) & (left >= 1) & (right < mask.shape[1])
    # A few ink pixels may separate a label from the outside of the figure.
    # Always check intervening pixels for occluders, regardless of layer order.
    indices = np.clip(np.stack([left[:, None]-np.arange(1, 5),
                                right[:, None]+np.arange(4)], axis=1), 0, mask.shape[1]-1)
    def ends(layer):
        return layer[rows[:, None, None], indices]

    clear = ~ends(figure) if figure is not None else np.zeros_like(indices, bool)
    for path in directory.glob("*.png"):
        if path.stem in (key, "figure"):
            continue
        other = mask_at(path)
        if other is None or other.shape != mask.shape:
            continue
        contact = ends(other)
        if path.stem in ("neck", "wrist", "ankle", "hem"):
            clear |= contact
        else:
            valid &= ~contact.any((1, 2))
    return valid & clear.any(2).all(1)


def member(mask, angle, side="left"):
    """Select a single connected member for its whole height, including the toe."""
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    if count <= 2:
        return mask
    sizes = stats[1:, cv.CC_STAT_AREA]
    candidates = np.flatnonzero(sizes >= .35*sizes.max())+1
    if angle in SIDES:
        scores = stats[candidates, cv.CC_STAT_TOP]+stats[candidates, cv.CC_STAT_HEIGHT]
    else:
        scores = stats[candidates, cv.CC_STAT_LEFT]*(1 if (angle == "000") == (side == "left") else -1)
    return labels == candidates[scores.argmax()]


def corroborated(mask, placed, clear, opposite):
    """A severely shortened span needs a matching exposed span across the figure."""
    left, right = bounds(mask)
    a, b = bounds(placed)
    short = 10*(right-left) < 7*(b-a)
    if opposite is None or len(opposite[0]) != len(mask):
        return clear & ~short
    other, _, visible = opposite
    x, y = bounds(other)
    agrees = 100*abs((right-left)-(y-x)) <= 8*(right-left)
    return clear & (~short | (visible & agrees))


def inventory(folder):
    root = folder.parents[1]
    work = folder.parent/"_work"
    for path in (work/"layers.json", root/"character.json", root.parent/"six.json"):
        if path.exists():
            data = json.loads(path.read_text())
            layers = data if isinstance(data, list) else data.get("layers")
            if layers and all(isinstance(r, dict) and "id" in r for r in layers):
                return {r["id"]: r for r in layers}
    return {}


def widths(folder, row=None, frames=None):
    layers = inventory(folder)
    if row is None:
        row = layers.get(folder.name, {"id": folder.name})
    placement = folder/"_straight/placement.json"
    pose = json.loads(placement.read_text()) if placement.exists() else {}
    samples = {}
    depths = {}
    views, faults = {}, []
    front = 0
    outlines = {}
    isolation = folder/"_work"/"isolation.json"
    evidence = json.loads(isolation.read_text()) if isolation.is_file() else {}
    for k in ANGLES:
        record = evidence.get(k,{})
        if record.get("status")=="unseen":
            views[k] = dict(status="not measured",reason=record["reason"])
            continue
        drawing = folder/f"object_{k}.png"
        img = (cv.imread(str(drawing), -1) if drawing.exists() else None) if frames is None else frames.get(k)
        if img is None or img.ndim != 3 or img.shape[2] != 4:
            views[k] = dict(status="not measured", reason="no placed RGBA drawing")
            continue
        placed = img[:, :, 3] > np.iinfo(img.dtype).max//2
        _, _, w, h = cv.boundingRect(placed.astype("uint8"))
        if row.get("kind") == "hard":
            outline = hard_outline(folder, row, k, placed)
            if outline:
                outlines[k] = outline
        if k == "000":
            front = w
        directory = labels(folder, k)
        mask = mask_at(directory/f"{row['id']}.png")
        data = dict(status="not measured", reason="no registered sheet label")
        if mask is not None and mask.shape == placed.shape and mask.any():
            pair = row.get("pair") or (folder/"_straight").exists()
            clear = mask.any(1)
            if pair:
                side = pose.get("side", "left")
                original = mask
                mask, placed = member(mask, k, side), member(placed, k, side)
                if k in SIDES and np.array_equal(mask, original):
                    # If the opposite profile resolves separate members, the
                    # joined profile cannot establish one shaft and one foot.
                    other = labels(folder, "270" if k == "090" else "090")
                    opposite = mask_at(other/f"{row['id']}.png")
                    if opposite is not None and not np.array_equal(member(opposite, k), opposite):
                        clear[:] = False
                rects = pose.get("views", {}).get(k, {}).get("placed_rects_xywh", [])
                if k in SIDES and len(rects) == 1:
                    # A second partial impression beyond the placed member
                    # belongs to a different foot, even if their masks touch.
                    _, y, _, height = rects[0]
                    extent = np.flatnonzero(placed.any(1))
                    if len(extent) and (extent[0] < y-.08*height or extent[-1] > y+1.08*height):
                        clear[:] = False
            if k in SIDES and legs(row):
                mask, valid = near(mask, sheet(folder, k))
                clear &= valid
            clear &= exposed_rows(mask, directory, row["id"])
            if row.get("form") == "band":
                # A narrow glimpse beyond the arm cannot prove the far end.
                clear &= np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1).sum(1) == 2
            if pair:
                # A gap inside a paired silhouette can be a second limb.
                clear &= (np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1).sum(1) == 2)
            samples[k] = mask, placed, clear
        # A broad face can be visible on a corner-mounted fitting. An exact
        # traced projection supports that silhouette, not its physical depth.
        traced = mask is not None and mask.any() and np.array_equal(mask, placed)
        if (k in SIDES and not traced and not (folder/"_straight").exists()
                and row.get("kind") == "hard" and row.get("form", "object") == "object"
                and not row.get("pair") and 0 < front < .12*len(placed) and max(h, w) < .12*len(placed)
                and 2*w > front):
            depths[k] = f"{k} depth {w} px exceeds half the {front} px front without sheet support"
        views[k] = data
    for k, (mask, placed, clear) in samples.items():
        opposite = samples.get(f"{(int(k)+180)%360:03d}")
        clear = corroborated(mask, placed, clear, opposite)
        views[k] = measure(mask, placed, clear)
        if views[k]["status"] == "fault":
            faults.append(f"{k} {views[k]['reason']}")
    faults.extend(reason for k, reason in depths.items() if views[k]["status"] != "pass")
    fittings = fitting_widths(folder)
    for checks in (outlines, fittings):
        faults.extend(f"{k} {v['reason']}" for k, v in checks.items() if v["status"] == "fault")
    return dict(views=views, faults=faults, outlines=outlines, fittings=fittings)


def fitting_widths(folder):
    """Check the two drawings against physical dimensions at one scale."""
    line = folder/"line.json"
    info = json.loads(line.read_text()).get("fitting") if line.exists() else None
    if not isinstance(info, dict) or not info.get("height_mm"):
        return {}
    result = {}
    for angle, field in (("000", "width_mm"), ("090", "depth_mm")):
        path = folder/f"fitting_{angle}.png"
        if not path.exists() or not info.get(field):
            continue
        rgba = cv.imread(str(path), -1)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            result[angle] = dict(status="not measured", reason="no transparent fitting")
            continue
        _, _, w, h = cv.boundingRect((rgba[..., 3] > np.iinfo(rgba.dtype).max//2).astype("uint8"))
        expected = float(info[field])
        measured = w*float(info["height_mm"])/max(1, h)
        status = "fault" if abs(measured-expected) > .08*expected else "pass"
        result[angle] = dict(status=status, reason=(
            f"fitting width {measured:.1f} mm against {expected:.1f} mm in line.json"))
    return result


def view_scale(folder, angle):
    """Return registered sheet pixels per metre for a view, when supplied."""
    path = folder.parents[1]/"1-sheet/camera.json"
    if not path.is_file():
        return None
    camera = json.loads(path.read_text())
    view = camera.get("views",{}).get(str(int(angle)),{})
    scale = view.get("pixels_per_metre_at_ground")
    if not scale and camera.get("distance_m") and view.get("focal_pixels"):
        scale = view["focal_pixels"]/camera["distance_m"]
    return float(scale) if scale and scale>0 else None


def hard_outline(folder, row, angle, placed):
    """Only missing visible area is evidence. Completed surfaces may extend farther."""
    directory = labels(folder, angle)
    visible = mask_at(directory/f"{row['id']}.png")
    if visible is None:
        path = folder/f"seen_{angle}.png"
        image = cv.imread(str(path), -1) if path.exists() else None
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            return None
        visible = image[..., 3] > np.iinfo(image.dtype).max//2
    if visible.shape != placed.shape:
        return None
    if row.get("form") == "band":
        # Layers peeled together can share one label. Only its intersection
        # with the measured strip paths belongs to this particular band.
        path = folder/"line.json"
        data = json.loads(path.read_text()) if path.exists() else {}
        paths = data.get("paths", {}).get(angle, [])
        if paths:
            region = np.zeros(visible.shape, np.uint8)
            camera = folder.parents[1]/"1-sheet/camera.json"
            if camera.exists():
                c = json.loads(camera.read_text())
                scale = c["views"][str(int(angle))]["focal_pixels"]/c["distance_m"]/1000
                thickness = round(data.get("strip_width_mm", 1)*scale)
                for chain in paths:
                    cv.polylines(region, [np.int32(chain)], False, 1, max(1, thickness))
                visible &= region > 0
                # A label shared with a neighbour can graze just the end
                # of the path, with the whole actual band out of view.
                if visible.sum() < .05*region.sum():
                    return None
    if visible.sum() <= 100:
        return None
    # A stride can translate the near member, without changing its outline.
    if angle in SIDES and (row.get("pair") or (folder/"_straight").exists()):
        visible, placed = member(visible, angle), member(placed, angle)
        rows = visible.any(1) & placed.any(1)
        if rows.any():
            l, r = bounds(visible)
            a, b = bounds(placed)
            shift = int(round(np.median((l+r-a-b)[rows])/2))
            placed = cv.warpAffine(placed.astype("uint8"), np.float32([[1,0,shift],[0,1,0]]),
                                   placed.shape[::-1]).astype(bool)
    if visible.sum() <= 100:
        return None
    gap = cv.distanceTransform((~placed).astype("uint8"), cv.DIST_L2, 5)
    h = cv.boundingRect(visible.astype("uint8"))[3]
    miss = int((visible & (gap > max(2, .03*h))).sum())
    return dict(status="fault" if miss > .1*visible.sum() else "pass",
                reason=f"outline misses {miss}/{visible.sum()} seen pixels beyond the edge tolerance")
