"""Make registered tone masks from placed object drawings, without a card."""
import argparse
import json
from pathlib import Path
import re

import cv2 as cv
import numpy as np


MATERIALS = ("metal", "leather", "glass", "rubber", "cloth", "enamel", "ceramic", "wood", "hair", "skin")


def palette(row):
    """Use one vocabulary for all views, including those missing a fitting."""
    explicit = row.get("materials")
    if isinstance(explicit, (list, tuple)) and explicit and all(m in MATERIALS for m in explicit):
        return list(dict.fromkeys(explicit))
    declared = str(row.get("material") or "").strip().lower()
    if declared in MATERIALS:
        return [declared]
    primary = declared.split(" with ",1)[0]
    words = re.sub(r"\b(?:silver|gold|bronze|brass)[ -](?:grey|gray|tone|colou?red|blue|brown)\b", "", declared)
    textiles = r"cloth|wool|linen|fabric|cotton|silk|satin|velvet|canvas|woven"
    if re.search(r"\b("+textiles+r")\b", declared) and not re.search(
            r"plate|mail|leather|armou?r|steel|metal", declared):
        return ["cloth"]
    if "leather" in primary and not re.search(r"steel|metal|plate|armou?r", primary) and (
            row.get("form")=="band" or re.search(r"rivets?", words) or
            not re.search(r"steel|metal|iron|glass|rubber|cloth", declared)):
        return ["leather"]
    kinds = []
    for name, pattern in (
        ("metal", r"metal|iron|steel|silver|brass|gold|bronze|buckle|pendant|ring"),
        ("leather", r"leather|hide"),
        ("glass", r"glass|crystal"),
        ("rubber", r"rubber"),
        ("cloth", textiles),
        ("enamel", r"enamel|lacquer"),
        ("ceramic", r"ceramic|porcelain"),
        ("wood", r"wood|wooden"),
        ("hair", r"hair"),
        ("skin", r"skin"),
    ):
        if re.search(r"\b("+pattern+r")\b", words):
            kinds.append(name)
    if "ceramic" in kinds and "enamel" not in kinds and re.search(r"\b(band|stripe|trim)\b", words):
        kinds.append("enamel")
    if "ceramic" in kinds and "glass" in kinds:
        kinds.remove("ceramic")
        kinds.insert(0, "ceramic")
    if not kinds and not declared and row.get("_encloses_foot") and row.get("binding")!="stiff":
        return ["leather"]
    if not kinds:
        kinds.append("metal" if row.get("kind") == "hard" or row.get("binding") == "stiff" else "cloth")
    return kinds


def observe(folder, row, work):
    """Record independent material evidence once per front crop, never override inventory."""
    import hashlib
    import item_profile
    import vlm_client
    key = row["id"]
    front = item_profile.sheet(folder, "000")
    own = item_profile.mask_at(item_profile.labels(folder, "000")/f"{key}.png")
    if own is None or not own.any():
        path = folder/"object_000.png"
        placed = cv.imread(str(path), -1) if path.is_file() else None
        if placed is None or placed.ndim != 3 or placed.shape[2] != 4:
            raise ValueError("missing front label and placement")
        own = placed[:, :, 3] > 127
    if front is None:
        sheet_path = folder.parents[2]/"view_000.png"
        if sheet_path.exists():
            front = cv.imread(str(sheet_path))
    if front is None or own.shape != front.shape[:2] or not own.any():
        raise ValueError("missing or misregistered front view")
    x, y, w, h = cv.boundingRect(own.astype("uint8"))
    pad = max(5, int(.08*max(w, h)))
    photo = front[max(y-pad, 0):y+h+pad, max(x-pad, 0):x+w+pad]
    scale = 900/max(photo.shape[:2])
    photo = cv.resize(photo, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    prompt = (f"Only consider the {key.replace('_', ' ')} in this front crop. Which materials do you see, and where? "
              "Choose only from cloth, satin, velvet, leather, bare metal, painted metal, glass, rubber, wood, hair, skin. "
              "Distinguish surface colour from material. Ignore covering and adjacent items. "
              'Answer JSON only {"main":"material","parts":[{"material":"material","where":"visible part and location"}]}. '
              "Use the dominant material for main. Include hardware only if visible.")
    digest = hashlib.sha256(photo.tobytes()+prompt.encode()).hexdigest()
    record = work/"materials.json"
    if record.is_file():
        data = json.loads(record.read_text())
        if data.get("input") == digest:
            return data
    if not vlm_client.configured("vision"):
        raise ValueError("vision role unavailable")
    work.mkdir(parents=True, exist_ok=True)
    path = work/"material-front.png"
    if not cv.imwrite(str(path), photo):
        raise OSError(path)
    with vlm_client.use_role("vision", within=180):
        data = vlm_client.ask_json(prompt, [path], max_tokens=1100, seed=0)
    if not isinstance(data, dict):
        raise ValueError("invalid model reply")
    data["input"] = digest
    record.write_text(json.dumps(data, indent=2)+"\n")
    return data


VOCABULARY = ("cloth", "satin", "velvet", "leather", "bare metal", "painted metal",
              "glass", "rubber", "wood", "hair", "skin")


def family(name):
    if name in {"cloth", "velvet", "satin", "canvas"}:
        return "cloth"
    if name in {"bare metal", "painted metal", "metal"}:
        return "metal"
    if name in {"glass", "ceramic", "enamel", "rubber", "wood"}:
        return "hard and smooth"
    return name


def assessment(row, reply):
    """Keep the stated substrate even if a visual guess differs."""
    inventory = str(row.get("material") or "").lower()
    answer = reply.get("main") if isinstance(reply, dict) else None
    if answer not in VOCABULARY:
        return None
    kinds = palette(row)
    main = kinds[0]
    if main == "cloth":
        main = next((t for t in ("velvet", "satin") if t in inventory), main)
    if main == "metal":
        main = "painted metal" if "paint" in inventory else "bare metal"
    parts = reply.get("parts")
    seen = [dict(material=x["material"], where=x["where"][:160])
            for x in (parts if isinstance(parts, list) else []) if isinstance(x, dict)
            and x.get("material") in VOCABULARY and isinstance(x.get("where"), str)]
    return dict(declared=main, observed=answer, disagreement=bool(inventory and family(main) != family(answer)), parts=seen)


def buckle(image):
    """A brass or steel frame contrasts with a warm band on both sides."""
    visible = image[..., 3] >= 128
    x, y, w, h = cv.boundingRect(visible.astype("uint8"))
    if w < 2*h or h < 6:
        return None
    mask = visible[y:y+h, x:x+w]
    b, g, r = image[y:y+h, x:x+w, :3].astype("float32").transpose(2, 0, 1)
    centre = np.abs(np.arange(w)-w/2) < min(.25*w, h)
    wings = mask & ~centre
    if not wings.any() or np.median((r-g)[wings]) < 10:
        return None
    # Brass has more yellow than the adjacent reddish band, steel is
    # neutral. Require a substantial continuous central frame.
    yellow = (g-b > 8) & (g-b > .65*(r-g))
    neutral = (np.maximum.reduce((b,g,r))-np.minimum.reduce((b,g,r)) < 14) & (g > 50)
    ink = (yellow | neutral) & centre & mask
    if yellow[ink].sum() > neutral[ink].sum():
        ink &= yellow
    kernel = np.ones((3, 3), np.uint8)
    closed = cv.morphologyEx(ink.astype("uint8"), cv.MORPH_CLOSE, kernel)
    _, islands, stats, _ = cv.connectedComponentsWithStats(closed)
    out = np.zeros_like(visible)
    for i, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if (height > .37*h and width > .25*h and area > .035*h*h and
                abs(left+width/2-w/2) < .38*h and area < .26*mask.sum()):
            out[y:y+h, x:x+w] |= (islands == i) & mask
    return out if out.any() else None


def front_clasp(image):
    """An exposed clasp is a small bright, neutral component on the upper cloth."""
    mask = image[..., 3] > 127
    x, y, w, h = cv.boundingRect(mask.astype(np.uint8))
    if not mask.any():
        return None
    color = image[:, :, :3]
    lit = color.mean(2)
    bright = (lit > max(100, np.median(lit[mask])+45)) & (np.ptp(color, axis=2) < 40)
    _, labels, stats, _ = cv.connectedComponentsWithStats((mask & bright).astype(np.uint8))
    candidates = [i for i, (l, t, a, b, count) in enumerate(stats[1:], 1)
                  if y <= t < y+h*.35 and abs(l+a/2-x-w/2) < w*.12 and
                  .02*w < a < .32*w and 6 <= count < .03*mask.sum()]
    if not candidates:
        return None
    clasp = np.isin(labels, candidates)
    l, t, a, b = cv.boundingRect(clasp.astype("uint8"))
    if a < 2*b or a > 8*b or abs(l+a/2-x-w/2) > .07*w or clasp.sum() < .3*a*b:
        return None
    rim = cv.dilate(clasp.astype("uint8"), np.ones((2*b+1, 2*b+1), np.uint8))
    surround = mask & ~clasp & (rim > 0)
    if not surround.any() or np.median(lit[clasp])-np.median(lit[surround]) < 65:
        return None
    return clasp


def central_panel(image):
    """Trace the two edges of a hanging middle panel up from its visible hem."""
    visible = image[..., 3] > 127
    x, y, w, h = cv.boundingRect(visible.astype(np.uint8))
    mask = visible[y:y+h, x:x+w]
    if not mask.any() or min(w, h) < 12:
        return None
    def runs(line):
        cuts = np.diff(np.r_[0, line.astype(int), 0])
        return [(a, b) for a, b in zip(*[np.flatnonzero(cuts == i) for i in (1, -1)]) if b-a > w*.06]
    marks = np.zeros_like(mask)
    anchors = []
    for i, line in enumerate(mask):
        parts = runs(line)
        if len(parts) == 3 and parts[1][0] < w/2 < parts[1][1]:
            anchors.append(i)
            marks[i, slice(*parts[1])] = True
    if len(anchors) < h*.05:
        return None
    ink = cv.cvtColor(image[y:y+h, x:x+w, :3], cv.COLOR_BGR2GRAY)
    ink = cv.blur(ink, (1, max(3, h//40)))
    left, right = runs(mask[anchors[0]])[1]
    step = max(1, round(w*.008))
    for i in range(anchors[0]-1, -1, -1):
        def follow(j):
            r = np.arange(max(0, j-step), min(w, j+step+1))
            return r[np.argmin(ink[i, r]+np.abs(r-j)*16)]
        left, right = follow(left), follow(right)
        marks[i, left:right] = True
    for i in range(anchors[0], h):
        for a, b in runs(mask[i]):
            if a <= w/2 <= b and b-a < .55*w:
                marks[i, a:b] = True
    out = np.zeros_like(visible)
    # A shirt body between sleeves is broad. A quilted insert hangs
    # below both neighbours and carries opposing diagonal stitch lines.
    marks &= mask
    _, _, span, reach = cv.boundingRect(marks.astype("uint8"))
    if span >= .46*w or reach < .8*h:
        return None
    ink_edges = cv.Canny(ink, 35, 90)
    ink_edges[~marks] = 0
    lines = cv.HoughLinesP(ink_edges, 1, np.pi/180, max(6, span//8),
                           minLineLength=span*.14, maxLineGap=2)
    if lines is None:
        return None
    slope = [(v-j)/(u-i) for i, j, u, v in lines.reshape(-1, 4) if u != i]
    if min(sum(.4 < sign*r < 2.5 for r in slope) for sign in (-1, 1)) < 2:
        return None
    out[y:y+h, x:x+w] = marks
    return out


def fields(image, mask, sigma):
    # Divide smoothed colour by its local light. Neither black outlines nor
    # transparent RGB should vote on hue.
    weight = mask.astype("float32")
    def blur(a):
        return cv.GaussianBlur(a, (0, 0), sigma)
    color = blur(image.astype("float32")*weight[:, :, None])/np.maximum(blur(weight), .001)[:, :, None]
    b, g, r = color.transpose(2, 0, 1)
    value = np.maximum(color.max(2), 1.)
    saturation = (value-color.min(2))/value
    warmth = (r-b)/value
    redness = (r-np.maximum(g, b))/value
    return warmth, saturation, redness, value


def split(image, kinds):
    """Segment sheet-scale colour fields, then absorb isolated rivets into the host."""
    visible = image[:, :, 3] >= 128
    result = {k: np.zeros_like(visible) for k in kinds}
    if not visible.any():
        return result
    if len(kinds) == 1:
        result[kinds[0]] = visible
        return result
    x, y, w, h = cv.boundingRect(visible.astype("uint8"))
    box = np.s_[y:y+h, x:x+w]
    mask = visible[box]
    sigma = np.clip(np.sqrt(mask.sum())/100, .45, 3.)
    warm, sat, red, light = fields(image[box][:, :, :3], mask, sigma)
    substrate = "ceramic" if "ceramic" in kinds else kinds[0]
    labels = np.full(mask.shape, kinds.index(substrate), np.uint8)
    if "glass" in kinds:
        # Catch highlights inside the coloured lens without spreading
        # through the neutral ceramic housing.
        tint = (sat > .16) & (light > 18) & mask
        contours, _ = cv.findContours(tint.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv.contourArea(c) > .025*mask.sum():
                cv.drawContours(labels, [c], -1, kinds.index("glass"), -1)
    if "rubber" in kinds:
        # A sole follows the bottom of each boot at each column.
        depth = mask.shape[0]-mask[::-1].argmax(0)
        sole = depth-np.arange(mask.shape[0])[:, None]
        low = light < np.percentile(light[mask], 30)
        labels[(sole <= .06*h) & (low | (sole <= .012*h))] = kinds.index("rubber")
    if "leather" in kinds:
        labels[(warm > .175) & (sat > .19)] = kinds.index("leather")
    if "cloth" in kinds:
        # Achromatic cloth inserts are identified by their broad dark folds.
        lo, hi = np.percentile(light[mask], (15, 85))
        dark = light < (lo+hi)/2
        fabric = dark & (sat < .18) & mask
        # A narrow ink contour has no interior. Remove it before deciding
        # which connected regions are cloth.
        radius = max(1, round(2*sigma))
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1,)*2)
        fabric = cv.morphologyEx(fabric.astype("uint8"), cv.MORPH_OPEN, kernel)
        labels[fabric > 0] = kinds.index("cloth")
    if "enamel" in kinds:
        if "ceramic" in kinds:
            # Painted bands keep some chroma even at a specular highlight.
            paint = (red > .065) & (sat > .08)
            radius = max(1, round(2*sigma))
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1,)*2)
            paint = cv.morphologyEx(paint.astype("uint8"), cv.MORPH_CLOSE, kernel) > 0
        else:
            paint = (red > .22) & (sat > .22)
        labels[paint] = kinds.index("enamel")
    # Classify connected islands against the surrounding material, not the
    # order of labels. Keep small high-chroma enamel accents.
    small = np.zeros_like(mask)
    for i, name in enumerate(kinds):
        count, regions, stats, _ = cv.connectedComponentsWithStats(((labels == i) & mask).astype("uint8"))
        if count > 1:
            minimum = max(2, mask.sum()*(.001 if name == "enamel" and "ceramic" not in kinds else .009))
            small |= (regions > 0) & (stats[regions, cv.CC_STAT_AREA] < minimum)
    known = mask & ~small
    if known.any() and small.any():
        _, indices = cv.distanceTransformWithLabels((~known).astype("uint8"), cv.DIST_L2, 5,
                                                    labelType=cv.DIST_LABEL_PIXEL)
        labels[small] = labels[known][indices[small]-1]
    for i, name in enumerate(kinds):
        result[name][box] = (labels == i) & mask
    return result


def confirm_islands(views):
    """Require independent evidence for a small satellite of a larger patch.

    Opposite profiles may be exact mirrors, so use the transverse pair.
    Compare fractions of the visible area to allow for foreshortening.
    """
    areas = {}
    for angle, masks in views.items():
        total = sum(m.sum() for m in masks.values())
        for name, mask in masks.items():
            stats = cv.connectedComponentsWithStats(mask.astype("uint8"))[2]
            areas[angle, name] = stats[1:, cv.CC_STAT_AREA]/max(total, 1)
    for angle, masks in views.items():
        if len(masks)<2:
            continue
        others = [a for a in views if (int(a)-int(angle)) % 180]
        for name, mask in masks.items():
            sizes = areas[angle, name]
            evidence = [v for a in others for v in areas.get((a, name), ())]
            if name not in ("metal", "enamel") or len(sizes) < 2 or not evidence:
                continue
            labels = cv.connectedComponentsWithStats(mask.astype("uint8"))[1]
            for i, size in enumerate(sizes, 1):
                if size >= min(.025, sizes.max()/5) or any(size/1.6 <= v <= 1.6*size for v in evidence):
                    continue
                island = labels == i
                rim = cv.dilate(island.astype("uint8"), np.ones((3, 3), np.uint8)) > 0
                count, host = max(((rim & m).sum(), k) for k, m in masks.items() if k != name)
                if count:
                    mask[island] = False
                    masks[host][island] = True


def placed_fitting(image, metal, folder):
    """Register a separate fitting to the front band, even for brass on tan."""
    path = folder/"line.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    fit = info.get("fitting")
    if fit is False or not metal.any():
        return None
    mask = image[..., 3] >= 128
    heights = mask.sum(0)
    if not heights.any():
        return None
    width = np.median(heights[heights > 0])
    cx = np.median(np.nonzero(mask)[1])
    cy = np.median(np.nonzero(mask)[0])
    if isinstance(fit, dict) and fit.get("at"):
        cx, cy = fit["at"][0]
    x, y, w, h = cv.boundingRect(metal.astype(np.uint8))
    shape = metal[y:y+h, x:x+w].astype(np.float32)
    # Rank agreement of aperture and rim gradients near the fastening.
    gray = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
    edge = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    area = np.where(mask, edge, 0).astype(np.float32)
    pad = max(4, int(width))
    l, t = max(0, int(cx)-2*pad), max(0, int(cy)-pad)
    local = area[t:int(cy)+pad, l:int(cx)+2*pad]
    best = None
    for scale in (.8, 1., 1.15, 1.3):
        size = round(width*scale)
        dims = round(size*w/h), size
        if min(dims) < 3 or dims[0] > local.shape[1] or size > local.shape[0]:
            continue
        frame = cv.resize(shape, dims, interpolation=cv.INTER_AREA)
        scores = cv.matchTemplate(local, frame, cv.TM_CCORR_NORMED)
        yy, xx = np.indices(scores.shape)
        scores -= .32*np.hypot(l+xx+dims[0]/2-cx, t+yy+size/2-cy)/pad
        _, score, _, (i, j) = cv.minMaxLoc(scores)
        if best is None or score > best[0]:
            best = score, i, j, frame
    if best is None:
        return None
    _, i, j, frame = best
    patch = np.zeros_like(mask)
    patch[t+j:t+j+frame.shape[0], l+i:l+i+frame.shape[1]] = frame > .25
    return patch & mask


def write_marks(folder, row):
    kinds = palette(row)
    files = []
    views = {}
    for k in ("000", "090", "180", "270"):
        path = folder/f"object_{k}.png"
        if not path.is_file():
            continue
        image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            raise ValueError(f"{path} needs a registered RGBA drawing")
        if image.dtype == np.uint16:
            image = (image//257).astype("uint8")
        views[k] = split(image, kinds)
        material = (row.get("material") or "").lower()
        if "quilt" in material and "cloth" in kinds and "metal" in kinds:
            panel = central_panel(image)
            if panel is not None:
                views[k] = {"metal": (image[..., 3] > 127) & ~panel, "cloth":panel}
        if k == "000" and "clasp" in material and kinds == ["cloth"]:
            clasp = front_clasp(image)
            if clasp is not None:
                views[k]["metal"] = clasp
                views[k]["cloth"] &= ~clasp
        if k == "000" and (row.get("_horizontal_band") or row.get("lies")=="round") and kinds in (["leather"], ["cloth"]):
            frame = buckle(image)
            if frame is not None:
                views[k][kinds[0]] &= ~frame
                views[k]["metal"] = frame
    # A fitting has its own image coordinates. Never infer a brass
    # frame from the hue of leather in the placed band.
    for k in ("000", "090"):
        fitting = folder/f"fitting_{k}.png"
        if not fitting.is_file():
            continue
        raw = cv.imread(str(fitting), cv.IMREAD_UNCHANGED)
        if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
            raise ValueError(f"{fitting} needs a transparent ground")
        metal = raw[..., 3] > np.iinfo(raw.dtype).max//2
        separate = folder/"fitting_metal.png"
        if k == "000" and separate.exists():
            part = cv.imread(str(separate), cv.IMREAD_UNCHANGED)
            if part.shape == raw.shape:
                metal &= part[..., 3] > np.iinfo(part.dtype).max//2
        path = folder/f"fitting_material_metal_{k}.png"
        if not cv.imwrite(str(path), metal.astype(np.uint8)*255):
            raise OSError(path)
        files.append(path.name)
        if k == "000" and k in views and "metal" not in views[k] and not separate.exists():
            image = cv.imread(str(folder/"object_000.png"), cv.IMREAD_UNCHANGED)
            patch = placed_fitting(image, metal, folder)
            if patch is not None:
                for name, host in views[k].items():
                    if name != "metal":
                        host &= ~patch
                views[k]["metal"] = views[k].get("metal", False) | patch
    confirm_islands(views)
    for k, masks in views.items():
        for name, mask in masks.items():
            out = folder/f"material_{name}_{k}.png"
            if not mask.any():
                out.unlink(missing_ok=True)
                continue
            if not cv.imwrite(str(out), mask.astype("uint8")*255):
                raise OSError(f"Could not write {out}")
            files.append(out.name)
    if not files:
        raise ValueError(f"{row['id']} has no visible object drawings")
    return files


def inventory(root, key):
    for path in (root/"2-layers/step.json", root/"2-layers/_work/layers.json", root/"character.json"):
        if path.exists():
            data = json.loads(path.read_text())
            for row in data if isinstance(data, list) else data.get("layers", []):
                if row["id"] == key:
                    return row
    raise ValueError(f"Unknown layer {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("layer")
    args = parser.parse_args()
    from owned_paths import check_tree, component, unlinked
    component(args.layer)
    unlinked(args.root)
    check_tree(args.root / "2-layers")
    layer = inventory(args.root, args.layer)
    directory = args.root/"2-layers"/args.layer
    marks = write_marks(directory, layer)
    try:
        check = assessment(layer, observe(directory, layer, directory/"_work"))
    except (RuntimeError, ValueError, OSError):
        check = None
    print(json.dumps(dict(ok=bool(marks), files=marks, material_check=check)))
    raise SystemExit(0 if marks else 1)
