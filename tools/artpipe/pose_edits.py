"""CPU edits for re-posing a finished figure and cleaning it up, all on `edit`:

- `repose`: keep the input's pixels and paste only the limbs from a pose edit of it (same canvas),
  then write masks for the vacated old limbs, the shoulder joins and the hands so chained masked
  edits can fill and repair exactly those areas.
- `canvas`: crop, pad and resize (a box, or a mask's bounding box with context).
- `cleanup`: set near-backdrop pixels in flat areas to the backdrop and drop small detached specks.

Everything runs on the CPU and records what it changed."""

import json

KEYS = ("repose", "canvas", "cleanup")
LIMB_SIDES = ("r", "l")          # COCO-18: anatomical right (r) is on the viewer's left in a front view
NAMES = ["nose", "neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri", "r_hip", "r_knee", "r_ank",
         "l_hip", "l_knee", "l_ank", "r_eye", "l_eye", "r_ear", "l_ear"]
REPOSE = {"from", "keypoints", "source_keypoints", "limb_width", "hand_length", "hand_radius", "junction",
          "mirror", "align"}
REPOSE_MASKS = ("hole", "junction", "hands", "hand_l", "hand_r", "arms", "arm_l", "arm_r", "zone")
CANVAS = {"box", "mask", "context", "square", "size", "fill"}
CLEANUP = {"flatten", "islands", "halo", "backdrop", "mask", "alpha_islands", "review"}
EVIDENCE = {
    "repose": {**{f"{m}.png": "image" for m in REPOSE_MASKS}, "repose.json": "json"},
    "canvas": {"canvas.json": "json"},
    "cleanup": {"cleanup.json": "json"},
}


def which(job):
    found = [k for k in KEYS if k in job]
    return found[0] if found else None


def _number(v):
    return type(v) in (int, float) and not isinstance(v, bool)


def _points(v, name):
    if not (isinstance(v, list) and len(v) == 18 and all(
            isinstance(p, list) and len(p) == 3 and all(_number(x) for x in p) for p in v)):
        raise ValueError(f"{name} needs 18 COCO-18 [x, y, confidence] triples as fractions of the canvas")


def validate(job):
    found = [k for k in KEYS if k in job]
    if not found:
        return
    if len(found) > 1 or "transform" in job or "recolor" in job:
        raise ValueError("use one CPU edit per step: repose, canvas, cleanup, transform or recolor")
    key = found[0]
    allowed = {"kind", "id", "seed", "input", key} | ({"protect"} if key != "canvas" else set())
    if unknown := job.keys() - allowed:
        raise ValueError(f"{key} is a CPU edit. Remove {sorted(unknown)}")
    spec = job[key]
    if not isinstance(spec, dict):
        raise ValueError(f"{key} takes an object of options, see ./art describe edit")
    if key == "repose":
        if unknown := spec.keys() - REPOSE:
            raise ValueError(f"repose takes {sorted(REPOSE)}, not {sorted(unknown)}")
        if not {"from", "keypoints", "source_keypoints"} <= spec.keys():
            raise ValueError("repose needs from (the pose edit), keypoints (target) and source_keypoints (input)")
        _points(spec["keypoints"], "keypoints")
        _points(spec["source_keypoints"], "source_keypoints")
        for k, lo, hi in (("limb_width", 0.01, 0.3), ("hand_length", 0, 0.4), ("hand_radius", 0.01, 0.2),
                          ("junction", 0, 0.2)):
            if k in spec and not (_number(spec[k]) and lo <= spec[k] <= hi):
                raise ValueError(f"repose {k} is a fraction of the figure height from {lo} to {hi}")
        if spec.get("mirror") not in (None, "l", "r"):
            raise ValueError("repose mirror is 'l' or 'r': the side replaced by the other arm mirrored")
        if type(spec.get("align", False)) is not bool:
            raise ValueError("repose align is boolean")
    elif key == "canvas":
        if unknown := spec.keys() - CANVAS:
            raise ValueError(f"canvas takes {sorted(CANVAS)}, not {sorted(unknown)}")
        if "box" in spec and "mask" in spec:
            raise ValueError("canvas takes box or mask, not both")
        if "box" in spec and not (isinstance(spec["box"], list) and len(spec["box"]) == 4
                                  and all(type(v) is int for v in spec["box"])
                                  and spec["box"][2] > spec["box"][0] and spec["box"][3] > spec["box"][1]):
            raise ValueError("canvas box is [x0, y0, x1, y1] in input pixels; it may extend past the edges to pad")
        if "context" in spec and not (_number(spec["context"]) and 0 <= spec["context"] <= 4):
            raise ValueError("canvas context is a fraction of the mask box's larger side from 0 to 4")
        if "context" in spec and "mask" not in spec:
            raise ValueError("canvas context needs mask")
        if type(spec.get("square", False)) is not bool:
            raise ValueError("canvas square is boolean")
        if "size" in spec and not (isinstance(spec["size"], list) and len(spec["size"]) == 2
                                   and all(type(v) is int and 16 <= v <= 8192 for v in spec["size"])):
            raise ValueError("canvas size is [width, height] in pixels")
        _colour(spec.get("fill", "border"), "canvas fill")
    else:
        if unknown := spec.keys() - CLEANUP:
            raise ValueError(f"cleanup takes {sorted(CLEANUP)}, not {sorted(unknown)}")
        if not {"flatten", "islands", "halo"} & spec.keys():
            raise ValueError("cleanup needs flatten (levels), islands (largest speck in pixels) or halo (widest rim)")
        if "halo" in spec and not (type(spec["halo"]) is int and 1 <= spec["halo"] <= 8):
            raise ValueError("cleanup halo is the widest light rim to remove, 1 to 8 pixels")
        if "flatten" in spec and not (type(spec["flatten"]) is int and 1 <= spec["flatten"] <= 32):
            raise ValueError("cleanup flatten is 1 to 32 levels")
        if "islands" in spec and not (type(spec["islands"]) is int and 1 <= spec["islands"] <= 100000):
            raise ValueError("cleanup islands is the largest detached speck to remove, in pixels")
        if type(spec.get("alpha_islands", False)) is not bool or (spec.get("alpha_islands") and
                ("islands" not in spec or {"flatten", "halo", "backdrop"} & spec.keys())):
            raise ValueError("alpha_islands requires islands and operates only on alpha")
        if "review" in spec and (not isinstance(spec["review"], str)
                                 or {k: v for k, v in spec.items() if k != "review"} not in (
                                     {"islands": 2, "alpha_islands": True}, {"halo": 1})):
            raise ValueError("cleanup review needs a qacheck reference and alpha speck or halo settings")
        _colour(spec.get("backdrop", "border"), "cleanup backdrop")


def _colour(v, name):
    import re
    if v != "border" and not (isinstance(v, str) and re.fullmatch("#[0-9a-fA-F]{6}", v)):
        raise ValueError(f"{name} is 'border' (the most common border colour) or #rrggbb")


def paths(job):
    """(owner, key) pairs for every path field, for reference resolution."""
    key = which(job)
    if key == "repose":
        if not isinstance(job["repose"].get("from"), str):
            raise ValueError("repose needs from, the picture of a pose edit of the input")
        yield job["repose"], "from"
    elif key == "canvas" and "mask" in job["canvas"]:
        yield job["canvas"], "mask"
    elif key == "cleanup":
        for field in ("mask", "review"):
            if field in job["cleanup"]:
                yield job["cleanup"], field


def outputs(job):
    return {"edited.png": "image", **EVIDENCE[which(job)]}


def run(job, dest, resolve):
    return {"repose": repose, "canvas": canvas, "cleanup": cleanup}[which(job)](job, dest, resolve)


# ---------------------------------------------------------------- shared pixel helpers

def border_colour(rgb):
    import numpy as np
    from checks import figure as fig

    return np.asarray(fig.border_colour(rgb[..., :3], width=1, method="dominant"), dtype=int)


def skin(rgb, ref_rgb, bg_rgb=None):
    """Match pixels to colours sampled from this figure's limb corridors."""
    import numpy as np
    arr = rgb[..., :3].astype(float)
    near_ref = np.zeros(arr.shape[:2], bool)
    for ref in np.asarray(ref_rgb, dtype=float).reshape(-1, 3):
        near_ref |= np.sum((arr - ref) ** 2, axis=2) <= 44.0 ** 2
    if bg_rgb is not None:
        near_ref &= np.abs(arr - np.asarray(bg_rgb)).max(2) > 12
    return near_ref


def _sample_limb_tone(rgb, joints, bg):
    """Sample representative limb RGB colours along the detected source arms (upper arm and forearm/hand),
    excluding backdrop pixels. Returns an (N, 3) array of sampled tones or None."""
    import numpy as np
    h, w = rgb.shape[:2]
    non_bg = np.abs(rgb[..., :3].astype(int) - np.asarray(bg, dtype=int)).max(2) > 12
    tones = []
    for seg_keys in (("sho", "elb"), ("elb", "wri")):
        shapes = []
        for s in LIMB_SIDES:
            p0, p1 = joints.get(f"{s}_{seg_keys[0]}"), joints.get(f"{s}_{seg_keys[1]}")
            if p0 is not None and p1 is not None:
                shapes.append(("line", [p0, p1], 2))
        if not shapes:
            continue
        line_mask = _draw((w, h), shapes)
        samples = rgb[..., :3][line_mask & non_bg]
        if len(samples) >= 8:
            tones.append(np.median(samples.astype(float), axis=0))
    if not tones:
        return None
    return np.asarray(tones, dtype=float)


def figure_height(rgb):
    """Height of the figure against the backdrop (border colour), in pixels."""
    from checks import figure as fig

    return fig.figure_height(rgb[..., :3])


def _grow(m, r):
    from scipy import ndimage
    return ndimage.binary_dilation(m, iterations=int(r)) if r > 0 else m


def _joints(points, w, h):
    return {n: ((p[0] * w, p[1] * h) if p[2] > 0 else None) for n, p in zip(NAMES, points)}


def _arm(j, s, fig, hand_length):
    """Shoulder, elbow, wrist and hand-tip points for one side; a missing wrist continues the upper arm."""
    import numpy as np
    sh, el, wr = (j[f"{s}_{k}"] for k in ("sho", "elb", "wri"))
    if sh is None or el is None:
        return None
    sh, el = np.asarray(sh, float), np.asarray(el, float)
    wr = np.asarray(wr, float) if wr is not None else el + (el - sh)
    d = (wr - el) / max(1e-6, float(np.linalg.norm(wr - el)))
    return sh, el, wr, wr + d * hand_length * fig, d


def _draw(size, shapes):
    import numpy as np
    from PIL import Image, ImageDraw
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for kind, pts, width in shapes:
        if kind == "line":
            d.line([tuple(map(float, p)) for p in pts], fill=255, width=max(1, int(width)), joint="curve")
        else:
            (x, y), r = pts, width
            d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(m) > 0


def _largest(m, keep=2, minimum=0):
    import numpy as np
    from scipy import ndimage
    lab, n = ndimage.label(m)
    if not n:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    order = [i + 1 for i in np.argsort(sizes)[::-1][:keep] if sizes[i] >= minimum]
    return np.isin(lab, order)


def _align(front, other, avoid):
    """Similarity transform of `other` onto `front` from SIFT matches outside `avoid` (the moved limbs)."""
    import cv2
    import numpy as np
    mask = (~avoid).astype(np.uint8) * 255
    sift = cv2.SIFT_create(5000)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(front, cv2.COLOR_RGB2GRAY), mask)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(other, cv2.COLOR_RGB2GRAY), None)
    if d1 is None or d2 is None:
        return other, None
    good = [a for a, b in cv2.BFMatcher().knnMatch(d2, d1, k=2) if a.distance < 0.7 * b.distance]
    if len(good) < 12:
        return other, None
    p2 = np.float32([k2[g.queryIdx].pt for g in good])
    p1 = np.float32([k1[g.trainIdx].pt for g in good])
    a, _ = cv2.estimateAffinePartial2D(p2, p1, ransacReprojThreshold=2.0)
    if a is None:
        return other, None
    h, w = front.shape[:2]
    bg = tuple(int(v) for v in border_colour(other))
    return cv2.warpAffine(other, a, (w, h), flags=cv2.INTER_LANCZOS4, borderValue=bg), np.round(a, 5).tolist()


# ---------------------------------------------------------------- repose

def repose(job, dest, resolve):
    import numpy as np
    from PIL import Image, ImageFilter

    import pixel_edits

    spec = job["repose"]
    with Image.open(resolve(job["input"])) as im:
        source = im.convert("RGBA")
    with Image.open(resolve(spec["from"])) as im:
        donor_img = im.convert("RGB")
    if donor_img.size != source.size:
        raise ValueError("repose from must share the input's canvas size")
    w, h = source.size
    front = np.asarray(source)[..., :3].copy()
    donor = np.asarray(donor_img).copy()
    fig = figure_height(front)
    width = spec.get("limb_width", 0.067) * fig
    hand_len = spec.get("hand_length", 0.12)
    target, old_j = _joints(spec["keypoints"], w, h), _joints(spec["source_keypoints"], w, h)

    # Old limbs: the input's skin along its own arms, lateral to the shoulders (chest and neck stay).
    shoulders = [old_j[f"{s}_sho"] for s in LIMB_SIDES if old_j[f"{s}_sho"]]
    centre = float(np.mean([p[0] for p in shoulders])) if len(shoulders) == 2 else w / 2
    half = min(abs(p[0] - centre) for p in shoulders) if len(shoulders) == 2 else 0.0
    lateral = np.broadcast_to(np.abs(np.arange(w) - centre) > half - 0.015 * fig, (h, w))
    # Hanging arms are often detected badly (a forearm angled out, a hand peeking out beside the
    # skirt), so every lateral skin piece from the shoulders down to just below the hands' reach counts.
    top = min(p[1] for p in shoulders) - 0.01 * fig if shoulders else 0
    reach = [p[1] for n, p in old_j.items() if p and n in ("r_hip", "l_hip", "r_wri", "l_wri")]
    bottom = max(reach) + 0.12 * fig if reach else h
    band = np.zeros((h, w), bool)
    band[int(max(0, top)):int(min(h, bottom))] = True
    bg_col = border_colour(front)
    limb_tone = _sample_limb_tone(front, old_j, bg_col)
    if limb_tone is None:
        raise ValueError("repose could not sample limb colours. Check the source shoulder, elbow and wrist keypoints.")
    front_limb = skin(front, ref_rgb=limb_tone, bg_rgb=bg_col)
    old = band & front_limb & lateral
    old = _largest(old, keep=12, minimum=15)

    corridors = {}
    for s in LIMB_SIDES:
        arm = _arm(target, s, fig, hand_len)
        if arm is None:
            raise ValueError(f"keypoints need {s}_sho and {s}_elb")
        sh, el, wr, tip, d = arm
        corridors[s] = _draw((w, h), [("line", [sh, el, wr], width), ("line", [wr, tip], 1.9 * width),
                                      ("disc", tip, width), ("disc", sh, 0.7 * width)])
    record = {"figure_height": fig, "limb_width_px": round(width, 1)}
    if spec.get("align"):
        donor, record["align"] = _align(front, donor, _grow(corridors["l"] | corridors["r"], 20) | _grow(old, 20))
    from scipy import ndimage
    donor_skin = skin(donor, ref_rgb=limb_tone, bg_rgb=border_colour(donor))
    # The input's own skin outside the old limbs (shoulder caps, chest) keeps its pixels.
    keep_front = front_limb & ~_grow(old, 2)
    keep_front = ~_grow(~keep_front, 2)
    arms = {}
    for s in LIMB_SIDES:
        m = ndimage.binary_closing(donor_skin & corridors[s], iterations=3)
        m = _largest(ndimage.binary_fill_holes(m), keep=1)
        arms[s] = m & ~keep_front
    layer = donor.astype(np.float32)
    mirror = spec.get("mirror")
    if mirror:
        # Replace one arm by the other reflected about the body axis (the target shoulders' midpoint).
        other = "l" if mirror == "r" else "r"
        axis = (target["l_sho"][0] + target["r_sho"][0]) / 2
        xs = np.clip(np.round(2 * axis - np.arange(w)).astype(int), 0, w - 1)
        arms[mirror] = arms[other][:, xs] & ~keep_front
        flipped = donor[:, xs].astype(np.float32)
        layer = np.where(arms[mirror][..., None], flipped, layer)
        record["mirror"] = {"replaced": mirror, "axis_x": round(axis, 1)}
    both = arms["l"] | arms["r"]
    soft = np.asarray(Image.fromarray(both.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(1.2))) / 255.0
    alpha = np.maximum(soft * both, soft * (soft > 0.5))[..., None]
    comp = (front * (1 - alpha) + layer * alpha).round().astype(np.uint8)
    hole = _grow(old, 3) & ~_grow(both, 1)
    hole = _largest(hole, keep=1000, minimum=30)
    hole_edit = _grow(hole, 4) & ~both

    masks = {"hole": hole_edit, "arms": both}
    for s, side in (("l", "hand_l"), ("r", "hand_r")):
        sh, el, wr, tip, d = _arm(target, s, fig, hand_len)
        c = wr + d * 0.045 * fig
        masks[side] = _draw((w, h), [("disc", c, spec.get("hand_radius", 0.062) * fig),
                                     ("line", [c - d * 0.06 * fig, c], 0.05 * fig)])
        masks[f"arm_{s}"] = _grow(arms[s], 7)
    masks["hands"] = masks["hand_l"] | masks["hand_r"]
    j = spec.get("junction", 0.035) * fig
    shapes = []
    for s in LIMB_SIDES:
        sh, el, *_ = _arm(target, s, fig, hand_len)
        d = (el - sh) / max(1e-6, float(np.linalg.norm(el - sh)))
        shapes += [("line", [sh - d * 0.5 * j, sh + d * 2.2 * j], 2.6 * j), ("disc", sh + np.array([0, 1.5 * j]), j)]
    masks["junction"] = _draw((w, h), shapes) if j else np.zeros((h, w), bool)
    # Everything the chain may change: a later cleanup can be limited to it.
    masks["zone"] = _grow(both | hole_edit | masks["junction"] | masks["hands"], 8)
    for name, m in masks.items():
        Image.fromarray(m.astype(np.uint8) * 255).save(dest / f"{name}.png")
    record.update({k: int(v.sum()) for k, v in (("old_px", old), ("arms_px", both), ("hole_px", hole))})
    (dest / "repose.json").write_text(json.dumps(record, indent=2) + "\n")
    fresh = np.dstack([comp, np.asarray(source)[..., 3]])
    select = Image.fromarray((_grow(both, 2) * 255).astype(np.uint8))
    if "protect" in job:
        select = _protect(job, resolve, source.size, select)
    return pixel_edits.finish(dest, source, Image.fromarray(fresh, "RGBA"), select, "edited.png", ["repose"])


def _protect(job, resolve, size, select):
    import numpy as np
    from PIL import Image
    with Image.open(resolve(job["protect"])) as p:
        keep = p.convert("L")
    if keep.size != size:
        raise ValueError("protect must match the input")
    return Image.fromarray((np.asarray(select).astype(int) * (255 - np.asarray(keep)) // 255).astype(np.uint8))


# ---------------------------------------------------------------- canvas

def canvas(job, dest, resolve):
    import numpy as np
    from PIL import Image

    import transform

    spec = job["canvas"]
    with Image.open(resolve(job["input"])) as im:
        source = im.convert("RGBA")
    w, h = source.size
    if "mask" in spec:
        with Image.open(resolve(spec["mask"])) as m:
            mask = m.convert("L")
        if mask.size != source.size or mask.getbbox() is None:
            raise ValueError("canvas mask must match the input and select something")
        box = transform.context_box(list(mask.getbbox()), (w, h), spec.get("context", 0))
    else:
        box = list(spec.get("box", [0, 0, w, h]))
    if spec.get("square"):
        box = transform.context_box(box, (w, h), 0, square=True)
    fill = spec.get("fill", "border")
    rgb = border_colour(np.asarray(source)[..., :3]) if fill == "border" else \
        np.array([int(fill[i:i + 2], 16) for i in (1, 3, 5)])
    alpha = 255 if source.getchannel("A").getextrema()[0] == 255 else 0
    out = transform.window(transform.Raster(np.asarray(source), "RGBA"), box, [*map(int, rgb), alpha])
    size = spec.get("size", list(out.size))
    if list(out.size) != list(size):
        out = transform.resize(out, tuple(size), filter="lanczos")[0]
    transform.save(out, dest / "edited.png")
    (dest / "canvas.json").write_text(json.dumps(
        {"box": box, "source_size": [w, h], "size": list(size), "scale": [size[0] / (box[2] - box[0]),
                                                                          size[1] / (box[3] - box[1])],
         "fill": [int(v) for v in rgb]}, indent=2) + "\n")
    return dest / "edited.png"


# ---------------------------------------------------------------- cleanup

def halo_mask(rgb, backdrop, deviation, width):
    """Thin neutral rims between a coloured subject and its plain backdrop."""
    import numpy as np
    from scipy import ndimage
    from checks import scale

    w = scale.px(width, rgb.shape, floor=1)
    rgb = rgb.astype(int)
    light = ((rgb.mean(2) > backdrop.mean() + 3)
             & (rgb.max(2) - rgb.min(2) < 14) & (deviation > 2))
    thick = ndimage.binary_opening(light, structure=np.ones((2 * w + 1, 2 * w + 1)))
    subject = (rgb.max(2) - rgb.min(2) >= 14) & (deviation > 2)
    contrast = ndimage.maximum_filter(np.where(subject, deviation, 0), 2 * w + 1)
    # A faint fringe beside a much stronger edge is too ambiguous to erase.
    prominence = rgb.mean(2) - backdrop.mean()
    return (light & ~thick & ndimage.binary_dilation(deviation <= 2, iterations=w)
            & (contrast > 0) & (prominence > contrast / 4))


def alpha_speck_mask(alpha, limit):
    import numpy as np
    from scipy import ndimage
    from checks import scale

    max_px = scale.area(limit, alpha.shape, floor=1)
    gap = scale.px(3, alpha.shape, floor=2)
    connectivity = np.ones((3, 3))
    labels, _ = ndimage.label(alpha > 0, structure=connectivity)
    counts = np.bincount(labels.ravel())
    small = (labels != 0) & (counts[labels] <= max_px)
    large = (labels != 0) & ~small
    if gap <= 3:
        near = ndimage.binary_dilation(large, structure=connectivity, iterations=gap)
    else:
        near = ndimage.distance_transform_edt(~large) <= gap
    return small & ~np.isin(labels, np.unique(labels[near & small]))


def finishing_defects(image, mode):
    import numpy as np

    rgba = np.asarray(image)
    if mode == "alpha_specks":
        return int(alpha_speck_mask(rgba[..., 3], 2).sum())
    if not (rgba[..., 3] == 255).all():
        return 0
    rgb = rgba[..., :3]
    backdrop = border_colour(rgb)
    deviation = np.abs(rgb.astype(int) - backdrop).max(2)
    border = np.concatenate((deviation[0], deviation[-1], deviation[:, 0], deviation[:, -1]))
    if (border <= 2).mean() < 0.95:
        return 0
    return int(halo_mask(rgb, backdrop, deviation, 1).sum())


def cleanup_pixels(rgb, flatten=0, islands=0, backdrop=None, region=None, halo=0):
    """Return (new rgb, changed mask, report). flatten: pixels within that many levels of the backdrop
    whose 5x5 neighbourhood stays within 2.5x as many levels become the backdrop. islands: connected
    non-backdrop pieces of at most that many pixels, more than 3 px from any larger piece, become the backdrop.
    halo: light, nearly grey rims at most that wide, between the backdrop and a coloured subject, are inpainted
    from their surroundings (a limb redraw often leaves a pale rim; thick white clothing and the grey
    anti-aliasing on hair edges are kept)."""
    import numpy as np
    from scipy import ndimage

    ref = border_colour(rgb) if backdrop is None else np.asarray(backdrop)
    dev = np.abs(rgb.astype(int) - ref).max(2)
    region = np.ones(dev.shape, bool) if region is None else region
    changed = np.zeros(dev.shape, bool)
    to_back = np.zeros(dev.shape, bool)
    out = rgb.copy()
    report = {"backdrop": [int(v) for v in ref]}
    if islands:
        lab, n = ndimage.label(dev > 3, structure=np.ones((3, 3)))
        sizes = np.asarray(ndimage.sum(np.ones_like(dev), lab, range(1, n + 1)) if n else [])
        small = np.flatnonzero(sizes <= islands) + 1
        # Anti-aliased fringe beside a larger shape is part of its edge, not a speck.
        near_big = ndimage.binary_dilation(np.isin(lab, np.flatnonzero(sizes > islands) + 1), iterations=3)
        touching = np.unique(lab[near_big & np.isin(lab, small)])
        sel = np.isin(lab, np.setdiff1d(small, touching)) & region
        to_back |= sel
        report["islands"] = int(len(np.unique(lab[sel]))) if sel.any() else 0
        report["island_px"] = int(sel.sum())
    if halo:
        import cv2
        rim = halo_mask(rgb, ref, dev, halo) & region
        filled = cv2.inpaint(np.ascontiguousarray(rgb), ndimage.binary_dilation(rim).astype(np.uint8) * 255, 3,
                             cv2.INPAINT_TELEA)
        out[rim] = filled[rim]
        changed |= rim
        report["halo_px"] = int(rim.sum())
    if flatten:
        sel = (dev <= flatten) & (dev > 0) & (ndimage.maximum_filter(dev, 5) <= 2.5 * flatten) & region
        report["flattened_px"] = int(sel.sum())
        report["flatten_max_change"] = int(dev[sel].max()) if sel.any() else 0
        to_back |= sel
    out[to_back] = ref
    return out, changed | to_back, report


def cleanup(job, dest, resolve):
    import numpy as np
    from PIL import Image

    import pixel_edits
    import step_cache

    spec = job["cleanup"]
    with Image.open(resolve(job["input"])) as im:
        source = im.convert("RGBA")
    if "review" in spec:
        report = json.loads(resolve(spec["review"]).read_text(encoding="utf-8-sig"))
        mode = "alpha_specks" if spec.get("alpha_islands") else "skin_rim"
        if report.get("options", {}).get("finishing_check") != mode:
            raise ValueError("cleanup mode must match the finishing review")
        rows = report["takes"].values()
        if spec["review"].startswith("@"):
            take = next((row for row in rows if row["input"] == job["input"]), None)
        else:       # a recovered step: file names do not tell whether this picture was checked, its digest does
            digest = step_cache.sha(resolve(job["input"]))
            take = next((row for row in rows if row.get("sha256") == digest), None)
            if take is None:
                raise ValueError(f"The review {spec['review']} does not show that it checked this picture. Run the finishing check "
                                 "again on it, after a failed run with ./art recover MANIFEST --again and the name of its check step")
        if take is None or "error" in take:
            raise ValueError("cleanup needs a successful review of its input")
        if not take["fixable_pixels"]:
            path = dest / "edited.png"
            source.save(path)
            (dest / "cleanup.json").write_text(json.dumps({"applied": False}) + "\n")
            return path
    rgba = np.asarray(source)
    rgb = rgba[..., :3]
    region = None
    if "mask" in spec:
        with Image.open(resolve(spec["mask"])) as m:
            if m.size != source.size:
                raise ValueError("cleanup mask must match the input")
            region = np.asarray(m.convert("L")) > 127
    if spec.get("alpha_islands"):
        changed = alpha_speck_mask(rgba[..., 3], spec["islands"])
        if region is not None:
            changed &= region
        if "protect" in job:
            mask = Image.fromarray(changed.astype(np.uint8) * 255)
            changed = np.asarray(_protect(job, resolve, source.size, mask)) == 255
        output = rgba.copy()
        output[changed, 3] = 0
        path = dest / "edited.png"
        Image.fromarray(output, "RGBA").save(path)
        (dest / "cleanup.json").write_text(json.dumps({"island_px": int(changed.sum())}) + "\n")
        return path
    back = spec.get("backdrop", "border")
    back = None if back == "border" else [int(back[i:i + 2], 16) for i in (1, 3, 5)]
    out, changed, report = cleanup_pixels(rgb, spec.get("flatten", 0), spec.get("islands", 0), back, region,
                                          spec.get("halo", 0))
    (dest / "cleanup.json").write_text(json.dumps(report, indent=2) + "\n")
    fresh = Image.fromarray(np.dstack([out, np.asarray(source)[..., 3]]), "RGBA")
    select = Image.fromarray(changed.astype(np.uint8) * 255)
    if "protect" in job:
        select = _protect(job, resolve, source.size, select)
    return pixel_edits.finish(dest, source, fresh, select, "edited.png", ["cleanup"])
