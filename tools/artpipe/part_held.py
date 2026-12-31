"""Things a person holds or wears on a strap: found by name near the figure and made parts of their own.

A segmenter's "person" ends where the pot, the lantern or the bag begins, so such a thing is in no part and is left
behind when the figure is cut out. `finder` asks for it in words that need no guess at what it is, and for the hands.
`pick` keeps what one of this figure's hands touches, or what hangs on its shoulder. `add` gives those pixels a row:
a thing in one hand moves with that hand, one in both hands or on a strap moves with the body.
"""

HAND = "hand"
HELD = ("object in the hands", "held object", "thing carried by the person", "tool", "musical instrument", "lamp")
WORN = ("bag", "backpack")
FOUND = 0.4          # score from which a thing counts; a weaker one only adds what is missing of a sure one
DOUBT = 0.2          # a thing at a hand that scores between the two is told, not cut
SURE = 0.5           # score of a bag, which is asked for by name and may stand behind the figure
MARGIN = 0.5         # looked at round the figure, share of its longer side
REACH = 0.01         # how near a thing must come to a hand, share of the figure's diagonal
SPECK = 0.001        # scraps of the figure under this share that a thing cuts off go with it


def finder(folder, *, engine="sam3", words=(HAND, *HELD, *WORN), **options):
    """find(image, mask): {phrase: [(score, mask), ...]} of `words` for the figure in `mask`, on the picture's canvas."""
    def find(image, mask):
        from pathlib import Path

        import numpy as np
        from PIL import Image
        import part_split
        import segment

        box = part_split.crop_box(mask, MARGIN)
        out = {}
        if box is None:
            return out
        folder_ = Path(folder)
        folder_.mkdir(parents=True, exist_ok=True)
        with Image.open(image) as im:
            im.convert("RGB").crop(box).save(folder_ / "crop.png")
        doc = segment.segment_batch(
            [{"image": str(folder_ / "crop.png"), "out": str(folder_ / "found"),
              "parts": {f"w{i}": {"phrases": [w], "expand_phrases": False, "singular": False, "stratum": "none"}
                        for i, w in enumerate(words)}}],
            engine=engine, mask_mode="soft", overlap="allow", clip_foreground="none", instances=True, **options)[0]
        for part in doc["parts"]:
            for one in part.get("instances") or []:
                whole = np.zeros(mask.shape, bool)
                with Image.open(folder_ / "found" / one["mask"]) as im:
                    whole[box[1]:box[3], box[0]:box[2]] = np.asarray(im.convert("L").resize((box[2] - box[0], box[3] - box[1]))) > 127
                if whole.any():
                    out.setdefault(words[int(part["name"][1:])], []).append((float(one["score"]), whole))
        return out
    return find


def arm_rows(rows, points):
    """Arm/hand rows from declared parts or the figure's measured arm joints."""
    import part_joints
    import part_own

    joints = [points[name] for name in ("l_elbow", "r_elbow", "l_wrist", "r_wrist")
              if name in points and points[name][2] >= .3]
    return [row for row in rows if (kind := part_own.part_kind(row)) in ("arm", "upper_arm", "forearm", HAND)
            or (not kind and joints and part_joints.part_near(row["mask"] > .5, joints, 2))]


def pick(rgb, found, rows, points, others=None):
    """(things, findings) of one figure. rows: `part_own.own_parts` rows, body first. points: its pose.

    thing: {"mask", "score", "phrase", "by": names of the rows whose hands touch it, "worn": bool, "at": contact}."""
    import numpy as np
    from scipy import ndimage
    import part_mend
    import layer_own
    import part_own

    figure = np.any([r["mask"] for r in rows], axis=0)
    taken = np.zeros_like(figure) if others is None else others
    ys, xs = np.nonzero(figure)
    reach = max(3, round(REACH * float(np.hypot(np.ptp(ys) + 1, np.ptp(xs) + 1))))
    limbs = arm_rows(rows[1:], points)
    top = _masks([r for r in rows[1:] if part_own.part_kind(r) in (part_own.HEAD, "hair", "face")], figure)
    hands = [(m & figure, r) for m, r in _hands(found.get(HAND, []), limbs, figure, points)]
    skin = np.any([m for m, _ in hands], axis=0) if hands else np.zeros_like(figure)
    near = [(layer_own.grow(m, reach), r) for m, r in hands]
    seen = []
    for phrase in (*HELD, *WORN):
        for score, mask in found.get(phrase, []):
            mask = mask & ~taken
            area = int(mask.sum())
            if score < DOUBT or not area or area > 1.5 * figure.sum():
                continue
            if (mask & skin).sum() > 0.5 * area or (mask & top).sum() > 0.3 * area or _sleeve(mask, limbs, points):
                continue                                    # the glove, the hat or the sleeve itself
            touch = [(int((g & mask).sum()), r) for g, r in near]
            by = list(dict.fromkeys(r["name"] for (n, r), (m, _) in zip(touch, hands) if n > max(8, 0.03 * m.sum())))
            worn = phrase in WORN and score >= SURE and _hangs(mask, figure & ~_masks(limbs, figure), points)
            seen.append({"mask": mask, "score": score, "phrase": phrase, "by": [] if worn else by, "worn": worn})
    seen.sort(key=lambda t: -t["score"])
    things, findings = [], []
    for t in seen:
        same = next((o for o in things if (o["mask"] & t["mask"]).sum() > 0.5 * min(o["mask"].sum(), t["mask"].sum())), None)
        if same:
            if t["score"] >= FOUND or t["mask"].sum() < 3 * same["mask"].sum():
                same["mask"] = same["mask"] | t["mask"]
                same["worn"] = same["worn"] or t["worn"]
                same["by"] = [] if same["worn"] else list(dict.fromkeys(same["by"] + t["by"]))
        elif not t["by"] and not t["worn"]:
            continue
        elif t["score"] >= (SURE if t["worn"] else FOUND):
            things.append(dict(t))
        else:
            findings.append(f"held: there may be something in the hand of {t['by'][0]} ({t['phrase']}, {t['score']:.2f}); it is in no "
                            "part and stays behind")
    for t in things:                                        # the soup in the pot, the leaves above it; not the air in a ring
        solid = _whole(t["mask"])
        outline = ndimage.binary_fill_holes(solid)
        for mask in (m for phrase in (*HELD, *WORN) for _, m in found.get(phrase, [])):
            if (mask & outline).sum() > 0.9 * mask.sum():   # named too, however faintly: no view through the thing
                solid = solid | (mask & outline)
        solid = _whole(solid)
        t["mask"] = part_mend.mend(rgb, solid, others=figure | taken)[0] & ~skin & ~top & ~taken
    return [t for t in things if t["mask"].any()], sorted(set(findings))[:2]


def add(rows, things, others=None, rgb=None):
    """`rows` with a row for each thing: "held" and "worn", numbered from the second on. The thing's pixels leave the
    row they were in. Rows of a thing carry `held_by`, the rows whose hands hold it. With `rgb`, what of the figure shows
    through a thing (trousers in the handle of a basket) goes to the part next to it, or to the thing that encloses it."""
    import numpy as np
    from scipy import ndimage
    import layer_own
    import part_mend
    import part_own

    rows, count = [dict(r) for r in rows], {}
    body = rows[0]["name"]
    for t in things:
        figure = np.any([r["mask"] for r in rows], axis=0)
        mask = t["mask"] & ~_masks([r for r in rows if r.get("held_by") is not None], figure)
        if not mask.any():
            continue
        # The two outlines do not meet everywhere: the slit between them is the thing's edge, not a view of the backdrop.
        both = np.pad(figure | mask, 4)
        slit = ndimage.binary_closing(both, iterations=2)[4:-4, 4:-4] & ~figure & layer_own.grow(mask, 3)
        mask = mask | (slit if others is None else slit & ~others)
        by = [n for n in t["by"] if any(r["name"] == n for r in rows)]
        up = by[0] if len(by) == 1 else body
        stratum = "front" if (mask & figure).any() else "none"
        hold = [r["mask"] for r in rows if r["name"] in (by or [body])]
        for r in rows:
            if r.get("held_by") is None and (r["mask"] & mask).any():
                left = r["mask"] & ~mask
                label, n = part_own._label(left)
                size = np.bincount(label.ravel(), minlength=n + 1)
                small = size < SPECK * figure.sum()
                small[0] = False
                scraps = small[label] & (part_own._label(r["mask"])[1] < n)
                r["mask"], mask = left & ~scraps, mask | scraps
        meet = mask & layer_own.grow(np.any(hold, axis=0), 6)
        ys, xs = np.nonzero(meet if meet.any() else mask)
        word = "worn" if t["worn"] else "held"
        count[word] = count.get(word, 0) + 1
        rows.append({"name": word if count[word] == 1 else f"{word}_{count[word]}", "role": "part", "mask": mask, "parent": up,
                     "joint": {"x": round(float(xs.mean()), 1), "y": round(float(ys.mean()), 1), "contact_px": int(meet.sum()), "from": "contact"},
                     "stratum": stratum, "score": round(t["score"], 4), "source": "part_held", "held_by": by})
    if rgb is not None and count:
        whole = np.any([r["mask"] for r in rows], axis=0)
        new = part_mend.mend(rgb, whole, others=others)[0] & ~whole
        label, n = part_own._label(new)
        touch = np.array([np.bincount(label[layer_own.grow(r["mask"], 2)], minlength=n + 1) for r in rows])
        thing = np.array([r.get("held_by") is not None for r in rows])
        for k in range(1, n + 1):                           # the thing's own only where nothing of the figure is next to it
            own = np.where(thing, 0, touch[:, k])
            r = rows[int(np.argmax(own if own.any() else touch[:, k]))]
            r["mask"] = r["mask"] | (label == k)
    rows = [r for r in rows if r is rows[0] or r["mask"].any()]
    for r in rows:
        r["area"], r["box"], r["moves"] = int(r["mask"].sum()), part_own._box(r["mask"]), part_own._followers(r, rows)
    return rows


def _masks(rows, like):
    import numpy as np
    return np.any([r["mask"] for r in rows], axis=0) if rows else np.zeros_like(like)


def _hands(found, limbs, figure, points):
    """[(mask, row)]: the hands of this figure and the arm or hand row each belongs to."""
    import layer_own
    import numpy as np
    import part_own

    out = []
    masks = [m for score, m in found if score >= FOUND and (m & figure).sum() > 0.5 * m.sum()]
    masks += [r["mask"] for r in limbs if part_own.part_kind(r) == HAND and not any((r["mask"] & m).any() for m in masks)]
    y, x = np.indices(figure.shape)
    for side in "lr":                                       # a hand no one named: a disc beyond the wrist
        elbow, wrist = (points.get(f"{side}_{n}", (0, 0, 0)) for n in ("elbow", "wrist"))
        if min(elbow[2], wrist[2]) >= 0.3:
            fore = np.subtract(wrist[:2], elbow[:2])
            at, r = np.add(wrist[:2], 0.25 * fore), 0.3 * float(np.hypot(*fore))
            disc = np.hypot(x - at[0], y - at[1]) <= r
            if not any((disc & m).any() for m in masks):
                masks.append(disc & figure)
    for m in masks:
        wide = layer_own.grow(m, 3)
        best = max(limbs, key=lambda r: int((wide & r["mask"]).sum()), default=None)
        if best is not None and (wide & best["mask"]).any():
            out.append((m, best))
    return out


def _sleeve(mask, limbs, points):
    """True for a find that is the arm's own cloth: it lies on the arm and round the elbow."""
    arm = _masks(limbs, mask)
    h, w = mask.shape
    spots = [points[n] for n in ("l_elbow", "r_elbow") if n in points and points[n][2] >= 0.3]
    return bool((mask & arm).sum() > 0.6 * mask.sum() and any(0 <= x < w and 0 <= y < h and mask[int(y), int(x)] for x, y, _ in spots))


def _hangs(mask, trunk, points):
    """True for a bag whose strap goes over the body near the shoulders."""
    import numpy as np
    ys, _ = np.nonzero(mask & trunk)
    if len(ys) < 0.1 * mask.sum():
        return False
    at = {n: points[n][1] for n in ("l_shoulder", "r_shoulder", "l_hip", "r_hip") if n in points and points[n][2] >= 0.3}
    rows = np.nonzero(trunk)[0]
    if len(at) == 4:
        high, low = (at["l_shoulder"] + at["r_shoulder"]) / 2, (at["l_hip"] + at["r_hip"]) / 2
    else:
        high, low = rows.min(), rows.max()
    return bool(ys.min() <= high + 0.35 * (low - high))


def _whole(mask):
    """Without thin cracks and pinholes."""
    import numpy as np
    from scipy import ndimage
    r = max(2, round(0.003 * float(np.hypot(*mask.shape))))
    return ndimage.binary_closing(np.pad(mask, r + 1), iterations=r)[r + 1:-r - 1, r + 1:-r - 1] | mask
