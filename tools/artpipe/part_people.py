"""Several people in one mask, and whether the pieces of a person are all there. The people detector and the pose
model run on the CPU; without them (`Pose.missing`) nothing is split and only the shape checks remain.

- `split_figures` turns a mask that holds several people into one row per person, the main figure first.
- `check` compares pieces with the pose: a part the pose sees but no piece holds, a head without its face, a limb that
  covers little of its bones, a scattered piece. What it says goes into `report["findings"]`.
"""

from __future__ import annotations

DETECTED = 0.5       # detector score of a person
FAINT = 0.2          # score of something that may be a person
CRUMB = 0.005        # a separate find this small, as a share of the person's box, is not a piece of that person
FILLED = 0.2         # share of a person's box the mask fills when that person is in the mask
SHARE = 0.03         # a person under this share of the main one is left out, not split into parts
OFF_CENTRE = 0.5     # how much a figure at the picture's border loses against one of its size in the middle
SEEN = 0.45          # pose confidence of a body point that is there to see
FACE = 0.6           # share of the face that a head has to hold
BONES = 0.35         # share of the visible bones that a limb's pieces have to hold
SCATTERED = 0.5      # share of a piece in its largest patch under which it is scattered
SMALL = 0.08         # share of its largest sibling under which a piece is far too small
SECOND = 0.25        # share of the own head from which a patch beside it can be a neighbour's head
NECK_WIDE = 0.04     # contacts narrower than twice this, in head sizes, do not make two heads one
LINES = {"arm": ("shoulder", "elbow", "wrist"), "leg": ("hip", "knee", "ankle")}
# Points that show a part. A shoulder or hip alone does not: the arm or leg may be behind the body or off the picture.
SHOWS = {"arm": ("elbow", "wrist"), "leg": ("knee", "ankle"), "hand": ("hand_wrist", "middle_1", "index_1"), "foot": ("ankle", "big_toe", "heel")}
HOLDS = {"arm": ("arm", "upper_arm", "forearm", "hand"), "leg": ("leg", "upper_leg", "lower_leg", "foot"), "hand": ("hand",), "foot": ("foot",)}
# Asked on its own, a hand or foot row is needed; within a whole limb it is part of it.
FACE_STEMS = ("eye", "nose", "brow", "eyelid", "nose_bridge", "nose_base", "mouth_outer", "mouth_inner")


class Pose:
    """The keypoints block, loaded once. `missing` says why there is none."""

    def __init__(self):
        self.missing, self._estimator, self._found = None, None, {}

    def _try(self, work, empty):
        import keypoints
        if self.missing:
            return empty
        try:
            self._estimator = self._estimator or keypoints.Estimator()
            return work(self._estimator)
        except (ImportError, OSError, RuntimeError) as exc:         # an extra sign never stops the split
            self.missing = str(exc)[:300]
            return empty

    def people(self, rgb, least=DETECTED):
        """[(box, score)] of the people in the picture, best first."""
        return self._try(lambda e: [(b, s) for k, b, s in e.found(rgb) if k == "person" and s >= least], [])

    def points(self, rgb, mask):
        """{point: (x, y, confidence)} of the person that fills `mask`; {} where there is none. The detector misses
        some drawn people: then the pose counts if it sees nearly all joints surely and inside the mask."""
        import numpy as np
        ys, xs = np.nonzero(mask)
        own = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        known = any(_iou(box, own) >= 0.5 for box, _ in self.people(rgb))

        def work(estimator):
            import keypoints
            doc = keypoints.detect(np.dstack([rgb, np.full(mask.shape, 255, np.uint8)]), subject="person", box=own,
                                   min_confidence=0.05, estimator=estimator)
            return {k: (v["x"], v["y"], v["confidence"]) for s in doc["subjects"][:1] for k, v in s["points"].items()}
        points = self._try(work, {})
        return points if known or whole_pose(points, mask) else {}


def saved_pose(document, mask):
    """Match a saved pose to a figure mask and return usable coordinates plus the full joint facts."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    if not xs.size:
        return {}, None
    box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    candidates = [(i, row, _iou(box, row["box"])) for i, row in enumerate(document["subjects"])
                  if row["kind"] == "person"]
    ranked = sorted((r for r in candidates if r[2] > 0), key=lambda r: r[2], reverse=True)
    if not ranked or len(ranked) > 1 and ranked[0][2] == ranked[1][2]:
        return {}, None
    index, row, _ = ranked[0]
    trusted = {name: (p["x"], p["y"], p["confidence"]) for name, p in row["points"].items()
               if p.get("seen") is not False and p.get("in_mask") is not False}
    return trusted, {"subject": index, "engine": row.get("engine", document.get("engine")), "points": row["points"]}


def whole_pose(points, mask):
    """True when at least ten of the twelve joints of arms and legs are sure and lie inside the mask."""
    h, w = mask.shape
    joints = [points.get(f"{side}_{n}", (0, 0, 0)) for side in "lr" for line in LINES.values() for n in line]
    return sum(c >= SEEN and 0 <= x < w and 0 <= y < h and mask[int(y), int(x)] > 0.5 for x, y, c in joints) >= 10


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def _window(box, shape):
    h, w = shape
    return slice(max(0, int(box[1])), min(h, round(box[3]))), slice(max(0, int(box[0])), min(w, round(box[2])))


def in_mask(people, mask):
    """The people whose box the mask fills enough to be in it."""
    return [(box, s) for box, s in people if mask[_window(box, mask.shape)].size and mask[_window(box, mask.shape)].mean() >= FILLED]


def split_figures(image, row, count, *, find, pose):
    """[row, ...] for the `count` main people in the mask of `row`, and facts. One person, or none, gives `row` back.

    find(image, row): masks of the separate people, any order (`segmented`). The first figure keeps the row's name, the
    others are NAME_2, NAME_3, by size and nearness to the middle. facts: {"people", "left_out", "all"?: the mask of everyone}."""
    import numpy as np
    from PIL import Image
    import part_own

    with Image.open(image) as im:
        rgb = np.ascontiguousarray(np.asarray(im.convert("RGB")))
    mask = row["mask"] > 0.5
    people = in_mask(pose.people(rgb), mask)
    if len(people) < 2:
        return [row], {"people": len(people), "left_out": []}
    singles = _by_person([m for m in ((np.asarray(m) > 0.5) & mask for m in find(image, row)) if m.any()],
                         [box for box, _ in pose.people(rgb, FAINT)])       # half hidden people must not end up in others
    if len(singles) < 2:
        return [row], {"people": len(people), "left_out": [], "why": "the segmenter sees them as one"}
    h, w = mask.shape

    def weight(m):
        ys, xs = np.nonzero(m)
        off = np.hypot((xs.mean() - w / 2) / (w / 2), (ys.mean() - h / 2) / (h / 2)) / np.sqrt(2)
        return len(xs) * (1 - OFF_CENTRE * off)
    singles.sort(key=weight, reverse=True)
    _give_rest(mask, singles, [box for box, s in pose.people(rgb, FAINT) if s < DETECTED])
    small = [m.sum() < SHARE * singles[0].sum() for m in singles]
    chosen = [m for m, s in zip(singles, small) if not s][:count]
    rows = []
    for i, m in enumerate(chosen, 1):
        name = row["name"] if i == 1 else f"{row['name']}_{i}"
        rows.append({**row, "name": name, "mask": np.where(m, row["mask"], 0).astype(np.float32), "box": part_own._box(m)})
    everyone = np.any(singles, axis=0)
    left = [m for m in singles if not any(m is c for c in chosen)]
    return rows, {"people": len(singles), "all": everyone, "left_out": [{"box": part_own._box(m), "area": int(m.sum())} for m in left]}


def _by_person(pieces, boxes):
    """One mask per person: a thing held in front cuts a person into pieces, which lie in one detected box."""
    import numpy as np
    import part_own

    groups = {}
    for i, m in enumerate(pieces):
        own, size = part_own._box(m), m.sum()
        fits = [(_iou(b, own), k) for k, b in enumerate(boxes) if m[_window(b, m.shape)].sum() >= 0.7 * size]
        if fits:
            (x0, y0, x1, y1), k = boxes[max(fits)[1]], max(fits)[1]
            if size < CRUMB * (x1 - x0) * (y1 - y0):         # somebody far behind, seen past this one
                k = f"piece {i}"
        groups.setdefault(k if fits else f"piece {i}", []).append(m)
    return [np.any(g, axis=0) for g in groups.values()]


def _give_rest(mask, singles, faint):
    """What no person owns goes to the person it touches along the longest border: a bag, a loose sleeve. A patch that
    touches nobody, or that is a person the detector half sees (`faint` boxes), belongs to nobody."""
    import layer_own
    import numpy as np
    import part_own

    rest, n = part_own._label(mask & ~np.any(singles, axis=0))
    edges = [layer_own.grow(m, 2) & (rest > 0) for m in singles]
    touch = np.array([np.bincount(rest[e], minlength=n + 1) for e in edges])
    size = np.bincount(rest.ravel(), minlength=n + 1)
    for k in range(1, n + 1):
        best = int(touch[:, k].argmax())
        if any(_iou(b, part_own._box(rest == k)) >= 0.3 for b in faint):
            continue
        if touch[best, k] and size[k] < 0.5 * singles[best].sum():
            singles[best] |= rest == k


def segmented(folder, *, engine="sam3", **options):
    """A `find` for `split_figures`: the segmenter's separate finds of "person", also the small ones."""
    def find(image, row):
        import numpy as np
        from PIL import Image
        import segment
        doc = segment.segment_batch([{"image": str(image), "out": str(folder), "parts": {"person": {"phrases": ["person"], "singular": False}}}],
                                    engine=engine, mask_mode="soft", overlap="allow", clip_foreground="none", instances=True, **options)[0]
        out = []
        for one in next((p.get("instances") or [] for p in doc["parts"] if p["name"] == "person"), []):
            with Image.open(folder / one["mask"]) as im:
                out.append(np.asarray(im.convert("L").resize(row["mask"].shape[::-1])) > 127)
        return out
    return find


def join_sides(rows, points):
    """A person has two arms and two legs. More finds of one word are pieces of the same limb, cut by something held in
    front, or a second find: each goes to the side of the pose it lies on, and pieces of one side become one row."""
    import numpy as np
    import part_find
    import part_own

    out = list(rows)
    for word in LINES:
        mine = [r for r in out if part_own.base_word(r["name"]) == word]
        lines = {s: [points[f"{s}_{j}"][:2] for j in LINES[word] if points.get(f"{s}_{j}", (0, 0, 0))[2] >= SEEN] for s in "lr"}
        if len(mine) < 3 or min(map(len, lines.values())) < 2:
            continue
        sides = {}
        for r in mine:
            ys, xs = np.nonzero(r["mask"] > 0.5)
            at = np.stack([xs, ys], 1).astype(np.float32)
            far = {s: float(part_find._to_line(at, line).mean()) for s, line in lines.items()}
            sides.setdefault(min(far, key=far.get), []).append(r)
        for same in sides.values():
            keep = max(same, key=lambda r: (r["mask"] > 0.5).sum())
            for r in same:
                if r is not keep:
                    keep["mask"] = np.maximum(keep["mask"], r["mask"])
                    out = [o for o in out if o is not r]
        left = [r for r in out if part_own.base_word(r["name"]) == word]
        for i, r in enumerate(left, 1):
            r["name"] = f"{word}_{i}" if len(left) > 1 else word
    return out


# -- checking -------------------------------------------------------------------------------------------------------------

def check(rows, figure, points, asked, told=()):
    """(parts, findings): one line per asked part of a person, and a sentence for all that looks wrong.

    rows: `part_own.own_parts` rows, the body first. points: the pose, {} where the figure is no person; then only the
    shape of the pieces is judged. told: limbs ("lleg") whose missing length `part_short` judges.
    parts: {"name", "status", "why"?} with status found, not_visible or missed."""
    import layer_own
    import numpy as np
    import part_own

    figure = np.asarray(figure) > 0.5
    pieces, parts, findings = {}, [], []
    for r in rows[1:]:
        pieces.setdefault(part_own.base_word(r["name"]), []).append(r)
    near = layer_own.grow(figure, max(2, round(0.005 * float(np.hypot(*figure.shape)))))

    def at(name):
        p = points.get(name)
        ok = p and p[2] >= SEEN and 0 <= p[0] < figure.shape[1] and 0 <= p[1] < figure.shape[0] and near[int(p[1]), int(p[0])]
        return np.array(p[:2]) if ok else None

    for word in asked:
        mine = pieces.get(word, [])
        if word == "arm" or word == "leg":
            mine = [r for part in HOLDS[word][:-1] for r in pieces.get(part, [])]
        if word == part_own.HEAD:
            seen = [p for p in (at(n) for n in points if _stem(n) in FACE_STEMS) if p is not None]
            if len(seen) >= 6:
                face = _hull(seen, figure.shape) & figure
                held = np.any([r["mask"] for r in rows[1:] if r["name"] in _with(mine, rows)] or [np.zeros(figure.shape, bool)], axis=0)
                share = float((face & held).sum()) / max(1, int(face.sum()))
                if mine and share < FACE:
                    findings.append(f"head: it holds only {share:.0%} of the face the pose sees")
                hair = np.any([r["mask"] for r in pieces.get("hair", [])] or [np.zeros(figure.shape, bool)], axis=0)
                if mine and _second_head(held | hair, hair, seen, [at("l_shoulder"), at("r_shoulder")]):
                    findings.append("head: part of it lies beside this person's own neck and shoulders, probably a neighbour's head")
            parts.append(_line(word, mine, len(seen) >= 6 or None if points else None, findings, bool(points)))
            continue
        if word not in SHOWS:
            parts.append(_line(word, mine, None, findings, bool(points)))
            continue
        held = np.any([r["mask"] for w in HOLDS[word] for r in pieces.get(w, [])] or [np.zeros(figure.shape, bool)], axis=0)
        wide = layer_own.grow(held, max(3, round(0.008 * float(np.hypot(*figure.shape)))))
        seen, lost = 0, []
        for side in "lr":
            spots = [p for p in (at(f"{side}_{n}") for n in SHOWS[word]) if p is not None]
            if len(spots) < min(2, len(SHOWS[word])):
                continue
            seen += 1
            if not any(wide[int(y), int(x)] for x, y in spots):
                lost.append({"l": "left", "r": "right"}[side])
            elif word in LINES:
                if side + word in told:
                    continue
                line = _line_in([at(f"{side}_{n}") for n in LINES[word]], figure)
                other = np.any([r["mask"] for w, rs in pieces.items() if w not in HOLDS[word] for r in rs] or [np.zeros(figure.shape, bool)], axis=0)
                line = [(x, y) for x, y in line if not other[y, x]]          # another limb or the head lies over it
                if len(line) >= 10 and np.mean([wide[y, x] for x, y in line]) < BONES:
                    findings.append(f"{word}: the {'left' if side == 'l' else 'right'} one covers little of its length")
        if mine and lost:
            findings.append(f"{word}: the {' and the '.join(lost)} one is visible but in no piece")
        parts.append(_line(word, mine, bool(seen), findings, bool(points)))
    for word, mine in pieces.items():
        mine = [r for r in mine if not r.get("strands")]
        if not mine:
            continue
        most = max(r["area"] for r in mine)
        for r in mine:
            label, n = part_own._label(r["mask"])
            largest = np.bincount(label.ravel())[1:].max() if n else 0
            if n > 1 and largest < SCATTERED * r["area"]:
                findings.append(f"{r['name']}: it is scattered over {n} patches")
            if r["area"] < SMALL * most:
                findings.append(f"{r['name']}: it is far smaller than the other {word}")
    return parts, findings


def _line(word, mine, seen, findings, person):
    if mine:
        return {"name": word, "status": "found", "pieces": len(mine)}
    if seen:
        findings.append(f"{word}: visible in the picture, but not found")
        return {"name": word, "status": "missed", "why": "the pose sees it, the finder does not"}
    why = "the pose does not see it either" if person and seen is False else "the finder saw none"
    return {"name": word, "status": "not_visible" if person and seen is False else "not_found", "why": why}


def _second_head(head, hair, face, shoulders):
    """True when a sizeable patch of the head holds none of the face points and does not lie over the shoulders."""
    import cv2
    import numpy as np
    import part_own

    if any(p is None for p in shoulders):
        return False
    core = cv2.distanceTransform(head.astype(np.uint8), cv2.DIST_L2, 5) > NECK_WIDE * float(head.sum()) ** 0.5
    label, n = part_own._label(core)
    points = np.bincount([label[int(y), int(x)] for x, y in face], minlength=n + 1)
    points[0] = 0
    if n < 2 or not points.any():
        return False
    own = label == points.argmax()
    left, right = sorted(float(p[0]) for p in shoulders)
    for i in range(1, n + 1):
        patch = label == i
        if points[i] or patch.sum() < SECOND * own.sum() or hair[patch].mean() > 0.5:       # loose hair is no head
            continue
        if not left <= np.nonzero(patch)[1].mean() <= right:
            return True
    return False


def _stem(point):
    import part_levels
    return part_levels._stem(point)


def _with(mine, rows):
    """Names of these rows and all that hangs from them."""
    return {r["name"] for r in mine} | {n for r in mine for n in r["moves"]}


def _hull(points, shape):
    import cv2
    import numpy as np
    out = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.asarray(points, np.float32).round().astype(np.int32)), 1)
    return out > 0


def _line_in(joints, figure):
    """Pixels along the bones between neighbouring joints that are known, inside the figure."""
    import numpy as np
    out = []
    for a, b in zip(joints, joints[1:]):
        if a is not None and b is not None:
            steps = np.linspace(0, 1, max(2, int(np.hypot(*(b - a)))))[:, None]
            out += [(int(x), int(y)) for x, y in a + (b - a) * steps]
    h, w = figure.shape
    return [(x, y) for x, y in out if 0 <= x < w and 0 <= y < h and figure[y, x]]
