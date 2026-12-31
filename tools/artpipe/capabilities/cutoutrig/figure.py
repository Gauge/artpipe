"""Read a cut figure: the joints of every limb, the view it is drawn in, and what each part hides under its neighbour.

Angles are measured from straight down, in degrees, positive towards the front of the figure (side views) or away
from its middle (front and back views), so a motion can name the pose it wants whatever pose was drawn.
"""
import math

import numpy as np

VIEWS = ("front", "back", "three_quarter", "side")
CHAINS = {"arm": ("shoulder", "elbow", "wrist"), "leg": ("hip", "knee", "ankle")}
TIPS = {"leg": ("big_toe", "small_toe")}
SURE = 0.4           # summed confidence of the points a limb needs before the pose names its joints
BENT = 50            # an elbow drawn bent by more degrees than this keeps its bend: straightened, it would smear
FLAT = 0.3           # a turned figure with shoulders or hips wider than this share of its trunk is seen in three quarters


def _mask_size(masks):
    for m in masks.values():
        if m is not None:
            return (m.shape[1], m.shape[0])
    return (256, 256)


def _limb_kind(part, kinds=None):
    """Structural limb kind (`arm`, `leg`, or None) from an explicit map or part field — never English words."""
    if kinds is not None:
        return kinds.get(part["name"])
    if part.get("part"):
        from part_own import part_kind
        kind = part_kind(part)
        return "arm" if kind in ("upper_arm", "forearm") else kind if kind in CHAINS else None
    raw = part.get("limb_kind") or part.get("kind")
    return raw if raw in CHAINS else None


def classify(parts, masks, points=None, size=None, root=None):
    """Map every part name to `arm`, `leg`, or None from explicit part fields, pose keypoints, and tree geometry.
    Never reads English words from part names."""
    from scipy import ndimage
    points = points or {}
    size = size or _mask_size(masks)
    r = max(2, round(0.015 * math.hypot(*size)))
    if root is not None:
        root_name = root
    else:
        roots = [p for p in parts if "parent" in p and p["parent"] is None]
        root_name = roots[0]["name"] if len(roots) == 1 else None
    root_mask = masks.get(root_name) if root_name else None
    trunk_core = None
    root_box = None
    if root_mask is not None and root_mask.any():
        # Use the trunk's main connected component so detached boots/scraps do not stretch root_box.
        lab, n_cc = ndimage.label(root_mask, structure=np.ones((3, 3)))
        if n_cc > 1:
            sizes = np.bincount(lab.ravel())[1:]
            trunk_core = lab == (int(np.argmax(sizes)) + 1)
        else:
            trunk_core = root_mask
        rys, rxs = np.nonzero(trunk_core)
        root_box = (int(rxs.min()), int(rys.min()), int(rxs.max()) + 1, int(rys.max()) + 1)
    elif root_name is not None:
        rp = next((p for p in parts if p["name"] == root_name), None)
        if rp and rp.get("box"):
            root_box = tuple(rp["box"])
    kinds = {}
    for p in parts:
        name = p["name"]
        if name == root_name or p.get("held_by") is not None:
            kinds[name] = None
            continue
        explicit = _limb_kind(p)
        if explicit or p.get("part"):       # a part that says what it is, a skirt too, is never guessed from its place
            kinds[name] = explicit
            continue
        if p.get("area", 0) <= 0:
            kinds[name] = None
            continue
        mask = masks.get(name)
        if mask is None or not mask.any():
            kinds[name] = None
            continue
        # 1. Pose keypoints inside or near this part's mask.
        if points:
            arm_score = max(
                (sum(points[f"{s}_{n}"][2] for n in ("elbow", "wrist")
                     if f"{s}_{n}" in points and points[f"{s}_{n}"][2] >= 0.15 and _near(mask, points[f"{s}_{n}"], r))
                 + (0.35 * points[f"{s}_shoulder"][2]
                    if f"{s}_shoulder" in points and points[f"{s}_shoulder"][2] >= 0.15 and _near(mask, points[f"{s}_shoulder"], r) else 0.0)
                 for s in "lr"),
                default=0.0,
            )
            leg_score = max(
                (sum(points[f"{s}_{n}"][2] for n in ("knee", "ankle", "big_toe", "small_toe")
                     if f"{s}_{n}" in points and points[f"{s}_{n}"][2] >= 0.15 and _near(mask, points[f"{s}_{n}"], r))
                 + (0.35 * points[f"{s}_hip"][2]
                    if f"{s}_hip" in points and points[f"{s}_hip"][2] >= 0.15 and _near(mask, points[f"{s}_hip"], r) else 0.0)
                 for s in "lr"),
                default=0.0,
            )
            head_score = sum(
                points[n][2] for n in ("nose", "l_ear", "r_ear", "l_eye", "r_eye")
                if n in points and points[n][2] >= 0.15 and _near(mask, points[n], r)
            )
            if head_score > max(arm_score, leg_score) and head_score >= 0.25:
                kinds[name] = None
                continue
            if arm_score >= 0.25 and arm_score > leg_score:
                kinds[name] = "arm"
                continue
            if leg_score >= 0.25 and leg_score > arm_score:
                kinds[name] = "leg"
                continue
        # 2. Tree + geometry fallback for direct children of the trunk when keypoints are absent or obscured.
        if root_box is not None and (p.get("parent") in (root_name, None) or root_name is None):
            tx0, ty0, tx1, ty1 = root_box
            th, tw = max(1.0, ty1 - ty0), max(1.0, tx1 - tx0)
            # Use the part's main connected component so stray strokes inside the trunk don't misplace a head.
            plab, pn = ndimage.label(mask, structure=np.ones((3, 3)))
            if pn > 1:
                psizes = np.bincount(plab.ravel())[1:]
                part_core = plab == (int(np.argmax(psizes)) + 1)
            else:
                part_core = mask
            ys, xs = np.nonzero(part_core)
            py_min, py_max, py_mean = float(ys.min()), float(ys.max()), float(ys.mean())
            px_mean = float(xs.mean())
            if p.get("joint"):
                ay = float(p["joint"]["y"])
            elif trunk_core is not None:
                touch = part_core & ndimage.binary_dilation(trunk_core, iterations=4)
                ay = float(np.median(np.nonzero(touch)[0])) if touch.any() else py_min
            else:
                ay = py_min
            if py_mean < ty0 + 0.15 * th and py_max <= ty0 + 0.45 * th:
                kinds[name] = None
            elif ay >= ty0 + 0.50 * th and py_max > ty1 + 0.10 * th:
                kinds[name] = "leg"
            elif ay < ty0 + 0.55 * th and py_max > ty0 + 0.25 * th and (
                abs(px_mean - (tx0 + tx1) / 2.0) > 0.35 * tw or py_max > ty0 + 0.45 * th
            ):
                kinds[name] = "arm"
            else:
                kinds[name] = None
        else:
            kinds[name] = None
    return kinds


def head_part(part, mask, trunk, points):
    """A declared head, a face landmark, or a part predominantly above the torso."""
    from part_own import part_kind
    kind = part_kind(part) or part.get("kind")
    if kind:
        return kind == "head"
    if not mask.any():
        return False
    radius = max(2, round(.015 * math.hypot(*mask.shape)))
    landmarks = [points[n] for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear")
                 if n in points and points[n][2] >= .25]
    if landmarks:
        return any(_near(mask, point, radius) for point in landmarks)
    ys = np.nonzero(trunk)[0]
    return bool(len(ys) and np.median(np.nonzero(mask)[0]) < ys.min())


def whole_limbs(parts, masks, points=None, size=None):
    """The parts with every distal limb end (hand/foot) that is a part of its own joined to its parent limb:
    limbs bend as a whole, and what hangs on a hand hangs on that arm. Decided from the part tree, keypoints
    and mask adjacency — never from English words in part names."""
    from part_own import part_kind
    from scipy import ndimage
    kinds = classify(parts, masks, points, size)
    roots = [p for p in parts if p.get("parent") is None]
    root_name = roots[0]["name"] if len(roots) == 1 else None
    by_name = {p["name"]: p for p in parts}
    into = {}
    for p in parts:
        name, parent = p["name"], p.get("parent")
        if not parent or parent not in by_name or p.get("held_by") is not None:
            continue
        p_kind = kinds.get(parent)
        if p_kind not in CHAINS:
            continue
        if kinds.get(name) in CHAINS and kinds[name] != p_kind:
            continue
        said = part_kind(p)
        if said and said not in ("hand", "foot") and kinds.get(name) != p_kind:
            continue        # a sleeve or a strap that says so is no end of the limb
        if name not in masks or parent not in masks:
            continue
        child_mask, parent_mask = masks[name], masks[parent]
        if not child_mask.any() or not parent_mask.any():
            continue
        # Only merge a direct distal child attached to a root-level limb (never a separate prop).
        if root_name is not None and by_name[parent].get("parent") != root_name:
            continue
        touches = bool((child_mask & ndimage.binary_dilation(parent_mask, iterations=4)).any())
        if touches and int(child_mask.sum()) <= 1.25 * int(parent_mask.sum()):
            into[name] = parent
    out = []
    for p in ({**p, "parent": into.get(p["parent"], p["parent"])} for p in parts if p["name"] not in into):
        if p.get("held_by"):
            p["held_by"] = list(dict.fromkeys(into.get(n, n) for n in p["held_by"]))
        ends = [n for n, limb in into.items() if limb == p["name"]]
        if ends:
            masks[p["name"]] = np.any([masks[n] for n in (p["name"], *ends)], axis=0)
            ys, xs = np.nonzero(masks[p["name"]])
            p.update(area=len(xs), box=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
        out.append(p)
    return out


def _at(points, name, least=0.0):
    p = points.get(name)
    return np.array(p[:2], float) if p and p[2] >= least else None


def _near(mask, p, r):
    h, w = mask.shape
    x, y = int(p[0]), int(p[1])
    return bool(mask[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)].any())


class Course:
    """A limb as a line from its joint to its far end, `lead` px of it hidden before the visible part starts."""

    def __init__(self, limb, joint, lead=0.0):
        from part_joints import along
        way = along(limb, joint)
        if np.isfinite(way).sum() < .1 * limb.sum():        # the joint lies at a crumb that is cut off from the limb
            from scipy import ndimage
            label, _ = ndimage.label(limb, structure=np.ones((3, 3)))
            way = along(label == np.argmax(np.bincount(label.ravel())[1:]) + 1, joint)
        self.ys, self.xs = np.nonzero(np.isfinite(way))
        self.d = way[self.ys, self.xs] + lead
        self.far = float(self.d.max())

    def at(self, share, wide=.035):
        """Middle of the limb this far along it."""
        k = np.abs(self.d / self.far - share) <= wide
        k = k if k.any() else np.abs(self.d / self.far - share) <= np.abs(self.d / self.far - share).min() + .02
        return np.array([self.xs[k].mean(), self.ys[k].mean()]) + .5

    def share(self, p):
        """How far along the limb a point lies."""
        near = np.argsort(np.hypot(self.xs - p[0], self.ys - p[1]))[:25]
        return float(np.median(self.d[near]) / self.far)


def _off(at, a, b):
    """Distance of points from the line a-b."""
    t = np.clip((at - a) @ (b - a) / max(1e-6, (b - a) @ (b - a)), 0, 1)
    return np.hypot(*(at - a - t[:, None] * (b - a)).T)


def shoulders(parts, masks, points, size, kinds=None):
    """An arm that lies bent over the trunk may touch it most at the wrist, and partsplit then calls that the joint.
    With a sure pose the arm starts at the end of its upper arm that is nearest to the shoulder."""
    kinds = kinds if kinds is not None else classify(parts, masks, points, size)
    r = max(2, round(0.012 * math.hypot(*size)))
    for p in parts:
        if _limb_kind(p, kinds) != "arm" or not p["joint"]:
            continue
        mask, joint = masks[p["name"]], np.array([p["joint"]["x"], p["joint"]["y"]], float)
        sides = []
        for s in "lr":
            line = [_at(points, f"{s}_{n}", .3) for n in CHAINS["arm"]]
            if all(q is not None for q in line) and all(_near(mask, q, r) for q in line[1:]):
                sides.append((sum(points[f"{s}_{n}"][2] for n in CHAINS["arm"][1:]), line))
        if not sides:
            continue
        shoulder, elbow, wrist = max(sides, key=lambda v: v[0])[1]
        if np.linalg.norm(joint - shoulder) <= np.linalg.norm(joint - wrist):
            continue
        ys, xs = np.nonzero(mask)
        at = np.stack([xs, ys], 1) + .5
        upper = at[_off(at, shoulder, elbow) < _off(at, elbow, wrist)]
        if len(upper) < 12:
            continue
        along_ = (upper - shoulder) @ (elbow - shoulder)
        x, y = upper[along_ <= np.quantile(along_, .1)].mean(0)
        p["joint"] = {"x": float(x), "y": float(y)}


def stub(part, mask, points, kind=None):
    """True for an arm of which only the far end shows: the pose sees no elbow, and the piece is short against the way
    up to the shoulder. Nothing tells how such an arm runs, so it moves with the trunk."""
    limb_kind = kind if kind is not None else _limb_kind(part)
    if limb_kind != "arm" or not part["joint"]:
        return False
    joint = np.array([part["joint"]["x"], part["joint"]["y"]], float)
    side = min("lr", key=lambda s: math.dist(points[f"{s}_wrist"][:2], joint) if f"{s}_wrist" in points else 1e9)
    shoulder = _at(points, f"{side}_shoulder", .3)
    if shoulder is None or _at(points, f"{side}_elbow", .3) is not None:
        return False
    ys, xs = np.nonzero(mask)
    return bool(np.hypot(xs - joint[0], ys - joint[1]).max() < .75 * np.linalg.norm(joint - shoulder))


def holding(rows, parts):
    """An arm that holds something keeps the pose it is drawn in, or the pot would spill: alone it swings a little, two
    arms at one thing move with the trunk, and so does that thing."""
    for p in parts:
        arms = [r for r in rows if r["word"] == "arm" and r["name"] in p.get("held_by", ())]
        for r in arms:
            r["still"] = r["still"] or len(arms) > 1
            r["bent"] = not r["still"]
            r["holds"] = True
    return rows


def behind(mask, thing):
    """Where a part goes on behind a thing that hides its middle: pixels of the thing with the part on both sides."""
    def sides(axis):
        return np.logical_or.accumulate(mask, axis) & np.flip(np.logical_or.accumulate(np.flip(mask, axis), axis), axis)
    return thing & (sides(0) | sides(1))


def across(body, part):
    """Where the body goes on behind a part that is drawn before it, as a beard before the chest: the body is seen left
    and right of it in the same row. Slivers of the body beside a part do not count."""
    from scipy import ndimage
    solid = ndimage.binary_opening(np.pad(body, 2), iterations=2)[2:-2, 2:-2]
    return part & np.logical_or.accumulate(solid, 1) & np.logical_or.accumulate(solid[:, ::-1], 1)[:, ::-1]


def limbs(parts, masks, points, size, hips=None, upright=False, kinds=None):
    """One row per arm and leg: {name, word, side, root, mid, end, tip, half, joints, pose}. `joints` says where the
    knee or elbow comes from: pose or shape. `upright`: a leg without a sure knee is a straight one (front views)."""
    kinds = kinds if kinds is not None else classify(parts, masks, points, size)
    r = max(2, round(0.012 * math.hypot(*size)))
    rows = [p for p in parts if _limb_kind(p, kinds) and p["area"] > 0]
    out = []
    for kind, chain in CHAINS.items():
        mine = [p for p in rows if _limb_kind(p, kinds) == kind]

        def score(part, side):
            return sum(points[f"{side}_{n}"][2] for n in chain[1:]
                       if f"{side}_{n}" in points and _near(masks[part["name"]], points[f"{side}_{n}"], r))
        pairs = {}
        if len(mine) == 2:
            straight = score(mine[0], "l") + score(mine[1], "r")
            crossed = score(mine[0], "r") + score(mine[1], "l")
            pairs = dict(zip((p["name"] for p in mine), "lr" if straight >= crossed else "rl"))
        got = []
        for part in mine:
            side = pairs.get(part["name"]) or max("lr", key=lambda s: score(part, s))
            got.append(_root(part, kind, side, score(part, side), masks[part["name"]], points, r, (hips or {}).get(part["name"])))
        out += [{**_joints(g, masks[g["name"]], points, r, upright), "still": stub(p, masks[p["name"]], points, kind=kind)} for g, p in zip(got, mine)]
    for row in out:
        bend = angle(row["root"], row["mid"], 1) - angle(row["mid"], row["end"], 1)
        row["bent"] = row["word"] == "arm" and not row["still"] and row["joints"] == "pose" and abs((bend + 180) % 360 - 180) > BENT
    return holding(out, parts)


def _root(part, kind, side, sure, mask, points, r, given=None):
    joint = part["joint"] and np.array([part["joint"]["x"], part["joint"]["y"]], float)
    if joint is None:
        ys, xs = np.nonzero(mask)
        joint = np.array([xs[ys <= ys.min() + r].mean(), ys.min()], float)
    root = _at(points, f"{side}_{CHAINS[kind][0]}", .15) if sure >= SURE else None
    if root is not None and kind == "arm" and not _near(mask, root, 3 * r):
        root = None                                     # an arm cut far from its shoulder turns where it was cut
    ys = np.nonzero(mask)[0]
    low = max(joint[1] + 3 * r, ys.min() + .4 * np.ptp(ys))     # trousers may be seen up to the waist, above the hip
    if root is not None and kind == "leg" and (root[1] > low or abs(root[0] - joint[0]) > 1.2 * abs(root[1] - joint[1]) + 3 * r):
        root = None                                     # the hip lies above the hem the leg comes out of
    root = joint if root is None else root
    root = root if given is None else given
    return {"name": part["name"], "word": kind, "side": side, "area": part["area"], "joint": joint, "root": root,
            "pose": sure >= SURE, "course": Course(mask, joint, float(np.linalg.norm(joint - root)))}


def _joints(row, mask, points, r, upright=False):
    kind, side, root, course = row["word"], row["side"], row["root"], row["course"]
    # A short sleeve hides part of the upper arm and a bent arm comes back past its start: a sure elbow stands.
    sure = kind == "arm" and row["pose"] and points.get(f"{side}_elbow", (0, 0, 0))[2] >= .5

    def seen(name, low, high):
        """A pose point, if it lies on this limb (or just above its hem) and where such a joint can be."""
        p = _at(points, f"{side}_{name}", .15)
        if p is None or not (_near(mask, p, r) or np.linalg.norm(p - row["joint"]) < .5 * np.linalg.norm(root - row["joint"])):
            return None
        reach = course.at(.80) - root                   # a pose model that is unsure may put a knee above the hip
        if not sure and (p - root) @ reach < .2 * reach @ reach:
            return None
        return p if low <= course.share(p) <= high else None
    mid, end = seen(CHAINS[kind][1], .08 if sure else .25, .62), seen(CHAINS[kind][2], .5 if sure else .62, .95)
    how = "shape" if mid is None else "pose"
    mid = course.at(.43) if mid is None else mid
    end = course.at(.80) if end is None else end
    # The middle of a strip of cloth, or of a leg that shows only from near its knee down, says nothing about the knee.
    hem = np.linalg.norm(row["joint"] - root) > .6 * np.linalg.norm(mid - root)
    if kind == "leg" and how == "shape" and (upright or hem or seated(mask, root, (root + end) / 2)):
        mid = (root + end) / 2
    toes = [t for n in TIPS.get(kind, ()) if (t := _at(points, f"{side}_{n}", .3)) is not None and _near(mask, t, r)]
    tip = np.mean(toes, axis=0) if toes else course.at(.985)
    axis = (mid - root) / max(1e-6, np.linalg.norm(mid - root))
    # Half the limb's width where it leaves the body, so that a cap of that radius closes the joint.
    ys, xs = np.nonzero(mask)
    if sure and how == "pose":                          # not across a forearm that comes back past the shoulder
        at = np.stack([xs, ys], 1) + .5
        upper = _off(at, root, mid) < _off(at, mid, end)
        ys, xs = (ys[upper], xs[upper]) if upper.sum() > 12 else (ys, xs)
    rel = np.stack([xs, ys], 1) - root
    along, across = rel @ axis, np.abs(rel @ [-axis[1], axis[0]])
    # Of trousers seen up to the waist the top is only a strip beside the shirt: their width shows further down.
    top = along <= max(np.quantile(along, .12), (.6 if kind == "leg" and seated(mask, root, mid) else .35) * np.linalg.norm(mid - root))
    half = float(np.clip(np.quantile(across[top], .9) if top.any() else r, r, .5 * np.linalg.norm(mid - root) + r))
    out = {**row, "mid": mid, "end": end, "tip": tip, "half": half, "joints": how}
    del out["course"]
    if kind == "leg":
        out["sole"] = _sole(mask, mid, end, tip)
    return out


def seated(mask, root, mid):
    """True for a leg whose own cloth is seen up to the hip."""
    return bool(np.nonzero(mask)[0].min() <= root[1] + .2 * np.linalg.norm(mid - root))


def _sole(mask, mid, end, tip):
    """Direction heel to toe of a foot as drawn: the long axis of what lies beyond the ankle."""
    ys, xs = np.nonzero(mask)
    p = np.stack([xs, ys], 1).astype(float)
    shin = (end - mid) / max(1e-6, np.linalg.norm(end - mid))
    foot = p[((p - end) @ shin > 0) & (np.linalg.norm(p - end, axis=1) < 1.6 * np.linalg.norm(tip - end))]
    if len(foot) < 12:
        return tip - end
    from scipy.spatial import ConvexHull, QhullError
    try:                                                # the sole is the longest straight side of the foot's outline
        hull = foot[ConvexHull(foot).vertices]
    except QhullError:
        return tip - end
    sides = np.roll(hull, -1, axis=0) - hull
    turn = np.arctan2(sides[:, 1], sides[:, 0])
    weight = [np.linalg.norm(sides[np.abs((turn - t + np.pi) % (2 * np.pi) - np.pi) < .2], axis=1).sum() for t in turn]
    best = int(np.argmax([w if np.cross(np.append(s, 0), np.append(end - h, 0))[2] and abs(np.cross(np.append(s, 0), np.append(end - h, 0))[2]) / np.linalg.norm(s) > .3 * np.linalg.norm(tip - end) else 0
                          for w, s, h in zip(weight, sides, hull)]))
    line = sides[best]
    return line if line @ (tip - end) > 0 else -line


def share_hip(rows, points, body, view):
    """Seen from the side both legs turn about one hip, which clothing or the body hides: from the pose, or where the
    two drawn thighs would meet. Returns {leg name: point} or {} when nothing plausible is found."""
    legs = [r for r in rows if r["word"] == "leg"]
    if len(legs) != 2 or view["view"] not in ("side", "three_quarter"):
        return {}
    size = np.mean([np.linalg.norm(r["tip"] - r["joint"]) for r in legs])
    low = min(r["joint"][1] for r in legs)

    def fits(p):
        return p is not None and _near(body, p, 3) and p[1] <= low + .15 * size and p[1] >= low - .75 * size
    pose = [p for n in ("l_hip", "r_hip") if (p := _at(points, n, .1)) is not None]
    at = np.mean(pose, axis=0) if len(pose) == 2 else None
    if not fits(at):
        (a, da), (b, db) = ((r["joint"], r["joint"] - r["mid"]) for r in legs)
        det = da[0] * -db[1] + db[0] * da[1]
        k = ((b - a)[0] * -db[1] + db[0] * (b - a)[1]) / det if abs(det) > 1e-3 * abs(da @ da) else -1
        at = a + k * da if k > 0 else None
    if not fits(at):
        return {}
    spread = 0 if view["view"] == "side" or len(pose) < 2 else .15
    sides = {r["name"]: _at(points, f"{r['side']}_hip", .1) for r in legs}
    return {n: at + (np.array([spread * (p - at)[0], 0]) if spread and p is not None else 0) for n, p in sides.items()}


def sleeves(parts, masks, root, points, lab, kinds=None):
    """Give an arm that was cut at its cuff the sleeve above it: the cloth between shoulder and cuff in the colour the
    cuff has. Nothing changes where that cloth is not clearly one piece. Returns the names of the arms changed."""
    from scipy import ndimage
    kinds = kinds if kinds is not None else classify(parts, masks, points, root=root)
    done = []
    for p in parts:
        if _limb_kind(p, kinds) != "arm" or not p["joint"] or p["area"] <= 0 or stub(p, masks[p["name"]], points, kind="arm"):
            continue
        arm, body = masks[p["name"]], masks[root]
        joint = np.array([p["joint"]["x"], p["joint"]["y"]], float)
        best = min("lr", key=lambda s: min((np.hypot(*(np.array(points[f"{s}_{n}"][:2]) - joint)) for n in ("elbow", "wrist") if f"{s}_{n}" in points), default=1e9))
        shoulder, elbow = _at(points, f"{best}_shoulder", .3), _at(points, f"{best}_elbow", .3)
        elbow = _at(points, f"{best}_wrist", .3) if elbow is None else elbow
        if shoulder is None or elbow is None:
            continue
        cut = arm & ndimage.binary_dilation(body, iterations=4)
        if not cut.any():
            continue
        axis = (joint - shoulder) / max(1e-6, np.linalg.norm(joint - shoulder))
        ys, xs = np.nonzero(cut)
        half = float(np.quantile(np.abs((np.stack([xs, ys], 1) - joint) @ [-axis[1], axis[0]]), .95))
        far = np.linalg.norm(joint - shoulder)
        if far < half or axis @ (elbow - shoulder) <= 0:
            continue                                    # cut at the shoulder already
        zone = body & capsule(body.shape, shoulder, joint + axis * half, 1.15 * half)
        cuff = body & ndimage.binary_dilation(cut, iterations=8)
        colour = np.median(lab[cuff], axis=0)
        alike = zone & (np.linalg.norm(lab - colour, axis=-1) < 12)
        labels, _ = ndimage.label(alike)
        touch = np.unique(labels[cuff & alike])
        cloth = np.isin(labels, touch[touch > 0])
        cloth = ndimage.binary_fill_holes(cloth) & body
        near = zone & (np.abs((np.indices(body.shape)[::-1].transpose(1, 2, 0) - joint) @ axis) < half)
        if cloth[near].mean() < .6:
            continue
        rest = body & ~cloth                            # slivers of outline left outside the sleeve go with it
        loose = rest & ~ndimage.binary_opening(rest, iterations=3) & ndimage.binary_dilation(cloth, iterations=6)
        loose &= np.hypot(*(np.indices(body.shape)[::-1] - shoulder[:, None, None])) > half
        air = ndimage.binary_dilation(~(np.any(list(masks.values()), axis=0)), iterations=4)
        pieces, n = ndimage.label(loose, structure=np.ones((3, 3)))
        share = ndimage.mean(air, pieces, range(1, n + 1)) if n else []
        cloth |= np.isin(pieces, 1 + np.flatnonzero(np.asarray(share) > .5))         # an outline runs along the air, a strap does not
        # What lies within the outline of the rest of the trunk is trunk as well as sleeve, so both keep it.
        trunk = body & ~cloth
        masks[p["name"]], masks[root] = arm | cloth, trunk | (cloth & hull(ndimage.binary_opening(trunk, iterations=4)))
        p["joint"], p["area"] = {"x": float(shoulder[0]), "y": float(shoulder[1])}, int((arm | cloth).sum())
        done.append(p["name"])
    return done


def pieces(parts, masks, root, kinds=None):
    """A piece of the trunk that hangs on one limb and not on the trunk (a boot below a trouser leg) is that limb's."""
    from scipy import ndimage
    kinds = kinds if kinds is not None else classify(parts, masks, root=root)
    labels, n = ndimage.label(masks[root], structure=np.ones((3, 3)))
    if n < 2:
        return
    sizes = np.bincount(labels.ravel())[1:]
    mine = [p for p in parts if _limb_kind(p, kinds) and p["area"] > 0]
    others = [p for p in parts if p["name"] != root and not _limb_kind(p, kinds) and p["area"] > 0]
    near = {p["name"]: ndimage.binary_dilation(masks[p["name"]], iterations=3) for p in mine + others}
    for k in np.flatnonzero(sizes < .5 * sizes.max()) + 1:
        piece = labels == k
        touch = {name: int((m & piece).sum()) for name, m in near.items()}
        best = max(touch, key=touch.get, default=None)
        if best and kinds.get(best) == "arm":
            # An arm bent across the trunk cuts off the chest, or a corner in its elbow: that is no cuff and no glove.
            span = hull(masks[best])
            corner = span.sum() > 1.3 * masks[best].sum() and (span & piece).sum() > .7 * piece.sum()
            if corner or piece.sum() > .5 * masks[best].sum() or any(touch[p["name"]] for p in others):
                continue
        if best and kinds.get(best) and touch[best] > 0 and sum(touch.values()) < 1.5 * touch[best]:
            masks[best], masks[root] = masks[best] | piece, masks[root] & ~piece
            part = next(p for p in mine if p["name"] == best)
            part["area"] = int(masks[best].sum())


def strokes(parts, masks, root, reach, kinds=None):
    """Thin strokes in or along the trunk that went to the head or the hair (a collar line, a lapel edge) are the
    trunk's: left with the head they would nod with it and leave a slit."""
    from scipy import ndimage
    kinds = kinds if kinds is not None else classify(parts, masks, root=root)
    others = [p["name"] for p in parts if p["name"] != root and not _limb_kind(p, kinds) and p["area"] > 0]
    if not others:
        return
    grow = reach + 1
    inside = ndimage.binary_closing(np.pad(masks[root], grow), iterations=reach)[grow:-grow, grow:-grow]
    cores = {n: ndimage.binary_opening(masks[n], iterations=max(2, reach // 2)) for n in others}
    solid = np.any(list(cores.values()), axis=0)
    along = ndimage.distance_transform_edt(~masks[root]) <= reach
    if solid.any():
        along &= ndimage.distance_transform_edt(~solid) > reach
    for n in others:
        thin = masks[n] & ~cores[n] & (inside | along)
        masks[n], masks[root] = masks[n] & ~thin, masks[root] | thin


def read_view(points, rows, trunk_box, view=None, facing=None):
    """{"view", "facing", "from", signs}: the view given by the caller, else the one the joints show."""
    signs = {}
    pick = lambda n: _at(points, n, .3)                                                              # noqa: E731
    sh, hip = [(pick(f"l_{n}"), pick(f"r_{n}")) for n in ("shoulder", "hip")]
    trunk = trunk_box[3] - trunk_box[1]
    if all(p is not None for p in (*sh, *hip)):
        trunk = np.linalg.norm(np.mean(sh, 0) - np.mean(hip, 0)) or trunk
        signs["width"] = float(max(abs(sh[0][0] - sh[1][0]), abs(hip[0][0] - hip[1][0])) / trunk)
        signs["left_is_right"] = bool(sh[0][0] + hip[0][0] > sh[1][0] + hip[1][0])
    toes = []
    for row in rows:
        if row["word"] == "leg":
            # On a figure seen from the front the feet point apart or at the viewer; turned, both point one way.
            toes.append(float((row["tip"][0] - row["end"][0]) / max(1e-6, np.linalg.norm(row["end"] - row["mid"]))))
    if len(toes) == 2:
        signs["toes"] = toes
    nose, ears = pick("nose"), [p for n in ("l_ear", "r_ear") if (p := pick(n)) is not None]
    if nose is not None and ears and "width" in signs:
        signs["nose"] = float((nose[0] - np.mean(ears, 0)[0]) / trunk)
    # Shoulder width alone misleads: a pose model often sees a wide body from the side as if it faced the viewer.
    one_way = len(toes) == 2 and toes[0] * toes[1] > 0 and min(map(abs, toes)) > .15
    apart = len(toes) == 2 and toes[0] * toes[1] < 0 and min(map(abs, toes)) > .15
    width = signs.get("width")
    turned = one_way or not apart and (abs(signs.get("nose", 0)) > .15 or width is not None and width < .3)
    if view:
        used, how = view, "field"
    elif turned:
        used, how = ("three_quarter" if width is not None and width > FLAT else "side"), "joints"
    elif width is None:
        used, how = "front", "feet" if len(toes) == 2 else "default"
    else:
        used, how = ("front" if signs["left_is_right"] else "back"), "joints"
    lean = sum(toes) + 4 * signs.get("nose", 0)
    way = facing or ("right" if lean >= 0 else "left")
    return {"view": used, "facing": way if used in ("side", "three_quarter") else None, "from": how,
            "signs": {k: v if isinstance(v, bool) else np.round(v, 3).tolist() for k, v in signs.items()}}


def nearer(rows, view, trunk):
    """Mark the arm and the leg on the viewer's side (`near`) of a turned figure."""
    for kind in CHAINS:
        mine = [r for r in rows if r["word"] == kind]
        for r in mine:
            r["near"] = True
        if len(mine) != 2 or view["view"] not in ("side", "three_quarter"):
            continue
        # Facing image right shows the subject's right side. The hidden limb also shows less of itself.
        sign = "r" if view["facing"] == "right" else "l"
        ratio = mine[0]["area"] / max(1, mine[1]["area"])
        if ratio > 1.6 or ratio < 1 / 1.6:
            first = ratio > 1
        elif all(m["pose"] for m in mine):
            first = mine[0]["side"] == sign
        elif kind == "leg" and len(arms := [r for r in rows if r["word"] == "arm"]) == 2:
            # Drawn in mid-stride: the near leg reaches forward when the near arm is back.
            ahead = lambda pair: pair[0]["end"][0] > pair[1]["end"][0]                               # noqa: E731
            first = (ahead(mine) == ahead(arms)) != arms[0]["near"]
        else:
            first = ratio >= 1
        mine[0]["near"], mine[1]["near"] = bool(first), not first


def angle(a, b, way):
    """Angle of the line a -> b from straight down, positive towards `way` (+1 image right, -1 left)."""
    return math.degrees(math.atan2((b[0] - a[0]) * way, b[1] - a[1]))


def flat(row, drawn):
    """Angle ankle to toe of this foot when it stands flat, whatever way it was drawn (`drawn`: that angle now)."""
    return drawn + 90 - angle((0, 0), row["sole"], row["way"]) if row["word"] == "leg" else 0


# -- hidden parts ---------------------------------------------------------------------------------------------------

def before(leg, body):
    """The rows in which a leg stands in front of the body: a cape or an open coat shows on both sides of it. There
    the body goes on behind the leg, and the leg hides nowhere."""
    from scipy import ndimage
    r = max(3, round(.012 * math.hypot(*leg.shape)))    # a mask often has small holes in such cloth
    body = ndimage.binary_closing(np.pad(body, r), iterations=r)[r:-r, r:-r] & ~leg
    out = np.zeros(leg.shape[0], bool)
    for y in np.flatnonzero(leg.any(1)):
        x = np.flatnonzero(leg[y])
        wide = max(3, len(x) // 4)
        left, right = body[y, max(0, x[0] - wide):x[0]], body[y, x[-1] + 1:x[-1] + 1 + wide]
        out[y] = left.sum() >= .6 * wide and right.sum() >= .6 * wide
    return ndimage.binary_closing(np.pad(out, 3 * r), iterations=2 * r)[3 * r:-3 * r]


def downwards(rows):
    """From the first of these rows to the bottom: a hem may hang lower between the legs than beside them."""
    out = rows.copy()
    if rows.any():
        out[np.flatnonzero(rows)[0]:] = True
    return out


def separate(mask, least=.05):
    """Number of pieces of a figure that hold at least this share of it."""
    from scipy import ndimage
    sizes = np.bincount(ndimage.label(mask, structure=np.ones((3, 3)))[0].ravel())[1:]
    return int((sizes >= least * sizes.sum()).sum())


def capsule(shape, a, b, r, start=None):
    """Pixels within r of the line a-b; `start`: radius at a, growing to r at b."""
    ys, xs = np.mgrid[:shape[0], :shape[1]]
    p = np.stack([xs + .5 - a[0], ys + .5 - a[1]], -1)
    d = np.asarray(b, float) - a
    t = np.clip(p @ d / max(1e-6, d @ d), 0, 1)
    return np.hypot(*np.moveaxis(p - t[..., None] * d, -1, 0)) <= (r if start is None else start + t * (r - start))


def hull(mask):
    """Filled convex outline of a mask."""
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull, QhullError
    ys, xs = np.nonzero(mask)
    out = Image.new("L", mask.shape[::-1])
    try:
        points = np.stack([xs, ys], 1)
        ImageDraw.Draw(out).polygon([tuple(map(float, points[v])) for v in ConvexHull(points).vertices], fill=1)
    except (QhullError, ValueError):
        return mask.copy()
    return np.asarray(out) > 0


def trunk_under(mask, arm, clear, bottom):
    """The part of an arm that the trunk continues under: straight from the shoulder to where the trunk's own outline
    comes into view again below the arm. `clear`: see-through pixels, which the trunk must not cover."""
    from scipy import ndimage
    rows = np.arange(mask.shape[0])[:, None]
    top = int(np.nonzero(mask)[0].min()) if mask.any() else 0
    step = max(3, int(bottom - top) // 40)
    for y in range(int(bottom), top + step, -step):
        line = hull(mask & (rows <= y))
        under = line & arm
        if (line & clear & ndimage.binary_dilation(under, iterations=4)).sum() <= step:
            return under
    return np.zeros_like(mask)


def cloth_under(body, arm, height):
    """The part of an arm that a cape or a wide coat goes on under: cloth is seen right below the lowest part of the
    arm, so its edge runs behind the arm from there straight up to the shoulder. Empty where air is below the hand."""
    from scipy import ndimage
    out = np.zeros_like(body)
    ys, xs = np.nonzero(arm)
    deep = max(4, round(.03 * height))
    if len(ys) < 12 or not body.any() or ys.max() + 1 + deep >= body.shape[0]:
        return out
    low = ys.max()
    tip = np.unique(xs[ys >= low - .06 * height])
    below = body[low + 1:low + 1 + deep]
    if below[:, tip].mean() < .8:
        return out
    side = 1 if xs.mean() >= np.nonzero(body)[1].mean() else -1
    label, _ = ndimage.label(below[-1])                     # the cloth under the hand, not a sleeve across the picture
    mine = np.flatnonzero(np.isin(label, np.unique(label[tip])[np.unique(label[tip]) > 0]))
    if not len(mine):
        return out
    edge = mine.max() if side > 0 else mine.min()
    top = ys.min() + round(.02 * height)
    start = xs[ys <= top].max() if side > 0 else xs[ys <= top].min()
    rows = np.arange(body.shape[0])
    limit = np.interp(rows, [top, low + deep], [start, edge])
    inside = (np.arange(body.shape[1])[None] - limit[:, None]) * side <= 0
    out = arm & inside
    out[:ys.min()] = False
    return out


def outline(rgb_lab, body, part, under, reach):
    """Ink and slivers of a part that were left on the body along its edge: within `reach` px of the part where the
    body goes on `under` it, and unlike the body's own colour a little further off."""
    from scipy import ndimage
    if not under.any():
        return np.zeros_like(body)
    rim = body & (ndimage.distance_transform_edt(~part) <= reach) & (ndimage.distance_transform_edt(~under) <= 2 * reach)
    clean = body & (ndimage.distance_transform_edt(~part) > reach + 1)
    if not rim.any() or not clean.any():
        return np.zeros_like(body)
    y, x = ndimage.distance_transform_edt(~clean, return_distances=False, return_indices=True)
    return rim & (np.linalg.norm(rgb_lab - rgb_lab[y, x], axis=-1) > 8)


def cloth_on(rgb_lab, body, part, reach):
    """Slivers of the cloth behind a part that went to the part: at its rim, in the colour the body has next to them and
    not in the part's own."""
    from scipy import ndimage
    clean = body & (ndimage.distance_transform_edt(~part) > 3)
    deep = ndimage.distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1]
    core = deep > reach + 2
    if not clean.any() or not core.any():
        return np.zeros_like(body)

    def step(there):
        y, x = ndimage.distance_transform_edt(~there, return_distances=False, return_indices=True)
        return np.linalg.norm(rgb_lab - rgb_lab[y, x], axis=-1)
    near = part & (deep <= reach) & (ndimage.distance_transform_edt(~clean) <= 8 * reach)
    to_body = step(clean)
    like = near & (to_body < 10) & (step(core) > 25 + to_body)
    label, n = ndimage.label(like, structure=np.ones((3, 3)))
    size = np.bincount(label.ravel(), minlength=n + 1)
    size[0] = 0
    return (size >= 2 * reach)[label]


def extended(rgba, own, room, joint, line, rim, span, wide):
    """The limb carried on past its cut by its own mirror image along the bone, so folds, pattern and outlines go on.
    Only the first `span` px behind the cut are mirrored, to and fro, so no knee or shoe comes back at the hip.
    Pixels with no limb below them within `span` + `wide` of the cut stay empty: the hidden part is no wider than what
    is seen of it. Returns (picture, pixels drawn)."""
    ys, xs = np.nonzero(room & ~own)
    h, w = own.shape
    solid = own & (rgba[..., 3] > 250)
    near = (np.indices(own.shape)[::-1].transpose(1, 2, 0) - joint) @ line <= span + wide
    away = np.full(len(xs), -1)                         # steps along the bone to the limb's own first pixel
    for step in range(1, int(math.hypot(np.ptp(xs), np.ptp(ys))) + 2 if len(xs) else 1):
        left = np.flatnonzero(away < 0)
        x, y = np.rint(xs[left] + step * line[0]).astype(int), np.rint(ys[left] + step * line[1]).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        inside[inside] = (solid & near)[y[inside], x[inside]]
        away[left[inside]] = step
    hit = away > 0
    ys, xs, away = ys[hit], xs[hit], away[hit]
    into = away % (2 * span)
    into = rim + np.minimum(into, 2 * span - into)
    sx, sy = (np.rint(v).astype(int) for v in (xs + (away + into) * line[0], ys + (away + into) * line[1]))
    inside = (sx >= 0) & (sy >= 0) & (sx < w) & (sy < h)
    inside[inside] = solid[sy[inside], sx[inside]]
    out, drawn = rgba.copy(), np.zeros_like(own)
    out[ys[inside], xs[inside]] = rgba[sy[inside], sx[inside]]
    drawn[ys[inside], xs[inside]] = True
    return out, drawn


def complete(rgba, own, room, behind=None, reach=0):
    """`own` part of the picture grown under its neighbours: into `room`, and across notches up to 2 x `reach` px
    wide that the pixels `behind` cut into it. The hidden colours come from the layer fill block; only covered pixels are ever invented."""
    import layer_fill
    import layerset
    from scipy import ndimage

    alpha = rgba[..., 3]
    others = ~own & (alpha > 127)
    rim = max(layer_fill.RIM, round(.008 * math.hypot(*alpha.shape)))              # past a drawn outline, which is not the part's colour
    layers = layerset.LayerSet(alpha.shape[1], alpha.shape[0])
    part, cover = rgba.copy(), rgba.copy()
    part[..., 3] = np.where(own, alpha, 0)
    # The last pixels before the backdrop hold some of it, or an outline: fill from the colours further in.
    edge = own & (ndimage.distance_transform_edt(np.pad(alpha > 250, 1))[1:-1, 1:-1] <= 3)
    inner = own & ~edge
    if inner.any():
        y, x = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
        part[edge, :3] = rgba[y[edge], x[edge], :3]
    layers.add("part", part)
    cover[..., 3] = np.where(others, 255, 0)
    layers.add("cover", cover)
    grown = room & others
    if behind is not None:                              # notches no wider than the limb across them; never a new outline
        dist = ndimage.distance_transform_edt(~np.pad(own, reach)) <= reach
        closed = ndimage.distance_transform_edt(dist)[reach:-reach, reach:-reach] > reach
        grown |= behind & others & closed
    layers.get("part").rgba[..., 3][grown] = 255
    done, _ = layer_fill.fill_layers(layers, method="auto", extent="given", names=["part"], rim=rim)
    out = done.get("part").rgba.copy()
    out[own, :3] = rgba[own, :3]
    return out
