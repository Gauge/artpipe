"""How far the feet and the head of a slanted view turn, from the named points of the pose model."""

import json
from math import asin, atan2, degrees

import numpy as np
from PIL import Image
from scipy import ndimage as nd

SLANTED = {45: -1, 135: -1, 225: 1, 315: 1}     # the edge of the picture the figure turns to
LIMIT = 25          # degrees; a front or a back is 45 off, the good sheets measured lie within 23
HEAD_LIMIT = 40     # the far ear and the nose seen from behind are guessed
SURE = 0.3
FEET = "feet turned wrongly"
HEAD = "head turned wrongly"
EVEN = 0.3          # of a foot's length: on eight good fronts both feet splay evenly within 0.16
REDRAWN = 2         # times a view is drawn again for its feet alone


def points(drawing, take, draw):
    """{name: (x, y, confidence)} of the figure, or {} when the pose model is not there or finds nobody"""
    try:
        path = draw(take, {"steps": [dict(id="view", kind="keypoints", input=str(drawing), subject="person", parts=["body"])]})
        found = json.loads(path.read_text(encoding="utf8"))["subjects"]
    except (ValueError, KeyError):
        return {}
    return {n: (q["x"], q["y"], q["confidence"]) for n, q in found[0]["points"].items()} if found else {}


def beside_head(mask, spots):
    """The mask without the head: a thing added at the shoulder must not draw the chin again. The chin lies a little over half the way from the nose to the shoulders."""
    names = ("nose", "l_shoulder", "r_shoulder")
    if any(n not in spots or spots[n][2] < SURE for n in names):
        return mask
    x, y = spots["nose"][:2]
    down = (spots["l_shoulder"][1] + spots["r_shoulder"][1]) / 2 - y
    if down <= 0:
        return mask
    heads = [spots[n][:2] for n in ("nose", "l_ear", "r_ear") if n in spots and spots[n][2] >= SURE]
    middle = (min(h[0] for h in heads) + max(h[0] for h in heads)) / 2
    wide = max(0.75 * down, (max(h[0] for h in heads) - min(h[0] for h in heads)) / 2 + 0.35 * down)
    rows, cols = np.mgrid[:mask.height, :mask.width]
    head = ((cols - middle) / wide) ** 2 + ((rows - y) / (0.72 * down)) ** 2 <= 1
    return Image.fromarray(np.where(head | (rows < y) & (np.abs(cols - middle) < wide), 0, np.asarray(mask)).astype("uint8"))


def stride(spots):
    """How far the toes lie to the right of the heel, the mean of both feet in pixels, or None. Splayed feet cancel out."""
    out = []
    for side in "lr":
        foot = [spots.get(f"{side}_{n}") for n in ("big_toe", "small_toe", "heel")]
        if any(q is None or q[2] < SURE for q in foot):
            return None
        out.append((foot[0][0] + foot[1][0]) / 2 - foot[2][0])
    return sum(out) / 2


def turned(angle, spots, sides, front):
    """{check: {value, limit}} for a slanted view. sides: the points of both side views, whose feet show their whole length. front: the points of the front."""
    if angle not in SLANTED:
        return {}
    out, way = {}, SLANTED[angle]
    long_ = max((abs(v) for v in map(stride, sides) if v), default=0)
    step = stride(spots)
    if long_ and step is not None:
        share = max(-1.0, min(1.0, way * step / long_))
        out[FEET] = dict(value=round(abs(45 - degrees(asin(share)))), limit=LIMIT)
    names = ("nose", "l_ear", "r_ear", "l_shoulder", "r_shoulder")

    def head(q):
        """(nose beside the shoulders, ear to ear)"""
        if any(n not in q or q[n][2] < SURE for n in names):
            return None
        return q["nose"][0] - (q["l_shoulder"][0] + q["r_shoulder"][0]) / 2, q["l_ear"][0] - q["r_ear"][0]
    seen, straight = head(spots), head(front)
    beside = [abs(h[0]) for h in map(head, sides) if h]
    if seen and straight and beside and straight[1] > 0:
        yaw = degrees(atan2(way * seen[0] / max(beside), seen[1] / straight[1]))
        out[HEAD] = dict(value=round(abs(yaw - (45 if angle in (45, 315) else 135))), limit=HEAD_LIMIT)
    return out


def again(angle):
    """The words for the next drawing when the feet did not turn."""
    side, other = ("left", "right") if SLANTED[angle] < 0 else ("right", "left")
    seen = "their inner and outer sides and the toe caps show" if angle in (45, 315) else "the heels are nearest to the viewer"
    return (f"Hips, knees and both feet turn together with the chest. Both shoes point the same way, towards the {side} edge of the picture: "
            f"on each shoe the toe lies far to the {side} of its heel and no toe points to the {other}; {seen}.")


def unusable(chosen):
    """The views whose feet stayed wrong"""
    return [key for key, row in chosen.items() if FEET in row["faults"]]


def told(chosen):
    return [f"View {key}: legs and feet do not turn with the body, they are {chosen[key]['checks'][FEET]['value']} degrees off. The later steps take nothing from them." for key in unusable(chosen)]


def even(front, sides):
    """Whether both feet of the front splay alike. One turned out on purpose does not, and such a stance stays as it was drawn."""
    long_, apart = max((abs(v) for v in map(stride, sides) if v), default=0), stride(front)
    return bool(long_) and apart is not None and 2 * abs(apart) <= EVEN * long_


def joined(pixels, own, rows):
    """(row, axis) where a leg and its mirror image are most alike over the next few rows, in colour and outline: a foot turned there shows no step."""
    best, wide = None, np.arange(own.shape[1])
    deep = max(3, len(rows) // 8)
    for r in rows:
        run = np.flatnonzero(own[r])
        if len(run) < 3:
            continue
        axis = (run[0] + run[-1]) / 2
        x = wide[max(0, run[0] - 6):run[-1] + 7]
        to = np.clip(np.round(2 * axis - x).astype(int), 0, own.shape[1] - 1)
        part = pixels[r:r + deep] * own[r:r + deep, :, None]
        cost = np.abs(part[:, x] - part[:, to]).sum(2).mean()
        if best is None or cost < best[0]:
            best = cost, r, axis
    return best and best[1:]


def flipped(spots, angle, cut):
    """The figure with the one foot that points to the wrong edge turned about its own ankle, or None when none or both do. A drawing shown the old feet
    would only draw them again, and one asked to clean the seam moves them."""
    way, pixels = SLANTED[angle], np.asarray(cut).copy()
    solid = pixels[..., 3] > 127
    rows = np.flatnonzero(solid.any(1))
    tall = np.ptp(rows)
    feet = {}
    for side in "lr":
        need = [spots.get(f"{side}_{n}") for n in ("ankle", "heel", "big_toe", "small_toe")]
        if any(q is None or q[2] < SURE for q in need):
            return None
        ankle, heel, *toes = need
        feet[side] = ankle, (toes[0][0] + toes[1][0]) / 2 - heel[0], max(q[1] for q in (heel, *toes))
    wrong = [side for side in feet if feet[side][1] * way < 0]
    if len(wrong) != 1:
        return None
    top = max(0, round(min(feet[side][0][1] for side in feet) - 0.06 * tall))
    label, _ = nd.label(solid[top:])
    middle = (feet["l"][0][0] + feet["r"][0][0]) / 2
    out, parts, colours = pixels.copy(), [], pixels.astype(float)
    for side in wrong:
        x, y = feet[side][0][:2]
        level = min(max(round(y) - top, 0), len(label) - 1)
        row = np.flatnonzero((label[level] > 0) & (np.abs(np.arange(solid.shape[1]) - x) < 0.08 * tall))
        if not len(row):
            return None
        own = np.zeros(solid.shape, bool)
        own[top:] = label == label[level][row[np.abs(row - x).argmin()]]
        other = feet["r" if side == "l" else "l"][0]
        if own[min(max(round(other[1]), 0), len(own) - 1), min(max(round(other[0]), 0), solid.shape[1] - 1)]:      # both feet in one patch: cut between the ankles
            own &= (np.arange(solid.shape[1]) < middle) == (x < middle)
        seam = joined(colours, own, range(top, round(y - 0.005 * tall)))
        if not seam:
            return None
        own |= nd.binary_dilation(own, iterations=3) & (pixels[..., 3] > 0) & ~solid      # its half transparent edge goes with it
        own[:seam[0]] = False
        parts.append((side, own, seam[1]))
    for _, own, _ in parts:
        out[own] = 0
    for side, own, axis in sorted(parts, key=lambda p: feet[p[0]][2]):     # the nearer foot stands lower and lies on top
        y, x = np.nonzero(own)
        to = np.round(2 * axis - x).astype(int)
        inside = (to >= 0) & (to < solid.shape[1])
        y, x, to = y[inside], x[inside], to[inside]
        stays = (out[y, to, 3] > 127) & (feet[side][2] < min(q[2] for q in feet.values() if q is not feet[side]))      # the other foot stands before it
        over = pixels[y, x].astype(float)
        share = over[:, 3:] / 255
        under = out[y, to].astype(float)
        whole = share + under[:, 3:] / 255 * (1 - share)
        mixed = (over[:, :3] * share + under[:, :3] * under[:, 3:] / 255 * (1 - share)) / np.maximum(whole, 1e-6)
        out[y[~stays], to[~stays]] = np.round(np.concatenate([mixed, whole * 255], 1))[~stays].astype("uint8")
    return Image.fromarray(out)
