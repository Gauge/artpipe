"""The common body in the drawn proportions and pose, from the outlines of the bald, undressed base."""
import re

import numpy as np
from scipy import ndimage, sparse
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from capabilities.charbase import build, dummy, outline
from capabilities.retexture.raster import fill

from .common import POINTS
from .face import bend, head_box, rim
from .view import unit

# Body points of the finder: left, right, joint, how exact in metres.
JOINTS = ((11, 12, "upperarm", .03), (13, 14, "lowerarm", .014), (15, 16, "hand", .012), (23, 24, "thigh", .045),
          (25, 26, "calf", .02), (27, 28, "foot", .014))


FINGERS = ("index", "middle", "ring", "pinky")


# These shapes make age and build. Four outlines do not see the form between them, so what the brief says holds, and the outline
# is met by the length, width and depth of each part.
HELD = {"gender": .03, "weight": .12, "muscle": .12, "torso/measure-bust": .08, **dict.fromkeys(("torso/", "stomach/", "buttocks/", "hip/", "neck/", "legs/"), .12)}


def heavy(words, age=0):
    """Whether the words call the person heavy, not a coat or boots. From 50 years on broad means the same, before that shoulders and chest."""
    kind = "heavy|stout|fat" + ("|broad(?!-?shouldered)" if age >= 50 else "")
    of = r"(?:man|woman|person|male|female|lady|build|body|figure|built|set)\b"
    return bool(re.search(r"\b(?:(?:big|round|fat)[ -]bellied|(?:big|round|fat) belly|heavy-?set|overweight)\b"
                          rf"|\b(?:{kind})\b[ ,-]+(?:(?!(?:a|an|the|of|on|in|over|with|and)\b)[\w-]+[ ,]+){{0,2}}?{of}"
                          rf"|\b(?:is|very|quite|rather)\s+(?:{kind})\s*(?:[,.;]|and\b|$)", words.lower()))


def person(words, age):
    """Where the search for the body starts."""
    she = bool(re.search(r"\b(woman|female|she|her|lady)\b", words.lower()))
    he = bool(re.search(r"\b(man|male|he|his)\b", words.lower()))
    return dict(gender=.5 if she == he else .1 if she else .9, age=float(np.interp(age, [25, 60, 90], [.5, .8, 1.])),
                weight=.75 if heavy(words) else .5, muscle=.55)


def marks_of(y, view, found):
    marks = []
    body = np.array(found["body"]) if "body" in found else None
    if y == 0 and body is not None:
        marks += [(view, f"{joint}_{s}", *body[k, :2], exact) for a, b, joint, exact in JOINTS for s, k in (("l", a), ("r", b))]
    if y == 0 and "face" in found:
        face = np.array(found["face"])
        marks += [(view, f"eye_{s}", *face[k:k + 5].mean(0), .005) for s, k in (("r", 468), ("l", 473))]
    # Only a side picture says how far forward the near arm and leg are; the trunk behind them hides their outline.
    side = {90: "l", 270: "r"}.get(y)
    if side and body is not None:
        marks += [(view, f"{joint}_{side}", *body[k, :2], 1.4 * exact) for a, b, joint, exact in JOINTS
                  if joint not in ("upperarm", "thigh") and body[k := a if side == "l" else b, 3] > .6]
    for hand in found["hands"]:
        if y == 0 or (hand["side"] == side and hand["score"] > .6):
            marks.append((view, f"tip_{hand['side']}", *hand["points"][12], .02 if y == 0 else .03))
    return marks


def fit(common, cameras, masks, found, words, age, say=lambda *_: None):
    """Skin points and joint places in metres, soles near 0, both sides alike, and how far each held value went from the brief."""
    front = cameras[0]
    height = front.height_at(np.flatnonzero(masks[0].any(1))[0])
    views, marks = [], []
    for i, (y, mask) in enumerate(masks.items()):
        view = outline.View(y, mask)
        top, bottom = view.rows
        down = (view.line[:, 1] - top) / (bottom - top)
        middle = np.median(np.nonzero(view.figure[int(top):int(top + .13 * (bottom - top))])[1])
        if y % 180 == 0:
            leave = (down > .05) & (down < .115)  # ears are no skull
        else:
            leave = (down > .035) & (down < .15) & ((view.line[:, 0] - middle) * (-1 if y < 180 else 1) > 0)  # the face comes later
        if y % 180:  # a hand before the leg hides its edge
            for hand in found[y]["hands"]:
                at = np.array(hand["points"])[:, :2]
                off = np.linalg.norm(view.line[:, None] / view.factor - at, axis=2).min(1)
                leave |= off < .3 * np.linalg.norm(at[12] - at[0])
        view.sure[leave], view.trust[leave], view.room[:] = False, 0, 0
        if y == 180:
            view.trust *= .4  # the same outline as the front, and the front decides
            view.sure[:] = False
        views.append(view)
        marks += marks_of(y, i, found[y])
    f = outline.Fit(common.base, views, height, macro=person(words, age), parts=dummy.PLAIN, marks=marks,
                    camera=outline.Camera(1 / front.distance, front.height), find_camera=False, held=HELD)
    f.solve()
    say("body", round(f.residual(), 4))
    f.refine()
    away = {n: float(v - b) for n, v, b in zip(f.names, f.value, f.start) if n.startswith(tuple(HELD))}
    points = f.points(f.value)[:POINTS]
    joints, step = f.heads.copy(), 7
    # The fit places each picture on its own; the sheet has one place for all, and the front decides.
    left, right = [], []
    for i, y in enumerate(masks):
        at, _, slope = cameras[y](points[::step], True)
        weight = {0: 3., 180: .3}.get(y, 1.)
        left.append(slope.reshape(-1, 3) * weight)
        right.append((f.project(points, i)[::step] / views[i].factor - at).ravel() * weight)
    move = np.linalg.lstsq(np.concatenate(left), np.concatenate(right), rcond=None)[0] * [0, 1, 1]
    points, joints = common.even(points + move), common.even_joints(joints + move)
    calm, _ = dummy.plain(points, common.quads, build.soft(f.last)[:POINTS], common.base.joint_names, joints, height)
    head = np.clip(1.6 * common.head, 0, 1)[:, None]
    points, joints = build_of(common, common.even(calm * (1 - head) + points * head), joints, cameras, masks)
    points, joints = hands(common, points, joints, cameras, masks[0], found)
    points = wrists(common, points, joints)
    return *seat(common, cameras, masks, found, points, joints), away


def weight_of(common, names):
    return common.weights[:, [j for j, n in enumerate(common.base.joint_names) if n.startswith(names)]].sum(1)


def build_of(common, points, joints, cameras, masks):
    """The build of the drawn base: trunk, arms and legs out to its outline, in one smooth move that adds no detail."""
    ends = weight_of(common, ("head", "hand", "thumb", *FINGERS, "foot", "ball"))
    loose = np.clip(1.3 - 2 * ends, 0, 1)
    names = list(common.base.joint_names)
    for side in "lr":  # a drawn sleeve is wider than the wrist in it
        elbow, wrist = (joints[names.index(n + "_" + side)] for n in ("lowerarm", "hand"))
        along = (points - elbow) @ (wrist - elbow) / ((wrist - elbow) @ (wrist - elbow))
        own = weight_of(common, ("lowerarm_" + side, "hand_" + side)) > .5
        loose = np.where(own, loose * np.clip((.95 - along) / .35, 0, 1), loose)
    before = points
    pixels = cameras[0].focal / cameras[0].distance
    goals = {y: outline.contour(m) for y, m in masks.items() if y != 180}
    for _ in range(4):
        rows = []
        for y, goal in goals.items():
            at = cameras[y](points[loose > .5])[0]
            low, high = at.min(0) - 30, at.max(0) + 30
            size = (high - low).max()
            who, way, gap, line = rim(common, points, cameras[y], goal, (*low, *(low + size)), 14.)
            good = loose[who] > .5
            who, way, gap = who[good], way[good], gap[good]
            if len(who) < 20:
                continue
            if y:  # each side picture may stand a little off
                gap = gap - way @ np.linalg.lstsq(np.r_[way, np.eye(2)], np.r_[gap, 0, 0], rcond=None)[0]
            weight = np.sqrt((1. if y == 0 else .5) * 300 / len(who) / (1 + (gap / 6) ** 2))
            slope = np.einsum("pa,pab->pb", way, cameras[y](points[who], True)[2])
            rows.append((who[:, None], np.ones((len(who), 1)), slope * weight[:, None], gap * weight))
        if rows:
            points = common.even(points + broad(common, points, bend(common, rows, loose, pixels), loose))
    joints = joints.copy()  # they go with the flesh around them
    move = points - before
    for k, place in enumerate(joints):
        far = np.linalg.norm(before - place, axis=1)
        near = np.exp(-(far / (far.min() + .03)) ** 2)
        joints[k] = place + near @ move / near.sum()
    return points, common.even_joints(joints)


def wrists(common, points, joints):
    """The forearm runs into the hand without the step of a drawn cuff."""
    names, points = list(common.base.joint_names), points.copy()
    elbow, wrist = (joints[names.index(n)] for n in ("lowerarm_l", "hand_l"))
    along = (points - elbow) @ (wrist - elbow) / ((wrist - elbow) @ (wrist - elbow))
    own = (common.rest[:, 0] > 0) & (weight_of(common, ("lowerarm_l", "hand_l")) > .5)
    axis = unit((wrist - elbow)[None])[0]
    one = unit(np.cross(axis, [0, 0, 1.])[None])[0]
    off = points - elbow
    off -= (off @ axis)[:, None] * axis
    across = off @ np.stack([one, np.cross(axis, one)], 1)
    way, far = np.arctan2(across[:, 1], across[:, 0]), np.linalg.norm(across, axis=1)
    waves = np.stack([np.ones(len(way)), np.cos(way), np.sin(way), np.cos(2 * way), np.sin(2 * way)], 1)
    ends = []
    for low, high in ((.4, .58), (.97, 1.1)):  # the cross-section before the cuff and at the wrist
        ring = own & (along > low) & (along < high)
        if ring.sum() < 12:
            return points
        ends.append(waves @ np.linalg.lstsq(waves[ring], far[ring], rcond=None)[0])
    t = np.clip((along - .5) / .5, 0, 1)
    goal = ends[0] + (ends[1] - ends[0]) * t * t * (3 - 2 * t)
    share = own * np.clip((along - .5) / .12, 0, 1) * np.clip((1.06 - along) / .1, 0, 1)
    points += (share * (goal / np.maximum(far, 1e-6) - 1))[:, None] * off
    points[common.mirror[own]] = points[own] * [-1, 1, 1]
    return common.even(points)


LIMBS = ("pelvis", "thigh", "calf", "foot", "ball", "lowerarm", "hand", "thumb", *FINGERS)


BELT = .055  # so far over the hip joint, as a share of the height, what hangs at the belt lies on the body


def kept(common, points, joints, old, old_joints, hands=True, trunk=False):
    """The body of an earlier model of the same figure with this head, this neck and these hands. Clothes fitted to it stay valid.

    A hand is carried to where the earlier wrist ends. With trunk the chest, waist, shoulders and upper arms are new as well."""
    def soft(value):
        value = np.clip(value, 0, 1)
        return (value * value * (3 - 2 * value))[:, None]
    if trunk:
        names, limb = list(common.base.joint_names), weight_of(common, LIMBS)
        # The hip stays in front and at the sides up to the belt, where a pouch hangs. Behind, the new trunk goes down to the seat.
        hip, tall = old_joints[names.index("pelvis")], np.ptp(old[:, 1])
        arm = weight_of(common, ("upperarm", "lowerarm", "hand", "thumb", *FINGERS))
        belt = np.clip((hip[1] + BELT * tall - old[:, 1]) / (.02 * tall) + 1, 0, 1) * np.clip((old[:, 2] - hip[2]) / (.025 * tall) + 1.4, 0, 1)
        low = np.clip((old_joints[names.index("thigh_l")][1] - old[:, 1]) / (.03 * tall), 0, 1)
        limb = np.where(arm > .3, limb, np.maximum(belt, low))
        share = limb.copy()
        for _ in range(40):  # the change runs out over the waist and the upper arm, not into the hip and the forearm
            share = np.maximum(common.mean @ share, limb)
        share = soft((share - .15) / .8) if share.max() else share[:, None]
        old = points * (1 - share) + old * share
        old_joints = np.where([[n.startswith(LIMBS) or n == "Root"] for n in names], old_joints, joints)
    made, places, names = old.copy(), old_joints.copy(), list(common.base.joint_names)
    for side in "lr" if hands else "":
        bones = [n for n in names if n.endswith("_" + side) and n.startswith(("hand", "thumb", "index", "middle", "ring", "pinky"))]
        share = weight_of(common, tuple(bones))
        ring = (share > .2) & (share < .8)
        here, there = points[ring].mean(0), old[ring].mean(0)
        u, _, v = np.linalg.svd((points[ring] - here).T @ (old[ring] - there))
        turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
        own = soft((share - .5) / .45)
        made = made * (1 - own) + ((points - here) @ turn + there) * own
        for n in bones:
            if not n.startswith("hand"):
                places[names.index(n)] = (joints[names.index(n)] - here) @ turn + there
    # The neck is drawn with the head and belongs to it. From the collar bones up the old skin runs evenly into the new one.
    neck = weight_of(common, ("neck_01", "head"))
    own = np.where(common.head > .3, 1., 0)
    for _ in range(200):
        own = np.where(neck < .1, 0, np.where(common.head > .3, 1, common.mean @ own))
    own = own[:, None]
    return made * (1 - own) + points * own, places


def broad(common, points, move, loose, wide=.045):
    """A move as smooth in space as a hand is wide, however dense the mesh is somewhere. So it never adds a detail to the plain dummy."""
    corners = points[common.tris]
    size = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    area = np.bincount(common.tris.ravel(), np.repeat(size, 3), POINTS) * (loose > 0)
    own = np.flatnonzero(area > 0)
    pairs = cKDTree(points[own]).sparse_distance_matrix(cKDTree(points[own]), 2.5 * wide, output_type="coo_matrix").tocsr()
    pairs.data = np.exp(-(pairs.data / wide) ** 2)
    pairs = pairs + sparse.eye(len(own))
    out = np.zeros_like(move)
    out[own] = (pairs @ (move[own] * area[own, None])) / np.maximum(pairs @ area[own], 1e-12)[:, None] * loose[own, None]
    return out


def turned(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


class Hand:
    """The left hand as a chain of bones that can take another pose. The right one is its mirror image."""

    def __init__(self, common, points, joints):
        self.names = common.base.joint_names
        self.at = {n[:-2]: joints[k] for k, n in enumerate(self.names) if n.endswith("_l")}
        self.bones = ["hand"] + [f"{f}_0{k}" for f in (*FINGERS, "thumb") for k in (1, 2, 3)]
        self.ids = np.flatnonzero((weight_of(common, tuple(b + "_l" for b in self.bones)) > 0) & (common.rest[:, 0] > 0))
        columns = [list(self.names).index(b + "_l") for b in self.bones]
        self.share, self.points = common.weights[self.ids][:, columns], points[self.ids]
        arm = common.rest[:, 0] > 0
        self.arm = np.flatnonzero(arm & (weight_of(common, ("lowerarm_l", *(b + "_l" for b in self.bones))) > 0))
        self.place, self.forearm = np.searchsorted(self.arm, self.ids), points[self.arm]
        elbow = self.at["lowerarm"]
        self.up = elbow - self.at["hand"]
        # How far a point goes along when the wrist slides up the forearm: all of the hand, nothing at the elbow.
        self.slide = np.clip((self.forearm - elbow) @ -self.up / (self.up @ self.up), 0, 1)
        self.slide *= np.clip(2 * weight_of(common, ("lowerarm_l", *(b + "_l" for b in self.bones)))[self.arm], 0, 1)
        self.up /= np.linalg.norm(self.up)
        self.tips = {}
        for f in (*FINGERS, "thumb"):
            own = np.flatnonzero(self.share[:, self.bones.index(f + "_03")] > .6)
            far = np.linalg.norm(self.points[own] - self.at[f + "_02"], axis=1)
            self.tips[f] = own[far.argmax()]
        self.wrist = self.at["hand"]
        across = self.at["index_01"] - self.at["pinky_01"]
        along = np.mean([self.at[f + "_01"] for f in FINGERS], 0) - self.wrist
        self.length = np.linalg.norm(along)
        self.palm = np.cross(along, across)
        self.along = along / self.length
        self.across = unit((across - across @ self.along * self.along)[None])[0]
        # The palm looks to the side the fingers bend to.
        bent = np.mean([self.points[self.tips[f]] - self.at[f + "_01"] for f in FINGERS], 0)
        self.palm *= np.sign(bent @ self.palm) or 1
        self.palm /= np.linalg.norm(self.palm)
        self.bend, self.aside = {}, {}
        for f in FINGERS:  # how far each joint is bent now, away from the straight line of the hand
            chain = [self.at[f"{f}_0{k}"] for k in (1, 2, 3)] + [self.points[self.tips[f]]]
            self.aside[f] = [unit((b - a)[None])[0] for a, b in zip(chain, chain[1:])]
            self.bend[f] = [np.arctan2((b - a) @ self.palm, (b - a) @ self.along) for a, b in zip(chain, chain[1:])]
        # The angle at which every finger touches its neighbour at the tip. The middle one stays.
        wide = {f: np.subtract(*np.percentile(self.points[self.share[:, self.bones.index(f + "_02")] > .8] @ self.across, (92, 8))) for f in FINGERS}
        near = (wide["index"] + wide["middle"]) / 2, 0, -(wide["middle"] + wide["ring"]) / 2, -(wide["middle"] + wide["pinky"]) / 2 - wide["ring"]
        self.closed = {}
        for f, goal in zip(FINGERS, near):
            chain = [self.at[f"{f}_0{k}"] for k in (1, 2, 3)] + [self.points[self.tips[f]]]
            long = sum(np.linalg.norm(b - a) for a, b in zip(chain, chain[1:]))
            self.closed[f] = np.arcsin(np.clip((goal - (chain[0] - self.at["middle_01"]) @ self.across) / long, -.3, .3))

    def pose(self, value):
        """The points of the arm from the elbow down, and the joints. value: bend of the fingers in all, spread (1 as in the common base), thumb out, thumb bent, hand
        turned about palm, width and length, in radians; how much larger the hand is; how far up the wrist goes, in lengths of the palm; how much of the bend lies in the knuckles
        (0: a fist, 1: straight fingers at an angle to the palm); how much longer the fingers are."""
        curl, spread, out, bent, *wrist, more, up, knuckle, long = value
        up = up * self.length * self.up
        frames, hinge = {}, np.cross(self.along, self.palm)
        whole = turned(self.palm, wrist[0]) @ turned(self.across, wrist[1]) @ turned(self.along, wrist[2])
        frames["hand"] = whole, self.wrist - whole @ self.wrist
        for i, f in enumerate(FINGERS):
            r, t = frames["hand"]
            tight = np.clip(curl, 0, 1) * np.clip((1 - spread) / .75, 0, 1)  # bent fingers lie side by side
            aside = spread * np.arcsin(self.aside[f][0] @ self.across) + tight * self.closed[f]
            for k in range(3):
                name = f"{f}_0{k + 1}"
                goal = curl * ((.35, .8, 1.15)[k] * (1 - knuckle) + .95 * knuckle)  # the angle of this bone against the palm, as in a relaxed hand
                turn = turned(hinge, goal - self.bend[f][k])
                want, bone = aside, turn @ self.aside[f][k]  # every bone goes sideways as the first one does
                own = turned(np.cross(bone, self.across), want - np.arcsin(np.clip(bone @ self.across, -1, 1))) @ turn
                place = r @ self.at[name] + t if k == 0 else frames[f"{f}_0{k}"][0] @ self.at[name] + frames[f"{f}_0{k}"][1]
                rot = whole @ own @ (np.eye(3) + long * np.outer(self.aside[f][k], self.aside[f][k]))
                frames[name] = rot, place - rot @ self.at[name]
        away = self.at["thumb_03"] - self.at["thumb_01"]
        side = np.cross(away, self.across)
        rot, place = whole, None
        for k in range(3):
            name = f"thumb_0{k + 1}"
            place = (frames["hand"] if k == 0 else frames[f"thumb_0{k}"])
            place = place[0] @ self.at[name] + place[1]
            rot = whole @ turned(side, out if k == 0 else out + bent * k / 2)
            frames[name] = rot, place - rot @ self.at[name]
        turns = np.array([frames[b][0] for b in self.bones])
        moves = np.array([frames[b][1] for b in self.bones])
        rest = np.clip(1 - self.share.sum(1, keepdims=True), 0, 1)
        moved = np.einsum("pb,bij,pj->pi", self.share, turns, self.points) + self.share @ moves + rest * self.points
        moved = self.wrist + (moved - self.wrist) * (1 + more * (1 - rest))
        whole = self.forearm.copy()
        whole[self.place] = moved
        return whole + self.slide[:, None] * up, {b: self.wrist + (turns[k] @ self.at[b] + moves[k] - self.wrist) * (1 + more) + up for k, b in enumerate(self.bones)}


RELAXED = np.array([.3, .6, 0, 0, 0, 0, 0, 0, 0, .1, 0])


def hands(common, points, joints, cameras, mask, found, zoom=3):
    """The hand as drawn: bend, spread and thumb from its outline in the front and the hand points of the sides.

    Where no drawing shows it, a relaxed open hand."""
    hand, camera = Hand(common, points, joints), cameras[0]
    tris = common.tris[np.isin(common.tris, hand.arm).all(1)]
    tris = np.searchsorted(hand.arm, tris)
    looks, both = [], np.r_[hand.arm, common.mirror[hand.arm]]
    for side in (1, -1):
        at = camera(hand.pose(RELAXED)[0] * [side, 1, 1])[0]
        wrist = camera((hand.wrist * [side, 1, 1])[None])[0][0]
        way = camera(((hand.wrist + hand.along * .05) * [side, 1, 1])[None])[0][0] - wrist
        long = 2.6 * hand.length * camera.focal / camera.distance
        middle = (wrist + unit(way[None])[0] * long / 2)
        low = np.floor(middle - .8 * long).astype(int)
        size = int(1.6 * long)
        y, x = (np.mgrid[:size * zoom, :size * zoom] + .5) / zoom
        beyond = ((x + low[0] - wrist[0]) * way[0] + (y + low[1] - wrist[1]) * way[1]) / np.linalg.norm(way) > -.25 * long
        drawn = ndimage.map_coordinates(ndimage.gaussian_filter(mask.astype(float), .5), [y + low[1] - .5, x + low[0] - .5], order=1) > .5
        body = outline.silhouette((camera(points)[0] - low) * zoom, common.quads[~np.isin(common.quads, both).any(1)], drawn.shape)
        drawn &= beyond & ~ndimage.binary_dilation(body, iterations=zoom)
        label, _ = ndimage.label(drawn)
        near = np.bincount(label[(np.hypot(x + low[0] - middle[0], y + low[1] - middle[1]) < .3 * long) & drawn], minlength=2)
        near[0] = 0
        drawn = label == near.argmax() if near.any() else drawn & False
        if drawn.sum() > .1 * size ** 2 * zoom ** 2 * .3:
            looks.append((side, low, drawn, beyond, body))
    spots = []
    for y, p in found.items():
        for h in p["hands"]:
            side = {90: "l", 270: "r"}.get(y)
            if side == h["side"] and h["score"] > .8:
                q = np.array(h["points"])[:, :2]
                spots.append((y, 1 if side == "l" else -1, (q[[5, 8, 9, 12, 13, 16, 17, 20, 4]] - q[0]) / np.linalg.norm(q[9] - q[0])))
    if not looks:
        value = RELAXED
    else:
        def cost(value):
            moved, at = hand.pose(value)
            total = 0.
            for side, low, drawn, beyond, body in looks:
                corner = (camera(moved * [side, 1, 1])[0] - low) * zoom
                own = fill(corner[tris], drawn.shape[::-1])[0] >= 0
                own &= beyond & ~body
                total += 1 - (own & drawn).sum() / max(1, (own | drawn).sum())
            total *= 1.5 / len(looks)
            for y, side, want in spots:
                own = np.array([v for f in FINGERS for v in (at[f + "_01"], moved[hand.place[hand.tips[f]]])] + [moved[hand.place[hand.tips["thumb"]]]])
                own = cameras[y](np.r_[own, at["hand"][None]] * [side, 1, 1])[0]
                own = (own[:-1] - own[-1]) / np.linalg.norm(own[2] - own[-1])
                total += .6 / len(spots) * np.linalg.norm(own - want, axis=1).mean()
            off = value - RELAXED
            total += .15 * max(0, value[0] - .5) * max(0, value[1] - .25) ** 2  # bent fingers lie side by side
            return total + .04 * (off ** 2 * [.3, .3, 3, 1, 2, 1, 4, .5, .3, .2, 3]).sum() + 10 * np.clip(np.abs(value) - [1.8, 1.3, .55, .6, .5, .7, .9, .25, .8, 1, .25], 0, None).sum() \
                + 10 * (max(0, -value[0] - .1) + max(0, .05 - value[1]) + max(0, -value[9]))
        starts = sorted((np.r_[curl, RELAXED[1:8], up, knuckle, 0] for curl in (.1, .6, 1.1, 1.6) for up in (-.2, 0, .3, .6) for knuckle in (.1, .8)), key=cost)[:3]
        value = min((minimize(cost, start, method="Powell", options=dict(maxiter=4, xtol=.02, ftol=.002)) for start in starts), key=lambda b: b.fun).x
    near = common.both[np.isin(common.both, hand.ids).any(1)]

    def posed(part, thumb):
        moved, at = hand.pose(RELAXED + np.where(np.isin(np.arange(len(RELAXED)), (2, 3)), thumb, part) * (value - RELAXED))
        trial = points.copy()
        trial[hand.arm] = moved
        trial[common.mirror[hand.arm]] = moved * [-1, 1, 1]
        return trial, at, len(dummy.cuts(trial, near))
    open_, best, part = posed(0., 0.), None, 0.
    for part, thumb in ((1., 1.), (1., .6), (1., .3), (1., 0.), (.8, 0.), (.6, 0.), (.3, 0.)):  # a thumb pulled in folds first
        best = posed(part, thumb)
        if best[2] <= open_[2] + 4:  # so few are smoothed away with the head's
            break
    else:
        best, part = open_, 0.
    trial, at, _ = best
    print(f"hands: bend {part * value[0]:.2f}, {value[9]:.2f} of it in the knuckles, fingers {100 * value[10]:+.0f} %, wrist {value[8]:.2f} palms higher, {len(looks)} outlines, {len(spots)} sides, {best[2]} cuts")
    joints = joints.copy()
    for k, n in enumerate(hand.names):
        if n[:-2] in at:
            joints[k] = at[n[:-2]] * [1 if n.endswith("_l") else -1, 1, 1]
    return trial, joints


def seat(common, cameras, masks, found, points, joints):
    """An undistorted head on the fitted neck: placed by the face points of the front, and by length and crown from the sides.

    The outline fit bends a head to follow the neck. The face has to start from a plain one."""
    if "face" not in found[0]:
        return points, joints
    seen, skull = np.array(found[0]["face"])[:468], common.head > .95
    rest, marks = common.rest[skull], common.marks
    value = np.r_[np.full(3, np.ptp(points[skull][:, 1]) / np.ptp(rest[:, 1])), 0, 0]
    value[3:] = (points[skull].mean(0) - rest.mean(0) * value[:3])[1:]

    def place(p):
        return p * value[:3] + [0, value[3], value[4]]
    for _ in range(8):
        rows, right = [], []

        def add(p, camera, axis, target, weight):
            at, _, slope = camera(place(p), True)
            by = np.concatenate([slope[:, axis] * p, slope[:, axis, 1:]], 1)
            rows.append(by * np.reshape(weight, (-1, 1)))
            right.append((target - at[:, axis]) * weight)
        for axis in (0, 1):
            add(marks, cameras[0], axis, seen[:, axis], np.sqrt(common.trust / len(marks)))
        now = place(rest)
        for y, mask in masks.items():
            at, high = cameras[y](now)[0], np.flatnonzero(mask.any(1))[0]
            add(rest[[at[:, 1].argmin()]], cameras[y], 1, high, 2. if y == 0 else .1)  # the sides may show a smaller head
            if y % 180:
                part = np.nonzero(mask[high:int(cameras[y](place(marks[[152]]))[0][0, 1])])[1]
                add(rest[[at[:, 0].argmin()]], cameras[y], 0, part.min(), .7)
                add(rest[[at[:, 0].argmax()]], cameras[y], 0, part.max() + 1, .7)
        value += np.linalg.lstsq(np.concatenate(rows), np.concatenate(right), rcond=None)[0]
    points, joints, k = points.copy(), joints.copy(), common.base.joint_names.index("head")
    share = common.head.copy()
    for _ in range(60):  # an even passage along the whole neck
        share = np.where(skull, 1, np.where(common.head < .02, 0, common.mean @ share))
    share = (share ** 2 * (3 - 2 * share))[:, None]
    points = points * (1 - share) + place(common.rest) * share
    joints[k] = place(np.array(common.base.joints(common.base.rest)[0])[k])
    points = neck(common, common.even(points), cameras[0], masks[0])
    return ears(common, points, cameras[0], masks[0], cameras[0](place(marks[[152]]))[0][0, 1]), joints


def neck(common, points, camera, mask):
    """Neck and shoulders out to the front drawing's line, in one smooth move."""
    names = common.base.joint_names
    trunk = common.weights[:, [j for j, n in enumerate(names) if n.startswith(("neck", "clavicle", "spine_03", "upperarm"))]].sum(1)
    # Free is what lies between head and arms; the head has its own fit and the arms have theirs.
    loose = np.clip(trunk * 1.5, 0, 1) * (common.head < .9)
    pixels, goal = camera.focal / camera.distance, outline.contour(mask)
    for _ in range(3):
        who, way, gap, line = rim(common, points, camera, goal, head_box(common, points, camera, .9), 9.)
        good = (loose[who] > .3) & (line[:, 1] > camera(points[common.head > .95])[0][:, 1].max() - .15 * np.ptp(line[:, 1]))
        if good.sum() < 20:
            break
        slope = np.einsum("pa,pab->pb", way[good], camera(points[who[good]], True)[2])
        points = points + bend(common, [(who[good][:, None], np.ones((good.sum(), 1)), slope, gap[good])], loose, pixels)
    return points


def ears(common, points, camera, mask, chin):
    """Ears as high and as far out as the front drawing shows them, found where the outline steps out beside the skull."""
    def step_out(figure):
        rows = np.flatnonzero(figure.any(1))
        top, wide = rows[0], np.zeros(len(figure))
        for row in rows[rows < chin]:
            wide[row] = np.ptp(np.flatnonzero(figure[row])) / 2
        tall = chin - top
        out = np.arange(int(top + .25 * tall), int(top + .7 * tall))
        jump = wide[out + 3] - wide[out]
        row = out[jump.argmax()]
        return row + 1.5, wide[row:row + int(.15 * tall)].max(), jump.max()
    ear = np.char.startswith(common.regions, "ear")
    share = ear.astype(float)
    for _ in range(12):
        share = np.maximum(ear, common.mean @ share)
    pixel = camera.distance / camera.focal
    high, wide, jump = step_out(mask)
    front = common.spots(points)[[159, 386], 2].mean()
    if jump < 2:
        return points
    for _ in range(3):
        level = points * [1, 1, .5] + [0, 0, .5 * front]  # drawings hardly shorten: half of what the lens does to the height
        own_high, own_wide, jump = step_out(outline.silhouette(camera(level)[0], common.quads, mask.shape))
        if jump < 2:
            break
        points = points.copy()
        points[:, 1] -= share * (high - own_high) * pixel
        points[:, 0] += share * np.sign(points[:, 0]) * (wide - own_wide) * pixel
    return points
