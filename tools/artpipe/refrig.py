"""A posable whole-body keypoint rig for reference-image control and pose scoring.

The rig is a joint tree in a height-normalised space: ground at y=0, head top at y=1, the
character's left side on +X and its front facing +Z. Joints rotate their subtrees (forward
kinematics), so named poses are short lists of joint angles, not hand-placed 2D points.

Projection is orthographic with the camera orbiting counter-clockwise seen from above:
yaw 0 is the front view, yaw 90 shows the character's LEFT side (the figure faces image-left),
yaw 180 the back and yaw 270 the right side. Positive pitch raises the camera and looks down.
This matches design_views' `yaw_90_side: "left"`.

Keypoints follow OpenPose: body COCO-18, 6 foot points (big toe, small toe, heel per side)
and 21 points per hand (wrist, then thumb, index, middle, ring and little finger, base to tip).
Image-space records list the subject's anatomical sides, never image left or right.
"""

from __future__ import annotations

import colorsys
import math


BODY18 = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
          "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
FOOT6 = ("l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel")
FINGERS = ("thumb", "index", "middle", "ring", "little")
LIMBS = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11),
         (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17))
LIMB_COLORS = ((255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
               (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
               (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85))
HAND_LINKS = tuple((0 if k == 0 else 1 + 4 * f + k - 1, 1 + 4 * f + k) for f in range(5) for k in range(4))
FOOT_LINKS = ((13, "l_big_toe"), (13, "l_small_toe"), (13, "l_heel"),
              (10, "r_big_toe"), (10, "r_small_toe"), (10, "r_heel"))

# Landmark heights of a 7.5-head adult as fractions of standing height (classical canon).
CANON_HEADS = 7.5
_CANON = {
    "head_top": 1.0, "eye": 0.933, "ear": 0.925, "nose": 0.905, "chin": 0.8667, "neck": 0.83,
    "shoulder": 0.815, "chest": 0.72, "waist": 0.61, "hip": 0.52, "crotch": 0.48,
    "knee": 0.285, "ankle": 0.04,
}
GUIDE_LINES = ("head_top", "eye", "chin", "shoulder", "chest", "waist", "crotch", "knee", "ankle")
DEFAULT_PROPORTIONS = {
    "heads": 7.5,            # standing height in head heights
    "shoulder_width": 0.22,  # shoulder joint to shoulder joint, fraction of height
    "hip_width": 0.10,       # hip joint to hip joint
    "upper_arm": 0.186,
    "forearm": 0.146,
    "hand": 0.108,           # wrist to middle fingertip
    "foot": 0.15,            # heel to big-toe tip
    "hip_height": None,      # hip joint height; None follows the head count
    "knee_height": None,     # knee joint height; None follows the head count
}
HAND_SHAPES = ("open", "relaxed", "fist", "spread")


def proportions(overrides: dict | None = None) -> dict:
    out = dict(DEFAULT_PROPORTIONS)
    for key, value in (overrides or {}).items():
        if key not in out:
            raise ValueError(f"unknown proportion {key!r}; use {sorted(out)}")
        if value is None and DEFAULT_PROPORTIONS[key] is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"proportion {key} must be a positive number")
        out[key] = float(value)
    if not 2.0 <= out["heads"] <= 10.0:
        raise ValueError("heads must be in 2..10")
    return out


def landmark_heights(props: dict) -> dict:
    """Guide-line heights (fraction of standing height) for the given head count."""
    head = 1.0 / props["heads"]
    canon_head = 1.0 / CANON_HEADS
    body_scale = (1.0 - head) / (1.0 - canon_head)
    out = {}
    for name, y in _CANON.items():
        if y >= _CANON["chin"]:
            out[name] = 1.0 - (1.0 - y) * head / canon_head
        else:
            out[name] = y * body_scale
    if props.get("hip_height"):
        shift = props["hip_height"] - out["hip"]
        out["crotch"] += shift
        out["hip"] = props["hip_height"]
        out["waist"] += shift * 0.5
    if props.get("knee_height"):
        out["knee"] = props["knee_height"]
    return out


def _rot(axis: str, deg: float) -> np.ndarray:
    import numpy as np
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _euler(xyz) -> np.ndarray:
    import numpy as np
    x, y, z = xyz
    return _rot("z", z) @ _rot("y", y) @ _rot("x", x)


def _skeleton(props: dict):
    """Rest joint tree in a T-pose: {name: (parent, offset)} in parent order."""
    lm = landmark_heights(props)
    head = 1.0 / props["heads"]
    hs = head / (1.0 / CANON_HEADS)  # head-size factor against the canon
    sw, hw = props["shoulder_width"] / 2, props["hip_width"] / 2
    pelvis_y = lm["hip"]
    tree = {
        "pelvis": (None, (0.0, pelvis_y, 0.0)),
        "spine": ("pelvis", (0.0, lm["waist"] - pelvis_y, 0.0)),
        "chest": ("spine", (0.0, lm["chest"] - lm["waist"], 0.0)),
        "neck": ("chest", (0.0, lm["neck"] - lm["chest"], 0.0)),
        "head": ("neck", (0.0, lm["chin"] - lm["neck"] + 0.2 * head, 0.0)),
        "nose": ("head", (0.0, lm["nose"] - lm["chin"] - 0.2 * head, 0.045 * hs)),
        "head_top": ("head", (0.0, 1.0 - lm["chin"] - 0.2 * head, 0.0)),
    }
    for s, sign in (("l", 1.0), ("r", -1.0)):
        tree.update({
            f"{s}_eye": ("head", (sign * 0.0115 * hs, lm["eye"] - lm["chin"] - 0.2 * head, 0.038 * hs)),
            f"{s}_ear": ("head", (sign * 0.035 * hs, lm["ear"] - lm["chin"] - 0.2 * head, 0.0)),
            f"{s}_clavicle": ("chest", (sign * 0.02, lm["shoulder"] - lm["chest"], 0.0)),
            f"{s}_shoulder": (f"{s}_clavicle", (sign * (sw - 0.02), 0.0, 0.0)),
            f"{s}_elbow": (f"{s}_shoulder", (sign * props["upper_arm"], 0.0, 0.0)),
            f"{s}_wrist": (f"{s}_elbow", (sign * props["forearm"], 0.0, 0.0)),
            f"{s}_hip": ("pelvis", (sign * hw, 0.0, 0.0)),
            f"{s}_knee": (f"{s}_hip", (0.0, lm["knee"] - pelvis_y, 0.0)),
            f"{s}_ankle": (f"{s}_knee", (0.0, lm["ankle"] - lm["knee"], 0.0)),
        })
        _hand_tree(tree, s, sign, props["hand"])
    return tree


# Finger base positions (along the hand, across the palm) and segment lengths as fractions of
# hand length, for a T-pose left hand with fingers along +X, palm down (-Y) and thumb forward (+Z).
_FINGER_BASE = {"thumb": (0.12, 0.10), "index": (0.42, 0.075), "middle": (0.43, 0.025),
                "ring": (0.41, -0.025), "little": (0.38, -0.07)}
_FINGER_SEGS = {"thumb": (0.17, 0.13, 0.11), "index": (0.24, 0.14, 0.11),
                "middle": (0.27, 0.16, 0.12), "ring": (0.25, 0.15, 0.11), "little": (0.19, 0.11, 0.10)}


def _hand_tree(tree, s, sign, length):
    import numpy as np
    for f in FINGERS:
        along, across = _FINGER_BASE[f]
        if f == "thumb":
            tree[f"{s}_{f}1"] = (f"{s}_wrist", (sign * along * length, -0.03 * length, across * length))
            direction = np.array([sign * 0.8, -0.2, 0.55])
        else:
            tree[f"{s}_{f}1"] = (f"{s}_wrist", (sign * along * length, 0.0, across * length))
            direction = np.array([sign * 1.0, 0.0, 0.0])
        direction = direction / np.linalg.norm(direction)
        for k, seg in enumerate(_FINGER_SEGS[f], start=2):
            tree[f"{s}_{f}{k}"] = (f"{s}_{f}{k - 1}", tuple(direction * seg * length))


def _hand_rotations(s: str, sign: float, shape: str) -> dict:
    if shape not in HAND_SHAPES:
        raise ValueError(f"hand shape must be one of {HAND_SHAPES}")
    curl = {"open": (0, 0, 0), "spread": (0, 0, 0), "relaxed": (25, 35, 20), "fist": (88, 100, 70)}[shape]
    spread = {"open": 1.0, "spread": 2.2, "relaxed": 0.6, "fist": 0.0}[shape]
    rots = {}
    for i, f in enumerate(FINGERS):
        if f == "thumb":
            t = {"open": (0, 0, 0), "spread": (-15, 0, 0), "relaxed": (10, 15, 10), "fist": (35, 40, 30)}[shape]
            # The thumb curls toward the palm about its own long axis direction.
            for k, deg in zip((1, 2, 3), t):
                rots[f"{s}_thumb{k}"] = (0.0, sign * deg * 0.6, -sign * deg)
            continue
        fan = (i - 2.0) * 5.0 * spread  # index fans toward the thumb, little finger away
        mcp, pip, dip = curl
        # Curling bends fingers from +X toward the palm (-Y): about Z for the left hand.
        rots[f"{s}_{f}1"] = (0.0, sign * fan, -sign * mcp)
        rots[f"{s}_{f}2"] = (0.0, 0.0, -sign * pip)
        rots[f"{s}_{f}3"] = (0.0, 0.0, -sign * dip)
    return rots


def pose_rotations(spec: dict) -> dict:
    """Joint rotations from plain pose facts. Angles are in degrees; sides are anatomical.

    Keys (all optional, neutral 0 unless noted):
      arm_angle / l_arm_angle / r_arm_angle: arm angle BELOW horizontal (0 = T-pose, 90 = arms down,
        negative raises the arm; -80 is nearly overhead). Default 45.
      arm_forward / l_arm_forward / r_arm_forward: raise the arm forward (flexion).
      elbow / l_elbow / r_elbow: elbow bend.
      palms: "down" (default: T-pose palms down, which face the thighs once the arms drop),
        "forward" or "back".
      hip_forward / l_ and r_: hip flexion (thigh forward). hip_out / l_ and r_: leg abduction.
      knee / l_knee / r_knee: knee bend.
      spine_forward: forward bend split over spine and chest. spine_twist: torso yaw, positive
        turns the chest toward the character's left. spine_side: lean toward the character's left.
      head_turn, head_tilt, head_nod.
      hands / l_hand / r_hand: one of HAND_SHAPES (default relaxed).
    """
    def side(key, s, default=0.0):
        return float(spec.get(f"{s}_{key}", spec.get(key, default)))

    rots = {}
    fwd = float(spec.get("spine_forward", 0.0))
    twist = float(spec.get("spine_twist", 0.0))
    lean = float(spec.get("spine_side", 0.0))
    rots["spine"] = (fwd * 0.5, twist * 0.5, -lean * 0.5)
    rots["chest"] = (fwd * 0.5, twist * 0.5, -lean * 0.5)
    rots["neck"] = (float(spec.get("head_nod", 0.0)) * 0.5, float(spec.get("head_turn", 0.0)) * 0.5,
                    -float(spec.get("head_tilt", 0.0)) * 0.5)
    rots["head"] = rots["neck"]
    palms = spec.get("palms", "down")
    if palms not in ("down", "forward", "back"):
        raise ValueError("palms must be down, forward or back")
    for s, sign in (("l", 1.0), ("r", -1.0)):
        drop = side("arm_angle", s, 45.0)
        forward = side("arm_forward", s)
        roll = {"down": 0.0, "forward": -90.0, "back": 90.0}[palms]
        # Drop about Z (toward -Y), then swing forward about Y (toward +Z), roll about the arm axis.
        rots[f"{s}_shoulder"] = (roll, -sign * forward, -sign * drop)
        rots[f"{s}_elbow"] = (0.0, -sign * side("elbow", s), 0.0)
        hip_fwd, hip_out = side("hip_forward", s), side("hip_out", s, 3.0)
        rots[f"{s}_hip"] = (-hip_fwd, 0.0, sign * hip_out)
        rots[f"{s}_knee"] = (side("knee", s), 0.0, 0.0)
        shape = spec.get(f"{s}_hand", spec.get("hands", "relaxed"))
        rots.update(_hand_rotations(s, sign, shape))
    return rots


POSES = {
    # Modelling poses
    "apose": {"arm_angle": 45, "palms": "down", "hands": "relaxed"},
    "tpose": {"arm_angle": 0, "palms": "down", "hands": "open"},
    "relaxed": {"arm_angle": 80, "elbow": 8, "palms": "down", "hands": "relaxed", "hip_out": 2},
    # Range-of-motion poses for rigging and deformation
    "arms_up": {"arm_angle": -80, "palms": "forward", "hands": "open", "hip_out": 4},
    "arms_forward": {"arm_angle": 90, "arm_forward": 90, "palms": "down", "hands": "open"},
    "crouch": {"arm_angle": 75, "arm_forward": 35, "elbow": 20, "hip_forward": 95, "knee": 115,
               "spine_forward": 25, "hip_out": 10, "hands": "relaxed", "palms": "down"},
    "deep_knee_bend": {"arm_angle": 90, "arm_forward": 90, "hip_forward": 120, "knee": 145,
                       "spine_forward": 35, "hip_out": 14, "hands": "open", "palms": "down"},
    "twist": {"arm_angle": 45, "palms": "down", "spine_twist": 50, "head_turn": 10, "hands": "relaxed"},
    "reach": {"r_arm_angle": -45, "r_arm_forward": 70, "l_arm_angle": 80, "palms": "down",
              "spine_side": 8, "r_hand": "open", "l_hand": "relaxed"},
    "fists": {"arm_angle": 45, "elbow": 15, "palms": "down", "hands": "fist"},
    "bend_forward": {"arm_angle": 75, "arm_forward": 65, "spine_forward": 75,
                     "palms": "down", "hands": "relaxed"},
    "sit": {"arm_angle": 75, "arm_forward": 30, "elbow": 40, "hip_forward": 90, "knee": 90,
            "palms": "down", "hands": "relaxed"},
}


def solve(pose: str | dict = "apose", props: dict | None = None) -> dict:
    """World-space 3D joints {name: xyz} for a named pose or a pose-facts dict, feet on the ground."""
    import numpy as np
    props = proportions(props)
    if isinstance(pose, str) and pose not in POSES:
        raise ValueError(f"unknown pose {pose!r}; use one of {sorted(POSES)}")
    facts = POSES[pose] if isinstance(pose, str) else pose
    rots = pose_rotations(facts)
    tree = _skeleton(props)
    world, frames = {}, {}
    for name, (parent, offset) in tree.items():
        local = _euler(rots.get(name, (0.0, 0.0, 0.0)))
        if parent is None:
            world[name], frames[name] = np.array(offset, float), local
        else:
            world[name] = world[parent] + frames[parent] @ np.array(offset, float)
            frames[name] = frames[parent] @ local
    # Feet stay flat on the ground and point forward, whatever the leg rotation.
    foot = props["foot"]
    for s, sign in (("l", 1.0), ("r", -1.0)):
        ankle = world[f"{s}_ankle"]
        world[f"{s}_heel"] = ankle + np.array([0.0, -0.035, -0.22 * foot])
        world[f"{s}_big_toe"] = ankle + np.array([sign * 0.008, -0.038, 0.78 * foot])
        world[f"{s}_small_toe"] = ankle + np.array([sign * 0.035, -0.038, 0.62 * foot])
    floor = min(p[1] for n, p in world.items() if n.endswith(("heel", "toe")))
    for name in world:
        world[name] = world[name] - np.array([0.0, floor, 0.0])
    # Every pose keeps the standing figure's scale, so ROM poses share the body views' scale.
    world["_height"] = np.array([0.0, _standing_height(props), 0.0])
    return world


def _standing_height(props: dict) -> float:
    import numpy as np
    tree = _skeleton(props)
    world = {}
    for name, (parent, offset) in tree.items():
        world[name] = np.array(offset, float) + (world[parent] if parent else 0.0)
    return float(world["head_top"][1] - (world["l_ankle"][1] - 0.038))


def camera_axes(yaw: float, pitch: float = 0.0):
    import numpy as np
    t, p = math.radians(yaw), math.radians(pitch)
    toward = np.array([math.sin(t) * math.cos(p), math.sin(p), math.cos(t) * math.cos(p)])
    right = np.array([math.cos(t), 0.0, -math.sin(t)])
    up = np.cross(toward, right)
    return right, up, toward


def _hand_names(s):
    return [f"{s}_wrist"] + [f"{s}_{f}{k}" for f in FINGERS for k in (1, 2, 3, 4)]


def project(world: dict, yaw: float = 0.0, pitch: float = 0.0, *, size=(832, 1216),
            figure_scale: float = 0.86, ground_ratio: float = 0.95, focus: str | None = None,
            margin: float = 0.12) -> dict:
    """Orthographic image-space keypoints in pixels.

    Full-figure framing puts a standing figure's height at figure_scale of the canvas height with
    the ground line at ground_ratio, matching design_views' shared scale. `focus` frames a joint
    group instead ("head", "l_hand", "r_hand", "l_foot", "r_foot", "upper_body") with `margin`.
    Returns {"body": 18 points, "foot": 6, "l_hand": 21, "r_hand": 21, "depth": {...},
    "guides": {line: y_px}, "scale_px": pixels per unit height}; hidden points are not removed.
    """
    import numpy as np
    w, h = int(size[0]), int(size[1])
    right, up, toward = camera_axes(yaw, pitch)
    names = [n for n in world if not n.startswith("_")]
    pts = {n: np.array([world[n] @ right, world[n] @ up, world[n] @ toward]) for n in names}
    height = float(world["_height"][1])
    if focus is None:
        scale = h * figure_scale / height
        ox = w / 2.0
        oy = h * ground_ratio
        cx = 0.0
        to_px = lambda p: (ox + (p[0] - cx) * scale, oy - p[1] * scale)
    else:
        group = _focus_names(focus)
        xs = [pts[n][0] for n in group]
        ys = [pts[n][1] for n in group]
        span = max(max(xs) - min(xs), (max(ys) - min(ys)) * w / h, 1e-6)
        scale = w * (1 - 2 * margin) / span
        if (max(ys) - min(ys)) * scale > h * (1 - 2 * margin):
            scale = h * (1 - 2 * margin) / max(max(ys) - min(ys), 1e-6)
        mx, my = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        to_px = lambda p: (w / 2 + (p[0] - mx) * scale, h / 2 - (p[1] - my) * scale)
    out = {
        "body": [list(map(float, to_px(pts[n]))) for n in BODY18],
        "foot": [list(map(float, to_px(pts[n]))) for n in FOOT6],
        "l_hand": [list(map(float, to_px(pts[n]))) for n in _hand_names("l")],
        "r_hand": [list(map(float, to_px(pts[n]))) for n in _hand_names("r")],
        "depth": {n: float(pts[n][2]) for n in names},
        "scale_px": float(scale),
        "size": [w, h],
    }
    if focus is None and abs(pitch) < 1e-6:
        out["guides"] = {"ground": float(oy), "head_top": float(oy - height * scale)}
    return out


def _focus_names(focus):
    if focus == "head":
        return ["nose", "head_top", "l_ear", "r_ear", "l_eye", "r_eye", "neck"]
    if focus in ("l_hand", "r_hand"):
        return _hand_names(focus[0])
    if focus in ("l_foot", "r_foot"):
        s = focus[0]
        return [f"{s}_ankle", f"{s}_heel", f"{s}_big_toe", f"{s}_small_toe"]
    if focus == "upper_body":
        return ["head_top", "l_shoulder", "r_shoulder", "l_hip", "r_hip", "l_elbow", "r_elbow"]
    raise ValueError("focus must be head, l_hand, r_hand, l_foot, r_foot or upper_body")


def hand_world(shape: str = "open", side: str = "l", props: dict | None = None) -> dict:
    """A single hand in a viewing frame: fingers up (+Y), palm facing +Z (the camera at yaw 0).

    For the left hand the thumb points to image-left in this palm view; yaw 180 shows the back.
    """
    import numpy as np
    if side not in ("l", "r"):
        raise ValueError("side must be l or r")
    props = proportions(props)
    sign = 1.0 if side == "l" else -1.0
    tree = {}
    tree[f"{side}_wrist"] = (None, (0.0, 0.0, 0.0))
    _hand_tree(tree, side, sign, props["hand"])
    rots = _hand_rotations(side, sign, shape)
    world, frames = {}, {}
    for name, (parent, offset) in tree.items():
        local = _euler(rots.get(name, (0.0, 0.0, 0.0)))
        if parent is None:
            world[name], frames[name] = np.array(offset, float), local
        else:
            world[name] = world[parent] + frames[parent] @ np.array(offset, float)
            frames[name] = frames[parent] @ local
    # T-pose left hand: fingers +X, palm -Y, thumb +Z. Turn fingers up and the palm to +Z.
    turn = _rot("y", -90) @ _rot("z", 90) if side == "l" else _rot("y", 90) @ _rot("z", -90)
    for name in world:
        world[name] = turn @ world[name]
    world["_height"] = np.array([0.0, props["hand"], 0.0])
    return world


def project_hand(world: dict, side: str, yaw: float = 0.0, pitch: float = 0.0, size=(1024, 1024),
                 margin: float = 0.14) -> dict:
    import numpy as np
    right, up, toward = camera_axes(yaw, pitch)
    names = _hand_names(side)
    pts = np.array([[world[n] @ right, world[n] @ up, world[n] @ toward] for n in names])
    w, h = int(size[0]), int(size[1])
    span = max(np.ptp(pts[:, 0]) * h / w, np.ptp(pts[:, 1]), 1e-6)
    scale = h * (1 - 2 * margin) / span
    mx, my = (pts[:, 0].max() + pts[:, 0].min()) / 2, (pts[:, 1].max() + pts[:, 1].min()) / 2
    px = [[float(w / 2 + (x - mx) * scale), float(h / 2 - (y - my) * scale)] for x, y, _ in pts]
    return {f"{side}_hand": px, "depth": {n: float(p[2]) for n, p in zip(names, pts)},
            "scale_px": float(scale), "size": [w, h]}


def draw(points: dict, size=None, *, hands: bool = True, feet: bool = True, width: int | None = None):
    """Render OpenPose-style colours on black: limbs as ellipses, joints as dots, hands as lines.

    Far limbs are drawn first so near limbs overlap them, which keeps a side view readable.
    Returns an HxWx3 uint8 array.
    """
    import numpy as np
    import cv2

    w, h = [int(v) for v in (size or points["size"])]
    img = np.zeros((h, w, 3), np.uint8)
    rad = width or max(3, round(min(w, h) / 158))
    depth = points.get("depth", {})
    body = points.get("body")
    if body:
        name_depth = lambda i: depth.get(BODY18[i], 0.0)
        order = sorted(range(len(LIMBS)), key=lambda k: min(name_depth(LIMBS[k][0]), name_depth(LIMBS[k][1])))
        for k in order:
            a, b = LIMBS[k]
            (x, y), (u, v) = body[a], body[b]
            color = tuple(round(c * 0.6) for c in LIMB_COLORS[k])
            length = math.hypot(u - x, v - y)
            if length < 1:
                continue
            angle = math.degrees(math.atan2(v - y, u - x))
            cv2.ellipse(img, (round((x + u) / 2), round((y + v) / 2)), (round(length / 2), rad), angle,
                        0, 360, color, -1, cv2.LINE_AA)
        for i, (x, y) in enumerate(body):
            cv2.circle(img, (round(x), round(y)), rad, LIMB_COLORS[i], -1, cv2.LINE_AA)
        if feet and points.get("foot"):
            for ankle, name in FOOT_LINKS:
                fx, fy = points["foot"][FOOT6.index(name)]
                ax, ay = body[ankle]
                cv2.line(img, (round(ax), round(ay)), (round(fx), round(fy)), (170, 170, 0), max(2, rad // 2),
                         cv2.LINE_AA)
                cv2.circle(img, (round(fx), round(fy)), max(2, rad - 1), (255, 255, 0), -1, cv2.LINE_AA)
    if hands:
        hand_w = max(2, rad // 2 if body else rad)
        for key in ("l_hand", "r_hand"):
            pts = points.get(key)
            if not pts:
                continue
            for e, (a, b) in enumerate(HAND_LINKS):
                rgb = colorsys.hsv_to_rgb(e / len(HAND_LINKS), 1.0, 1.0)
                cv2.line(img, tuple(round(v) for v in pts[a]), tuple(round(v) for v in pts[b]),
                         tuple(round(c * 255) for c in rgb), hand_w, cv2.LINE_AA)
            for x, y in pts:
                cv2.circle(img, (round(x), round(y)), max(2, hand_w), (0, 0, 255), -1, cv2.LINE_AA)
    return img


def guide_heights(props: dict | None = None, pose: str | dict = "apose") -> dict:
    """Guide-line heights as fractions of the posed standing height, for sheet overlays and checks."""
    p = proportions(props)
    lm = landmark_heights(p)
    world = solve(pose, p)
    height = float(world["_height"][1])
    out = {name: lm[name] / height for name in GUIDE_LINES if name in lm}
    out["head_top"] = 1.0
    out["shoulder"] = float((world["l_shoulder"][1] + world["r_shoulder"][1]) / 2 / height)
    out["eye"] = float(world["l_eye"][1] / height)
    out["knee"] = float(world["l_knee"][1] / height)
    out["ankle"] = float(world["l_ankle"][1] / height)
    return out
