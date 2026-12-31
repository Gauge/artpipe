"""Normalized COCO-18 rig coordinates. Rendering lives in visual.py."""

COCO18_NAMES = [
    "nose", "neck",
    "r_sho", "r_elb", "r_wri",
    "l_sho", "l_elb", "l_wri",
    "r_hip", "r_knee", "r_ank",
    "l_hip", "l_knee", "l_ank",
    "r_eye", "l_eye", "r_ear", "l_ear",
]

def _kp(x, y, conf=1.0):
    return (x, y, conf)


# --- Named poses ----------------------------------------------------------
# x and y are fractions of the frame height (x = 0.5 is the centre line), so a figure keeps its build on
# every canvas shape. From the nose at 0.10 to the ankles at 0.92 it stands about 0.92 tall, with the
# shoulder joints 0.17 apart and the ears 0.08 apart, as on an adult.
# In front-facing COCO-18 / OpenPose, anatomical right (r_*) is on viewer-left (x < 0.5)
# and anatomical left (l_*) is on viewer-right (x > 0.5).

def _stand(
    head=(0.5, 0.10), neck=(0.5, 0.19),
    sho_r=(0.415, 0.21), sho_l=(0.585, 0.21),
    elb_r=(0.395, 0.35), elb_l=(0.605, 0.35),
    wri_r=(0.38, 0.48), wri_l=(0.62, 0.48),
    hip_r=(0.45, 0.50), hip_l=(0.55, 0.50),
    knee_r=(0.45, 0.71), knee_l=(0.55, 0.71),
    ank_r=(0.445, 0.92), ank_l=(0.555, 0.92),
):
    """Front-facing standing rig with configurable joint positions."""
    return [
        _kp(*head), _kp(*neck),
        _kp(*sho_r), _kp(*elb_r), _kp(*wri_r),
        _kp(*sho_l), _kp(*elb_l), _kp(*wri_l),
        _kp(*hip_r), _kp(*knee_r), _kp(*ank_r),
        _kp(*hip_l), _kp(*knee_l), _kp(*ank_l),
        # eyes/ears flanking the head point (anatomical right on viewer-left)
        _kp(head[0] - 0.018, head[1] - 0.016),
        _kp(head[0] + 0.018, head[1] - 0.016),
        _kp(head[0] - 0.040, head[1] - 0.006),
        _kp(head[0] + 0.040, head[1] - 0.006),
    ]


POSES: dict[str, list] = {
    # Neutral standing, arms slightly out at sides (A-pose)
    "stand_apy": _stand(
        wri_r=(0.345, 0.49), wri_l=(0.655, 0.49),
        elb_r=(0.375, 0.355), elb_l=(0.625, 0.355),
    ),
    # Arms crossed over chest
    "arms_crossed": _stand(
        elb_r=(0.39, 0.34), elb_l=(0.61, 0.34),
        wri_r=(0.54, 0.40), wri_l=(0.46, 0.40),
    ),
    # Right arm raised overhead (waving), left arm down
    "wave": _stand(
        elb_r=(0.295, 0.17), wri_r=(0.285, 0.04),
    ),
    # Both arms raised in a V (victory)
    "victory": _stand(
        elb_r=(0.31, 0.14), wri_r=(0.245, 0.03),
        elb_l=(0.69, 0.14), wri_l=(0.755, 0.03),
    ),
    # Hands on hips
    "hands_on_hips": _stand(
        elb_r=(0.33, 0.33), wri_r=(0.425, 0.46),
        elb_l=(0.67, 0.33), wri_l=(0.575, 0.46),
    ),
    # Pointing toward viewer-right while facing forward
    "point": _stand(
        elb_l=(0.715, 0.24), wri_l=(0.845, 0.22),
    ),
    # Walking forward: legs split in stride, arms swinging opposite, facing viewer
    "walk": _stand(
        head=(0.50, 0.10), neck=(0.50, 0.19),
        sho_r=(0.415, 0.21), sho_l=(0.585, 0.21),
        elb_r=(0.375, 0.34), elb_l=(0.615, 0.33),
        wri_r=(0.345, 0.45), wri_l=(0.655, 0.44),
        hip_r=(0.45, 0.50), hip_l=(0.55, 0.50),
        knee_r=(0.42, 0.70), knee_l=(0.57, 0.72),
        ank_r=(0.39, 0.89), ank_l=(0.59, 0.93),
    ),
    # Kneeling on one knee: hips lowered to ~0.59, left knee resting on floor, right knee bent out & foot planted
    "kneel": _stand(
        head=(0.50, 0.16), neck=(0.50, 0.25),
        sho_r=(0.39, 0.28), sho_l=(0.61, 0.28),
        elb_r=(0.33, 0.42), elb_l=(0.66, 0.43),
        wri_r=(0.35, 0.54), wri_l=(0.60, 0.56),
        hip_r=(0.44, 0.58), hip_l=(0.55, 0.60),
        knee_r=(0.28, 0.56), knee_l=(0.57, 0.88),
        ank_r=(0.28, 0.87), ank_l=(0.72, 0.83),
    ),
    # Dab: head down between bent arms
    "dab": _stand(
        head=(0.54, 0.22), neck=(0.52, 0.28),
        sho_r=(0.44, 0.30), sho_l=(0.60, 0.28),
        elb_r=(0.56, 0.20), wri_r=(0.62, 0.13),
        elb_l=(0.64, 0.34), wri_l=(0.70, 0.30),
        hip_r=(0.47, 0.52), hip_l=(0.55, 0.52),
        knee_r=(0.45, 0.72), knee_l=(0.56, 0.72),
        ank_r=(0.44, 0.92), ank_l=(0.57, 0.92),
    ),
    # Contrapposto: weight shifted, relaxed asymmetry
    "contrapposto": _stand(
        head=(0.48, 0.11), neck=(0.49, 0.20),
        sho_r=(0.40, 0.22), sho_l=(0.57, 0.22),
        elb_r=(0.365, 0.36), elb_l=(0.595, 0.36),
        wri_r=(0.41, 0.49), wri_l=(0.61, 0.49),
        hip_r=(0.45, 0.51), hip_l=(0.53, 0.51),
        knee_r=(0.42, 0.72), knee_l=(0.55, 0.71),
        ank_r=(0.39, 0.92), ank_l=(0.56, 0.92),
    ),
}

# Calibrated 3D orthographic neutral A-pose (dx from 0.5, y from top, dz toward +Z front).
# Anatomical right is viewer-left (dx < 0) at yaw=0 so OpenPose left/right limb colors
# distinguish front (0), three-quarter (45), side (90) and back (180) unambiguously.
_STAND_APY_3D = [
    (0.000, 0.100, 0.044),   # 0 nose
    (0.000, 0.190, -0.004),  # 1 neck
    (-0.085, 0.210, -0.006), # 2 r_sho
    (-0.125, 0.355, -0.010), # 3 r_elb
    (-0.155, 0.490, 0.012),  # 4 r_wri
    (0.085, 0.210, -0.006),  # 5 l_sho
    (0.125, 0.355, -0.010),  # 6 l_elb
    (0.155, 0.490, 0.012),   # 7 l_wri
    (-0.050, 0.500, 0.000),  # 8 r_hip
    (-0.050, 0.710, 0.006),  # 9 r_knee
    (-0.054, 0.920, -0.004), # 10 r_ank
    (0.050, 0.500, 0.000),   # 11 l_hip
    (0.050, 0.710, 0.006),   # 12 l_knee
    (0.054, 0.920, -0.004),  # 13 l_ank
    (-0.018, 0.084, 0.036),  # 14 r_eye
    (0.018, 0.084, 0.036),   # 15 l_eye
    (-0.040, 0.094, 0.002),  # 16 r_ear
    (0.040, 0.094, 0.002),   # 17 l_ear
]

# Poses folded toward the viewer: (dx from 0.5, y from top, dz toward +Z front), the same build as standing. Drawn
# flat from the front their thighs vanish and the figure reads as standing, so the named pose is a turned view.
_FOLDED_3D = {
    "sit": [
        (0.000, 0.300, 0.045), (0.000, 0.390, 0.000),
        (-0.085, 0.410, 0.000), (-0.115, 0.545, 0.030), (-0.075, 0.630, 0.135),
        (0.085, 0.410, 0.000), (0.115, 0.545, 0.030), (0.075, 0.630, 0.135),
        (-0.050, 0.690, 0.000), (-0.075, 0.700, 0.205), (-0.070, 0.910, 0.190),
        (0.050, 0.690, 0.000), (0.075, 0.700, 0.205), (0.070, 0.910, 0.190),
        (-0.018, 0.284, 0.037), (0.018, 0.284, 0.037), (-0.040, 0.294, -0.005), (0.040, 0.294, -0.005),
    ],
    "crouch": [
        (0.000, 0.440, 0.145), (0.000, 0.515, 0.090),
        (-0.085, 0.535, 0.080), (-0.120, 0.645, 0.160), (-0.060, 0.680, 0.270),
        (0.085, 0.535, 0.080), (0.120, 0.645, 0.160), (0.060, 0.680, 0.270),
        (-0.055, 0.780, -0.070), (-0.100, 0.725, 0.130), (-0.085, 0.920, 0.030),
        (0.055, 0.780, -0.070), (0.100, 0.725, 0.130), (0.085, 0.920, 0.030),
        (-0.018, 0.424, 0.137), (0.018, 0.424, 0.137), (-0.040, 0.434, 0.095), (0.040, 0.434, 0.095),
    ],
}
_FOLDED_VIEW = (-30.0, 10.0)   # yaw and downward tilt, in degrees, of the named pose

# What the named pose is, in words. A skeleton alone leaves the folded poses open to a standing figure.
WORDS = {
    "stand_apy": "standing upright, arms slightly away from the body",
    "arms_crossed": "standing with arms crossed over the chest",
    "wave": "standing and waving, one arm raised, the other arm hanging down",
    "victory": "standing with both arms raised high in a V",
    "hands_on_hips": "standing with both hands on the hips",
    "point": "standing and pointing sideways with one outstretched arm, the other arm hanging down",
    "walk": "walking towards the viewer",
    "sit": "sitting on a stool, knees bent, feet on the floor, hands on the thighs, seen from a three-quarter view",
    "kneel": "kneeling on one knee",
    "crouch": "crouching low, knees deeply bent, seen from a three-quarter view",
    "dab": "standing in a dab pose, face lowered into one bent arm",
    "contrapposto": "standing relaxed, weight on one leg",
}


def _folded(name: str, yaw: float, tilt: float) -> list[tuple[float, float, float]]:
    """A folded pose seen from `yaw`, tilted down so that thighs pointing at the viewer keep a length."""
    import math

    a, b = math.radians(yaw), math.radians(tilt)
    out = []
    for dx, y, dz in _FOLDED_3D[name]:
        depth = dx * math.sin(a) + dz * math.cos(a)
        out.append((0.5 + dx * math.cos(a) - dz * math.sin(a), y * math.cos(b) + depth * math.sin(b), 1.0))
    low = max(y for _, y, _ in out) - 0.92      # the feet stay on the ground line of the standing poses
    middle = (min(x for x, _, _ in out) + max(x for x, _, _ in out)) / 2 - 0.5
    return [(round(x - middle, 6), round(y - low, 6), c) for x, y, c in out]


POSES.update({name: _folded(name, *_FOLDED_VIEW) for name in _FOLDED_3D})

_DEFAULT_DZ = (
    0.044, -0.004,
    -0.006, -0.008, 0.014,
    -0.006, -0.008, 0.014,
    0.000, 0.006, -0.004,
    0.000, 0.006, -0.004,
    0.036, 0.036, 0.002, 0.002,
)


def on_canvas(points, width: int, height: int, scale: float = 1.0) -> list[tuple[float, float, float]]:
    """Named-pose points as fractions of a width x height canvas, scaled about its centre by `scale`.

    A figure too wide for a narrow canvas is made smaller as a whole, never squeezed."""
    wide = height / width
    reach = max((abs(x - 0.5) for x, _, c in points if c > 0), default=0.0) * wide * scale
    scale *= min(1.0, 0.48 / reach) if reach else 1.0
    return [(0.5 + (x - 0.5) * scale * wide, 0.5 + (y - 0.5) * scale, c) for x, y, c in points]


def project(name: str, yaw: float) -> list[tuple[float, float, float]]:
    """Project a named COCO-18 pose orthographically at yaw degrees around the vertical axis."""
    import math

    if name not in POSES:
        raise ValueError(f"Unknown pose {name!r}")
    if name == "stand_apy":
        coords3d = _STAND_APY_3D
        confs = [1.0] * 18
    elif name in _FOLDED_3D:
        coords3d = [(x - 0.5, y, 0.0) for x, y, _ in _folded(name, float(yaw), _FOLDED_VIEW[1])]
        confs = [1.0] * 18
    else:
        base = POSES[name]
        mid_x = 0.5 * (base[0][0] + base[1][0])
        coords3d = [(x - mid_x, y, dz) for (x, y, _), dz in zip(base, _DEFAULT_DZ)]
        confs = [c for _, _, c in base]

    angle = float(yaw) % 360.0
    rad = math.radians(angle)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    # Facial feature visibility under orthographic turntable rotation:
    # - nose: visible except on rear views (115..245 deg)
    # - r_eye (dx < 0): faces (-sin ~35 deg, +cos); occluded when rotated away
    # - l_eye (dx > 0): faces (+sin ~35 deg, +cos); occluded when rotated away
    # - r_ear (normal -X): visible when camera sees -X side or front/back
    # - l_ear (normal +X): visible when camera sees +X side or front/back
    out: list[tuple[float, float, float]] = []
    for idx, ((dx, y, dz), c0) in enumerate(zip(coords3d, confs)):
        if c0 <= 0:
            out.append((0.5, y, 0.0))
            continue
        vis = True
        if idx == 0:  # nose
            vis = not (115.0 < angle < 245.0)
        elif idx == 14:  # r_eye (viewer-left at front; occluded when turning toward +90..250)
            vis = (-0.42 * sin_a + 0.91 * cos_a) > -0.10 and not (105.0 < angle < 255.0)
        elif idx == 15:  # l_eye (viewer-right at front; occluded when turning toward 105..270+)
            vis = (0.42 * sin_a + 0.91 * cos_a) > -0.10 and not (105.0 < angle < 255.0)
        elif idx == 16:  # r_ear (normal -X; occluded when viewing strictly +X side ~40..140)
            vis = not (40.0 < angle < 140.0)
        elif idx == 17:  # l_ear (normal +X; occluded when viewing strictly -X side ~220..320)
            vis = not (220.0 < angle < 320.0)
        if not vis:
            out.append((0.5, y, 0.0))
        else:
            # Right-handed CCW camera orbit around +Y (matching multiview/MV-Adapter):
            # at yaw=+90 deg camera sits on +X (subject's anatomical left), so +Z nose projects viewer-left (< 0.5).
            x_proj = 0.5 + (dx if name in _FOLDED_3D else dx * cos_a - dz * sin_a)
            x_proj = min(0.98, max(0.02, x_proj))
            out.append((round(x_proj, 6), round(y, 6), float(c0)))
    return out
