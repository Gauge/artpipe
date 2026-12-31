"""Idle and walk as wanted joint angles per frame, for a figure seen from the front, the back or the side.

Side: the gait of a person at normal speed (hip, knee and ankle angles over one cycle of one leg; the other leg is half
a cycle later). Front and back: steps in place; a lifted thigh points at the viewer and is drawn shorter. Every pose is
absolute, so arms that were drawn stretched out for cutting hang down before anything moves.
"""
import math

import numpy as np

# Share of the cycle from heel strike: thigh from the vertical, knee bend, foot from lying flat (degrees).
THIGH = ((0, 25), (.1, 23), (.2, 16), (.3, 7), (.4, -3), (.5, -12), (.6, -8), (.7, 10), (.8, 25), (.9, 30))
KNEE = ((0, 5), (.1, 15), (.2, 15), (.3, 9), (.4, 6), (.5, 21), (.6, 46), (.7, 67), (.8, 57), (.9, 22))
PITCH = ((0, 18), (.1, 0), (.2, 0), (.3, 0), (.4, -7), (.5, -22), (.6, -46), (.7, -38), (.8, -14), (.9, 8))


def curve(table, t):
    """Smooth closed curve through `table` at t in cycles."""
    from scipy.interpolate import CubicSpline
    x, y = zip(*table)
    return float(CubicSpline([*x, x[0] + 1], [*y, y[0]], bc_type="periodic")(t % 1))


def wave(t):
    return math.cos(2 * math.pi * t)


def side(motion, t, limb, foot):
    """{upper, lower, tip, stretch...} of one limb at t. `foot`: angle from ankle to toe of a flat foot."""
    lead = 0 if limb["near"] else .5
    if limb["word"] == "leg":
        if motion == "idle":
            up = 5 if limb["near"] else -5
            bend = 5 + 2 * (1 - wave(t)) / 2
            return {"upper": up + bend / 2, "lower": up - bend / 2, "tip": foot}
        thigh = curve(THIGH, t + lead)
        return {"upper": thigh, "lower": thigh - curve(KNEE, t + lead), "tip": foot + curve(PITCH, t + lead)}
    if motion == "idle":
        breath = 1.5 * wave(t)
        return {"upper": -4 + breath, "lower": 9 + breath}
    swing = -wave(t + lead - .03)                       # forward when the leg of the same side is back
    upper = 24 * swing - 3
    return {"upper": upper, "lower": upper + 20 + 12 * swing}


def bent(motion, t, limb, turned):
    """Swing in degrees of an arm that keeps its drawn bend: it turns as a whole at the shoulder."""
    if motion == "idle":
        return .8 * wave(t)
    if turned:
        return -10 * wave(t + (0 if limb["near"] else .5) - .03)
    return 2.5 * math.sin(2 * math.pi * (t + (0 if limb["side"] == "l" else .5)))


def front(motion, t, limb, hang):
    """The same for a front or back view, angles outwards from the middle. `hang`: how far this arm must stay out."""
    lead = 0 if limb["side"] == "l" else .5
    phase = (t + lead) % 1
    lift = max(0.0, -math.sin(2 * math.pi * phase)) if motion == "walk" else 0.0
    if limb["word"] == "leg":
        if motion == "idle":
            give = .985 + .01 * wave(t)
            return {"upper": 4, "lower": 2, "upper_stretch": give, "lower_stretch": 1}
        rise = 48 * lift
        return {"upper": 3 + 5 * lift, "lower": 1 - 2 * lift, "upper_stretch": math.cos(math.radians(rise)),
                "lower_stretch": math.cos(math.radians(.6 * rise)), "lift": lift}
    if motion == "idle":
        breath = 1.2 * wave(t)
        return {"upper": hang + breath, "lower": hang - 7 + breath}
    # The arm swings with the opposite leg: ahead it bends and points at the viewer, behind it only looks shorter.
    swing = math.sin(2 * math.pi * phase)
    ahead, behind = max(0, swing), max(0, -swing)
    return {"upper": hang + 3 * ahead + 2 * behind, "lower": hang - 7 - 16 * ahead + 3 * behind,
            "upper_stretch": 1 - .10 * ahead - .05 * behind, "lower_stretch": 1 - .26 * ahead - .08 * behind}


def sway(motion, view, t):
    """Sideways hip shift (share of figure height), lean and head tilt in degrees."""
    if motion == "idle":
        return 0, 0, .8 * wave(t)
    if view in ("front", "back"):
        s = math.sin(2 * math.pi * t)                  # towards the leg that carries the weight
        return .009 * s, .9 * s, -.7 * s
    return 0, 1.5 + .5 * wave(2 * t), .8 * wave(2 * t + .2)
