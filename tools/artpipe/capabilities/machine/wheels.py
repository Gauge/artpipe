"""Planar wheel profiles. Tooth zero is centred on +X."""

from math import cos, pi, radians, sin, sqrt, tan, tau

import numpy as np

from .solids import height, loft, ring, section


def involute(teeth, module, pressure=20, backlash=.1, samples=6):
    """Sample the two true involute flanks from the base or root to the addendum.

    Backlash is shared equally between two gears. Below the base circle, a
    radial relief joins the dedendum. No hob cutter or manufacturing allowance.
    """
    if not isinstance(teeth, int) or teeth < 6 or module <= 0 or not 10 <= pressure <= 30:
        raise ValueError("expected at least six teeth, positive module and 10..30 degree pressure")
    pitch = module * teeth / 2
    alpha = radians(pressure)
    base = pitch * cos(alpha)
    root, tip = pitch - 1.25 * module, pitch + module
    half = pi / (2 * teeth) + tan(alpha) - alpha - backlash / (4 * pitch)
    t = np.linspace(sqrt(max(0, (root / base) ** 2 - 1)), sqrt((tip / base) ** 2 - 1), samples)
    r = base * np.hypot(1, t)
    angle = half - (t - np.arctan(t))
    if angle[-1] <= 0 or backlash < 0 or angle[0] >= pi / teeth:
        raise ValueError("tooth flanks cross, change pitch, pressure or backlash")
    if root < base - 1e-6:
        r, angle = np.r_[root, r], np.r_[angle[0], angle]
    theta = np.r_[-pi / teeth, -angle, 0, angle[::-1]]
    radii = np.r_[root, r, tip, r[::-1]]
    theta = np.arange(teeth)[:, None] * (tau / teeth) + theta
    return np.stack((radii * np.cos(theta), radii * np.sin(theta)), axis=-1).reshape(-1, 2)


def _windows(s, radius):
    count = s.get("spokes", 0)
    if not count:
        return []
    if count < 2:
        raise ValueError("at least two spokes required")
    hub = s.get("hub", .26 * radius)
    rim = radius - s.get("rim", .14 * radius)
    width = s.get("spoke_width", .115 * radius)
    if not s.get("bore", 0) < hub < rim < radius or not 0 < width < 2 * hub * sin(pi / count):
        raise ValueError("spokes consume the hub or rim")
    turn = radians(s.get("spoke_angle", 0))
    holes = []
    for i in range(count):
        a = turn + tau * i / count
        points = []
        for r, reverse in [(rim, False), (hub, True)]:
            trim = np.arcsin(.5 * width / r)
            arc = np.linspace(a + trim, a + tau / count - trim, 5 + 48 // count)
            if reverse:
                arc = arc[::-1]
            points.extend(r * np.column_stack((np.cos(arc), np.sin(arc))))
        holes.append(points)
    return holes


def drill(s):
    holes = []
    if s.get("bore"):
        holes.append(ring(s["bore"], 40))
    for x, y, r in s.get("holes", []):
        holes.append(ring(r, 32, [x, y]))
    if s.get("bolts"):
        for p in ring(s["bolt_circle"], s["bolts"], angle=radians(s.get("bolt_angle", 0))):
            holes.append(ring(s["hole"], 32, p))
    return holes


def wheel(kind, s):
    if kind in ("pinion", "gear"):
        m = s["module"]
        root = (s["teeth"] / 2 - 1.25) * m
        outline = involute(s["teeth"], m, s.get("pressure", 20), s.get("backlash", min(.1, .18*m)))
    elif kind in ("ratchet", "escape_wheel"):
        n, r = s["teeth"], s["radius"]
        root = r - s.get("tooth_depth", min(.24*r, 5*r/n))
        # The pallet locks on the steep face and releases over the long ramp.
        profile = [(-.40, root), (-.06, r), (.06, r), (-.20, root)]
        if kind == "ratchet":
            profile = [(-.45, root), (-.06, r), (.06, r), (.12, root)]
        outline = [(rad * cos(tau*(i+t)/n), rad * sin(tau*(i+t)/n))
                   for i in range(n) for t, rad in profile]
    else:
        root = s["radius"]
        outline = ring(root, s.get("sides", 96))
    holes = drill(s) + _windows(s, root)
    return loft([outline, *holes], height(s), s.get("bevel", min(.15, .008*root)))


def pallet(s):
    """Fork on a pivot with opposed locking faces and a slot for the impulse pin."""
    reach = s["length"]
    span = s["span"] / 2
    w = s.get("arm", .12 * reach)
    a, b = .22 * reach, .8 * reach
    shape = section(ring(1.6 * w, 36))
    shape += section([[-w, 0], [w, 0], [w, b], [1.3*w, reach], [.48*w, reach],
                      [.48*w, b], [-.48*w, b], [-.48*w, reach], [-1.3*w, reach], [-w, b]])
    for sign in [-1, 1]:
        shape += section([(sign * x, y) for x, y in [
            (0, w/2), (span, -a), (span - w/2, -a - 1.8*w),
            (span - 1.25*w, -a - 1.5*w), (span - w, -a - .55*w), (0, -w/2)]])
    return shape
