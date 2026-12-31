"""Calibrate the front from physical height and put toes, heels and crown at their own depths."""

import math
from copy import deepcopy
import numpy as np

REACH = {
    "toe": 0.11,
    "heel": 0.04,
    "side": 0.09,
    "crown": 0.0,
}  # how far they lie before the figure's axis, in figure heights; the heel behind it


def middle(cam, v):
    if "middle_row" in v:
        return v["middle_row"]
    return cam.get("middle_row", cam["picture_size"][1] / 2)


def metres(cam, v, row, near=0.0):
    """the height of a row at the figure's axis, or `near` metres before it"""
    t, q = (
        math.radians(v["tilt_down_degrees"]),
        (middle(cam, v) - row) / v["focal_pixels"],
    )
    return cam["height_m"] + (cam["distance_m"] - near) * (
        q * math.cos(t) - math.sin(t)
    ) / (math.cos(t) + q * math.sin(t))


def slope(
    cam, v, h, near=0.0
):  # the inverse of metres: (middle_row - row) / focal_pixels
    t, up, d = (
        math.radians(v["tilt_down_degrees"]),
        h - cam["height_m"],
        cam["distance_m"] - near,
    )
    return (up * math.cos(t) + d * math.sin(t)) / (d * math.cos(t) - up * math.sin(t))


def reach(cam, cuts, heads=None):
    """REACH as measured in the figure masks {view: mask}: the width over both feet in front, toes, heels and crown from the sides.
    heads {view: mask of the bare head}: the crown lies there, not on a hat, bun, horn or shell above it."""
    got = {}
    for a, sign in (
        ("0", 0),
        ("90", -1),
        ("270", 1),
    ):  # at 90 the figure looks to the left edge, at 270 to the right
        if a not in cuts:
            continue
        m = cuts[a]
        r = np.flatnonzero(m.any(1))
        tall = r[-1] - r[0]
        mid = cam["views"][a].get("axis_column", m.shape[1] / 2)
        c = np.flatnonzero(m[r[-1] - int(0.04 * tall) :].any(0))
        ends = (c[0] - mid) / tall, (c[-1] - mid) / tall
        if not sign:
            got.setdefault("side", []).append((ends[1] - ends[0]) / 2)
            continue
        head = (heads or {}).get(a, m)
        first = np.flatnonzero(head.any(1))[0]
        top = np.flatnonzero(
            head[first : first + max(2, int(0.004 * tall))].any(0)
        ).mean()
        got.setdefault("toe", []).append(max(e * sign for e in ends))
        got.setdefault("heel", []).append(max(-e * sign for e in ends))
        got.setdefault("crown", []).append((top - mid) / tall * sign)
    return REACH | {k: float(np.mean(v)) for k, v in got.items()}


def crowns(cam, cuts, heads):
    """{view: metres} of the bare head's crown, each at the distance where the head stands."""
    front = cam["views"]["0"]
    r = np.flatnonzero(cuts["0"].any(1))
    ahead = reach(cam, cuts, heads)["crown"] * (
        metres(cam, front, r[0]) - metres(cam, front, r[-1])
    )
    return {
        a: metres(
            cam,
            cam["views"][a],
            np.flatnonzero(m.any(1))[0],
            ahead * math.cos(math.radians(cam["views"][a].get("turn", float(a)))),
        )
        for a, m in heads.items()
    }


def even(cam, rows, at=REACH):
    """The camera with every view of rows {view: (crown row, sole row)} at the heights of view 0. at: reach() of the pictures.
    A crown row None (the head is hidden from there) keeps the lens of the front and stands on its soles."""
    new = deepcopy(cam)
    front = cam["views"]["0"]
    tall = metres(cam, front, rows["0"][0]) - metres(cam, front, rows["0"][1])
    crown = sole = 0.0
    for _ in range(4):
        crown, sole = (
            metres(cam, front, rows["0"][0], at["crown"] * tall),
            metres(cam, front, rows["0"][1], at["toe"] * tall),
        )
        tall = crown - sole
    for a, (top, low) in rows.items():
        v = new["views"][a]
        v["middle_row"] = middle(cam, v)
        if a == "0":
            continue
        turn = math.radians(float(a))
        ahead, across = math.cos(turn), abs(math.sin(turn))
        out = (
            max(0.0, ahead) * at["toe"]
            + max(0.0, -ahead) * at["heel"]
            + across * at["side"]
        )
        up, down = (
            slope(cam, v, crown, ahead * at["crown"] * tall),
            slope(cam, v, sole, out * tall),
        )
        f = front["focal_pixels"] if top is None else (low - top) / (up - down)
        v["focal_pixels"], v["middle_row"] = f, low + f * down
        if "ground_row" in v:
            v["ground_row"] = v["middle_row"] - f * slope(cam, v, 0.0)
        if "pixels_per_metre_at_ground" in v:
            t = math.radians(v["tilt_down_degrees"])
            v["pixels_per_metre_at_ground"] = f / (
                cam["distance_m"] * math.cos(t) + cam["height_m"] * math.sin(t)
            )
    return new


def calibrate(cam, rows, cuts, height, heads=None):
    """Use the specified height and zero ground to anchor the original front. With heads the height is that of the bare head."""
    at = reach(cam, cuts, heads)
    if heads:
        rows = {
            a: (int(np.flatnonzero(heads[a].any(1))[0]) if a in heads else None, low)
            for a, (_, low) in rows.items()
        }
    # A bun or hat can be well behind the vertical axis. Use a longer
    # lens when the apparent crown span at that axis would exceed 2 cm.
    depth = abs(at["crown"]) * height
    cam["distance_m"] = max(cam["distance_m"], depth + 2 * depth * abs(height - cam["height_m"]) / 0.019)
    front = cam["views"]["0"]
    top, low = rows["0"]
    up = slope(cam, front, height, at["crown"] * height)
    down = slope(cam, front, 0, at["toe"] * height)
    front["focal_pixels"] = (low - top) / (up - down)
    front["middle_row"] = top + front["focal_pixels"] * up
    return even(cam, rows, at)
