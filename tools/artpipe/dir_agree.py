"""Do the views of a turntable agree? Every rule here holds for any solid thing, long, tall or lopsided.

Seen from the opposite side an outline is as wide as before and its centre is mirrored. A level camera sees the same height
and ground line from every side. A camera that looks down does not, so there these two say nothing."""
import re

WIDTH = 1.10    # opposite views may differ in width by this factor. Drawn and generated sets reach 1.05
CENTRE = .05    # and in their centre by this share of the height. Drawn and generated sets reach 0.025
LEVEL = .015    # all other views agree to this share of the height in both height and ground line: a level camera
HEIGHT, GROUND = .08, .06  # then one view may differ by no more than this
SAME = .005     # mean colour and alpha difference below which two views are one picture

_COMPASS = {"n": 0, "north": 0, "back": 0, "up": 0, "ne": 45, "northeast": 45, "back_right": 45, "e": 90, "east": 90,
            "right": 90, "se": 135, "southeast": 135, "front_right": 135, "s": 180, "south": 180, "front": 180,
            "down": 180, "sw": 225, "southwest": 225, "front_left": 225, "w": 270, "west": 270, "left": 270,
            "nw": 315, "northwest": 315, "back_left": 315}


def _angle(name):
    name = re.sub(r"[-\s]+", "_", name.strip().lower())
    if name in _COMPASS:
        return _COMPASS[name]
    number = re.fullmatch(r"(?:deg_?|yaw_?|angle_?)?(\d+(?:\.\d+)?)(?:_?deg)?", name)
    return float(number.group(1)) % 360 if number else None


def pairings(names):
    """Ways the directions may face each other: one for named or counted turns, all three for four unnamed rows."""
    n = len(names)
    if n < 4 or n % 2:
        return []
    angles = [_angle(name) for name in names]
    if None not in angles and len(set(angles)) == n:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(abs(angles[i] - angles[j]) - 180) < 1]
        return [pairs] if len(pairs) == n // 2 else []
    if n == 4:  # game sheets also run down, left, right, up
        return [[(0, 2), (1, 3)], [(0, 3), (1, 2)], [(0, 1), (2, 3)]]
    return [[(i, i + n // 2) for i in range(n // 2)]]


def _opposites(pairs, views, height):
    """Pairs that contradict each other: (pair, code, value, limit, words)."""
    sums = [views[a]["x"] + views[b]["x"] for a, b in pairs]
    found = []
    for k, (a, b) in enumerate(pairs):
        ratio = max(views[a]["width"], views[b]["width"]) / max(min(views[a]["width"], views[b]["width"]), 1)
        if ratio > WIDTH and abs(views[a]["width"] - views[b]["width"]) > 2:
            found.append(((a, b), "opposite_width", ratio, WIDTH, f"one is {ratio:.2f} times as wide as the other"))
        others = sorted(s for i, s in enumerate(sums) if i != k)
        off = abs(sums[k] - others[len(others) // 2]) / height
        # With two pairs each blames the other. The rest of the report shows which view it is.
        if off > CENTRE and off * height > 2:
            found.append(((a, b), "opposite_centre", off, CENTRE, f"their centres are off by {off * height:.0f} px together"))
    return found


def _odd_one(views, height):
    """The one view off in height or ground line where all others show a level camera."""
    out = []
    for i, view in enumerate(views):
        rest = [v for k, v in enumerate(views) if k != i]
        middle = {}
        for key in ("height", "bottom"):
            seen = sorted(v[key] for v in rest)
            if seen[-1] - seen[0] > max(LEVEL * height, 1):
                break
            middle[key] = seen[len(seen) // 2]
        else:
            for key, limit in (("height", HEIGHT), ("bottom", GROUND)):
                off = abs(view[key] - middle[key]) / height
                if off > limit:
                    out.append((i, key, off, limit))
    return out


def _twins(pictures):
    """Views that are one picture, unless the thing itself looks alike after that turn."""
    import numpy as np

    n = len(pictures)
    stack = [np.asarray(p, np.float32) for p in pictures]
    if len({p.shape for p in stack}) > 1:
        return []

    def same(i, j):
        a, b = stack[i], stack[j]
        seen = (a[..., 3] > 0) | (b[..., 3] > 0)
        return bool(seen.any()) and float(np.abs(a - b)[seen].mean()) / 255 < SAME

    alike = {(i, j): same(i, j) for i in range(n) for j in range(i + 1, n)}
    out = []
    for (i, j), hit in alike.items():
        turned = [alike[tuple(sorted(((i + k) % n, (j + k) % n)))] for k in range(1, n)]
        if hit and sum(turned) < len(turned) / 2:
            out.append((i, j))
    return out


def problems(names, views, pictures):
    """Views as {x, width, height, bottom} in pixels, pictures as one RGBA array each.

    Returns [(code, indices, value, limit, message)]."""
    if len(names) < 3 or any(not v["height"] for v in views):
        return []
    height = sorted(v["height"] for v in views)[len(views) // 2]
    out = []
    tries = [(_opposites(pairs, views, height), pairs) for pairs in pairings(names)]
    if tries:
        found, pairs = min(tries, key=lambda t: len(t[0]))
        # One fault touches one pair, two swapped views two. More means that the rows are in another order.
        if len({p for p, *_ in found}) <= max(1, len(pairs) // 2) or len(pairs) == 2:
            out += [(code, pair, value, limit, f"{names[pair[0]]} and {names[pair[1]]} are opposite views, but {words}")
                    for pair, code, value, limit, words in found]
    words = {"height": ("height_alone", "taller or lower"), "bottom": ("ground_alone", "standing higher or lower")}
    for i, key, off, limit in _odd_one(views, height):
        code, how = words[key]
        out.append((code, (i,), off, limit, f"{names[i]} is {how} than all other views, by {off * 100:.0f}% of the height"))
    out += [("same_picture", pair, 0, SAME, f"{names[pair[0]]} and {names[pair[1]]} show the same picture") for pair in _twins(pictures)]
    return out
