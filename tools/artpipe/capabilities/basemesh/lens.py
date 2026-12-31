"""One lens for the whole sheet. Every garment is placed through it, so the views have to agree about every height."""
import copy

import numpy as np
from scipy.optimize import least_squares

from .view import Camera

MAIN = (0, 90, 180, 270)
APART, UNDER, ALIKE = 6., 0., 20.   # pixels: how far the middle rows may differ, how far the crown lies at least below the drawn
# hair or hat, and how far that room may differ from the one in front. How high a hat is, nobody knows
NOSE = [168, 6, 197, 195, 5, 4, 1]   # from between the eyes down to the tip
FRONT = 2.                     # the front counts this often


def ends(mask):
    """First and last row of a cut-out, without single specks."""
    rows = np.flatnonzero(mask.sum(1) > 2)
    return (float(rows[0]), float(rows[-1] + 1)) if len(rows) else None


def pairs(front, other, most=30.):
    """Rows of the same garment edge in the front and in another view: [(front row, other row)]. A garment is known by where it begins and ends."""
    out = []
    if not front or not other:
        return out
    apart = np.array([[max(abs(a - b) for a, b in zip(one, two)) for two in other] for one in front])
    for i, row in enumerate(apart):
        j = row.argmin()
        if row[j] < most and apart[:, j].argmin() == i:
            out += list(zip(front[i], other[j]))
    return out


def nose(mask, points, camera, marks):
    """Where the tip of the nose lies in a side view, drawn less model, in pixels (across, down). A sheet may draw a side head a little higher."""
    way = -1 if np.sin(camera.turn) > 0 else 1
    tip = camera(marks[-1:])[0][0]
    rows = np.arange(int(camera(marks)[0][:, 1].min()) - 15, int(tip[1]) + 8)
    edge = np.array([(c[0] if way < 0 else c[-1] + 1) if len(c := np.flatnonzero(mask[r])) else np.nan for r in rows])
    if not np.isfinite(edge).any():
        return None
    k = np.nanargmax(edge * way)
    return [round(float(edge[k] - tip[0]), 1), round(float(rows[k] - tip[1]), 1)]


def solved(sheet, points, marks, dressed, clothes):
    """The sheet with one focal length and one middle row for all its views, and what is measured.

    The turn stays as given. The axes of the two side views only move together, by what the drawn noses say: so both see the
    body in one place, and the depth measured from both stays as it is.
    points: the finished skin. marks: its places NOSE. dressed: angle -> cut-out of the figure
    as drawn on the sheet. clothes: angle -> cut-outs of single garments, in any order. The front made the body, so it decides."""
    front, tops = Camera(sheet, 0), {y: ends(m) for y, m in dressed.items()}
    crown = points[points[:, 1].argmax()]
    edges = {y: [e for e in map(ends, clothes.get(y, ())) if e] for y in dressed}
    rows = [(front.height_at(a), b, 1.) for y in dressed if y for a, b in pairs(edges[0], edges[y])]
    rows += [(front.height_at(a), a, FRONT * max(1, len(dressed) - 1)) for a in np.linspace(*tops[0], 9)]
    height, seen, weight = np.array(rows).T
    axis = np.stack([0 * height, height, 0 * height], 1)
    sheet = copy.deepcopy(sheet)
    for view in sheet["views"].values():
        view["tilt_down_degrees"] = float(np.degrees(front.tilt))  # equal heights on equal rows need one tilt as well
    views = {y: Camera(sheet, y) for y in dressed}

    def through(camera, value):
        camera = copy.copy(camera)
        camera.focal, camera.middle = value[0] * 1000, value[1] * 1000
        return camera

    def beyond(value):
        """How far crown and soles stand out of the drawing."""
        out = []
        for y, camera in views.items():
            at = through(camera, value)(points)[0][:, 1]
            out += [min(at.min() - tops[y][0] - UNDER - 1, 0), max(at.max() - tops[y][1], 0)]  # high hair must not bend the lens
        return np.array(out)

    def miss(value):
        gap = (through(front, value)(axis)[0][:, 1] - seen) / 4
        calm = np.sign(gap) * np.sqrt(2 * (np.sqrt(1 + gap ** 2) - 1))  # one odd edge does not pull
        return np.r_[calm * np.sqrt(weight), 3 * beyond(value)]
    value = least_squares(miss, [front.focal / 1000, front.middle / 1000], x_scale=[.01, .01], diff_step=1e-5).x
    for view in sheet["views"].values():
        view["focal_pixels"], view["middle_row"] = float(value[0] * 1000), float(value[1] * 1000)
    tips = [nose(dressed[y], points, Camera(sheet, y), marks) if y in dressed else None for y in (90, 270)]
    if all(tips) and abs(tips[0][0] + tips[1][0]) < 60:
        for y in (90, 270):
            sheet["views"][str(y)]["axis_column"] += (tips[0][0] + tips[1][0]) / 2
    found = {}
    for y in dressed:
        camera = Camera(sheet, y)
        at = camera(points)[0][:, 1]
        edge = pairs(edges[0], edges[y]) if y else []
        rows = camera(np.array([[0, front.height_at(a), 0] for a, _ in edge]).reshape(-1, 3))[0][:, 1]
        found[str(y)] = dict(crown_row=round(float(camera(crown[None])[0][0, 1]), 1), hair_row=tops[y][0], lowest_row=round(float(at.max()), 1),
                             sole_row=tops[y][1], nose_off=nose(dressed[y], points, camera, marks) if y in (90, 270) else None,
                             edges=[[round(float(r), 1), b] for r, (_, b) in zip(rows, edge)])
    return sheet, found


def check(sheet, found):
    """Rows for check.json."""
    middle = [sheet["views"][str(y)]["middle_row"] for y in MAIN if str(y) in found]
    apart = max(middle) - min(middle)
    rows = [dict(what="middle rows of the sheet's views apart, pixels", value=round(apart, 1), limit=APART, good=apart <= APART)]
    room = {y: v["crown_row"] - v["hair_row"] for y, v in found.items()}
    for y, v in room.items():
        rows.append(dict(what=f"crown below the drawn hair or hat at {y}, pixels", value=round(v, 1), limit=UNDER, good=v >= UNDER))
        if y != "0":
            rows.append(dict(what=f"that room at {y} against the front, pixels", value=round(v - room["0"], 1), limit=ALIKE, good=abs(v - room["0"]) <= ALIKE))
    return rows
