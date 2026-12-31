"""Eyeballs, teeth and tongue inside the closed skin, the files of the model and what the step holds itself to."""

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from capabilities.charbase import dummy, kit, outline, raster

from .common import LAYOUT, LIDS, LIPS, LOOSE, POINTS, affine
from .face import EYE, eyes
from .gltf import Writer, png_bytes
from .view import draw, overlap, unit

PIECES = ("skin", *LOOSE)
LID_REACH = .2  # so far around the lids the skin goes along, in units of the common base
GLOW = .33     # share of its colour a bright iris gives as light
SHOWN = .055   # share of the width of the mouth the upper teeth end below its line
BUILD = .04     # shoulders, chest, waist and hips differ at most this much from the drawn base
LAP = .0002     # metres closed lips overlap, so that no look from below finds the teeth
GAP = .0006     # metres between ball and lid
CORNER = .7   # how much nearer to the ball than in the common base the outer corner of the lids lies
ALIKE = {0: .94}  # least overlap with the drawing; other angles .90
OFF = {"0": .012}  # largest error of the face points as a share of the head's height; outlines .03


def crossing(points, tris, piece, faces):
    """Pairs of triangles of two pieces that cut each other."""
    low, high = piece.min(0) - .002, piece.max(0) + .002
    near = tris[((points[tris].max(1) > low) & (points[tris].min(1) < high)).all(1)]
    if not len(near):
        return 0
    cuts = dummy.cuts(np.concatenate([points, piece]), np.concatenate([near, faces + len(points)]))
    return int(((cuts < len(near)).sum(1) == 1).sum())


def ease(common, points, rounds=60):
    """Take apart the few places where skin runs through skin: lips open by a hair, everything else is smoothed."""
    found = dummy.cuts(points, common.both)
    if not len(found):
        return points
    points = points.copy()
    mouth = np.isin(common.regions, ("lip_up", "lip_low"))
    up = np.tanh((common.rest[:, 1] - common.marks[[13, 14], 1].mean()) / .03)
    around = cKDTree(points[np.unique(common.both[found])]).query(points[common.both].mean(1))[0] < .02
    part = common.both[around]
    for k in range(rounds):
        found = dummy.cuts(points, part)
        if not len(found):
            break
        hit = np.unique(part[found])
        lips, rest = hit[mouth[hit]], hit[~mouth[hit]] if k <= rounds // 2 else hit
        if len(lips):
            near = np.exp(-(cKDTree(points[lips]).query(points)[0] / .004) ** 2) * (common.head > .5)
            points[:, 1] += .00012 * near * up
        if len(rest):
            share = np.zeros(POINTS)
            share[rest] = 1
            for _ in range(2):
                share = np.maximum(share, .6 * (common.near @ share > 0))
            for _ in range(3):
                points += (.5 * share)[:, None] * (common.mean @ points - points)
        points = common.even(points)
    return points


def lip_sides(common):
    """Points around the mouth: over 0 on the upper lip, under 0 on the lower, by the way over the skin."""
    side, fixed = np.zeros(POINTS), np.zeros(POINTS)
    for marks, value in (([13, 82, 81, 80, 312, 311, 310, 0, 37, 267], 1.), ([14, 87, 178, 88, 317, 402, 318, 17, 84, 314], -1.)):
        fixed[common.mark[marks]] = value
    for _ in range(150):
        side = np.where(fixed != 0, fixed, common.mean @ side)
    return side


SEAM = np.array([(13, 14), (82, 87), (81, 178), (80, 88), (312, 317), (311, 402), (310, 318), (78, 78), (308, 308)])  # over and under


def carried(common, points, own, rest, new, reach):
    """The points of own as they lie in the common base, taken along by one smooth move of space. So lips and lids keep their order.

    The move follows the skin around them and the places rest -> new."""
    far = cKDTree(common.rest[own]).query(common.rest)[0]
    around = np.flatnonzero((far > .4 * reach) & (far < 1.3 * reach) & (common.head > .5) & (common.regions == "skin"))
    around = around[::max(1, len(around) // 260)]
    ids = np.flatnonzero((far < reach) & (common.head > .5))
    move = RBFInterpolator(np.r_[common.rest[around], rest], np.r_[points[around], new], kernel="thin_plate_spline", smoothing=1e-3)
    share = np.clip(far[ids] / reach, 0, 1)[:, None]
    share = 1 - share ** 2 * (3 - 2 * share)
    points = points.copy()
    points[ids] = points[ids] * (1 - share) + move(common.rest[ids]) * share
    return points


def shut(common, points):
    """Lips closed as in the common base, in the drawn outline. The line of the mouth runs half way between the fitted lips."""
    spots = common.spots(points)
    pairs = SEAM
    own = np.isin(common.regions, ("lip_up", "lip_low", "mouth_bag"))
    return common.even(carried(common, points, own, np.r_[common.marks[LIPS], common.marks[pairs].mean(1)],
                               np.r_[spots[LIPS], spots[pairs].mean(1)], .3))


def curved(line):
    """The opening of an eye, 16 points around it, as two smooth curves between its corners."""
    line, out = np.asarray(line, float), np.array(line, float)
    for part in (np.arange(9), np.r_[np.arange(8, 16), 0]):
        own = line[part]
        chord = own[-1] - own[0]
        t = np.clip((own - own[0]) @ chord / (chord @ chord), 0, 1)
        base = np.sin(np.pi * t[:, None] * [1, 2])
        rise = own - own[0] - t[:, None] * chord
        out[part[1:-1]] = (own[0] + t[:, None] * chord + base @ np.linalg.lstsq(base, rise, rcond=None)[0])[1:-1]
    return out


def around_eyes(common, points, balls, more=0.):
    """Lids that lie on their ball as in the common base, with the fitted opening. more: how much further each point of it goes up."""
    spots = common.spots(points)
    spots[LIDS[:32], 1] += more
    for line in (LIDS[:16], LIDS[16:32]):
        spots[line] = curved(spots[line])
    points = points.copy()
    for name, (centre, radius), line in zip("lr", balls, (LIDS[16:32], LIDS[:16])):
        ball = common.base.rest[common.loose("eye_" + name)[0]]
        middle, size = (ball.max(0) + ball.min(0)) / 2, np.ptp(ball[:, 0]) / 2
        # In two angles and the distance from the ball a lid can slide on its ball and never comes nearer to it than in the common base.
        rest = round_ball(common.rest, middle, size)
        far = cKDTree(common.rest[common.regions == "lid_" + name]).query(common.rest)[0]
        around = np.flatnonzero((far > .4 * LID_REACH) & (far < 1.3 * LID_REACH) & (common.head > .5) & (common.regions == "skin"))
        around = around[::max(1, len(around) // 200)]
        away = round_ball(common.marks[line], middle, size)
        goal, reach = spots[line], away[:, 2] * radius
        flat = np.linalg.norm(goal[:, :2] - centre[:2], axis=1)
        goal[:, 2] = centre[2] + np.sqrt(np.maximum(reach ** 2 - flat ** 2, (.12 * radius) ** 2))
        goal = round_ball(goal, centre, radius)
        goal[:, 2] = away[:, 2]
        own = round_ball(points[around], centre, radius)
        move = RBFInterpolator(np.r_[rest[around], away][:, :2], np.r_[own - rest[around], goal - away], kernel="thin_plate_spline", smoothing=1e-4)
        ids = np.flatnonzero((far < LID_REACH) & (common.head > .5) & (rest[:, 2] < 3))
        new = rest[ids] + move(rest[ids, :2])
        new[:, 2] = np.maximum(new[:, 2], np.minimum(rest[ids, 2], 1.3))
        turn, up, out = new.T
        # The outer corner lies on the ball, so that the eye is seen from the side. In the common base it stands before it.
        corner = np.abs(goal[:, 0]).max() * (1 if name == "l" else -1)
        side = np.clip(turn / corner, 0, 1)
        out = 1 + (out - 1) * (1 - CORNER * side ** 2 * (3 - 2 * side) * np.exp(-(up / .8) ** 2))
        out = out * radius
        place = centre + np.stack([out * np.cos(up) * np.sin(turn), out * np.sin(up), out * np.cos(up) * np.cos(turn)], 1)
        share = np.clip(far[ids] / LID_REACH, 0, 1)[:, None]
        share = 1 - share ** 2 * (3 - 2 * share)
        points[ids] = points[ids] * (1 - share) + place * share
    return common.even(points)


def round_ball(points, centre, radius):
    """Points as angle to the side, angle up and distance from the middle of a ball in its radii."""
    off = points - centre
    return np.stack([np.arctan2(off[:, 0], off[:, 2]), np.arctan2(off[:, 1], np.hypot(off[:, 0], off[:, 2])), np.linalg.norm(off, axis=1) / radius], 1)


def slit(common, points, x, size):
    """How far the lips stand apart at places x along the mouth, and the height between them.

    Measured where both lie at the same depth. Lips that only overlap at different depths let a look from below through."""
    lips = common.tris[np.isin(common.regions, ("lip_up", "lip_low", "mouth_bag"))[common.tris].all(1)]
    grid = np.array([(a, b, 8 - a - b) for a in range(9) for b in range(9 - a)]) / 8
    dense = (points[lips][:, None] * grid[None, :, :, None]).sum(2).reshape(-1, 3)
    upper = (lip_sides(common)[lips][:, None] * grid[None]).sum(2).ravel() > 0
    spots = common.spots(points)
    back = np.interp(np.abs(dense[:, 0]), [0, spots[291, 0]], spots[[14, 61], 2]) - dense[:, 2]
    deep, near = np.floor(back / (.01 * size)).astype(int), .6 * (x[1] - x[0])
    gap, middle = np.full(len(x), np.nan), np.full(len(x), np.nan)
    for k, v in enumerate(x):
        own = (np.abs(dense[:, 0] - v) < near) & (deep >= -6) & (deep < 7)
        over, under = np.full(13, np.inf), np.full(13, -np.inf)
        np.minimum.at(over, deep[own & upper] + 6, dense[own & upper, 1])
        np.maximum.at(under, deep[own & ~upper] + 6, dense[own & ~upper, 1])
        best = (over - under).argmin()
        if np.isfinite(over[best] - under[best]):
            gap[k], middle[k] = over[best] - under[best] + LAP, (over[best] + under[best]) / 2
    fine = np.isfinite(gap) & (np.nan_to_num(gap, nan=9.) < .08 * size)  # more is the hollow behind them
    if fine.sum() < 5:
        return np.zeros(len(x)), np.full(len(x), spots[[13, 14], 1].mean())
    return np.where(fine, gap, 0), np.interp(x, x[fine], middle[fine])


def meet(common, points, rounds=30):
    """Lips that touch at rest: together column by column, and only as far as no skin runs through skin."""
    size = np.ptp(points[common.head > .95][:, 1]) / np.ptp(common.rest[common.head > .95][:, 1])
    side, wide = np.clip(lip_sides(common) / .2, -1, 1), np.abs(common.spots(points)[[61, 291], 0]).mean()
    x, near = np.linspace(-1.06, 1.06, 43) * wide, common.both[(common.head[common.both] > .5).all(1)]
    off = np.abs(points[near].mean(1) - common.spots(points)[13])
    near = near[(off < [1.35 * wide, .17 * size, .32 * size]).all(1)]
    pace = np.ones(len(x))
    for _ in range(rounds):
        gap, middle = slit(common, points, x, size)
        step = np.maximum(gap - .00002, 0) * pace
        if step.max() < .00002:
            break
        off = np.abs(points[:, 1] - np.interp(points[:, 0], x, middle)) / (.09 * size)
        out = np.clip(np.abs(points[:, 0]) - wide, 0, None) / (.05 * size)
        back = np.clip(np.interp(np.abs(points[:, 0]), [0, wide], common.spots(points)[[14, 61], 2]) - .08 * size - points[:, 2], 0, None) / (.08 * size)
        share = np.exp(-off ** 2 - out ** 2 - back ** 2) * (common.head > .5)
        trial = points.copy()
        trial[:, 1] -= .5 * side * share * np.interp(points[:, 0], x, step)
        trial = common.even(trial)
        found = dummy.cuts(trial, near)
        if len(found):
            at = np.abs(trial[near[np.unique(found)]].mean(1)[:, 0])
            pace[np.abs(np.abs(x)[:, None] - at).min(1) < .08 * wide] *= .5
        else:
            points = trial
    return sealed(common, points, x, size, near)


def sealed(common, points, x, size, near, again=False):
    """The last hair between the lips, and the corners, pressed together by a move of the space around the line of the mouth.

    Such a move keeps above what is above, so it brings no skin through skin."""
    spots = common.spots(points)
    wide = np.abs(spots[[61, 291], 0]).mean()
    line = spots[SEAM].mean(1)
    line = line[np.argsort(line[:, 0])]
    middle = np.interp(x, line[:, 0], line[:, 1])
    off = points[:, 1] - np.interp(points[:, 0], x, middle)
    back = np.interp(np.abs(points[:, 0]), [0, wide], spots[[14, 61], 2]) - points[:, 2]
    share = np.clip(1.5 - np.abs(back) / (.08 * size), 0, 1) * np.clip((1.25 * wide - np.abs(points[:, 0])) / (.2 * wide), 0, 1) * (common.head > .5)
    grow = np.clip(np.abs(off) / (.045 * size), 0, 1)
    grow = grow ** 2 * (3 - 2 * grow)
    for least in (.03, .1, .25, .5):
        trial = points.copy()
        trial[:, 1] -= off * share * (1 - least) * (1 - grow)
        trial = common.even(trial)
        if not len(dummy.cuts(trial, near)):
            return trial if again else sealed(common, trial, x, size, near, True)
    return points


def lids(common, points, balls):
    """Everything around a ball lies just outside it."""
    points = points.copy()
    for (centre, radius), side in zip(balls, "lr"):
        for _ in range(6):
            who = np.flatnonzero((common.regions == "lid_" + side) | (np.linalg.norm(points - centre, axis=1) < radius + GAP))
            off = points[who] - centre
            far = np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1e-9)
            points[who] = centre + off * np.maximum(far, radius + GAP) / far
            faces = common.tris[np.isin(common.tris, who).any(1)]
            middle = points[faces].mean(1) - centre
            far = np.linalg.norm(middle, axis=1, keepdims=True)
            low = far[:, 0] < radius + GAP / 2
            push = middle[low] / far[low] * (radius + .6 * GAP - far[low]) / 2
            np.add.at(points, faces[low].ravel(), np.repeat(push, 3, 0))
    return points


def drawn_eyes(balls, camera, irises):
    """The balls where they look straight ahead out of the drawn irises. Both sides alike, and never far from their lids."""
    out, moves = [], []
    for (centre, radius), at in zip(balls, irises):  # left, right
        front = centre + [0, 0, radius]
        seen, _, slope = camera(front[None], True)
        step = np.linalg.lstsq(slope[0][:, :2], at - seen[0], rcond=None)[0]
        moves.append(step * [1 if centre[0] > 0 else -1, 1])
    step = np.mean(moves, 0)
    for centre, radius in balls:
        out.append((centre + np.r_[np.clip(step, -.22 * radius, .22 * radius) * [1 if centre[0] > 0 else -1, 1], 0], radius))
    return out


def too_low(common, points, balls, camera, drawn):
    """How far each point around the opening of the eyes has to go up until the opening that is seen has the drawn one's height."""
    up = np.zeros(32)
    for k, ((centre, radius), first) in enumerate(((balls[1], 0), (balls[0], 16))):
        line = drawn[LIDS[first:first + 16], :2]
        low, high = line.min(0) - 6, line.max(0) + 6
        box = (*low, *(low + (high - low).max()))
        face = draw([(points, common.tris, None), (centre + EYE.points * radius, EYE.tris, None)], camera, box, 300)[1]
        open_, scale = face >= len(common.tris), face.shape[1] / (box[2] - box[0])
        columns = np.clip(((line[:, 0] - low[0]) * scale).astype(int), 0, face.shape[1] - 1)
        for i in range(16):
            rows = np.flatnonzero(open_[:, columns[i]])
            if i % 8 and len(rows):  # not at the corners
                up[first + i] = (rows[0] if i < 8 else rows[-1] + 1) / scale + low[1] - line[i, 1]
    up = (up + np.r_[up[16:], up[:16]]) / 2  # both sides alike
    for part in (slice(0, 9), slice(8, 17)):  # one calm curve
        own = np.r_[up, up[0]][part] if part.stop == 17 else up[part]
        base = np.sin(np.pi * np.linspace(0, 1, 9)[:, None] * [1, 2])
        calm = base @ np.linalg.lstsq(base, own, rcond=None)[0]
        ids = np.arange(part.start, part.stop) % 16
        up[ids], up[ids + 16] = calm, calm
    return up * camera.distance / camera.focal


def assemble(common, points, camera=None, irises=None, drawn=None, form=None):
    """Points and quads of every piece, skin first, and the balls. irises: middle of the left and the right one in the front drawing.
    drawn: the face points there, for the height of the eyes' opening. form: what still shapes the closed mouth."""
    balls = [(centre, radius) for centre, radius in eyes(common, points)]
    if irises is not None:
        balls = drawn_eyes(balls, camera, irises)
    closed, more = shut(common, points), np.zeros(32)
    if form:
        closed = form(closed)
    for _ in range(4 if drawn is not None else 0):
        gap = too_low(common, lids(common, ease(common, around_eyes(common, closed, balls, more)), balls), balls, camera, drawn)
        more = np.clip(more + .8 * gap, -.5 * balls[0][1], .5 * balls[0][1])
    points = ease(common, around_eyes(common, closed, balls, more))
    for _ in range(6):  # what frees the skin from itself may push a lid into the ball, and the other way round
        points = lids(common, points, balls)
        if not len(dummy.cuts(points, common.both)):
            break
        points = ease(common, points)
        if not any(crossing(points, common.tris, centre + EYE.points * radius, EYE.tris) for centre, radius in balls):
            break
    points = meet(common, points)
    pieces = {"skin": (points, common.quads)}
    for name, (centre, radius) in zip(("eye_l", "eye_r"), balls):
        pieces[name] = (centre + EYE.points * radius, EYE.quads)
    pieces.update(mouth(common, points))
    return pieces, balls


def biting(points, up):
    """The biting edge of a row of teeth: its height by depth, as a straight line (height, slope), and its front end."""
    z = points[:, 2]
    ends = [points[z > np.quantile(z, .75)], points[z < np.quantile(z, .4)]]
    tip, back = (e[(e[:, 1] * (-1 if up else 1)).argmax(), 1:] for e in ends)
    slope = (tip[0] - back[0]) / (tip[1] - back[1])
    return lambda z: back[0] + slope * (z - back[1])


def mouth(common, points):
    """Teeth that almost meet and a tongue lying free between the lower row and the floor of the mouth.

    At rest nothing touches. Lower teeth and tongue turn with the jaw as they are."""
    bag = common.regions == "mouth_bag"
    place, size = affine(common.rest[bag], points[bag]), np.ptp(points[bag][:, 0])
    made, quads = {}, {}
    for name in PIECES[3:]:
        ids, faces = common.loose(name)
        made[name], quads[name] = common.base.rest[ids] @ place[:3] + place[3], faces[:, :, 0]
    up, low, tongue = (made[n] for n in ("teeth_up", "teeth_low", "tongue"))
    faces = {name: raster.triangles(q) for name, q in quads.items()}

    def meet():
        """Both rows come together until a hair is left. Their roots stay."""
        for spare in (.008, .016, .024, .04, .06):
            over, under = biting(up, True), biting(low, False)
            for row, own, way in ((up, over, -1), (low, under, 1)):
                gap = (over(row[:, 2]) - under(row[:, 2]) - spare * size) / 2
                root = np.clip((row[:, 1] - own(row[:, 2])) * -way, 0, None)
                row[:, 1] += way * gap * (1 - root / root.max())
            if not crossing(up, faces["teeth_up"], low, faces["teeth_low"]):
                break

    def free(near=True):
        """Narrower until both stand free inside the mouth. near: they meet again after it."""
        for _ in range(12):
            if not any(crossing(points, common.tris, made[name], faces[name]) for name in ("teeth_up", "teeth_low")):
                break
            for row in (up, low):
                middle = row.mean(0)
                row[:] = middle + (row - middle) * [.96, .98, .96]
            if near:
                meet()
    meet()
    free()
    # The front of the upper row shows a little below the lip.
    lip = points[common.regions == "lip_up"]
    drop = up[:, 1].min() - (lip[np.abs(lip[:, 0]) < .1 * size][:, 1].min() - .024 * size)
    for row, way in ((up, -1), (low, 1)):
        line, z = biting(row, way < 0), row[:, 2]
        root = np.clip((row[:, 1] - line(z)) * -way, 0, None)
        row[:, 1] -= max(drop, 0) * (.3 + .7 * (z - z.min()) / np.ptp(z)) * (1 - root / root.max())
    meet()
    free()
    # The upper row ends a little below the line of the mouth, so an open mouth shows it. The lower one stands behind and under it,
    # further apart the deeper they lie. Closed lips hide both.
    seam = common.spots(points)[SEAM].mean(1)
    seam = seam[np.argsort(seam[:, 0])]
    for row, way in ((up, 1), (low, -1)):
        deep = np.clip(np.interp(row[:, 0], seam[:, 0], seam[:, 2]) - row[:, 2], 0, .3 * size)
        end = np.interp(row[:, 0], seam[:, 0], seam[:, 1]) - (SHOWN if way > 0 else SHOWN + .03) * size + (way < 0) * -deep * np.tan(np.radians(12))
        line = biting(row, way > 0)
        root = np.clip((row[:, 1] - line(row[:, 2])) * way, 0, None)
        row[:, 1] += (end - line(row[:, 2])) * (1 - root / root.max())
    free(near=False)
    # The tongue is narrower than the row, ends behind it and is flat enough to lie on it.
    under = biting(low, False)
    front = low[:, 2].max() - .16 * np.ptp(low[:, 2])
    middle = tongue.mean(0)
    tongue[:, 0] *= .74
    tongue[:, 2] = tongue[:, 2].min() + (tongue[:, 2] - tongue[:, 2].min()) * (front - tongue[:, 2].min()) / np.ptp(tongue[:, 2])
    tongue[:, 1] = middle[1] + .5 * (tongue[:, 1] - middle[1])
    tongue[:, 1] -= (tongue[:, 1] - under(tongue[:, 2])).max() - .02 * size
    # Its back sinks towards the floor, so that an open mouth shows the throat.
    tongue[:, 1] -= .16 * size * np.clip(1.2 * (tongue[:, 2].max() - tongue[:, 2]) / np.ptp(tongue[:, 2]), 0, 1)
    for _ in range(30):  # smaller until it touches nothing, and off the floor of a shallow mouth
        floor = crossing(points, common.tris, tongue, faces["tongue"])
        if not floor and not crossing(up, faces["teeth_up"], tongue, faces["tongue"]) and not crossing(low, faces["teeth_low"], tongue, faces["tongue"]):
            break
        tongue[:] = tongue.mean(0) + [.97, .94, .97] * (tongue - tongue.mean(0)) + [0, .008 * size * (floor > 0), 0]
    return {name: (made[name], quads[name]) for name in made}


def jaw(common, points, pieces, degrees):
    """Points and triangles of upper teeth, lower teeth and tongue with the jaw turned about a hinge before the ears."""
    ear = points[common.regions == "ear_l"]
    hinge = np.array([0, ear[:, 1].mean(), ear[:, 2].max()])
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return [(p if name == "teeth_up" else (p - hinge) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) + hinge, raster.triangles(q))
            for name, (p, q) in pieces.items() if name in PIECES[3:]]


def eye_uv():
    off = np.arccos(np.clip(EYE.points[:, 2], -1, 1)) / np.pi / 2
    return .5 + unit(EYE.points[:, :2]) * [1, -1] * off[:, None]


def eye_picture(angle, colour, pupil=(.33, .33), dark=None, size=768):
    """Iris and pupil on a disc: its middle is the pupil, its rim the back of the ball. Also the light the iris gives itself.

    dark: the colour of the white in the shadow of the corners."""
    y, x = (np.mgrid[:size, :size] + .5 - size / 2) / (size / 2) * np.pi / angle  # in widths of the iris
    far, way = np.hypot(x, y), np.arctan2(y, x)
    soft = 2 * np.pi / angle / size * 2

    def within(value):
        return np.clip(.5 - value / soft, 0, 1)[..., None]
    streaks = sum(np.sin(n * way + a + 1.5 * np.sin(3 * far + a)) for n, a in ((17, .3), (29, 1.9), (43, 4.1), (61, 2.6))) / 4
    light = .8 + .3 * np.clip(y / .7, -1, 1) + .13 * streaks * np.clip(2 * far, 0, 1)  # lighter below, where the light falls through
    ring = np.clip((far - .74) / .2, 0, 1)
    light = light * (1 - .62 * ring ** 2 * (3 - 2 * ring)) * (1 - .3 * np.clip(1 - (far - .3) / .2, 0, 1))
    iris = np.array(colour, float) * light[..., None] ** np.array((.8, 1., 1.25))
    rise = .12 if pupil[1] > pupil[0] else 0  # an upright pupil stands high under the lid
    hole = within((np.hypot(x / pupil[0], (y + rise) / pupil[1]) - 1) * pupil[0])
    glint = within(np.hypot(x + .34, y + .36) - .13)
    inner = within(far - 1)
    white = np.array((240, 238, 234.))
    if dark is not None:
        much = np.clip((np.abs(x) - 1.05) / .45, 0, 1)[..., None]
        white = white * (1 - much) + np.array(dark, float) * much
    im = white * (1 - inner) + np.clip(iris, 0, 255) * inner
    im = im * (1 - hole * inner) + np.array((20, 15, 13.)) * hole * inner
    im = im * (1 - .9 * glint) + 250 * .9 * glint
    # Only a bright strong colour glows.
    own = GLOW * np.clip((max(colour) - 170) / 50, 0, 1) * np.clip((np.ptp(colour) / max(colour) - .25) / .15, 0, 1)
    return im.astype(np.uint8), (np.clip(iris, 0, 255) * inner * (1 - hole) * own).astype(np.uint8)


def write(common, pieces, balls, joints, look, folder, skin=None):
    base, g = common.base, Writer()
    names, parents = base.joint_names, [int(p) for p in base.parents]
    plain = dict(color=(.55, .55, .55, 1)) if skin is None else dict(texture=g.image(png_bytes(Image.fromarray(skin))))
    material = {"skin": g.material("skin", **plain), "tongue": g.material("tongue", color=(.4, .12, .1, 1))}
    ball, glow = (g.image(png_bytes(Image.fromarray(p))) if p.any() else None for p in eye_picture(*look))
    material["eye_l"] = material["eye_r"] = g.material("eye", texture=ball, glow=glow)
    material["teeth_up"] = material["teeth_low"] = g.material("teeth", color=(.75, .73, .68, 1))
    g.joints(names, joints.astype(float), parents)
    kept, start = {k: [] for k in ("points", "faces", "weights", "base_ids", "piece", "region", "uv_faces")}, 0
    for k, (name, (points, quads)) in enumerate(pieces.items()):
        tris = raster.triangles(quads)
        if name.startswith("eye"):
            ids, corners = np.full(len(points), -1), None
        else:
            ids, corners = (np.arange(POINTS), base.faces["body"]) if name == "skin" else common.loose(name)
        weights = common.weights if name == "skin" else np.tile(np.eye(len(names))[names.index("head")], (len(points), 1))
        if corners is None:
            who = np.arange(len(points))
            uv, faces = eye_uv(), tris
        else:
            pairs, back = np.unique(corners.reshape(-1, 2), axis=0, return_inverse=True)
            who, faces = pairs[:, 0], raster.triangles(back.reshape(-1, 4))
            uv = base.uvs[pairs[:, 1]] * [1, -1] + [0, 1]
        order = np.argsort(-weights[who], 1)[:, :4]
        value = np.take_along_axis(weights[who], order, 1)
        g.mesh(dict(name=name, material=material[name], positions=points[who].astype(np.float32),
                    normals=unit(raster.normals(points, tris)[who]).astype(np.float32), uvs=uv.astype(np.float32),
                    indices=faces.astype(np.uint32), joints=np.where(value > 0, order, 0).astype(np.uint16),
                    weights=(value / value.sum(1, keepdims=True)).astype(np.float32)))
        for key, value in dict(points=points, faces=quads + start, weights=weights, base_ids=ids, piece=np.full(len(points), k),
                               region=common.regions if name == "skin" else np.full(len(points), name),
                               uv_faces=np.full_like(quads, -1) if corners is None else corners[:, :, 1]).items():
            kept[key].append(value)
        start += len(points)
    g.write(folder / "model.glb", extras=dict(layout=LAYOUT))
    kept = {k: np.concatenate(v) for k, v in kept.items()}
    np.savez_compressed(folder / "model.npz", **{k: v.astype(np.float32) if v.dtype == float else v for k, v in kept.items()},
                        pieces=np.array(PIECES), joints=np.array(names), parents=np.array(parents),
                        joint_places=joints.astype(np.float32), eye_centres=np.array([c for c, _ in balls], np.float32),
                        eye_radius=np.float32(balls[0][1]), iris_angle=np.float32(look[0]), iris_colour=np.array(look[1]),
                        uv=base.uvs.astype(np.float32))


def coloured(pieces, look, common=None, skin=None):
    """The pieces for a picture: in clay, or painted when the texture of the skin is given."""
    ball, glow = (p.astype(float) for p in eye_picture(*look))
    paint = dict.fromkeys(("eye_l", "eye_r"), (eye_uv()[EYE.tris] * len(ball), ball, glow))
    if skin is not None:
        uv = common.base.uvs[raster.triangles(common.base.faces["body"][:, :, 1])] * [1, -1] + [0, 1]
        paint.update(skin=(uv * len(skin), skin.astype(float)), teeth_up=(200, 195, 182), teeth_low=(200, 195, 182), tongue=(150, 70, 66))
    return [(points, raster.triangles(quads), paint.get(name)) for name, (points, quads) in pieces.items()]


def render(meshes, cameras, folder, size):
    """The model alone through the sheet's cameras, transparent."""
    for y, camera in cameras.items():
        im, face = draw(meshes, camera, (0, 0, *size), size[0], soft=True)
        seen = (face >= 0).reshape(size[1], 2, size[0], 2).mean((1, 3))
        Image.fromarray(np.dstack([im, (seen * 255).astype(np.uint8)])).save(folder / f"render_{y:03d}.png")


def build(common, points, joints, cameras, masks):
    """Shoulders, chest, waist and hips as (name, of the model, of the drawing) in pixels.

    Each is the trunk alone at the same height in both. The depth is the mean of both side drawings."""
    names = common.base.joint_names
    high = {n: joints[[names.index(f"{n}_{s}") for s in "lr"], 1].mean() for n in ("upperarm", "thigh")}
    tall = high["upperarm"] - high["thigh"]

    def widths(figure, camera, low, top):
        """The run of pixels around the middle of the trunk in each row."""
        rows = [int(camera(np.array([[0, y, points[common.head < .5, 2].mean()]]))[0][0, 1]) for y in (top, low)]
        out = []
        for row in range(rows[0], rows[1] + 1):
            on = np.flatnonzero(figure[row])
            runs = np.split(on, np.flatnonzero(np.diff(on) > 1) + 1)
            out.append(max(map(len, runs)))
        return np.array(out, float)
    own = {y: outline.silhouette(cameras[y](points)[0], common.quads, m.shape) for y, m in masks.items()}
    sides = [y for y in (90, 270) if y in masks]
    spots = (("shoulders", [0], high["upperarm"] - .02 * tall, high["upperarm"] + .02 * tall, np.mean),
             ("chest depth", sides, high["upperarm"] - .4 * tall, high["upperarm"] - .12 * tall, np.max),
             ("waist", [0], high["thigh"] + .2 * tall, high["upperarm"] - .35 * tall, np.min),
             ("waist depth", sides, high["thigh"] + .2 * tall, high["upperarm"] - .45 * tall, np.min),
             ("hips", [0], high["thigh"] - .1 * tall, high["thigh"] + .15 * tall, np.max))
    return [(name, *(float(np.mean([pick(widths(f[y], cameras[y], low, top)) for y in views])) for f in (own, masks)))
            for name, views, low, top, pick in spots if views]


def check(common, pieces, cameras, masks, errors, step=0., joints=None):
    """Everything the step holds itself to: what, value, limit, good."""
    points, _ = pieces["skin"]
    rows = []

    def add(what, value, limit, good):
        rows.append(dict(what=what, value=value, limit=limit, good=bool(good)))
    for what, count in (("open edges of the skin", int(kit.faults(common.quads))),
                        ("places where the skin cuts itself", len(dummy.cuts(points, common.both))),
                        *((f"{n} through the skin", crossing(points, common.tris, p, raster.triangles(q)))
                          for n, (p, q) in pieces.items() if n != "skin")):
        add(what, count, 0, count == 0)
    open_mouth = jaw(common, points, pieces, 25)
    for angle, (up, low, tongue) in ((0, jaw(common, points, pieces, 0)), (25, open_mouth)):
        count = crossing(*up, *low) + crossing(*up, *tongue) + crossing(*low, *tongue)
        add(f"teeth and tongue that cut each other with the jaw at {angle} degrees", count, 0, count == 0)
    up, low = open_mouth[0][0], open_mouth[1][0]
    apart = cKDTree(up).query(low[low[:, 2] > np.median(low[:, 2])])[0].min() / np.ptp(low[:, 0])
    add("front teeth apart with the jaw at 25 degrees, share of the row's width", round(float(apart), 3), .2, apart >= .2)
    for y, mask in masks.items():
        own = outline.silhouette(cameras[y](points)[0], common.quads, mask.shape)
        alike, least = overlap(own, mask), ALIKE.get(y, .9)
        add(f"outline at {y}", round(alike, 4), least, alike >= least)
    for name, own, drawn in build(common, points, joints, cameras, masks) if joints is not None else ():
        add(f"{name} against the drawn base", round(own / drawn - 1, 3), BUILD, abs(own / drawn - 1) <= BUILD)
    tall = np.ptp(cameras[0](points[common.head > .95])[0][:, 1])
    for what, off in errors.items():
        most = OFF.get(what, .03)
        add(f"face at {what}, share of the head's height", round(off / tall, 4), most, off / tall <= most)
    if "0" not in errors:
        add("face found in the front drawing", 0, 1, False)
    add("skin tone of the other drawings against the front, of 255", round(step, 1), 25, step <= 25)
    ground = float(points[:, 1].min())
    add("lowest point in metres", round(ground, 4), .02, abs(ground) < .02)
    return rows
