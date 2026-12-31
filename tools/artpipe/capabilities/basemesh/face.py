"""The figure's own face on the common mesh.

Points found in the front drawing decide. Half views and the outlines of the bald head add depth. The model is drawn
and read by the same finder as the drawings, so what the finder always gets wrong cancels out."""
import numpy as np
from scipy import ndimage, sparse
from scipy.optimize import lsq_linear
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from capabilities.charbase import outline, raster
from capabilities.retexture.raster import fill

from .common import BROWS, LIDS, OVAL, POINTS, affine
from .view import draw, unit

SKIN, LIP = (205., 165., 140.), (176., 109., 92.)
JAW = 1.        # weight of the jaw line against the face points of the front
SIDES = .6      # weight of a half view against the front
OUTLINE = (.42, .3)  # weight of an outline without and with half views
EYEBALL = .12   # radius of an eyeball in units of the common base
RIDGE = .35     # how strongly a slider stays at rest
STIFF = 30.     # bending of the free move after the sliders
MOST = .045      # no point leaves the plausible face further than this share of the head's height
LEAD = {0: 4., 180: .4}  # the back shows the same outline as the front, and the front decides
ROUNDS, FREE = 6, 4
REACH = 6., 30., 30., 26., 22., 18., 16., 12., 8., 6.  # pixels an outline is looked for in each round
NARROW = .77     # corners of an eye that lie in shadow make the opening at most this narrow


class Eye:
    """A round ball of rings around the line of sight, the same mesh for every figure."""
    ROWS, AROUND = 19, 32

    def __init__(self):
        polar, way = np.linspace(0, np.pi, self.ROWS + 2)[1:-1], np.arange(self.AROUND) * 2 * np.pi / self.AROUND
        self.points = np.stack([np.outer(np.sin(polar), np.cos(way)), np.outer(np.sin(polar), np.sin(way)),
                                np.outer(np.cos(polar), np.ones(self.AROUND))], -1).reshape(-1, 3)
        k = np.arange(len(self.points)).reshape(self.ROWS, self.AROUND)
        ahead = np.roll(k, -1, 1)
        cap = np.array([(a, a + 1, -a - 2, -a - 1) for a in range(self.AROUND // 2 - 1)]) % self.AROUND
        self.quads = np.concatenate([np.stack([k[:-1], k[1:], ahead[1:], ahead[:-1]], -1).reshape(-1, 4),
                                     k[0][cap], k[-1][cap][:, ::-1]])
        self.tris = raster.triangles(self.quads)

    def colours(self, iris, colour, _=None):
        """Per triangle: pupil, iris or white. iris is the angle its rim has at the middle of the ball."""
        angle = np.arccos(np.clip(unit(self.points[self.tris].mean(1))[:, 2], -1, 1))[:, None]
        return np.where(angle < .42 * iris, (25, 20, 20), np.where(angle < iris, colour, (245, 243, 240)))


EYE = Eye()


def eyes(common, points):
    """Middle and radius of both eyes, carried by the skin around them. Both sides alike."""
    ids, _ = common.loose("eye_l")
    ball = common.base.rest[ids]
    middle = (ball.min(0) + ball.max(0)) / 2
    near = cKDTree(common.rest).query(middle, k=260)[1]
    m = affine(common.rest[near], points[near])
    size = np.cbrt(abs(np.linalg.det(m[:3])))
    # Smaller than the common base's own ball of .138, with its front at the same place: so the opening runs around to the side.
    centre, radius = middle @ m[:3] + m[3] + [0, 0, (.138 - EYEBALL) * size], EYEBALL * size
    return [(centre, radius), (centre * [-1, 1, 1], radius)]


def iris(found, camera, picture, eye):
    """Angle of the drawn iris on the ball, its colour in full light without pupil, lid and white, and the pupil's half width and height."""
    centre, radius = eye
    y, x = np.mgrid[:picture.shape[0], :picture.shape[1]] + .5
    sizes, colours, spots = [], [], []
    for k in (468, 473):
        size = np.linalg.norm(found[k + 1:k + 5] - found[k], axis=1).mean()
        off = np.hypot(x - found[k, 0], y - found[k, 1])
        sizes.append(size)
        spots.append((k, size, off))
        colours.append(picture[(off < .85 * size) & (off > .3 * size) & (np.abs(y - found[k, 1]) < .6 * size)])
    c = np.concatenate(colours).astype(float)
    if not len(c):
        colour = np.array((110., 75, 45))
    else:
        strong = np.ptp(c, axis=1) >= np.percentile(np.ptp(c, axis=1), 40)
        c = c[strong] if strong.any() else c
        c = c[c.max(1) >= np.percentile(c.max(1), 67)]  # lids shade the darker part, and a glint has no colour
        colour = np.median(c[np.ptp(c, axis=1) / c.max(1) >= np.median(np.ptp(c, axis=1) / c.max(1))], 0)

    def hue(v):
        v = np.log(np.maximum(v, 4.))
        return v - v.mean(-1, keepdims=True)
    # The finder gives every iris nearly the same size. Where the colour stands out, its width says more.
    skin = np.median(picture[tuple(np.round(found[[50, 280, 101, 330, 151]]).astype(int).T[::-1])], 0)
    if np.linalg.norm(hue(colour)) > .5 and np.linalg.norm(hue(colour) - hue(skin)) > .35:
        own_hue, seen, whole = hue(colour), hue(picture), []
        for i, (k, size, off) in enumerate(spots):
            # The shaded part of an iris has a stronger colour than its light part, but the same kind.
            along = seen @ own_hue / (own_hue @ own_hue)
            like = (along > .8) & (np.linalg.norm(seen - along[..., None] * own_hue, axis=2) < .5) & (picture.max(2) > .65 * colour.max()) & (off < 2.2 * size)
            label, _ = ndimage.label(ndimage.binary_dilation(like))
            own = like & np.isin(label, np.setdiff1d(np.unique(label[off < size]), [0]))
            if own.any():
                sizes[i] = np.clip(np.ptp(np.nonzero(own)[1]) / 2 + .5, size, 1.9 * size)
                whole.append(picture[own & (picture.max(2) > .8 * colour.max())])
        if whole and len(whole := np.concatenate(whole).astype(float)):
            colour = np.median(whole, 0)
    else:  # against the white beside it
        light = ndimage.gaussian_filter(picture.astype(float).mean(2), .3)
        for i, (k, size, _) in enumerate(spots):
            line = found[LIDS[:16] if k == 468 else LIDS[16:32], 0]
            at = np.arange(line.min() + .5, line.max() - .5, .25)
            rows = np.repeat(found[k, 1] + np.arange(-.2, .7, .2)[:, None] * size, len(at), 1)
            row = np.median(ndimage.map_coordinates(light, [rows - .5, np.broadcast_to(at, rows.shape) - .5], order=1), 0)
            inner = np.abs(at - found[k, 0]) < .6 * size
            if inner.any() and row.max() > 1.4 * np.median(row[inner]):
                dark = row < (row.max() + np.median(row[inner])) / 2
                label, _ = ndimage.label(dark)
                own = label == np.bincount(label[inner & dark], minlength=1).argmax() if (inner & dark).any() else dark & False
                if own.any():
                    sizes[i] = np.clip(np.ptp(at[own]) / 2, size, 1.4 * size)
    angle = np.arcsin(min(np.mean(sizes) * camera(centre)[1] / camera.focal / radius, .9))
    # A round pupil is drawn black. An upright narrow one in a bright iris is only a dip.
    dark = []
    for k, size, off in spots:
        at = found[k, :2] + size * np.stack(np.meshgrid(np.arange(-.45, .46, .1), np.arange(-.35, .06, .1)), -1).reshape(-1, 2) - .5
        dark.append(np.max([ndimage.map_coordinates(picture[..., i].astype(float), at.T[::-1], order=1) for i in range(3)], 0).min())
    slit = np.mean(dark) > .3 * max(colour) and max(colour) > 150
    return float(np.clip(angle, .3, .85)), tuple(int(v) for v in colour), (.15, .5) if slit else (.33, .33)


def opening(found, picture):
    """The face points with the corners of the eyes where the drawing still shows an eye. Deep in shadow there is none to see."""
    found, grey = found.copy(), ndimage.gaussian_filter(picture.astype(float).mean(2), .5)
    skin = np.median(ndimage.map_coordinates(grey, found[[50, 280, 101, 330, 151]].T[::-1] - .5, order=1))
    for line in (LIDS[:16], LIDS[16:32]):
        eye = found[line]
        x = np.arange(eye[:, 0].min(), eye[:, 0].max(), .25)
        top, low = (np.interp(x, *part[np.argsort(part[:, 0])].T) for part in (eye[:9], np.r_[eye[8:], eye[:1]]))
        rows = top + (low - top) * np.linspace(.15, .85, 7)[:, None]
        lit = np.flatnonzero(ndimage.map_coordinates(grey, [rows - .5, np.broadcast_to(x, rows.shape) - .5], order=1).max(0) > .55 * skin)
        if len(lit) < 4:
            continue
        wide = np.ptp(eye[:, 0])
        start, end = min(x[lit[0]] - .5, x[0] + .3 * wide), max(x[lit[-1]] + .5, x[-1] - .3 * wide)
        start, end = max(start, x[0]), min(end, x[-1])
        spare = max(0, NARROW * wide - (end - start)) / 2
        start, end = start - spare, end + spare
        found[line, 0] = start + (eye[:, 0] - x[0]) / wide * (end - start)
        # The lower lid lies where the colour of the iris ends.
        middle = (x > x[0] + .35 * wide) & (x < x[-1] - .35 * wide)
        down = np.arange(0, .4 * (low - top).max(), .25)
        at = [low[middle][:, None] + down - .5, np.repeat(x[middle][:, None], len(down), 1) - .5]
        tint = np.stack([ndimage.map_coordinates(picture[..., i].astype(float), at, order=1) for i in range(3)], -1)
        plain_ = np.median(picture[tuple(np.round(found[[50, 280, 101, 330, 151]]).astype(int).T[::-1])], 0).astype(float)
        off = np.log(np.maximum(tint, 4)) - np.log(plain_)
        like = (np.linalg.norm(off - off.mean(2, keepdims=True), axis=2) > .3) & (tint.max(2) > 90)
        drop = np.median(np.cumprod(like, 1).sum(1)) * .125  # half way: a dark ring belongs to the iris, its shadow does not
        # A bright iris begins to shine where the upper lid ends, and what lies above is shadow.
        below = np.arange(0, .8 * (low - top).max(), .25)
        rows = top[middle][:, None] + below
        light = ndimage.map_coordinates(grey, [rows - .5, np.repeat(x[middle][:, None], len(below), 1) - .5], order=1)
        if np.median(light.max(1)) > .8 * skin:
            best = light.argmax(1)
            dim = (light < .55 * light.max(1, keepdims=True)) & (np.arange(len(below)) < best[:, None])
            rise = np.median([np.flatnonzero(d)[-1] + 1 if d.any() else 0 for d in dim]) * .25
            t = (eye[:9, 0] - eye[0, 0]) / (eye[8, 0] - eye[0, 0])
            found[line[:9], 1] += rise * np.sin(np.pi * np.clip(t, 0, 1))
        t = (eye[9:, 0] - eye[8, 0]) / (eye[0, 0] - eye[8, 0])
        found[line[9:], 1] += drop * np.sin(np.pi * np.clip(t, 0, 1))
    return found


def outer_corners(found, picture):
    """The face points with the opening of the eyes that is shaped, and what colour the eye has in the shadow at its outer corner, None if it is light.

    From the front that corner may lie in the dark, but from the side the eye is seen through it. So the lids end where the finder has the corner."""
    drawn, dark = opening(found, picture), []
    skin = np.median(picture[tuple(np.round(found[[50, 280, 101, 330, 151]]).astype(int).T[::-1])], 0).astype(float)
    out = drawn.copy()
    for line, way in ((LIDS[:16], 1), (LIDS[16:32], -1)):
        x, own = found[line, 0], drawn[line, 0]
        ends = (x.min(), own.min(), own.max()) if way > 0 else (x.max(), own.max(), own.min())
        if abs(ends[0] - ends[1]) < .03 * np.ptp(x):
            continue
        out[line, 0] = ends[2] + (own - ends[2]) * (ends[0] - ends[2]) / (ends[1] - ends[2])
        at = np.linspace(ends[0], ends[1], 9)[2:] - .5
        row = drawn[line, 1].mean() - .5 + np.array([-.5, 0, .5])[:, None]
        dark.append(np.median([ndimage.map_coordinates(picture[..., i].astype(float), [np.repeat(row, len(at), 1), np.tile(at, (3, 1))], order=1).ravel() for i in range(3)], 1))
    dark = np.mean(dark, 0) if dark else skin
    return out, tuple(int(v) for v in dark) if dark.mean() < .8 * skin.mean() else None


def narrowed(common, points, found, picture, camera):
    """Lids whose corners end where the drawn eyes end. The finder sees a usual eye in any case, so this comes after the fit."""
    move, fall = ((outer_corners(found, picture)[0] - found) * camera.distance / camera.focal).T
    fall = max(0, (fall[145] + fall[374]) / 2)
    outer, inner = max(0, (move[33] - move[263]) / 2), max(0, (move[362] - move[133]) / 2)  # metres towards the middle of the eye
    spots, points = common.spots(points), points.copy()
    side = np.sign(common.rest[:, 0])
    for sign, (out, in_) in ((-1, (33, 133)), (1, (263, 362))):
        a, b = spots[out], spots[in_]
        wide = np.linalg.norm(b - a)
        at = np.clip((points - a) @ (b - a) / wide ** 2, 0, 1)
        far = np.linalg.norm(points - (a + at[:, None] * (b - a)), axis=1)
        share = np.exp(-(far / (.45 * wide)) ** 2) * (side == sign) * (common.head > .5)
        points[:, 0] += share * -sign * (outer * (1 - at) - inner * at)
        low = spots[145 if sign < 0 else 374]  # the lower lid, and what lies under it
        off = (points - low) / [.4 * wide, .3 * wide, .5 * wide]
        points[:, 1] -= fall * np.exp(-(off ** 2).sum(1)) * (side == sign) * (common.head > .5)
    return common.even(points)


def meshes(common, points, look, camera=None, coloured=False):
    """Skin and eyeballs for `draw`. With a camera only what may be seen of the head."""
    keep = np.ones(len(common.tris), bool)
    if camera is not None:
        corners = points[common.tris]
        facing = (np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) * (camera.place() - corners[:, 0])).sum(1)
        keep = (common.head[common.tris].max(1) > .02) & (facing > 0)
    colour = np.where(common.lips[keep, None], LIP, SKIN) if coloured else None
    return [(points, common.tris[keep], colour)] + [(centre + EYE.points * radius, EYE.tris, EYE.colours(*look))
                                                    for centre, radius in eyes(common, points)]


def head_box(common, points, camera, spare=.35):
    at = camera(points[common.head > .9])[0]
    middle, size = (at.min(0) + at.max(0)) / 2, np.ptp(at, axis=0).max() * (.5 + spare)
    return (*(middle - size), *(middle + size))


def rim(common, points, camera, goal, box, reach):
    """Skin points that make the outline inside a box, the way and how many pixels each has to go, and where it is."""
    own = draw([(points, common.tris, None)], camera, box, 900)[1] >= 0
    k = own.shape[1] / (box[2] - box[0])
    line, normal = outline.contour(own)
    line = line / k + box[:2]
    aim, way = goal
    turned = np.flatnonzero(np.abs(raster.normals(points @ camera.axes().T, common.tris)[:, 2]) < .5)
    off, who = cKDTree(camera(points)[0][turned]).query(line)
    far, pick = cKDTree(aim).query(line, k=8)
    cost = far + 6 * ((way[pick] * normal[:, None]).sum(2) < .6)
    best = np.arange(len(line)), cost.argmin(1)
    pick, cost = pick[best], cost[best]
    gap = ((aim[pick] - line) * way[pick]).sum(1)
    good = (cost < reach) & (off < 1.2)
    return turned[who[good]], way[pick][good], gap[good], line[good]


def bend(common, rows, loose, pixels, stiff=STIFF, stay=.04):
    """The smoothest move of the skin that follows rows of (points, shares, pixels per metre, pixels to go).

    loose says how free each point is, 0 to 1."""
    places, columns, values, right, n = [], [], [], [], 0
    for who, share, slope, gap in rows:
        for corner in range(who.shape[1]):
            for q in range(3):
                places.append(n + np.arange(len(gap)))
                columns.append(3 * who[:, corner] + q)
                values.append(slope[:, q] * share[:, corner])
        right.append(gap)
        n += len(gap)
    a = sparse.coo_matrix((np.concatenate(values), (np.concatenate(places), np.concatenate(columns))), (n, 3 * POINTS)).tocsr()
    lap = sparse.eye(POINTS) - common.mean
    calm = sparse.kron(lap @ lap, sparse.eye(3)) * pixels * stiff
    hold = sparse.kron(sparse.diags(pixels * (stay + 50 * (1 - loose))), sparse.eye(3))
    move = splu((a.T @ a + calm.T @ calm + hold.T @ hold).tocsc()).solve(a.T @ np.concatenate(right))
    return common.even(move.reshape(-1, 3))


def ridge(common, points, found, camera):
    """The bone above the eyes. A brow drawn close to the lid hangs low and stands forward, over the eye."""
    tall = np.ptp(common.rest[common.head > .95][:, 1])
    size = np.ptp(points[common.head > .95][:, 1]) / tall
    points = points.copy()
    for brow, lid in (((52, 65, 55, 53), (158, 159, 160)), ((282, 295, 285, 283), (385, 386, 387))):
        brow, lid = list(brow), list(lid)
        usual = (common.marks[brow, 1].mean() - common.marks[lid, 1].mean()) * size
        drawn = (found[lid, 1].mean() - found[brow, 1].mean()) * camera.distance / camera.focal
        less = np.clip(usual - drawn, 0, .008)
        line = common.marks[[46, 53, 52, 65, 55] if brow[0] == 52 else [276, 283, 282, 295, 285]] + [0, .03, 0]
        line = np.concatenate([np.linspace(a, b, 8) for a, b in zip(line, line[1:])])
        far = cKDTree(line).query(common.rest)[0]
        share = np.exp(-(far / .11) ** 2) * np.where(np.char.startswith(common.regions, "lid"), .35, 1)
        points += share[:, None] * less * np.array([0, -.5, .9])
    return common.even(points)


def nostrils(found, picture):
    """Both nostrils of the front drawing, in its pixels: the darkest small spot on each side below the tip. None if they are not drawn."""
    zoom, reach = 4, 14
    x, y = np.round(found[2]).astype(int)
    grey = picture[y - reach:y + reach + 1, x - reach:x + reach + 1].astype(float).mean(2)
    if grey.shape != (2 * reach + 1,) * 2:
        return None
    grey = ndimage.zoom(grey, zoom, order=3, grid_mode=True, mode="nearest")
    dark = ndimage.gaussian_filter(grey, 3.5 * zoom) - ndimage.gaussian_filter(grey, .7 * zoom)
    down, across = (np.mgrid[:len(grey), :len(grey)] + .5) / zoom - reach
    down, across = down + y - found[2][1], across + x - (found[2][0] + found[1][0]) / 2
    wide, spots = np.linalg.norm(found[129] - found[358]), []  # the finder makes a narrow nose wide
    for side in (-1, 1):
        own = np.where((side * across > .14 * wide) & (side * across < .5 * wide) & (down > -.3 * wide) & (down < .06 * wide), dark, 0)
        if own.max() < 10:
            return None
        share = np.clip(own - .6 * own.max(), 0, None)
        share[np.hypot(across - across.flat[own.argmax()], down - down.flat[own.argmax()]) > .15 * wide] = 0
        spots.append([(share * v).sum() / share.sum() for v in (across, down)])
    (left, low), (right, high) = spots
    if abs(low - high) > .12 * wide:
        return None
    return right - left, found[2][1] + (low + high) / 2


def nose(common, points, found, picture, camera):
    """Width of the nose and height of its base as drawn. The finder knows ordinary noses only: it calls a small one wide, on the drawing as on the model."""
    drawn = nostrils(found, picture)
    if drawn is None:
        return points
    rest, marks = common.rest, common.marks
    hole = cKDTree(rest).query([[side * .09, marks[1, 1] - .02, 1.56] for side in (-1, 1)], k=6)[1].ravel()
    wing = common.spots(points)[[129, 358]]
    size = np.linalg.norm(wing[0] - wing[1]) / np.linalg.norm(marks[129] - marks[358])
    scale = camera.distance / camera.focal
    wide = np.clip(1.6 * drawn[0] * scale / np.linalg.norm(wing[0] - wing[1]), .75, 1.15)
    up = np.clip((camera(points[hole])[0][:, 1].mean() - drawn[1]) * scale, -.12 * size, .12 * size)

    def soft(value):
        value = np.clip(value, 0, 1)
        return value * value * (3 - 2 * value)
    side, high = np.abs(rest[:, 0]), rest[:, 1]
    front = soft((rest[:, 2] - 1.2) / .15) * (common.regions != "mouth_bag")
    lip, tip, bridge = marks[0, 1], marks[1, 1], marks[168, 1]
    across = front * soft((.48 - side) / .3) * soft((high - lip) / (.6 * (marks[2, 1] - lip))) * soft((bridge - high) / (.7 * (bridge - tip)))
    lift = front * soft((.45 - side) / .3) * soft((high - lip) / (.7 * (marks[2, 1] - lip))) * soft((tip + .5 * (bridge - tip) - high) / (.5 * (bridge - tip)))
    points = points.copy()
    points[:, 0] *= 1 + (wide - 1) * across
    points[:, 1] += up * lift
    return common.even(points)


def jaw_drawn(found, picture, centre, angles):
    """How far the edge of the jaw lies from the mouth in each direction, where skin turns into the shadow of the neck. nan: no edge."""
    oval = found[OVAL] - centre
    turn = np.degrees(np.arctan2(oval[:, 1], oval[:, 0]))
    order = np.argsort(turn)
    prior = np.interp(angles, turn[order], np.hypot(*oval.T)[order])
    grey = ndimage.gaussian_filter(picture.astype(float).mean(2), 1.)
    way = np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))], 1)
    far = np.arange(-7, 7.01, .25)
    at = centre + way[:, None] * (prior[:, None] + far)[..., None]
    light = ndimage.map_coordinates(grey, [at[..., 1] - .5, at[..., 0] - .5], order=1, mode="nearest")
    drop = light[:, :-6] - light[:, 6:]
    k = drop.argmax(1)
    return np.where(drop.max(1) > 20, prior + far[k + 3], np.nan)


def jaw_model(common, points, camera, centre, angles, start, zoom=4):
    """The same on the model: where the face turns away towards the neck, looked for from start on. Also the skin point there.

    A camera below the chin sees its underside, so a step in depth alone is not enough."""
    keep = common.tris[common.head[common.tris].max(1) > .02]
    box = head_box(common, points, camera, .3)
    size = int((box[2] - box[0]) * zoom), int((box[3] - box[1]) * zoom)
    at, depth = camera(points)
    face, bary, _, near = fill(((at - box[:2]) * zoom)[keep], size, depth[keep])
    way = np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))], 1)
    far = np.arange(start, 2.2 * start, 1 / zoom)
    x, y = np.moveaxis(((centre + way[:, None] * far[:, None] - box[:2]) * zoom).astype(int).clip(0, np.array(size) - 1), 2, 0)
    deep = np.nan_to_num(near[y, x], posinf=9.)
    wide = round(1.5 * zoom)
    jump = deep[:, wide:] - deep[:, :-wide] > 2 * 1.5 * camera.distance / camera.focal  # steeper than 63 degrees
    k = jump.argmax(1)
    row = np.arange(len(angles))
    seen = face[y[row, k], x[row, k]]
    good = jump.any(1) & (seen >= 0)
    corner = keep[seen]
    who = corner[row, bary[y[row, k], x[row, k]].argmax(1)]
    return who, np.where(good, far[k] + .5, np.nan)


class FaceFit:
    """points: skin of the posed body. found: angle -> 468 points of the drawing. masks: angle -> bald outline."""

    def __init__(self, common, points, cameras, found, masks, look, finder, picture=None):
        self.c, self.start, self.cameras, self.look, self.finder = common, points, cameras, look, finder
        self.found, self.masks, self.picture = found, masks, picture
        skull = common.head > .95
        names, moves = common.sliders
        self.names = names
        self.moves = moves @ affine(common.rest[skull], points[skull])[:3]
        # The head may also sit a little higher or further back, and be larger or wider as a whole.
        size = points - points[skull].mean(0)
        whole = np.stack([np.broadcast_to(v, points.shape) for v in np.eye(3)[1:]] + [size, size * [1, 0, 0]])
        self.moves = np.concatenate([self.moves, whole * common.head[:, None]])
        self.scalp = np.clip((common.rest[:, 1] - common.marks[BROWS, 1].max()) / .3, 0, 1)[:, None]  # no face point holds it
        self.zoom, self.sizes = dict.fromkeys(masks, 0.), {}
        self.value, self.free = np.zeros(len(self.moves)), np.zeros_like(points)
        self.low = np.r_[np.zeros(len(names)), -.05, -.05, -.1, -.12]
        self.high = np.r_[np.ones(len(names)), -self.low[-4:]]
        self.pixels = np.mean([c.focal / c.distance for c in cameras.values()])
        self.tall = np.ptp(points[skull][:, 1])
        self.history, self.reach = [], 6.

    def points(self):
        return self.start + np.tensordot(self.value, self.moves, 1) + self.free

    def read_model(self, points):
        """Where the finder sees the face points on the model, in pixels of the drawings."""
        boxes = {y: head_box(self.c, points, self.cameras[y]) for y in self.found}
        pictures = {y: draw(meshes(self.c, points, self.look, self.cameras[y], True), self.cameras[y], b, 1024)[0]
                    for y, b in boxes.items()}
        return {y: p * (boxes[y][2] - boxes[y][0]) / 1024 + boxes[y][:2] for y, p in self.finder(pictures).items()}

    def mark_rows(self, points):
        rows, errors = [], {}
        trust = self.c.trust
        spots = self.c.spots(points)
        for y, seen in self.read_model(points).items():
            camera = self.cameras[y]
            gap = self.found[y] - seen
            at, _, slope = camera(spots, True)
            camera.yaw += 1e-3
            spin = (camera(spots)[0] - at) / 1e-3
            camera.yaw -= 1e-3
            # A drawing may be turned a little, a half view may also stand a little off.
            stray = np.stack([spin.ravel(), np.tile([1., 0], len(gap)), np.tile([0, 1.], len(gap))], 1)
            hold = np.diag([150., 8, 8] if y == 0 else [40., .5, .5])
            w = np.repeat(trust, 2)
            step = np.linalg.lstsq(np.r_[stray * w[:, None], hold],
                                   np.r_[gap.ravel() * w, -hold @ np.r_[camera.yaw, camera.shift]], rcond=None)[0]
            camera.yaw += step[0]
            camera.shift = camera.shift + step[1:]
            gap = gap - (stray @ step).reshape(-1, 2)
            off = (gap ** 2).sum(1)
            errors[str(y)] = float(np.sqrt((trust * off).sum() / trust.sum()))
            calm = np.sqrt(trust / (1 + off / (2.5 * np.median(off) + .3))) * (1. if y == 0 else SIDES)
            rows.append((gap * calm[:, None], slope * calm[:, None, None]))
        return rows, errors

    def uses(self, y, points, line):
        """Which places of an outline belong to the head and not to neck or shoulders."""
        camera = self.cameras[y]
        crown, chin = camera(self.c.spots(points)[[10, 152]])[0][:, 1]
        if y % 180 == 0:
            return line[:, 1] < chin - .12 * (chin - crown)
        ahead = (line[:, 0] - camera(points[self.c.head > .95].mean(0)[None])[0][0, 0]) * (-1 if y < 180 else 1) > 0
        return (line[:, 1] < chin) & (ahead | (line[:, 1] < (crown + chin) / 2))

    def rim(self, y, points, reach):
        who, way, gap, line = rim(self.c, points, self.cameras[y], self.lines[y], head_box(self.c, points, self.cameras[y]), reach)
        good = self.uses(y, points, line)
        return who[good], way[good], gap[good], line[good]

    def sized(self, y):
        """How much larger a side drawing has to be for its head to be as high as in the front, from crown to tip of the nose.

        Its depth may not decide that: a skull that is too deep would ask for a larger drawing, and its crown would be flat."""
        if y not in self.sizes:
            self.sizes[y] = 0.
            if y in (90, 270) and 0 in self.found and 0 in self.masks:
                line, face = outline.contour(self.masks[y])[0], self.found[0]
                front = outline.contour(self.masks[0])[0][:, 1].min()
                top = line[:, 1].min()
                own = line[line[:, 1] < top + face[152, 1] - front]
                nose = own[(own[:, 0] * (-1 if y == 90 else 1)).argmax()]
                here, there = face[1, 1] - front, nose[1] - top
                if there > .4 * (face[152, 1] - front):  # an open forehead can lie as far ahead as the nose
                    # The tip is nearer to the camera in front and lies in another row there. The model says how much of the difference that is.
                    points = self.points()
                    head = [self.cameras[v](points[self.c.head > .5])[0] for v in (0, y)]
                    tip = head[1][(head[1][:, 0] * (-1 if y == 90 else 1)).argmax(), 1]
                    usual = (self.cameras[0](self.c.spots(points)[[1]])[0][0, 1] - head[0][:, 1].min()) / (tip - head[1][:, 1].min())
                    more, blur = here / there / usual - 1, 1.5 / there  # places in the drawings are only as sure as their pixels
                    self.sizes[y] = float(np.clip(np.sign(more) * max(0, abs(more) - blur), -.15, .15))
        return self.sizes[y]

    def outline_rows(self, points, first, marked):
        rows, errors = [], {}
        aim = turned = middle = None
        for y in self.masks:
            camera, far = self.cameras[y], first and y % 180  # a side picture is first found from far
            if y and y not in marked:  # a head drawn a little smaller or larger than in the front is brought to its size
                aim, turned = outline.contour(self.masks[y])
                middle = camera(points[self.c.head > .95].mean(0)[None])[0][0]
                self.lines[y] = middle + (aim - middle) * (1 + self.zoom[y]), turned
            wide = self.reach if y % 180 else 6.  # only the sides start far off: the front has its marks
            who, way, gap, line = self.rim(y, points, 30. if far else wide)
            tie = 60. if self.sized(y) == 0 else 6000.
            for reach in (12., wide, None) if far else (None,):
                if len(who) < 20 or y in marked:
                    break
                hold = 3. if reach is None else 1.
                size = (way * (line - middle)).sum(1)[:, None] if y else np.zeros((len(way), 1))
                step = np.linalg.lstsq(np.r_[np.c_[way, -size], np.diag([hold, hold, tie])],
                                       np.r_[gap, -hold * camera.shift if reach is None else [0, 0], tie * (self.sized(y) - self.zoom[y])], rcond=None)[0]
                camera.shift = camera.shift + step[:2]
                self.zoom[y] = float(np.clip(self.zoom[y] + step[2], -.15, .15))
                gap = gap - np.c_[way, -size] @ step
                if reach is not None:
                    self.lines[y] = middle + (aim - middle) * (1 + self.zoom[y]), turned
                    who, way, gap, line = self.rim(y, points, reach)
            if len(who) < 20:
                continue
            errors[f"{y} outline"] = float(np.sqrt((gap ** 2).mean()))
            weight = OUTLINE[len(self.found) > 2] * LEAD.get(y, 1.) * np.sqrt(len(self.c.share) / len(who) / (1 + (gap / (wide / 3)) ** 2))
            slope = np.einsum("pa,pab->pb", way, camera(points[who], True)[2])
            rows.append((who, slope * weight[:, None], gap * weight))
        return rows, errors

    def jaw_places(self, points):
        """Where the front drawing has the edge of the jaw, in its pixels."""
        angles, middle = np.arange(10., 171., 2.5), self.cameras[0](self.c.spots(points)[[13]])[0][0]
        turn = np.radians(angles)
        far = jaw_drawn(self.found[0], self.picture, middle, angles)
        clear = np.isfinite(far)
        if min(clear[angles < 80].sum(), clear[angles > 100].sum()) < 8 and clear.any():  # too softly drawn: the oval of the face, at the size of what is clear
            oval = self.found[0][OVAL] - middle
            about = np.degrees(np.arctan2(oval[:, 1], oval[:, 0]))
            about = np.interp(angles, np.sort(about), np.hypot(*oval.T)[about.argsort()])
            far = np.where(clear, far, about + np.median((far - about)[clear]))
        return middle + np.stack([np.cos(turn), np.sin(turn)], 1) * far[:, None]

    def jaw_rows(self, points):
        """The line of the jaw against the neck in the front drawing."""
        camera, angles = self.cameras[0], np.arange(16., 165., 2.5)
        middle = camera(self.c.spots(points)[[13]])[0][0]
        drawn = jaw_drawn(self.found[0], self.picture, middle, angles)
        who, own = jaw_model(self.c, points, camera, middle, angles, .7 * np.nanmedian(drawn) if np.isfinite(drawn).any() else 20.)
        gap = drawn - own
        good = np.abs(np.nan_to_num(gap, nan=99)) < 16
        if good.sum() < 8:
            return [], {}
        who, gap, turn = who[good], gap[good], np.radians(angles[good])
        way = np.stack([np.cos(turn), np.sin(turn)], 1)
        slope = np.einsum("pa,pab->pb", way, camera(points[who], True)[2])
        weight = JAW * np.sqrt(len(self.c.share) / len(who) / (1 + (gap / 4) ** 2))
        return [(who, slope * weight[:, None], gap * weight)], {"jaw": float(np.sqrt((gap ** 2).mean()))}

    def solve(self, say=lambda *_: None):
        self.lines = {y: outline.contour(m) for y, m in self.masks.items()}
        for k in range(ROUNDS + FREE):
            # A skull may start far from the drawn one. What lies beyond the reach is not seen at all.
            self.reach = REACH[k]
            points = self.points()
            marks, errors = self.mark_rows(points)
            rims, more = self.outline_rows(points, k == 0, {y for y in self.found})
            if self.picture is not None and 0 in self.found:
                line, jaw = self.jaw_rows(points)
                rims, more = rims + line, {**more, **jaw}
            self.history.append({key: round(v, 3) for key, v in {**errors, **more}.items()})
            say(k, self.history[-1])
            if k < ROUNDS:
                self.move_sliders(marks, rims, only_place=k < 2)
            else:
                self.move_freely(marks, rims)
        points = self.c.even(self.points())
        if 0 in self.found:
            points = ridge(self.c, points, self.found[0], self.cameras[0])
            if self.picture is not None:
                points = nose(self.c, points, self.found[0], self.picture, self.cameras[0])
                points = narrowed(self.c, points, self.found[0], self.picture, self.cameras[0])
        return points

    def move_sliders(self, marks, rims, only_place):
        left, right = [], []
        at_marks = np.einsum("nkci,kc->nki", self.moves[:, self.c.mark], self.c.share)
        for gap, slope in marks:
            left.append(np.einsum("kai,nki->kan", slope, at_marks).reshape(gap.size, -1))
            right.append(gap.ravel())
        for who, slope, gap in rims:
            left.append(np.einsum("pb,npb->pn", slope, self.moves[:, who]))
            right.append(gap)
        size = np.maximum(np.linalg.norm(self.moves[:-4], axis=2).max(1) * self.pixels, 1.)
        hold = np.r_[(100 if only_place else 1) * RIDGE * np.sqrt(len(self.c.share)) * size,
                     self.pixels * np.array([.01, .01, .12, .12])]
        step = lsq_linear(np.r_[np.concatenate(left), np.diag(hold)], np.r_[np.concatenate(right), -hold * self.value],
                          bounds=(self.low - self.value - 1e-9, self.high - self.value + 1e-9), tol=1e-4).x
        self.value = np.clip(self.value + step, self.low, self.high)

    def move_freely(self, marks, rims):
        """What no slider can give: a smooth move that stays near the plausible face."""
        rows = [(self.c.mark, self.c.share, slope[:, a], gap[:, a]) for gap, slope in marks for a in range(2)]
        rows += [(who[:, None], np.ones((len(who), 1)), slope, gap) for who, slope, gap in rims]
        free = self.free + bend(self.c, rows, self.c.head >= .6, self.pixels)
        far = np.maximum(np.linalg.norm(free, axis=1, keepdims=True), 1e-9)
        most = MOST * self.tall * (1 + 2 * self.scalp)
        self.free = free * most * np.tanh(far / most) / far
