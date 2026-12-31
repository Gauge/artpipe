"""Hollows, folds and edges inside a face, from the shading of a drawing. Points and outlines cannot tell them.

The light of the drawing is found from the model itself. Then the skin moves along the line of sight alone until its shading
is the drawn one, so what this view fitted before, outline and places, stays as it is."""
import copy

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from capabilities.charbase import raster
from capabilities.retexture.raster import fill

from .colour import face_points
from .common import BROWS, INNER, LIDS, LIPS, POINTS, inside
from .face import bend, head_box, rim
from .view import draw, unit

ROUNDS, MOST = 6, .05    # no point goes further than this share of the head's height
PULL = 6.                # how strongly the middle of the mouth follows the drawn profile
DEEP = .014              # metres the neck lies back behind the edge of the jaw
BEHIND = .014          # and so far, where the mesh has a row of points right behind the edge
FOLDS = .06             # how deep a fold as dark as e is, as a share of the head's height
CORNER, WIDE = .06, .04  # most the corner of the jaw and the width of the lower face may be off
STIFF, STAY = .1, .01   # bending and going at all, against shading


def light(n):
    """Second order lighting: what each part of it gives a surface turned to n (away from the viewer: -z)."""
    x, y, z = n.T
    return np.stack([np.ones_like(x), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1], 1)


def slope(n):
    """How each part changes with n."""
    x, y, z = n.T
    o, i = np.zeros_like(x), np.ones_like(x)
    return np.stack([np.stack(v, 1) for v in ((o, o, o), (i, o, o), (o, i, o), (o, o, i), (y, x, o), (z, o, x), (o, z, y),
                                              (2 * x, -2 * y, o), (o, o, 6 * z))], 1)


def tones(picture, box, camera, points, tris, blur):
    """Brightness of the drawing on every triangle that is seen, how many pixels show it, and which pixels."""
    k = picture.shape[1] / (box[2] - box[0])
    at, depth = camera(points)
    face, *_ = fill(((at - box[:2]) * k)[tris], picture.shape[1::-1], depth[tris])
    # Red tells the shape: blush and scars are hardly darker in it.
    grey = np.log(np.maximum(picture[..., 0].astype(float), 8))
    # Fine dark lines are drawn on the skin. A broad line stays.
    grey = np.maximum(grey, ndimage.grey_closing(grey, size=(max(1, round(blur * k)),) * 2) - .02)
    grey = ndimage.gaussian_filter(grey, .5 * blur * k)
    hit = face >= 0
    count = np.bincount(face[hit], minlength=len(tris)).astype(float)
    return np.bincount(face[hit], grey[hit], minlength=len(tris)) / np.maximum(count, 1), count


def shaped(common, points, camera, picture, box, use, loose, say=lambda *_: None):
    """points: the skin. use: how much each point's shading counts, 0 to 1. loose: how free it is to move."""
    tris = common.tris[(use[common.tris] > 0).all(1)]
    axes, tall = camera.axes(), np.ptp(points[common.head > .95][:, 1])
    way = unit(camera.place() - points)
    start, pixel = points, camera.distance / camera.focal
    lap = sparse.eye(POINTS) - common.mean
    weight = use[tris].mean(1)
    want, count = tones(picture, box, camera, points, common.tris, .012 * tall / pixel)
    rows = np.flatnonzero((use[common.tris] > 0).all(1))
    want, count = want[rows], count[rows]
    shift, lamp, off, own = np.zeros(POINTS), np.zeros(9), np.zeros(len(rows)), np.ones(len(rows))
    for turn in range(ROUNDS):
        points = start + shift[:, None] * way
        a, b, c = np.moveaxis(points[tris], 1, 0)
        cross = np.cross(b - a, c - a)
        size = np.maximum(np.linalg.norm(cross, axis=1), 1e-12)
        n = cross / size[:, None]
        facing = n @ axes[2]
        own = np.sqrt(count * weight * np.clip((facing - .2) / .3, 0, 1))
        parts, calm = light(n @ axes.T), np.ones(len(own))
        for _ in range(8):  # marks and other colours do not count as light
            w = own * calm
            lamp = np.linalg.solve((parts * w[:, None] ** 2).T @ parts + 1e-3 * (w ** 2).sum() * np.diag([0, *[1.] * 8]), (parts * w[:, None] ** 2).T @ want)
            off = want - parts @ lamp
            calm = 1 / np.sqrt(1 + (off / .12) ** 2)
        if turn == 0:
            say("shading", round(float(np.sqrt((own ** 2 * np.clip(off, -.3, .3) ** 2).sum() / (own ** 2).sum())), 4))
        turned = (slope(n @ axes.T).transpose(0, 2, 1) @ lamp) @ axes  # brightness by normal
        turned = (turned - (turned * n).sum(1)[:, None] * n) / size[:, None]
        da, db, dc = np.moveaxis(way[tris], 1, 0)
        columns = [(turned * v).sum(1) for v in (-np.cross(da, c - a) - np.cross(b - a, da), np.cross(db, c - a), np.cross(b - a, dc))]
        w = own * calm / np.sqrt(count[own > 0].mean())
        j = sparse.coo_matrix((np.concatenate([w * v for v in columns]), (np.tile(np.arange(len(tris)), 3), tris.T.ravel())), (len(tris), POINTS)).tocsr()
        scale = 1 / (.01 * tall)
        stiff, hold = STIFF * scale * lap @ lap, sparse.diags(scale * (STAY + 3 * (1 - loose)))
        step = splu((j.T @ j + stiff.T @ stiff + hold.T @ hold).tocsc()).solve(j.T @ (w * off) - (stiff.T @ stiff + hold.T @ hold) @ shift)
        shift = shift + step
        most = MOST * tall
        shift = most * np.tanh(shift / most)
        shift = (shift + shift[common.mirror]) / 2 if abs(np.sin(camera.turn)) < .5 else shift
    say("shading", round(float(np.sqrt((own ** 2 * np.clip(off, -.3, .3) ** 2).sum() / (own ** 2).sum())), 4), "moved", round(float(np.abs(shift).max() * 1000), 1), "mm")
    return start + shift[:, None] * way


def places(common):
    """How much the shading counts at each point of the face and at the side of the head, and how free they are."""
    rest, marks = common.rest, common.marks

    def near(ids, full, none):
        return np.clip((none - cKDTree(marks[ids]).query(rest)[0]) / (none - full), 0, 1)
    ear = cKDTree(rest[np.char.startswith(common.regions, "ear")]).query(rest)[0]
    lids, lips = near(LIDS, .1, .2), near([*LIPS, *INNER], .05, .16)
    skin = (common.regions == "skin") * (1 - lids) * (1 - lips) * np.clip(common.head * 1.5 - .2, 0, 1)
    brow = near(BROWS, .05, .14)
    middle = np.clip(np.abs(rest[:, 0]) / .15 - .3, 0, 1)  # the sides fitted the profile
    front = np.clip(1.5 * face_points(common), 0, 1) * skin * np.clip(ear / .25 - .6, 0, 1)
    top = np.clip((marks[10, 1] - rest[:, 1]) / .5, 0, 1)
    return front * (1 - brow) * top, front * middle * top


def soft(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def profile(common, points, cameras, lines):
    """Lips and chin in the middle of the face as far forward as the side drawings have them. lines: angle -> places of the drawn outline."""
    marks, spots = common.marks, common.spots(points)
    top, low = spots[2, 1], spots[152, 1]
    heights, size = np.linspace(low, top, 80), top - low
    middle = np.abs(common.rest[:, 0]) < .12
    outer = np.flatnonzero(middle & (common.regions != "mouth_bag") & (common.head > .5) & (points[:, 2] > spots[[234, 454], 2].mean()))
    drawn = []
    for y, line in lines.items():
        camera, way = cameras[y], -1 if np.sin(cameras[y].turn) > 0 else 1
        line = line[(line[:, 0] - camera(points[common.head > .95].mean(0)[None])[0][0, 0]) * way > 0]
        rows = camera(np.stack([0 * heights, heights, np.full(80, spots[0, 2])], 1))[0][:, 1]
        edge = np.array([(line[near, 0] * way).max() if (near := np.abs(line[:, 1] - r) < .8).any() else np.nan for r in rows]) * way
        drawn.append(((edge - camera.column - camera.shift[0]) * way) * camera.distance / camera.focal)
    drawn = np.array(drawn)
    seen = np.isfinite(drawn).sum(0)
    if (seen == 0).mean() > .2:
        return points
    drawn = np.where(seen > 0, np.nansum(drawn, 0) / np.maximum(seen, 1), np.nan)
    drawn = ndimage.gaussian_filter1d(np.interp(heights, heights[np.isfinite(drawn)], drawn[np.isfinite(drawn)]), 1.5)
    # Along the skin from the nose down to the chin, not by height: a lip may hang over what lies below it.
    order = common.rest[:, 1]
    row = outer[(np.abs(common.rest[outer, 0]) < .01) & (cKDTree(marks[[13, 14]]).query(common.rest[outer])[0] > .045)]
    row = row[np.argsort(order[row])]
    row = row[(order[row] > marks[152, 1] + .03) & (order[row] < marks[2, 1])]
    if len(row) < 6:
        return points
    # Chin and lip hold for the whole mouth, up to its corners, and run out before the cheek.
    wide = np.abs(marks[[61, 291], 0]).mean()
    loose = soft((1.9 * wide - np.abs(common.rest[:, 0])) / (.9 * wide)) * soft((order - marks[152, 1] + .35) / .35) * soft((marks[2, 1] + .02 - order) / .1)
    loose *= soft((common.rest[:, 2] - marks[[61, 291], 2].mean() + .9) / .4)
    scale, seam = size / (marks[2, 1] - marks[152, 1]), np.searchsorted(order[row], marks[[13, 14], 1].mean())
    chain = common.rest[row, 1:]
    pixels, one = 600., np.ones((len(row), 1))
    ends = soft((marks[2, 1] - order[row]) / .04)
    for turn in range(3):
        high = points[row, 1].copy()
        if turn == 0:  # a lip that stands out like a box has points one behind the other. They get room below each other
            for i in range(seam - 1, 0, -1):
                high[i - 1] = min(high[i - 1], high[i] - .5 * scale * np.linalg.norm(chain[i] - chain[i - 1]))
        ahead = np.clip(np.interp(high, heights, drawn) - points[row, 2], -.015, .015) * ends
        rows = [(row[:, None], one, np.tile(np.eye(3)[a] * pixels * PULL, (len(row), 1)), v * pixels * PULL) for a, v in ((1, (high - points[row, 1]) * ends), (2, ahead))]
        points = points + bend(common, rows, loose, pixels, stiff=2., stay=.02)
    return common.even(points)


def drawn_profile(common, points, camera, line):
    """The outline of a side drawing in front of the ears as heights and depths, from the top down."""
    way = -1 if np.sin(camera.turn) > 0 else 1
    skull = points[common.head > .95]
    line = line[(line[:, 0] - camera(skull.mean(0)[None])[0][0, 0]) * way > 0]
    at, _, slope = camera(np.array([[0, skull[:, 1].mean(), common.spots(points)[1, 2]]]), True)
    place = np.array([skull[:, 1].mean(), common.spots(points)[1, 2]]) + (line - at) @ np.linalg.inv(slope[0][:, 1:]).T
    return place[np.argsort(-place[:, 0])]


def nose_line(place, top, low):
    """A drawn nose from the side: heights and depths from root to base, and where root, tip and base are in it. None if there is no nose."""
    high = np.arange(top, low, -.0005)
    ahead = np.array([place[np.abs(place[:, 0] - y) < .0008, 1].max(initial=-9) for y in high])
    ok = ahead > -9
    if ok.mean() < .8:
        return None
    ahead = ndimage.gaussian_filter1d(np.interp(-high, -high[ok], ahead[ok]), 1.)
    tip = int(ahead.argmax())
    if tip < 20 or len(high) - tip < 12:
        return None
    drop = ahead[tip] - ahead[tip:]
    base = tip + int(np.argmax(drop > .85 * drop[:len(drop) * 2 // 3].max()))
    return np.c_[high, ahead], (int(ahead[:tip].argmin()), tip, base)


def along(place, corners, own, ends):
    """Where the points of a line lie on a drawn one, corner on corner and evenly between them."""
    out = own.copy()
    for a, b, i, j in zip(corners, corners[1:], ends, ends[1:]):
        path, mine = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))] for v in (place[a:b + 1], own[i:j + 1]))
        out[i:j + 1] = np.stack([np.interp(mine / mine[-1] * path[-1], path, place[a:b + 1, k]) for k in (0, 1)], 1)
    return out


def drawn_wings(common, points, camera, picture, box):
    """Width of the nose at its wings in the front drawing, in metres: the last dark line beside each nostril. None if it is not clear."""
    k = picture.shape[1] / (box[2] - box[0])
    at = (camera(common.spots(points)[[129, 358, 2, 1]])[0] - box[:2]) * k
    wide, middle = at[1, 0] - at[0, 0], at[:2, 0].mean()
    low, high = at[2, 1] - .05 * wide, at[2, 1] - .5 * wide
    grey = ndimage.gaussian_filter(np.log(np.maximum(picture.astype(float).mean(2), 8)), .012 * wide)
    dark = np.minimum(np.roll(grey, round(.07 * wide), 1), np.roll(grey, -round(.07 * wide), 1)) - grey
    rows, half = np.arange(round(high), round(low)), []
    if len(rows) < 8 or rows[0] < 0 or rows[-1] >= len(grey):
        return None
    for side in (-1, 1):
        far = np.arange(.3 * wide, .68 * wide)
        line = dark[rows][:, np.clip(np.round(middle + side * far).astype(int), 0, grey.shape[1] - 1)]
        line = ndimage.uniform_filter1d(line, max(3, round(.08 * wide)), axis=0)
        if np.quantile(line.max(1), .8) < .06:
            return None
        clear = line.max(1) > .5 * line.max()
        half.append(np.quantile(far[line.argmax(1)][clear], .8))
    return sum(half) / k * camera.distance / camera.focal


def nose_set(common, points, cameras, lines, head, say=lambda *_: None):
    """Root, bridge, tip and base of the nose as far forward and as high as the sides have them, the wings as wide as the front."""
    marks, spots, rest = common.marks, common.spots(points), common.rest
    size = np.ptp(points[common.head > .95][:, 1]) / .24
    skin = (common.regions == "skin") & (common.lining == 0) & (common.head > .5)
    row = np.flatnonzero(skin & (np.abs(rest[:, 0]) < .01) & (points[:, 2] > spots[[234, 454], 2].mean()))
    row = row[(rest[row, 1] > marks[0, 1] + .03) & (rest[row, 1] < marks[168, 1] + .02)]
    row = row[np.argsort(-rest[row, 1])]
    found = [nose_line(drawn_profile(common, points, cameras[y], line), spots[168, 1] + .012 * size, spots[0, 1]) for y, line in lines.items()]
    found, pixels = [f for f in found if f], 600.
    # Free on the nose alone.
    loose = skin * soft((.55 - np.abs(rest[:, 0])) / .2) * soft((rest[:, 2] - 1.05) / .2) * soft((marks[168, 1] + .3 - rest[:, 1]) / .3) * soft((rest[:, 1] - marks[0, 1] + .05) / .08)
    if found and len(row) > 8:
        own = points[row, 1:]
        tip = int(own[:, 1].argmax())
        back = own[tip, 1] - own[tip:, 1]
        ends = 0, tip, tip + int(np.argmax(back > .85 * back.max()))
        move = np.clip(np.mean([along(*f, own, ends) for f in found], 0) - own, -.012 * size, .012 * size) * soft(np.arange(len(row)) / 4)[:, None]
        one = np.ones((len(row), 1))
        points = common.even(points + bend(common, [(row[:, None], one, np.tile(np.eye(3)[k + 1] * pixels * 4, (len(row), 1)), move[:, k] * pixels * 4) for k in (0, 1)],
                                           loose, pixels, stiff=3., stay=.03))
        say("nose from the side", round(float(np.abs(move).max() * 1000), 1), "mm")
    drawn = drawn_wings(common, points, cameras[0], *head)
    if drawn:
        wing = skin & (np.abs(rest[:, 1] - marks[[129, 358], 1].mean()) < .12) & (loose > .3) & (np.abs(rest[:, 0]) < np.abs(marks[[129, 358], 0]).mean() + .02)
        now = 2 * np.quantile(np.abs(points[wing, 0]), .97)
        by = np.clip(drawn / now, .8, 1.15)
        say("wings of the nose", round(drawn * 1000, 1), "drawn", round(now * 1000, 1), "mm")
        near = soft((marks[1, 1] + .3 - rest[:, 1]) / .3)
        points = points.copy()
        points[:, 0] *= 1 + (by - 1) * loose * near
    return common.even(points)


def scalp(common, points):
    """How much each point belongs to the bald skull: nothing of face, ears and neck."""
    tall = np.ptp(points[common.head > .95][:, 1])
    brow, ear = common.spots(points)[BROWS].max(0)[1], np.char.startswith(common.regions, "ear")
    front = soft((points[:, 2] - points[ear][:, 2].mean()) / (.25 * tall))
    floor = front * (brow + .03 * tall) + (1 - front) * (points[ear].min(0)[1] + .1 * tall)
    near = ear.astype(float)
    for _ in range(2):
        near = np.maximum(near, common.mean @ near > 0)
    return soft((points[:, 1] - floor) / (.08 * tall)) * (common.regions == "skin") * (common.lining == 0) * (common.head > .8) * (near == 0)


def fair(common, points, rounds=3):
    """The skull without bumps. Its mesh is coarse, so a point one or two millimetres off shows as a corner of the outline.

    Each point goes onto the curved surface through its neighbours, which keeps the roundness that plain smoothing takes away."""
    own = scalp(common, points)
    ring = (common.near + common.near @ common.near).tocsr()
    for _ in range(rounds):
        normals, move = raster.normals(points, common.tris), np.zeros(len(points))
        for i in np.flatnonzero(own > 0):
            who = np.append(ring.indices[ring.indptr[i]:ring.indptr[i + 1]], i)
            who = np.unique(who)
            n = normals[i]
            u = unit(np.cross(n, [1., 0, 0] if abs(n[0]) < .9 else [0, 1., 0])[None])[0]
            off = points[who] - points[i]
            a, b, high = off @ u, off @ np.cross(n, u), off @ n
            size = np.sqrt((a * a + b * b).mean())
            a, b = a / size, b / size
            w = np.exp(-(a * a + b * b) / 2)[:, None]
            move[i] = np.linalg.lstsq(np.stack([np.ones(len(a)), a, b, a * a, a * b, b * b], 1) * w, high * w[:, 0], rcond=None)[0][0]
        points = common.even(points + (own * move)[:, None] * normals)
    return points


def jaw_line(common, points, camera, picture, box):
    """The edge of the jaw in a side drawing, from the chin to the ear: heights and depths in metres, and how clear it is. None if it is not drawn."""
    k = picture.shape[1] / (box[2] - box[0])
    spots, ear = common.spots(points), points[np.char.startswith(common.regions, "ear")]
    side = 1 if np.sin(camera.turn) > 0 else -1
    lobe = ear[ear[:, 1] < np.quantile(ear[:, 1], .1)].mean(0) * [0, 1, 1]
    mouth, chin = spots[[61, 291]].mean(0), spots[152]
    centre = .5 * (mouth + lobe) + [side * .06, 0, 0]
    way = -1 if side > 0 else 1  # to the front of the face in the picture
    at = (camera(centre[None])[0][0] - box[:2]) * k
    reach = np.linalg.norm((camera(chin[None])[0][0] - box[:2]) * k - at)
    turn = np.radians(np.arange(35, 171, 3.))  # from the front over straight down to the back
    far = np.arange(.35 * reach, 1.15 * reach, max(1, .01 * reach))
    grey = ndimage.gaussian_filter(np.log(np.maximum(picture.astype(float).mean(2), 8)), .008 * reach)
    x, y = at[0] + way * np.cos(turn)[:, None] * far, at[1] + np.sin(turn)[:, None] * far
    light = ndimage.map_coordinates(grey, [y, x], order=1, mode="nearest")
    wide = max(2, round(.045 * reach / (far[1] - far[0])))
    drop = np.full_like(light, -1.)
    drop[:, wide:-wide] = light[:, :-2 * wide] - light[:, 2 * wide:]
    # The clearest line without jumps.
    total, back = np.minimum(drop, .6), np.zeros(drop.shape, int)
    for i in range(1, len(total)):
        ahead = np.pad(total[i - 1], 6, constant_values=-99)
        steps = np.stack([ahead[6 - s:len(ahead) - 6 - s] - .012 * abs(s) for s in range(-6, 7)])
        back[i] = steps.argmax(0) - 6
        total[i] = total[i] + steps.max(0)
    j, path = int(total[-1].argmax()), []
    for i in range(len(total) - 1, -1, -1):
        path.append(j)
        j = int(np.clip(j - back[i][j], 0, len(far) - 1))
    path = np.array(path[::-1])
    clear = drop[np.arange(len(path)), path]
    if np.median(clear) < .12:
        return None
    own = far[ndimage.median_filter(path, 5)]
    x, y = (at[0] + way * np.cos(turn) * own) / k + box[0], (at[1] + np.sin(turn) * own) / k + box[1]
    return np.stack([centre[1] - (y - camera(centre[None])[0][0, 1]) * camera.distance / camera.focal,
                     centre[2] + (x - camera(centre[None])[0][0, 0]) * way * camera.distance / camera.focal], 1), np.clip(clear / .3, 0, 1)


def jaw_space(common, points, camera, line, drawn, mask):
    """The edge of the left jaw in space. line: heights and depths from the sides, drawn: its places in the front drawing, on both sides."""
    line = ndimage.gaussian_filter1d(line[line[:, 0].argmin():], 1.5, axis=0, mode="nearest")
    middle = camera(common.spots(points)[[13, 152]])[0][:, 0].mean()
    rows = camera(np.c_[0 * line[:, 0], line])[0][:, 1]
    wide, tops = [], []
    for side in (-1, 1):
        own = drawn[np.isfinite(drawn).all(1) & ((drawn[:, 0] - middle) * side > 0)]
        if len(own) < 8:
            return None
        own = own[np.argsort(own[:, 1])]
        place = np.abs(own[:, 0] - middle)
        top, end = own[0, 1], rows[-1]  # the edge ends where the ear begins, at the outline of the head
        edge = np.flatnonzero(mask[int(np.clip(end, 0, len(mask) - 1))])
        outer = abs((edge.max() + 1 if side > 0 else edge.min()) - middle)
        if end < top:
            own, place = np.r_[[[0, end]], own], np.r_[outer, place]
        wide.append(np.interp(rows, own[:, 1], place, right=0))
        tops.append(top)
    scale = camera(np.c_[0 * line[:, 0], line], True)[2][:, 0, 0]
    out = np.c_[np.mean(wide, 0) / scale, line]
    return out[out[:, 0] > .3 * out[:, 0].max()]


def straight(camera):
    """The same camera exactly in front. Both sides of a face are measured together, so a small turn of the fitted camera does not count."""
    camera = copy.copy(camera)
    camera.yaw = 0.
    return camera


def seen_at(camera, places, depth):
    """Where places would lie at another depth to be seen at the same spot of a front picture. The edge of the jaw lies far behind the chin,
    and a camera that stands lower than the head sees it at another row than the chin at the same height."""
    camera = straight(camera)
    zero, side, up = camera(np.array([[0, 0, depth], [1., 0, depth], [0, 1., depth]]))[0]
    seen = camera(places)[0]
    return np.c_[(seen[:, 0] - zero[0]) / (side[0] - zero[0]), (seen[:, 1] - zero[1]) / (up[1] - zero[1]), np.full(len(seen), depth)]


def jaw_width(common, points, space, camera):
    """Cheek and jaw as wide as the front has them at the edge from the sides. What was fitted from the side stays."""
    tall = np.ptp(points[common.head > .95][:, 1])
    ear = cKDTree(points[np.char.startswith(common.regions, "ear")]).query(points)[0]
    # Free from the cheekbone down to the edge. The neck beside it is not the jaw.
    far = cKDTree(space[:, 1:]).query(points[:, 1:])[0]
    loose = soft(common.head * 3) * soft(ear / (.05 * tall) - .2) * soft((common.spots(points)[[234, 454], 1].mean() - points[:, 1]) / (.12 * tall))
    loose *= soft(np.abs(common.rest[:, 0]) / (.5 * np.abs(common.marks[[61, 291], 0]).mean()) - .4)
    loose *= np.where(inside(cheek(space), points[:, 1:]), 1, soft(1.5 - far / (.1 * tall)))
    pixels, x = 600., np.array([[1., 0, 0]])
    for _ in range(3):
        look, rows = side_of(common, points), []
        for (who, share, hit), goal, most in ((look(space[:, 1:]), space[:, 0], False), (*widest(look, points, space, tall, camera), True)):
            gap = goal - (points[who, 0] * share).sum(1)
            use = hit & (gap < 0) & (np.arange(len(gap)) > 1) if most else hit
            part = .8 if most else 3
            for ids, way in ((who[use], 1), (common.mirror[who[use]], -1)):
                rows.append((ids, share[use], np.repeat(way * x * pixels * part, use.sum(), 0), gap[use] * pixels * part))
        points = common.even(points + bend(common, rows, loose, pixels, stiff=5., stay=.02) * [1, 0, 0])
    return points


def widest(look, points, space, tall, camera):
    """Where the face in front of the edge of the jaw is widest at each height, as the front sees it, and how wide it is drawn there."""
    # Each way back from the front runs along the line of sight, and everything is measured at the depth of the edge there.
    high = np.linspace(space[:, 1].min(), space[:, 1].max(), 24)[1:]
    order = np.argsort(space[:, 1])
    goal, deep = (np.interp(high, space[order, 1], space[order, k]) for k in (0, 2))
    edge = np.c_[goal, high, deep]
    way = straight(camera).place() - edge
    steps = np.linspace(0, .25 * tall, 40)[None, :, None] / way[:, None, 2:]
    line = edge[:, None] + steps * way[:, None]  # the drawn edge, carried to each depth
    who, share, hit = look(line[..., 1:].reshape(-1, 2))
    over = np.where(hit, (points[who, 0] * share).sum(1) - line[..., 0].ravel(), -1).reshape(-1, 40)
    best = np.arange(len(high)) * 40 + over.argmax(1)
    return (who[best], share[best], hit[best]), line[..., 0].ravel()[best]


def side_of(common, points, k=2000):
    """The left side of the skin as seen from the side: corners and shares of the outermost place at heights and depths."""
    keep = common.tris[((points[:, 0] > 0) & (common.regions == "skin") & (common.lining == 0) & (common.head > .05))[common.tris].all(1)]
    low = points[keep][:, :, 1:].min((0, 1))
    size = np.ceil(np.ptp(points[keep][:, :, 1:], axis=(0, 1)) * k).astype(int) + 1
    face, bary, *_ = fill(((points[:, 1:] - low) * k)[keep], tuple(size), 1 - points[:, 0][keep])

    def at(place):
        y, z = np.clip(np.round((place - low) * k).astype(int).T, 0, size[:, None] - 1)
        return keep[face[z, y]], bary[z, y], face[z, y] >= 0
    return at


def bag_inside(common, points):
    """The bag of the mouth stays inside the cheek."""
    points, bag = points.copy(), np.flatnonzero(common.lining)
    who, share, hit = side_of(common, points)(points[bag, 1:])
    room = np.where(hit, (points[who, 0] * share).sum(1), np.inf) - .035 * np.ptp(points[common.head > .95][:, 1])
    points[bag, 0] = np.sign(points[bag, 0]) * np.minimum(np.abs(points[bag, 0]), np.maximum(room, 0))
    return common.even(points)


def cheek(space):
    """The part of a side view above and in front of the edge of the jaw."""
    top, back, front = space[-1, 1] + .06, space[-1, 2], space[0, 2] + .2  # well before the tip of any nose
    return np.r_[space[:, 1:], [[top, back], [top, front], [space[0, 1], front]]]


def jaw_set(common, points, space, camera):
    """Lays a row of points onto the edge of the jaw and the next row behind it further in. The mesh is too coarse there for an edge between its points."""
    size = np.ptp(points[common.head > .95][:, 1]) / .24
    ear = cKDTree(points[np.char.startswith(common.regions, "ear")]).query(points)[0]
    own = (points[:, 0] > 0) & (common.regions == "skin") & (common.lining == 0) & (common.head > .05)
    fine = np.concatenate([np.linspace(a, b, 12)[:-1] for a, b in zip(space, space[1:])])
    tree, start = cKDTree(fine[:, 1:]), points
    area = cheek(space)
    pairs = np.unique(np.sort(np.concatenate([common.quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0)
    pairs = pairs[own[pairs].all(1)]
    # Free from the cheekbone down to the neck.
    loose = soft(common.head * 3) * soft(ear / (.012 * size) - .2) * soft((common.spots(points)[[234, 454], 1].mean() - points[:, 1]) / (.03 * size))
    loose *= soft(np.abs(common.rest[:, 0]) / (.5 * np.abs(common.marks[[61, 291], 0]).mean()) - .4)
    pixels, chain, reach, ids, next_ = 600., {}, .013 * size, np.empty(0, int), np.empty(0, int)
    for _ in range(3):
        side = inside(area, points[:, 1:])
        far, near = tree.query(points[:, 1:])
        for a, b in pairs[side[pairs[:, 0]] != side[pairs[:, 1]]]:
            who = a if far[a] < far[b] else b
            if a not in chain and b not in chain and far[who] < reach and near[who] > 0 and loose[who] > .2:  # not past its front end
                chain[who] = near[who]
        ids = np.array(list(chain))
        goal = fine[list(chain.values())]
        # The next row beyond the edge.
        next_ = np.setdiff1d(pairs[np.isin(pairs, ids).any(1)], ids)
        next_ = next_[~side[next_] & (near[next_] > 0) & (far[next_] < .03 * size) & (loose[next_] > .2)]
        edge = fine[near[next_], 0]
        low = np.minimum(points[next_, 0], edge - BEHIND * size * soft(far[next_] / (.016 * size)) * soft(edge / fine[:, 0].max() * 3 - 1.5))
        rows = []
        for at, move, part in ((ids, goal - start[ids], 6.), (next_, np.c_[low - start[next_, 0], np.zeros((len(next_), 2))], 3.)):
            for who, way in ((at, 1), (common.mirror[at], -1)):
                for k in range(3 if part == 6 else 1):
                    rows.append((who[:, None], np.ones((len(who), 1)), np.tile(np.eye(3)[k] * pixels * part, (len(who), 1)), move[:, k] * pixels * part * (way if k == 0 else 1)))
        points = common.even(start + bend(common, rows, loose, pixels, stiff=1., stay=.05))
    # The bend round the laid row swells the cheek beside it: back to the drawn width, with both rows held.
    held, tall = np.r_[ids, next_], .24 * size
    for _ in range(4):
        (who, share, hit), goal = widest(side_of(common, points), points, space, tall, camera)
        gap = goal - (points[who, 0] * share).sum(1)
        use, rows = hit & (gap < 0), []
        for at, way in ((who[use], 1), (common.mirror[who[use]], -1)):
            rows.append((at, share[use], np.repeat([[way * pixels * 4., 0, 0]], use.sum(), 0), gap[use] * pixels * 4))
        for at in (held, common.mirror[held]):
            rows.append((at[:, None], np.ones((len(at), 1)), np.repeat([[pixels * 2., 0, 0]], len(at), 0), np.zeros(len(at))))
        points = common.even(points + bend(common, rows, loose, pixels, stiff=2., stay=.05) * [1, 0, 0])
    # Below the edge the skin runs calmly into the neck.
    far, near = tree.query(points[:, 1:])
    calm = loose * soft(1.8 - far / (.03 * size)) * (1 - .8 * soft(fine[near, 0] / fine[:, 0].max() * 3 - 1.5)) * ~inside(area, points[:, 1:]) * (common.regions == "skin")
    calm[np.r_[ids, common.mirror[ids]]] = 0
    for _ in range(6):
        points = points + (.5 * calm)[:, None] * (common.mean @ points - points)
    return bag_inside(common, common.even(points))


def neck_set(common, points, cameras, goals, say=lambda *_: None, space=None):
    """The neck as wide and as deep as drawn, between the jaw and the collar. goals: angle -> places and directions of the drawn outline.

    space: the edge of the jaw, when it lies already: it and the cheek in front of it stay."""
    tall = np.ptp(points[common.head > .95][:, 1])
    names = common.base.joint_names
    own = common.weights[:, [j for j, n in enumerate(names) if n.startswith("neck")]].sum(1)
    loose = soft(3 * own - .2) * (common.regions == "skin") * (common.lining == 0)
    if space is not None:
        far = cKDTree(space[:, 1:]).query(points[:, 1:])[0]
        loose = soft(3 * common.head * (common.regions == "skin")) * (common.lining == 0) * (own > .02) * soft(far / (.03 * tall) - .5) * ~inside(cheek(space), points[:, 1:])
    start, pixels = points, np.mean([c.focal / c.distance for c in cameras.values()])
    first, front = points, not any(y % 180 for y in goals)
    if front:  # nape and throat are for the sides
        loose = loose * soft(np.abs(points[:, 0]) / (.12 * tall) - .5)
    for _ in range(5):
        if front:  # there is no throat to fold
            start = points
        spots, rows = common.spots(points), []
        lobe = points[np.char.startswith(common.regions, "ear")][:, 1].min()
        for y, goal in goals.items():
            if y % 90:
                continue
            camera = cameras[y]
            who, way, gap, _ = rim(common, points, camera, goal, head_box(common, points, camera, .5), .12 * tall * pixels)
            # Beside the neck only: above it is the jaw, below it the shoulders.
            good = (loose[who] > .3) & (points[who, 1] < min(lobe, spots[13, 1] + .02 * tall)) & (np.abs(way[:, 0]) > .5)
            if good.sum() < 6:
                continue
            weight = np.sqrt((3. if y == 0 else 1.) * 60 / good.sum())
            slope = np.einsum("pa,pab->pb", way[good], camera(points[who[good]], True)[2])
            # The whole move is kept calm, not each round: small steps in a row would fold the throat.
            gone = np.einsum("pb,pb->p", slope, points[who[good]] - start[who[good]])
            rows.append((who[good][:, None], np.ones((good.sum(), 1)), slope * weight, (gap[good] + gone) * weight))
        if not rows:
            return points
        points = common.even(start + bend(common, rows, loose, pixels, stiff=5. if front else 8., stay=.02))
    say("neck moved", round(float(np.linalg.norm(points - first, axis=1).max() * 1000), 1), "mm")
    return points


def half_width(mask, camera, height, depth):
    """Half the width of the figure in a front picture at some heights, in metres."""
    at = camera(np.c_[np.zeros(len(height)), height, np.full(len(height), depth)])[0][:, 1].astype(int).clip(0, len(mask) - 1)
    return np.array([np.ptp(np.flatnonzero(mask[r])) + 1 if mask[r].any() else 0 for r in at]) / 2 * camera.distance / camera.focal


def neck_rows(common, points, camera, space, mask):
    """Heights between the lobe of the ear and the foot of the neck, half the drawn width there, and where that is the neck and not the jaw."""
    tall, spots = np.ptp(points[common.head > .95][:, 1]), common.spots(points)
    lobe = points[np.char.startswith(common.regions, "ear")][:, 1].min()
    space = seen_at(camera, space, spots[13, 2])
    low = space[:, 1].min()
    height = np.linspace(.5 * (low + spots[13, 1]) - .04 * tall, lobe - .02 * tall, 14)
    drawn = half_width(mask, camera, height, spots[13, 2])
    line = space[space[:, 1].argsort()]
    jaw = np.interp(height, line[:, 1], line[:, 0], left=0)
    neck = drawn > jaw + .01 * tall
    steep = np.r_[0, np.diff(drawn) / np.diff(height)] > .4
    if (hang := np.flatnonzero(steep & (height > spots[14, 1]))).size:  # there the drawn ear begins, which may hang lower than the model's
        first = hang[0]
        drawn[first:], neck[first:] = drawn[first - 1] + .2 * (height[first:] - height[first - 1]), False
    use = (drawn > 0) & (drawn < .5 * tall)
    return height[use], drawn[use], neck[use]


def neck_wide(common, points, camera, space, mask, say=lambda *_: None):
    """Beside and behind the jaw the front drawing shows the neck. It runs up to the ear as wide as drawn, without a notch below the lobe."""
    height, goal, neck = neck_rows(common, points, camera, space, mask)
    if not neck.any():
        return points
    # From the row where the edge of the jaw meets the outline upwards the cheek is the outline.
    line = seen_at(camera, space, common.spots(points)[13, 2])
    line = line[line[:, 1].argsort()]
    met = np.interp(height, line[:, 1], line[:, 0], left=0) > goal - .03 * np.ptp(points[common.head > .95][:, 1])
    met = np.logical_or.accumulate(met & (height > line[0, 1]))
    tall, first = np.ptp(points[common.head > .95][:, 1]), points
    names = common.base.joint_names
    own = common.weights[:, [j for j, n in enumerate(names) if n.startswith(("neck", "head"))]].sum(1)
    pairs = np.unique(np.sort(np.concatenate([common.quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0)
    pixels = camera.focal / camera.distance
    for _ in range(5):
        far = cKDTree(space[:, 1:]).query(points[:, 1:])[0]
        loose = soft(2 * own) * (common.regions == "skin") * (common.lining == 0) * soft(far / (.03 * tall) - .3) * ~inside(cheek(space), points[:, 1:])
        ear = cKDTree(points[np.char.startswith(common.regions, "ear")]).query(points)[0]
        loose *= soft(ear / (.04 * tall) - .2) * soft(np.abs(points[:, 0]) / (.12 * tall) - .5)
        edge = pairs[(own[pairs] > .05).all(1) & (common.regions[pairs] == "skin").all(1) & (points[pairs, 0] > 0).all(1)]
        free = (loose[edge] > .15).all(1)
        # In the picture, for the neck lies far behind the mouth: seen from there, the same height is another row.
        seen = camera(points)[0]
        middle = camera(np.c_[np.zeros(len(height)), height, np.full(len(height), common.spots(points)[13, 2])])[0][:, 1]
        # Half of what lies between both sides: a camera a little beside the middle sees one of them wider.
        half = np.c_[(seen[:, 0] - seen[common.mirror, 0]) / 2 / pixels, (seen[:, 1] + seen[common.mirror, 1]) / 2]
        a, b = half[edge[:, 0]], half[edge[:, 1]]
        rows = []
        for h, wide, shows, beside in zip(middle, goal, neck, met):
            t = (h - a[:, 1]) / np.where(np.abs(b[:, 1] - a[:, 1]) < 1e-9, 1e-9, b[:, 1] - a[:, 1])
            cut = np.flatnonzero((t >= 0) & (t <= 1))
            if not len(cut):
                continue
            x = a[cut, 0] * (1 - t[cut]) + b[cut, 0] * t[cut]
            if not free[cut].any():
                continue
            k = np.where(free[cut], x, -1).argmax()
            if beside and not free[cut].all():
                wide = min(wide, x[~free[cut]].max())  # no notch beside the cheek, and no neck wider than it
            elif x[k] < wide and not shows:  # the jaw is the outline, the neck only stays behind it
                continue
            share = np.array([[1 - t[cut[k]], t[cut[k]]]])
            for who, way in ((edge[cut[k]], 1), (common.mirror[edge[cut[k]]], -1)):
                rows.append((who[None], share, np.array([[way * pixels * 2., 0, 0]]), np.array([(wide - x[k]) * pixels * 2])))
        if not rows:
            break
        points = common.even(points + bend(common, rows, loose, pixels, stiff=4., stay=.03) * [1, 0, 0])
    say("neck widened", round(float(np.abs(points - first).max() * 1000), 1), "mm")
    return points


def jaw_edge(common, points, line):
    """The neck lies back below and behind the edge of the jaw. line: heights and depths of that edge."""
    fine = np.concatenate([np.linspace(a, b, 12)[:-1] for a, b in zip(line, line[1:])])
    at, size = points[:, 1:], np.ptp(points[common.head > .95][:, 1]) / .24  # 1 for a usual head
    far = cKDTree(fine).query(at)[0] / size
    out = ~inside(np.r_[line, [[line[-1, 0] + .03, line[-1, 1]], [line[0, 0] + .03, line[0, 1]]]], at)
    beside = soft(np.abs(points[:, 0]) / (.045 * size) - .25)  # the front has the chin
    use = (common.regions == "skin") * soft(common.head * 1.6) * beside * soft((fine[:, 0].max() + .01 - at[:, 0]) / .015)
    ear = cKDTree(points[np.char.startswith(common.regions, "ear")]).query(points)[0]
    use *= soft(ear / (.012 * size) - .3)
    move = np.where(out, -DEEP * soft(far / .009) * soft((.06 - far) / .05), .0015 * np.exp(-(far / .006) ** 2))
    points = points.copy()
    points[:, 0] += np.sign(points[:, 0]) * move * size * use
    return common.even(points)


def corner(line):
    """Where the edge of a jaw turns from the ear to the chin: the place farthest from the straight way."""
    line = line[line[:, 0].argmin():]
    way = unit((line[-1] - line[0])[None])[0]
    off = (line - line[0]) @ np.array([-way[1], way[0]])
    return line[np.abs(off).argmax()]


def turning(common, points, line):
    """How far from the drawn corner of the jaw the skin of the model turns most, in metres, looked for across the edge around that corner."""
    place, spots, tall = corner(line), common.spots(points), np.ptp(points[common.head > .95][:, 1])
    ear = points[np.char.startswith(common.regions, "ear")]
    middle = .5 * (spots[[61, 291], 1:].mean(0) + ear[ear[:, 1] < np.quantile(ear[:, 1], .1)].mean(0)[1:])
    away, normals, look = place - middle, raster.normals(points, common.tris), side_of(common, points)
    far, off = np.arange(-.12 * tall, .121 * tall, .01 * tall), []
    step = 4  # as far on both sides as an edge in this mesh is wide
    for angle in np.radians(np.arange(-15, 16, 5)):
        way = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ away
        own = np.linalg.norm(way)
        k = np.linalg.norm(line - middle, axis=1), np.degrees(np.arccos(np.clip(unit(line - middle) @ (way / own), -1, 1)))
        edge = k[0][k[1].argmin()]  # where the drawn edge crosses this ray
        who, share, _ = look(middle + (edge + far)[:, None] * way / own)
        n = unit((normals[who] * share[..., None]).sum(1))
        turn = np.linalg.norm(n[2 * step:] - n[:-2 * step], axis=1)
        off.append(far[step + int(turn.argmax())])
    return float(np.median(np.abs(off)))


def chin_line(common, points, camera, front):
    """The lower edge of the chin as the front drawing has it, seen from a middle above it: that middle, directions to one side, and how far the edge is."""
    tall, spots = np.ptp(points[common.head > .95][:, 1]), common.spots(points)
    (middle, row), scale = camera(spots[[152]])[0][0], camera.distance / camera.focal
    own = front[np.isfinite(front).all(1)]
    across, height = (own[:, 0] - middle) * scale, spots[152, 1] - (own[:, 1] - row) * scale
    halves = [(np.abs(across[use]), height[use]) for use in (across < 0, across > 0) if use.sum() > 5]
    if len(halves) < 2:
        return None
    x = np.linspace(0, .25 * tall, 60)
    line = np.mean([np.interp(x, a[a.argsort()], h[a.argsort()]) for a, h in halves], 0)
    use = line < line.min() + .05 * tall
    centre = line.min() + .09 * tall
    turn, far = np.arctan2(x[use], centre - line[use]), np.hypot(x[use], centre - line[use])
    if len(turn) < 4 or (np.diff(turn) <= 0).any():
        return None
    ways = np.linspace(0, turn[-1], 16)
    return centre, np.stack([np.sin(ways), -np.cos(ways)], 1), np.interp(ways, turn, far)


def chin_edge(common, points, centre, ways):
    """Corners and shares of the outermost place of the chin in some directions, as the front sees it, and how far each is from the middle."""
    tall, spots = np.ptp(points[common.head > .95][:, 1]), common.spots(points)
    use = (common.regions == "skin") & (common.lining == 0) & (points[:, 2] > spots[152, 2] - .1 * tall) & (points[:, 1] < spots[14, 1]) & (common.head > .5)
    pairs = np.unique(np.sort(np.concatenate([common.quads[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0)
    pairs = pairs[use[pairs].all(1)]
    a, b = (points[pairs[:, k], :2] - [0, centre] for k in (0, 1))
    who, share, far = [], [], []
    for way in ways:
        side = np.array([-way[1], way[0]])
        one, two = a @ side, b @ side
        t = -one / np.where(np.abs(two - one) < 1e-9, 1e-9, two - one)
        long = (a @ way) * (1 - t) + (b @ way) * t
        cut = np.flatnonzero((t >= 0) & (t <= 1) & (long > 0))
        if not len(cut):
            return None
        k = cut[long[cut].argmax()]
        who.append(pairs[k])
        share.append([1 - t[k], t[k]])
        far.append(long[k])
    return np.array(who), np.array(share), np.array(far)


def chin_set(common, points, camera, front, say=lambda *_: None):
    """A chin as broad, and as square or round below, as the front drawing has it. The sides only see its lowest place."""
    line = chin_line(common, points, camera, front)
    if line is None:
        return points
    centre, ways, goal = line
    tall, first, pixels = np.ptp(points[common.head > .95][:, 1]), points, 600.
    # The rounds before leave a sharp edge below. The move that follows keeps what is round.
    if found := chin_edge(common, points, centre, ways):
        rim_ = (points[found[0]] * found[1][..., None]).sum(1)
        far = cKDTree(np.r_[rim_, rim_ * [-1, 1, 1]]).query(points)[0]
        calm = soft(1.5 - far / (.05 * tall)) * (common.regions == "skin") * (common.lining == 0) * (common.head > .5)
        for _ in range(6):
            points = common.even(points + (.6 * calm)[:, None] * (common.mean @ points - points))
    best, place = (np.inf, points), [0, centre] + ways * goal[:, None]
    for _ in range(8):  # in half steps: which place is the outermost changes on the way
        found = chin_edge(common, points, centre, ways)
        if found is None:
            break
        who, share, long = found
        off = np.abs(goal - long).mean()
        if off < best[0]:
            best = off, points
        far = cKDTree(place).query(np.c_[np.abs(points[:, 0]), points[:, 1]])[0]
        loose = soft(1.5 - far / (.09 * tall)) * (common.head > .5) * (common.lining == 0) * (points[:, 2] > common.spots(points)[152, 2] - .2 * tall)
        rows = [(ids, share, np.c_[ways * [side, 1], np.zeros(len(ways))] * pixels * 2, (goal - long) * pixels) for ids, side in ((who, 1), (common.mirror[who], -1))]
        points = common.even(points + bend(common, rows, loose, pixels, stiff=10., stay=.02) * [1, 1, 0])
    points = best[1]
    say("chin moved", round(float(np.abs(points - first).max() * 1000), 1), "mm")
    return points


def relief(common, points, camera, picture, box, say=lambda *_: None):
    """What the front drawing shows darker than the skin around it lies deeper: hollow cheeks, the folds beside the mouth, the pit under a brow.

    shaped() finds the broad form by its light. A drawn fold follows no light, so here its darkness counts. The points move along the line of
    sight, so nothing changes its place from the front. A scar or a lamp is on one side alone and does not count."""
    tall, spots = np.ptp(points[common.head > .95][:, 1]), common.spots(points)
    k = picture.shape[1] / (box[2] - box[0])
    unit_ = tall * camera.focal / camera.distance * k
    grey = np.log(np.maximum(picture.astype(float).mean(2), 8))
    soft_ = [ndimage.gaussian_filter(grey, s * unit_) for s in (.008, .03, .04, .1)]
    at = ((camera(points)[0] - box[:2]) * k - .5).T[::-1]
    fine, broad = (ndimage.map_coordinates(v, at, order=1, mode="nearest") for v in (soft_[0] - soft_[2], soft_[1] - soft_[3]))
    other = fine[common.mirror]
    fine = np.where(fine * other > 0, np.sign(fine) * np.minimum(np.abs(fine), np.abs(other)), 0)
    broad = (broad + broad[common.mirror]) / 2
    move = np.clip(FOLDS * tall * (fine + broad), -.016 * tall, .006 * tall) * places(common)[0]
    # A brow with a dark pit under it is a heavy bone that stands forward.
    pit = []
    for brow, lid in (((52, 65), (158, 159)), ((282, 295), (385, 386))):
        place = (camera(spots[[*brow, *lid]])[0].mean(0) - box[:2]) * k - .5
        skin = (camera(spots[[151, 50, 280]])[0] - box[:2]) * k - .5
        pit.append(np.median(ndimage.map_coordinates(soft_[0], skin.T[::-1], order=1)) - ndimage.map_coordinates(soft_[0], place[::-1, None], order=1)[0])
    heavy = np.clip((min(pit) - .25) / .5, 0, 1) * .013 * tall
    line = np.concatenate([np.concatenate([np.linspace(common.marks[a], common.marks[b], 8) for a, b in zip(ids, ids[1:])])
                           for ids in ((46, 53, 52, 65, 55), (276, 283, 282, 295, 285))]) + [0, .02, 0]
    far = cKDTree(line).query(common.rest)[0]
    move = move + heavy * np.exp(-(far / .1) ** 2) * np.where(np.char.startswith(common.regions, "lid"), .2, 1) * (common.head > .5)
    say("folds", round(float(move.min() * 1000), 1), "brow", round(float(heavy * 1000), 1), "mm")
    return common.even(points + move[:, None] * unit(camera.place() - points))


def mouth_line(common, points, camera, picture, box):
    """How far the line between the lips has to go up to run as drawn, at places from the middle to the corner. The drawn line is the darkest way."""
    tall, spots, k = np.ptp(points[common.head > .95][:, 1]), common.spots(points), picture.shape[1] / (box[2] - box[0])
    lips = camera(spots[INNER])[0]
    upper, lower = lips[[0, *range(19, 9, -1)]], lips[:11]
    start, end = camera(spots[[61, 291]])[0]
    share = np.linspace(.03, .97, 21)
    x = start[0] + share * (end[0] - start[0])
    own = .5 * (np.interp(x, *upper.T) + np.interp(x, *lower.T))
    reach = .02 * tall * camera.focal / camera.distance
    off = np.linspace(-reach, reach, 41)
    grey = ndimage.gaussian_filter(np.log(np.maximum(picture.astype(float).mean(2), 8)), .5 * k)
    dark = ndimage.map_coordinates(grey, [((own + off[:, None]) - box[1]) * k - .5, np.tile((x - box[0]) * k - .5, (41, 1))], order=1, mode="nearest")
    cost, back = dark + .1 * (off / reach)[:, None] ** 2, np.zeros(dark.shape, int)
    for i in range(1, len(x)):  # the darkest way without jumps
        ahead = np.pad(cost[:, i - 1], 4, constant_values=99)
        steps = np.stack([ahead[4 + s:len(ahead) - 4 + s] + .01 * abs(s) for s in range(-4, 5)])
        back[:, i] = steps.argmin(0) - 4
        cost[:, i] += steps.min(0)
    j, way = int(cost[:, -1].argmin()), []
    for i in range(len(x) - 1, -1, -1):
        way.append(off[j])
        j = int(np.clip(j + back[j, i], 0, 40))
    way, own = (ndimage.gaussian_filter1d(v + v[::-1], 1.2, mode="nearest")[10:] / 2 * camera.distance / camera.focal for v in (np.array(way[::-1]), own))
    far = np.abs(share[10:] - .5) * 2 * np.abs(spots[[61, 291], 0]).mean()
    # The camera stands lower than the head, so it sees the corners lower than they are, as they lie further back. A drawn mouth that
    # runs level is meant level, also from the side.
    line = spots[INNER][np.abs(spots[INNER, 0]).argsort()]
    model = np.interp(far, np.abs(line[:, 0]), ndimage.uniform_filter1d(line[:, 1], 4, mode="nearest"))
    level = model[0] - way[0] - (own + way - own[0] - way[0]) - model
    return far, .2 * -way + .8 * level


def mouth_level(common, points, camera, picture, box, say=lambda *_: None):
    """The mouth runs as in the front drawing: level, or up or down to its corners."""
    tall, x = np.ptp(points[common.head > .95][:, 1]), np.abs(points[:, 0])
    for _ in range(3):
        far, up = mouth_line(common, points, camera, picture, box)
        spots = common.spots(points)
        low = cKDTree(spots[[*INNER, 61, 291]]).query(points)[0]
        share = np.exp(-(low / (.045 * tall)) ** 2) * np.exp(-(np.clip(x - far[-1], 0, None) / (.05 * tall)) ** 2) * (common.head > .5)
        share *= points[:, 2] > spots[INNER, 2].mean() - .12 * tall
        points = common.even(points + (share * np.interp(x, far, up).clip(-.015 * tall, .015 * tall))[:, None] * [0, 1, 0])
        say("mouth line", *(round(float(v) * 1000, 1) for v in (up[0], up[-1])), "mm")
    return points


def jaw_rows(common, points, cameras, heads, front, mask):
    """Rows for check.json: the width of the face at the mouth and at the lower jaw, and the corner of the jaw. An outline sees neither, both lie inside it."""
    tall, rows, drawn = np.ptp(points[common.head > .95][:, 1]), [], []
    for y in (90, 270):
        if y not in heads or y not in cameras or not (own := jaw_line(common, points, cameras[y], *heads[y])):
            continue
        drawn.append(own[0])
        off = turning(common, points, own[0]) / tall
        rows.append(dict(what=f"corner of the jaw at {y}, share of the head's height", value=round(float(off), 3), limit=CORNER, good=bool(off <= CORNER)))
    space = jaw_space(common, points, cameras[0], np.mean(drawn, 0), front, mask) if drawn else None
    if space is not None:
        # The skull's width is the measure. At the lobe of the ear the outline of the head is the face, below it lies inside the outline.
        camera, spots = cameras[0], common.spots(points)
        own = draw([(points, common.tris, None)], camera, (0, 0, *mask.shape[::-1]), mask.shape[1])[1] >= 0
        own = own.reshape(mask.shape[0], own.shape[0] // mask.shape[0], mask.shape[1], -1).mean((1, 3)) >= .5
        at = lambda y: int(camera(np.array([[0, y, spots[13, 2]]]))[0][0, 1])
        brow, crown, lobe = at(spots[BROWS, 1].max()), np.flatnonzero(mask.any(1))[0], points[np.char.startswith(common.regions, "ear")][:, 1].min()
        ear = lambda m: max(np.ptp(np.flatnonzero(m[r])) for r in range((crown + brow) // 2, max(brow - 8, (crown + brow) // 2 + 1)))
        skull = ear(mask)
        beside = lambda m, y: np.ptp(np.flatnonzero(m[at(y)]))
        wide = {"the lobe of the ear": (beside(own, lobe - .02 * tall) - beside(mask, lobe - .02 * tall)) / skull}
        mouth, low = spots[[13, 14], 1].mean(), space[:, 1].min()
        high = np.linspace(low, space[:, 1].max(), 24)[1:]
        (who, share, _), goal = widest(side_of(common, points), points, space, tall, camera)
        off = 2 * ((points[who, 0] * share).sum(1) - goal) * camera.focal / camera.distance / skull
        wide |= {"the mouth": np.interp(mouth, high, off), "the edge of the chin": np.interp(low + .15 * (mouth - low), high, off)}
        for name, value in wide.items():
            rows.append(dict(what=f"width of the face at {name} against the front, share of the skull's width", value=round(float(value), 3), limit=WIDE,
                             good=bool(abs(value) <= WIDE)))
        height, goal, neck = neck_rows(common, points, camera, space, mask)
        if neck.any():
            height, goal = height[neck], goal[neck]
            off = 2 * (half_width(own, camera, height, spots[13, 2]) - goal) * camera.focal / camera.distance / skull
            value = off[np.abs(off).argmax()]
            rows.append(dict(what="width of the neck from the ear down against the front, worst row, share of the skull's width", value=round(float(value), 3),
                             limit=WIDE, good=bool(abs(value) <= WIDE)))
    return rows


def face(common, points, cameras, heads, say=print, front=None, mask=None, lines=None, goals=None):
    """What outlines and places of the face leave open: hollows and folds from the front, the edge of the jaw from the sides.

    heads: angle -> enlarged drawing and its box. front: places of the jaw's edge in the front drawing, mask: the figure there.
    lines: angle -> places of the drawn outline of a side. goals: angle -> places and directions of every drawn outline."""
    points = shaped(common, points, cameras[0], *heads[0], *places(common), say)
    if lines:
        points = nose_set(common, points, cameras, lines, heads[0], say)
    points = relief(common, fair(common, points), cameras[0], *heads[0], say)
    if goals:
        points = neck_set(common, points, cameras, {y: v for y, v in goals.items() if y % 180}, say)
        points = neck_set(common, points, cameras, {0: goals[0]}, say)
    sides = [y for y in (90, 270) if y in heads and y in cameras]
    edges = [e for e in (jaw_line(common, points, cameras[y], *heads[y]) for y in sides) if e]
    if edges:
        say("jaw edge", len(edges))
        line = np.mean([e[0] for e in edges], 0)
        space = jaw_space(common, points, cameras[0], line, front, mask) if front is not None else None
        points = jaw_edge(common, points, line) if space is None else jaw_set(common, jaw_width(common, points, space, cameras[0]), space, cameras[0])
        if goals and space is not None:
            points = neck_set(common, points, cameras, {0: goals[0]}, say, space)
            points = neck_wide(common, points, cameras[0], space, mask, say)
        if space is not None:
            points = bag_inside(common, chin_set(common, points, cameras[0], front, say))
    return mouth_level(common, points, cameras[0], *heads[0], say)
