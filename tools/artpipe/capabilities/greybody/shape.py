"""The shared body in the outline of a figure, how well it sits there, and the closed block of short figures."""
import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

LEAST = .8          # share of the outline a body must fill, below it no body fits
OUTSIDE = 4         # pixels a body may stand out of the clothes where they are tight
SHOE, SHOE_MOST = .9, 1.8            # the foot in a shoe as a share of its length, and the most a drawn foot is longer than a natural one


UNDER = {"top": (.025, .035), "legs": (.015, .025)}                 # metres from the clothes to the body: a tunic, trousers alone
BANDS = {"chest": (.62, .85), "belly": (.25, .5), "hip": (-.12, .08), "thigh": (-.7, -.35)}       # from the hip (0) to the shoulder (1) and to the knee (-1)
SEAT = .08          # metres below the hip joint where the seat ends and the thighs begin


def edges(clothes, signs, front):
    """per row of a dressed side: where its front and its back lie, and what lies there; no number where only loose things show

    signs: loose things, trousers, hands and tight cloth; front: -1 when the figure looks to the left."""
    loose, legs, stay = signs
    rows, wide = np.flatnonzero(clothes.any(1)), clothes.shape[1]
    at, kind = np.full((len(clothes), 2), np.nan), np.zeros((len(clothes), 2), int)          # 0 top, 1 trousers, 2 stays as drawn
    for y in rows:
        seen = np.flatnonzero(clothes[y])
        for k, way in enumerate((front, -front)):
            x = seen[-1] if way > 0 else seen[0]
            inner = np.s_[max(0, x - 7):x + 1] if way > 0 else np.s_[x:min(wide, x + 8)]
            if not loose[y, inner].any():
                at[y, k] = x
                kind[y, k] = 2 if stay[y, inner].any() else 1 if legs[y, inner].mean() > .5 else 0
    for k in range(2):                                               # the last hairs of a strand carry no name
        at[nd.binary_dilation(np.isnan(at[:, k]), iterations=max(1, len(rows) // 100)), k] = np.nan
    for k in range(2):                                               # over a belt the cloth goes on; a longer piece is no belt
        good = np.flatnonzero(np.isfinite(at[:, k]))
        for a, b in zip(good, good[1:]):
            if 1 < b - a < .12 * len(rows):
                at[a:b, k], kind[a:b, k] = np.interp(np.arange(a, b), [a, b], at[[a, b], k]), max(kind[a, k], kind[b, k])
    return at, kind


def hanging(kind, high, levels):
    """The same kinds, but a coat, tunic or skirt that hangs over the thighs says nothing of the legs: there the body stays as drawn."""
    return np.where((kind == 0) & (high < levels[1] - SEAT)[:, None], 2, kind)


def wanted(mask, clothes, signs, camera, levels, wide):
    """(rows between shoulder and knee, where the front and the back of the body belong in each) from a dressed side.

    A picture model draws the body in a suit too flat. levels: heights of shoulder, hip and knee in metres. wide(height): how wide the
    front is there in metres, no trunk and no thigh is deeper than that, so that a wide skirt is no body."""
    front = -1 if np.sin(camera.turn) > 0 else 1
    at, kind = edges(clothes, signs, front)
    pixel = camera.focal / camera.distance
    high = np.array([camera.height_at(y) for y in range(len(mask))])
    kind = hanging(kind, high, levels)
    rows = np.flatnonzero((high < levels[0]) & (high > levels[2]) & mask.any(1))
    if len(rows) < 20:
        return rows, np.zeros((len(rows), 2))
    was = np.array([[np.flatnonzero(mask[y])[i] for i in ((0, -1) if front < 0 else (-1, 0))] for y in rows], float)
    now = was.copy()
    for k, way in enumerate((front, -front)):
        gap = np.where(kind[rows, k] == 1, np.mean(UNDER["legs"]), np.mean(UNDER["top"])) * pixel
        goal = np.where(kind[rows, k] == 2, was[:, k], at[rows, k] - way * gap)
        good = np.isfinite(goal)
        if good.any():                                               # behind long hair the body goes on as beside it
            step = np.interp(rows, rows[good], (goal - was[:, k])[good])
            now[:, k] += np.where(good, step, np.minimum(step * way, 0) * way)       # unseen, it is at least never thicker than drawn
    size, most = np.abs(now[:, 0] - now[:, 1]), np.array([wide(h) for h in high[rows]]) * pixel
    most = np.maximum(most, np.abs(was[:, 0] - was[:, 1]))
    middle = now.mean(1)
    now = np.where((size > most)[:, None], middle[:, None] + (now - middle[:, None]) * (most / np.maximum(size, 1))[:, None], now)
    tall = np.ptp(np.flatnonzero(clothes.any(1)))
    move = nd.gaussian_filter1d(nd.median_filter(now - was, (max(3, int(.02 * tall)), 1), mode="nearest"), .012 * tall, axis=0, mode="nearest")
    ends = np.clip(np.minimum((levels[0] - high[rows]) / .06, (high[rows] - levels[2]) / .1), 0, 1)           # into neck and knee without a step
    return rows, was + move * (ends * ends * (3 - 2 * ends))[:, None]


def deep(mask, clothes, signs, *more):
    """the drawn side with that depth, for the fit"""
    out, (rows, now) = mask.copy(), wanted(mask, clothes, signs, *more)
    hand = mask & nd.binary_dilation(signs[2], iterations=3)
    for y, (a, b) in zip(rows, np.sort(now, 1).round().astype(int)):
        between = np.flatnonzero(mask[y])[[0, -1]]
        hole = ~mask[y]                                              # the ground between two legs stays free
        hole[:between[0]] = hole[between[1]:] = False
        out[y] = hand[y]
        out[y, max(a, 0):b + 1] = True
        out[y] &= ~hole
    return out & clothes


def above_legs(sides, views, left, levels):
    """The sides, those the fit left out cut off below the seat when another side is good: such a drawing often still wears the coat."""
    if not set(views) - set(left):
        return sides
    out = []
    for y, (h, z, up, there) in zip(views, sides):
        use = np.asarray(h) > levels[1] - SEAT if y in left else np.ones(len(h), bool)
        if use.any():
            out.append((np.asarray(h)[use], np.asarray(z)[use], up, there))
    return out


def deepened(points, joints, weights, names, sides, levels, distance=1e9, most=.06):
    """(points, joint places, share of the depth that was changed): the fitted body as deep as the clothes ask for, height by height.

    sides: per side (heights in metres, places of front and back in metres, front positive, metres below the crown, the same two of the head there). The head goes
    where both sides show it over the trunk. Nobody knows where such a picture has its
    middle, and one leg often stands before the other: so only how deep the body is and how its middle bends are taken from it."""
    part = lambda *start: weights[:, [i for i, n in enumerate(names) if n.startswith(start)]].sum(1)
    trunk = np.clip(1 - part("head", "neck", "upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky"), 0, 1)
    high, half = np.linspace(levels[2], levels[0], 80), (levels[0] - levels[2]) / 80
    own = trunk > .8
    seen = points[:, 2] * distance / (distance - np.abs(points[:, 0]))       # the hip near the camera is drawn larger than the middle of the body
    have = np.array([[p.max(), p.min()] if len(p := seen[own & (np.abs(points[:, 1] - h) < 1.5 * half)]) > 3 else [np.nan] * 2 for h in high])
    good = np.isfinite(have[:, 0])
    if not sides or good.sum() < 20:
        return points, joints, 0.
    have = np.stack([np.interp(high, high[good], have[good, k]) for k in (0, 1)], 1)
    trunks, want, turn = high > levels[1], [], []
    skull = points[part("head") > .9]
    for h, z, up, there in sides:
        at = np.stack([np.interp(high, h, z[:, k]) for k in (0, 1)], 1)
        off = np.nanmean((at - have).mean(1)[trunks])
        if min(h) > levels[1] - 2 * SEAT:                            # this side says nothing of the legs, see above_legs
            at[high < min(h)] = np.nan
        want.append(at - off)
        near = [(skull[np.abs(skull[:, 1].max() - skull[:, 1] - u) < .012, 2], v) for u, v in zip(up, there)]
        turn += [(v.mean() - off - (p.max() + p.min()) / 2, np.ptp(v) / np.ptp(p)) for p, v in near if len(p) > 3]
    want = np.array(want)
    told = np.isfinite(want).any(0)                                  # without a side that shows one leg the thighs stay as they were fitted
    want = np.where(told, np.nansum(want, 0) / np.maximum(np.isfinite(want).sum(0), 1), have)
    calm = lambda v: nd.gaussian_filter1d(v, 2.5, mode="nearest")
    size = np.clip(calm((want[:, 0] - want[:, 1]) / np.maximum(have[:, 0] - have[:, 1], .02)), .7, 1.8)
    old, new = calm(have.mean(1)), calm(want.mean(1))
    ends = np.clip(np.minimum((levels[0] + .02 - high) / .08, (high - levels[2]) / .12), 0, 1)
    ends = ends * ends * (3 - 2 * ends)
    size, move = 1 + (size - 1) * ends, (new - old) * ends

    def put(p, share):
        a, b, c = (np.interp(p[:, 1], high, v, left=e, right=e) for v, e in ((size, 1), (move, 0), (old, 0)))
        out = p.copy()
        out[:, 2] += share * ((p[:, 2] - c) * (a - 1) + b)
        return out
    lean, long = np.clip(np.median(turn, 0), [-most, .8], [most, 1.15]) if turn else (0., 1.)
    middle = np.median(skull[:, 2]) if len(skull) else 0.

    def follow(p, head, neck):
        """what the head moves: its place, and its length from face to back"""
        return np.outer((head + .5 * neck) * lean + head * (p[:, 2] - middle) * (long - 1), [0, 0, 1])
    free = np.array([not n.startswith(("head", "neck", "upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")) for n in names])
    named = lambda what: np.array([n.startswith(what) for n in names]) * 1.
    return put(points, trunk) + follow(points, part("head"), part("neck")), put(joints, free * 1.) + follow(joints, named("head"), named("neck")), float(np.abs(size - 1).max())


def widths(mask, camera):
    """how wide the trunk, or below it one leg, is in the front picture at a height in metres"""
    pixel, line = camera.focal / camera.distance, np.zeros(len(mask))
    for y in np.flatnonzero(mask.any(1)):
        label, n = nd.label(mask[y])
        runs = [(np.ptp(np.flatnonzero(label == i)) + 1, i) for i in range(1, n + 1)]
        near = [w for w, i in runs if np.abs(np.flatnonzero(label == i) - camera.column).min() < .12 * pixel]
        line[y] = max(near or [0])
    line = nd.median_filter(line, 9)
    high = np.array([camera.height_at(y) for y in range(len(mask))])
    return lambda h: np.interp(h, high[::-1], line[::-1]) / pixel


def trunk_faces(faces, weights, names):
    """the faces of trunk and legs: an elbow behind the back says nothing of the back"""
    arms = weights[:, [i for i, n in enumerate(names) if n.startswith(("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky"))]].sum(1)
    return faces[(arms[faces] < .5).all(1)]


def gaps(points, faces, sheet, dressed, signs, levels):
    """{view: {part: [mm in front, mm behind]}}: how far the body stands inside the clothes, and what is said where that is not as it should be"""
    from capabilities.basemesh.view import Camera
    out, notes = {}, []
    for y, sign in signs.items():
        camera = Camera(sheet, y)
        front = -1 if np.sin(camera.turn) > 0 else 1
        at, kind = edges(dressed[y], sign, front)
        mine = edges(shown(points, faces, camera), [m & False for m in sign], front)[0]
        high = np.array([camera.height_at(r) for r in range(len(at))])
        kind = hanging(kind, high, levels)
        up = (high - levels[1]) / np.where(high > levels[1], levels[0] - levels[1], levels[1] - levels[2])
        for part, (low, top) in BANDS.items():
            row = []
            for k, way in enumerate((front, -front)):
                use = (up > low) & (up < top) & np.isfinite(at[:, k]) & np.isfinite(mine[:, k]) & (kind[:, k] < 2)
                if use.sum() < 5:
                    row.append(None)
                    continue
                mm = float(np.median(way * (at[use, k] - mine[use, k]))) * camera.distance / camera.focal * 1000
                least, most = np.array(UNDER["legs" if np.median(kind[use, k]) == 1 else "top"]) * 1000
                row.append(round(mm))
                if mm > most + 5 and part in ("hip", "thigh"):
                    notes.append(f"{y:03d}: {part} {'in front' if k == 0 else 'behind'} {mm:.0f} mm inside the clothes, they hang loose there or the legs stand apart")
                elif not least - 5 <= mm <= most + 5:
                    notes.append(f"{y:03d}: {part} {'in front' if k == 0 else 'behind'} {mm:.0f} mm inside the clothes instead of {least:.0f} to {most:.0f}")
            out.setdefault(f"{y:03d}", {})[part] = row
    return out, notes


def shown(points, faces, camera):
    """the outline of a mesh as a mask"""
    from capabilities.charbase import outline
    return outline.silhouette(camera(points)[0], faces, camera.size[::-1])


def fitted(sheet, masks, found, words, age, say=print):
    """(points, joint places, sheet with the cameras moved to where the drawings stand, sides left out {angle: why})"""
    from capabilities.basemesh import figure
    from capabilities.basemesh.common import common as shared
    from capabilities.basemesh.view import Camera, placed
    common, masks, left = shared(), dict(masks), {}
    while True:
        points, joints, _ = figure.fit(common, {y: Camera(sheet, y) for y in masks}, masks, {y: f for y, f in found.items() if y in masks}, words, age, say)
        moved, notes, bad = placed(sheet, points, common.quads, masks)
        if not bad or left:
            return points, joints, moved, {**left, **{y: notes[y] for y in bad}}
        left = {y: notes[y] for y in bad}
        rest = {y: m for y, m in masks.items() if y not in bad}
        if not {90, 270} & set(rest):                               # without any side nobody knows how deep the body is
            return points, joints, moved, left
        masks = rest


def stood(sheet, y, points, faces, mask, legs=0.):
    """The sheet with one camera moved and scaled until the body stands where a picture shows it, however far that is.

    Below a share of the height nothing counts: there one leg stands before the other."""
    import copy
    from capabilities.basemesh.view import Camera, overlap
    sheet = copy.deepcopy(sheet)
    view, camera = sheet["views"][str(y)], Camera(sheet, y)
    a, b = np.nonzero(shown(points, faces, camera)), np.nonzero(mask)
    grow = np.ptp(b[0]) / np.ptp(a[0])
    base = (camera.focal * grow, camera.column + np.median(b[1]) - np.median(a[1]), camera.middle)
    low = (a[0].max() - camera.middle) * grow + camera.middle        # the soles stay on their ground
    best, step = np.array([1., 0, b[0].max() - low]), np.array([0 if legs else .02, 16, 0 if legs else 8])      # head and soles say how large it is
    upper = np.s_[:int(b[0].max() - legs * np.ptp(b[0])):2, ::2]

    def score(v):
        camera.focal, camera.column, camera.middle = base[0] * v[0], base[1] + v[1], base[2] + v[2]
        return overlap(shown(points, faces, camera)[upper], mask[upper])
    now = score(best)
    while step[1] >= 1:
        tried = [(score(best + step * way), tuple(way)) for way in np.r_[np.eye(3), -np.eye(3)]]
        top, way = max(tried)
        if top > now:
            now, best = top, best + step * way
        else:
            step = step / 2
    view.update(focal_pixels=float(base[0] * best[0]), axis_column=float(base[1] + best[1]), middle_row=float(base[2] + best[2]))
    return sheet


def sole(mask):
    """how long the foot nearest to the camera is in a side picture, in pixels: it stands lowest"""
    rows = np.flatnonzero(mask.any(1))
    return float(np.ptp(np.flatnonzero(mask[int(rows[-1] - .03 * np.ptp(rows)):].any(0)))) if len(rows) else 0.


def footed(points, joints, weights, names, faces, sheet, dressed):
    """(points, joint places, how much longer the feet are now): the feet as long as the shoes in the side pictures leave room for.

    A figure drawn with large shoes has large feet in them. What is longer than SHOE_MOST is no shoe but a hem on the ground, and says nothing."""
    from capabilities.basemesh.view import Camera
    grow = [SHOE * a / b for y in (90, 270) if y in dressed and (a := sole(dressed[y])) and (b := sole(shown(points, faces, Camera(sheet, y))))]
    grow = [g for g in grow if g <= SHOE_MOST]
    if not grow:
        return points, joints, 1.
    size = max(.8, float(min(grow)))      # the longer side picture shows the other foot as well
    points, joints = points.copy(), joints.copy()
    for side in "lr":
        foot = [i for i, n in enumerate(names) if n in (f"foot_{side}", f"ball_{side}")]
        ankle, own = joints[names.index(f"foot_{side}")].copy(), np.isin(np.arange(len(names)), foot) * 1.
        for p, share in ((points, weights[:, foot].sum(1)), (joints, own)):
            p += (p - ankle) * share[:, None] * np.array([size - 1, 0, size - 1])
    return points, joints, size


def judge(points, faces, sheet, drawn, dressed):
    """per view: how far the outline lies from the drawing's in percent of the height, and what stands out of the clothes"""
    from capabilities.basemesh.view import Camera, overlap
    out = {}
    for y, clothes in dressed.items():
        mine = shown(points, faces, Camera(sheet, y))
        tall = float(np.ptp(np.flatnonzero(clothes.any(1)))) or 1.
        far = nd.distance_transform_edt(~clothes)[mine]
        row = {"outside_pixels": round(float(np.percentile(far, 99.5)), 1), "outside_share": round(float((far > OUTSIDE).mean()), 4)}
        if y in drawn:
            edge = lambda m: m & ~nd.binary_erosion(m)
            a, b = edge(mine), edge(drawn[y])
            gap = np.r_[nd.distance_transform_edt(~b)[a], nd.distance_transform_edt(~a)[b]]
            row.update(overlap=round(overlap(mine, drawn[y]), 3), outline_mean=round(100 * gap.mean() / tall, 2),
                       outline_p95=round(100 * float(np.percentile(gap, 95)) / tall, 2))
        out[f"{y:03d}"] = row
    return out


def open_points(rows):
    """what is said about a body that fits, but not everywhere"""
    out = []
    for a, r in rows.items():
        if r.get("overlap", 1) < .9 or r.get("outline_p95", 0) > 2.5:
            out.append(f"{a}: outline {r['outline_mean']} % of the height away from the drawing on average, up to {r['outline_p95']} %")
        if r["outside_share"] > .01:
            out.append(f"{a}: {100 * r['outside_share']:.1f} % of the body stand more than {OUTSIDE} pixels out of the clothes")
    return out


def rings(points, low, high, count=36, around=48):
    """a smooth closed column round the points between two heights: (points, triangles)"""
    levels, half = np.linspace(low, high, count), 1.2 * (high - low) / count
    size = []
    for y in levels:
        near = points[np.abs(points[:, 1] - y) < half]
        size.append([np.abs(near[:, 0]).max(), near[:, 2].min(), near[:, 2].max()] if len(near) > 3 else [np.nan] * 3)
    size = np.array(size)
    for k in range(3):
        good = np.isfinite(size[:, k])
        size[:, k] = nd.gaussian_filter1d(np.interp(levels, levels[good], size[good, k]), 2.5, mode="nearest")
    t = np.arange(around) * 2 * np.pi / around
    round_ = lambda v: np.sign(v) * np.abs(v) ** .8                 # between an ellipse and a box
    close = np.sqrt(np.clip(1 - np.linspace(-1, 1, count) ** 10, .02, 1))      # both ends run in like a pillow
    body = [np.c_[w * c * round_(np.cos(t)), np.full(around, y), (a + b) / 2 + (b - a) / 2 * c * round_(np.sin(t))]
            for y, (w, a, b), c in zip(levels, size, close)]
    ends = [[0, levels[0], size[0, 1:].mean()], [0, levels[-1], size[-1, 1:].mean()]]
    return np.concatenate([*body, ends]), closed(count, around)


def egg(low, high, count=28, around=40):
    """a plain closed head between two corners, narrower at the chin: (points, triangles)"""
    middle, half = (low + high) / 2, (high - low) / 2
    up, t = np.linspace(-np.pi / 2, np.pi / 2, count + 2)[1:-1], np.arange(around) * 2 * np.pi / around
    chin = 1 - .2 * np.clip(-np.sin(up), 0, 1)
    body = [middle + half * np.c_[c * np.cos(u) * np.cos(t), np.full(around, np.sin(u)), c * np.cos(u) * np.sin(t)] for u, c in zip(up, chin)]
    return np.concatenate([*body, [middle - half * [0, 1, 0], middle + half * [0, 1, 0]]]), closed(count, around)


def closed(count, around):
    """the triangles of rings one above the other, then the lowest and the highest point"""
    n, tri = count * around, []
    for i in range(count - 1):
        for j in range(around):
            a, b = i * around + j, i * around + (j + 1) % around
            tri += [[a, a + around, b], [b, a + around, b + around]]
    for j in range(around):
        k = (j + 1) % around
        tri += [[n, j, k], [n + 1, n - around + k, n - around + j]]
    return np.array(tri)


def block(points, triangles, weights, names, joints):
    """The figure of a closed block from neck to knees, with an egg as its head and the arms and lower legs of the body.

    Nothing of the trunk is seen: what belongs to it runs into the block, so that neck and limbs come out of it without a gap."""
    part = lambda *start: weights[:, [i for i, n in enumerate(names) if n.startswith(start)]].sum(1)
    place = lambda name: joints[names.index(name)]
    knee, neck = (place("calf_l")[1] + place("calf_r")[1]) / 2, place("neck_01")[1]
    hold = part("pelvis", "spine", "thigh", "clavicle", "buttock", "breast")
    trunk = hold > .5
    column, tri = rings(points[trunk & (points[:, 1] > knee - .02) & (np.abs(points[:, 0]) < 1.5 * abs(place("upperarm_l")[0]))], knee, neck)
    # half the way to the middle of the block at their height, a little below its ends
    tall = neck - knee
    level = np.clip(points[:, 1], knee + .06 * tall, neck - .06 * tall)
    rows = column[:-2].reshape(36, -1, 3)
    size = [np.interp(level, rows[:, 0, 1], v) for v in (np.abs(rows[..., 0]).max(1), rows[..., 2].min(1), rows[..., 2].max(1))]
    middle = np.c_[0 * level, level, (size[1] + size[2]) / 2]
    off = (points - middle) * [1, 0, 1]
    reach = np.sqrt((off[:, 0] / size[0]) ** 2 + (2 * off[:, 2] / (size[2] - size[1])) ** 2)
    into = middle + off * (np.minimum(1, .75 / np.maximum(reach, 1e-6)))[:, None]
    share = np.clip((hold - .02) / .6, 0, 1)                         # little by little, so that a limb runs into the block without a step
    share = (share * share * (3 - 2 * share))[:, None]
    points = points * (1 - share) + into * share
    skull = part("head") > .9
    low, high = points[skull].min(0), points[skull].max(0)
    wide = np.percentile(np.abs(points[skull, 0]), 97)               # ears stand out of the head and do not count
    low, high = np.r_[-wide, low[1:]], np.r_[wide, high[1:]]
    middle = (low + high) / 2
    low, high = middle + (low - middle) * .94, middle + (high - middle) * .94       # hair makes the drawn head larger
    ball, sides = egg(low, high)
    points = np.where(skull[:, None], middle + (points - middle) * .5, points)      # the old one is hidden in it
    keep = ~trunk[triangles].all(1) & ~skull[triangles].all(1)
    used, new = np.unique(triangles[keep], return_inverse=True)
    near = cKDTree(points[trunk]).query(column, k=24)[1]
    own = weights[trunk][near].mean(1)
    own[:, [i for i, n in enumerate(names) if n.split("_")[0] in ("upperarm", "lowerarm", "hand")]] = 0
    hers = np.eye(len(names))[np.full(len(ball), names.index("head"))]
    return (np.concatenate([points[used], column, ball]), np.concatenate([new.reshape(-1, 3), tri + len(used), sides + len(used) + len(column)]),
            np.concatenate([weights[used], own / own.sum(1, keepdims=True), hers]), len(used))


def calm(points, weights, names, mean, rounds=40):
    """arms and legs without folds; hands and feet keep their form"""
    part = lambda *start: weights[:, [i for i, n in enumerate(names) if n.split("_")[0] in start]].sum(1)
    free = np.clip(1 - 1.5 * part("hand", "foot", "ball", "thumb", "index", "middle", "ring", "pinky"), 0, 1)[:, None]
    out = points.copy()
    for k in range(2 * rounds):                                      # there and back, so that nothing shrinks
        out += (mean @ out - out) * free * (.6 if k % 2 == 0 else -.61)
    return out


def slimmer(points, joints, weights, names, share):
    """arms and legs drawn towards their bones: under clothes they are thinner than what is seen"""
    out = points.copy()
    ends = {"upperarm": "lowerarm", "lowerarm": "hand", "thigh": "calf", "calf": "foot"}
    for bone, end in ends.items():
        for s in ("l", "r"):
            a, b = joints[names.index(f"{bone}_{s}")], joints[names.index(f"{end}_{s}")]
            way = b - a
            on = a + np.clip(((points - a) @ way) / (way @ way), 0, 1)[:, None] * way
            out += (on - points) * share * weights[:, names.index(f"{bone}_{s}")][:, None]
    return out


