"""What lies round a hole in a figure: does a painted place look like it, and how it goes on without a model.

All lengths follow the height of the figure, so a small and a large picture are judged alike."""
import cv2
import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse import linalg
from scipy.spatial import cKDTree

from mask_distance import near as mask_near
from mask_distance import precise_distance

TALL = 1100                                                          # the height all sizes below were measured at
COLOUR, GRAIN = 9., 1.                                              # how far a place may differ: Lab steps, doublings of the fine pattern


def lab(a):
    return cv2.cvtColor((a / 255).astype("float32"), cv2.COLOR_RGB2LAB)


def near(m, r):
    return mask_near(m, max(r, 0))


def scale(figure):
    rows = np.flatnonzero(figure.any(1))
    return max(.25, np.ptp(rows) / TALL) if len(rows) else 1.


def within(v, m, s):
    """v smoothed with what lies in m only"""
    w = cv2.GaussianBlur(m.astype("float32"), (0, 0), s)
    v = cv2.GaussianBlur(np.where(m[..., None] if v.ndim == 3 else m, v, 0).astype("float32"), (0, 0), s)
    return v / np.maximum(w, 1e-3)[..., None] if v.ndim == 3 else v / np.maximum(w, 1e-3)


def look(c, m, u, light_=.5):
    """per pixel of m: its colour and how strong its pattern is, fine and coarse; nothing from outside m gets in"""
    light = c[..., 0]
    one, two, three = (within(light, m, s * u) for s in (.8, 2.5, 7))
    bands = [np.log2(np.sqrt(np.maximum(within(d * d, m, 6 * u), 0)) + 1.2) for d in (one - two, two - three)]
    broad = within(c, m, 4 * u)
    return np.dstack([broad[..., 0] * light_ / COLOUR, broad[..., 1:] / COLOUR, *(b / GRAIN for b in bands)])


def off_by(tree, v, k):
    """how far each look lies from the surface; one that is a little plainer (up to one doubling) counts as the same, one with more pattern does not"""
    return np.min([tree.query(v + np.float32([0, 0, 0, i, j]), k=[k])[0][:, 0] for i in (0, .5, 1) for j in (0, .5, 1)], 0)


def strange(before, after, painted, figure, beside, reach=.05, names=None):
    """The share of a painted place that looks like nothing beside it, and the place itself.
    figure: the figure after the change; beside: the surfaces the piece lay on, as far as they were seen before.
    Every spot is compared with what lies round it: as far off as the nearest seen surface, and a little further.
    names: a number per pixel for the garment that lies there; a spot that looks like much of that garment elsewhere is not strange."""
    u = scale(figure | painted)
    here = nd.binary_erosion(painted & figure, iterations=max(1, round(2 * u)))
    out, counted = np.zeros_like(painted), np.zeros_like(painted)
    if here.sum() < 150 * u * u or beside.sum() < 200 * u * u:
        return 0., out
    first = lab(before)
    grey = np.median(np.hypot(first[..., 1], first[..., 2])[beside]) < 4      # without colour the light is all there is to go by
    now, was, step = look(lab(after), painted & figure, u, 1 if grey else .5), look(first, beside, u, 1 if grey else .5), max(1, round(3 * u))
    away, tile = nd.distance_transform_edt(~beside), max(8, round(24 * u))
    ry, rx = (v[::step, ::step][beside[::step, ::step]] for v in np.mgrid[:painted.shape[0], :painted.shape[1]])
    known = {}
    for g in np.unique(names[here]) if names is not None else ():
        cloth = was[beside & (names == g)]
        if g and len(cloth) > 400 * u * u:
            cloth = cloth[::max(1, len(cloth) // 6000)]
            known[g] = cKDTree(cloth), max(3, int(.04 * len(cloth)))
    for y in range(0, painted.shape[0], tile):
        for x in range(0, painted.shape[1], tile):
            box = np.s_[y:y + tile, x:x + tile]
            if not here[box].any():
                continue
            ask = np.argwhere(here[box])[::2 * step] + (y, x)
            mid = ask.mean(0)
            r = away[ask[:, 0], ask[:, 1]].mean() + reach * TALL * u
            by = np.hypot(ry - mid[0], rx - mid[1]) <= r
            if by.sum() < 30:                                        # nothing of it was seen beside it: nothing to compare with
                continue
            k = max(3, int(.04 * by.sum()))                          # a speck of the same colour is no surface
            far = off_by(cKDTree(was[ry[by], rx[by]]), now[ask[:, 0], ask[:, 1]], k)
            counted[box] |= here[box]
            if (far > 1).mean() > .5:
                own = names[ask[:, 0], ask[:, 1]] if known else None
                for g in np.unique(own) if known else ():
                    if g in known:
                        some = own == g
                        far[some] = np.minimum(far[some], off_by(known[g][0], now[ask[some, 0], ask[some, 1]], known[g][1]))
            if (far > 1).mean() > .5:
                out[box] |= here[box]
    return (float(out.sum() / counted.sum()) if counted.any() else 0.), out


def tinted(new, old, area, piece, cloths, u=1.0):
    """Where the drawn cloth has a tint of the piece that was taken off: the model saw the piece and paints the cloth under it half in its colour.
    new and old are Lab pictures; cloths: per garment (where it lies in the drawing, where it was seen before). A tint lies between the colour of the cloth and that of the piece,
    outside of what the cloth shows elsewhere, over a wide place"""
    much = np.zeros(area.shape, bool)
    if piece.sum() < 400 * u * u:
        return much
    there = np.median(old[piece], 0)
    for now, was in cloths:
        place = nd.binary_erosion(now & area, iterations=max(1, round(2 * u)))
        if place.sum() < 400 * u * u or was.sum() < 400 * u * u:
            continue
        seen = within(old, was, 12 * u)[was]
        own = np.median(seen, 0)
        way = there - own
        long = float(np.linalg.norm(way))
        if long < 15:
            continue
        way = way / long
        soft = within(new, place, 12 * u) - own
        along = soft @ way
        side = np.linalg.norm(soft - along[..., None] * way, axis=-1)
        usual = float(np.percentile((seen - own) @ way, 80))         # so far the cloth itself goes that way, in its folds
        wide = place & (along > max(usual, .2 * long)) & (along < 1.2 * long) & (side < .35 * long)
        wide = nd.binary_opening(wide, iterations=max(2, round(14 * u)))      # a fold is narrower
        if wide.sum() < max(4000 * u * u, .15 * place.sum()):
            continue
        much |= wide
    return much


def foreign(before, after, place, figure, beside, names=None):
    """(spots, share): what a drawing put into a place though nothing beside it looks like that: a new trim, a clasp, a bright spot.
    Connected spots of more than a hundredth of the place whose colour is found nowhere near it, or not right beside it while they have edges
    stronger than any there. names: a number per pixel for the garment that lies there; what is a common colour of that garment elsewhere is no
    new thing. share: how much of the place has a colour that is not right beside it, to choose between drawings."""
    u, none = scale(figure | place), np.zeros_like(place)
    core = place & figure & ~near(~figure, 2 * u)
    if core.sum() < 150 * u * u or beside.sum() < 200 * u * u:
        return none, 0.
    a, b, way = lab(before), lab(after), np.array([.5, 1.3, 1.3], "float32")

    def edge(c, m):
        light = within(c[..., 0], m, 1.2 * u)
        g = np.hypot(cv2.Sobel(light, cv2.CV_32F, 1, 0), cv2.Sobel(light, cv2.CV_32F, 0, 1)) / 8 * u
        return cv2.GaussianBlur(np.where(nd.binary_erosion(m, iterations=max(1, round(3 * u))), g, 0).astype("float32"), (0, 0), 2.5 * u)
    now, was, hard, had = within(b, figure, 1.6 * u) * way, within(a, beside, 1.6 * u) * way, edge(b, figure), edge(a, beside)
    away, tile, step = nd.distance_transform_edt(~beside), max(8, round(24 * u)), max(1, round(3 * u))
    ry, rx = (v[::step, ::step][beside[::step, ::step]] for v in np.mgrid[:place.shape[0], :place.shape[1]])
    close, wide, sharp = none.copy(), none.copy(), none.copy()
    for y in range(0, place.shape[0], tile):
        for x in range(0, place.shape[1], tile):
            box = np.s_[y:y + tile, x:x + tile]
            if not core[box].any():
                continue
            q = np.argwhere(core[box]) + (y, x)
            mid = q.mean(0)
            r, far = away[q[:, 0], q[:, 1]].mean(), np.hypot(ry - mid[0], rx - mid[1])
            for reach, out in ((14, close), (45, wide)):
                by = far <= r + reach * u
                if by.sum() < 30:
                    continue
                k = max(3, int(.02 * by.sum()))
                out[q[:, 0], q[:, 1]] = cKDTree(was[ry[by], rx[by]]).query(now[q[:, 0], q[:, 1]], k=[k])[0][:, 0] > COLOUR
                if out is close:
                    sharp[q[:, 0], q[:, 1]] = hard[q[:, 0], q[:, 1]] > 1.35 * max(.8, np.percentile(had[ry[by], rx[by]], 96))
    for g in np.unique(names[near(core & (close | wide), 12 * u)]) if names is not None else ():
        cloth = was[beside & (names == g)]
        if g and len(cloth) > 400 * u * u:
            some = cloth[::max(1, len(cloth) // 6000)]
            q = np.argwhere(core & (close | wide) & near(names == g, 12 * u))      # where two garments meet either may be seen
            if not len(q):
                continue
            known = cKDTree(some).query(now[q[:, 0], q[:, 1]], k=[max(3, int(.02 * len(some)))])[0][:, 0] <= COLOUR
            for out in (close, wide):
                out[q[known, 0], q[known, 1]] = False
    grow = max(1, round(3 * u))
    lb, k = nd.label(nd.binary_closing(np.pad(close | wide | sharp, 9), iterations=grow)[9:-9, 9:-9] & core)
    out = none.copy()
    for i, box in enumerate(nd.find_objects(lb), 1):
        one = lb[box] == i
        n = one.sum()
        if n > max(.01 * core.sum(), 100 * u * u) and ((wide[box] & one).sum() > .25 * n or (close[box] & one).sum() > .15 * n and (sharp[box] & one).sum() > .15 * n):
            out[box] |= one
    return out, float((close | wide).sum() / core.sum())


def calm(pic, hole, cloth, names=None, pattern=False):
    """(picture, filled): the hole filled spot by spot with the plain cloth right round it, the commonest colour there, softly from side to side.
    A spot whose cloth has a pattern stays as it is. names: a number per pixel for the garment seen there; a spot takes only from its own.
    pattern: the hole is cloth with an ornament on it, so its own broad light and shade stays and only the ornament goes"""
    u = scale(cloth | hole)
    c, out, filled = lab(pic), pic.astype("float32").copy(), np.zeros_like(hole)
    soft, light = within(c, cloth & ~hole, 1.6 * u) * np.array([.5, 1.3, 1.3], "float32"), c[..., 0] - within(c[..., 0], cloth & ~hole, 2.5 * u)
    lb, k = nd.label(hole)
    for i in range(1, k + 1):
        one = lb == i
        own = np.bincount(names[one])[1:] if names is not None else np.zeros(0)
        mine = cloth & ~hole & (names == 1 + own.argmax()) if own.any() else cloth & ~hole
        good = mid = most = None
        for reach, least in ((12, .4), (25, .4), (40, .2)) if pattern else ((40, .2),):      # the nearest cloth first: further out lies the shade of the side
            ring = mine & near(one, reach * u)
            if ring.sum() < 200 * u * u:
                continue
            cv2.setRNGSeed(1)
            _, _, mid = cv2.kmeans(soft[ring].astype("float32"), 4, None, (3, 30, .1), 3, cv2.KMEANS_PP_CENTERS)
            share, most = max(((np.linalg.norm(soft[ring] - m, axis=-1) < COLOUR).mean(), j) for j, m in enumerate(mid))
            off = np.abs(soft - mid[most])                             # light and shade of the same cloth, so that the fill keeps its roundness
            like = (off[..., 0] < 1.2 * COLOUR) & (np.hypot(off[..., 1], off[..., 2]) < .8 * COLOUR) if pattern else np.linalg.norm(off, axis=-1) < COLOUR
            some = nd.binary_erosion(ring & like, iterations=max(1, round(1.5 * u)))
            if share >= least and some.sum() >= 80 * u * u and 1.48 * np.median(np.abs(light[some])) <= 2.2:
                good = some
                break
        if good is None:
            continue
        left, fill = one.copy(), pic.astype("float32").copy()
        for s in (6 * u, 12 * u, 24 * u, 50 * u):
            some = left & (cv2.GaussianBlur(good.astype("float32"), (0, 0), s) > (.1 if s < 50 * u or not pattern else 2e-3))
            fill[some] = within(fill, good, s)[some]
            left &= ~some
        if not left.any():
            fill = within(fill, one | good, 5 * u)                   # no steps between near and far
            if pattern:
                tone, own = lab(fill), within(c[..., 0], one | mine, 8 * u)
                tone[..., 0] = np.where(one, np.clip(own, tone[..., 0] - 3, tone[..., 0] + 3), tone[..., 0])
                rim = mine & near(one, 4 * u) & (np.hypot(*np.moveaxis(c[..., 1:] - mid[most][1:] / 1.3, -1, 0)) < COLOUR) & (np.abs(c[..., 0] - tone[..., 0]) < COLOUR)
                if rim.any():                                        # what differs at the edge runs out softly inwards: no outline of the hole
                    tone += within(c - tone, rim, 5 * u) * np.exp(-nd.distance_transform_edt(one) / (12 * u))[..., None]
                fill = cv2.cvtColor(tone.astype("float32"), cv2.COLOR_LAB2RGB) * 255
            out[one], filled[one] = fill[one], True
    edge = np.clip(cv2.GaussianBlur(filled.astype("float32"), (0, 0), max(.6, 1.2 * u)) * 2 - .5, 0, 1)[..., None] * cloth[..., None]
    base = np.where(filled[..., None], out, pic)
    return np.where(filled[..., None], base, base * (1 - edge) + cv2.GaussianBlur(base, (0, 0), 2 * u) * edge), filled


def blend_peeled_boundary(fresh, sheet, peeled, exposed, outer, reach=16.):
    """Blend a registered removal seam inside the newly revealed cloth: its colour is led to that of the cloth that was seen all along, fading over reach pixels.
    fresh, sheet: the pictures of the new and of the old cloth; peeled, exposed: where each lies; outer: what covered the new cloth. Made for item_isolate, for RGB here"""
    if not (peeled.any() and exposed.any() and outer.any()):
        return fresh
    far, nearest = cv2.distanceTransformWithLabels((~exposed).astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    join = peeled & (cv2.dilate(outer.astype("uint8"), np.ones((9, 9), np.uint8)) > 0) & (far <= reach)
    if not join.any():
        return fresh
    a, b = lab(np.asarray(fresh)), lab(np.asarray(sheet))
    under, over = within(a, peeled, 2.5), within(b, exposed, 2.5)
    step = np.clip(over[exposed][nearest[join] - 1] - under[join], (-44, -12, -12), (44, 12, 12))
    a[join] += step * (np.clip(1 - (far[join] - 1) / reach, 0, 1) ** 1.3)[:, None]
    out = np.asarray(fresh).astype("float32").copy()
    out[join] = (cv2.cvtColor(a, cv2.COLOR_LAB2RGB) * 255)[join]
    return out


def hem_rows(pic, garment, old, new=None, u=None):
    """where an old hem still shows in a garment that runs on over it: (columns, row of the step or line, how strong it is there).
    new: where the picture was drawn anew, its lower edge is the join; without it the edge of the label counts, and the way from there to the drawn edge is the same along the whole hem.
    u: the scale of the whole figure"""
    u, light = u or scale(garment), lab(np.asarray(pic))[..., 0]
    gap, wide, away = max(2, round(2 * u)), max(5, round(9 * u)), round(20 * u)
    sure, spread = garment.astype("float32"), dict(ksize=(0, 0), sigmaX=max(1., 3 * u), sigmaY=.6)
    soft = cv2.GaussianBlur(light * sure, **spread) / np.maximum(cv2.GaussianBlur(sure, **spread), 1e-3)
    total = np.vstack([np.zeros((1, soft.shape[1])), np.cumsum(soft, 0)])
    way = np.arange(-away, away + 1)
    cols = np.flatnonzero(old.any(0) & garment.any(0))
    tops = old.argmax(0)[cols]
    keep = (tops > away + wide) & (tops + away + wide < len(light))
    cols, tops = cols[keep], tops[keep]
    if new is not None and len(cols):
        y = tops[:, None] + np.arange(-away, round(1.5 * away) + 1)[None]
        there = new[np.clip(y, 0, len(light) - 1), cols[:, None]]
        ends = np.where(there.any(1), y[:, 0] + there.shape[1] - 1 - there[:, ::-1].argmax(1), tops)
        tops = np.clip(nd.median_filter(ends, max(3, 2 * round(4 * u) + 1), mode="nearest"), away + wide, len(light) - away - wide - 1)
    if len(cols) < 20 * u:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    y, x = tops[:, None] + way[None], np.broadcast_to(cols[:, None], (len(cols), len(way)))
    good = garment[y - wide, x] & garment[y, x] & garment[y + wide, x]
    up, down = (total[y - gap, x] - total[y - wide, x]) / (wide - gap), (total[y + wide, x] - total[y + gap, x]) / (wide - gap)
    here = soft[y, x]
    power = np.maximum(abs(up - down), np.maximum(here - np.maximum(up, down), np.minimum(up, down) - here)) * good
    if new is not None:
        power = power * (abs(way) <= 7 * u)
    judged = good.mean(1) > .6
    if judged.sum() < 20 * u:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    cols, tops, power = cols[judged], tops[judged], power[judged]
    line = np.convolve(np.minimum(power, 20).mean(0), np.ones(2 * gap + 1), "same")
    near_ = abs(way - way[line.argmax()]) <= 5 * u
    k = np.where(near_, power, -1).argmax(1)
    return cols, tops + way[k], power[np.arange(len(k)), k]


def hem_seen(pic, garment, old, new=None, u=None):
    """share of an old hem line where it still shows in a garment that runs on over it: another tone above than below, or a line between them.
    garment: all of it now, old: the part that was seen before"""
    cols, _, much = hem_rows(pic, garment, old, new, u)
    return round(float((much > 9).mean()), 3) if len(cols) else 0.


def edge_seen(pic, places, figure, u=None):
    """the longest unbroken cut along the edges of the redrawn places, as a share of the figure's height: inside one cloth another shade on this side than on that, or a line between them.
    Shade that changes just as much beside the edge is a fold or the light. Another hue, or light against dark, is the edge of another thing and is not judged"""
    u, v = u or scale(figure), lab(np.asarray(pic))
    most = 0.
    deep = lambda m: precise_distance(~np.pad(m, 1))[1:-1, 1:-1]
    for place in places:
        way = np.where(place, -deep(place), deep(~place))            # below 0 inside, above 0 outside
        rim = (abs(way) <= 1.5) & figure & ~near(~figure, 5 * u)
        if rim.sum() < 60 * u:
            continue

        def mean(a, b):
            m = ((way > a * u) & (way <= b * u) & figure).astype("float32")
            s = (3 if max(abs(a), abs(b)) < 9 else 7) * u
            w = cv2.GaussianBlur(m, (0, 0), s)
            return cv2.GaussianBlur(v * m[..., None], (0, 0), s) / np.maximum(w, 1e-4)[..., None], w > .02
        rings = {k: mean(*k) for k in ((-14, -9), (-8, -2), (2, 8), (9, 14), (-1.5, 1.5))}
        ok = rim & np.all([r[1] for r in rings.values()], 0)
        far_in, inside, outside, far_out, line = (rings[k][0] for k in rings)
        step = outside - inside
        ok &= (abs(step[..., 0]) < 42) & (np.hypot(step[..., 1], step[..., 2]) < 10)
        slope = np.maximum(abs(inside - far_in), abs(far_out - outside))[..., 0]
        top, low = np.maximum(inside, outside)[..., 0], np.minimum(inside, outside)[..., 0]
        cut = (abs(step[..., 0]) - slope > 4) | (np.maximum(line[..., 0] - top, low - line[..., 0]) > 3)
        lb, k = nd.label(near(ok & cut, 1.5 * u))                    # a fold that crosses it is short, an old hem goes on and on
        for at in nd.find_objects(lb):
            most = max(most, np.hypot(*(s.stop - s.start for s in at)))
    return round(float(most) / (TALL * u), 3)


def level_hem(pic, garment, old, reach, new=None, u=None):
    """pic with an old hem led away inside the garment that runs on over it: the new cloth above takes the tone of the old cloth below over reach pixels, and the line between them goes"""
    pic = np.asarray(pic)
    cols, rows, much = hem_rows(pic, garment, old, new, u)
    if not (much > 5).any():
        return pic
    u, wide_ = u or scale(garment), pic.shape[1]
    along = lambda v, s: cv2.GaussianBlur(np.asarray(v, "float32").reshape(1, -1), (2 * round(3 * s) + 1, 1), sigmaX=s, borderType=cv2.BORDER_CONSTANT)[0]
    at, power = np.zeros(wide_), np.zeros(wide_)
    at[cols], power[cols] = rows, np.clip(much / 9, 0, 1)
    held = along(np.isin(np.arange(wide_), cols), 4 * u)
    row, has = along(at, 4 * u) / np.maximum(held, 1e-3), held > .3
    y = np.arange(len(pic))[:, None]
    above, below = garment & has & (y < row[None] - 2 * u), garment & has & (y > row[None] + 2 * u)
    out = np.asarray(blend_peeled_boundary(pic, pic, above, below, garment, reach)).astype("float32")
    sure = above.astype("float32")                                  # sideways the change runs softly: no upright edge where a fold crosses the hem
    blurred = lambda v: cv2.GaussianBlur(v, (0, 0), sigmaX=8 * u, sigmaY=1.)
    change = blurred((out - pic) * sure[..., None]) / np.maximum(blurred(sure), 1e-3)[..., None]
    out = np.where(above[..., None], pic + change, pic).astype("float32")
    edge = 5 * u
    a, b = (np.clip(f(row + d), 0, len(pic) - 1).astype(int) for f, d in ((np.floor, -edge - 1), (np.ceil, edge + 1)))
    x = np.arange(wide_)
    band = garment & has & (abs(y - row[None]) <= edge) & (garment[a, x] & garment[b, x])[None]
    t = np.clip((y - a[None]) / np.maximum(b - a, 1)[None], 0, 1)[..., None]
    w = np.clip(along(power, 4 * u) / np.maximum(held, 1e-3), 0, 1)[None, :, None]
    led = out[a, x][None] * (1 - t) + out[b, x][None] * t
    return np.where(band[..., None], out * (1 - w) + led * w, out).clip(0, 255)


def joined(v, hole, rim, frm, names, hold=2e-3):
    """hole filled so that its steps are those of the copied places and its edge is the rim: no seam and no spot of other light.
    frm: for every pixel the place it was copied from; hold: how much the copied colour itself counts.
    Two things that meet there (names) keep their edge."""
    n, at = int(hole.sum()), np.full(hole.shape, -1)
    at[hole] = np.arange(n)
    y, x = np.nonzero(hole)
    want, many, rows, cols = hold * v[hole].astype("float64"), np.full(n, hold), [], []
    copy = v[frm[..., 0], frm[..., 1]]
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        q = np.clip(y + dy, 0, hole.shape[0] - 1), np.clip(x + dx, 0, hole.shape[1] - 1)
        same = names[q] == names[y, x]
        inner, edge = hole[q] & same, rim[q] & ~hole[q] & same
        a, b = frm[y, x], frm[q]
        step = v[a[:, 0], a[:, 1]] - v[np.clip(a[:, 0] + dy, 0, len(v) - 1), np.clip(a[:, 1] + dx, 0, v.shape[1] - 1)]
        other = v[np.clip(b[:, 0] - dy, 0, len(v) - 1), np.clip(b[:, 1] - dx, 0, v.shape[1] - 1)] - copy[q]
        step = np.where(inner[:, None], (step + other) / 2, step)
        some = inner | edge
        many += some
        want[some] += step[some]
        want[edge] += v[q][edge]
        rows.append(np.flatnonzero(inner))
        cols.append(at[q][inner])
    i, k = np.concatenate(rows), np.concatenate(cols)
    solve = linalg.factorized(sparse.csc_matrix((np.concatenate([many, -np.ones(len(i))]), (np.concatenate([np.arange(n), i]), np.concatenate([np.arange(n), k])))))
    out = v.copy()
    out[hole] = np.stack([solve(want[:, j]) for j in range(3)], 1)
    return out


def whose(names, seen, hole, u):
    """names with every pixel of the hole given to the thing that is seen most round it, the nearest first"""
    out, left = np.where(seen, names, 0), hole.copy()
    for s in (8 * u, 16 * u, 32 * u, 64 * u, 200 * u):
        if not left.any():
            break
        votes = {q: cv2.GaussianBlur((seen & (names == q)).astype("float32"), (0, 0), s) for q in np.unique(names[seen])}
        keys = list(votes)
        votes = np.stack([votes[q] for q in keys])
        sure = left & (votes.sum(0) > .05)
        out[sure] = np.array(keys)[votes.argmax(0)][sure]
        left &= ~sure
    return out


def go_on(pic, hole, beside, names=None, reach=.16, many=7000):
    """The hole filled by letting the surface beside it run on: patch after patch, from the rim inwards, lines first, each one a copy of the
    seen place that fits best to what is there already. Nothing is averaged, so a pattern stays sharp.
    beside: where may be copied from; names: a number per pixel for the thing seen there, every spot goes on with the thing that lies nearest"""
    beside = beside & ~hole
    if not hole.any():
        return pic.copy()
    u = scale(beside | hole)
    r = max(3, round(8 * u))
    ys, xs = np.nonzero(near(hole, reach * TALL * u + r))
    box = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    out, todo, src = pic.copy(), np.pad(hole[box], r), np.pad(beside[box], r)
    v = np.pad(pic[box], ((r, r), (r, r), (0, 0)), mode="edge").astype("float32")
    c = lab(v)
    names = np.zeros(src.shape, int) if names is None else np.pad(names[box], r)
    names = whose(names, src, todo, u)
    whole = nd.minimum_filter(src, 2 * r + 1)
    at = np.argwhere(whole & near(todo, reach * TALL * u))
    if len(at) < 200:
        at = np.argwhere(whole)
    if len(at) < 50:
        raise ValueError("nothing lies beside the hole that could run on")
    at = at[np.random.default_rng(0).choice(len(at), min(len(at), many), False)]
    d = np.arange(-r, r + 1)
    here = lambda y, x: np.s_[y - r:y + r + 1, x - r:x + r + 1]
    seen = np.stack([c[at[:, 0, None, None] + d[:, None], at[:, 1, None, None] + d, i] for i in range(3)], -1).reshape(len(at), -1)
    square = seen * seen
    frm = np.stack(np.mgrid[:src.shape[0], :src.shape[1]], -1)
    # the colour to be expected at a spot: that of the surfaces round it, the nearer the more
    guess = np.zeros_like(c)
    for q in np.unique(names[todo]):
        there, open_ = src & (names == q), names == q
        for s in (6 * u, 14 * u, 30 * u, 60 * u, 200 * u):
            some = open_ & (cv2.GaussianBlur(there.astype("float32"), (0, 0), s) > .1)
            guess[some] = within(c, there, s)[some]
            open_ &= ~some
    # drawn lines and ornaments are no surface: of each thing the plainer places are copied first
    rough = np.log2(seen.reshape(len(seen), -1, 3)[..., 0].std(1) + 1.5)
    tint, own = within(c, src, .5 * r)[at[:, 0], at[:, 1]], names[at[:, 0], at[:, 1]]
    for q in np.unique(own):
        rough[own == q] -= np.percentile(rough[own == q], 60)
    rough = 120 * np.maximum(rough, 0) ** 2
    sure, known = src.astype("float32"), src.copy()                  # only the surface itself says how it goes on, no kept thing beside it
    disc = np.exp(-(d[:, None] ** 2 + d ** 2) / (2 * (.7 * r) ** 2)).astype("float32")
    while todo.any():
        big = np.s_[max(0, np.flatnonzero(todo.any(1))[0] - r):np.flatnonzero(todo.any(1))[-1] + r + 1, max(0, np.flatnonzero(todo.any(0))[0] - r):np.flatnonzero(todo.any(0))[-1] + r + 1]
        k = known[big].astype("float32")
        amount = cv2.blur(sure[big] * k, (2 * r + 1,) * 2)
        light = c[big][..., 0]
        line = np.abs(cv2.blur(np.where(known[big], np.hypot(cv2.Sobel(light, cv2.CV_32F, 1, 0), cv2.Sobel(light, cv2.CV_32F, 0, 1)), 0) * cv2.erode(k, np.ones((3, 3))), (r, r)))
        rank = np.where(todo[big], amount * (1 + line / 60) + 1e-6 * (amount > 0), -1)
        # several far apart at once: they do not touch each other
        for _ in range(24):
            y, x = np.unravel_index(rank.argmax(), rank.shape)
            if rank[y, x] < 0:
                break
            rank[max(0, y - 2 * r):y + 2 * r + 1, max(0, x - 2 * r):x + 2 * r + 1] = -1
            y, x = y + big[0].start, x + big[1].start
            now = here(y, x)
            w = np.repeat((known[now] * disc)[..., None], 3, -1)
            if w.sum() < 1e-3:                                       # an island without a rim: the nearest seen place
                n = int(np.hypot(*(at - (y, x)).T).argmin())
            else:
                far = square @ w.ravel() - 2 * (seen @ (w * c[now]).ravel()) + float((w * c[now] ** 2).sum())
                n = int((far * 3 / w.sum() + .4 * ((tint - guess[y, x]) ** 2).sum(-1) + rough + 1e4 * (own != names[y, x]) + 40 * (np.hypot(*(at - (y, x)).T) / (reach * TALL * u)) ** 2).argmin())
            new = todo[now]
            v[now][new] = v[here(*at[n])][new]
            frm[now][new] = (at[n] + np.stack(np.mgrid[-r:r + 1, -r:r + 1], -1))[new]
            c[now][new] = seen[n].reshape(2 * r + 1, 2 * r + 1, 3)[new]
            sure[now] = np.where(new, max(.05, float((sure[now] * known[now]).mean())), sure[now])
            known[now] |= new
            todo[now] = False
    whole = np.pad(hole[box], r)
    v = joined(v, whole, np.pad(beside[box], r), frm, names)
    out = out.astype("float32")
    out[box][hole[box]] = v[r:-r, r:-r][hole[box]]
    return out.clip(0, 255)
