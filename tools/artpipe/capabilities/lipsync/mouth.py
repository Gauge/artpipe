"""Draw speaking mouths into a picture: the picture's own lips part, and the inside is painted in colours taken from the face.

`place` is a face of `face_find` in pixels: mouth centre, angle and width, nose, chin and eye distance. Everything is
worked out in mouth coordinates: u runs along the lips, v from the lips to the chin, both in pixels of the picture."""
import math

# Opening as a share of the mouth's width, width of the opening, then what shows inside. Rhubarb's letters.
SHAPES = {"A": (0, 1, ""), "B": (.15, 1, "teeth"), "C": (.32, 1, "upper"), "D": (.55, 1, "upper tongue"), "E": (.36, .74, ""),
          "F": (.24, .46, ""), "G": (.14, .9, "upper"), "H": (.34, .95, "upper raised"), "X": (0, 1, "")}
UPPER = .25             # share of the opening that lifts the upper lip
NARROW, WIDE = .42, 1.1     # an opening is at least and at most this many eye distances wide
FLAT_SKIN = 2.2         # spread of skin lightness in small spots up to which a picture counts as flat colour


def _lab(rgb):
    import cv2
    import numpy as np
    return cv2.cvtColor(np.asarray(rgb, np.float32)[None] / 255 if np.ndim(rgb) == 2 else np.asarray(rgb, np.float32) / 255,
                        cv2.COLOR_RGB2LAB)


def _rgb(lab):
    import cv2
    import numpy as np
    return cv2.cvtColor(np.asarray(lab, np.float32).reshape(1, 1, 3), cv2.COLOR_LAB2RGB).reshape(3) * 255


def axes(place):
    """Unit vectors along the lips and towards the chin."""
    import numpy as np
    t = math.radians(place["angle"])
    return np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])


def coordinates(place, xs, ys):
    along, down = axes(place)
    dx, dy = xs - place["mouth"][0], ys - place["mouth"][1]
    return dx * along[0] + dy * along[1], dx * down[0] + dy * down[1]


def reach(place):
    """Pixels from the lips to the nose and to the chin, along the face's own axis."""
    up = -coordinates(place, *place["nose"])[1] if place.get("nose") else .5 * place["eyes_apart"]
    low = coordinates(place, *place["chin"])[1] if place.get("chin") else .7 * place["eyes_apart"]
    return max(2., up), max(2., low)


def _upright(rgb, place, half_w, up, low, k):
    """The mouth's surroundings turned upright: k samples a pixel. Row up*k is v = 0, column half_w*k is u = 0."""
    import cv2
    import numpy as np
    along, down = axes(place)
    w, h = max(3, round(2 * half_w * k)), max(3, round((up + low) * k))
    m = np.array([[along[0] / k, down[0] / k, place["mouth"][0] - along[0] * half_w - down[0] * up],
                  [along[1] / k, down[1] / k, place["mouth"][1] - along[1] * half_w - down[1] * up]], np.float32)
    return cv2.warpAffine(np.asarray(rgb, np.float32), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def study(rgb, place):
    """Read the mouth that is there and the picture's way of drawing: {"line": lip line, "drawn", "open", colours, ...}."""
    import cv2
    import numpy as np

    up, low = reach(place)
    eyes, width = place["eyes_apart"], place["width"]
    half = .5 * max(width, .5 * eyes) * 1.25
    top, bottom = .8 * up, .72 * low
    sure = place.get("mouth_by") in ("points", "words")     # the finder saw a mouth
    if sure:                                    # room for the corners of a deep smile
        top = max(top, min(.95 * up, .3 * width))
    k = 96 / half
    patch = _upright(rgb, place, half, top, bottom, k)
    lab = _lab(patch)
    h, w = lab.shape[:2]
    mid = round(top * k)
    # Skin: the face's commonest colour round the mouth.
    ring = np.ones((h, w), bool)
    ring[max(0, round(mid - .12 * h)):round(mid + .12 * h), round(.18 * w):round(.82 * w)] = False
    skin = np.median(lab[ring], 0)
    light = np.array([skin[0], 0, 0])
    off = np.linalg.norm((lab - skin) * (1, 1.4, 1.4), axis=2)
    spread = float(np.median(np.abs(cv2.GaussianBlur(lab[..., 0], (0, 0), 1) - cv2.GaussianBlur(lab[..., 0], (0, 0), 6))[ring]))
    # Lip line: the darkest smooth path across the middle, near the place the finder gave.
    a, b = round(.5 * w - .5 * width * k), round(.5 * w + .5 * width * k)
    a, b = max(0, a), min(w, b)
    lum = cv2.GaussianBlur(lab[..., 0], (0, 0), max(1., .012 * w))
    floor = cv2.GaussianBlur(lab[..., 0], (0, 0), max(4., .09 * w))
    dark = floor - lum
    rows = np.arange(h)
    slack = .3 * min(top, bottom) * k if place.get("mouth_by", "caller") in ("points", "words", "beak", "caller") else .55 * min(top, bottom) * k
    if sure:
        slack = max(slack, .2 * width * k)
    cost = -dark + 6 * ((rows - mid)[:, None] / max(1., slack)) ** 2
    path = _path(cost[:, a:b], 1 + round(.02 * w))
    depth = float(np.mean(dark[path, np.arange(a, b)]))
    noise = float(np.median(np.abs(dark[ring]))) * 1.48
    # Of a mouth the finder saw a faint pencil line is enough.
    drawn = depth > (max(1.4, 1.2 * noise) if sure else max(1.6, 2.2 * noise))
    ks = np.linspace(-1, 1, b - a)
    beak = place.get("mouth_by") == "beak"
    if beak:                                    # a beak parts straight across
        drawn, line = True, np.zeros(b - a)
    elif drawn:
        fit = np.polynomial.polynomial.polyfit(ks, path - mid, 4 if width > 24 else 2)
        line = np.polynomial.polynomial.polyval(ks, fit)
    else:
        line = .03 * width * k * (1 - 2 * ks ** 2)           # nothing there: a calm, faintly smiling line
    # An open mouth: a tall patch that is no skin, dark or white, where the lips are.
    zone = np.zeros((h, w), bool)
    zone[max(0, round(mid - .45 * top * k)):round(mid + .62 * bottom * k), a:b] = True
    strange = off > max(16., 5 * spread)
    gap = strange & zone & ((lab[..., 0] < .55 * skin[0]) | ((lab[..., 0] > skin[0] + 8) & (np.abs(lab[..., 1] - skin[1]) > 5)))
    n, label = cv2.connectedComponents(cv2.morphologyEx(gap.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    tall = 0.
    for i in range(1, n):
        ys, xs = np.nonzero(label == i)
        if np.ptp(xs) > .3 * (b - a) and abs(xs.mean() - w / 2) < .3 * (b - a):
            tall = max(tall, float(np.percentile(np.bincount(xs)[np.unique(xs)], 75)) / k)
    if place.get("mouth_by") == "words":        # that finder measures the lips too: only a gap in the picture tells
        opened = not beak and tall > max(.24 * width, .4 * place.get("open", 0))
    else:
        opened = not beak and (place.get("open", 0) > .32 * width or tall > .15 * width and (place.get("open", 0) > .2 * width or "open" not in place))
    if opened:                                  # lips that close anew: a calm line instead of the edge of the hole
        line = .03 * width * k * (1 - 2 * ks ** 2)
    # Colours. A grey drawing stays grey: every red is scaled by the picture's own colour.
    whole = _lab(np.asarray(rgb)[::5, ::5])
    colour = max(float(np.hypot(*skin[1:])), .5 * float(np.percentile(np.hypot(whole[..., 1], whole[..., 2]), 80)))
    chroma = float(np.clip(colour / 14, 0, 1))
    here = lab[np.clip(path, 0, h - 1), np.arange(a, b)]
    if drawn:
        stroke = np.percentile(here, 25, axis=0)
        stroke[1:] = np.median(here[:, 1:], 0)
    else:
        stroke = _stroke(rgb, place, skin)
    stroke = np.array([min(stroke[0], skin[0] - 24), *stroke[1:]]) if skin[0] > 40 else np.array([max(2, skin[0] - 14), *stroke[1:]])
    lips = None
    band = np.zeros((h, w), bool)
    cols = np.arange(a, b)
    centre = np.clip(np.rint(mid + line).astype(int), 0, h - 1)
    lip_h = round(.13 * width * k)
    for d in range(-lip_h, lip_h + 1):
        if abs(d) > max(2, .035 * width * k):
            inner = slice(len(cols) // 5, -len(cols) // 5 or None)
            band[np.clip(centre + d, 0, h - 1)[inner], cols[inner]] = True
    red = np.median(lab[band], 0) if band.any() else skin
    if red[1] - skin[1] > 5 and not opened:
        lips = red
    grey = lab[..., 0][ring]
    if not drawn and not opened:                # the finder guessed its width too: a plain mouth of common size
        k_wide = max(1., .46 * eyes / width)
    else:
        k_wide = 1.
    return {"wide": width * k_wide, "skin": skin, "light": light, "stroke": np.maximum(stroke, (1, -99, -99)), "chroma": chroma, "drawn": bool(drawn), "open": bool(opened),
            "tall": tall, "line": line / k * k_wide, "at": ks * .5 * (b - a) / k * k_wide, "flat": spread < FLAT_SKIN * .3, "spread": spread, "lips": lips,
            "grain": float(np.std(grey - cv2.GaussianBlur(lab[..., 0], (0, 0), 2)[ring])), "depth": depth, "patch": (half, top, bottom, k),
            "stroke_width": max(1.1, min(_thick(dark, path, a) / k, .06 * eyes) if drawn and not opened else .035 * eyes)}


def _path(cost, step):
    """Cheapest path from the left to the right edge; a row changes by at most `step` a column."""
    import numpy as np
    from scipy.ndimage import minimum_filter1d
    h, w = cost.shape
    total = cost.copy()
    for x in range(1, w):
        total[:, x] += minimum_filter1d(total[:, x - 1], 2 * step + 1, mode="constant", cval=1e9) if step > 0 else total[:, x - 1]
    path = np.zeros(w, int)
    path[-1] = int(total[:, -1].argmin())
    for x in range(w - 2, -1, -1):
        y = path[x + 1]
        lo, hi = max(0, y - step), min(h, y + step + 1)
        path[x] = lo + int(total[lo:hi, x].argmin())
    return path


def _thick(dark, path, a):
    import numpy as np
    h = dark.shape[0]
    out = []
    for x, y in enumerate(path):
        col, limit = dark[:, a + x], .5 * dark[y, a + x]
        lo = hi = y
        while lo > 0 and col[lo - 1] > limit:
            lo -= 1
        while hi < h - 1 and col[hi + 1] > limit:
            hi += 1
        out.append(hi - lo + 1)
    return float(np.median(out))


def _stroke(rgb, place, skin):
    """Line colour for a face without a mouth: that of the nose, else a dark tone of the skin."""
    import numpy as np
    dark = np.array([.5 * skin[0], skin[1] + 6 * min(1, np.hypot(*skin[1:]) / 14), skin[2]])
    if not place.get("nose"):
        return dark
    s = .22 * place["eyes_apart"]
    x, y = place["nose"]
    h, w = rgb.shape[:2]
    spot = np.asarray(rgb)[max(0, int(y - s)):min(h, int(y + s) + 1), max(0, int(x - s)):min(w, int(x + s) + 1)]
    if spot.size < 48:
        return dark
    lab = _lab(spot).reshape(-1, 3)
    marks = lab[lab[:, 0] < skin[0] - 14]
    if len(marks) < 6:
        return dark
    tone = np.percentile(marks, 30, axis=0)
    return np.array([min(tone[0], .72 * skin[0]), *np.median(marks[:, 1:], 0)])


def rest(rgb, place, seen, *, clean=False):
    """The picture with a closed mouth: untouched when it has one, else an open mouth is taken out or a line is drawn."""
    import cv2
    import numpy as np

    if seen["drawn"] and not seen["open"] and not clean:
        return np.asarray(rgb, np.float32)
    out = np.asarray(rgb, np.float32).copy()
    h, w = out.shape[:2]
    ys, xs = np.mgrid[:h, :w].astype(np.float32)
    u, v = coordinates(place, xs, ys)
    up, low = reach(place)
    wide = place["width"]
    if seen["open"] or clean:
        # Take the old mouth out: skin colour as a smooth surface through the ring around it.
        import scipy.ndimage as ndi
        lab = _lab(out)
        tall_up, tall_low = min(.62 * up, max(.2 * wide, .6 * seen["tall"])), min(.7 * low, max(.26 * wide, seen["tall"], (place.get("open", 0) + .16 * wide) if seen["open"] and not seen["flat"] else 0))
        middle = .5 * (tall_low - tall_up)
        r = np.hypot(u / (.64 * wide), (v - middle) / (.5 * (tall_up + tall_low)))
        ring = (r > 1.0) & (r < 1.4) & (np.linalg.norm(lab - seen["skin"], axis=2) < 26)
        inside = r < 1.3
        if ring.sum() > 24:
            terms = lambda m: np.stack([np.ones(m.sum()), u[m] / wide, v[m] / wide, u[m] * v[m] / wide ** 2, (u[m] / wide) ** 2, (v[m] / wide) ** 2], 1)  # noqa: E731
            fill = np.zeros_like(out)
            weights, *_ = np.linalg.lstsq(terms(ring), out[ring], rcond=None)
            low_c, high_c = np.percentile(out[ring], 5, axis=0), np.percentile(out[ring], 95, axis=0)
            fill[inside] = np.clip(terms(inside) @ weights, low_c, high_c)
        else:
            fill = np.broadcast_to(_rgb(seen["skin"]), out.shape)
        blend = np.clip((1.28 - r) / .2, 0, 1)
        # In flat colours everything joined to the mouth that is no skin goes too: a laugh reaches further than its height tells.
        if seen["flat"]:
            window = (np.abs(u) < .62 * wide) & (v > -.62 * up) & (v < .9 * low)
            other = window & (np.linalg.norm(lab - seen["skin"], axis=2) > max(9., 4 * seen["spread"]))
            label, _ = ndi.label(other)
            core = np.unique(label[(r < .7) & other])
            whole = ndi.binary_fill_holes(np.isin(label, core[core > 0]))
            grown = cv2.GaussianBlur(ndi.binary_dilation(whole, iterations=max(1, round(.045 * wide))).astype(np.float32), (0, 0), max(.6, .015 * wide))
            blend = np.maximum(blend, grown * (window | (np.abs(v) < low)))
            far = (blend > 0) & ~inside
            if far.any() and ring.sum() > 24:
                fill[far] = np.clip(terms(far) @ weights, low_c, high_c)
        else:                                   # shaded skin has no single colour: it closes in from all sides
            fill = _close_over(out, r < 1.3, max(1., .03 * wide), fill)
        if place.get("outline"):                # a head turned aside: nothing is painted past the edge of the face
            face = np.zeros((h, w), np.uint8)
            cv2.fillPoly(face, [np.rint(np.asarray(place["outline"])).astype(np.int32)], 1)
            blend = blend * cv2.GaussianBlur(face.astype(np.float32), (0, 0), max(.6, .015 * wide))
        blend = blend[..., None]
        out = out * (1 - blend) + (fill + _grain(seen, (h, w))) * blend
    line = _line_at(u, seen)
    half = .5 * wide
    t = np.abs(u) / half
    thick = .5 * seen["stroke_width"] * np.clip(1.15 - .6 * t ** 2, .4, 1)
    if seen["lips"] is not None or (seen["open"] and not seen["flat"]):
        tone = seen["lips"] if seen["lips"] is not None else seen["skin"] + np.array([-9, 9, 2]) * (1, seen["chroma"], seen["chroma"])
        full = .085 * wide * np.clip(1 - t ** 2, 0, 1)
        inside = np.where(v < line, v - line + full, line + 1.25 * full - v)
        soft = max(.8, .02 * wide)
        out = _lay(out, _rgb(tone), .75 * np.clip(inside / soft + .5, 0, 1) * (t < 1))
    cover = np.clip(thick + .5 - np.abs(v - line), 0, 1) * np.clip((half - np.abs(u)) + .5, 0, 1)
    if not seen["flat"]:
        cover = cv2.GaussianBlur(cover, (0, 0), max(.6, .012 * wide)) * .9
    return _lay(out, _rgb(seen["stroke"]), cover)


def _close_over(rgb, hole, soft, start):
    """Fill a hole with the smoothest surface that meets the picture all round it (Laplace's equation)."""
    import cv2
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    h, w = hole.shape
    hole = hole.copy()
    hole[[0, -1]] = hole[:, [0, -1]] = False
    ys, xs = np.nonzero(hole)
    if not len(ys):
        return start
    keep = (~hole).astype(np.float32)           # the rim is smoothed, so that no pore or hair is drawn out into a streak
    rim = cv2.GaussianBlur(rgb * keep[..., None], (0, 0), soft) / np.maximum(cv2.GaussianBlur(keep, (0, 0), soft), 1e-3)[..., None]
    number = np.full((h, w), -1)
    number[ys, xs] = np.arange(len(ys))
    rows, cols, known = [], [], np.zeros((len(ys), 3))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        there = number[ys + dy, xs + dx]
        free = there >= 0
        rows.append(np.flatnonzero(free))
        cols.append(there[free])
        known[~free] += rim[ys[~free] + dy, xs[~free] + dx]
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    n = len(ys)
    matrix = coo_matrix((np.r_[np.full(n, 4.), np.full(len(rows), -1.)], (np.r_[np.arange(n), rows], np.r_[np.arange(n), cols])), (n, n)).tocsc()
    out = np.array(start, np.float32)
    out[ys, xs] = np.clip(spsolve(matrix, known), 0, 255)
    return out


def _lay(image, colour, cover):
    return image * (1 - cover[..., None]) + colour * cover[..., None]


def _line_at(u, seen):
    """Height of the lip line at u, held level past the corners."""
    import numpy as np
    return np.interp(u, seen["at"], seen["line"]).astype(np.float32)


def _grain(seen, shape):
    import numpy as np
    if seen["flat"] or seen["grain"] < .4:
        return 0
    return np.random.default_rng(7).normal(0, min(6., 2.2 * seen["grain"]), shape)[..., None]


def mouth_width(place):
    """Width of a speaking mouth: the one in the picture, within what the eyes' distance allows."""
    eyes = place["eyes_apart"]
    return min(max(place["width"], NARROW * eyes), WIDE * eyes, 1.7 * min(sides(place)))


def sides(place):
    """Pixels from the mouth's middle to the edge of the face, along the lips: (left, right)."""
    import cv2
    import numpy as np
    if not place.get("outline"):
        return 1e9, 1e9
    outline = np.asarray(place["outline"], np.float32).reshape(-1, 1, 2)
    along, _ = axes(place)
    out = []
    for way in (-1, 1):
        s, step = 0., max(1., .02 * place["eyes_apart"])
        while s < 4 * place["eyes_apart"] and cv2.pointPolygonTest(outline, tuple(float(v) for v in np.array(place["mouth"]) + way * s * along), False) >= 0:
            s += step
        out.append(max(s, .55 * place["width"]))
    return tuple(out)


def paint(closed, place, seen, shape):
    """One mouth shape as float RGB. `closed` is the picture from `rest`."""
    import cv2
    import numpy as np

    opening, narrow, inside = SHAPES[shape]
    if not opening:
        return closed
    h, w = closed.shape[:2]
    up, low = reach(place)
    wide = mouth_width(place)
    half = .5 * wide * narrow
    tall = min(opening * wide, .62 * low / (1 - UPPER))
    share_up = .4 if narrow < .8 else UPPER     # rounded lips open evenly
    lift, drop = min(share_up * tall, .4 * up), (1 - share_up) * tall
    s = 3                                   # samples a pixel along each side
    x0, x1 = (int(max(0, place["mouth"][0] - 1.6 * wide)), int(min(w, place["mouth"][0] + 1.6 * wide + 1)))
    span = max(up, low) + tall
    y0, y1 = int(max(0, place["mouth"][1] - 1.5 * span)), int(min(h, place["mouth"][1] + 1.5 * span + 1))
    ys, xs = np.mgrid[y0 * s:y1 * s, x0 * s:x1 * s].astype(np.float32)
    xs, ys = (xs + .5) / s - .5, (ys + .5) / s - .5
    u, v = coordinates(place, xs, ys)
    grow = 2 * half / place["width"]            # the lips stretch or purse with the opening
    ease = np.clip(1 - np.abs(v) / (.9 * (np.where(v < 0, up, low) + drop)), 0, 1) ** 1.5
    edge_left, edge_right = sides(place)        # nothing moves beyond the edge of the face
    beyond = np.where(u < 0, edge_left, edge_right) - half
    far = np.clip((np.abs(u) - half) / np.clip(.92 * beyond, 2, .9 * wide), 0, 1)
    pull = 1 + (1 / grow - 1) * ease * (1 - far) ** 2
    u_from = u * pull
    line = _line_at(u_from, seen) * ease
    t = np.clip(np.abs(u) / half, 0, 1)
    top, bottom = lift * np.sqrt(1 - t ** 2.2), drop * (1 - t ** 2.4) ** .62
    rel = v - line
    hole = (rel > -top) & (rel < bottom) & (np.abs(u) < half)
    below = np.clip((rel - bottom) / (.92 * low), 0, 1)
    above = np.clip((-rel - top) / (.85 * up), 0, 1)
    v_from = np.where(rel >= 0, np.maximum(rel - bottom * (1 - below) ** 2, 0), np.minimum(rel + top * (1 - above) ** 2, 0)) + line
    along, down = axes(place)
    mx = place["mouth"][0] + along[0] * u_from + down[0] * v_from
    my = place["mouth"][1] + along[1] * u_from + down[1] * v_from
    # Where nothing moves the picture's own pixels are kept, so no resampling shows.
    still = (np.abs(u_from - u) < .02) & (np.abs(v_from - v) < .02) & ~hole
    moved = cv2.remap(closed.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    moved = np.clip(moved, 0, 255)
    dark, white, tongue = tones(seen)
    depth = np.clip((rel + top) / np.maximum(top + bottom, 1e-3), 0, 1)
    fill = np.broadcast_to(dark, moved.shape).astype(np.float32).copy()
    if not seen["flat"]:
        fill *= (.8 + .35 * depth)[..., None]
    edge = max(.6, .03 * wide)
    if "tongue" in inside or "raised" in inside:
        reach_up = .5 if "raised" in inside else .66
        r = np.hypot(u / (.62 * half), (rel - (.98 if "raised" not in inside else .62) * bottom.max()) / ((1 - reach_up) * (lift + drop) + 1e-3))
        fill = _lay(fill, tongue, np.clip((1 - r) * half * .5 / edge + .5, 0, 1) * (r < 1.4))
    if "teeth" in inside:
        inset = np.minimum(rel + top, bottom - rel)
        fill = _lay(fill, white, np.clip(inset / edge, 0, 1) * np.clip((half * .9 - np.abs(u)) / edge, 0, 1))
        seam = np.clip(1 - np.abs(rel - .3 * (bottom - top)) / max(.5, .012 * wide), 0, 1) * (t < .85)
        fill = _lay(fill, .72 * white + .28 * dark, .7 * seam)
    elif "upper" in inside:
        length = min(.34 * (lift + drop), .11 * wide) if shape != "G" else .75 * (lift + drop)
        length = length * np.sqrt(np.clip(1 - t ** 5, 0, 1))         # the row of teeth runs out at the corners
        fill = _lay(fill, white, np.clip((length - (rel + top)) / edge + .3, 0, 1) * np.clip((half * .96 - np.abs(u)) / edge, 0, 1))
    if not seen["flat"]:                        # the lip throws a shadow on what lies behind it
        shade = np.clip((rel + top) / (.22 * (lift + drop) + 1e-3), 0, 1)
        fill *= (.62 + .38 * shade)[..., None]
        fill = fill + _grain(seen, fill.shape[:2])
    # The rim: the picture's line, or the dark seam where painted lips meet.
    solid = hole.astype(np.uint8)
    away = np.where(hole, cv2.distanceTransform(solid, cv2.DIST_L2, 5), cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)) / s
    rim = np.clip(.5 * seen["stroke_width"] * (1 if seen["flat"] else .8) + .5 - away, 0, 1)
    out = np.where(hole[..., None], np.clip(fill, 0, 255), moved)
    out = _lay(out, _rgb(seen["stroke"]), rim * (1. if seen["flat"] else .55))
    shape_hw = (y1 - y0, x1 - x0)
    area = lambda a: a.reshape(shape_hw[0], s, shape_hw[1], s, -1).mean((1, 3))  # noqa: E731
    share = area((~still | (rim > 0)).astype(np.float32))
    share = np.clip(share * 1.0, 0, 1)
    if not seen["flat"]:
        out = cv2.GaussianBlur(out.astype(np.float32), (0, 0), s * max(.35, min(.9, .008 * wide)))
    result = closed.copy()
    result[y0:y1, x0:x1] = closed[y0:y1, x0:x1] * (1 - share) + area(out.astype(np.float32)) * share
    return result


def tones(seen):
    """Inside of the mouth, teeth and tongue, in the light and the colourfulness of the face."""
    import numpy as np
    skin, c = seen["skin"], seen["chroma"]
    warm = lambda a, b: np.array([0, c * a, c * b])  # noqa: E731
    dark = _rgb(np.array([min(24., .26 * skin[0], 1.1 * seen["stroke"][0] + 4), 0, 0]) + warm(20, 8))
    white = _rgb(np.array([np.clip(skin[0] + 13, 38, 95), 0, 0]) + np.array([0, .2, .3]) * skin)
    if not seen["flat"]:
        white = .9 * white
    tongue = _rgb(np.array([np.clip(.62 * skin[0], 16, 60), 0, 0]) + warm(36, 17))
    return dark, white, tongue


def frames(picture, place, *, clean=False):
    """{shape: RGBA picture} and what was read: {"was": "drawn" | "open" | "none", "flat_colours": bool}."""
    import numpy as np
    from PIL import Image

    source = np.asarray(picture.convert("RGBA"))
    alpha = source[..., 3:].astype(np.float32) / 255
    rgb = source[..., :3].astype(np.float32) * alpha + 248 * (1 - alpha)
    seen = study(rgb, place)
    if clean:                                   # a plain new mouth: no painted lips, a thin line
        seen.update(lips=None, stroke_width=min(seen["stroke_width"], max(1.1, .035 * place["eyes_apart"])))
    place = dict(place, width=seen["wide"])
    closed = rest(rgb, place, seen, clean=clean)
    out = {}
    for shape in SHAPES:
        image = np.rint(np.clip(paint(closed, place, seen, shape), 0, 255)).astype(np.uint8)
        keep = np.abs(image.astype(int) - np.rint(rgb).astype(int)).max(2) == 0
        colour = np.where(keep[..., None], source[..., :3], image)
        out[shape] = Image.fromarray(np.dstack([colour, source[..., 3]]))
    kind = "open" if seen["open"] else "drawn" if seen["drawn"] else "none"
    return out, {"was": kind, "flat_colours": bool(seen["flat"])}
