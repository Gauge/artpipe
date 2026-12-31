"""Sewn parts on a tailored garment: collar, rolled cuffs, button strip, waistband, belt, loops, buttons.

Every part is one of two pieces of cloth led by a line on the garment: `turned` folds over an edge (collar, cuff), `laid`
lies on the cloth (strip, waistband, belt, loop, fly). All sizes are metres and come from the caller, who reads them from
the pictures; `Base.place` turns a pixel into a point on the garment. A part is an open sheet like the garment itself: its
points are the outer side and the thickness goes inwards. Both return the points, the faces and the place they cover on the
garment; `cut_under` ends the garment there, so that no two surfaces share a place."""
import numpy as np

from tailor import Cloth, compact, directed, normals, parts, rims, tidy

AIR = .0005         # between two layers of cloth


class Base:
    """The outer sheet of a garment, to walk on and to measure from."""

    def __init__(self, points, quads, thick, fine=5):
        from scipy.spatial import cKDTree
        self.points, self.quads, self.thick = np.asarray(points, float), quads, thick
        n = normals(self.points, quads)
        u = (np.arange(fine) + .5) / fine
        weights = np.array([[(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b] for a in u for b in u])
        self.at = np.einsum("wk,qkd->wqd", weights, self.points[quads]).reshape(-1, 3)
        self.out = np.einsum("wk,qkd->wqd", weights, n[quads]).reshape(-1, 3)
        self.out /= np.maximum(np.linalg.norm(self.out, axis=1, keepdims=True), 1e-9)
        self.tree = cKDTree(self.at)
        side = np.linalg.norm(self.points[quads[:, 0]] - self.points[quads[:, 1]], axis=1)
        self.fine = float(np.median(side)) / fine

    def lift(self, points):
        """Height of points above the sheet and the way out of it. The further off a point, the wider the piece of cloth that
        counts, so that neither jumps where the sheet has a crease."""
        far, near = self.tree.query(points, k=min(40, len(self.at)))
        width = self.fine + .5 * far[:, :1]
        weight = np.exp((far[:, :1] ** 2 - far ** 2) / (2 * width ** 2))
        weight /= weight.sum(1, keepdims=True)
        n = (self.out[near] * weight[..., None]).sum(1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        return ((points - (self.at[near] * weight[..., None]).sum(1)) * n).sum(1), n

    def raised(self, points, height):
        for _ in range(3):
            now, n = self.lift(points)
            points = points + (height - now)[:, None] * n
        return points

    def walk(self, start, way, lengths):
        """Lines over the sheet from `start`, each straight on. lengths: (rows, columns). Returns (rows, columns, 3)."""
        step = max(self.thick, 1e-4)
        x, way, gone = self.raised(start, 0.), np.array(way, float), np.zeros(len(start))
        rows = []
        for want in lengths:
            while (left := want - gone).max() > 1e-6:
                _, n = self.lift(x)
                way -= (way * n).sum(1, keepdims=True) * n
                way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
                go = np.clip(left, 0, step)
                x = self.raised(x + go[:, None] * way, 0.)
                gone = gone + go
            rows.append(x)
        return np.stack(rows)

    def place(self, cam, pixels):
        """Where the garment is seen at these (column, row) pixels; the nearest place in the picture if it is not there."""
        tris = np.concatenate([self.quads[:, [0, 1, 2]], self.quads[:, [0, 2, 3]]])
        xy, z = cam.pixels(self.points)
        a, b, c = xy[tris].transpose(1, 0, 2)
        twice = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        twice = np.where(np.abs(twice) < 1e-9, 1e-9, twice)
        out = []
        for x, y in np.atleast_2d(np.asarray(pixels, float)):
            v = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (y - a[:, 1]) * (c[:, 0] - a[:, 0])) / twice
            w = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0])) / twice
            share = np.stack([1 - v - w, v, w], 1)
            hit = np.flatnonzero(share.min(1) > -1e-6)
            if len(hit):
                k = hit[(share[hit] * z[tris[hit]]).sum(1).argmax()]
                out.append(share[k] @ self.points[tris[k]])
            else:
                out.append(self.points[np.linalg.norm(xy - [x, y], axis=1).argmin()])
        return np.array(out)


def even(line, count, closed=False):
    """The same line with evenly spaced points."""
    if closed:
        line = np.concatenate([line, line[:1]])
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(0, way[-1], count + 1)[:-1] if closed else np.linspace(0, way[-1], count)
    return np.stack([np.interp(at, way, line[:, k]) for k in range(3)], 1)


def length(line, closed=False):
    d = np.diff(np.concatenate([line, line[:1]]) if closed else line, axis=0)
    return float(np.linalg.norm(d, axis=1).sum())


def smooth(line, wave, closed=False):
    """An even line without waves shorter than `wave` metres; the ends of an open line stay."""
    from scipy.ndimage import gaussian_filter1d
    count = 400
    line = even(line, count, closed)
    sigma = wave / 5 / (length(line, closed) / count)
    if closed:
        return gaussian_filter1d(line, sigma, axis=0, mode="wrap")
    line = np.concatenate([2 * line[0] - line[:0:-1], line, 2 * line[-1] - line[-2::-1]])
    return gaussian_filter1d(line, sigma, axis=0)[count - 1:2 * count - 1]


def edge(points, quads, near, wave=.12, ends=None):
    """The smooth rim of the garment that passes closest to `near`. ends: two points on it; then only the longer way between
    them, and the ways in which the rim goes on after its first and its last point."""
    loop = min((points[r] for r in rims(quads)), key=lambda r: np.linalg.norm(r - near, axis=1).min())
    loop = even(loop, 800, True)
    if ends is None:
        return smooth(loop, wave, True)
    a, b = (int(np.linalg.norm(loop - e, axis=1).argmin()) for e in ends)
    way = np.roll(loop, -a, 0)[:(b - a) % 800 + 1]
    other = np.roll(loop, -b, 0)[:(a - b) % 800 + 1][::-1]
    long, short = sorted((way, other), key=length)[::-1]
    reach = int(np.clip(.04 / max(length(short), 1e-9) * len(short), 1, len(short) - 1))
    return smooth(long, wave), (short[reach] - short[0], short[-1 - reach] - short[-1])


def grid(rows, closed=False):
    """Four-sided faces for (rows, columns, 3) points."""
    r, c = rows.shape[:2]
    k = np.arange(r * c).reshape(r, c)
    if closed:
        k = np.concatenate([k, k[:, :1]], 1)
    return rows.reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)


def outwards(base, points, quads, rows):
    """Turn the faces so that those of the given last rows look away from the garment."""
    last = np.arange(len(points))[-rows:]
    flip = (normals(points, quads)[last] * base.lift(points[last])[1]).sum() < 0
    return points, quads[:, ::-1] if flip else quads


def tangents(line, closed=False):
    t = np.roll(line, -1, 0) - np.roll(line, 1, 0) if closed else np.gradient(line, axis=0)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)


def across(base, line, closed=False, towards=None):
    """The way over the cloth at right angles to a line: into the garment from its rim, or towards a given point or way."""
    n, t = base.lift(line)[1], tangents(line, closed)
    way = np.cross(n, t)
    if towards is None:         # a step into the garment stays above cloth, a step off its rim does not
        step = 4 * base.thick
        sign = np.sign((base.tree.query(line - step * way)[0] - base.tree.query(line + step * way)[0]).sum())
    else:
        sign = np.sign((way * towards).sum())
    return way * sign


def turning(ways, width, line):
    """Round a bend the lines across turn slowly, so that they do not cross within the width of the cloth."""
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(ways, width / 2 / (length(line) / len(line)), axis=0, mode="nearest")


def as_line(value, count):
    """A size as one number, or as pairs (place from 0 to 1, metres) along the line."""
    if np.isscalar(value):
        return np.full(count, float(value))
    place, size = np.array(value, float).T
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(place, size)(np.linspace(0, 1, count))


def along_even(row, wave):
    """A row of points without waves shorter than `wave`. It counts places, not metres, so points that ran back over each
    other come into order again; its ends stay."""
    from scipy.ndimage import gaussian_filter1d
    count = len(row)
    sigma = min(wave / 5 / (np.linalg.norm(row[-1] - row[0]) + length(row)) * 2 * count, count / 6)
    line = np.concatenate([2 * row[0] - row[:0:-1], row, 2 * row[-1] - row[-2::-1]])
    return gaussian_filter1d(line, sigma, axis=0)[count - 1:2 * count - 1]


def spanned(base, top, end, height, count, free, under, n, wave=.15):
    """Stiff cloth from its fold to its free edge: it goes straight over a hollow such as neck and shoulder instead of into
    it, and is lifted only where the garment under it would come through. free: per column, from where on (0 to 1) the
    garment is under it; before that the part's own inner layer `under` is, and n is the way out of it."""
    end = along_even(end, wave)
    v = np.linspace(0, 1, count + 1)[1:, None]
    rows = top * (1 - v[..., None]) + end * v[..., None]
    push = np.clip((v - free) / .15, 0, 1).reshape(-1)
    at = np.clip(v / free, 0, 1) * (len(under) - 1)         # the place of the inner layer below each point
    k, column = np.minimum(at.astype(int), len(under) - 2), np.arange(rows.shape[1])
    below = under[k, column] + (at - k)[..., None] * (under[k + 1, column] - under[k, column])
    height = np.broadcast_to(height, rows.shape[:2]).reshape(-1)
    for left in range(20)[::-1]:        # it evens itself out; its fold, its ends and its free edge hold it
        if left > 2:
            whole = np.concatenate([top[None], rows])
            middle = (whole[:-2, 1:-1] + whole[2:, 1:-1] + whole[1:-1, :-2] + whole[1:-1, 2:]) / 4
            rows[:-1, 1:-1] += .6 * (middle - rows[:-1, 1:-1])
        flat = rows.reshape(-1, 3)
        now, way = base.lift(flat)
        rows = (flat + (push * np.maximum(height - now, 0))[:, None] * way).reshape(rows.shape)
        low = ((below - rows) * n).sum(-1) + 2 * base.thick + AIR
        rows += np.where(v <= free, np.maximum(low, 0), 0)[..., None] * n
    return rows


def turned(base, line, inner, outer, height=None, slant=0., front=None, closed=False, step=.008):
    """Cloth that stands inside the edge, folds over it and comes down outside: a collar, a rolled cuff.
    inner, outer: how far each side reaches down from the fold. height: of the outer layer above the garment.
    slant: how far the outer corners lie back from the ends of the line, for the points of a collar.
    front: the ways the garment's edge goes on after both ends; the inner layer ends along it."""
    thick = base.thick
    count = max(int(round(length(line, closed) / step)), 8)
    height = np.maximum(as_line(thick + AIR if height is None else height, count), thick + AIR)
    line = even(line, count, closed)
    ways = across(base, line, closed)
    inner, outer = as_line(inner, count), as_line(outer, count)
    down = lambda size: np.linspace(0, 1, max(int(round(size.max() / step)), 2) + 1)[1:, None] * size      # noqa: E731
    top, n = line, base.lift(line)[1]
    if closed:
        top = base.raised(line, 0.)
        n = base.lift(top)[1]
    else:                       # the fold is a line of its own: the rim of the garment may bulge beside it
        t, ways = tangents(line), turning(ways, outer.mean(), line)
        n = turning(n, .12, line)
        n -= (n * t).sum(1, keepdims=True) * t
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        ways -= (ways * t).sum(1, keepdims=True) * t
    lead = ways.copy()
    if front is not None:
        near = np.linspace(-1, 1, count)
        share = np.clip(1 - (1 - np.abs(near)) * length(line) / 2 / .04, 0, 1)[:, None]
        go = np.where(near[:, None] < 0, *(np.asarray(f, float) / np.linalg.norm(f) for f in front))
        go -= (go * n).sum(1, keepdims=True) * n
        lead = ways * (1 - share) + go * share
    inside = base.walk(line, lead, down(inner))
    flat = lambda rows, h: base.raised(rows.reshape(-1, 3), np.broadcast_to(h, rows.shape[:2]).reshape(-1)).reshape(rows.shape)      # noqa: E731
    middle, half = (height - thick)[:, None] / 2, (height + thick)[:, None] / 2
    down_from_fold = np.cross(n, np.cross(ways, n))
    down_from_fold /= np.linalg.norm(down_from_fold, axis=1, keepdims=True)
    fold = np.stack([top + (middle - half * np.cos(a)) * n - half * np.sin(a) * down_from_fold for a in np.linspace(0, np.pi, 6)])
    if np.any(slant):
        place = np.linspace(-1, 1, count)
        lean = np.sign(place) * np.abs(place) ** 6 * slant / np.maximum(outer, 1e-6)
        ways = ways - lean[:, None] * tangents(line)
    outside = flat(base.walk(line, ways, down(outer)), height)
    cover = np.concatenate([base.raised(line, 0.)[None], inside])
    if not closed:
        v = np.linspace(0, 1, len(inside) + 1)[:, None, None]
        seam = flat(along_even(inside[-1], .15)[None], 0.)
        cover = flat(cover[:1] * (1 - v) + seam * v, 0.)
        inside = fold[0] * (1 - v[1:]) + flat(seam, -thick) * v[1:]
        outside = spanned(base, fold[-1], outside[-1], height, len(outside), np.clip(inner / outer, 0, .9),
                          np.concatenate([fold[:1], inside]), n)
    else:
        inside = flat(inside, -thick)
    rows = np.concatenate([inside[::-1], fold, outside])
    points, quads = grid(rows, closed)
    return (*outwards(base, points, quads, count), cover)


def laid(base, line, width, height=None, start=0., towards=None, closed=False, step=.008, blunt=None, lead=None):
    """Cloth that lies on the garment from a line across to `width`. height: of its outer side, one number or per place on the
    line. blunt: metres at the end of the line over which a rounded end closes. lead: the way its first end runs, if not square."""
    height = base.thick + AIR if height is None else height
    size = min(step, width / 2)
    count = max(int(round(length(line, closed) / step)), 3)
    line = even(line, count, closed)
    count = len(line)
    ways = across(base, line, closed, towards)
    if not closed:
        ways = turning(ways, width, line)
    if lead is not None:
        part = np.clip(1 - np.linspace(0, 1, count) * length(line) / (2 * width), 0, 1)[:, None] ** 2
        ways = ways * (1 - part) + np.asarray(lead, float) / np.linalg.norm(lead) * part
    share = np.linspace(0, 1, max(int(round(width / size)), 2) + 1)[:, None]
    broad = np.full(count, float(width))
    if blunt:
        left = length(line) * (1 - np.linspace(0, 1, count))
        broad *= np.sqrt(np.clip(1 - (1 - np.clip(left / blunt, 0, 1)) ** 2, .03, 1))
    rows = base.walk(line, ways, start + share * broad)
    lift = np.broadcast_to(as_line(height, count), rows.shape[:2]).reshape(-1)
    points, quads = grid(base.raised(rows.reshape(-1, 3), lift).reshape(rows.shape), closed)
    return (*outwards(base, points, quads, len(points)), rows)


def hang(points, quads, near, wanted, top, room=None, gap=0., rounds=6):
    """Bring a lower edge to its drawn place, as the hem of a trouser leg over a shoe. The edge nearest to `near` goes to
    wanted(its points); the cloth between the height `top` and the edge follows evenly. room: what the cloth rests on."""
    points = points.astype(float).copy()
    loop = min(rims(quads), key=lambda r: np.linalg.norm(points[r].mean(0) - near))
    low = quads[(points[quads][:, :, 1] < top).all(1)]
    label = parts(low)
    mine = np.unique(low[label == label[np.isin(low, loop).any(1)][0]])
    move = wanted(points[loop]) - points[loop]
    centre = points[loop].mean(0)
    turn = lambda p: np.arctan2(p[:, 2] - centre[2], p[:, 0] - centre[0])
    order = np.argsort(turn(points[loop]))
    around = lambda values: np.stack([np.interp(turn(points[mine]), turn(points[loop])[order], v, period=2 * np.pi) for v in values.T[:, order]], 1)
    share = np.clip((top - points[mine, 1]) / np.maximum(top - around(points[loop][:, 1:2])[:, 0], 1e-6), 0, 1)
    points[mine] += around(move) * (share ** 2 * (3 - 2 * share))[:, None]
    wanted_line = points[loop].copy()
    if room is None:
        return points
    lap = Cloth(points, quads).lap
    soft = np.zeros(len(points))
    soft[mine] = np.clip(4 * share - 2, 0, 1)
    soft[loop] = 0
    rest = mine[share > .5]         # higher up nothing touches what is worn below
    for _ in range(rounds):
        points = points - .5 * soft[:, None] * (lap @ points)
        points[rest] = room.clear(points[rest], gap)
        push = points[loop] - wanted_line               # where the edge has to give way it does so as one smooth line
        for _ in range(10):
            push = .5 * push + .25 * (np.roll(push, 1, 0) + np.roll(push, -1, 0))
        points[loop] = wanted_line + push
    points[rest] = room.clear(points[rest], gap)
    return points


def button(base, place, wide, high=None, over=0.):
    """A small round closed solid on the cloth. over: height of the cloth it is sewn to."""
    high = wide / 5 if high is None else high
    n = base.lift(place[None])[1][0]
    centre = base.raised(place[None], over)[0]
    a = np.cross(n, [0, 1, 0] if abs(n[1]) < .9 else [1, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    u = np.linspace(-1, 1, 7)
    x, y = (v.reshape(-1) for v in np.meshgrid(u, u, indexing="ij"))
    x, y = x * np.sqrt(1 - y ** 2 / 2), y * np.sqrt(1 - x ** 2 / 2)      # a square net pressed into a round
    flat = (x[:, None] * a + y[:, None] * b) * wide / 2
    far = np.hypot(x, y)
    top = high * (1 - .35 * far ** 4 - .25 * np.exp(-(far / .35) ** 2))   # a rim, and a dip where the thread goes
    k = np.arange(49).reshape(7, 7)
    face = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
    ring = np.r_[k[:-1, 0], k[-1, :-1], k[:0:-1, -1], k[0, :0:-1]]
    points = np.concatenate([centre + flat + top[:, None] * n, centre + flat])
    side = np.stack([ring, np.roll(ring, -1), np.roll(ring, -1) + 49, ring + 49], 1)
    if (np.cross(points[face[14, 2]] - points[face[14, 0]], points[face[14, 3]] - points[face[14, 1]]) @ n) < 0:
        face, side = face[:, ::-1], side[:, ::-1]
    solid = np.concatenate([face, face[:, ::-1] + 49, side[:, ::-1]])
    return points, solid


def cut_by(points, quads, field, corners=(), rounds=2):
    """End the garment where a field is zero; cloth where it is above zero goes. field(points) gives the metres past the new
    end and the way that leads further out. corners: places the new end must pass through."""
    base, points = Base(points, quads, .003), points.copy()
    size = np.median(np.linalg.norm(points[quads[:, 0]] - points[quads[:, 1]], axis=1))
    old = np.zeros(len(points), bool)
    old[np.concatenate(rims(quads))] = True
    for _ in range(rounds):         # bring a row of points to the new end, then cut along it
        f, way = field(points)
        near = np.abs(f) < .55 * size
        points[near] -= f[near, None] * way[near]
    f, _ = field(points)
    if not (f > 1e-5).any():
        return points, quads
    quads = tidy(quads[~(f > 1e-5)[quads].any(1)])
    rim = np.unique(np.concatenate(rims(quads)))
    rim = rim[(~old[rim] | (np.abs(f[rim]) < size)) & (f[rim] > -4 * size)]
    e = np.unique(np.sort(directed(quads), 1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    around = np.zeros(len(points))
    around[rim] = 1
    for _ in range(4):              # the net gives way a few faces deep
        np.maximum.at(around, e[:, 0], .75 * around[e[:, 1]])
    fixed = np.zeros(len(points), bool)
    fixed[np.concatenate(rims(quads))] = True
    around[fixed] = 0
    held = {}
    for place in corners:
        k = rim[np.linalg.norm(points[rim] - place, axis=1).argmin()]
        if np.linalg.norm(points[k] - place) < 4 * size:
            held[k] = place
    uses = np.maximum(np.bincount(e[:, 0], minlength=len(points)), 1)[:, None]
    for _ in range(12):
        f, way = field(points)
        points[rim] -= f[rim, None] * way[rim]
        for k, place in held.items():
            points[k] = place
        mean = np.zeros_like(points)
        np.add.at(mean, e[:, 0], points[e[:, 1]])
        move = around > 0
        points[move] += .5 * around[move, None] * (mean / uses - points)[move]
        points[move] = base.raised(points[move], 0.)
    return compact(points, quads)


def cut_under(points, quads, cover, overlap=0., closed=False, fine=6):
    """End the garment under a part. cover: the place it takes on the garment as rows from the rim inwards. The garment goes
    on `overlap` metres under the part's inner edge."""
    from scipy.spatial import cKDTree
    if closed:
        cover = np.concatenate([cover, cover[:, :1]], 1)
    for axis in (0, 1):             # a dense net of places
        count = cover.shape[axis]
        at = np.linspace(0, count - 1, (count - 1) * fine + 1)
        low = np.minimum(at.astype(int), count - 2)
        part = (at - low).reshape((-1, 1, 1) if axis == 0 else (1, -1, 1))
        cover = np.take(cover, low, axis) * (1 - part) + np.take(cover, low + 1, axis) * part
    rows, columns = cover.shape[:2]
    tree, end = cKDTree(cover.reshape(-1, 3)), cKDTree(cover[-1])
    width, reach = np.linalg.norm(cover[0, 0] - cover[0, 1]), np.linalg.norm(cover[-1] - cover[0], axis=1).mean()

    def field(p):
        off, k = tree.query(p)
        row, column = np.divmod(k, columns)
        far, near = end.query(p)
        sign = np.where(row < rows - 1, 1., -1.)
        beside = (row < rows - 1) & (off > np.where(row, .3, 1.) * reach)          # other cloth, not under the part
        if not closed:
            beside |= ((column == 0) | (column == columns - 1)) & (off > 2 * width)
        way = sign[:, None] * (p - cover[-1][near]) / np.maximum(far, 1e-9)[:, None]
        return np.where(beside, -9., sign * far - overlap), way
    return cut_by(points, quads, field, () if closed or overlap else cover[-1][[0, -1]])


def open_front(points, quads, cam, outline):
    """Cut out what lies inside a closed outline of (column, row) pixels, on the side of the garment that faces the camera."""
    import cv2
    shape = np.asarray(outline, np.float32).reshape(-1, 1, 2)

    def field(p):
        def inside(x):
            return np.array([cv2.pointPolygonTest(shape, (float(a), float(b)), True) for a, b in cam.pixels(x)[0]]) / cam.scale
        n = normals(points, quads) if len(p) == len(points) else None
        far = inside(p)
        near = np.flatnonzero(np.abs(far) < .06)
        way = np.zeros_like(p)
        for k in range(3):
            way[near, k] = (inside(p[near] + 1e-3 * np.eye(3)[k]) - far[near]) / 1e-3
        if n is not None:
            way -= (way * n).sum(1, keepdims=True) * n
            far = np.where(cam.facing(p, n) > 0, far, -9.)
        return far, way / np.maximum((way ** 2).sum(1, keepdims=True), .05)
    line = np.asarray(outline, float)
    before, after = line - np.roll(line, 1, 0), np.roll(line, -1, 0) - line
    turn = (before * after).sum(1) / np.linalg.norm(before, axis=1) / np.linalg.norm(after, axis=1)
    sharp = [k for k in np.flatnonzero(turn < .7) if (cam.pixels(points)[0] - line[k] > 0).any(0).all()]
    return cut_by(points, quads, field, Base(points, quads, .003).place(cam, line[sharp]) if sharp else ())
