"""Outlines as they were drawn: straight lines and arcs where they fit within the reading error, measured points only elsewhere."""
import numpy as np

LINE, ARC = 1., 2.1     # what a piece costs: a line is tried before an arc, and one piece before two


def circle_through(a, b, bow):
    """The circle through a and b that stands `bow` off the middle of their chord, to the left of the way from a to b."""
    chord = b - a
    long = np.linalg.norm(chord)
    side = np.array([-chord[1], chord[0]]) / long
    radius = (long ** 2 / 4 + bow ** 2) / (2 * abs(bow))
    return (a + b) / 2 + side * (bow - np.sign(bow) * radius), radius


def best_bow(points, a, b):
    """The bow with which an arc from a to b passes closest to the points, and how far it misses them."""
    chord = b - a
    long = np.linalg.norm(chord)
    if long < 1e-9:
        return None
    side = np.array([-chord[1], chord[0]]) / long
    t, h = (points - a) @ chord / long, (points - a) @ side
    # A circle through both ends: t (long - t) = h (h + 2 d), with d the way from the chord to its middle.
    weight = h ** 2
    if weight.sum() < 1e-9:
        return None
    d = ((t * (long - t) - h ** 2) * 2 * h).sum() / (4 * weight.sum())
    radius = np.hypot(long / 2, d)
    up = np.sign(h.sum()) or 1.
    # The middle of the circle lies at -d along side; the arc on the side of the points.
    bow = up * radius - d
    centre = a + chord / 2 - side * d
    off = np.abs(np.linalg.norm(points - centre, axis=1) - radius)
    return bow, float(off.max()), radius


def arc(a, b, bow, fine):
    """Points from a to b along an arc, without b."""
    centre, radius = circle_through(a, b, bow)
    t0, t1 = (np.arctan2(*(p - centre)[::-1]) for p in (a, b))
    turn = (t1 - t0) % (2 * np.pi)
    if bow > 0:         # to the left of the way: clockwise
        turn -= 2 * np.pi
    step = 2 * np.arccos(max(1 - fine / radius, .5))
    n = max(2, int(np.ceil(abs(turn) / step)))
    t = t0 + turn * np.arange(n) / n
    return centre + radius * np.stack([np.cos(t), np.sin(t)], 1)


def thin(points, error):
    """Leave out points that lie on the way between their neighbours."""
    keep, stack = {0, len(points) - 1}, [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, way = points[i], points[j] - points[i]
        long = np.linalg.norm(way)
        inner = points[i + 1:j] - a
        off = np.abs(inner[:, 0] * way[1] - inner[:, 1] * way[0]) / long if long > 1e-9 else np.linalg.norm(inner, axis=1)
        k = int(off.argmax())
        if off[k] > error:
            k += i + 1
            keep.add(k)
            stack += [(i, k), (k, j)]
    return points[sorted(keep)]


def reading_error(points):
    """How far a measured outline may lie off, pixels: up to 2.5, less on a narrow part, where that would change its shape."""
    points = np.asarray(points, float)
    x, y = points.T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    around = np.linalg.norm(points - np.roll(points, 1, 0), axis=1).sum()
    return float(np.clip(.055 * 2 * area / max(around, 1e-9) * 2, .8, 2.5))


def profile_error(rows):
    """The same for a round part, from its rows of (place along the axis, radius)."""
    rows = np.asarray(rows, float)
    return reading_error(np.r_[rows, rows[::-1] * [1, -1]])


def fit(points, error=None, closed=True, most=170):
    """The same outline in as few lines and arcs as pass every measured edge within `error`. Returns points, dense along the arcs."""
    points = np.asarray(points, float)
    error = reading_error(points) if error is None else error
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
    if closed and len(points) > 1 and np.linalg.norm(points[0] - points[-1]) < 1e-6:
        points = points[:-1]
    if len(points) < (5 if closed else 3):
        return points
    if closed:
        # Begin at the sharpest corner, seen over a longer stretch than the noise.
        far = max(4 * error, 1e-6)
        ring = np.r_[points, points[:1]]
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
        spot = lambda s: np.stack([np.interp(s % along[-1], along, ring[:, k]) for k in (0, 1)], 1)
        u, v = spot(along[:-1]) - spot(along[:-1] - far), spot(along[:-1] + far) - spot(along[:-1])
        turn = np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1)))
        points = np.roll(points, -int(turn.argmax()), 0)
        points = np.r_[points, points[:1]]
    slack = .15 * error
    nodes = thin(points, slack) if not closed else np.r_[thin(points[:len(points) // 2 + 1], slack), thin(points[len(points) // 2:], slack)[1:]]
    while len(nodes) > most:
        slack *= 1.4
        nodes = np.r_[thin(points[:len(points) // 2 + 1], slack), thin(points[len(points) // 2:], slack)[1:]]
    n = len(nodes)
    dense = [np.linspace(a, b, 2 + int(np.linalg.norm(b - a) / max(1.5 * error, 1e-9)))[:-1] for a, b in zip(nodes, nodes[1:])]
    start = np.r_[0, np.cumsum([len(d) for d in dense])]
    dense = np.concatenate([*dense, nodes[-1:]])
    size = np.ptp(points, axis=0).max()
    cost, back = np.full(n, np.inf), [None] * n
    cost[0] = 0.
    for i in range(n - 1):
        failed = 0
        for j in range(i + 1, n):
            some, a, b = dense[start[i]:start[j] + 1], nodes[i], nodes[j]
            long = np.linalg.norm(b - a)
            tried = [(LINE, 0., None)] if j == i + 1 else []
            if j > i + 1 and long > 1e-9:
                h = np.abs((some - a) @ np.array([-(b - a)[1], (b - a)[0]])) / long
                t = (some - a) @ (b - a) / long
                if h.max() < error and t.min() > -error and t.max() < long + error:
                    tried.append((LINE, h.max() / error, None))
                else:
                    bent = best_bow(some[1:-1], a, b)
                    if bent and bent[1] < error and 2 * error < abs(bent[0]) and bent[2] < 4 * size:
                        # Points have to run along the arc without gaps or turning back.
                        c, r = circle_through(a, b, bent[0])
                        angle = np.unwrap(np.arctan2(*(some - c).T[::-1]))
                        steps = np.diff(angle) * -np.sign(bent[0])
                        if steps.min() * r > -error and .3 < abs(angle[-1] - angle[0]) < 6.2:
                            tried.append((ARC, bent[1] / error, bent[0]))
            if tried:
                failed = 0
                price, miss, bow = min(tried, key=lambda q: q[0])
                total = cost[i] + price + .3 * miss
                if total < cost[j]:
                    cost[j], back[j] = total, (i, bow)
            else:
                failed += 1
                if failed > 25:
                    break
    pieces, j = [], n - 1
    while j:
        i, bow = back[j]
        pieces.append([i, j, bow])
        j = i
    pieces.reverse()
    # A line lies in the middle of its measured edge; two lines meet where they cross.
    ends = {i: nodes[i].copy() for i, _, _ in pieces} | {n - 1: nodes[-1].copy()}
    lines = {}
    for i, j, bow in pieces:
        some = dense[start[i]:start[j] + 1]
        if bow is None and j > i + 1:
            middle = some.mean(0)
            lines[i] = middle, np.linalg.svd(some - middle, full_matrices=False)[2][0]
    order = list(zip(pieces, pieces[1:])) + ([(pieces[-1], pieces[0])] if closed else [])
    for (i, j, one), (k, _, two) in order:
        p, a, b = nodes[j], lines.get(i), lines.get(k)
        moved = p
        if a and b:
            cross = a[1][0] * b[1][1] - a[1][1] * b[1][0]
            if abs(cross) > .15:
                s = ((b[0] - a[0])[0] * b[1][1] - (b[0] - a[0])[1] * b[1][0]) / cross
                moved = a[0] + s * a[1]
        elif a or b:
            c, way = a or b
            moved = c + way * ((p - c) @ way)
        if np.linalg.norm(moved - p) < 3 * error:
            ends[j] = moved
            if closed and j == n - 1:
                ends[0] = moved
    out = []
    for i, j, bow in pieces:
        a, b = ends[i], ends[j]
        if bow is None:
            out.append(a[None])
            continue
        bent = best_bow(dense[start[i]:start[j] + 1][1:-1], a, b)
        out.append(arc(a, b, bent[0] if bent else bow, .06 * error))
    return np.concatenate(out + ([] if closed else [ends[n - 1][None]]))
