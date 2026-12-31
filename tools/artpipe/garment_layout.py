"""Texture layout of a garment as an artist cuts it: front, back, sleeves, collar, cuffs, laid upright.

Seams run where a tailor puts them: at the sides and shoulders, round the armhole, under the arm, inside the leg. Each
one is the shortest line along the edges of the mesh that stays close to that place, so it has no steps to and fro.
+Y up, the front at +Z, the wearer's left at +X. `joints` maps role names of biped.py to points. No length is fixed:
what belongs to an arm is a share of that arm, what belongs to the trunk a share of the way from shoulder to hip."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra, maximum_flow

CUFF, COLLAR, BAND = .19, .073, .073      # height of a cuff as a share of the forearm, of collar and waistband as a share of the trunk
NEAR = .042                               # a seam may leave its ideal line by this share of the trunk before it costs double
INSIDE = .25                              # scale of the inside of the cloth against the outside
SIZES = 256, 512, 1024, 2048, 4096


def edges_of(quads):
    """Every edge once with its two faces (the second is -1 at a rim): (points (E, 2), faces (E, 2))."""
    a = quads.ravel(); b = np.roll(quads, -1, 1).ravel(); face = np.repeat(np.arange(len(quads)), quads.shape[1])
    key = np.sort(np.stack([a, b], 1), 1); order = np.lexsort((key[:, 1], key[:, 0])); key, face = key[order], face[order]
    first = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(1)]); count = np.diff(np.r_[first, len(key)])
    return key[first], np.stack([face[first], np.where(count > 1, face[np.minimum(first + 1, len(face) - 1)], -1)], 1)


class Sheet:
    """One layer of cloth in four-sided faces."""

    def __init__(self, points, quads, near=1.):
        self.p, self.q, self.near = np.asarray(points, float), np.asarray(quads), near
        self.edge, self.beside = edges_of(self.q)
        self.c = self.p[self.q].mean(1); self.middle = self.p[self.edge].mean(1)
        self.long = np.linalg.norm(self.p[self.edge[:, 0]] - self.p[self.edge[:, 1]], axis=1); self.rim = self.beside[:, 1] < 0

    def split(self, among, one, two, away):
        """Part the faces `among` in two along the cheapest line. `one` and `two` are faces known to lie on each side;
        `away` is each edge's distance from where the seam should run. Returns the faces on the side of `one`."""
        one, two = one & among, two & among
        if not one.any(): return np.zeros(len(self.q), bool)
        if not two.any(): return among.copy()
        inner = ~self.rim & among[self.beside].all(1); a, b = self.beside[inner].T
        cost = np.maximum(self.long[inner] * (1 + (away[inner] / self.near) ** 2) / self.near * 200, 1).clip(max=1e6).astype(np.int32); n = len(self.q); big = np.int32(2e8)
        f1, f2 = np.flatnonzero(one), np.flatnonzero(two)
        rows = np.r_[a, b, np.full(len(f1), n), f2]; cols = np.r_[b, a, f1, np.full(len(f2), n + 1)]
        net = coo_matrix((np.r_[cost, cost, np.full(len(f1) + len(f2), big)], (rows, cols)), (n + 2, n + 2), dtype=np.int32).tocsr()
        left = net - maximum_flow(net, n, n + 1).flow; left.data[left.data < 0] = 0; left.eliminate_zeros()
        got = np.zeros(n + 2, bool); got[breadth_first_order(left, n, return_predecessors=False)] = True
        return got[:n] & among

    def pieces(self, among):
        """Connected pieces of the faces `among`, largest first."""
        inner = ~self.rim & among[self.beside].all(1); a, b = self.beside[inner].T
        label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(self.q),) * 2), False)[1]
        ids, count = np.unique(label[among], return_counts=True); return [(label == i) & among for i in ids[np.argsort(-count)]]

    def reach(self, start, among=None):
        """Way along the cloth from the points `start` to every point."""
        ok = np.ones(len(self.edge), bool) if among is None else among[self.beside[:, 0]] | (among[self.beside[:, 1]] & ~self.rim)
        a, b = self.edge[ok].T; graph = coo_matrix((self.long[ok], (a, b)), (len(self.p),) * 2)
        return dijkstra(graph, False, indices=np.flatnonzero(start), min_only=True)

    def path(self, among, start, stop, away):
        """The cheapest line of edges from a point of `start` to one of `stop` inside the faces `among`."""
        a, b = self.beside.T; ok = among[a] & ((b < 0) | among[b]) & ~self.rim; e = self.edge[ok]
        cost = self.long[ok] * (1 + (away[ok] / self.near) ** 2); graph = coo_matrix((cost, tuple(e.T)), (len(self.p),) * 2)
        far, before, _ = dijkstra(graph, False, indices=np.flatnonzero(start), min_only=True, return_predecessors=True)
        ends = np.flatnonzero(stop & np.isfinite(far)); line = []
        if not len(ends): return np.zeros((0, 2), int)
        at = ends[far[ends].argmin()]
        while before[at] >= 0: line.append((min(at, before[at]), max(at, before[at]))); at = before[at]
        return np.array(line, int).reshape(-1, 2)


def armpit(s, shoulder, elbow, side, trunk_length):
    """Where sleeve and side part: going down from the shoulder, the first height at which the cloth is cut into a
    piece round the arm and one round the trunk. None when they never part."""
    T, W = trunk_length, shoulder[0] * side; y = s.p[:, 1][s.q]; low, high = y.min(1), y.max(1); x = s.p[:, 0][s.q].mean(1) * side
    for level in np.arange(shoulder[1], shoulder[1] - 1.45 * T, -.0167 * T):
        on = (low <= level) & (high > level) & (x > -.1 * W)
        if on.sum() < 6: continue
        t = np.clip((level - shoulder[1]) / min(elbow[1] - shoulder[1], -1e-2 * T), 0, 2); arm = shoulder[0] * side + t * (elbow[0] - shoulder[0]) * side
        parts = s.pieces(on); mid = [(np.min(x[k]), np.max(x[k])) for k in parts if k.sum() > 3]
        sleeve = [m for m in mid if m[0] > .4 * W and m[0] <= arm + .16 * W and m[1] > 1.16 * W and m[1] - m[0] > .16 * W]; trunk = [m for m in mid if m[0] < .5 * W]
        if sleeve and trunk and min(m[0] for m in sleeve) > max(m[1] for m in trunk) - .2 * W:      # a wide sleeve may touch the skirt
            return np.array([side * (min(m[0] for m in sleeve) + max(m[1] for m in trunk)) / 2, level + .0167 * T, shoulder[2]])
    return None


def along(points, line):
    """Way along a line of joints to the place nearest to each point, and the distance from it."""
    best, way, base = np.full(len(points), np.inf), np.zeros(len(points)), 0.
    for a, b in zip(line[:-1], line[1:]):
        v = b - a; size = np.linalg.norm(v); t = np.clip((points - a) @ v / size ** 2, 0, 1); far = np.linalg.norm(points - a - t[:, None] * v, axis=1)
        way = np.where(far < best, base + t * size, way); best = np.minimum(best, far); base += size
    return way, best


def panels(points, quads, joints, bands=True):
    """Cut a garment; without `bands` collar, cuffs and waistband are sewn parts of their own and are not cut from it. Returns (panel of every face, names, extra seam edges inside a panel, way up of each panel)."""
    j = {k: np.asarray(v, float) for k, v in joints.items()}; shoulders = (j["upperarml"][1] + j["upperarmr"][1]) / 2; hips = (j["upperlegl"][1] + j["upperlegr"][1]) / 2
    T, W, L = shoulders - hips, abs(j["upperarml"][0] - j["upperarmr"][0]) / 2, abs(j["upperlegl"][0] - j["upperlegr"][0]) / 2      # trunk, half the shoulders, half the hips
    s = one_layer(Sheet(points, quads, NEAR * T)); every = np.ones(len(s.q), bool)
    top, low = s.p[:, 1].max(), s.p[:, 1].min()
    worn_above = top > hips + .5 * T
    deep = (j["upperarml"][2] + j["upperarmr"][2]) / 2 if worn_above else (j["upperlegl"][2] + j["upperlegr"][2]) / 2
    label = np.full(len(s.q), -1); names, ways, seams = [], [], []; up = np.array([0, 1., 0])
    def add(faces, name, way=up):
        if faces.any(): label[faces] = len(names); names.append(name); ways.append(way)
    def band(among, rim, high):
        """Faces within `high` of a rim."""
        if not bands or not rim.any(): return np.zeros(len(s.q), bool)
        far = s.reach(rim, among); at = far[s.q].mean(1); return s.split(among, at < .4 * high, at > 1.7 * high, np.abs(far[s.edge].mean(1) - high) * .5)
    onrim = np.zeros(len(s.p), bool); onrim[s.edge[s.rim]] = True
    if worn_above:
        trunk = every.copy(); sleeves = {}
        for side, sign in (("l", 1), ("r", -1)):
            a, b, c = j[f"upperarm{side}"], j[f"lowerarm{side}"], j[f"hand{side}"]; pit = armpit(s, a, b, sign, T); A, H = np.linalg.norm(b - a), np.linalg.norm(c - b)
            if pit is None: continue
            over = a + [sign * .08 * W, 0, 0]; line = (over - pit)[:2]; n = np.array([line[1], -line[0], 0.]); n /= np.linalg.norm(n); n *= np.sign(n[0] * sign)
            d = (s.c - pit) @ n; far = np.abs((s.middle - pit) @ n); way, _ = along(s.c, [a, b, c]); out = s.c[:, 0] * sign > 0
            got = s.split(trunk, out & (d > .27 * A) & (way > .3 * A), ~out | (d < -.2 * A), far); got = s.pieces(got)[0] if got.any() else got
            if got.sum() < 20: continue
            sleeves[side] = got, a, b, c, H; trunk &= ~got
        neck = j.get("neck", (j["upperarml"] + j["upperarmr"]) / 2); rims = onrim & (s.p[:, 1] > shoulders - .04 * T) & (np.hypot(s.p[:, 0] - neck[0], s.p[:, 2] - neck[2]) < .82 * W)
        collar = band(trunk, rims, COLLAR * T) if sleeves else ~every; trunk &= ~collar
        z = s.c[:, 2] - deep; thick = thickness(s, trunk); front = s.split(trunk, z > .2 * thick, z < -.2 * thick, np.abs(s.middle[:, 2] - deep))
        for faces, name in ((front, "front"), (trunk & ~front, "back")):
            some = [k for k in s.pieces(faces) if k.sum() > 40] if faces.any() else []
            for k in some:
                x = s.c[k, 0].mean(); add(k, name if len(some) == 1 else f"{name} {'left' if x > 0 else 'right'}")
        for side, (got, a, b, c, H) in sleeves.items():
            word = "left" if side == "l" else "right"; way, _ = along(s.p, [a, b, c]); own = np.zeros(len(s.p), bool); own[s.q[got]] = True
            cuff = band(got, onrim & own & (way > .5 * way[own].max()), CUFF * H); rest = got & ~cuff; line = (c - a) / np.linalg.norm(c - a)
            down = np.cross(line, [0, 0, 1.]); down *= -np.sign(down[1]) or 1; mid = np.stack([along(s.middle, [a, b, c])[0]], 0)[0]
            axis = np.where((mid < np.linalg.norm(b - a))[:, None], a + np.clip(mid, 0, None)[:, None] * (b - a) / np.linalg.norm(b - a), b + (mid - np.linalg.norm(b - a))[:, None] * (c - b) / np.linalg.norm(c - b))
            r = s.middle - axis; off = np.abs(r[:, 2]) + 3 * np.maximum(-(r @ down), 0)      # under the arm: neither before nor behind it
            inside = np.zeros(len(s.p), bool); other = inside.copy(); outer = inside.copy(); inside[s.q[rest]] = True; other[s.q[trunk | collar]] = True; outer[s.q[cuff]] = True
            seams.append(s.path(rest, inside & other, inside & outer if cuff.any() else inside & onrim, off)); add(rest, f"sleeve {word}", -line)
            if cuff.any(): seams.append(s.path(cuff, inside & outer, outer & onrim, off)); add(cuff, f"cuff {word}", -line)
        add(collar, "collar")
        if collar.any() and len([k for k in names if k.startswith("front")]) < 2:              # a closed collar opens behind
            own, edge = np.zeros(len(s.p), bool), np.zeros(len(s.p), bool); own[s.q[collar]] = True; edge[s.q[label != label[collar][0]]] = True
            seams.append(s.path(collar, own & edge, own & onrim, np.abs(s.middle[:, 0] - neck[0]) + 3 * np.maximum(s.middle[:, 2] - deep, 0)))
    elif low < j["footl"][1] + .15 * (j["lowerlegl"][1] - j["footl"][1]) and top < hips:                                             # shoes and boots
        for side, word in (("l", "left"), ("r", "right")):
            sign = 1 if side == "l" else -1; foot = j[f"foot{side}"]; one = s.c[:, 0] * sign > 0; n = face_normals(s)
            shin, ankle = j[f"lowerleg{side}"][1] - foot[1], foot[1]; wide = np.ptp(s.c[one & (s.c[:, 1] < ankle), 0]) if (one & (s.c[:, 1] < ankle)).any() else L
            sole = s.split(one, one & (s.c[:, 1] < low + .12 * wide) & (n[:, 1] < -.6), one & (s.c[:, 1] > low + .35 * wide), np.abs(s.middle[:, 1] - low - .15 * wide))
            rest = one & ~sole; x = s.c[:, 0] - foot[0] if top < ankle + .44 * shin else s.c[:, 0] - np.interp(s.c[:, 1], [foot[1], j[f"lowerleg{side}"][1]], [foot[0], j[f"lowerleg{side}"][0]])
            xm = s.middle[:, 0] - (np.interp(s.middle[:, 1], [foot[1], j[f"lowerleg{side}"][1]], [foot[0], j[f"lowerleg{side}"][0]]) if top >= ankle + .44 * shin else foot[0])
            outer = s.split(rest, x * sign > .25 * wide, x * sign < -.25 * wide, np.abs(xm)); add(outer, f"{word} outer"); add(rest & ~outer, f"{word} inner"); add(sole, f"{word} sole", np.array([0, 0, 1.]))
    else:                                                                                      # trousers and skirts
        waist = band(every, onrim & (s.p[:, 1] > top - .125 * T), BAND * T); rest = ~waist; z = s.c[:, 2] - deep; thick = thickness(s, rest); front = s.split(rest, z > .2 * thick, z < -.2 * thick, np.abs(s.middle[:, 2] - deep))
        legs = len([k for k in s.pieces((s.p[:, 1][s.q].min(1) <= low + .12 * (hips - j["footl"][1])))]) > 1
        for faces, name in ((front, "front"), (rest & ~front, "back")):
            if legs: left = s.split(faces, s.c[:, 0] > .27 * L, s.c[:, 0] < -.27 * L, np.abs(s.middle[:, 0])); add(left, f"{name} left"); add(faces & ~left, f"{name} right")
            else: add(faces, name)
        add(waist, "waistband")
        if waist.any():
            own, edge = np.zeros(len(s.p), bool), np.zeros(len(s.p), bool); own[s.q[waist]] = True; edge[s.q[rest]] = True
            seams.append(s.path(waist, own & edge, own & onrim, np.abs(s.middle[:, 0]) + 3 * np.maximum(s.middle[:, 2] - deep, 0)))
    settle(s, label)
    keep = np.unique(label); new = {k: i for i, k in enumerate(keep)}
    return np.array([new[k] for k in label]), [names[k] for k in keep], np.concatenate([np.zeros((0, 2), int), *seams]), [ways[k] for k in keep]


def sewn_on(points, quads, parts, joints):
    """Cut a garment with its sewn parts {name: (points, quads)}. A part is one piece, slit where it goes round; a closed
    solid, such as a button, is a front and a back. Returns points, quads, label, names, seams, ways and solid (F,)."""
    label, names, seams, ways = panels(points, quads, joints, bands=not parts); ps, qs, labels, cuts, solid, middle = [points], [quads], [label], [seams], [np.zeros(len(quads), bool)], points.mean(0); at = len(points)
    for name, (p, q) in (parts or {}).items():
        s = Sheet(p, q); whole = np.ones(len(s.q), bool); closed = not s.rim.any(); own = np.full(len(q), len(names)); names.append(name); ways.append(np.array([0, 1., 0]))
        if closed: out = p.mean(0) - middle; out[1] = 0; own[face_normals(s) @ out < 0] += 1; names.append(f"{name} back"); ways.append(np.array([0, 1., 0]))
        else:
            a, b = s.edge[s.rim].T; loop = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(p),) * 2), False)[1]; rims = [loop == k for k in np.unique(loop[a])]
            if len(rims) > 1:                      # the slit goes where it is seen least: behind, and for a cuff on the side of the body
                far = p[:, 2] - p[:, 2].min() if np.ptp(p[:, 0]) > .8 * np.ptp(points[:, 0]) or abs(p[:, 0].mean() - middle[0]) < .1 * np.ptp(points[:, 0]) else np.abs(p[:, 0] - middle[0]); s.near = max(np.ptp(far) * .1, 1e-6); cuts.append(s.path(whole, rims[0], rims[1], (far - far.min())[s.edge].mean(1)) + at)
        ps.append(p); qs.append(q + at); labels.append(own); solid.append(np.full(len(q), closed)); at += len(p)
    return np.concatenate(ps), np.concatenate(qs), np.concatenate(labels), names, np.concatenate(cuts), ways, np.concatenate(solid)


def one_layer(s):
    if not s.rim.any(): raise ValueError("This garment is closed all round, so it has its thickness already. Give the outer sheet with its open rims")
    return s


def thickness(s, among):
    """From the front to the back of these faces."""
    return float(np.subtract(*np.percentile(s.c[among, 2], [95, 5]))) if among.any() else 0.


def face_normals(s):
    a, b, c, d = s.p[s.q].transpose(1, 0, 2); n = np.cross(c - a, d - b); return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


def settle(s, label):
    """Give leftover crumbs to the neighbour they share the longest edge with. Every panel ends as one piece."""
    for k in np.unique(label):
        if k >= 0:
            for crumb in s.pieces(label == k)[1:]: label[crumb] = -1
    for _ in range(len(s.q)):
        lost = np.flatnonzero(label < 0)
        if not len(lost): return
        a, b = s.beside.T; ok = ~s.rim; rows = np.r_[a[ok], b[ok]]; to = label[np.r_[b[ok], a[ok]]]; size = np.r_[s.long[ok], s.long[ok]]; near = (label[rows] < 0) & (to >= 0)
        if not near.any(): label[lost] = max(label.max(), 0); return
        vote = coo_matrix((size[near], (rows[near], to[near])), (len(s.q), label.max() + 1)).tocsr(); got = np.unique(rows[near]); label[got] = np.asarray(vote[got].argmax(1)).ravel()


# -- laying the flat pieces -------------------------------------------------------------------------
def upright(points, quads, uv, label, ways):
    """Turn every flat piece so that its way up points up, and scale it to true size in metres. `uv` is (F, 4, 2)."""
    out = np.zeros_like(uv, float)
    for k, way in enumerate(ways):
        m = label == k; q = points[quads[m]]; w = uv[m].astype(float)
        a, b = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]; u, v = w[:, 2] - w[:, 0], w[:, 3] - w[:, 1]
        real = np.linalg.norm(np.cross(a, b), axis=1).sum(); flat = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        if flat.sum() < 0: w = w * [-1, 1]; u, v = u * [-1, 1], v * [-1, 1]
        w = w * np.sqrt(real / max(np.abs(flat).sum(), 1e-12)); size = np.abs(flat)
        # Height along `way` as a slope in the flat piece: fit both diagonals of every face.
        d = np.r_[u, v]; h = np.r_[a @ way, b @ way]; s = np.r_[size, size][:, None]; g = np.linalg.lstsq(d * np.sqrt(s), h * np.sqrt(s[:, 0]), rcond=None)[0]
        g /= max(np.linalg.norm(g), 1e-12); turn = np.array([[g[1], -g[0]], [g[0], g[1]]]); w = w @ turn.T; out[m] = w - w.reshape(-1, 2).min(0)
    return out


def masks_of(uv, label, count, scale):
    """Outline of each piece in cells of 1 / scale, with one free cell all round and one more for the gap."""
    from capabilities.retexture import raster
    out = []
    for k in range(count):
        w = uv[label == k] * scale * 2 + 4; size = (np.ceil(w.reshape(-1, 2).max(0) / 2).astype(int) + 2) * 2         # two samples to a cell, so that thin bands are not missed
        tri = np.concatenate([w[:, [0, 1, 2]], w[:, [0, 2, 3]]]); on = raster.fill(tri, tuple(size))[0] >= 0
        on = on.reshape(size[1] // 2, 2, size[0] // 2, 2).any((1, 3)); out.append(ndimage.binary_dilation(ndimage.binary_fill_holes(on), np.ones((3, 3))))
    return out


def lay(uv, label, count, size, density):
    """Place the pieces and small copies for the inside on a picture. Returns each piece's corner in pixels, or None
    when they do not fit. Works on a coarse grid; pieces stay upright."""
    from scipy.signal import fftconvolve
    cell = max(size) // 256; grid = np.zeros((size[1] // cell, size[0] // cell), bool); at = [None] * (2 * count)
    shapes = [(base + k, m) for scale, base in ((density, 0), (density * INSIDE, count)) for k, m in enumerate(masks_of(uv, label, count, scale / cell))]
    for k, m in sorted(shapes, key=lambda s: -s[1].shape[0] * s[1].shape[1]):
        if m.shape[0] > grid.shape[0] or m.shape[1] > grid.shape[1]: return None
        hit = fftconvolve(grid.astype(np.float32), m[::-1, ::-1].astype(np.float32), "valid") > .5; free = np.argwhere(~hit)
        if not len(free): return None
        y, x = free[(free[:, 0] + m.shape[0]).argmin()] if k < count else free[free.sum(1).argmin()]
        grid[y:y + m.shape[0], x:x + m.shape[1]] |= m; at[k] = (np.array([x, y]) + 2) * cell
    return at


def best_density(uv, label, count, size):
    """Most pixels per metre at which everything fits."""
    area = float(np.abs((uv[:, 2] - uv[:, 0])[:, 0] * (uv[:, 3] - uv[:, 1])[:, 1] - (uv[:, 2] - uv[:, 0])[:, 1] * (uv[:, 3] - uv[:, 1])[:, 0]).sum() / 2)
    high = np.sqrt(size[0] * size[1] / area); low = high * .3
    if lay(uv, label, count, size, low) is None: low = high * .05
    for _ in range(7):
        mid = (low + high) / 2
        if lay(uv, label, count, size, mid) is None: high = mid
        else: low = mid
    return low


def smallest(uv, label, count, density, most):
    """The smallest picture that holds the pieces at that density, square or two to one, and their corners; or None."""
    sizes = sorted({(w, h) for w in SIZES for h in SIZES if w <= most and h <= most and max(w, h) <= 2 * min(w, h)}, key=lambda s: (s[0] * s[1], s[0] != s[1]))
    for size in sizes:
        at = lay(uv, label, count, size, density)
        if at is not None: return size, at
    return None


def corners(uv, label, at, size, density, count):
    """Texture coordinates of outside and inside, (F, 4, 2) each, v upwards."""
    at = np.array(at); out = uv * density + at[label][:, None]; inner = uv * density * INSIDE + at[label + count][:, None]
    return [w / size for w in (out, inner)]


def flatten(points, quads, label, seams, dest):
    from pathlib import Path
    from spatial import run_blender
    dest = Path(dest); np.savez(dest / "sheet.npz", p=points, q=quads, label=label, seams=seams); run_blender(dest, "garment_layout_scene.py")
    return np.load(dest / "flat.npy")


def plan(garments, joints, dest, most=2048):
    """Layout of all garments of a figure at one density: that of the garment which is hardest to fit on `most` pixels.
    `garments` maps names to (points, quads) or (points, quads, sewn parts {name: (points, quads)}). Returns (pixels per
    metre, {name: layout}); a layout has p and q, the garment with its parts, label, names, uv and inside, both (F, 4, 2)
    with v upwards, solid, the faces that need no inside, and size."""
    from pathlib import Path
    done, dense = {}, []
    for name, (p, q, *parts) in garments.items():
        folder = Path(dest) / name; folder.mkdir(parents=True, exist_ok=True); p, q, label, names, seams, ways, solid = sewn_on(p, q, parts[0] if parts else None, joints)
        uv = upright(p, q, flatten(p, q, label, seams, folder), label, ways)
        done[name] = dict(p=p, q=q, solid=solid, label=label, names=names, seams=seams, ways=np.array(ways), flat=uv); dense.append(best_density(uv, label, len(names), (most, most)))
    density = min(dense)
    for _ in range(40):                       # packing is greedy: a little smaller does not always fit where larger did
        fits = [smallest(d["flat"], d["label"], len(d["names"]), density, most) for d in done.values()]
        if all(fits): break
        density *= .99
    else: raise ValueError(f"The pieces do not fit on {most} pixels")
    for d, (size, at) in zip(done.values(), fits): d["size"] = size; d["uv"], d["inside"] = corners(d["flat"], d["label"], at, size, density, len(d["names"]))
    return density, done


def cloth(points, quads, layout, density, thick):
    """The garment with thickness, made here and nowhere else: the sheet is its outside, as tailor.py returns it first,
    and the inside lies `thick` further in along the smooth normal, so a sharp fold throws no point away. Rims take the
    paint beside them, just past the edge of the piece.
    `thick` is in the unit of the points and must follow the size of the figure: tailor.py keeps room for 3 mm on a
    figure of its normal size, so pass that value scaled like the figure. More would touch the body.
    Returns (points, faces (F, 4), texture coordinates (F, 4, 2), kind of each face: 0 outside, 1 inside, 2 rim)."""
    points, quads = np.asarray(points), np.asarray(quads); solid = np.asarray(layout.get("solid", np.zeros(len(quads), bool)))
    if solid.any():             # closed parts have their thickness already
        some = cloth(points, quads[~solid], layout | dict(solid=np.zeros((~solid).sum(), bool), uv=layout["uv"][~solid], inside=layout["inside"][~solid]), density, thick); kind = some[3]; first = int((~solid).sum())
        return some[0], np.concatenate([some[1][:first], quads[solid], some[1][first:]]), np.concatenate([some[2][:first], layout["uv"][solid], some[2][first:]]), np.concatenate([kind[:first], np.zeros(solid.sum(), int), kind[first:]])
    s = one_layer(Sheet(points, quads)); n = np.zeros_like(s.p); f = face_normals(s); area = np.linalg.norm(np.cross(s.p[s.q[:, 2]] - s.p[s.q[:, 0]], s.p[s.q[:, 3]] - s.p[s.q[:, 1]]), axis=1)
    for k in range(s.q.shape[1]): np.add.at(n, s.q[:, k], f * area[:, None])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20); inner, count = s.p - n * thick, len(s.p)
    faces, uvs = [s.q, s.q[:, ::-1] + count], [layout["uv"], layout["inside"][:, ::-1]]; size = np.array(layout["size"])
    where = {}
    for i, q in enumerate(s.q):
        for k in range(4): where[(q[k], q[(k + 1) % 4])] = (i, k)
    rim = [where[e] if e in where else where[e[::-1]] for e in map(tuple, s.edge[s.rim])]; i, k = np.array(rim).reshape(-1, 2).T
    a, b = s.q[i, k], s.q[i, (k + 1) % 4]; ua, ub = layout["uv"][i, k] * size, layout["uv"][i, (k + 1) % 4] * size; way = ub - ua
    out = np.stack([way[:, 1], -way[:, 0]], 1); out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9) * thick * density
    faces.append(np.stack([b, a, a + count, b + count], 1)); uvs.append(np.stack([ub, ua, ua + out, ub + out], 1) / size)
    return np.concatenate([s.p, inner]), np.concatenate(faces), np.concatenate(uvs), np.repeat([0, 1, 2], [len(s.q), len(s.q), len(i)])
