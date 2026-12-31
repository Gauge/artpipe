"""Turn a flat-lit figure a little about the vertical (yaw) and horizontal (pitch) axis, on the CPU.

Each part becomes a gently curved sheet: its height comes from the bundle's normals (shape) and one relative
depth map (layout). The sheet turns in 3D, orthographic, with the painting on it, so eyes, nose, ears and hair
slide by their depth while the outline of round forms stays, as a rigger does by hand. Parts extend under a
neighbour only where that neighbour is nearer. The light stays fixed: the normals turn with the sheet and the
paint is multiplied by new over old shading.

Yaw > 0 turns towards the viewer's right, pitch > 0 looks down. Heights are canvas pixels, larger = nearer.
See docs/dev/blocks/turn3d.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from mask_distance import precise_distance
SCHEMA = "artpipe.turn3d/1"
GRID = 4            # px between mesh points when drawing
MESH_GRID = 12      # px between mesh points in the exported mesh
REACH_LINKS = 70    # px over which the depth map, not the normals, decides the height
RIM = 0.015         # share of the longer side around the figure that moves along with it (glow, fine hairs)
ROUND = 1.0         # least depth of a figure in front of its outline, as a share of a round body's
LAG = 1.1           # what hangs below the joint follows the body after this many heights of the turned part


# -- small helpers --------------------------------------------------------------------------------
def _edt(mask, return_indices=False):
    """Distance of each true pixel to the nearest false one, and (row, column) of that one if asked."""
    m = mask.astype(np.uint8)
    if m.all():
        far = np.full(m.shape, 1e6, np.float32)
        return (far, np.indices(m.shape)) if return_indices else far
    if not return_indices:
        return precise_distance(m == 0)
    dist, label = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    y, x = np.nonzero(m == 0)
    ys, xs = np.zeros(len(y) + 1, np.int32), np.zeros(len(y) + 1, np.int32)
    ys[label[y, x]], xs[label[y, x]] = y, x
    return dist, (ys[label], xs[label])


def _grow(mask, px):
    return _edt(~mask) <= px if mask.any() else mask.copy()


def _shrink(mask, px):
    return _edt(np.pad(mask, 1, constant_values=True))[1:-1, 1:-1] > px


def nearest(values, known):
    """Every pixel takes the value of the nearest known pixel."""
    if not known.any():
        return values.copy()
    _, (y, x) = _edt(~known, return_indices=True)
    return values[y, x]


def pushpull(values, known):
    """Smooth fill of the unknown pixels."""
    a, w = values.astype(np.float32), known.astype(np.float32)
    flat = a.ndim == 2
    a = a[..., None] if flat else a
    levels = [(a * w[..., None], w)]
    while min(levels[-1][1].shape) > 2:
        c, m = levels[-1]
        c = cv2.pyrDown(c)
        levels.append((c[..., None] if c.ndim == 2 else c, cv2.pyrDown(m)))
    c, m = levels[-1]
    cur = c / np.maximum(m, 1e-6)[..., None]
    for c, m in levels[-2::-1]:
        up = cv2.pyrUp(cur, dstsize=(c.shape[1], c.shape[0]))
        up = up[..., None] if up.ndim == 2 else up
        k = np.clip(8 * m, 0, 1)[..., None]                  # what is known nearby wins over the far average
        cur = c / np.maximum(m, 1e-6)[..., None] * k + up * (1 - k)
    out = np.where(known[..., None], a, cur)
    return out[..., 0] if flat else out


def _smooth_in(z, mask, sigma):
    k = mask.astype(np.float32)
    return cv2.GaussianBlur(z * k, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(k, (0, 0), sigma), 1e-4)


def rotation(yaw, pitch):
    """x right, y down, z toward the viewer."""
    a, b = np.radians(yaw), np.radians(pitch)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    nod = np.array([[1, 0, 0], [0, np.cos(b), np.sin(b)], [0, -np.sin(b), np.cos(b)]])
    return nod @ turn


# -- height ---------------------------------------------------------------------------------------
def solve_height(normals, depth, figure, step=4):
    """Height in px inside `figure` that follows the normals, with the depth map deciding the layout and the jumps.
    The depth map's scale is fitted to the normals' slopes, then kept between 0.25 and 0.7 of the figure's size."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    H, W = figure.shape
    h, w = H // step, W // step
    small = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    f = small(figure.astype(np.float32)) > 0.5
    n = small(normals)
    n = n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-6)
    d = small(depth.astype(np.float32))
    nz = np.maximum(n[..., 2], 0.4)
    gx, gy = -n[..., 0] / nz * step, n[..., 1] / nz * step
    in_x, in_y = f[:, 1:] & f[:, :-1], f[1:] & f[:-1]
    ax, ay = (gx[:, 1:] + gx[:, :-1]) / 2, (gy[1:] + gy[:-1]) / 2
    dx, dy = np.diff(d, axis=1), np.diff(d, axis=0)
    a, b = np.r_[dx[in_x], dy[in_y]], np.r_[ax[in_x], ay[in_y]]
    keep = np.abs(a) <= np.percentile(np.abs(a), 90)
    fitted = float((a[keep] * b[keep]).sum() / max(float((a[keep] ** 2).sum()), 1e-9))
    size, span = np.sqrt(figure.sum()), max(float(np.ptp(np.percentile(d[f], [3, 97]))), 1e-6)
    scale = float(np.clip(fitted, 0.25 * size / span, 0.7 * size / span))

    index = np.full((h, w), -1)
    index[f] = np.arange(f.sum())
    m = int(f.sum())

    def links(inside, jump, slope, i0, i1):
        weight = inside / (1 + (np.abs(jump * scale - slope) / (2.5 * step)) ** 2)
        k = weight > 1e-3
        q, r = np.sqrt(weight[k]), np.arange(int(k.sum()))
        return sp.csr_matrix((np.r_[-q, q], (np.r_[r, r], np.r_[i0[k], i1[k]])), shape=(len(r), m)), q * slope[k]

    A1, b1 = links(in_x, dx, ax, index[:, :-1], index[:, 1:])
    A2, b2 = links(in_y, dy, ay, index[:-1], index[1:])
    lam = step / REACH_LINKS
    A = sp.vstack([A1, A2, sp.identity(m) * lam]).tocsr()
    z = np.zeros((h, w), np.float32)
    z[f] = spsolve((A.T @ A).tocsc(), A.T @ np.r_[b1, b2, lam * scale * d[f]])
    z = cv2.resize(nearest(z, f), (W, H), interpolation=cv2.INTER_CUBIC)
    return z, scale


def rounded(z, figure, share=ROUND, step=4):
    """Fill flat places up until the figure is `share` as deep as a round body of its outline. Drawn cloth has little
    shading, so its normals give a cushion, and a turn of a cushion cannot be seen. Relief that is there already stays."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    H, W = figure.shape
    h, w = H // step, W // step
    f = cv2.resize(figure.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
    f[[0, -1]] = f[:, [0, -1]] = False
    m = int(f.sum())
    if not m:
        return z
    index = np.full((h, w), -1)
    index[f] = np.arange(m)
    rows, cols = [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        to = np.roll(index, (dy, dx), (0, 1))[f]
        rows.append(index[f][to >= 0])
        cols.append(to[to >= 0])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = sp.identity(m, format="csc") * 4 - sp.csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
    bulge = np.zeros((h, w), np.float32)
    bulge[f] = np.sqrt(np.maximum(spsolve(A, np.full(m, 2.0 * step * step)), 0))      # a round bar gets its radius
    small = cv2.resize(z.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    rim = f & ~_shrink(f, 1)
    base = pushpull(small, rim)                              # the height of the outline, carried inwards
    size = float(np.sqrt(m))
    extra = np.where(f, np.maximum(share * bulge - np.maximum(small - base, 0), 0), 0).astype(np.float32)
    extra = _smooth_in(extra, f, max(0.03 * size, 1))
    # A sheet takes the height of its outline from a few px inside, so there it must be smooth: start further in.
    k = np.clip((_edt(f) - 8 / step) / (0.1 * size), 0, 1)
    extra *= k * (2 - k)
    return z + cv2.resize(nearest(extra, f), (W, H), interpolation=cv2.INTER_CUBIC)


# -- reading --------------------------------------------------------------------------------------
def _image(path, flags=cv2.IMREAD_COLOR):
    im = cv2.imread(str(path), flags)
    if im is None:
        raise ValueError(f"cannot read {path}")
    return im


def read_bundle(folder, figure=None):
    """The flat-lit bundle as arrays: source, composite normals, backdrop, layers in front of the figure, figure layers."""
    folder = Path(folder)
    folder = folder.parent if folder.is_file() else folder
    doc = json.loads((folder / "flatlit.json").read_text(encoding="utf-8"))
    if doc.get("schema") != "artpipe.flatlit/1":
        raise ValueError(f"{folder} is not an artpipe.flatlit/1 bundle")
    W, H = doc["canvas"]["width"], doc["canvas"]["height"]
    groups = list(dict.fromkeys(l["group"][0] for l in doc["layers"] if l["group"]))
    if figure is None:
        if len(groups) > 1:
            raise ValueError(f"the bundle has several figures {groups}: set figure to one of them")
        # A picture split as one layer has no groups. That layer is the figure.
        figure = groups[0] if groups else doc["layers"][0]["name"] if len(doc["layers"]) == 1 else None
    elif figure not in groups and figure not in [l["name"] for l in doc["layers"]]:
        raise ValueError(f"no figure {figure!r}; the bundle has {groups or [l['name'] for l in doc['layers']]}")
    mine = [l for l in doc["layers"] if (l["group"][:1] == [figure] if figure in groups else l["name"] == figure)]
    if not mine:
        raise ValueError(f"the bundle has no figure group: set figure to one of {[l['name'] for l in doc['layers']]}")
    names = [l["name"] for l in mine]
    first = min(i for i, l in enumerate(doc["layers"]) if l["name"] in names)
    last = max(i for i, l in enumerate(doc["layers"]) if l["name"] in names)
    normal, behind = np.zeros((H, W, 3), np.float32), np.zeros((H, W, 3), np.float32)
    see = np.ones((H, W), np.float32)
    known = np.zeros((H, W), np.float32)                     # where layers behind the figure have paint
    rows, front = [], []
    for i in range(len(doc["layers"]) - 1, -1, -1):          # front to back, to know what is visible
        l = doc["layers"][i]
        part = {k: folder / l["files"][k] for k in ("albedo", "shading", "highlight", "normal", "mask")}
        a = _image(part["mask"], 0).astype(np.float32) / 255
        colour = np.minimum(_image(part["albedo"]).astype(np.float32) * _image(part["shading"]) / 255
                            + _image(part["highlight"]), 255)
        shown = a * see
        normal += (_image(part["normal"])[..., ::-1] / 127.5 - 1).astype(np.float32) * shown[..., None]
        see = see * (1 - a)
        if l["name"] in names:
            rows.insert(0, {"name": l["name"], "alpha": a, "shown": shown, "colour": colour})
        elif i > last:
            front.insert(0, {"name": l["name"], "alpha": shown})
    for i, l in enumerate(doc["layers"]):
        if l["name"] in names or i > last:
            continue
        files = {k: folder / l["files"][k] for k in ("albedo", "shading", "highlight", "mask")}
        a = _image(files["mask"], 0)[..., None] / 255.0
        known = 1 - (1 - known) * (1 - a[..., 0].astype(np.float32))
        behind = behind * (1 - a) + a * np.minimum(
            _image(files["albedo"]).astype(np.float32) * _image(files["shading"]) / 255 + _image(files["highlight"]), 255)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True) + 1e-6
    return {"source": _image(folder / doc["files"]["source"]), "normal": normal, "behind": behind.astype(np.float32), "known": known,
            "front": front, "layers": rows, "light": doc.get("light"), "figure": figure, "first": first}


def read_parts(path):
    """Rows of partsplit's elements.json, with parent and joint from tree.json beside it."""
    import layer_discover

    path = Path(path)
    rows, _ = layer_discover.load_elements(path)
    tree = {}
    if (path.parent / "tree.json").is_file():
        tree = {p["name"]: p for p in json.loads((path.parent / "tree.json").read_text(encoding="utf-8"))["parts"]}
    out = []
    for r in rows:
        t = tree.get(r["name"]) or r
        out.append({"name": r["name"], "mask": r["mask"] > 0.5, "parent": t.get("parent"), "joint": t.get("joint"),
                    "stratum": t.get("stratum")})
    return out


# -- the scene ------------------------------------------------------------------------------------
FLAT = 3                     # a cutout often goes flat this close to the picture's edge, so outlines are read from here inwards


def past_edges(alpha):
    """How a shape goes on past each edge that cuts it off: {side: (depth, cover, along) strips by depth and place on the edge}.
    The first FLAT rows of a strip lie inside the picture. The outline runs on from inside at its own slope and then bends
    outwards, so no strip of backdrop stays along the edge. The paint inside is mirrored."""
    sides = {}
    if not any(e.max() > 0.5 for e in (alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1])):
        return sides
    for side, inward in (("left", alpha.T), ("right", alpha.T[::-1]), ("top", alpha), ("bottom", alpha[::-1])):
        on = inward[:max(len(inward) // 4, 8)] > 0.5
        deep, long = on.shape
        place, k = np.arange(long, dtype=np.float32), np.arange(-FLAT, deep - FLAT, dtype=np.float32)[:, None]
        depth, cover = np.zeros((deep, long), np.float32), np.zeros((deep, long), np.float32)
        along = np.repeat(place[None], deep, 0)
        steps = np.flatnonzero(np.diff(np.pad(on[0].astype(int), 1)))
        middles = (steps[1:-1:2] + steps[2::2]) // 2         # each stretch rules the edge up to halfway to the next
        for i, (a, b) in enumerate(zip(steps[::2], steps[1::2])):
            ends = [(a, b)]
            while len(ends) < deep:                          # follow it inwards while it hangs together
                line, (p, q) = on[len(ends)], ends[-1]
                hit = np.flatnonzero(line[p:q])
                if not len(hit):
                    break
                gaps_left, gaps_right = np.flatnonzero(~line[:p + hit[0]]), np.flatnonzero(~line[p + hit[-1]:])
                ends.append((gaps_left[-1] + 1 if len(gaps_left) else 0,
                             p + hit[-1] + gaps_right[0] if len(gaps_right) else long))
            ends = np.array(ends, np.float32)

            def outline(e, sign):
                """Where this end of the stretch lies at every depth. `sign` turns it so that it grows towards the middle."""
                if ends[0, e] in (0, long):                  # it runs into the corner
                    return np.full((deep, 1), ends[0, e], np.float32)
                line = ends[FLAT:3 * FLAT + 1, e] * sign
                if len(line) < 3 or np.abs(np.diff(line)).max() > 8:
                    return np.full((deep, 1), ends[0, e], np.float32)
                slope, start = np.polyfit(np.arange(FLAT, FLAT + len(line)), line, 1)
                slope = np.clip(-slope, 0, 4)
                start = np.clip(line[0] + slope * FLAT if slope else start, ends[0, e] * sign, ends[0, e] * sign + 4 * FLAT)
                out = np.maximum(k, 0)
                rest = min(slope, 0.4)
                return sign * (start + np.minimum(k, 0) * slope + rest * out + (slope - rest) * 5 * (1 - np.exp(-out / 5)))
            zone = slice(middles[i - 1] if i else 0, middles[i] if i < len(middles) else long)
            x = place[zone]
            cover[:, zone] = np.clip(np.minimum(x - outline(0, 1) + 1, outline(1, -1) - x), 0, 1)
            turn = max(len(ends) - 1, 1)
            out = np.maximum(np.arange(deep) - FLAT, 0)
            back = np.minimum(turn - np.abs(turn - out % (2 * turn)), len(ends) - 1)
            depth[:, zone] = back[:, None]
            low, high = ends[back].T[..., None]
            along[:, zone] = np.clip(x, np.minimum(low + 2, (low + high) / 2), np.maximum(high - 3, (low + high) / 2))
        if len(steps):
            sides[side] = depth, cover, along
    return sides


def beyond(sides, uv, W, H):
    """(where to take the paint, how much of it counts) for points outside the picture or up to FLAT inside its edge."""
    from scipy import ndimage

    x, y = uv.T
    at, cover = np.stack([np.clip(x, 0, W - 1), np.clip(y, 0, H - 1)]), np.ones(len(uv), np.float32)
    for side, out, axis, last in (("left", -x, 0, 0), ("right", x - W + 1, 0, W - 1), ("top", -y, 1, 0), ("bottom", y - H + 1, 1, H - 1)):
        near = out > -FLAT
        if side not in sides:
            cover[out > 0] = 0
            continue
        if not near.any():
            continue
        depth, c, along = (ndimage.map_coordinates(s, [out[near] + FLAT, np.clip(uv[near, 1 - axis], 0, s.shape[1] - 1)], order=1, mode="nearest")
                           for s in sides[side])
        past, other = out[near] > 0, uv[near, 1 - axis]
        # Inside the picture only the outline of what the edge cuts is set right, other things there stay.
        cover[near] *= c
        corner = (other < 0) | (other > (W, H)[1 - axis] - 1)
        at[axis, near] = np.where(past, np.abs(last - depth), at[axis, near])
        at[1 - axis, near] = np.where(corner | ~past, at[1 - axis, near], along)
    return at.T, cover


class Scene:
    """Curved sheets of one figure, ready to turn. `turn` is "all" or part names with commas; what hangs from them goes along."""

    def __init__(self, bundle, depth, parts=None, turn="all", yaw=20.0, pitch=10.0, follow=0.3, order=None):
        self.src, self.light, self.follow = bundle["source"], bundle["light"], follow
        self.H, self.W = self.src.shape[:2]
        self.side = max(self.H, self.W)
        if depth.shape != (self.H, self.W):
            depth = cv2.resize(depth.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        self.normal = bundle["normal"]
        self._own_layers = parts is None
        if parts is None:
            parts = self._layer_parts(bundle["layers"])
        self.rows = {p["name"]: dict(p) for p in parts if p["mask"].sum() >= 30}
        if not self.rows:
            raise ValueError("no figure pixels")
        fig = np.any([r["mask"] for r in self.rows.values()], axis=0)
        self.figure = fig | (_shrink(_grow(fig, 3), 3) & (sum(b["alpha"] for b in bundle["front"]) < 0.5 if bundle["front"] else True))
        self._share_gaps()
        self.height, self.scale = solve_height(self.normal, depth, self.figure)
        self.height = rounded(self.height, self.figure)
        self.order = self._order(order)
        self._turned(turn)
        self._backdrop(bundle, depth)
        self._edges(bundle["layers"])
        self.reach = self._reach(yaw, pitch)
        margin = max([r["px"] for r in self.reach if r["part"] != "backdrop"] or [0])
        for i, name in enumerate(self.order):
            self._sheet(i, name, int(np.ceil(margin * 1.25)) + 6, bundle)

    @staticmethod
    def _layer_parts(layers):
        """Bundle layers as parts: visible pixels, no known parents."""
        top = np.argmax([l["shown"] for l in layers], axis=0)
        some = np.max([l["shown"] for l in layers], axis=0) > 0.4
        return [{"name": l["name"], "mask": (top == i) & some, "parent": None, "joint": None, "stratum": None}
                for i, l in enumerate(layers)]

    def _share_gaps(self):
        label = np.zeros((self.H, self.W), np.int32)
        for i, r in enumerate(self.rows.values()):
            label[r["mask"]] = i + 1
        self.label = nearest(label, label > 0)
        gap = self.figure & (label == 0)
        for i, r in enumerate(self.rows.values()):
            r["mask"] = (r["mask"] & (label == i + 1)) | (gap & (self.label == i + 1))

    def _step(self, name, others):
        """At each pixel of `others` close to `name`: how much nearer the other side is, and where that was measured."""
        m = self.rows[name]["mask"]
        core = _shrink(m, 2)
        core = core if core.sum() > 50 else m
        dist, idx = _edt(~m, return_indices=True)
        ring = (dist > 0) & (dist < 14) & others
        if not ring.any():
            return None, ring, dist
        inner = _shrink(others, 2)
        inside = _smooth_in(self.height, core, 4)
        outside = _smooth_in(self.height, inner if inner.sum() > 50 else others, 6)
        return _smooth_in(np.where(ring, outside - inside[idx[0], idx[1]], 0), ring, 8), ring, dist

    def _order(self, given):
        """Back to front. Caller's order, else front/back strands and the height step along shared borders."""
        names = list(self.rows)
        if given:
            if sorted(given) != sorted(names):
                raise ValueError(f"order must list every part once: {names}")
            return list(given)
        if self._own_layers:
            return names
        win = np.zeros((len(names), len(names)))             # win[i, j]: border px where i is in front of j
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i < j:
                    step, ring, _ = self._step(b, self.rows[a]["mask"])
                    if step is None:
                        continue
                    win[i, j] += float((step[ring] > 0).sum())
                    win[j, i] += float((step[ring] <= 0).sum())
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if self.rows[a]["stratum"] == "back" and self.rows[b]["stratum"] != "back":
                    win[i, j], win[j, i] = 0, max(win[i, j] + win[j, i], 1)
        left, out = list(range(len(names))), []
        while left:                                          # the part with the least in front-of claims goes next
            k = min(left, key=lambda i: (sum(win[i, j] - win[j, i] for j in left), i))
            left.remove(k)
            out.append(names[k])
        return out

    def _turned(self, turn):
        names = list(self.rows)
        if turn == "all":
            self.turned, self.main = set(), None
        else:
            wanted = [t.strip() for t in turn.split(",") if t.strip()]
            missing = [n for n in wanted if n not in names]
            if missing:
                raise ValueError(f"no part {missing}; the figure has {names}")
            self.turned = set(wanted)
            grew = True
            while grew:
                more = {n for n, r in self.rows.items() if r["parent"] in self.turned} - self.turned
                self.turned |= more
                grew = bool(more)
            self.main = wanted
        ys, xs = np.nonzero(self.figure)
        rim = lambda m: float(np.median(self.height[m & ~_shrink(m, 8)]))
        self.body_axis = (float(xs.mean()), float(ys.max()), rim(self.figure))
        if self.main:
            m = np.any([self.rows[n]["mask"] for n in self.main], axis=0)
            my, mx = np.nonzero(m)
            joint = next((self.rows[n]["joint"] for n in self.main if self.rows[n]["joint"]), None)
            if joint is None:                                # the border with what does not turn, else the lowest point
                rest = np.any([r["mask"] for n, r in self.rows.items() if n not in self.turned] or [np.zeros_like(m)], axis=0)
                touch = _grow(rest, 3) & m
                ty, tx = np.nonzero(touch) if touch.sum() > 20 else (np.array([my.max()]), np.array([mx.mean()]))
                joint = {"x": float(tx.mean()), "y": float(np.percentile(ty, 60))}
            self.joint = (float(joint["x"]), float(joint["y"]))
            self.axis = (float(mx.mean()), self.joint[1], rim(m))
            self.main_box = (int(my.min()), int(my.max()))

    def _backdrop(self, bundle, depth):
        """What is behind the figure. A band around the figure moves with it, so the backdrop below that band is filled:
        smoothly from the outside, and further in with the bundle's own fill where a layer behind the figure has one."""
        self.rim_px = max(6, int(round(RIM * self.side)))
        hole = _grow(self.figure, self.rim_px)
        smooth = pushpull(self.src, ~hole)
        k = np.clip((_edt(hole) - 4) / (0.05 * self.side), 0, 1)
        k = (k * np.clip(2 * bundle["known"] - 1, 0, 1))[..., None]
        inner = _grow(self.figure, 4)
        fill = smooth * (1 - k) + bundle["behind"] * k
        self.back = np.where(hole[..., None], fill, self.src).astype(np.float32)
        self.hole, self.inner = hole, inner
        z = pushpull(depth.astype(np.float32) * self.scale, ~hole)
        low, high = self.body_axis[2] - 0.6 * self.side, self.body_axis[2] + 0.15 * self.side
        self.back_z = cv2.GaussianBlur(np.clip(z, low, high), (0, 0), 6)
        front = np.zeros((self.H, self.W), np.float32)
        for l in bundle["front"]:
            front = front + l["alpha"] * (1 - front)
        self.front = np.dstack([self.src * front[..., None], front]).astype(np.float32) if front.any() else None

    def _edges(self, layers):
        """Soft outer edge from the bundle's alphas, true colour of half covered pixels, and the band that goes along."""
        inside = _shrink(self.figure, 3)
        soft = np.max([l["alpha"] for l in layers], axis=0)
        near = _grow(self.figure, 2)
        blur = cv2.GaussianBlur(self.figure.astype(np.float32), (0, 0), 0.9) * self.figure
        alpha = np.where(inside, 1, np.where(near, np.maximum(soft, blur), 0)).astype(np.float32)
        a = np.maximum(alpha, 0.35)[..., None]
        true = np.clip((self.src - (1 - a) * self.back) / a, 0, 255)
        colour = np.where(inside[..., None], self.src, true).astype(np.float32)
        self.colour = np.where((alpha > 0.35)[..., None], colour, nearest(colour, alpha > 0.35))
        self.alpha, self.near = alpha, near
        away = _edt(~self.figure)
        self.band = np.where(self.figure, 0, np.clip(1 - (away - 1) / (self.rim_px - 1), 0, 1)).astype(np.float32)
        if self.front is not None:
            self.band *= 1 - np.clip(self.front[..., 3], 0, 1)
            self.alpha = np.where(self.figure, self.alpha, self.alpha * (1 - np.clip(self.front[..., 3], 0, 1)))

    # -- movement ---------------------------------------------------------------------------------
    def place(self, name, gx, gy, z, pose):
        """Where points (gx, gy, z) of a part go. `pose` = (yaw, pitch, camera yaw, camera pitch)."""
        yaw, pitch, cam_yaw, cam_pitch = pose

        def move(yaw_, pitch_, axis):
            r = rotation(yaw_, pitch_)
            x, y, d = gx - axis[0], gy - axis[1], z - axis[2]
            # round forms keep their outline: the shrink of flat cards, 1 - cos, is taken back out
            return (x + r[0, 1] * y + r[0, 2] * d + axis[0], r[1, 0] * x + y + r[1, 2] * d + axis[1],
                    r[2, 0] * x + r[2, 1] * y + r[2, 2] * d + axis[2])

        if not self.turned:
            return (*move(yaw + cam_yaw, pitch + cam_pitch, self.body_axis), np.ones_like(gx))
        body = (yaw * self.follow + cam_yaw, pitch * self.follow / 2 + cam_pitch)
        bx, by, bz = move(*body, self.body_axis)
        if name not in self.turned:
            return bx, by, bz, np.zeros_like(gx)
        w = np.ones_like(gx)
        if name not in self.main:                            # long hair below the joint stays with the body
            tall = max(self.main_box[1] - self.main_box[0], 1)
            w = 1 - np.clip((gy - self.main_box[1] + 0.12 * tall) / (LAG * tall), 0, 1)
            w = w * w * (3 - 2 * w)
        r = rotation(*body)
        jx, jy = self.joint
        jz = float(self.height[int(np.clip(jy, 0, self.H - 1)), int(np.clip(jx, 0, self.W - 1))]) - self.body_axis[2]
        ox = r[0, 1] * (jy - self.body_axis[1]) + r[0, 2] * jz   # the joint goes where the body takes it
        oy = r[1, 0] * (jx - self.body_axis[0]) + r[1, 2] * jz
        hx, hy, hz = move(yaw + cam_yaw, pitch + cam_pitch, self.axis)
        return bx * (1 - w) + (hx + ox) * w, by * (1 - w) + (hy + oy) * w, bz * (1 - w) + hz * w, w

    def _reach(self, yaw, pitch):
        """How far each part in front moves off what is behind it, in px, at the widest asked angles."""
        poses = {(s * yaw, t * pitch, 0, 0) for s in (-1, 0, 1) for t in (-1, 0, 1)} - {(0, 0, 0, 0)}
        z = self.height
        rows = []
        for back in [*self.rows, "backdrop"]:
            m = self.rows[back]["mask"] if back != "backdrop" else ~self.figure
            if not m.any():
                continue
            dist, idx = _edt(~m, return_indices=True)
            soft = cv2.GaussianBlur(dist.astype(np.float32), (0, 0), 3)
            nx, ny = cv2.Sobel(soft, 5, 1, 0), cv2.Sobel(soft, 5, 0, 1)
            size = np.hypot(nx, ny) + 1e-6
            core = _shrink(m, 4)
            zb = nearest(z, core) if back != "backdrop" and core.any() else z
            for front in self.rows:
                if front == back:
                    continue
                y, x = np.nonzero(self.rows[front]["mask"] & (dist > 0) & (dist <= 3))
                if len(y) < 40:
                    continue
                if back != "backdrop":
                    core_f = _shrink(self.rows[front]["mask"], 4)
                    zf = nearest(z, core_f) if core_f.any() else z
                    k = zf[y, x] > zb[y, x]
                    y, x = y[k], x[k]
                    if len(y) < 40:
                        continue
                by, bx = idx[0][y, x], idx[1][y, x]
                n1, n2 = (nx / size)[y, x], (ny / size)[y, x]
                most = 0.0
                for pose in poses:
                    fx, fy, _, _ = self.place(front, x.astype(float), y.astype(float), z[y, x], pose)
                    gx, gy = bx.astype(float), by.astype(float)
                    if back != "backdrop":
                        gx, gy, _, _ = self.place(back, gx, gy, z[by, bx], pose)
                    move = (fx - x - gx + bx) * n1 + (fy - y - gy + by) * n2
                    most = max(most, float(np.percentile(np.maximum(move, 0), 95)))
                rows.append({"part": back, "behind": front, "px": int(np.ceil(most))})
        return sorted(rows, key=lambda r: -r["px"])

    # -- sheets -----------------------------------------------------------------------------------
    def _sheet(self, i, name, margin, bundle):
        row = self.rows[name]
        m0, others = row["mask"], self.figure & ~row["mask"]
        mine = nearest(self.label, self.label > 0) == list(self.rows).index(name) + 1
        m = m0 | (mine & self.near & ~self.figure)
        core = _shrink(m0, 6)
        core = core if core.sum() > 200 else m0
        low, high = np.percentile(self.height[core], [4, 99.5])
        z = nearest(_smooth_in(np.clip(self.height, low, high), core, 2.5), core)
        soft = cv2.GaussianBlur(z, (0, 0), 10)               # along the outline too, or a turn makes it waver
        t = np.clip(_edt(core) / 10, 0, 1)
        z = (z * t + soft * (1 - t)).astype(np.float32)

        step, ring, dist = self._step(name, others)
        ext = m | ((dist < 4) & others)
        deep = _shrink(self.figure, margin * 0.7)            # hidden paint never peeks out past the figure's outline
        may = deep
        if ring.any():
            later = np.zeros_like(m)
            for k in self.order[i + 1:]:
                later |= self.rows[k]["mask"]
            near_step, near_later = nearest(np.where(ring, step, 0), ring), nearest(later, ring)
            under = (near_step > 12) | ((near_step > -12) & near_later)      # this part is the one behind here
            pad = np.pad(m, margin)
            closed = (_edt(pad | (_edt(~pad) <= margin)) > margin)[margin:-margin, margin:-margin]
            at_joint = np.zeros_like(m)
            for child in self.rows.values():
                if child["parent"] == name and child["joint"]:
                    yy, xx = np.ogrid[:self.H, :self.W]
                    r2 = 0.1225 * child["mask"].sum()
                    at_joint |= (xx - child["joint"]["x"]) ** 2 + (yy - child["joint"]["y"]) ** 2 < r2
            may = closed | deep | at_joint
            ext |= (dist < margin) & others & under & may
        inner = _shrink(m0, 9)
        inner = inner if inner.sum() > 200 else core
        flat = cv2.GaussianBlur(nearest(self.src, inner).astype(np.float32), (0, 0), 5)      # past the drawn outline
        t = np.clip((dist - 0.5) / 2.5, 0, 1)[..., None]
        colour = np.where(m[..., None], self.colour, nearest(self.colour, m) * (1 - t) + flat * t).astype(np.float32)
        row["filled"] = None
        if self._own_layers:                                 # the layer's own hidden paint, where it has some
            layer = next(l for l in bundle["layers"] if l["name"] == name)
            own = (layer["alpha"] > 0.6) & ~m & others & may
            colour = np.where(own[..., None], layer["colour"], colour)
            ext |= own
            row["filled"] = own
        hidden = cv2.GaussianBlur(ext.astype(np.float32), (0, 0), 0.8)
        edge = _grow(~self.figure, 4) & m
        hidden = np.where(edge, self.alpha, np.where(self.near | ext, hidden, 0)).astype(np.float32)
        shown = np.minimum(hidden, cv2.GaussianBlur(_grow(m, 1).astype(np.float32), (0, 0), 0.8))
        band = self.band * mine
        row.update(z=z, n=nearest(self.normal, core), ext=ext | (band > 0), past=past_edges(hidden),
                   under=np.dstack([colour * hidden[..., None], hidden]).astype(np.float32),
                   shown=np.dstack([colour * shown[..., None], shown]).astype(np.float32),
                   band=np.dstack([self.src * band[..., None], band]).astype(np.float32))

    # -- light ------------------------------------------------------------------------------------
    def _shade(self, normals):
        key, lum = self.light["key"], np.array([0.2126, 0.7152, 0.0722])
        ambient = float(np.array(self.light["ambient"]) @ lum)
        strength = float(np.array(key["colour"]) @ lum) * key["intensity"]
        return ambient + 0.12 + strength * np.maximum(normals @ np.array(key["direction"], float), 0)

    def _gain(self, normals, w, pose):
        """New over old shading of the turned normals under the light that stays, as a factor on stored sRGB values."""
        yaw, pitch, cam_yaw, cam_pitch = pose
        flip = np.array([[1, -1, 1], [-1, 1, -1], [1, -1, 1]])               # normals have y up

        def turned(a, b):
            return normals @ (rotation(a, b) * flip).T

        head = turned(yaw + cam_yaw, pitch + cam_pitch)
        body = turned(yaw * self.follow + cam_yaw, pitch * self.follow / 2 + cam_pitch) if self.turned else head
        n = head * w[..., None] + body * (1 - w[..., None])
        return (np.clip(self._shade(n) / self._shade(normals), 0.55, 1.6) ** (1 / 2.4)).astype(np.float32)

    # -- drawing ----------------------------------------------------------------------------------
    def grid(self, step, pad=0):
        gy, gx = np.mgrid[-pad:self.H + step + pad:step, -pad:self.W + step + pad:step].astype(np.float32)
        return gx, gy, np.clip(gy.astype(int), 0, self.H - 1), np.clip(gx.astype(int), 0, self.W - 1)

    def frame(self, pose, *, relight=True, fine=1, backdrop=True):
        """One BGR uint8 picture. `fine` is the supersampling; `backdrop=False` returns BGRA of the figure alone."""
        pose = tuple(float(v) for v in (*pose, 0, 0)[:4])
        H, W = self.H, self.W
        out = np.zeros((H, W, 4), np.float32)
        still = pose[2] == pose[3] == 0
        front = self.front
        if backdrop:
            back = np.dstack([self.back, np.full((H, W), 1, np.float32)])
            if not still:
                pad = 8 * GRID * 4
                gx, gy, iy, ix = self.grid(GRID * 2, pad)
                r = rotation(pose[2], pose[3])
                d = self.back_z[iy, ix] - self.body_axis[2]
                uv = _raster(gx + r[0, 2] * d, gy + r[1, 2] * d, d, np.ones(gx.shape, bool), W, H, GRID * 2, -pad)
                back = cv2.remap(back, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                front = None if front is None else cv2.remap(front, uv[..., 0], uv[..., 1], cv2.INTER_CUBIC,
                                                             borderMode=cv2.BORDER_REPLICATE)
            out = back
        first, last, q = [], [], (fine - 1) / 2
        for name in self.order:
            row = self.rows[name]
            # A figure cut off by the picture goes on past the edge as far as it moves, so a turn never uncovers what is behind.
            gx, gy, iy, ix = self.grid(GRID * 4)
            X, Y, _, _ = self.place(name, gx, gy, row["z"][iy, ix], pose)
            pad = GRID * (int(1.3 * max(np.abs(X - gx).max(), np.abs(Y - gy).max()) / GRID) + 2)
            gx, gy, iy, ix = self.grid(GRID, pad)
            X, Y, Z, w = self.place(name, gx, gy, row["z"][iy, ix], pose)
            ok = cv2.dilate(row["ext"][iy, ix].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            x0 = int(np.clip(np.floor(X[ok].min()) - 2, 0, W - 2))
            y0 = int(np.clip(np.floor(Y[ok].min()) - 2, 0, H - 2))
            x1 = int(np.clip(np.ceil(X[ok].max()) + 3, x0 + 2, W))
            y1 = int(np.clip(np.ceil(Y[ok].max()) + 3, y0 + 2, H))
            uv = _raster((X - x0) * fine + q, (Y - y0) * fine + q, Z, ok, (x1 - x0) * fine, (y1 - y0) * fine, GRID, -pad)
            gain = None
            if relight and self.light:
                gain = cv2.remap(self._gain(row["n"][iy, ix], w, pose), (uv[..., 0] + pad) / GRID, (uv[..., 1] + pad) / GRID,
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            drawn = uv[..., 0] > -1e3
            out_there = drawn & ((uv < FLAT) | (uv > (W - 1 - FLAT, H - 1 - FLAT))).any(-1)
            uv[out_there], cover = beyond(row["past"], uv[out_there], W, H)
            for key, group in (("band", first), ("under", first), ("shown", last)):
                if key == "band" and not backdrop:
                    continue
                t = cv2.remap(row[key], uv[..., 0], uv[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
                if gain is not None and key != "band":
                    t[..., :3] *= gain[..., None]
                t[out_there] *= cover[:, None]
                t = cv2.resize(t, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) if fine > 1 else t
                t[..., 3] = np.clip(t[..., 3], 0, 1)
                t[..., :3] = np.clip(t[..., :3], 0, 255 * t[..., 3:])
                group.append((0 if key == "band" else 1, t, slice(y0, y1), slice(x0, x1)))
        for _, t, ys, xs in sorted(first, key=lambda g: g[0]) + last:
            out[ys, xs] = out[ys, xs] * (1 - t[..., 3:]) + t
        if backdrop and front is not None:
            a = np.clip(front[..., 3:], 0, 1)
            out = out * (1 - a) + front
        if backdrop:
            return np.clip(np.rint(out[..., :3]), 0, 255).astype(np.uint8)
        a = np.clip(out[..., 3:], 0, 1)
        return np.clip(np.rint(np.dstack([out[..., :3] / np.maximum(a, 1e-4), a * 255])), 0, 255).astype(np.uint8)


def _raster(vx, vy, vz, ok, W, H, step, origin=0):
    """Texture coordinates (source px) of a grid sheet drawn into W x H; the nearer surface wins."""
    r, c = vx.shape
    gy, gx = np.mgrid[0:r, 0:c].astype(np.float32) * step + origin
    a = np.arange(r * c).reshape(r, c)
    q = ok[:-1, :-1] | ok[1:, :-1] | ok[:-1, 1:] | ok[1:, 1:]
    A, B, C, D = a[:-1, :-1][q], a[:-1, 1:][q], a[1:, :-1][q], a[1:, 1:][q]
    tri = np.r_[np.c_[A, B, C], np.c_[B, D, C]]
    tri = tri[np.argsort(vz.ravel()[tri].mean(1), kind="stable")]
    return draw_triangles(vx.ravel()[tri], vy.ravel()[tri], gx.ravel()[tri], gy.ravel()[tri], W, H)


def draw_triangles(X, Y, U, V, W, H, empty=-1e4):
    """Interpolate (U, V) over triangles (n x 3 arrays) in the given order, later over earlier."""
    uv = np.full((H * W, 2), empty, np.float32)
    x0, y0 = np.ceil(np.maximum(X.min(1), 0) - 1e-4), np.ceil(np.maximum(Y.min(1), 0) - 1e-4)
    bw = np.floor(np.minimum(X.max(1), W - 1) + 1e-4) - x0 + 1
    bh = np.floor(np.minimum(Y.max(1), H - 1) + 1e-4) - y0 + 1
    det = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    ti = np.nonzero((np.abs(det) > 1e-3) & (bw > 0) & (bh > 0))[0]
    if not len(ti):
        return uv.reshape(H, W, 2)
    n = (bw[ti] * bh[ti]).astype(int)
    t = np.repeat(ti, n)
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    px, py = x0[t] + off % bw[t], y0[t] + off // bw[t]
    l1 = ((px - X[t, 0]) * (Y[t, 2] - Y[t, 0]) - (X[t, 2] - X[t, 0]) * (py - Y[t, 0])) / det[t]
    l2 = ((X[t, 1] - X[t, 0]) * (py - Y[t, 0]) - (px - X[t, 0]) * (Y[t, 1] - Y[t, 0])) / det[t]
    k = (l1 >= -1e-4) & (l2 >= -1e-4) & (l1 + l2 <= 1 + 1e-4)
    t, l1, l2, p = t[k], l1[k], l2[k], (py[k] * W + px[k]).astype(int)
    uv[p, 0] = U[t, 0] + l1 * (U[t, 1] - U[t, 0]) + l2 * (U[t, 2] - U[t, 0])
    uv[p, 1] = V[t, 0] + l1 * (V[t, 1] - V[t, 0]) + l2 * (V[t, 2] - V[t, 0])
    return uv.reshape(H, W, 2)


# -- movement paths -------------------------------------------------------------------------------
def poses(angles=None, path=None):
    """The list of (yaw, pitch, camera yaw, camera pitch) to draw, and fps for a path. The step's plan.py checks the values."""
    if angles is not None:
        return [tuple(float(v) for v in (*a, 0, 0)[:4]) for a in angles], None
    p = {"yaw": 20.0, "pitch": 5.0, "camera": 2.0, "seconds": 4.0, "fps": 24, **path}
    count = int(round(p["seconds"] * p["fps"]))
    t = 2 * np.pi * np.arange(count) / count                 # a loop: side to side, a nod at twice the pace; the camera adds to the turn, a little late
    return [(float(p["yaw"] * np.sin(a)), float(p["pitch"] * np.sin(2 * a)), float(p["camera"] * np.sin(a - 0.6)),
             float(0.4 * p["camera"] * np.sin(2 * a - 0.6))) for a in t], int(p["fps"])


# -- the step -------------------------------------------------------------------------------------
def run_step(step, dest, resolve):
    """Write frames/, preview.png, mesh/ and turn.json."""
    import turn3d_mesh

    dest = Path(dest)
    todo, fps = poses(step.get("angles"), step.get("path"))
    bundle = read_bundle(resolve(step["bundle"]), step.get("figure"))
    parts = read_parts(resolve(step["parts"])) if step.get("parts") else None
    H, W = bundle["source"].shape[:2]
    if step.get("depth"):
        depth = _image(resolve(step["depth"]), cv2.IMREAD_UNCHANGED).astype(np.float32)
        depth, made = depth[..., 0] if depth.ndim == 3 else depth, "given"
    else:
        import layer_depth
        source = dest / "depth_input.png"
        cv2.imwrite(str(source), bundle["source"])
        depth, made = np.asarray(layer_depth.estimate([source], device="cpu")[0], np.float32), "Depth Anything V2 Small, CPU"
        source.unlink()
    if float(np.ptp(depth)) <= 0:
        raise ValueError("the depth picture is one flat value")
    yaw = max(max(abs(p[0]) for p in todo), 5.0)
    pitch = max(max(abs(p[1]) for p in todo), 5.0)
    scene = Scene(bundle, depth, parts, turn=step.get("turn", "all"), yaw=yaw, pitch=pitch,
                  follow=float(step.get("follow", 0.3)), order=step.get("order"))
    if step.get("light"):
        scene.light = {"key": {"direction": (np.array(step["light"], float) / np.linalg.norm(step["light"])).tolist(),
                               "colour": [1, 1, 1], "intensity": 0.75}, "ambient": [0.35, 0.35, 0.35]}
    (dest / "frames").mkdir(parents=True, exist_ok=True)
    shown = []
    marks = set(np.linspace(0, len(todo) - 1, min(len(todo), 6)).round().astype(int).tolist())
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:                      # numpy and OpenCV let other threads run
        # Where the surface folds behind itself, single samples leave a dotted line. Large pictures hide it and cost memory.
        fine = 3 if max(W, H) <= 1024 else 2 if max(W, H) <= 1536 else 1
        drawn = pool.map(lambda pose: scene.frame(pose, relight=bool(step.get("relight", True)), fine=fine), todo)
        for i, im in enumerate(drawn):
            cv2.imwrite(str(dest / "frames" / f"{i:04d}.png"), im)
            if i in marks:
                shown.append(cv2.resize(im, (max(int(W * 480 / H), 1), 480), interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(dest / "preview.png"), np.hstack(shown))
    mesh = turn3d_mesh.export(scene, dest / "mesh", yaw, pitch) if step.get("mesh", True) else None
    doc = {"schema": SCHEMA, "canvas": {"width": W, "height": H}, "figure": bundle["figure"], "depth": made,
           "turn": step.get("turn", "all"), "turned": sorted(scene.turned) or "all", "order": scene.order, "fps": fps,
           "frames": [{"file": f"frames/{i:04d}.png", "yaw": round(p[0], 2), "pitch": round(p[1], 2), "camera": [round(p[2], 2), round(p[3], 2)]}
                      for i, p in enumerate(todo)],
           "uncovered_px": scene.reach, "mesh": mesh}
    (dest / "turn.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return dest / "preview.png"
