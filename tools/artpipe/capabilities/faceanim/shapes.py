"""Make the shapes Jaw and Blink for a head that has none.

Everything is measured in the world at rest, front along +Z, up along +Y. The head is drawn from the front, the mouth and
the eyes are found in that picture, and the surface under them is refined before it moves.

- Jaw: the surface is cut along the line between the lips. What lies below follows the jaw and fades out towards the
  cheeks, the ears and the neck. Lips that are closed skin get a dark pocket behind them, modelled lips show what is there.
- Blink: an eyeball that is a piece of its own gets lids, two shells round the ball that turn over it. An eye that is part
  of the skin closes to a line."""
import numpy as np

import glb_animation
import glbcheck

VIEW = 768              # side of the picture the face is looked for in
OPEN = .44              # opening at weight 1, as a share of the mouth's width
FINE = 14               # edges across half a mouth
LID = 1.05              # radius of a lid, as a share of the ball's
RING = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
GROWTH = 400_000        # triangles the refinement may add


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def bone_matrices(doc, values, node, worlds):
    skin = doc["skins"][node["skin"]]
    bones = np.array([worlds[j] for j in skin["joints"]])
    if "inverseBindMatrices" in skin:
        bones = bones @ np.reshape(values(skin["inverseBindMatrices"]), (-1, 4, 4)).transpose(0, 2, 1)
    return bones


class Head:
    """The triangles of a model as one mesh in world space. New vertices remember the two they lie between."""

    def __init__(self, path):
        self.doc, self.blob, _ = glbcheck._parse_glb_container(path)
        self.buffer = glb_animation.binary_buffer(path, self.doc)
        doc = self.doc
        stack, worlds, order = [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)].get("nodes", [])], {}, []
        while stack:
            i, up = stack.pop()
            worlds[i] = up @ glbcheck._node_local_matrix(doc["nodes"][i], i, [])
            order.append(i)
            stack.extend((c, worlds[i]) for c in doc["nodes"][i].get("children", []))
        self.parts, points, turns, faces, owner, start, used = [], [], [], [], [], 0, set()
        for i in sorted(order):
            node = doc["nodes"][i]
            if "mesh" not in node or node["mesh"] in used:
                continue
            used.add(node["mesh"])
            bones = bone_matrices(doc, self.values, node, worlds) if "skin" in node else None
            for k, prim in enumerate(doc["meshes"][node["mesh"]]["primitives"]):
                if prim.get("mode", 4) != 4:
                    continue
                local = np.asarray(self.values(prim["attributes"]["POSITION"]), float)
                index = self.values(prim["indices"]) if "indices" in prim else np.arange(len(local))
                turn = np.broadcast_to(worlds[i][:3, :3], (len(local), 3, 3))
                shift = np.broadcast_to(worlds[i][:3, 3], (len(local), 3))
                if bones is not None and "JOINTS_0" in prim["attributes"]:
                    joints, weights = self.skin(prim)
                    turn = np.einsum("nk,nkij->nij", weights, bones[joints, :3, :3])
                    shift = np.einsum("nk,nki->ni", weights, bones[joints, :3, 3])
                points.append(np.einsum("nij,nj->ni", turn, local) + shift)
                turns.append(turn)
                faces.append(np.asarray(index).astype(int).reshape(-1, 3) + start)
                owner.append(np.full(len(local), len(self.parts)))
                self.parts.append(dict(mesh=node["mesh"], prim=k, node=i, count=len(local)))
                start += len(local)
        if not self.parts:
            raise ValueError("The model has no triangles")
        self.points, self.turns = np.vstack(points), np.vstack(turns)
        self.faces, self.owner = np.vstack(faces), np.concatenate(owner)
        self.made = []          # batches of (first new index, a, b, t)
        self.extra = []         # new pieces: lids and the pocket of a mouth

    def values(self, index):
        row = self.doc["accessors"][index]
        if row["type"] == "MAT4":
            row = {**row, "type": "SCALAR", "count": row["count"] * 16}
        read = lambda part: glbcheck._read_accessor_array(0, [part], self.doc["bufferViews"], [self.blob])
        sparse = row.get("sparse")
        if "bufferView" in row:
            found = read(row)
        elif sparse is None and "KHR_draco_mesh_compression" in self.doc.get("extensionsUsed", ()):
            found = None
        else:           # glTF: without a buffer view all values are zero, and only the sparse ones differ
            wide = glbcheck._ACCESSOR_TYPES[row["type"]]
            found = np.zeros((row["count"], wide) if wide > 1 else row["count"], glbcheck._COMPONENT_TYPES[row["componentType"]][1])
        if found is None:
            raise ValueError("Shapes are made on uncompressed models. Pack the finished head instead")
        if sparse is not None:
            found = found.copy()
            at = read({**sparse["indices"], "count": sparse["count"], "type": "SCALAR"})
            found[at.astype(int)] = read({**row, **{"byteOffset": 0}, **sparse["values"], "count": sparse["count"]})
        scale = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}.get(row["componentType"], 1) if row.get("normalized") else 1
        return found / scale if scale != 1 else found

    def skin(self, prim):
        a = prim["attributes"]
        sets = [k for k in range(8) if f"JOINTS_{k}" in a and f"WEIGHTS_{k}" in a]
        joints = np.hstack([self.values(a[f"JOINTS_{k}"]) for k in sets]).astype(int)
        weights = np.hstack([self.values(a[f"WEIGHTS_{k}"]) for k in sets]).astype(float)
        return joints, weights / np.maximum(weights.sum(1, keepdims=True), 1e-9)

    def between(self, a, b, t):
        """New vertices on the edges a-b."""
        first, t = len(self.points), np.asarray(t, float)
        self.points = np.vstack((self.points, self.points[a] * (1 - t[:, None]) + self.points[b] * t[:, None]))
        self.turns = np.concatenate((self.turns, self.turns[a] * (1 - t[:, None, None]) + self.turns[b] * t[:, None, None]))
        self.owner = np.concatenate((self.owner, self.owner[a]))
        self.made.append((first, a, b, t))
        return np.arange(first, first + len(a))

    def split(self, where):
        """One round of halving the edges `where(ends a, ends b)` picks. Both sides of a seam decide alike."""
        f = self.faces
        flags = np.stack([where(self.points[f[:, k]], self.points[f[:, (k + 1) % 3]]) for k in range(3)], 1)
        hit = flags.any(1)
        if not hit.any():
            return False
        f, flags, keep = f[hit], flags[hit], f[~hit]
        pairs = np.sort(np.stack([f, np.roll(f, -1, 1)], 2)[flags], 1)
        pairs, back = np.unique(pairs, axis=0, return_inverse=True)
        mid = np.full(f.shape, -1)
        mid[flags] = self.between(pairs[:, 0], pairs[:, 1], np.full(len(pairs), .5))[back.reshape(-1)]
        out, count = [keep], flags.sum(1)
        for k in range(3):
            a, b, c = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
            ab, bc, ca = mid[:, k], mid[:, (k + 1) % 3], mid[:, (k + 2) % 3]
            one = (count == 1) & flags[:, k]
            out += [np.stack(x, 1)[one] for x in ((a, ab, c), (ab, b, c))]
            two = (count == 2) & ~flags[:, (k + 2) % 3]
            out += [np.stack(x, 1)[two] for x in ((ab, b, bc), (a, ab, bc), (a, bc, c))]
        three = count == 3
        a, b, c, ab, bc, ca = (x[three] for x in (*f.T, *mid.T))
        out += [np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        self.faces = np.vstack(out)
        return True

    def pieces(self):
        """Number of the connected piece of every vertex. Seams hold a piece together."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        size = np.ptp(self.points, axis=0).max()
        _, spot = np.unique(np.round(self.points / size * 2e5).astype(np.int64), axis=0, return_inverse=True)
        spot = spot.reshape(-1)
        a, b = spot[self.faces[:, [0, 1]]].reshape(-1), spot[self.faces[:, [1, 2]]].reshape(-1)
        n = spot.max() + 1
        return connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)[1][spot]


# -- the picture from the front ---------------------------------------------------------------------
def surface_colour(head):
    """Function of (faces, corner shares): the base colour there, sRGB 0 to 1."""
    from io import BytesIO
    from PIL import Image
    doc, looks = head.doc, []
    for part in head.parts:
        prim = doc["meshes"][part["mesh"]]["primitives"][part["prim"]]
        material = doc.get("materials", [{}])[prim["material"]] if "material" in prim else {}
        pbr = material.get("pbrMetallicRoughness", {})
        factor = np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3], float) ** (1 / 2.2)
        picture = uv = None
        slot = pbr.get("baseColorTexture")
        if slot and f"TEXCOORD_{slot.get('texCoord', 0)}" in prim["attributes"]:
            image = doc["images"][doc["textures"][slot["index"]]["source"]] if "source" in doc["textures"][slot["index"]] else {}
            if "bufferView" in image:
                view = doc["bufferViews"][image["bufferView"]]
                at = view.get("byteOffset", 0)
                with Image.open(BytesIO(head.blob[at:at + view["byteLength"]])) as im:
                    im = im.convert("RGB")
                    im.thumbnail((2048, 2048))
                    picture = np.asarray(im) / 255
                uv = head.values(prim["attributes"][f"TEXCOORD_{slot.get('texCoord', 0)}"])
        looks.append((factor, picture, uv))
    starts = np.r_[0, np.cumsum([p["count"] for p in head.parts])]

    def at(corners, shares, owner):
        out = np.empty((len(corners), 3))
        for k, (factor, picture, uv) in enumerate(looks):
            mine = owner == k
            if not mine.any():
                continue
            out[mine] = factor
            if picture is not None:
                q = np.einsum("nk,nkj->nj", shares[mine], uv[corners[mine] - starts[k]])
                h, w = picture.shape[:2]
                x, y = ((q % 1) * [w, h]).astype(int).T
                out[mine] = picture[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] * factor
        return out
    return at


class View:
    """The head as seen from the front: `rgb`, `depth` (world z, nan beside it). `box` is (x0, y0, x1, y1) in the world."""

    def __init__(self, head, box=None, side=VIEW):
        lo, hi = head.points.min(0), head.points.max(0)
        x0, y0, x1, y1 = box or (lo[0], lo[1], hi[0], hi[1])
        span = max(x1 - x0, y1 - y0) * 1.08
        self.k = side / span
        self.x0, self.y1 = (x0 + x1) / 2 - span / 2, (y0 + y1) / 2 + span / 2
        faces = head.faces
        tri = head.points[faces]
        flat = self.pixel(tri[..., :2])
        inside = (flat.max(1) > 0).all(1) & (flat.min(1) < side).all(1)
        faces, tri, flat = faces[inside], tri[inside], flat[inside]
        e, g = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
        area = np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) / 2
        count = np.ceil(np.minimum(area, side * side) * 3).astype(int) + 1
        count = np.maximum(1, (count * min(1, 9e6 / count.sum())).astype(int))
        which = np.repeat(np.arange(len(faces)), count)
        r = np.random.default_rng(0).random((len(which), 2))
        r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
        shares = np.column_stack((1 - r.sum(1), r)).astype(np.float32)
        p = np.einsum("nk,nkj->nj", shares, tri[which].astype(np.float32))
        xy = np.floor(self.pixel(p[:, :2])).astype(int)
        ok = ((xy >= 0) & (xy < side)).all(1)
        which, shares, z, spot = which[ok], shares[ok], p[ok, 2], xy[ok, 1] * side + xy[ok, 0]
        order = np.lexsort((z, spot))
        last = order[np.r_[spot[order][1:] != spot[order][:-1], True]]
        which, shares, z, spot = which[last], shares[last], z[last], spot[last]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        light = np.array([-.35, .55, .76])
        glow = .4 + .6 * np.clip(normal[which] @ light, 0, 1)
        colour = surface_colour(head)(faces[which], shares, head.owner[faces[which, 0]])
        self.rgb, self.bare, self.depth = np.full((side * side, 3), .9), np.full((side * side, 3), np.nan), np.full(side * side, np.nan)
        self.rgb[spot], self.bare[spot], self.depth[spot] = colour * glow[:, None], colour, z
        self.rgb, self.bare, self.depth = (a.reshape(side, side, *a.shape[1:]) for a in (self.rgb, self.bare, self.depth))
        self.side = side
        self._fill()

    def _fill(self):
        """Pixels no sample hit, or only one of a surface behind, take the nearest point of the pixels round them."""
        import cv2
        far = np.where(np.isfinite(self.depth), self.depth, -1e9).astype(np.float32)
        front = cv2.morphologyEx(far, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        hole = front > far + .02 * max(1e-9, np.nanmax(self.depth) - np.nanmin(self.depth))
        y, x = np.nonzero(hole)
        near = np.stack([far[np.clip(y + b, 0, self.side - 1), np.clip(x + a, 0, self.side - 1)] for a, b in RING])
        a, b = np.array(RING)[near.argmax(0)].T if len(y) else (y, x)
        v, u = np.clip(y + b, 0, self.side - 1), np.clip(x + a, 0, self.side - 1)
        for picture in (self.rgb, self.bare, self.depth):
            picture[y, x] = picture[v, u]

    def pixel(self, xy):
        return (np.asarray(xy) - [self.x0, self.y1]) * [self.k, -self.k]

    def world(self, xy):
        return np.asarray(xy) / [self.k, -self.k] + [self.x0, self.y1]

    def front(self, x, y, blur=0):
        """World z of the front surface at world points, nan beside the head."""
        import cv2
        depth = self.depth
        if blur:
            size = max(3, 2 * round(blur * self.k) + 1)
            there = np.isfinite(depth)
            soft = cv2.blur(np.where(there, depth, 0), (size, size)) / np.maximum(cv2.blur(there.astype(float), (size, size)), 1e-6)
            depth = np.where(there, soft, np.nan)
        u, v = np.clip(self.pixel(np.stack((np.ravel(x), np.ravel(y)), 1)).astype(int), 0, self.side - 1).T
        return depth[v, u].reshape(np.shape(x))

    def save(self, path):
        from PIL import Image
        Image.fromarray((np.clip(self.rgb, 0, 1) * 255).astype(np.uint8)).save(path)


# -- where the face is ------------------------------------------------------------------------------
def balls(head, label=None):
    """Pieces that are a ball or most of one: [(centre, radius, piece)], largest first."""
    label = head.pieces() if label is None else label
    order = np.argsort(label, kind="stable")
    out = []
    for ids in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
        p = head.points[ids]
        size = np.ptp(p, axis=0)
        if len(p) < 24 or size.min() < .3 * size.max():
            continue
        # |p|^2 = 2 c.p + (r^2 - |c|^2)
        origin = p.mean(0)
        q = p - origin
        fit = np.linalg.lstsq(np.column_stack((2 * q, np.ones(len(q)))), (q ** 2).sum(1), rcond=None)[0]
        r = float(np.sqrt(max(fit[3] + fit[:3] @ fit[:3], 0)))
        if r > 0 and np.abs(np.linalg.norm(q - fit[:3], axis=1) - r).max() < .12 * r and size.max() > 1.2 * r:
            out.append((origin + fit[:3], float(np.linalg.norm(q - fit[:3], axis=1).max()), int(label[ids[0]])))
    return sorted(out, key=lambda b: -b[1])


def pairs(found, wide, visible):
    """Two balls of one size side by side in front of a head: eyes, also where no face finder reads the head."""
    best = []
    for i, a in enumerate(found):
        for b in found[i + 1:]:
            apart = abs(a[0][0] - b[0][0])
            if (.02 * wide < a[1] < .4 * wide and abs(a[1] - b[1]) < .15 * a[1] and apart > 1.6 * a[1]
                    and abs(a[0][1] - b[0][1]) < .5 * a[1] and abs(a[0][2] - b[0][2]) < a[1] and visible(a) and visible(b)):
                best.append((a[1], [a, b]))
    return max(best, key=lambda x: x[0])[1] if best else []


def eye_box(view, at, apart):
    """Half width and half height in the world of an eye that is part of the skin: what differs from the skin round it."""
    import cv2
    u, v = view.pixel(at)
    r = .42 * apart * view.k
    a, b, c, d = (int(np.clip(x, 0, view.side)) for x in (u - r, u + r + 1, v - .8 * r, v + .8 * r + 1))
    patch = view.bare[c:d, a:b]
    there = np.isfinite(patch[..., 0])
    if there.sum() < 40:
        return .22 * apart, .11 * apart
    y, x = np.mgrid[c:d, a:b]
    rim = there & (np.hypot((x - u) / r, (y - v) / (.8 * r)) > .8)
    skin = np.median(patch[rim if rim.sum() > 10 else there], 0)
    other = np.where(there, np.abs(patch - skin).max(-1), 0)
    strong = np.percentile(other, 98)
    core = other[there & (np.hypot(x - u, y - v) < .2 * r)]
    if rim.sum() > 10 and np.percentile(other[rim], 80) > .35 * strong and (not len(core) or np.median(core) < .5 * strong):   # stone
        return .22 * apart, .11 * apart
    for part in (.45, .6, .75, .9):                             # up to the level where the eye stands alone
        mask = (other > max(.05, part * strong)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        label, stat = cv2.connectedComponentsWithStats(mask)[1:3]
        ys, xs = np.nonzero(label)
        if not len(ys):
            continue
        far = np.hypot(xs + a - u, ys + c - v)
        mine = label[ys[far.argmin()], xs[far.argmin()]]        # the patch at the eye itself: no brow, no marking of the fur
        left, top, w, h, many = stat[mine]
        if far.min() < .3 * r and many > .01 * r * r and left and top and left + w < mask.shape[1] and top + h < mask.shape[0]:
            ys, xs = np.nonzero(label == mine)
            break
    else:
        return .22 * apart, .11 * apart
    return (float(np.clip((np.abs(xs + a - u)).max() / view.k, .1 * apart, .36 * apart)),
            float(np.clip((np.abs(ys + c - v)).max() / view.k, .05 * apart, .3 * apart)))


def lip_line(view, mouth, width, angle):
    """The line between the lips from corner to corner: the darkest and deepest way across. World x and y."""
    import cv2
    n = 48
    side = np.linspace(-.5, .5, n) * width
    drop = np.linspace(-.16, .16, 33) * width
    x = mouth[0] + side[:, None] * np.cos(angle) + 0 * drop
    y = mouth[1] - side[:, None] * np.sin(angle) + drop
    u, v = np.moveaxis(view.pixel(np.stack((x, y), -1)), -1, 0).astype(np.float32)
    grey = cv2.remap(cv2.GaussianBlur(view.rgb.mean(-1), (3, 3), 0).astype(np.float32), u, v, cv2.INTER_LINEAR)
    size = max(3, 2 * round(.08 * width * view.k) + 1)
    solid = np.where(np.isfinite(view.depth), view.depth, np.nanmin(view.depth)).astype(np.float32)
    hollow = cv2.remap(cv2.blur(solid, (size, size)) - solid, u, v, cv2.INTER_LINEAR) / width
    cost = grey / max(np.ptp(grey), .02) - 12 * np.clip(hollow, -.1, .1) + 1.5 * (drop / (.16 * width)) ** 2
    total, back = cost[0].copy(), []
    for row in cost[1:]:
        step = np.stack([np.r_[np.full(max(-s, 0), 1e9), total[max(s, 0):len(total) + min(s, 0)], np.full(max(s, 0), 1e9)] + .15 * abs(s)
                         for s in (-1, 0, 1)])
        pick = step.argmin(0)
        back.append(pick - 1)
        total = step.min(0) + row
    j = int(total.argmin())
    way = [j]
    for b in reversed(back):
        way.append(j := int(np.clip(j + b[j], 0, len(drop) - 1)))
    way = np.convolve(np.pad(drop[way[::-1]], 3, mode="edge"), np.ones(7) / 7, "valid")
    return mouth[0] + side * np.cos(angle), mouth[1] - side * np.sin(angle) + way


# -- the shapes -------------------------------------------------------------------------------------
def refine(head, near, fine, limit=6):
    """Halve the edges longer than `fine` where `near(points)` holds for the middle of the edge."""
    size = len(head.faces)
    for _ in range(limit):
        if len(head.faces) - size > GROWTH or not head.split(
                lambda a, b: near((a + b) / 2) & (np.linalg.norm(a - b, axis=1) > fine)):
            return


def carry(head, flag, first):
    """A property of the first vertices, passed on to the new ones between them."""
    flag = np.r_[flag, np.zeros(len(head.points) - first, flag.dtype)]
    for start, a, _, t in head.made:
        if start >= first:
            flag[start:start + len(t)] = flag[a]
    return flag


class Mouth:
    """Line, size and reach of a mouth. `line` gives its height at any x."""

    def __init__(self, view, middle, width, angle, chin):
        self.x, self.y = lip_line(view, middle, width, angle)
        self.half = float(np.ptp(self.x)) / 2
        self.middle = float(self.x.mean())
        z = view.front(self.x, self.y, .04 * width)
        self.z = np.interp(self.x, self.x[np.isfinite(z)], z[np.isfinite(z)]) if np.isfinite(z).any() else self.x * 0
        self.chin = max(float(self.line(self.middle) - chin), .5 * self.half)
        self.open = min(2 * OPEN * self.half, .5 * self.chin)
        self.deep = 1.3 * self.half

    def line(self, x):
        return np.interp(x, self.x, self.y)

    def behind(self, p):
        """How far a point lies behind the lips."""
        return np.interp(p[:, 0], self.x, self.z) - p[:, 2]

    def weight(self, p):
        """Share of the jaw's movement of a point below the line."""
        t = np.maximum(self.line(p[:, 0]) - p[:, 1], 0) / self.half
        wide = 1 + 2.2 * smooth(t / 2.2)
        u = np.clip(np.abs(p[:, 0] - self.middle) / self.half / wide, 0, 1)
        side = (1 - u * u) ** (.65 + 1.35 * smooth(t))
        chin = self.chin / self.half
        fade = max(2.4 * self.open / self.half, .8 * chin)
        down = 1 - smooth((t - chin) / fade)
        back = 1 - smooth((self.behind(p) / self.half - .8 - .9 * t) / 1.4)
        return side * down * back

    def move(self, weight, p):
        turn = np.clip((self.line(p[:, 0]) - p[:, 1]) / max(self.chin, 1e-9), 0, 1)
        return np.stack((0 * weight, -self.open * weight, -.22 * self.open * weight * turn), 1)


    def parts(self, p):
        """Points where the lips may part."""
        return (np.abs(p[:, 0] - self.middle) < self.half) & (np.abs(self.behind(p)) < self.deep)

    def near(self, p):
        """Points that need a fine surface."""
        t = self.line(p[:, 0]) - p[:, 1]
        return ((np.abs(p[:, 0] - self.middle) < 2.4 * self.half) & (t > -.35 * self.half) & (t < self.chin * 1.2)
                & (np.abs(self.behind(p)) < 1.5 * self.half))


class Snout(Mouth):
    """A mouth that runs back along a muzzle. The lower jaw turns about a hinge under the eyes."""

    def __init__(self, view, middle, width, angle, chin, eyes, points):
        super().__init__(view, middle, width, angle, chin)
        self.tip = float(self.z.max())
        self.long = .85 * (self.tip - eyes)
        self.hinge = self.tip - self.long
        self.high = float(np.median(self.y))
        side = points[(points[:, 2] > self.hinge + .35 * self.long) & (np.abs(points[:, 1] - self.high) < .4 * self.chin)
                      & (np.abs(points[:, 0] - self.middle) < self.long)]
        if len(side) > 3:
            self.middle, self.half = float(side[:, 0].min() + side[:, 0].max()) / 2, float(np.ptp(side[:, 0])) / 2
        self.open = OPEN * .8 * self.long

    def line(self, x):
        return np.full(np.shape(x), self.high) if hasattr(self, "high") else super().line(x)

    def weight(self, p):
        far = np.clip((p[:, 2] - self.hinge) / self.long, 0, None)
        aside = 1 - smooth((np.abs(p[:, 0] - self.middle) / self.half - 1.3) / .7)
        return np.minimum(far, 1.1) * smooth(far / .25) * aside

    def move(self, weight, p):
        return np.stack((0 * weight, -self.open * weight, -.5 * self.open * weight * np.clip((self.high - p[:, 1]) / self.long, 0, 1)), 1)

    def parts(self, p):
        return (np.abs(p[:, 0] - self.middle) < 1.5 * self.half) & (p[:, 2] > self.hinge) & (p[:, 2] < self.tip + self.long)

    def near(self, p):
        return self.parts(p) & (np.abs(p[:, 1] - self.high) < .3 * self.half)

    def pocket(self, edge):
        """Palate and floor: the cut through the muzzle, closed from side to side."""
        z = np.linspace(self.hinge, self.tip, 25)
        order = edge[np.argsort(edge[:, 2])]
        reach = []
        for sign in (-1, 1):
            half = order[sign * (order[:, 0] - self.middle) > 0]
            if len(half) < 4:
                return None
            reach.append(np.interp(z, half[:, 2], half[:, 0]))
        x = reach[0] + (reach[1] - reach[0]) * np.linspace(.01, .99, 13)[:, None]
        grid = np.stack((x, np.full(x.shape, self.high), np.broadcast_to(z, x.shape)), -1).reshape(-1, 3)
        i = (np.arange(24) + np.arange(12)[:, None] * 25).reshape(-1)
        a = np.vstack((np.stack((i, i + 25, i + 1), 1), np.stack((i + 1, i + 25, i + 26), 1)))
        n = len(grid)
        fall = self.move(self.weight(grid), grid)
        return np.vstack((grid, grid)), np.vstack((a, a[:, ::-1] + n)), np.vstack((0 * fall, fall))


def loose(head, mouth, label):
    """Teeth and tongue: pieces of their own behind the lips. {piece: goes with the jaw}"""
    out = {}
    order = np.argsort(label, kind="stable")
    for ids in np.split(order, np.flatnonzero(np.diff(label[order])) + 1):
        p = head.points[ids]
        lo, hi = p.min(0), p.max(0)
        c = (lo + hi) / 2
        high = float(mouth.line(c[0]))
        if (abs(c[0] - mouth.middle) < .6 * mouth.half and hi[0] - lo[0] < 3 * mouth.half and hi[1] < high + 1.6 * mouth.half
                and lo[1] > high - 1.6 * mouth.half and -.1 * mouth.half < mouth.behind(c[None])[0] < 4 * mouth.half):
            out[int(label[ids[0]])] = c[1] < high
    return out


def cut(head, mouth, hold):
    """Part the surface along the line of the lips. Returns the new points on it: (upper, lower) pairs, and what lies below."""
    f = head.faces
    p = head.points
    gap = p[:, 1] - mouth.line(p[:, 0])
    gap[gap == 0] = 1e-9 * mouth.half
    low = gap < 0
    a, b = f, np.roll(f, -1, 1)
    across = (low[a] != low[b]) & ~hold[f]
    t = np.where(across, gap[a] / np.where(across, gap[a] - gap[b], 1), 0)
    at = p[a] * (1 - t[..., None]) + p[b] * t[..., None]
    flat = at.reshape(-1, 3)
    across &= mouth.parts(flat).reshape(across.shape)
    if not across.any():
        return np.zeros((0, 2), int), low
    ends = np.sort(np.stack([a, b], 2)[across], 1)
    ends, back = np.unique(ends, axis=0, return_inverse=True)
    share = gap[ends[:, 0]] / (gap[ends[:, 0]] - gap[ends[:, 1]])
    up, down = (head.between(ends[:, 0], ends[:, 1], share) for _ in range(2))
    low = np.r_[low, np.zeros(len(up), bool), np.ones(len(down), bool)]
    number = np.full(f.shape, -1)
    number[across] = back.reshape(-1)
    count = across.sum(1)
    out = [f[count == 0]]

    def on(row, which):
        return np.where(which, down[row], up[row])
    for k in range(3):
        i, j, m = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        ij, jm, mi = number[:, k], number[:, (k + 1) % 3], number[:, (k + 2) % 3]
        one = (count == 1) & across[:, k]
        out += [np.stack((i, on(ij, low[i]), m), 1)[one], np.stack((on(ij, low[j]), j, m), 1)[one]]
        two = (count == 2) & across[:, k] & across[:, (k + 2) % 3]       # corner i stands alone
        out += [np.stack(q, 1)[two] for q in ((i, on(ij, low[i]), on(mi, low[i])), (on(ij, low[j]), j, m), (on(ij, low[j]), m, on(mi, low[j])))]
    head.faces = np.vstack(out)
    return np.stack((up, down), 1), low


def pocket(head, mouth, seam):
    """The dark inside of a mouth whose lips were closed skin, or None where something lies behind them already."""
    p = head.points[seam[:, 0]] if len(seam) else np.zeros((0, 3))
    if isinstance(mouth, Snout):
        return mouth.pocket(p)
    skin = np.abs(mouth.behind(p)) < .3 * mouth.half
    x = np.linspace(-1, 1, 33) * mouth.half + mouth.middle
    near = np.abs(p[skin, 0][:, None] - x).min(0) if skin.any() else np.full(33, np.inf)
    if (near < .15 * mouth.half).mean() < .6:
        return None
    order = np.argsort(p[skin, 0])
    q = p[skin][order]
    z = np.interp(x, q[:, 0], q[:, 2])
    rows = np.linspace(0, 1, 7)
    deep = .9 * mouth.half * np.sqrt(np.clip(1 - ((x - mouth.middle) / mouth.half) ** 2, 0, 1))
    edge = np.stack((x, mouth.line(x), z - .004 * mouth.half), 1)
    points, moves = [], []
    fall = mouth.move(mouth.weight(edge), edge)
    for side in (0, 1):                                     # the roof, then the floor
        for s in rows:
            points.append(edge - np.stack((0 * x, 0 * x, deep * np.sin(s * np.pi / 2)), 1))
            inner = 1 - np.cos(s * np.pi / 2)               # both meet halfway at the back
            moves.append(fall * (.5 * inner + (1 - inner if side else 0)))
    n, faces = len(x), []
    for row in (*range(6), *range(7, 13)):
        i = np.arange(n - 1) + row * n
        a = np.stack((i, i + 1, i + n), 1), np.stack((i + 1, i + n + 1, i + n), 1)
        faces += [q[:, ::-1] for q in a] if row > 6 else list(a)
    return np.vstack(points), np.vstack(faces), np.vstack(moves)


def ride(head, point):
    """What a new piece near a point hangs on: the nearest vertex of the file, with its mesh, frame and joints."""
    count = sum(p["count"] for p in head.parts)
    at = int(((head.points[:count] - point) ** 2).sum(1).argmin())
    k = int(head.owner[at])
    part = head.parts[k]
    prim = head.doc["meshes"][part["mesh"]]["primitives"][part["prim"]]
    row = at - sum(p["count"] for p in head.parts[:k])
    joints = None
    if "JOINTS_0" in prim["attributes"]:
        bones, share = head.skin(prim)
        joints = np.bincount(bones[row], share[row])
    return dict(mesh=part["mesh"], world=head.points[at].copy(), back=np.linalg.inv(head.turns[at]), joints=joints,
                local=np.asarray(head.values(prim["attributes"]["POSITION"])[row], float))


def lids(centre, radius):
    """Two shells round a ball, rolled up above and below it: points, faces, blink, and the bow that keeps them off the ball."""
    points, faces, blink, bow, start = [], [], [], [], 0
    across, rows = np.linspace(.06, np.pi - .06, 25), np.linspace(0, 1, 13)

    def place(turn, scale):
        a, e = np.meshgrid(across, turn)
        return centre + radius * scale * np.stack((-np.cos(a), np.sin(a) * np.sin(e), np.sin(a) * np.cos(e)), -1).reshape(-1, 3)
    for top, rest, shut, scale in ((150, 108, -14, LID), (-150, -108, -13, LID * .99)):
        still, end = (np.radians(top + (to - top) * rows) for to in (rest, shut))
        first, last, half = place(still, scale), place(end, scale), place((still + end) / 2, scale)
        points.append(first)
        blink.append(last - first)
        bow.append(half - (first + last) / 2)
        i = (np.arange(24) + np.arange(12)[:, None] * 25).reshape(-1) + start
        a = np.vstack((np.stack((i, i + 25, i + 1), 1), np.stack((i + 1, i + 25, i + 26), 1)))
        faces.append(a if top > 0 else a[:, ::-1])
        start += len(first)
    return np.vstack(points), np.vstack(faces), np.vstack(blink), np.vstack(bow)


def opening(view, ball):
    """Middle, half width and half height of what shows of an eyeball between modelled lids. None where it lies bare."""
    centre, r, _ = ball
    s = np.linspace(-1, 1, 61)
    x, y = np.meshgrid(centre[0] + s * r, centre[1] + s * r)
    flat = (x - centre[0]) ** 2 + (y - centre[1]) ** 2
    z = centre[2] + np.sqrt(np.maximum(r * r - flat, 0))
    shows = (flat < .9 * r * r) & (np.abs(view.front(x, y) - z) < .08 * r)
    if shows.sum() < 20:
        return None
    low, high = np.percentile(y[shows], [2, 98])
    left, right = np.percentile(x[shows], [1, 99])
    if high - low > 1.35 * r:
        return None
    return np.array([(left + right) / 2, (low + high) / 2]), (right - left) / 2 * 1.05, (high - low) / 2 * 1.1


def folds(head, move):
    """Share of the moved surface that turns over."""
    f = head.faces[(np.abs(move[head.faces]).max((1, 2)) > 0)]
    if not len(f):
        return 0.

    def normal(p):
        return np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    before, after = normal(head.points), normal(head.points + move)
    size = np.linalg.norm(before, axis=1)
    return float(size[(before * after).sum(1) < 0].sum() / max(size.sum(), 1e-30))


def close_skin(head, view, at, half, tall, ball=None):
    """An eye that is part of the skin, or modelled lids round a ball, close to a line a little below the middle."""
    shut, thin = at[1] - .25 * tall, .07 if ball is None else -.03
    front = float(np.nan_to_num(view.front(at[0], at[1], half * .5)))

    def near(p):
        return (np.abs(p[:, 0] - at[0]) < 2.1 * half) & (np.abs(p[:, 1] - at[1]) < 2.8 * tall) & (np.abs(p[:, 2] - front) < 1.6 * half)
    label = head.pieces()
    front_of = np.abs(np.nan_to_num(view.front(head.points[:, 0], head.points[:, 1]), nan=1e9) - head.points[:, 2])
    under = np.flatnonzero(near(head.points) & (front_of < .3 * half))
    if ball is None and len(under):                         # the piece the eye is drawn on: no brow, hair or hat beside it
        piece = label[under[np.linalg.norm(head.points[under, :2] - at, axis=1).argmin()]]
        q = head.points[label == piece]
        flat = np.ptp(q[:, :2], axis=0)
        if max(flat) < 3.2 * half:                          # an eye laid on the face as a piece of its own becomes a line
            middle = (q.min(0) + q.max(0)) / 2
            move = np.zeros(head.points.shape)
            move[label == piece, 1] = (.12 - 1) * (q[:, 1] - middle[1])
            return move
    first = len(head.points)
    refine(head, near, tall / 5)
    p = head.points
    skin = ~still(head, ball) if ball is not None else carry(head, label, first) == piece if len(under) else np.zeros(len(p), bool)
    d, move = p[:, 1] - shut, np.zeros(p.shape)
    up, down = at[1] + tall - shut, shut - at[1] + tall         # from the line to the rim of the eye
    size = np.where(d >= 0, up, down)
    far = np.abs(d) / size
    end = 2.4
    goal = np.where(far < 1, far * thin, np.clip(thin + (far - 1) * (end - thin) / (end - 1), 0, None))
    goal = np.where(far < end, goal, far)
    side = 1 - smooth((np.abs(p[:, 0] - at[0]) / half - .8) / 1.2)
    ids = np.flatnonzero(skin & near(p) & (side > 0) & (far < end))
    dy = (np.sign(d) * goal * size - d)[ids] * side[ids]
    was, now = (view.front(p[ids, 0], y, .08 * half) for y in (p[ids, 1], p[ids, 1] + dy))
    move[ids, 1], move[ids, 2] = dy, np.clip(np.nan_to_num(now - was), -1.2 * np.abs(dy), 1.2 * np.abs(dy))
    if ball is not None:                                    # over the ball, never through it
        centre, r, _ = ball
        q = p[ids] + move[ids]
        flat = (q[:, :2] - centre[:2])
        cover = centre[2] + np.sqrt(np.maximum((LID * r) ** 2 - (flat ** 2).sum(1), 0))
        move[ids, 2] = np.maximum(cover - p[ids, 2], 0) * smooth((1.15 - np.abs(p[ids, 0] - at[0]) / half) / .3) * (1 - smooth((far[ids] - 1) / (end - 1)))
    return move


def still(head, ball):
    """The vertices of an eyeball and of everything inside it."""
    return np.linalg.norm(head.points - ball[0], axis=1) < 1.004 * ball[1]


# -- the file ---------------------------------------------------------------------------------------
def turned(points, faces, moved, still):
    """Change of the normals by a move. Seams stay closed and hard edges, where the normals `still` differ, stay hard."""
    key = np.hstack((points.astype("<f4"), np.round(still, 2).astype("<f4")))
    _, spot = np.unique(key, axis=0, return_inverse=True)
    spot = spot.reshape(-1)

    def normals(p):
        n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        total = np.stack([np.bincount(spot[faces].ravel(), np.repeat(n[:, k], 3), spot.max() + 1) for k in range(3)], 1)[spot]
        return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-30)
    return normals(points + moved) - normals(points)


def save(head, moves, path):
    """Write the head with one target per name in `moves` {name: world moves}. Shapes of the file with other names stay."""
    doc, buffer = head.doc, head.buffer

    def put(array, kind, number=5126, target=34962, bounds=False):
        code = {5126: "<f4", 5125: "<u4", 5121: "u1", 5123: "<u2"}[number]
        array = np.ascontiguousarray(np.asarray(array), code)
        row = dict(bufferView=buffer.append(array.tobytes(), target), componentType=number, count=len(array), type=kind)
        if bounds:
            row.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        doc["accessors"].append(row)
        return len(doc["accessors"]) - 1

    def streams(prim, ids, first):
        """The attributes of a part with its new vertices between the old ones."""
        count = len(ids)
        place = np.full(len(head.points), -1)
        place[ids] = np.arange(count)
        out = {}
        joints = [k for k in range(8) if f"JOINTS_{k}" in prim["attributes"]]
        for name, index in prim["attributes"].items():
            if name.startswith(("JOINTS", "WEIGHTS")):
                continue
            old = np.asarray(head.values(index), float)
            new = np.zeros((count, *old.shape[1:]))
            new[:first] = old
            for start, a, b, t in head.made:
                mine = place[a] >= 0
                w = t[mine].reshape(-1, *[1] * (old.ndim - 1))
                new[place[start + np.flatnonzero(mine)]] = new[place[a[mine]]] * (1 - w) + new[place[b[mine]]] * w
            if name in ("NORMAL", "TANGENT") and count > first:
                size = np.linalg.norm(new[first:, :3], axis=1, keepdims=True)
                new[first:, :3] = new[first:, :3] / np.maximum(size, 1e-9)
                if name == "TANGENT":
                    new[first:, 3] = np.where(new[first:, 3] < 0, -1, 1)
            out[name] = new
        if joints:
            bones, share = head.skin(prim)
            full = np.zeros((count, bones.max() + 1), np.float32)
            np.add.at(full, (np.arange(first)[:, None], bones), share)
            for start, a, b, t in head.made:
                mine = place[a] >= 0
                full[place[start + np.flatnonzero(mine)]] = full[place[a[mine]]] * (1 - t[mine, None]) + full[place[b[mine]]] * t[mine, None]
            out["skin"] = full
        return out

    def skin_streams(full):
        """The four strongest joints of each vertex."""
        if full.shape[1] < 4:
            full = np.pad(full, ((0, 0), (0, 4 - full.shape[1])))
        pick = np.argsort(-full, 1, kind="stable")[:, :4]
        share = np.take_along_axis(full, pick, 1)
        return {"JOINTS_0": put(np.where(share > 0, pick, 0), "VEC4", 5123), "WEIGHTS_0": put(share / share.sum(1, keepdims=True), "VEC4")}

    names, shapes = list(moves), {}
    kinds = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
    touched = sorted({p["mesh"] for k, p in enumerate(head.parts)
                      if any(np.abs(m[head.owner == k]).max(initial=0) > 0 for m in moves.values())} | {e["ride"]["mesh"] for e in head.extra})
    for number in touched:
        mesh = doc["meshes"][number]
        old = list(mesh.get("extras", {}).get("targetNames", []))
        stay = [i for i, name in enumerate(old) if name not in names]
        shapes[number] = stay
        for k, part in enumerate(head.parts):
            if part["mesh"] != number:
                continue
            prim, ids, first = mesh["primitives"][part["prim"]], np.flatnonzero(head.owner == k), part["count"]
            faces = head.faces[head.owner[head.faces[:, 0]] == k]
            place = np.full(len(head.points), -1)
            place[ids] = np.arange(len(ids))
            faces = place[faces]
            before = [prim["targets"][i] for i in stay] if prim.get("targets") else []
            normals = np.asarray(head.values(prim["attributes"]["NORMAL"]), float) if "NORMAL" in prim["attributes"] else None
            if len(ids) > first:
                made = streams(prim, ids, first)
                before = [{n: put(v, "VEC3", bounds=n == "POSITION") for n, v in streams(dict(attributes=t), ids, first).items()} for t in before]
                full, normals = made.pop("skin", None), made.get("NORMAL")
                prim["attributes"] = {n: put(v, kinds[v.shape[1] if v.ndim > 1 else 1], bounds=n == "POSITION") for n, v in made.items()}
                if full is not None:
                    prim["attributes"].update(skin_streams(full))
                prim["indices"] = put(faces.ravel(), "SCALAR", 5125, 34963)
            points, back = head.points[ids], np.linalg.inv(head.turns[ids])
            prim["targets"] = before
            for name in names:
                move = moves[name][ids]
                row = {"POSITION": put(np.einsum("nij,nj->ni", back, move), "VEC3", bounds=True)}
                if normals is not None:
                    row["NORMAL"] = put(np.einsum("nji,nj->ni", head.turns[ids], turned(points, faces, move, normals)) / np.maximum(
                        np.linalg.norm(head.turns[ids], axis=(1, 2)) ** 2 / 3, 1e-30)[:, None] ** .5, "VEC3")
                prim["targets"].append(row)
        for piece in (e for e in head.extra if e["ride"]["mesh"] == number):
            add_piece(head, mesh, piece, names, len(stay), put, skin_streams)
        mesh["extras"] = dict(mesh.get("extras", {}), targetNames=[old[i] for i in stay] + names)
        weights = mesh.get("weights", [0] * len(old))
        mesh["weights"] = [weights[i] for i in stay] + [0] * len(names)
        for node in doc["nodes"]:
            if node.get("mesh") == number and "weights" in node:
                node["weights"] = [node["weights"][i] for i in stay] + [0] * len(names)
    keep_clips(doc, touched, shapes, names)
    buffer.write(path, doc)


def add_piece(head, mesh, piece, names, empty, put, skin_streams):
    """A lid or the pocket as a primitive of the head's own mesh. It rides on the joints of the vertex it belongs to."""
    doc, hold = head.doc, piece["ride"]
    back = hold["back"]
    points = hold["local"] + (piece["points"] - hold["world"]) @ back.T
    faces = piece["faces"]
    zero = piece["points"] * 0

    def normal(p):
        n = np.zeros(p.shape)
        c = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        for k in range(3):
            np.add.at(n, faces[:, k], c)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    seen = normal(points + sum(m for n, m in piece["moves"].items() if not n.endswith(BOW)) @ back.T)
    attributes = {"POSITION": put(points, "VEC3", bounds=True), "NORMAL": put(seen, "VEC3")}
    if hold["joints"] is not None:
        attributes.update(skin_streams(np.tile(hold["joints"].astype(np.float32), (len(points), 1))))
    doc.setdefault("materials", []).append(dict(name=piece["name"], doubleSided=True, pbrMetallicRoughness=dict(
        baseColorFactor=[*np.round(np.clip(piece["colour"], 0, 1) ** 2.2, 4).tolist(), 1], metallicFactor=0, roughnessFactor=.75)))
    targets = [{"POSITION": put(piece["moves"].get(name, zero) @ back.T, "VEC3", bounds=True), "NORMAL": put(zero, "VEC3")}
               for name in names]
    still = [{"POSITION": put(zero, "VEC3", bounds=True)} for _ in range(empty)]
    mesh["primitives"].append(dict(attributes=attributes, indices=put(faces.ravel(), "SCALAR", 5125, 34963),
                                   material=len(doc["materials"]) - 1, targets=still + targets))


def keep_clips(doc, touched, shapes, names):
    """Weight tracks that are in the file hold one number per old shape: a head with such a clip keeps its shapes only."""
    for clip in doc.get("animations", []):
        for channel in clip["channels"]:
            node = channel["target"].get("node")
            if channel["target"]["path"] == "weights" and doc["nodes"][node].get("mesh") in touched:
                raise ValueError("The head has a clip that moves its shapes. Remove that clip before new shapes are made")


def grow(value, count):
    return np.vstack((value, np.zeros((count - len(value), 3))))


def make(path, out, jaws, blinks, *, find=None, marks=None, picture=None):
    """Write the head at `out` with the shapes `jaws` [name] and `blinks` {name: "both", "left" or "right"}.

    Returns what was found and made, with a note for each thing that could not be."""
    head = Head(path)
    label = head.pieces()
    view = View(head)
    wide = float(np.ptp(head.points[:, 0]))
    seen = lambda b: np.nan_to_num(view.front(b[0][0], b[0][1]), nan=1e9) < b[0][2] + 1.3 * b[1]  # noqa: E731
    found = balls(head, label)
    face, view = look(head, view, find, marks, picture)
    eyes = []
    if face:
        for at in face["eyes"]:
            own = [b for b in found if np.hypot(*(b[0][:2] - at)) < .45 * face["apart"] and b[1] < .6 * face["apart"] and seen(b)]
            eyes.append(dict(ball=own[0]) if own else dict(at=np.asarray(at)))
    if not any("ball" in e for e in eyes):
        eyes = [dict(ball=b) for b in pairs(found, wide, seen)] or eyes
    moves, notes = {}, []
    why = doubt(face, view) if face and face["mouth"] is not None else ""
    if why:
        face["mouth"] = None
    report = dict(mouth=None, eyes=[], notes=notes)
    bows = {}
    if blinks:
        for e in eyes:
            if "at" in e:
                e["half"], e["tall"] = eye_box(view, e["at"], face["apart"])
        drawn = [e for e in eyes if "at" in e]
        for key in ("half", "tall"):                            # both eyes of a head are of one size
            size = float(np.mean([e[key] for e in drawn])) if drawn else 0
            for e in drawn:
                e[key] = size
        middle = np.mean([e["ball"][0][0] if "ball" in e else e["at"][0] for e in eyes]) if eyes else 0
        for e in eyes:
            x = e["ball"][0][0] if "ball" in e else e["at"][0]
            side = "left" if x > middle else "right"             # the side of the head itself
            names = [n for n, which in blinks.items() if which in ("both", side)]
            if "ball" in e:
                centre, radius, _ = e["ball"]
                gap = opening(view, e["ball"])
                if gap:
                    move = close_skin(head, view, *gap, ball=e["ball"])
                    for n in names:
                        moves[n] = grow(moves[n], len(move)) + move if n in moves else move
                    report["eyes"].append(dict(side=side, by="its own lids"))
                    continue
                points, faces, move, bow = lids(centre, radius)
                skin = lid_colour(view, centre, radius)
                head.extra.append(dict(ride=ride(head, centre + [0, 0, radius]), name="Lid", colour=skin, points=points, faces=faces,
                                       moves={n: move for n in names} | {n + BOW: bow for n in names}))
                bows.update({n: n + BOW for n in names})
            else:
                move = close_skin(head, view, e["at"], e["half"], e["tall"])
                if folds(head, move) > .12:
                    notes.append(f"The {side} eye lies too far on the side of the head for a lid, so it stays open")
                    continue
                for n in names:
                    moves[n] = grow(moves[n], len(move)) + move if n in moves else move
            report["eyes"].append(dict(side=side, by="lids round the ball") if "ball" in e else
                                  dict(side=side, by="skin closes to a line", width=round(2 * e["half"], 5), height=round(2 * e["tall"], 5)))
        if not eyes:
            notes.append("No eyes were found, so nothing blinks. Give their places in marks")
    if jaws:
        if face and face["mouth"] is not None:
            move, how = open_mouth(head, view, face)
            moves.update({n: move for n in jaws})
            for piece in head.extra:
                if "*" in piece["moves"]:
                    piece["moves"] = {n: piece["moves"]["*"] for n in jaws}
            report["mouth"] = how
            if face["by"] == "words":
                notes.append("The mouth was found by a word search, which cannot say how sure it is. Look at front.png and the clip, and give its place in marks if it is wrong")
        elif why:
            notes.append(f"The finder is not sure of the mouth: {why}. The jaw stays still. Give the places of mouth and eyes in marks")
        else:
            notes.append("The head has no mouth to open, so the jaw stays still. Give its place in marks to cut one")
    count = len(head.points)
    names = [*(n for n in jaws if report["mouth"]), *(n for n in blinks if n in moves or n in bows), *bows.values()]
    moves = {n: grow(moves[n], count) if n in moves else np.zeros((count, 3)) for n in names}
    if names:
        save(head, moves, out)
    return dict(report, names=names, bows=bows)


BOW = "Bow"             # suffix of the shape that keeps a lid off the ball half way


def lid_colour(view, centre, radius):
    """The colour of the head round an eyeball."""
    turn = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    for far in (1.5, 1.25, 2, 1.1):
        u, v = view.pixel(centre[:2] + radius * far * np.stack((np.cos(turn), np.sin(turn)), 1)).astype(int).T
        ok = (u >= 0) & (v >= 0) & (u < view.side) & (v < view.side)
        colour = view.bare[v[ok], u[ok]]
        colour = colour[np.isfinite(colour).all(1)]
        if len(colour) >= 8:
            return np.median(colour, 0)
    return np.array([.7, .5, .4])


def look(head, view, find, marks, picture):
    """The face in world measures, and the view it was found in: a closer one where the head is small."""
    import tempfile
    from pathlib import Path
    face = None
    with tempfile.TemporaryDirectory() as tmp:
        for closer in (False, True):
            file = Path(picture or Path(tmp) / "front.png")
            view.save(file)
            rows = [] if marks else find(file)["faces"]
            if rows:
                row = rows[0]
                size = lambda n: n / view.k  # noqa: E731
                face = dict(eyes=[view.world(e) for e in row["eyes"]], apart=size(row["eyes_apart"]), chin=float(view.world(row["chin"])[1]),
                            angle=np.radians(row["angle"]), width=size(row["width"]), by=row["mouth_by"],
                            mouth=view.world(row["mouth"]) if row["mouth_by"] in ("points", "words", "beak") else None)
                box = row["box"]
                if not closer and max(box[2] - box[0], box[3] - box[1]) < .45 * view.side:
                    a, b = view.world(box[:2]), view.world(box[2:])
                    pad = .45 * (a[1] - b[1])
                    view = View(head, (a[0] - pad, b[1] - pad, b[0] + pad, a[1] + pad))
                    continue
            break
    if marks:
        at = lambda q: view.world(np.asarray(q, float) * view.side)  # noqa: E731
        eyes = [at(e) for e in marks.get("eyes", [])]
        width = marks.get("width", .2) * view.side / view.k
        mouth = at(marks["mouth"]) if "mouth" in marks else None
        apart = float(np.linalg.norm(eyes[0] - eyes[1])) if len(eyes) == 2 else 1.2 * width
        face = dict(eyes=eyes, apart=apart, angle=0., width=width, by="marks", mouth=mouth,
                    chin=float(at(marks["chin"])[1]) if "chin" in marks else float(mouth[1] - .8 * width) if mouth is not None else 0.)
        spots = np.array([*eyes, *([] if mouth is None else [mouth])])
        pad = 1.2 * max(apart, width)
        if spots.size and 2 * pad + np.ptp(spots, axis=0).max() < .6 * view.side / view.k:
            view = View(head, (*(spots.min(0) - pad), *(spots.max(0) + pad)))
    return face, view


def doubt(face, view):
    """Why the mouth that a finder named may be in the wrong place, or "". Marks are taken as they are."""
    if face["by"] == "marks":
        return ""
    if len(face["eyes"]) != 2:
        return "only one eye was found beside it"
    left, right = sorted((np.asarray(e, float) for e in face["eyes"]), key=lambda e: e[0])
    apart = float(np.linalg.norm(right - left))
    along = (right - left) / max(apart, 1e-9)
    aside, below = (np.asarray(face["mouth"]) - (left + right) / 2) @ np.array([along, [along[1], -along[0]]]).T / max(apart, 1e-9)
    wide = face["width"] / max(apart, 1e-9)
    if abs(along[1]) > .5:
        return "the eyes lie at very different heights"
    if abs(aside) > .4:
        return "it does not lie between the eyes"
    if not .3 < below < 2.2:
        return "it lies too near the eyes" if below <= .3 else "it lies too far below the eyes"
    if not .15 < wide < 1.8:
        return "it is far too narrow for the eyes" if wide <= .15 else "it is far too wide for the eyes"
    if not np.isfinite(float(view.front(*face["mouth"]))):
        return "it lies beside the head"
    # Below a muzzle the surface falls back to the throat: at most .08 eye distances above eight right mouths, .27 and .50 above two wrong ones.
    x, y = (float(v) for v in face["mouth"])
    level = [np.nanmedian([view.front(x + side * apart, y + up * apart) for side in np.linspace(-.2, .2, 9)]) for up in (0, .12)]
    if level[1] - level[0] > .17 * apart:
        return "it lies behind the muzzle, on the throat"
    return ""


def open_mouth(head, view, face):
    where = view, face["mouth"], face["width"], face["angle"], face["chin"]
    mouth = Mouth(*where)
    eyes = [z for z in (float(view.front(*e)) for e in face["eyes"]) if np.isfinite(z)]
    if eyes and mouth.z.max() - np.mean(eyes) > .8 * face["width"]:
        mouth = Snout(*where, float(np.mean(eyes)), head.points)
    label = head.pieces()
    inside = loose(head, mouth, label)
    held = np.isin(label, list(inside))
    under = np.isin(label, [k for k, down in inside.items() if down])

    first = len(head.points)
    refine(head, mouth.near, 2 * mouth.half / FINE)
    refine(head, lambda p: mouth.near(p) & (np.abs(mouth.line(p[:, 0]) - p[:, 1]) < .25 * mouth.half), mouth.half / FINE)

    seam, low = cut(head, mouth, carry(head, held, first))
    held, under = carry(head, held, first), carry(head, under, first)
    p = head.points
    weight = np.where(low, mouth.weight(p), 0)
    move = mouth.move(weight, p)
    move[held] = 0
    move[under] = [0, -.9 * mouth.open, 0]
    hole = None if inside else pocket(head, mouth, seam)
    if hole is not None:
        points, faces, moved = hole
        head.extra.append(dict(ride=ride(head, points[16]), name="Mouth", colour=np.array([.24, .05, .06]), points=points, faces=faces, moves={"*": moved}))
    return move, dict(by=face["by"], kind="snout" if isinstance(mouth, Snout) else "lips", width=round(2 * mouth.half, 5), opens=round(mouth.open, 5), inside="pocket" if hole is not None else "modelled",
                      teeth_and_tongue=len(inside))


# -- shapes that are in the file --------------------------------------------------------------------
def judge(path, jaws, blinks):
    """What is wrong with the shapes a file brings, in words. They are played as they are."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    head = Head(path)
    faces, p = head.faces, head.points
    moves, starts = {}, np.r_[0, np.cumsum([q["count"] for q in head.parts])]
    for k, part in enumerate(head.parts):
        mesh = head.doc["meshes"][part["mesh"]]
        prim, ids = mesh["primitives"][part["prim"]], slice(starts[k], starts[k + 1])
        for name, target in zip(mesh.get("extras", {}).get("targetNames", []), prim.get("targets", [])):
            if name in (*jaws, *blinks) and "POSITION" in target:
                moves.setdefault(name, np.zeros(p.shape))[ids] = np.einsum("nij,nj->ni", head.turns[ids], head.values(target["POSITION"]))
    label, notes = head.pieces(), []

    def normals(q):
        n = np.cross(q[faces[:, 1]] - q[faces[:, 0]], q[faces[:, 2]] - q[faces[:, 0]])
        return n, np.linalg.norm(n, axis=1)
    before, area = normals(p)
    for name, move in moves.items():
        far = np.linalg.norm(move, axis=1)
        peak = far.max(initial=0)
        if peak <= 1e-9:
            notes.append(f"The shape {name} moves nothing")
            continue
        if name in blinks:
            for _, _, piece in balls(head, label):
                q = p[label == piece]
                if np.ptp(q + move[label == piece], axis=0).min() < .6 * np.ptp(q, axis=0).min():
                    notes.append(f"The shape {name} squashes an eyeball instead of closing a lid over it")
                    break
            continue
        size = np.ptp(p, axis=0).max()
        moving = np.unique(faces[(far[faces] > .25 * peak).any(1)])
        own = [k for k in np.unique(label[moving]) if (label == k).sum() < .2 * len(p)]
        grows = any(np.ptp((p + move)[label == k], axis=0).max() > 1.3 * np.ptp(p[label == k], axis=0).max()
                    or np.ptp((p + move)[label == k][:, 1]) > 1.5 * max(np.ptp(p[label == k][:, 1]), 1e-9) for k in own)
        if not grows:
            _, spot = np.unique(np.round(p / size * 2e5).astype(np.int64), axis=0, return_inverse=True)
            spot = spot.reshape(-1)
            edge = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
            ends = spot[edge]
            long = np.linalg.norm(p[edge[:, 0]] - p[edge[:, 1]], axis=1)
            net = coo_matrix((np.maximum(long, 1e-12), (ends[:, 0], ends[:, 1])), (spot.max() + 1,) * 2).tocsr()
            close = cKDTree(p[moving]).query_pairs(.012 * size, output_type="ndarray")
            apart = np.linalg.norm(move[moving[close[:, 0]]] - move[moving[close[:, 1]]], axis=1) > .5 * peak if len(close) else np.zeros(0, bool)
            tried = moving[close[apart][:: max(1, apart.sum() // 24)]] if apart.any() else np.zeros((0, 2), int)
            grows = any(not np.isfinite(dijkstra(net, directed=False, indices=spot[a], limit=.05 * size)[spot[b]]) for a, b in tried)
        after, _ = normals(p + move)
        turn = (before * after).sum(1) < .25 * area * np.linalg.norm(after, axis=1)
        there = (far[faces] > .1 * peak).any(1)
        if not grows:
            notes.append(f"The shape {name} pulls the skin down and parts no lips")
        if area[turn & there].sum() > .03 * area[there].sum():
            notes.append(f"The shape {name} folds the skin")
    return notes
