"""A static GLB as one list of triangles, with its seams, its pictures from all sides and the votes of those pictures."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from capabilities.retexture import mesh as shaded
from workbench.check_surface import Surface
from workbench.part_edit_scene import EditScene, unit
from workbench.sight import Sight
from workbench.triangle_tree import numba_lib, njit

# All sides at eye level, four from above, two from below, top and bottom: (yaw, pitch).
VIEWS = ([(yaw, 12) for yaw in range(0, 360, 45)] + [(yaw, 48) for yaw in (22, 112, 202, 292)]
         + [(67, -35), (247, -35), (0, 89), (0, -89)])
FAR = 4.5            # eye distance, in radii of the model
MARGIN = .06
PAPER = 236
TEXTURE = 1024       # longest side of a texture in these pictures


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Whole:
    """`tri` holds every triangle in millimetres, Z up, node by node as the file stores them."""

    def __init__(self, path, nodes=None):
        self.path = Path(path).resolve()
        self.scene = EditScene(self.path)
        meshes = [i for i in self.scene.active() if "mesh" in self.scene.nodes[i]]
        self.names = {i: self.scene.nodes[i].get("name") or f"node{i}" for i in meshes}
        repeated = sorted(name for name, count in Counter(self.names.values()).items() if count > 1)
        if repeated:
            raise ValueError(f"nodes have the same mesh name {repeated}; give each mesh a distinct name")
        if nodes is not None:
            unknown = set(nodes) - set(self.names.values())
            if unknown:
                raise ValueError(f"the model has no mesh named {sorted(unknown)}. It has {sorted(self.names.values())}")
            meshes = [i for i in meshes if self.names[i] in nodes]
        if not meshes:
            raise ValueError("the model has no triangles")
        animated = {channel["target"].get("node") for animation in self.scene.doc.get("animations", [])
                    for channel in animation["channels"]}
        self.batches, start = [], 0                       # (node, primitive, first triangle, Batch)
        for node in meshes:
            if "skin" in self.scene.nodes[node] or node in animated:
                raise ValueError(f"{self.names[node]!r} is skinned or animated; export a static pose first")
            for prim, batch in enumerate(self.scene.geometry(node)):
                self.batches.append((node, prim, start, batch))
                start += len(batch.points)
        self.tri = np.concatenate([b.points for *_, b in self.batches])
        counts = [len(b.points) for *_, b in self.batches]
        self.node = np.repeat([n for n, *_ in self.batches], counts)
        self.batch = np.repeat(np.arange(len(counts)), counts)
        self.material = np.repeat([-1 if b.material is None else b.material for *_, b in self.batches], counts)
        self.low, self.high = self.tri.min((0, 1)), self.tri.max((0, 1))
        self.size = float(np.linalg.norm(self.high - self.low))
        cross = np.cross(self.tri[:, 1] - self.tri[:, 0], self.tri[:, 2] - self.tri[:, 0])
        self.area = np.linalg.norm(cross, axis=1) / 2
        self.normal = cross / np.maximum(2 * self.area, 1e-30)[:, None]
        self.centre = self.tri.mean(1)
        self._weld()

    def __len__(self):
        return len(self.tri)

    def _weld(self):
        """Corners at one place are one vertex, also across texture seams and materials."""
        step = max(np.finfo(float).tiny, self.size * 2e-7)
        corners = self.tri.reshape(-1, 3)
        _, first, index = np.unique(np.rint((corners - self.low) / step).astype(np.int64), axis=0, return_index=True,
                                    return_inverse=True)
        self.points, self.faces = corners[first], index.reshape(-1, 3)
        ends = self.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        forward = ends[:, 0] < ends[:, 1]
        ends = np.sort(ends, 1)
        good = ends[:, 0] != ends[:, 1]
        face = np.repeat(np.arange(len(self.faces)), 3)[good]
        edges, which, count = np.unique(ends[good], axis=0, return_inverse=True, return_counts=True)
        which = which.reshape(-1)
        order = np.argsort(which, kind="stable")
        face, which, direction = face[order], which[order], forward[good][order]
        next_same = which[1:] == which[:-1]
        self.pairs = np.column_stack((face[:-1], face[1:]))[next_same]      # triangles that share an edge
        self.seam = which[:-1][next_same]                                   # and which edge that is
        self.opposed = (count[self.seam] == 2) & (direction[:-1] != direction[1:])[next_same]
        self.edges, self.edge_count = edges, count
        ab = self.points[edges]
        self.edge_length = np.linalg.norm(ab[:, 1] - ab[:, 0], axis=1)
        self.shell = groups(len(self.faces), self.pairs)

    def check_opaque(self):
        """Visibility in these edit tools assumes the first triangle hides the ones behind it."""
        for index in np.unique(self.material[self.material >= 0]):
            material = self.scene.doc["materials"][index]
            extensions = material.get("extensions", {})
            thin = extensions.get("KHR_materials_transmission", {}).get("transmissionFactor", 0)
            diffuse = extensions.get("KHR_materials_diffuse_transmission", {}).get("diffuseTransmissionFactor", 0)
            if material.get("alphaMode", "OPAQUE") != "OPAQUE" or thin or diffuse:
                name = material.get("name", f"material {index}")
                raise ValueError(f"{name!r} is transparent or masked; this tool needs opaque parts for visibility")

    def crease(self):
        """Angle in degrees at each pair of neighbours, negative where the surface folds inwards."""
        a, b = self.pairs.T
        angle = np.degrees(np.arccos(np.clip((self.normal[a] * self.normal[b]).sum(1), -1, 1)))
        inward = ((self.centre[b] - self.centre[a]) * self.normal[a]).sum(1) > 0
        return np.where(inward, -angle, angle)

    def wide_crease(self, reach):
        """The same angle between the surface `reach` mm to either side: a fold that is rounded over many small triangles
        shows here and not at any single edge."""
        from scipy.spatial import cKDTree
        a, b = self.pairs.T
        ends = self.points[self.edges[self.seam]]
        across = self.centre[b] - self.centre[a]
        along = unit(ends[:, 1] - ends[:, 0])
        across = unit(across - along * (across * along).sum(1, keepdims=True))
        tree, middle = cKDTree(self.centre), ends.mean(1)
        angle, inward = np.zeros(len(a)), np.zeros(len(a))
        for share in (.5, 1):
            left, right = (tree.query(middle + side * share * reach * across)[1] for side in (-1, 1))
            turn = np.degrees(np.arccos(np.clip((self.normal[left] * self.normal[right]).sum(1), -1, 1)))
            way = ((self.centre[right] - self.centre[left]) * (self.normal[left] - self.normal[right])).sum(1)
            fold = np.where((way > 0) & (turn < 150), turn, 0)
            inward = np.maximum(inward, fold)
        return inward

    def surface_order(self):
        """For every triangle of `Surface`, its number here. Both read the same file in another order."""
        scene = self.scene
        place = {(node, prim): (first, len(batch.points)) for node, prim, first, batch in self.batches}
        stack, out = list(scene.doc["scenes"][scene.doc.get("scene", 0)].get("nodes", [])), []
        while stack:
            i = stack.pop()
            stack += scene.nodes[i].get("children", [])
            if "mesh" in scene.nodes[i]:
                for prim, row in enumerate(scene.doc["meshes"][scene.nodes[i]["mesh"]]["primitives"]):
                    first, count = place.get((i, prim), (None, None))
                    if first is None:
                        row = scene.doc["accessors"][row["indices"] if "indices" in row else row["attributes"]["POSITION"]]
                        out.append(np.full(row["count"] // 3, -1))
                    else:
                        out.append(np.arange(first, first + count))
        return np.concatenate(out)


def groups(count, pairs, keep=None):
    """Number of the connected group of each of `count` things."""
    if keep is not None:
        pairs = pairs[keep]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    return connected_components(graph, directed=False)[1]


def groups_edges(whole, node):
    """How many triangles of one node meet at each of its edges."""
    ends = np.sort(whole.faces[whole.node == node][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    return np.unique(ends[ends[:, 0] != ends[:, 1]], axis=0, return_counts=True)[1]


def cameras(points, size, views=VIEWS, radius=None):
    """One camera for each (yaw, pitch), close enough that the points fill the picture. For a detail, `radius` is that of the
    whole model, so that the eye stays outside it."""
    points = np.asarray(points).reshape(-1, 3)
    low, high = points.min(0), points.max(0)
    centre, radius = (low + high) / 2, max(float(np.linalg.norm(high - low)) / 2, radius or 0, 1e-6)
    corners = points[::max(1, len(points) // 20000)]
    out = []
    for yaw, pitch in views:
        cam = Sight(yaw, pitch, 0, 1., centre, (size / 2, size / 2), FAR * radius, (size, size))
        seen, _ = cam.project(corners)
        lo, hi = seen.min(0), seen.max(0)
        cam.scale = size * (1 - 2 * MARGIN) / max(float((hi - lo).max()), 1e-9)
        cam.pixel = size / 2 - ((lo + hi) / 2 - size / 2) * cam.scale
        out.append(cam)
    return out


@njit(cache=True)
def _paint(xy, z, width, height, face, weights, near):
    """The nearest triangle at every pixel centre with its corner shares (the smaller z is the nearer one)."""
    for t in range(len(xy)):
        ax, ay, bx, by, cx, cy = xy[t, 0, 0], xy[t, 0, 1], xy[t, 1, 0], xy[t, 1, 1], xy[t, 2, 0], xy[t, 2, 1]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if area == 0:
            continue
        x0, x1 = max(0, int(np.ceil(min(ax, bx, cx) - .5))), min(width - 1, int(np.floor(max(ax, bx, cx) - .5)))
        y0, y1 = max(0, int(np.ceil(min(ay, by, cy) - .5))), min(height - 1, int(np.floor(max(ay, by, cy) - .5)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + .5, y + .5
                a = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
                b = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
                c = 1 - a - b
                if min(a, b, c) < -1e-7:
                    continue
                depth = a * z[t, 0] + b * z[t, 1] + c * z[t, 2]
                if depth < near[y, x]:
                    near[y, x], face[y, x] = depth, t
                    weights[y, x, 0], weights[y, x, 1], weights[y, x, 2] = a, b, c


def first_surface(surface, cam, selector=slice(None)):
    """(triangle of `surface` or -1, its corner shares) at every pixel."""
    if not numba_lib.is_dir():
        return surface.rasterize(cam, cam.size, selector)[:2]
    indices = np.arange(len(surface.position))[selector]
    width, height = cam.size
    face, weights, near = np.full((height, width), -1), np.zeros((height, width, 3)), np.full((height, width), np.inf)
    xy, z = cam.project(surface.position[indices])
    _paint(np.ascontiguousarray(xy), np.ascontiguousarray(z), width, height, face, weights, near)
    hit = face >= 0
    share = weights[hit] * -z[face[hit]]                  # back to shares on the triangle itself
    weights[hit] = share / share.sum(1, keepdims=True)
    return np.where(hit, indices[face], -1), weights.astype(np.float32)


def broad_side(points):
    """The yaw that shows most of a model: a quarter view, turned towards the wide side of a flat one."""
    flat = points[:, :2] - points[:, :2].mean(0)
    size, ways = np.linalg.eigh(flat.T @ flat / len(flat))
    if size[1] < 2.2 * size[0]:
        return 30
    yaw = np.degrees(np.arctan2(ways[0, 0], -ways[1, 0]))
    return round((yaw + 90) % 180 - 90) + 15


class Eye:
    """Pictures of a model: plain, evenly lit, with the triangle at every pixel."""

    def __init__(self, whole):
        self.whole, self.order = whole, whole.surface_order()
        self.surface = Surface(whole.path, slots=("base_color",), largest=TEXTURE)
        if len(self.order) != len(self.surface.position):
            raise ValueError("the model mixes triangles with lines or points; export triangles only")
        # Without stored normals a face is flat, by the rule of the format. So a cut cannot change how it looks.
        self.flat = np.concatenate([np.full(len(b.points), "NORMAL" not in b.attrs) for *_, b in whole.batches])
        # A dark model is lifted, so that the segmenter and the reader of the sheet see its parts.
        some = np.linspace(0, len(self.order) - 1, min(len(self.order), 20000)).astype(int)
        base = self.surface.samples(some, np.full((len(some), 3), 1 / 3, np.float32))[0]
        self.gain = float(np.clip(.75 / max(np.quantile(base.max(1), .8), .05), 1, 2.2))

    def look(self, cam, selector=slice(None), colour=True):
        """(picture RGBA, triangle per pixel or -1, its slope towards the eye, depth in mm)."""
        face, weights = first_surface(self.surface, cam, selector)
        hit = face >= 0
        slope, image = np.zeros(hit.shape, np.float32), np.zeros((*hit.shape, 4), np.uint8)
        own = np.where(hit, self.order[face], -1)
        ids, mix = face[hit], weights[hit]
        at = (self.surface.position[ids] * mix[..., None]).sum(1)
        eye = cam.at + cam.back * cam.distance
        ray = eye - at
        reach = np.linalg.norm(ray, axis=1)
        ray /= reach[:, None]
        slope[hit] = np.abs((self.whole.normal[own[hit]] * ray).sum(1))
        if colour:
            base, rough_metal, _, normal, _, _ = self.surface.samples(ids, mix)
            normal = np.where(self.flat[own[hit]][:, None], self.whole.normal[own[hit]], normal)
            way = np.where((normal * ray).sum(1)[:, None] < 0, -normal, normal)
            lamp = cam.back * .8 + cam.up * .5 - cam.right * .3
            base = base * self.gain
            lit = .5 + .6 * np.clip(way @ (lamp / np.linalg.norm(lamp)), 0, 1)
            image[hit] = np.column_stack((np.clip(base * lit[:, None], 0, 1) * 255, np.full(len(ids), 255))).astype(np.uint8)
        far = np.full(hit.shape, np.inf)
        far[hit] = reach
        return image, own, slope, far


def on_paper(image, paper=PAPER):
    alpha = image[..., 3:4] / 255.
    return (image[..., :3] * alpha + paper * (1 - alpha)).astype(np.uint8)


def rims(far, tolerance, reach=2):
    """Pixels beside a jump in depth or beside the background, where a mask easily spills over."""
    jump = np.zeros(far.shape, bool)
    for axis in (0, 1):
        a, b = (far[:-1], far[1:]) if axis == 0 else (far[:, :-1], far[:, 1:])
        with np.errstate(invalid="ignore"):
            step = np.abs(a - b) > tolerance
        step |= np.isinf(a) != np.isinf(b)
        if axis == 0:
            jump[:-1] |= step
            jump[1:] |= step
        else:
            jump[:, :-1] |= step
            jump[:, 1:] |= step
    return binary_dilation(jump, iterations=reach - 1) if reach > 1 else jump


def colours(count):
    import colorsys
    return np.array([colorsys.hsv_to_rgb(i * .381966 % 1, .55 + .25 * (i % 2), .95) for i in range(count)])


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1) + "\n")
