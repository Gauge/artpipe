"""Voronoi clipping of static solids, preserving Manifold face ancestry."""
import importlib.util
import json
import sys
from functools import lru_cache

import glbcheck
import spatial
from .plan import needs


@lru_cache(maxsize=1)
def manifold():
    library = needs({})["commands"][0]
    if "manifold3d" in sys.modules:
        module = sys.modules["manifold3d"]
        if module.__file__ != library:
            raise RuntimeError("Another Manifold build is already loaded")
        return module
    spec = importlib.util.spec_from_file_location("manifold3d", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[spec.name] = module
    return module


def sites(mesh, count, rng):
    import numpy as np

    samples = []
    for _ in range(128):
        points = rng.uniform(*mesh.bounds, size=(max(64, count*2), 3))
        samples.extend(points[mesh.contains(points)])
        if len(samples) >= count:
            return np.asarray(samples[:count])
    raise ValueError("Could not sample interior points for a thin or open solid")


def fracture(vertices, faces, points):
    import numpy as np

    mf = manifold()
    solid = mf.Manifold(mf.Mesh64(np.array(vertices, dtype=np.float64),
                                  np.array(faces, dtype=np.uint64))).as_original()
    if solid.is_empty():
        raise ValueError(f"Cannot fracture mesh ({solid.status()})")
    for i, site in enumerate(points):
        part = solid
        for j, other in enumerate(points):
            if j == i:
                continue
            inward = site-other
            inward /= np.linalg.norm(inward)
            part = part.trim_by_plane(inward, float(inward @ ((site+other)/2)))
        if part.is_empty():
            raise ValueError(f"Voronoi site {i} has no solid")
        for island in part.decompose():
            raw = island.to_mesh64()
            cut = np.zeros(len(raw.tri_verts), dtype=bool)
            for start, stop, owner in zip(raw.run_index, raw.run_index[1:], raw.run_original_id):
                cut[start//3:stop//3] = owner != solid.original_id()
            yield i, raw.vert_properties[:, :3].copy(), raw.tri_verts.copy(), cut


WELD = 1e-6  # glbcheck's weld grid in metres


def collapse_slivers(vertices, faces):
    """Weld at glbcheck's 1e-6 m grid and drop faces that collapse or have no area.

    Plane trims leave sub-micrometre slivers. Returns kept vertices, faces and the face mask."""
    import numpy as np

    vertices = np.asarray(vertices, dtype=np.float64)
    grid = np.rint(vertices.astype(np.float32).astype(np.float64) / WELD)
    _, first, labels = np.unique(grid, axis=0, return_index=True, return_inverse=True)
    tri = labels.reshape(-1)[faces]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 0] != tri[:, 2]) & (tri[:, 1] != tri[:, 2])
    points = vertices[first]
    cross = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    keep &= np.einsum("ij,ij->i", cross, cross) > 1e-24
    return points, tri[keep], keep


GREY, AMBER = [170, 176, 182, 255], [214, 130, 61, 255]


def coat(path):
    """The model's surface in the world: mesh, corners, texture places, material of each face, (factor, picture) of each material.

    Models without a material are grey."""
    import numpy as np
    import trimesh as tm

    scene = tm.load_scene(path, process=False, allow_remote=False)
    corners, uvs, owners, paints = [], [], [], []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if not isinstance(mesh, tm.Trimesh) or not len(mesh.faces):
            raise ValueError(f"{node} needs a mesh with triangles")
        material, uv = getattr(mesh.visual, "material", None), getattr(mesh.visual, "uv", None)
        factor = getattr(material, "baseColorFactor", None)
        image = getattr(material, "baseColorTexture", None) if uv is not None else None
        paints.append((np.asarray(GREY if factor is None and image is None else [255]*4 if factor is None else factor)[:3]/255,
                       None if image is None else image.convert("RGB")))
        corners.append(tm.transform_points(mesh.vertices, transform)[mesh.faces])
        uvs.append(np.zeros((len(mesh.faces), 3, 2)) if uv is None else uv[mesh.faces])
        owners.append(np.full(len(mesh.faces), len(paints)-1))
    if not corners:
        raise ValueError("No triangles to fracture")
    corners, uvs, owners = map(np.concatenate, (corners, uvs, owners))
    surface = tm.Trimesh(corners.reshape(-1, 3), np.arange(corners.size//3).reshape(-1, 3), process=False)
    return surface, corners, uvs, owners, paints


def painter(surface):
    """A function that gives world triangles the mean colour of the model's surface there, linear as glTF wants it."""
    import numpy as np
    import trimesh as tm

    surface, corners, uvs, owners, paints = surface
    spots = np.array([[1/3]*3, [2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])

    def paint(triangles):
        points = np.einsum("sk,tkx->tsx", spots, triangles).reshape(-1, 3)
        near, _, face = tm.proximity.closest_point(surface, points)
        weight = tm.triangles.points_to_barycentric(corners[face], near)
        place = np.einsum("pk,pkx->px", weight, uvs[face])
        colour = np.empty((len(points), 3))
        for i, (factor, image) in enumerate(paints):
            mine = owners[face] == i
            colour[mine] = factor
            if image is not None and mine.any():
                texel = tm.visual.color.uv_to_color(place[mine], image)[:, :3]/255
                colour[mine] *= linear(texel)
        return np.rint(np.clip(colour, 0, 1).reshape(-1, len(spots), 3).mean(axis=1)*255).astype(np.uint8)

    return paint


def linear(tone):
    import numpy as np
    return np.where(tone <= .04045, tone/12.92, ((tone+.055)/1.055)**2.4)


def screen(tone):
    import numpy as np
    return np.where(tone <= .0031308, tone*12.92, 1.055*np.maximum(tone, 0)**(1/2.4)-.055)


class Skin:
    """The colour pictures of a model on one sheet, with the place on it for each corner of a world triangle."""
    LIMIT = 4096

    def __init__(self, surface):
        import numpy as np
        from PIL import Image

        self.mesh, self.corners, self.uvs, self.owners, paints = surface
        pages, self.repeat = [], []
        for i, (factor, image) in enumerate(paints):
            turns = 1
            if image is None:
                page = np.empty((8, 8, 3))
                page[:] = screen(np.asarray(factor))
            else:
                mine = self.uvs[self.owners == i]
                reach = (mine-np.floor(mine.min(axis=1, keepdims=True)+1e-6)).max(initial=1)
                turns = min(4, int(np.ceil(reach-1e-3)))  # a picture that repeats within one face
                page = np.tile(np.asarray(image)/255, (turns, turns, 1))
                page = screen(linear(page)*factor)
            pages.append(page)
            self.repeat.append(turns)
        cut = np.empty((8, 8, 3))
        cut[:] = screen(np.array(AMBER[:3])/255)
        pages.append(cut)
        shrink = min(1, self.LIMIT/(sum(len(p)+8 for p in pages)), self.LIMIT/(max(p.shape[1] for p in pages)+8))
        tiles, self.places, top = [], [], 0
        for page in pages:
            tile = Image.fromarray(np.rint(np.clip(page, 0, 1)*255).astype(np.uint8))
            if shrink < 1:
                tile = tile.resize([max(4, int(n*shrink)) for n in tile.size], Image.Resampling.LANCZOS)
            self.places.append((top+4, tile.width, tile.height))
            tiles.append(np.pad(np.asarray(tile), ((4, 4), (4, 4), (0, 0)), mode="edge"))  # no colour from the neighbour
            top += tile.height+8
        sheet = np.zeros((top, max(t.shape[1] for t in tiles), 3), dtype=np.uint8)
        for tile, (y, _, _) in zip(tiles, self.places):
            sheet[y-4:y-4+len(tile), :tile.shape[1]] = tile
        self.sheet = Image.fromarray(sheet)

    def lay(self, triangles, cut):
        import numpy as np
        import trimesh as tm

        spot = np.full((len(triangles), 3, 2), .5)
        page = np.full(len(triangles), len(self.places)-1)
        if not cut.all():
            _, _, face = tm.proximity.closest_point(self.mesh, triangles[~cut].mean(axis=1))
            weight = tm.triangles.points_to_barycentric(np.repeat(self.corners[face], 3, axis=0), triangles[~cut].reshape(-1, 3))
            uv = np.einsum("pk,pkx->px", weight, np.repeat(self.uvs[face], 3, axis=0)).reshape(-1, 3, 2)
            owner = self.owners[face]
            uv -= np.floor(self.uvs[face].min(axis=1, keepdims=True)+1e-6)
            spot[~cut], page[~cut] = np.clip(uv/np.array(self.repeat)[owner][:, None, None], 0, 1), owner
        top, wide, high = np.array(self.places)[page].T[..., None]
        x, y = 4+spot[..., 0]*wide, top+(1-spot[..., 1])*high
        return np.stack([x/self.sheet.width, 1-y/self.sheet.height], axis=-1).reshape(-1, 2)


def animate(path, fragments, step, rng):
    import numpy as np
    from shadowproxy import _write_glb

    doc, raw, _ = glbcheck._parse_glb_container(path)
    blob = bytearray(raw)
    nodes = {node["name"]: i for i, node in enumerate(doc["nodes"])}
    clip = dict(name="fracture", channels=[], samplers=[])
    doc["animations"] = [clip]

    def append(values, kind):
        values = np.asarray(values, dtype="<f4")
        blob.extend(bytes(-len(blob) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=values.nbytes))
        blob.extend(values.tobytes())
        accessor = dict(bufferView=len(doc["bufferViews"])-1, type=kind,
                        componentType=5126, count=len(values))
        if kind == "SCALAR":
            accessor.update(min=[0], max=[float(values[-1])])
        doc["accessors"].append(accessor)
        return len(doc["accessors"])-1

    times = np.arange(step["frames"])/step["fps"]
    timing = append(times, "SCALAR")
    angle = times[:, None]*step["spin"]/2
    for row in fragments:
        index = nodes[row["node"]]
        node = doc["nodes"][index]
        node.pop("matrix", None)
        node["translation"] = row["pivot"]
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rotation = np.column_stack((axis*np.sin(angle), np.cos(angle)))
        position = row["pivot"] + times[:, None]*np.asarray(row["velocity"])
        position[:, 1] -= .5*step["gravity"]*times**2
        for field, values in (("translation", position), ("rotation", rotation)):
            output = append(values, f"VEC{values.shape[1]}")
            clip["channels"].append(dict(sampler=len(clip["samplers"]), target=dict(node=index, path=field)))
            clip["samplers"].append(dict(input=timing, output=output, interpolation="LINEAR"))
    _write_glb(path, doc, blob)


def check_rest(path, sources, rows):
    import numpy as np
    import trimesh as tm

    doc, blob, _ = glbcheck._parse_glb_container(path)
    nodes = {n["name"]: n for n in doc["nodes"]}

    def read(index):
        return glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [blob])

    clip = doc["animations"][0]
    frame0 = {}
    for channel in clip["channels"]:
        target = channel["target"]
        key = (doc["nodes"][target["node"]]["name"], target["path"])
        frame0[key] = read(clip["samplers"][channel["sampler"]]["output"])[0]
    exteriors = [[] for _ in sources]
    total, area = 0., 0.
    for row in rows:
        name = row["node"]
        if not np.array_equal(frame0[name, "rotation"], [0, 0, 0, 1]):
            raise ValueError("Non-identity rest rotation")
        primitive = doc["meshes"][nodes[name]["mesh"]]["primitives"][0]
        points = read(primitive["attributes"]["POSITION"]).astype(float) + frame0[name, "translation"]
        faces = read(primitive["indices"]).reshape(-1, 3)
        mesh = tm.Trimesh(points, faces, process=False)
        total += mesh.volume
        area += mesh.area
        outer = np.delete(mesh.triangles, row["interior"], axis=0)
        if len(outer):
            exteriors[row["part"]].append(outer)

    error = 0.
    for source, triangles in zip(sources, exteriors):
        vertices = np.concatenate(triangles).reshape(-1, 3)
        outer = tm.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3), process=False)
        for a, b in ((source, outer), (outer, source)):
            samples = np.vstack([a.vertices, a.triangles_center])
            distances = tm.proximity.closest_point(b, samples)[1]
            error = max(error, float(distances.max()))
    volume = sum(m.volume for m in sources)
    # Local vertices and translation each round to float32, and sliver collapse
    # moves vertices within one weld cell. Use a world-space allowance and the
    # corresponding surface-area volume bound.
    allowance = 4*np.finfo(np.float32).eps*max(abs(m.bounds).max() for m in sources) + WELD*3**.5
    return dict(rest_error=error, volume_error=float(abs(total-volume)/volume),
                source_volume=float(volume), fragment_volume=float(total),
                rest_allowance=float(allowance), volume_allowance=float(area*allowance/volume))


def run(step, dest, resolve, render):
    import numpy as np
    import trimesh as tm
    from capabilities.collision.geometry import parts

    rng = np.random.default_rng(step["seed"])
    scene, rows, sources = tm.Scene(), [], []
    surface = coat(resolve(step["input"]))
    pictures = any(image is not None for _, image in surface[-1])
    paint = Skin(surface) if pictures else painter(surface)
    if pictures:
        material = tm.visual.material.PBRMaterial(name="Surface", baseColorTexture=paint.sheet, metallicFactor=0, roughnessFactor=.8)
    for index, (node, source) in enumerate(parts(resolve(step["input"]))):
        sources.append(source)
        points = sites(source, step["cells"], rng)
        for cell, vertices, faces, cut in fracture(source.vertices, source.faces, points):
            mesh = tm.Trimesh(vertices, faces, process=False)
            if not mesh.is_volume:
                raise ValueError("Expected a closed fragment")
            pivot = mesh.center_mass.copy()
            direction = pivot-source.center_mass
            speed = direction/max(np.linalg.norm(direction), np.finfo(float).tiny)*step["speed"]
            mesh.apply_translation(-pivot)
            points, kept, keep = collapse_slivers(mesh.vertices, mesh.faces)
            if not keep.all():
                clean = tm.Trimesh(points, kept, process=False)
                if clean.is_volume:
                    mesh, cut = clean, cut[keep]
            mesh.unmerge_vertices()
            if pictures:
                mesh.visual = tm.visual.TextureVisuals(uv=paint.lay(mesh.triangles + pivot, cut), material=material)
            else:
                colours = np.tile(np.array(AMBER, dtype=np.uint8), (len(cut), 1))
                if not cut.all():
                    colours[~cut, :3] = paint(mesh.triangles[~cut] + pivot)
                mesh.visual.face_colors = colours
            name = f"fragment_{len(rows)}"
            scene.add_geometry(mesh, node_name=name, geom_name=name)
            rows.append(dict(node=name, source=node, part=index, cell=cell, pivot=pivot.tolist(),
                             velocity=speed.tolist(), interior=np.flatnonzero(cut).tolist()))
    if not rows:
        raise ValueError("No closed solids found")
    path = dest / "fragments.glb"
    scene.export(path, tree_postprocessor=spatial.plain_surface)
    animate(path, rows, step, rng)
    report = dict(fragments=rows, units="m", up="+Y", seed=step["seed"], frames=step["frames"],
                  fps=step["fps"], **check_rest(path, sources, rows))
    (dest / "fracture.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return path


def measure(step, path):
    data = json.loads((path.parent / "fracture.json").read_text(encoding="utf-8"))
    valid = (data["rest_error"] <= data["rest_allowance"]
             and data["volume_error"] <= data["volume_allowance"]
             and all(f["interior"] for f in data["fragments"]))
    return dict(reconstruction=valid, rest_error=data["rest_error"], volume_error=data["volume_error"])
