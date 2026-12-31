"""Deterministic, lit Y-up tile meshes. Only execution needs Pillow and NumPy."""
import math
from pathlib import Path


DEFAULTS = {"tile_size": 16, "pixels_per_unit": 16, "wall_height": 1.0,
            "margin": 0, "spacing": 0, "ramp_style": "slope", "stair_count": 4,
            "collider": "none", "texture_filter": "nearest"}
FIELDS = "input tiles " + " ".join(DEFAULTS)
CHOICES = {"ramp_style": ["slope", "stairs"], "collider": ["none", "box", "trimesh"],
           "texture_filter": ["nearest", "linear"]}
ROLES = ("floor", "wall", "ramp", "edge")
DIRECTIONS = ("north", "east", "south", "west")


def outputs(job):
    files = {"": "glb", "tileset.glb": "glb", "atlas.png": "image", "tile3d.json": "tile3d"}
    return files


def _options(job):
    opts = {**DEFAULTS, **{k: job[k] for k in DEFAULTS if k in job}}
    for key, values in CHOICES.items():
        if opts[key] not in values:
            raise ValueError(f"choose {key} from {values}")
    size = opts["tile_size"]
    if type(size) is int:
        size = [size, size]
    if (not isinstance(size, list) or len(size) != 2
            or any(type(v) is not int or not 1 <= v <= 16384 for v in size)):
        raise ValueError("tile_size needs a pixel count or [width,height] in 1..16384")
    opts["tile_size"] = size
    for key in ("margin", "spacing"):
        if type(opts[key]) is not int or opts[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("wall_height", "pixels_per_unit"):
        v = opts[key]
        if type(v) not in (int, float) or not 0 < v <= 1e6:
            raise ValueError(f"{key} must be positive and at most 1000000")
    if type(opts["stair_count"]) is not int or not 1 <= opts["stair_count"] <= 256:
        raise ValueError("stair_count must be an integer in 1..256")
    w, d = size
    ppu = opts["pixels_per_unit"]
    if ppu < 1e-6 or min(w / ppu, d / ppu, opts["wall_height"]) < .001:
        raise ValueError("use pixels_per_unit >= 0.000001 and tile dimensions >= 0.001")
    return opts


def _fitting(size, tile):
    """The smallest margin and spacing up to 8 pixels that make the atlas a whole number of tiles."""
    for total, margin, gap in sorted((m + g, m, g) for m in range(9) for g in range(9)):
        if all((extent - 2 * margin + gap) % (t + gap) == 0 and extent - 2 * margin >= t for extent, t in zip(size, tile)):
            return f"margin {margin} and spacing {gap}"
    return ""


def _atlas_grid(opts, size):
    margin, gap = opts["margin"], opts["spacing"]
    counts = []
    for extent, tile in zip(size, opts["tile_size"]):
        n, remainder = divmod(extent - 2 * margin + gap, tile + gap)
        if n < 1 or remainder:
            fits = _fitting(size, opts["tile_size"])
            raise ValueError(f"atlas {size} must fit tile_size, margin and spacing exactly"
                             + (f". With this tile_size {fits} fits" if fits else ""))
        counts.append(n)
    return counts


def _tiles(tiles, capacity):
    if not isinstance(tiles, list) or not 1 <= len(tiles) <= 65536:
        raise ValueError("tiles needs 1..65536 mesh definitions")
    for index, item in enumerate(tiles):
        if type(item) is int:
            item = {"tile": item}
        if not isinstance(item, dict) or "tile" not in item or set(item) - {"tile", "role", "direction", "floor"}:
            raise ValueError(f"tiles[{index}] needs a tile index or tile, role, direction, floor")
        role = item.get("role", "floor")
        direction = item.get("direction", "north")
        if role not in ROLES or direction not in DIRECTIONS:
            raise ValueError(f"tiles[{index}] requires role in {ROLES} and direction in {DIRECTIONS}")
        if "floor" in item and role == "floor":
            raise ValueError("floor tile only applies to wall, ramp or edge")
        for key in ("tile", "floor"):
            if key in item:
                value = item[key]
                if type(value) is not int or value < 0 or (capacity and value >= capacity):
                    raise ValueError(f"{key} must be a zero-based index inside the atlas")
        yield item["tile"], role, direction, item.get("floor")


def validate(job, size=None):
    opts = _options(job)
    capacity = math.prod(_atlas_grid(opts, size)) if size else None
    if len(set(_tiles(job["tiles"], capacity))) != len(job["tiles"]):
        raise ValueError("Use distinct tile definitions")


def _faces(item, cell_size, opts):
    """Yield each rectangle as tile, bottom left, vector to right, vector to top."""
    import numpy as np

    w, height, d = cell_size
    tile, role = item["tile"], item["role"]
    turn = DIRECTIONS.index(item["direction"])
    if turn % 2:
        w, d = d, w
    dx, dz = [(1, 0), (0, 1), (-1, 0), (0, -1)][turn]
    right = np.array([dx, 0., dz]) * w
    forward = np.array([dz, 0., -dx]) * d
    rise = np.array([0., height, 0.])
    corner = -(right + forward) / 2
    if item.get("floor") is not None:
        yield item["floor"], corner, right, forward
    if role == "floor":
        yield tile, corner, right, forward
    elif role == "wall":
        yield tile, corner + forward, right, rise
    elif role == "edge":
        yield tile, corner + forward + right - rise, -right, rise
    elif opts["ramp_style"] == "slope":
        yield tile, corner, right, forward + rise
    else:
        count = opts["stair_count"]
        for i in range(count):
            base = corner + (forward + rise) * (i / count)
            yield tile, base, right, rise / count
            yield tile, base + rise / count, right, forward / count


def _spans(length, period, linear):
    """Segment in texel space. Crop partial repeats instead of stretching them."""
    if length > period * 4096:
        raise ValueError("too many texture repeats, reduce wall_height or pixels_per_unit")
    for start in range(0, math.ceil(length), period):
        end = min(start + period, length)
        if start and end - start < 1e-8:
            continue
        # Clamp the outer half texel only for linear sampling, retaining interior density.
        cuts = [start, end]
        if linear:
            cuts += [v for v in {start + .5, start + period - .5} if start < v < end]
            cuts.sort()
        for a, b in zip(cuts, cuts[1:]):
            def uv(pos):
                return min(period - .5, max(.5, pos - start)) if linear else pos - start
            yield a / length, b / length, uv(a), uv(b)


def _surface(faces, meta):
    import numpy as np

    tw, th = meta["tile_size"]
    gap, margin = meta["spacing"], meta["margin"]
    ppu = meta["pixels_per_unit"]
    linear = meta["texture_filter"] == "linear"
    positions, normals, coords = [], [], []
    for tile, origin, across, up in faces:
        x = margin + (tile % meta["columns"]) * (tw + gap)
        y = margin + (tile // meta["columns"]) * (th + gap)
        normal = np.cross(across, up)
        normal /= np.linalg.norm(normal)
        width, height = np.linalg.norm(across) * ppu, np.linalg.norm(up) * ppu
        for a, b, u0, u1 in _spans(width, tw, linear):
            for c, d, v0, v1 in _spans(height, th, linear):
                if len(positions) >= 65532:
                    raise ValueError("too many quads in one tile, reduce repeats or stair_count")
                left, right = origin + a * across, origin + b * across
                positions.extend([left + c*up, right + c*up, right + d*up, left + d*up])
                normals.extend([normal] * 4)
                coords.extend([(x+u0, y+th-v0), (x+u1, y+th-v0),
                               (x+u1, y+th-v1), (x+u0, y+th-v1)])
    return (np.asarray(positions, dtype="<f4"), np.asarray(normals, dtype="<f4"),
            (np.asarray(coords) / meta["atlas_size"]).astype("<f4"))


def _boxes(faces, thickness):
    """One oriented box per unsplit surface, inset behind its visible side."""
    import numpy as np

    for _, origin, across, up in faces:
        w, h = np.linalg.norm(across), np.linalg.norm(up)
        right, vertical = across / w, up / h
        normal = np.cross(right, vertical)
        center = origin + (across + up - normal * thickness) / 2
        yield center, np.column_stack([right, vertical, normal]), [w, h, thickness]


def _box_mesh(center, basis, size):
    import numpy as np

    points, normals = [], []
    half = basis.T * np.array(size)[:, None] / 2
    for i in range(3):
        for sign in (-1, 1):
            origin = center + sign * half[i]
            a, b = half[(i+1) % 3], sign * half[(i+2) % 3]
            points.extend([origin-a-b, origin+a-b, origin+a+b, origin-a+b])
            normals.extend([basis[:, i] * sign] * 4)
    return np.array(points, dtype="<f4"), np.array(normals, dtype="<f4")


def _glb(path, meta, geometry, masked):
    import numpy as np
    from spatial import GLBuffer

    data = GLBuffer()
    accessors, meshes, nodes = [], [], []
    sampler = 9728 if meta["texture_filter"] == "nearest" else 9729
    material = {"name": "Atlas", "doubleSided": True, "alphaMode": "MASK" if masked else "OPAQUE",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}}
    image = data.append((path.parent / meta["atlas"]).read_bytes())

    def accessor(array, kind, **extra):
        index = kind == "SCALAR"
        view = data.append(array.tobytes(), 34963 if index else 34962)
        accessors.append(dict(bufferView=view, componentType=5123 if index else 5126,
                              count=len(array), type=kind, **extra))
        return len(accessors) - 1

    def primitive(pos, normals, uv=None):
        attr = {"POSITION": accessor(pos, "VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist()),
                "NORMAL": accessor(normals, "VEC3")}
        indices = np.arange(0, len(pos), 4)[:, None] + [0, 1, 2, 0, 2, 3]
        prim = {"attributes": attr, "indices": accessor(indices.astype("<u2").ravel(), "SCALAR")}
        if uv is not None:
            attr["TEXCOORD_0"] = accessor(uv, "VEC2")
            prim["material"] = 0
        return prim

    for item, (surface, boxes) in zip(meta["items"], geometry):
        item["mesh"] = len(meshes)
        visible = primitive(*surface)
        meshes.append({"name": item["name"], "primitives": [visible]})
        if meta["collider"] != "none":
            item["collision_mesh"] = len(meshes)
            # Keep touching boxes independent. Trimeshes share the visible buffers.
            if boxes:
                shapes = [primitive(*_box_mesh(*box)) for box in boxes]
            else:
                attrs = {k: visible["attributes"][k] for k in ("POSITION", "NORMAL")}
                shapes = [{"attributes": attrs, "indices": visible["indices"]}]
            meshes.append({"name": item["name"] + "-colonly", "primitives": shapes})

    # Keep collision geometry out of the default scene and ordinary renders.
    scenes = []
    for key, name in (("mesh", "Tiles"), ("collision_mesh", "Collision")):
        if key not in meta["items"][0]:
            continue
        start = len(nodes)
        for i, item in enumerate(meta["items"]):
            label = item["name"] + ("-colonly" if key == "collision_mesh" else "")
            nodes.append(dict(name=label, mesh=item[key], translation=[i*meta["cell_size"][0], 0, 0]))
        scenes.append({"name": name, "nodes": list(range(start, len(nodes)))})
    data.write(path, {
        "asset": {"version": "2.0", "generator": "artpipe/tile3d"},
        "scene": 0, "scenes": scenes, "nodes": nodes, "meshes": meshes, "accessors": accessors,
        "materials": [material], "textures": [{"sampler": 0, "source": 0}],
        "images": [{"bufferView": image, "mimeType": "image/png"}],
        "samplers": [{"magFilter": sampler, "minFilter": sampler, "wrapS": 33071, "wrapT": 33071}],
    })


def tile3d(job, dest, resolve, render):
    from PIL import Image
    from spatial import write_json

    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    with Image.open(resolve(job["input"])) as source:
        validate(job, source.size)
        atlas = source.convert("RGBA")
    opts = _options(job)
    w, d = opts["tile_size"]
    ppu = opts["pixels_per_unit"]
    spacing = [w / ppu, opts["wall_height"], d / ppu]
    columns, rows = _atlas_grid(opts, atlas.size)
    meta = dict(opts, version=1, atlas="atlas.png", glb="tileset.glb", columns=columns,
                atlas_size=list(atlas.size), cell_size=spacing, axes=["right", "up", "down_map"],
                items=[])
    geometry = []
    for index, key in enumerate(_tiles(job["tiles"], columns * rows)):
        tile, role, direction, floor = key
        item = dict(id=index, name=f"{role}_{tile}_{direction}", role=role,
                    tile=tile, direction=direction)
        if floor is not None:
            item.update(floor=floor, name=item["name"] + f"_floor_{floor}")
        faces = list(_faces(item, spacing, opts))
        boxes = list(_boxes(faces, 1 / ppu)) if opts["collider"] == "box" else []
        geometry.append((_surface(faces, meta), boxes))
        meta["items"].append(item)
    atlas.save(dest / meta["atlas"])
    masked = atlas.getextrema()[3][0] < 255
    _glb(dest / meta["glb"], meta, geometry, masked)
    write_json(dest / "tile3d.json", meta)
    return dest / meta["glb"]
