"""Closed mesh edits with face ancestry and same-part material continuation."""

from copy import deepcopy

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
import trimesh

from capabilities.fracture.run import manifold
from capabilities.retexture.raster import _pixels, sample
from workbench.part_edit_scene import (
    Batch,
    fitted_tangent,
    frame,
    points_mm,
    texture_fields,
    unit,
)


WELD_MM = 0.0001


def welded(points):
    """Weld stored corners at a tenth of a micron in workbench units."""
    corners = points.reshape(-1, 3)
    keys = np.rint(corners / WELD_MM).astype(np.int64)
    _, first, indices = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return corners[first], indices.reshape(-1, 3)


def whole(triangles):
    vertices, faces = welded(triangles)
    return trimesh.Trimesh(vertices, faces, process=False)


def validate_solid(solid, label):
    if (
        solid.status() != manifold().Error.NoError
        or solid.is_empty()
        or solid.volume() <= 0
    ):
        raise ValueError(
            f"{label} does not make a nonempty closed solid ({solid.status()})"
        )
    return solid


def make_solid(triangles, label, *, identity=None):
    mesh = whole(triangles)
    if not mesh.is_volume:
        raise ValueError(f"{label} must be a consistently wound closed solid")
    points = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint64)
    mf = manifold()
    if identity is None:
        return validate_solid(
            mf.Manifold(mf.Mesh64(points, faces)), label
        ).as_original()
    properties = mf.Mesh64(
        points,
        faces,
        run_index=np.array([0, faces.size], dtype=np.uint64),
        run_original_id=np.array([identity], dtype=np.uint32),
        face_id=np.arange(len(faces), dtype=np.uint64),
    )
    return validate_solid(mf.Manifold(properties), label)


def inspect_branches(solid):
    mesh = solid.to_mesh64()
    ids = np.repeat(np.asarray(mesh.run_original_id), np.diff(mesh.run_index) // 3)
    return (
        mesh.vert_properties[mesh.tri_verts, :3],
        ids,
        np.asarray(mesh.face_id, dtype=int),
    )


def shell_faces(shell):
    """Identify the source faces of a closed boundary after a cut."""
    mesh = shell.to_mesh64()
    owners = np.repeat(mesh.run_original_id, np.diff(mesh.run_index) // 3)
    return frozenset(zip(owners, mesh.face_id))


def material_shells(shells, label):
    """Group each inward boundary with the smallest solid that contains it."""
    groups = [[shell] for shell in shells if shell.volume() > 0]
    order = sorted(groups, key=lambda group: group[0].volume())
    for shell in shells:
        if shell.volume() >= 0:
            continue
        raw = shell.to_mesh64()
        points = np.array(raw.vert_properties[:, :3], dtype=np.float64, order="C", copy=True)
        faces = np.array(raw.tri_verts[:, [0, 2, 1]], dtype=np.uint64, order="C", copy=True)
        mf = manifold()
        space = validate_solid(mf.Manifold(mf.Mesh64(points, faces)), label)
        lo, hi = np.reshape(shell.bounding_box(), (2, 3))
        for group in order:
            outer = group[0]
            low, high = np.reshape(outer.bounding_box(), (2, 3))
            if (lo >= low).all() and (hi <= high).all() and (space - outer).is_empty():
                group.append(shell)
                break
        else:
            centre = ((lo + hi) / 2).round(4).tolist()
            raise ValueError(f"{label}: cannot assign a sealed void at {centre} mm")
    return groups


def form(row, parent):
    """A closed stock shape to add, subtract or split with."""
    shape = row["kind"]
    if shape == "mesh":
        triangles = parent(row)
        return make_solid(triangles, "supplied cutter")
    at = points_mm(row.get("at", [0, 0, 0]), "stock position")
    axes = frame(row.get("axis", [0, 0, 1]), row.get("up"))
    if shape == "box":
        size = points_mm(row["size"], "box size")
        if np.any(size <= 0):
            raise ValueError("box size must be positive")
        stock = manifold().Manifold.cube(tuple(size), center=True)
    elif shape == "cylinder":
        length, radius = float(row["length"]), float(row["radius"])
        if not np.isfinite([length, radius]).all() or min(length, radius) <= 0:
            raise ValueError("cylinder length and radius must be positive")
        stock = manifold().Manifold.cylinder(
            length, radius, circular_segments=64, center=True
        )
    else:
        raise ValueError("stock kind must be box, cylinder or mesh")
    return validate_solid(
        stock.transform(np.column_stack((axes, at))), "stock"
    ).as_original()


def oriented_axes(direction):
    """Two orthogonal vectors in the cutting plane."""
    axes = frame(direction)
    return axes[:, :2]


class Body:
    """Keep the original face identities while performing geometric cuts."""

    def __init__(self, name, batches):
        self.name = name
        self.batches = batches
        self.triangles = np.concatenate([part.points for part in batches])
        self.starts = np.r_[0, np.cumsum([len(part.points) for part in batches])]
        self.identity = manifold().Manifold.reserve_ids(1)
        self.solid = make_solid(self.triangles, name, identity=self.identity)

    def output(self, pieces, swatch):
        """Discard temporary internal reveal faces and reuse exterior source UVs."""
        preserved = []
        generated = []
        for solid, repaint, hide in pieces:
            triangles, owners, ids = inspect_branches(solid)
            show = ~np.isin(owners, list(hide))
            same = show & (owners == self.identity) & ~np.full(len(owners), repaint)
            if np.any(show & ~same):
                generated.append(triangles[show & ~same])
            if same.any():
                selected, original = triangles[same], ids[same]
                if np.any((original < 0) | (original >= len(self.triangles))):
                    raise ValueError(
                        f"{self.name}: a clipped face has no material ancestry"
                    )
                for i, batch in enumerate(self.batches):
                    picked = (original >= self.starts[i]) & (
                        original < self.starts[i + 1]
                    )
                    if not picked.any():
                        continue
                    use, matching = selected[picked], original[picked] - self.starts[i]
                    bary = barycentric(batch.points[matching], use)
                    attrs = {
                        k: np.einsum("tij,tjk->tik", bary, v[matching])
                        for k, v in batch.attrs.items()
                    }
                    if "NORMAL" in attrs:
                        attrs["NORMAL"] = unit(attrs["NORMAL"])
                    if "TANGENT" in attrs:
                        attrs["TANGENT"] = fitted_tangent(
                            attrs["TANGENT"], attrs.get("NORMAL")
                        )
                    preserved.append(Batch(use, attrs, batch.material))
        if generated:
            preserved.append(swatch.paint(np.concatenate(generated)))
        # Boolean intersections can leave triangles that collapse at the
        # same weld precision used to evaluate the exported surfaces.
        vertices, faces = welded(np.concatenate([p.points for p in preserved]))
        keep = (
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 2] != faces[:, 0])
        )
        vertices = np.rint(vertices / WELD_MM) * WELD_MM
        # Share actual coordinates across materials and UV seams. Otherwise
        # float32 GLB serialization can make corners that welded in memory
        # land on opposite sides of a weld cell when the file is reopened.
        filtered, first = [], 0
        for batch in preserved:
            end = first + len(batch.points)
            selected = keep[first:end]
            if selected.any():
                row = batch.take(selected)
                row.points = vertices[faces[first:end][selected]]
                filtered.append(row)
            first = end
        preserved = filtered
        result = trimesh.Trimesh(vertices, faces[keep], process=False)
        if not result.is_volume:
            raise ValueError(
                f"{self.name}: edited surface is not watertight at {WELD_MM} mm weld precision"
            )
        return preserved, sum(len(row) for row in generated)


def barycentric(old, new):
    edge = old[:, 1:] - old[:, :1]
    target = new - old[:, :1]
    gram = np.einsum("tix,tjx->tij", edge, edge)
    weights = np.einsum(
        "tij,tkj->tki", np.linalg.pinv(gram), np.einsum("tkx,tjx->tkj", target, edge)
    )
    return np.concatenate((1 - weights.sum(axis=-1, keepdims=True), weights), axis=-1)


def swatch_region(material, texture, target_uv, triangles, *, single=False):
    """Find a two-dimensional donor patch wholly on a source UV island."""
    size = np.minimum([texture.width, texture.height], 1024)
    pixels = triangles * size
    covered = np.zeros(int(np.prod(size)), dtype=bool)
    for _, ids, _ in _pixels(pixels, tuple(size)):
        covered[ids] = True
    mask = covered.reshape(size[1], size[0])
    if not mask.any():
        raise ValueError(
            f"{material}: no rasterized UV island for same-part material continuation"
        )
    near = target_uv * size
    sizes = (40, 28, 20, 14, 10, 6, 4)
    if single:
        sizes = (320, 240, 160, 112, 80, 56) + sizes
    for wide in sizes:
        anchors = np.argwhere(minimum_filter(mask, size=wide + 2, mode="constant"))
        if wide > 40:
            # Keep a large crop local to the chosen donor, even on an atlas
            # shared by several islands of the same material.
            anchors = anchors[(abs(anchors[:, ::-1] - near).max(axis=1) <= wide / 2)]
        if len(anchors):
            dist = np.square(anchors[:, ::-1] - near).sum(axis=1)
            y, x = anchors[dist.argmin()]
            left, top = x - wide // 2, y - wide // 2
            return np.array((left, top, left + wide, top + wide)) / np.tile(size, 2)
    raise ValueError(f"{material}: too little continuous donor texture for a patch")


def donor_face(batches, near, direction=None):
    tri = np.concatenate([b.points for b in batches])
    ids = np.arange(len(tri))
    if direction is not None:
        normal = unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        desired = unit(points_mm(direction, "donor face direction"))
        ids = ids[(normal @ desired) > 0.65]
        if not len(ids):
            raise ValueError("the donor has no surface facing the requested direction")
    found = trimesh.triangles.closest_point(
        tri[ids], np.broadcast_to(near, (len(ids), 3))
    )
    best = ids[np.linalg.norm(found - near, axis=1).argmin()]
    for batch in batches:
        if best < len(batch.points):
            return batch, best
        best -= len(batch.points)


def patch_picture(texture, rectangle, *, normal=False, repeat=True):
    scale = np.tile([texture.width, texture.height], 2)
    tile = texture.crop(tuple(np.rint(rectangle * scale).astype(int)))
    if min(tile.size) < 2:
        raise ValueError("donor rectangle is too small on one of the material maps")
    if not repeat:
        return tile
    result = Image.new(tile.mode, (2 * tile.width, 2 * tile.height))
    pixels = np.asarray(tile)
    for y in range(2):
        for x in range(2):
            view = pixels[:: -1 if y else 1, :: -1 if x else 1].copy()
            if normal:
                if x:
                    view[:, :, 0] = 255 - view[:, :, 0]
                if y:
                    view[:, :, 1] = 255 - view[:, :, 1]
            result.paste(Image.fromarray(view), (x * tile.width, y * tile.height))
    return result


def clone_box(scene, batches, row):
    """Feather same-part surface detail onto a selected box in the original UVs."""
    region = row["shape"]
    if region["kind"] != "box":
        raise ValueError("surface clone uses a box-shaped reveal")
    at = points_mm(region["at"], "clone box centre")
    half = points_mm(region["size"], "clone box size") / 2
    basis = frame(region.get("axis", [0, 0, 1]), region.get("up"))
    appearance = row["appearance"]
    offset = points_mm(appearance["clone_offset"], "clone donor offset")
    feather = float(appearance.get("feather_mm", 4))
    if np.any(half <= 0) or not np.isfinite(feather) or feather <= 0:
        raise ValueError("clone box sides and feather must be positive")
    materials = {b.material for b in batches}
    count = 0
    for number in sorted(materials - {None}):
        material = deepcopy(scene.doc["materials"][number])
        fields = list(texture_fields(material))
        if not fields:
            continue
        relevant = [b for b in batches if b.material == number]
        copies = {}
        for field in fields:
            key = field["index"], field.get("texCoord", 0)
            if "KHR_texture_transform" in field.get("extensions", {}):
                raise ValueError("surface clone requires untransformed UVs")
            if key not in copies:
                picture = scene.texture(key[0]).convert("RGBA")
                source = np.asarray(picture)
                edited = source.copy().reshape(-1, 4)
                size = np.array(picture.size)
                hits = 0
                for batch in relevant:
                    coord = f"TEXCOORD_{key[1]}"
                    if coord not in batch.attrs:
                        continue
                    hits += clone_pixels(
                        batch,
                        batch.attrs[coord],
                        at,
                        half,
                        basis,
                        offset,
                        feather,
                        size,
                        source,
                        edited,
                    )
                if hits:
                    texture = scene.doc["textures"][key[0]]
                    new = Image.fromarray(edited.reshape(source.shape))
                    copies[key] = scene.add_texture(new, texture.get("sampler"))
                    count += hits
                else:
                    copies[key] = key[0]
            field["index"] = copies[key]
        if any(old[0] != new for old, new in copies.items()):
            material["name"] = material.get("name", "material") + " · continued"
            replace = scene.add_material(material)
            for batch in relevant:
                batch.material = replace
    if not count:
        raise ValueError(
            "surface clone reached no textured surface with a valid nearby donor"
        )
    return count


def clone_pixels(batch, uv, at, half, basis, offset, feather, size, source, edited):
    local = (batch.points - at) @ basis
    chosen = ((local.min(axis=1) < half) & (local.max(axis=1) > -half)).all(axis=1)
    if not chosen.any():
        return 0
    xyz, local = batch.points[chosen], local[chosen]
    chart = uv[chosen]
    normals = unit(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
    # Prefer the same face's tangent frame. This maps along the board even
    # when the offset crosses the diagonal inside its original UV chart.
    tangent = offset - (normals @ offset)[:, None] * normals
    shifted = barycentric(xyz, xyz + tangent[:, None])
    donor = np.einsum("tij,tjk->tik", shifted, chart)
    hits = 0
    flat = source.reshape(-1, 4)
    covered = np.zeros(len(flat), dtype=bool)
    for _, pixels, _ in _pixels(uv * size, tuple(size)):
        covered[pixels] = True
    for face, px, weights in _pixels(chart * size, tuple(size)):
        locations = np.einsum("ij,ijk->ik", weights, local[face])
        alpha = np.clip(np.min(half - abs(locations), axis=1) / feather, 0, 1)
        used = alpha > 0
        pick, blend = px[used], alpha[used, None]
        where = np.einsum("ij,ijk->ik", weights[used], donor[face[used]]) * size
        valid = ((where >= 0.5) & (where <= size - 0.5)).all(axis=1)
        pick, blend, where = pick[valid], blend[valid], where[valid]
        donor_px = np.floor(where).astype(int)
        valid = covered[donor_px[:, 1] * size[0] + donor_px[:, 0]]
        pick, blend, where = pick[valid], blend[valid], where[valid]
        colors = sample(source, where[:, 0], where[:, 1])
        edited[pick] = np.rint(flat[pick] * (1 - blend) + colors * blend)
        hits += len(pick)
    return hits


class Swatch:
    """A patch sampled from the edited part's existing material."""

    def __init__(
        self,
        scene,
        source,
        donor=None,
        grain=None,
        direction=None,
        *,
        project_uv=False,
        repeat=True,
    ):
        self.scene, self.source = scene, source
        self.donor, self.grain, self.direction = donor, grain, direction
        self.notes = []
        self.material = None
        self.continuation = None
        self.texture_axes = None
        self.vertex_color = None
        self.project_uv = project_uv
        self.repeat = repeat
        self.chart_points = None

    def prepare(self, centre):
        donor = (
            centre if self.donor is None else points_mm(self.donor, "appearance donor")
        )
        batch, face = donor_face(self.source, donor)
        name = batch.material
        self.material = name
        self.continuation = False
        if "COLOR_0" in batch.attrs:
            self.vertex_color = batch.points[face], batch.attrs["COLOR_0"][face]
        if name is None:
            if self.vertex_color is None:
                self.notes.append(
                    "donor has no material; cut uses the asset's default finish"
                )
            return
        material = deepcopy(self.scene.doc["materials"][name])
        info = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if info is None:
            info = next(texture_fields(material), None)
        if info is None:
            if self.vertex_color is None:
                self.notes.append(
                    "donor uses a uniform material; the cut inherits that same finish"
                )
            return
        coord = f"TEXCOORD_{info.get('texCoord', 0)}"
        if coord not in batch.attrs:
            raise ValueError("the donor material has a texture without its UV set")
        if any(
            row.get("texCoord", 0) != info.get("texCoord", 0)
            or "KHR_texture_transform" in row.get("extensions", {})
            for row in texture_fields(material)
        ):
            raise ValueError(
                "new texture patches require a common untransformed donor UV set"
            )
        uv = batch.attrs[coord][face]
        source_triangle = batch.points[face]
        uv_edges = uv[1:] - uv[0]
        if abs(np.linalg.det(uv_edges)) > 1e-10:
            self.texture_axes = np.linalg.solve(
                uv_edges, source_triangle[1:] - source_triangle[0]
            )
        source_uv = np.concatenate(
            [
                b.attrs[coord]
                for b in self.source
                if b.material == name and coord in b.attrs
            ]
        )
        offset = np.floor(uv.mean(axis=0))
        source_uv -= np.floor(source_uv.mean(axis=1, keepdims=True))
        photo = self.scene.texture(info["index"])
        bounds = swatch_region(
            material.get("name", str(name)),
            photo,
            uv.mean(axis=0) - offset,
            source_uv,
            single=not self.repeat,
        )
        edge_mm = np.linalg.norm(
            np.roll(batch.points[face], 1, axis=0) - batch.points[face], axis=1
        )
        edge_uv = np.linalg.norm(np.roll(uv, 1, axis=0) - uv, axis=1)
        good = edge_uv > 1e-9
        density = (
            float(np.median(edge_mm[good] / edge_uv[good])) if good.any() else 250.0
        )
        copies_per_axis = 2 if self.repeat else 1
        self.period = np.maximum(
            copies_per_axis * (bounds[2:] - bounds[:2]) * density, 0.1
        )
        if not self.repeat:
            # Use a shared frame so both sides of a cut sample the same patch.
            self.chart_points = np.concatenate(
                [row.points.reshape(-1, 3) for row in self.source]
            )
        wrap = 10497 if self.repeat else 33071
        self.scene.doc["samplers"].append(
            {"wrapS": wrap, "wrapT": wrap, "magFilter": 9729, "minFilter": 9987}
        )
        sampler = len(self.scene.doc["samplers"]) - 1
        tangent_map = material.get("normalTexture")
        copies = {}
        for field in texture_fields(material):
            key = field["index"], field is tangent_map
            picture = self.scene.texture(field["index"])
            if key not in copies:
                copies[key] = self.scene.add_texture(
                    patch_picture(picture, bounds, normal=key[1], repeat=self.repeat),
                    sampler,
                )
            field["index"] = copies[key]
            field["texCoord"] = 0
        material["name"] = material.get("name", "material") + " · continued"
        self.material = self.scene.add_material(material)
        self.continuation = True

    def paint(self, triangles):
        centre = triangles.reshape(-1, 3).mean(axis=0)
        if self.project_uv:
            if self.donor is None:
                raise ValueError(
                    "UV projection needs a donor point on the clean adjacent surface"
                )
            batch, face = donor_face(
                self.source,
                points_mm(self.donor, "UV projection donor"),
                self.direction,
            )
            attrs = {}
            weights = barycentric(
                batch.points[face : face + 1], triangles.reshape(1, -1, 3)
            ).reshape(*triangles.shape[:2], 3)
            for key, values in batch.attrs.items():
                inferred = weights @ values[face]
                attrs[key] = unit(inferred) if key == "NORMAL" else inferred
            if "TANGENT" in attrs:
                attrs["TANGENT"] = fitted_tangent(attrs["TANGENT"], attrs.get("NORMAL"))
            if not any(key.startswith(("TEXCOORD_", "COLOR_")) for key in attrs):
                raise ValueError(
                    "the UV projection donor has no coordinates or vertex colour"
                )
            return Batch(triangles, attrs, batch.material)
        if self.continuation is None:
            self.prepare(centre)
        attrs = {}
        if self.continuation:
            directions = unit(
                np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                )
            )
            uv = np.zeros((*triangles.shape[:2], 2))
            if self.direction is None:
                way = abs(directions).argmax(axis=1)
                groups = [(way == i, np.eye(3)[i]) for i in range(3)]
            else:
                groups = [(np.ones(len(triangles), dtype=bool), self.direction)]
            for rows, normal in groups:
                if rows.any():
                    normal = unit(points_mm(normal, "patch normal"))
                    if self.texture_axes is not None and self.grain is None:
                        across, up = self.texture_axes
                        projected = up - normal * (up @ normal)
                        if np.linalg.norm(projected) < 1e-8:
                            projected = np.cross(normal, across)
                        axes = frame(normal, projected)[:, :2]
                        if axes[:, 0] @ across < 0:
                            axes[:, 0] *= -1
                    else:
                        axes = frame(normal, self.grain)[:, :2]
                    if self.chart_points is None:
                        uv[rows] = (
                            (triangles[rows] - centre) @ axes
                        ) / self.period + 0.5
                    else:
                        projected = self.chart_points @ axes
                        midpoint = (projected.max(axis=0) + projected.min(axis=0)) / 2
                        # Fit uniformly to avoid stretching the grain along only one axis.
                        scale = max(
                            1.0, (np.ptp(projected, axis=0) / self.period).max()
                        )
                        uv[rows] = (triangles[rows] @ axes - midpoint) / (
                            self.period * scale
                        ) + 0.5
            attrs["TEXCOORD_0"] = uv
        if self.vertex_color is not None:
            original, colors = self.vertex_color
            weights = barycentric(
                original[None],
                (triangles - centre + original.mean(axis=0)).reshape(1, -1, 3),
            ).reshape(*triangles.shape[:2], 3)
            # Mirror across the three donor edges to keep values bounded
            # when the repaired surface extends beyond the donor triangle.
            projected = abs(weights[..., 1:] - 2 * np.round(weights[..., 1:] / 2))
            projected = np.where(
                projected.sum(axis=-1, keepdims=True) > 1, 1 - projected, projected
            )
            continuous = np.concatenate(
                (1 - projected.sum(axis=-1, keepdims=True), projected), axis=-1
            )
            attrs["COLOR_0"] = continuous @ colors
        return Batch(triangles, attrs, self.material)
