"""Hard-surface UV charts and glTF delivery for individual machine parts."""

from pathlib import Path

import numpy as np


def charts(points, faces):
    """Split by dominant signed normal and connected component, pack padded charts.

    Use the same physical scale for every patch and retain hard chart edges.
    """
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    mesh = trimesh.Trimesh(points, faces, process=False)
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0:
        raise ValueError("open or inverted mesh, check profile and hole spacing")
    n = mesh.face_normals
    axis = np.argmax(abs(n), axis=1)
    side = axis + 3 * (n[np.arange(len(n)), axis] < 0)
    adj = mesh.face_adjacency
    a, b = adj[side[adj[:, 0]] == side[adj[:, 1]]].T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(faces), len(faces)))
    count, index = connected_components(graph, directed=False)
    # Each chart gets its own copy of seam vertices. Never split internal edges.
    key, remap = np.unique(faces + index[:, None] * len(points), return_inverse=True)
    remap = remap.reshape(faces.shape)
    xyz = points[key % len(points)]
    chart = key // len(points)
    orient = np.empty(count, dtype=int)
    orient[index] = side
    axes = orient[chart, None] + [1, 2]
    flat = np.take_along_axis(xyz, axes % 3, axis=1)
    flat[orient[chart] >= 3, 0] *= -1
    origin = np.full((count, 2), np.inf)
    np.minimum.at(origin, chart, flat)
    flat -= origin[chart]
    sizes = np.zeros_like(origin)
    np.maximum.at(sizes, chart, flat)
    padding = .004 * sizes.max()
    sizes += 2 * padding
    width = max(sizes[:, 0].max(), 1.12 * np.sqrt(np.prod(sizes, axis=1).sum()))
    x = y = row = 0
    for i in np.argsort(-sizes[:, 1], kind="stable"):
        w, h = sizes[i]
        if x + w > width:
            x, y, row = 0, y+row, 0
        origin[i] = [x, y]
        row = max(row, h)
        x += w
    uv = (flat + origin[chart] + padding) / max(width, y+row)
    return xyz, remap, uv


def export(path, name, points, faces, material, wear=0):
    import trimesh
    from PIL import Image, ImageColor

    xyz, triangles, uv = charts(points, faces)
    rgb = ImageColor.getrgb(material["color"])
    paint = None
    if wear:
        if not 0 < wear <= 1:
            raise ValueError("wear is a paint fraction from 0 to 1")
        rng = np.random.default_rng(0)
        grain = rng.normal(0, .06, (256, 256)) + rng.normal(0, .05, (256, 1))
        tint = np.clip(1 - wear * abs(grain), .45, 1)
        paint = Image.fromarray((255 * tint).astype("uint8")).convert("RGB")
    # glTF baseColorFactor uses linear RGB. The texture itself is sRGB.
    color = np.array(rgb) / 255
    linear = np.where(color <= .04045, color/12.92, ((color+.055)/1.055)**2.4)
    surface = trimesh.visual.material.PBRMaterial(
        name=name, baseColorFactor=np.r_[linear, 1.], baseColorTexture=paint,
        metallicFactor=material["metallic"], roughnessFactor=material["roughness"])
    mesh = trimesh.Trimesh(xyz[:, [0, 2, 1]] * [.001, .001, -.001], triangles, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=surface))
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name=name, geom_name=name)
    Path(path).write_bytes(trimesh.exchange.gltf.export_glb(scene, include_normals=True))
