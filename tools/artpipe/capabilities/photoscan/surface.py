"""Photo atlas, geometric confidence and perspective-correct holdout rendering."""
import math

import cv2
import numpy as np
from PIL import Image
import trimesh

from .stereo import sample_depth


def confidence(index, depths, cameras, band, bounds):
    """Fraction of other depth maps agreeing near each observed point."""
    camera, depth = cameras[index], depths[index]
    y, x = np.nonzero(depth)
    rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(camera.K).T
    xyz = (rays * depth[y, x, None]) @ camera.R + camera.center
    inside = ((xyz >= bounds[0]) & (xyz <= bounds[1])).all(1)
    xyz = xyz[inside]
    score = np.zeros(len(xyz))
    for i, other in enumerate(cameras):
        if i != index:
            delta = sample_depth(xyz, other, depths[i])
            score += np.maximum(0, 1-abs(delta)/band)
    result = np.zeros(depth.shape, np.uint8)
    result[y[inside], x[inside]] = np.rint(score * 255/(len(cameras)-1))
    return result


def texture(dest, xyz, faces, images, cameras, depths, band, bounds):
    """Choose a supporting camera per triangle, duplicating vertices only at UV seams."""
    h, w = depths[0].shape
    cols = math.ceil(math.sqrt(len(images)))
    rows = math.ceil(len(images)/cols)
    atlas = Image.new("RGB", (cols*w, rows*h))
    agreement = Image.new("L", atlas.size)
    centers = xyz[faces].mean(axis=1)
    a, b, c = xyz[faces].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    best = np.zeros(len(faces))
    source = np.full(len(faces), -1)
    for i, (camera, image, depth) in enumerate(zip(cameras, images, depths)):
        origin = ((i % cols)*w, (i // cols)*h)
        atlas.paste(Image.fromarray(image), origin)
        support = confidence(i, depths, cameras, band, bounds)
        agreement.paste(Image.fromarray(support), origin)
        uv, _ = camera.project(xyz)
        visible = ((uv >= 0) & (uv <= [w-1, h-1])).all(1)
        delta = abs(sample_depth(centers, camera, depth))
        direction = camera.center-centers
        facing = (direction*normals).sum(1)/np.linalg.norm(direction, axis=1)
        score = facing * np.maximum(0, 1 - delta/band)
        use = visible[faces].all(1) & (score > best)
        source[use], best[use] = i, score[use]
    if not (source >= 0).any():
        raise ValueError("No supported front-facing triangles")
    atlas.save(dest / "texture.png")
    agreement.save(dest / "confidence.png")
    keep = source >= 0
    indices = faces[keep] + len(xyz)*source[keep, None]
    keys, compact = np.unique(indices, return_inverse=True)
    verts = xyz[keys % len(xyz)]
    uv = np.empty((len(verts), 2))
    for i, camera in enumerate(cameras):
        used = keys // len(xyz) == i
        pixel, _ = camera.project(verts[used])
        uv[used] = (pixel + .5 + [(i % cols)*w, (i // cols)*h]) / atlas.size
    uv[:, 1] = 1 - uv[:, 1]
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=atlas, metallicFactor=0., roughnessFactor=1.)
    visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return trimesh.Trimesh(verts, compact.reshape(-1, 3), visual=visual, process=False)


def render(mesh, camera, size):
    """Project the exported geometry with z-buffering and perspective-correct UVs."""
    w, h = size
    points, z = camera.project(mesh.vertices)
    if (z <= 0).any():
        raise ValueError("Keep the entire subject in front of the holdout camera")
    faces = mesh.faces
    p = points[faces]
    start = np.ceil(p.min(1)).astype(int).clip(min=0)
    stop = np.floor(p.max(1)).astype(int).clip(max=[w-1, h-1])
    counts = (stop-start+1).clip(min=0)
    area = counts.prod(1)
    # Split large sets of pixel/triangle pairs into bounded work batches.
    ends = area.cumsum()
    inv = np.zeros(w*h)
    uv = np.zeros((w*h, 2))
    for first in range(0, int(ends[-1]), 200000):
        samples = np.arange(first, min(first+200000, ends[-1]))
        ids = np.searchsorted(ends, samples, side="right")
        offsets = samples - (ends[ids]-area[ids])
        dy, dx = np.divmod(offsets, counts[ids, 0])
        xy = start[ids] + np.column_stack((dx, dy))
        a, b, c = p[ids].transpose(1, 0, 2)
        # Camera image Y points down. Front faces have negative signed area.
        def cross(u, v):
            return u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]

        det = cross(b-a, c-a)
        denominator = np.minimum(det, -1e-12)
        u = cross(xy-a, c-a)/denominator
        v = cross(b-a, xy-a)/denominator
        weights = np.column_stack((1-u-v, u, v))
        inside = (det < -1e-12) & (weights.min(1) >= -1e-8)
        tri = faces[ids[inside]]
        weights = weights[inside] / z[tri]
        depth = weights.sum(1)
        index = xy[inside] @ [1, w]
        np.maximum.at(inv, index, depth)
        front = depth == inv[index]
        weighted_uv = np.einsum("ij,ijk->ik", weights[front], mesh.visual.uv[tri[front]])
        uv[index[front]] = weighted_uv / depth[front, None]

    atlas = np.asarray(mesh.visual.material.baseColorTexture)
    uv[:, 1] = 1-uv[:, 1]
    coords = uv.reshape(h, w, 2) * atlas.shape[1::-1] - .5
    rgb = cv2.remap(atlas, coords.astype(np.float32), None, cv2.INTER_LINEAR)
    depth = np.divide(1, inv, out=np.zeros_like(inv), where=inv > 0).reshape(h, w)
    return rgb, depth
