"""Preserve the scan and package a solid proxy in the preview coordinate system."""
import itertools
import shutil

import numpy as np
from spatial import GLBuffer, plain_surface, write_json
from . import preview
from .plan import accept_file


def collider(points, mode, path):
    basis = np.eye(3)
    if mode == "oriented":
        _, basis = np.linalg.eigh(np.cov(points.T))
        if np.linalg.det(basis) < 0:
            basis[:, 0] *= -1
    local = points @ basis
    if (np.ptp(local, axis=0) <= 0).any():
        raise ValueError("Need nonzero collision extents")
    corners = list(itertools.product(*zip(local.min(0), local.max(0))))
    vertices = (np.array(corners) @ basis.T).astype("<f4")
    quads = [(0,1,3,2), (4,6,7,5), (0,4,5,1), (2,3,7,6), (0,2,6,4), (1,5,7,3)]
    triangles = np.array([[a,b,c,a,c,d] for a,b,c,d in quads], dtype="<u2")
    buffer = GLBuffer()
    positions = buffer.append(vertices.tobytes(), 34962)
    faces = buffer.append(triangles.tobytes(), 34963)
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Collision"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": positions, "componentType": 5126, "type": "VEC3", "count": 8,
             "min": vertices.min(0).tolist(), "max": vertices.max(0).tolist()},
            {"bufferView": faces, "componentType": 5123, "type": "SCALAR", "count": 36}]}
    plain_surface(doc)
    buffer.write(path, doc)


def run(step, dest, resolve, render):
    source = resolve(step["input"])
    accept_file("input", source)
    (dest / "scan").mkdir()
    scan = "scan/source" + source.suffix.lower()
    shutil.copyfile(source, dest / scan)
    points, stats = preview.render(step, dest / scan, dest / "preview.webp")
    collider(points, step["proxy"], dest / "collision.glb")
    out = dest / "backdrop.json"
    write_json(out, dict(stats, scan=scan, collision="collision.glb", proxy=step["proxy"],
                         preview="preview.webp"))
    return out
