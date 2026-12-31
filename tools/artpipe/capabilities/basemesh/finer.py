"""The same skin with four triangles for each one, rounded, for a smooth outline. Meant for the last step before delivery."""
import numpy as np

from capabilities.charbase import raster


def finer(points, faces, uv, uv_faces, flat=None):
    """points (n, 3), faces (f, 3 or 4) into them, uv (m, 2), uv_faces (f, 3 or 4) into uv.

    Returns points, triangles, uv, triangles into uv, and ends (k, 2): new point n + i lies on the edge between the two
    old points ends[i], a little outside its middle. Old points keep their numbers and places. Weights, shape keys and
    the normal of a new point are the mean of its two ends. Normals taken from the finer triangles would show ripples.
    flat marks old points whose edges stay straight, such as lids and lips."""
    if faces.shape[1] == 4:
        faces, uv_faces = raster.triangles(faces), raster.triangles(uv_faces)
    normals = raster.normals(points, faces)

    def halves(corners, start):
        edge = np.sort(corners[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
        ends, back = np.unique(edge, axis=0, return_inverse=True)
        a, b, c = corners.T
        ab, bc, ca = (start + back.reshape(-1, 3)).T
        return ends, np.stack([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], 1).reshape(-1, 3)
    ends, tris = halves(faces, len(points))
    uv_ends, uv_tris = halves(uv_faces, len(uv))
    one, two = points[ends[:, 0]], points[ends[:, 1]]
    middle, n, m = (one + two) / 2, normals[ends[:, 0]], normals[ends[:, 1]]
    # Half of the way to the planes of both ends: on a ball that is the ball itself.
    out = -(((middle - one) * n).sum(1)[:, None] * n + ((middle - two) * m).sum(1)[:, None] * m) / 4
    out *= np.clip(((n * m).sum(1) - .5) / .3, 0, 1)[:, None]  # a crease stays one
    if flat is not None:
        out[flat[ends].any(1)] = 0
    return np.concatenate([points, middle + out]), tris, np.concatenate([uv, uv[uv_ends].mean(1)]), uv_tris, ends
