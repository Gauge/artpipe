"""Manhattan vanishing lines and metric point correspondences to a diorama scene."""
from itertools import combinations, product
import json
import math

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

import capacity
import depth_map
import diorama
import spatial


def vanishing(segments, center, scale):
    pts = (segments.reshape(-1, 2, 2) - center) / scale
    lines = np.cross(np.c_[pts[:, 0], np.ones(len(pts))], np.c_[pts[:, 1], np.ones(len(pts))])
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    if np.linalg.matrix_rank(lines) < 2:
        raise ValueError("Coincident lines cannot define a vanishing point")
    return np.linalg.svd(lines)[2][-1]


def initial_pose(points, rays, axes):
    # Determine the signs of the supplied Manhattan axes by reprojection
    # with all anchors in front of the camera. Orthogonalize by polar decomposition.
    best = None
    uv = rays[:, :2]
    lhs = np.tile(np.eye(3)[:2], (len(uv), 1))
    lhs[:, 2] = -uv.ravel()
    if np.linalg.matrix_rank(lhs) < 3:
        raise ValueError("Scale anchors must project to distinct locations")
    for signs in product((-1, 1), repeat=len(axes)):
        basis = np.zeros((3, 3))
        for (i, direction), sign in zip(axes.items(), signs):
            basis[:, i] = sign * direction
        if np.linalg.matrix_rank(basis) < len(axes):
            raise ValueError("Degenerate vanishing axes")
        u, _, vt = np.linalg.svd(basis)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            if len(axes) == 3:
                continue
            rotation[:, (set(range(3)) - axes.keys()).pop()] *= -1
        xyz = points @ rotation.T
        rhs = uv * xyz[:, 2:] - xyz[:, :2]
        t = np.linalg.lstsq(lhs, rhs.ravel(), rcond=None)[0]
        xyz += t
        if xyz[:, 2].min() <= 0:
            continue
        cost = np.linalg.norm(xyz[:, :2] / xyz[:, 2:] - uv)
        if best is None or cost < best[0]:
            best = (cost, rotation, t)
    if best is None:
        raise ValueError("Check anchor scale and vanishing axes, no forward pose fits")
    return best[1:]


def fit(step, size):
    center = np.array(size) / 2
    scale = max(size)
    groups = {"xyz".index(k): np.array(lines, float) for k, lines in step["lines"].items()}
    vp = {i: vanishing(s, center, scale) for i, s in groups.items()}
    focal = step.get("focal_px")
    if focal is None:
        # For orthogonal directions v,w centered on the principal point,
        # v.xy dot w.xy + f^2 v.z w.z = 0 in homogeneous image coordinates.
        pairs = list(combinations(vp.values(), 2))
        a = np.array([v[2]*w[2] for v, w in pairs])
        b = np.array([-v[:2] @ w[:2] for v, w in pairs])
        if np.linalg.norm(a) < 1e-8 or a @ b <= 0:
            raise ValueError("Supply focal_px or two finite orthogonal vanishing points")
        focal = scale * math.sqrt((a @ b) / (a @ a))
    axes = {}
    for i, point in vp.items():
        direction = point * [scale, scale, focal]
        axes[i] = direction / np.linalg.norm(direction)
    samples = np.array(step["anchors"], float)
    points, pixels = samples[:, :3].copy(), samples[:, 3:]
    if np.linalg.matrix_rank(points - points[0]) < 2:
        raise ValueError("Scale anchors cannot be collinear")
    rays = np.c_[(pixels - center) / focal, np.ones(len(points))]
    R, t = initial_pose(points, rays, axes)
    initial = np.r_[cv2.Rodrigues(R)[0].ravel(), t]
    if "focal_px" not in step:
        initial = np.r_[initial, math.log(focal)]

    def camera(p):
        f = focal if len(p) == 6 else np.exp(p[6])
        return np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1.]])

    def residual(p):
        K = camera(p)
        xy = cv2.projectPoints(points, p[:3], p[3:6], K, None)[0].reshape(-1, 2)
        result = [(xy - pixels).ravel()]
        for i, lines in groups.items():
            # Signed distance of the first endpoint from the line through
            # its midpoint and the predicted vanishing point, including infinity.
            v = K @ cv2.Rodrigues(p[:3])[0][:, i]
            mid = (lines[:, :2] + lines[:, 2:]) * .5
            d = v[:2] - mid * v[2]
            diff = lines[:, :2] - mid
            result.append((d[:, 0]*diff[:, 1] - d[:, 1]*diff[:, 0]) /
                          np.maximum(np.linalg.norm(d, axis=1), 1e-12))
        return np.concatenate(result)

    solution = least_squares(residual, initial)
    p = solution.x
    R, t = cv2.Rodrigues(p[:3])[0], p[3:6]
    if (not solution.success or np.linalg.matrix_rank(solution.jac) < len(p)
            or (points @ R.T + t)[:, 2].min() <= 0):
        raise ValueError("Ill-conditioned pose, inspect the supplied correspondences")
    errors = solution.fun
    return camera(p), R, t, dict(
        anchor_px=np.linalg.norm(errors[:pixels.size].reshape(-1, 2), axis=1).tolist(),
        line_px=abs(errors[pixels.size:]).tolist())


def project(image, K, proxy, density, path):
    origin, a, b = proxy
    if abs(np.linalg.det(np.column_stack((a, b, origin)))) < 1e-10:
        raise ValueError("Each proxy needs a nonzero projected area")
    w, h = [max(1, math.ceil(np.linalg.norm(edge)*density)) for edge in (a, b)]
    if max(w, h) > 16384 or w*h > 16384**2:
        raise ValueError("Reduce proxy texture density")
    # Inverse-map each plane once. Ordinary interpolated UVs are now correct
    # even on oblique walls. Convert edge coordinates to OpenCV pixel centers.
    basis = np.column_stack((a/w, b/h, origin + .5*(a/w + b/h)))
    H = np.array([[1, 0, -.5], [0, 1, -.5], [0, 0, 1]]) @ K @ basis
    rgba = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    y, x = np.ogrid[:h, :w]
    rgba[H[2, 0]*x + H[2, 1]*y + H[2, 2] <= 0] = 0
    if not rgba[..., 3].any():
        raise ValueError("Proxy outside the painting")
    Image.fromarray(rgba).save(path)
    xyz = np.array([origin, origin+a, origin+a+b, origin+b]) * [1, -1, -1]
    geometry = (xyz, [[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]])
    return spatial.Surface(path.stem, path, geometry)


def run(step, dest, resolve, render):
    image = depth_map.eight_bit(Image.open(resolve(step["input"]))).convert("RGBA")
    K, R, t, errors = fit(step, image.size)
    focal = K[0, 0]
    yfov = 2 * math.atan(image.height / (2*focal))
    d = np.median((np.array(step["anchors"])[:, :3] @ R.T + t)[:, 2])
    density = step.get("density", focal/d)
    folder = dest / "layers"
    folder.mkdir()
    parts = []
    for i, plane in enumerate(step["proxies"]):
        proxy = np.asarray(plane) @ R.T
        proxy[0] += t
        parts.append(project(np.asarray(image), K, proxy, density, folder / f"{i:02d}.png"))
    depth = max(-p.geometry[0][:, 2].min() for p in parts)
    preview = dict(frames=5, fps=8, threads=capacity.threads(12), crop=.94, travel_x=.06*d*image.width/focal)
    scene = dict(mode="projection", source_pixels=image.size, camera_translation=[0, 0, 0],
                 camera=dict(yfov=yfov, aspectRatio=image.width/image.height, znear=d*.0001, zfar=depth*2),
                 layers=[dict(name=p.name, file="layers/"+p.image.name, proxy=proxy)
                         for p, proxy in zip(parts, step["proxies"])], preview=preview,
                 calibration=dict(K=K.tolist(), R=R.tolist(), t=t.tolist(), density=density,
                                  world_to_gltf=(np.diag([1, -1, -1]) @ np.column_stack((R, t))).tolist(),
                                  error_px=max(errors["line_px"]+errors["anchor_px"]), **errors))
    path = spatial.write_scene(dest, parts, scene)
    diorama._preview(dest, preview)
    return path


def measure(step, path):
    return json.loads(path.with_suffix(".json").read_text())["calibration"]
