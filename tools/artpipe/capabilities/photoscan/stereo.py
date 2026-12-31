"""Metric camera registration, plane sweep stereo and multi-view surface fusion."""
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np
from skimage.measure import marching_cubes


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    error: np.ndarray

    @property
    def center(self):
        return -self.R.T @ self.t

    def project(self, xyz):
        q = xyz @ (self.K @ self.R).T + self.K @ self.t
        return q[..., :2] / q[..., 2:], q[..., 2]

    def record(self):
        return dict(R=self.R.tolist(), t=self.t.tolist(), center_m=self.center.tolist(),
                    anchor_errors_px=self.error.tolist())


def register(K, anchors, row, size):
    pairs = [(a, p) for a, p in zip(anchors, row) if p is not None]
    xyz, uv = (np.array(v, np.float64) for v in zip(*pairs))
    if (uv < 0).any() or (uv > np.subtract(size, 1)).any():
        raise ValueError("Anchor pixel outside image")
    for pts in (xyz, uv):
        if len(np.unique(pts, axis=0)) < 4 or np.linalg.matrix_rank(pts-pts[0]) < 2:
            raise ValueError("Use at least four distinct, noncollinear anchor observations")
    try:
        ok, rotation, t = cv2.solvePnP(xyz, uv, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("Camera registration failed")
        rotation, t = cv2.solvePnPRefineLM(xyz, uv, K, None, rotation, t)
    except cv2.error as exc:
        raise ValueError("Camera registration failed, check anchor geometry") from exc
    R = cv2.Rodrigues(rotation)[0]
    q = (xyz @ R.T + t.ravel()) @ K.T
    if not np.isfinite(q).all() or np.any(q[:, 2] <= 0):
        raise ValueError("Camera registration places anchors behind the camera")
    error = np.linalg.norm(q[:, :2] / q[:, 2:] - uv, axis=1)
    return Camera(K, R, t.ravel(), error)


def depth_map(index, images, cameras, corners, planes):
    """Find depth by patch agreement with nearby cameras, in inverse-depth order."""
    camera = cameras[index]
    near_far = (corners - camera.center) @ camera.R[2]
    if near_far.min() <= 0:
        raise ValueError("Keep bounds in front of every camera")
    center = corners.mean(0)

    # Prefer nearby cameras on the same side of the box to reduce occlusion.
    def neighbor_order(i):
        return np.linalg.norm(cameras[i].center-camera.center)

    neighbors = []
    for i in sorted(range(len(cameras)), key=neighbor_order):
        other = cameras[i]
        if i == index or (other.center-center) @ (camera.center-center) <= 0:
            continue
        # H maps a reference pixel to the other image at a given axial depth.
        A = other.K @ other.R @ camera.R.T @ np.linalg.inv(camera.K)
        b = other.K @ other.R @ (camera.center - other.center)
        neighbors.append((A, b, images[i]))
        if len(neighbors) == 3:
            break
    if not neighbors:
        raise ValueError("Need overlapping nearby camera directions")

    image = images[index]
    h, w = image.shape
    inv = np.linspace(1/near_far.max(), 1/near_far.min(), planes)
    best = np.full_like(image, np.inf)
    depth = np.zeros_like(image)
    # Keep just three cost slices for a quadratic sub-plane refinement.
    prev2 = prev = None
    for k, d in enumerate(inv):
        costs = []
        for A, b, source in neighbors:
            H = A.copy()
            H[:, 2] += b*d
            sample = cv2.warpPerspective(source, H, (w, h), borderValue=-255,
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            costs.append(cv2.blur(cv2.absdiff(image, sample), (9, 9)))
        cost = np.minimum.reduce(costs)
        if len(costs) == 3:
            # Favor agreement from a second view, bounding its influence
            # where it sees an occlusion or the image edge.
            median = sum(costs) - np.maximum.reduce(costs) - cost
            cost = cost + .5*np.minimum(median-cost, 20)
        if k >= 2:
            keep = (prev < best) & (prev <= cost) & (prev < prev2)
            a, b = prev2[keep]-prev[keep], cost[keep]-prev[keep]
            offset = .5 * (a-b) / (a+b)
            best[keep] = prev[keep]
            depth[keep] = 1 / (inv[k-1] + offset*(inv[1]-inv[0]))
        prev2, prev = prev, cost

    # Reject featureless patches and bad matches. Depth extrema that did
    # not admit a local minimum stay unknown.
    variance = cv2.blur(image*image, (5, 5)) - cv2.blur(image, (5, 5))**2
    depth[(variance < 1) | (best > 40)] = 0
    return cv2.medianBlur(depth, 5)


def sample_depth(xyz, camera, depth):
    uv, z = camera.project(xyz)
    h, w = depth.shape
    x, y = np.rint(uv).astype(int).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    measured = depth[y.clip(0, h-1), x.clip(0, w-1)]
    return np.where(inside & (measured > 0), measured-z, np.inf)


def fuse(images, cameras, step):
    """Fuse a narrow band of signed depth differences, excluding unsupported faces."""
    bounds = np.array(step["bounds"], float)
    corners = np.array(list(product(*bounds.T)))
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) for im in images]
    depths = [depth_map(i, gray, cameras, corners, step["planes"]) for i in range(len(images))]
    extent = bounds[1]-bounds[0]
    cell = extent.max()/step["resolution"]
    shape = np.maximum(2, np.ceil(extent/cell).astype(int)) + 1
    spacing = extent/(shape-1)
    band = 2.5*cell
    field = np.ones(shape, np.float32)
    support = np.zeros(shape, bool)
    # Sample in slabs to bound temporary projection memory.
    for start in range(0, shape[0], 8):
        slab = field[start:start+8]
        grid = np.indices(slab.shape).reshape(3, -1).T
        xyz = bounds[0] + (grid + [start, 0, 0])*spacing
        total = np.zeros(len(xyz))
        count = np.zeros(len(xyz), int)
        for camera, depth in zip(cameras, depths):
            delta = sample_depth(xyz, camera, depth)
            valid = abs(delta) <= band
            total[valid] += delta[valid]
            count += valid
        known = count >= 2
        slab.ravel()[known] = total[known]/count[known]
        support[start:start+8] = known.reshape(slab.shape)
    if not (field < 0).any() or not (field[support] > 0).any():
        raise ValueError("No shared surface, check texture, bounds, calibration and overlap")
    verts, faces = marching_cubes(field, level=0, allow_degenerate=False)[:2]
    # Both ends of an interpolated edge must be supported. Otherwise the
    # unknown region would close the back with an invented surface.
    valid = support[tuple(np.floor(verts).astype(int).T)] & support[tuple(np.ceil(verts).astype(int).T)]
    faces = faces[valid[faces].all(1)]
    if not len(faces):
        raise ValueError("No connected surface shared by two views")
    return bounds[0]+verts*spacing, faces, depths, band
