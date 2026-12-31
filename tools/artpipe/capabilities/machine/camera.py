"""Fit one perspective camera to the generated solid without stretching its axes."""

from itertools import permutations, product

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .sheet import _fragments


def basis(turn, tilt, roll=0.):
    """Rows are image right, image down and away. Angles in radians, positive tilt looks down."""
    s, c = np.sin(turn), np.cos(turn)
    eye = np.array([s*np.cos(tilt), -c*np.cos(tilt), np.sin(tilt)])
    right = np.array([c, s, 0.])
    down = -np.cross(eye, right)
    a, b = np.cos(roll), np.sin(roll)
    return np.array([a*right+b*down, a*down-b*right, -eye])


def project(xyz, camera):
    """Machine coordinates in mm to u,v in pixels and positive camera depth in mm."""
    points = np.asarray(xyz) @ np.array(camera["basis"]).T + camera["translation_mm"]
    return np.concatenate([camera["centre_px"] + points[..., :2]*camera["focal_px"]/points[..., 2:],
                           points[..., 2:]], axis=-1)


def unproject(uvz, camera):
    uvz = np.asarray(uvz)
    xy = (uvz[..., :2]-camera["centre_px"])*uvz[..., 2:]/camera["focal_px"]
    points = np.concatenate([xy, uvz[..., 2:]], axis=-1)
    return (points-camera["translation_mm"]) @ np.array(camera["basis"])


def _view(params, shape, height, size):
    turn, tilt, roll, scale, inv, dx, dy = params
    dist = size/inv
    return dict(basis=basis(turn, tilt, roll).tolist(), translation_mm=[size*dx/scale, size*dy/scale, dist],
                focal_px=height*scale/inv, centre_px=[(shape[1]-1)/2, (shape[0]-1)/2],
                size_px=[shape[1], shape[0]], turn_deg=float(np.degrees(turn)),
                tilt_deg=float(np.degrees(tilt)), roll_deg=float(np.degrees(roll)))


def buffers(vertices, faces, view, factor=1.):
    """Nearest and furthest intersections. Inverse z is linear over a projected triangle."""
    uvz = project(vertices, view)
    if np.any(uvz[:, 2] <= 0):
        raise ValueError("solid crosses the camera plane, increase the camera distance")
    uvz[:, :2] *= factor
    uvz[:, 2] = 1/uvz[:, 2]
    w, h = np.rint(np.array(view["size_px"])*factor).astype(int)
    n = max(w, h)
    close = np.full(n*n, -np.inf)
    far = np.full(n*n, np.inf)
    face = np.full(n*n, -1, np.int32)
    triangles = uvz[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    active = np.flatnonzero(abs(np.cross(b-a, c-a)[:, 2]) > 1e-9)
    for ix, d, f in _fragments(triangles[active], n):
        np.maximum.at(close, ix, d)
        np.minimum.at(far, ix, d)
        hit = d == close[ix]
        face[ix[hit]] = active[f[hit]]
    valid = face >= 0
    close[valid], far[valid] = 1/close[valid], 1/far[valid]
    close[~valid], far[~valid] = np.inf, -np.inf
    return tuple(item.reshape(n, n)[:h, :w].copy() for item in (close, far, face))


def _rim(mask):
    edge = mask & ~cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)
    return np.argwhere(edge)[:, ::-1]


def _iou(a, b):
    return float(np.sum(a & b)/max(1, np.sum(a | b)))


def thin(area, height):
    """Effective width of a long stroke, insensitive to bulbs at the ends."""
    paths = cv2.findContours(area.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    perimeter = sum(cv2.arcLength(q, True) for q in paths)
    return 2*area.sum() < .03*height*max(1., perimeter)


def large_region(mask, parts, folder):
    """Fit the supporting masses. Exempt only the local neighbourhood of omitted detail."""
    from pathlib import Path
    from PIL import Image

    height = np.ptp(np.nonzero(mask)[0])+1
    major = np.zeros_like(mask)
    minor = np.zeros_like(mask)
    names = []
    for p in parts:
        with Image.open(Path(folder)/p["mask"]) as im:
            area = np.asarray(im.convert("L")) >= 128
        if (p["kind"] in ("chain", "rod", "spring", "bolt/nut", "screw thread", "lever/handle")
                or thin(area, height) or area.sum() < .01*mask.sum()):
            minor |= area
        else:
            major |= area
            names.append(p["id"])
    if not major.any() or not minor.any():
        return np.ones_like(mask), names
    big = cv2.distanceTransform((~major).astype("uint8"), cv2.DIST_L2, 5)
    small = cv2.distanceTransform((~minor).astype("uint8"), cv2.DIST_L2, 5)
    # A nearby wrong edge of the base must still count, even beside a thin rod.
    return (big <= small) | (small > .03*height), names


def _rotations():
    # GLB with its conventional up and a front looking along negative Z wins exact ties.
    front = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    yield front
    for axes in permutations(range(3)):
        for signs in product([-1, 1], repeat=3):
            rot = np.eye(3)[list(axes)]*np.asarray(signs)[:, None]
            if np.linalg.det(rot) > 0 and not np.array_equal(rot, front):
                yield rot


def _starting_views(vertices, faces, mask, height, offset, region):
    """Screen orientations with a small raster. Keep perspective and weak-perspective starts."""
    small = min(1., 300/max(mask.shape))
    target = cv2.resize(mask.astype("uint8"), None, fx=small, fy=small, interpolation=cv2.INTER_NEAREST)
    region = cv2.resize(region.astype("uint8"), None, fx=small, fy=small, interpolation=cv2.INTER_NEAREST)
    candidates = []
    aspect = np.ptp(np.nonzero(mask)[1])/height
    for rotation in _rotations():
        cloud = vertices @ rotation.T
        cloud /= np.ptp(cloud[:, 2])
        if not .58*aspect <= np.ptp(cloud[:, 0]) <= 1.65*aspect:
            continue
        for tilt, inv in [(0., .025), (.16, .19), (-.14, .18), (.30, .38)]:
            params = np.array([0., tilt, 0., 1., inv, 0., 0.])
            q = project(cloud, _view(params, mask.shape, height, 1.))[:, :2]
            scale = height/np.ptp(q[:, 1])
            params[3] = scale
            params[5:] = offset - scale*((q.min(0)+q.max(0))/2 - (np.array(mask.shape[::-1])-1)/2)/height
            uv = project(cloud, _view(params, mask.shape, height, 1.))[:, :2]
            trial = np.zeros_like(target)
            for triangle in np.rint(uv*small).astype("int32")[faces]:
                cv2.fillConvexPoly(trial, triangle, 1)
            candidates.append((_iou(trial & region, target & region), rotation, params))
    if not candidates:
        raise ValueError("no rigid view fits the foreground aspect, inspect the solid and source")
    return sorted(candidates, key=lambda row: -row[0])


def _optimise(cloud, faces, target, height, guess, factor, steps, region):
    shape = target.shape
    if factor < 1.:
        target = cv2.resize(target.astype("uint8"), None, fx=factor, fy=factor,
                            interpolation=cv2.INTER_NEAREST).astype(bool)
        region = cv2.resize(region.astype("uint8"), None, fx=factor, fy=factor,
                            interpolation=cv2.INTER_NEAREST).astype(bool)
    expected = _rim(target)
    expected = expected[region[expected[:, 1], expected[:, 0]]]
    if not len(expected):
        return -1., guess
    tree = cKDTree(expected)
    best = (-1, guess)
    params = guess.copy()
    low = [-.6, -.57, -.32, .43, .001, -.6, -.6]
    high = [.6, .7, .32, 1.65, .68, .6, .6]
    params = np.clip(params, low, high)
    for _ in range(steps):
        view = _view(params, shape, height, 1.)
        front, _, ids = buffers(cloud, faces, view, factor)
        observed = ids >= 0
        overlap = _iou(observed & region, target & region)
        if overlap > best[0]:
            best = overlap, params.copy()
        points = _rim(observed)
        points = points[region[points[:, 1], points[:, 0]]]
        if not len(points):
            break
        surface = unproject(np.column_stack((points/factor, front[points[:, 1], points[:, 0]])), view)
        _, from_observed = tree.query(points)
        _, from_target = cKDTree(points).query(expected)
        # Symmetric closest contours. Keep thin structures and inner openings in the objective.
        a = np.vstack([surface, surface[from_target]])
        b = np.vstack([expected[from_observed], expected])/factor

        def error(value):
            return (project(a, _view(value, shape, height, 1.))[:, :2]-b).ravel()

        update = least_squares(error, params, bounds=(low, high), loss="soft_l1",
                               f_scale=max(1.5, .012*height), max_nfev=8).x
        if np.max(abs(params-update)) < .0001:
            break
        params = np.clip(params+1.65*(update-params), low, high)
    return best


def fit(mesh, mask, size_mm, region=None):
    import trimesh
    obj = trimesh.load(mesh, force="mesh", process=False)
    if not len(obj.faces) or len(obj.faces) > 150000 or not mask.any():
        raise ValueError("need a solid below 150000 triangles and a foreground, inspect the mesh and cutout")
    middle = obj.bounds.mean(0)
    vertices = obj.vertices-middle
    pts = np.argwhere(mask)[:, ::-1]
    height = float(np.ptp(pts[:, 1])+1)
    offset = ((pts.min(0)+pts.max(0))/2 - (np.array(mask.shape[::-1])-1)/2)/height
    if region is None:
        region = np.ones_like(mask)
    starts = _starting_views(vertices, obj.faces, mask, height, offset, region)
    best, tried = None, set()
    for _, rotation, params in starts:
        key = (tuple(rotation.ravel()), np.sign(params[1]))
        if key in tried:
            continue
        tried.add(key)
        world = vertices @ rotation.T
        scale = 1/np.ptp(world[:, 2])
        rank, guess = _optimise(world*scale, obj.faces, mask, height, params, min(1., 350/max(mask.shape)), 7, region)
        if best is None or rank > best[0]:
            best = rank, rotation, scale, guess
        if len(tried) >= 3:
            break
    _, rotation, scale, guess = best
    world = vertices @ rotation.T*scale
    _, params = _optimise(world, obj.faces, mask, height, guess, min(1., 720/max(mask.shape)), 10, region)
    view = _view(params, mask.shape, height, size_mm)
    transform = np.eye(4)
    transform[:3, :3] = rotation*scale*size_mm
    transform[:3, 3] = -transform[:3, :3] @ middle
    front, rear, ids = buffers(world*size_mm, obj.faces, view)
    overlap = _iou(ids >= 0, mask)
    large = _iou((ids >= 0) & region, mask & region)
    view.update(proxy_to_mm=transform.tolist(), origin_px=((pts.min(0)+pts.max(0))/2).tolist(),
                mm_per_px=size_mm/height, overlap=round(overlap, 6), large_overlap=round(large, 6),
                accepted=False)
    return view, front, rear, ids, np.asarray(obj.face_normals) @ rotation.T
