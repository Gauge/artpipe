import json

import cv2
import numpy as np
from PIL import Image

import depth_map


def rectify(pair, c):
    h, w = pair[0].shape[:2]
    if "K1" not in c:
        return pair, [np.ones((h, w), bool)] * 2, dict(
            focal_px=c["focal_px"], baseline_m=c["baseline_m"], cx=c.get("cx", (w-1)/2),
            cy=c.get("cy", (h-1)/2), cx_offset=c.get("cx_offset", 0))
    k1, k2, r, t = [np.float64(c[key]) for key in ("K1", "K2", "R", "T")]
    d1, d2 = [np.float64(c.get(key, [0]*5)) for key in ("D1", "D2")]
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-5) or np.linalg.det(r) < 0:
        raise ValueError("Invalid rotation")
    r1, r2, p1, p2, *_ = cv2.stereoRectify(k1, d1, k2, d2, (w, h), r, t.reshape(3, 1),
                                          flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    if not np.isfinite([p1, p2]).all() or p1[0, 0] <= 0 or p2[0, 3] >= 0:
        raise ValueError("Expected overlapping horizontal views")
    images, masks = [], []
    for rgb, k, dist, rot, p in zip(pair, (k1, k2), (d1, d2), (r1, r2), (p1, p2)):
        x, y = cv2.initUndistortRectifyMap(k, dist, rot, p, (w, h), cv2.CV_32FC1)
        masks.append((x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1))
        images.append(cv2.remap(rgb, x, y, cv2.INTER_LINEAR))
    return images, masks, dict(focal_px=p1[0, 0], baseline_m=-p2[0, 3]/p1[0, 0],
                               cx=p1[0, 2], cy=p1[1, 2], cx_offset=0)


def match(pair, masks, c, step):
    a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in pair)
    h, w = a.shape
    n, k = step["disparities"], step["block"]
    if w <= n + k or h < k:
        raise ValueError("Image too small for search width and block")

    def disparity(left, right, minimum):
        matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=n,
                                        blockSize=k, P1=8*k*k, P2=32*k*k)
        return matcher.compute(left, right).astype(np.float32) / 16

    forward = disparity(a, b, 0)
    reverse = disparity(b, a, 1-n)
    y, x = np.indices(a.shape)
    xr = np.rint(x-forward).astype(int)
    index = (y, xr.clip(0, w-1))
    back = reverse[index]
    error = abs(forward + back)
    denom = forward + c["cx_offset"]
    valid = (masks[0] & masks[1][index] & (xr >= 0) & (xr < w) & (forward > 0)
             & (back > -n) & (denom > 0) & (error <= step["tolerance"]))
    confidence = np.where(valid, np.rint(255/(1+error)).clip(1), 0).astype("uint8")
    depth = np.zeros_like(forward)
    depth[valid] = c["focal_px"] * c["baseline_m"] / denom[valid]
    if not np.isfinite(depth).all():
        raise ValueError("Nonfinite depth")
    return depth, confidence


RIM = 8     # pixels beside an outline where an even area takes the depth of the object, not its own
EVEN = 2    # spread of brightness (of 255) below which nothing can be matched


def outlines(depth, confidence, left, c):
    """Drop matches that hang on an outline: even ground such as sky beside it, and threads narrower than five pixels."""
    grey = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(grey, (7, 5))
    even = np.sqrt(np.maximum(cv2.blur(grey * grey, (7, 5)) - mean * mean, 0)) < EVEN
    there = depth > 0
    shift = np.where(there, c["focal_px"] * c["baseline_m"] / np.where(there, depth, 1), 0).astype(np.float32)
    small = np.ones((3, 3), np.uint8)
    step = cv2.dilate(shift, small) - cv2.erode(np.where(there, shift, 1e9).astype(np.float32), small)
    gap = cv2.morphologyEx((~there).astype(np.uint8), cv2.MORPH_OPEN, small) > 0
    edge = gap | (there & (step > 2 * JUMP))
    near = cv2.dilate(edge.astype(np.uint8), np.ones((2 * RIM + 1,) * 2, np.uint8)) > 0
    keep = there & ~(near & even)
    keep &= cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    return np.where(keep, depth, 0), np.where(keep, confidence, 0).astype("uint8")


def hanging(faces, count, share):
    """The triangles without the pieces smaller than `share` of the largest one, and how many pieces went."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a, b = faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel()
    piece = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (count, count)))[1]
    size = np.bincount(piece)
    stays = size >= share * size.max()
    return faces[stays[piece[faces[:, 0]]]], int((~stays).sum())


JUMP = 1.5  # pixels of shift between neighbours: more is an edge with air behind it, no surface


def geometry(z, c, limit):
    h, w = z.shape
    grid = np.arange(z.size).reshape(z.shape)
    a, b, d, e = (g.ravel() for g in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]))
    faces = np.vstack([np.column_stack(t) for t in ((a, d, b), (b, d, e))])
    depths = z.ravel()[faces]
    keep = depths.min(1) > 0
    if limit is not None:
        keep &= np.ptp(depths, axis=1) <= limit
    else:
        near, far = depths.min(1), depths.max(1)
        keep &= c["focal_px"] * c["baseline_m"] * (far - near) <= JUMP * near * far
    if not keep.any():
        raise ValueError("No connected stereo matches")
    used, indices = np.unique(faces[keep], return_inverse=True)
    y, x = np.divmod(used, w)
    depth = z.ravel()[used]
    scale = depth / c["focal_px"]
    xyz = np.column_stack(((x-c["cx"])*scale, (c["cy"]-y)*scale, -depth))
    uv = np.column_stack(((x+.5)/w, 1-(y+.5)/h))
    return xyz, indices.reshape(-1, 3), uv


def surface(z, c, texture, limit, share=0):
    import trimesh

    xyz, faces, uv = geometry(z, c, limit)
    faces, gone = hanging(faces, len(xyz), share)
    used, faces = np.unique(faces, return_inverse=True)
    xyz, uv, faces = xyz[used], uv[used], faces.reshape(-1, 3)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=texture, metallicFactor=0., roughnessFactor=1.)
    visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    mesh = trimesh.Trimesh(xyz, faces, visual=visual, process=False)
    mesh.metadata["dropped"] = gone
    return mesh


def run(step, dest, resolve, render):
    pair = [np.asarray(depth_map.eight_bit(Image.open(resolve(step[key]))).convert("RGB")) for key in ("left", "right")]
    if pair[0].shape != pair[1].shape:
        raise ValueError("Expected same-size images")
    pair, masks, c = rectify(pair, step["calibration"])
    texture = Image.fromarray(pair[0])
    texture.save(dest / "left.png")
    Image.fromarray(pair[1]).save(dest / "right.png")
    depth, confidence = match(pair, masks, c, step)
    if step.get("min_piece", .01):
        depth, confidence = outlines(depth, confidence, pair[0], c)
    Image.fromarray(depth).save(dest / "depth.tif")
    Image.fromarray(confidence).save(dest / "confidence.png")
    mesh = surface(depth, c, texture, step.get("max_step_m"), step.get("min_piece", .01))
    dropped = mesh.metadata.pop("dropped")
    path = dest / "relief.glb"
    mesh.export(path)
    report = dict(rectified=c, valid_fraction=float((depth > 0).mean()), units="m",
                  median_depth=float(np.median(depth[depth > 0])), triangles=len(mesh.faces), dropped_pieces=dropped)
    (dest / "stereo.json").write_text(json.dumps(report, allow_nan=False))
    return path
