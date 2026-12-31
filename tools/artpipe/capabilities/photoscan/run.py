"""Measure a static scene from overlapping views with independent holdout checks."""
from itertools import combinations
import json

import numpy as np
from PIL import Image
import trimesh

import depth_map
from .stereo import fuse, register
from .surface import render, texture


def read(path):
    with Image.open(path) as source:
        rgba = np.array(depth_map.eight_bit(source).convert("RGBA"))
    if (rgba[:, :, 3] != 255).any():
        raise ValueError("Supply opaque photographs")
    return rgba[:, :, :3].copy()


def verify(step, dest, path, camera, target):
    h, w = target.shape[:2]
    # Check the actual GLB, including its embedded image and UV transforms.
    mesh = trimesh.load(path, force="mesh", process=False)
    rgb, depth = render(mesh, camera, (w, h))
    valid = depth > 0
    if not valid.any():
        raise ValueError("No visible mesh in holdout camera")
    residual = abs(rgb.astype(int) - target).astype(np.uint8)
    for name, raster in (("prediction", rgb), ("residual", residual)):
        raster[~valid] = 0
        Image.fromarray(np.dstack((raster, valid.astype(np.uint8)*255))).save(dest / (name+".png"))
    results = []
    for x1, y1, x2, y2, length in step["distances"]:
        pixels = [[x1, y1, 1], [x2, y2, 1]]
        z = depth[[y1, y2], [x1, x2]]
        result = dict(pixels=[x1, y1, x2, y2], expected_m=length, measured_m=None, error_m=None)
        if (z > 0).all():
            points = (pixels @ np.linalg.inv(camera.K).T) * z[:, None]
            distance = float(np.linalg.norm(points[1]-points[0]))
            result.update(measured_m=distance, error_m=abs(distance-length))
        results.append(result)
    measured = all(r["measured_m"] is not None for r in results)
    return dict(coverage=float(valid.mean()), mae=float(residual[valid].mean()/255),
                triangles=len(mesh.faces), mesh_bounds_m=mesh.bounds.tolist(), distances=results,
                distances_measured=measured,
                distance_error_m=max(r["error_m"] for r in results) if measured else None)


def run(step, dest, resolve, render):
    images = [read(resolve(p)) for p in step["views"]]
    holdout = read(resolve(step["holdout"]))
    if any(a.shape != holdout.shape for a in images):
        raise ValueError("Expected same-size views")
    if any(np.array_equal(a, b) for a, b in combinations([*images, holdout], 2)):
        raise ValueError("Use distinct photographs, including an independent holdout")
    h, w = holdout.shape[:2]
    if any(max(x, u) >= w or max(y, v) >= h for x, y, u, v, _ in step["distances"]):
        raise ValueError("Distance endpoint outside holdout")
    fx, fy, cx, cy = step["intrinsics"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], np.float64)
    cameras = [register(K, step["anchors"], row, (w, h)) for row in step["pixels"]]
    scale = np.ptp(step["bounds"], axis=0).max()
    if any(np.linalg.norm(a.center-b.center) < scale*1e-6 for a, b in combinations(cameras, 2)):
        raise ValueError("Camera centres coincide, supply distinct viewpoints")
    check = cameras.pop()
    xyz, faces, depths, band = fuse(images, cameras, step)
    mesh = texture(dest, xyz, faces, images, cameras, depths, band, step["bounds"])
    path = dest / "scan.glb"
    mesh.export(path)
    report = verify(step, dest, path, check, holdout)
    report.update(units="m", up="+Y", projection="OpenCV world to camera: R @ xyz + t",
                  K=K.tolist(), size=[w, h], views=[v.record() for v in cameras],
                  holdout=check.record(), reprojection_px=float(max(c.error.max() for c in cameras+[check])),
                  support_band_m=band, bounds_m=step["bounds"])
    (dest / "scan.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return path


def measure(step, path):
    return json.loads(path.with_suffix(".json").read_text())
