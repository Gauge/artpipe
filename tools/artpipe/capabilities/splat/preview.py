"""CPU Gaussian projection and front-to-back compositing using NumPy."""
import math

import numpy as np
from PIL import Image, ImageColor

from . import plan


def read_scan(path):
    if path.suffix == ".splat":
        data = np.fromfile(path, dtype=[("xyz","<f4",3), ("size","<f4",3), ("rgba","u1",4), ("q","u1",4)])
        return (data["xyz"], data["size"], data["q"].astype(float)-128,
                data["rgba"][:, :3]/255, data["rgba"][:, 3]/255)
    with path.open("rb") as f:
        head = f.read(8192).split(b"end_header", 1)
        if len(head) < 2:
            raise ValueError("Missing PLY header")
        f.seek(len(head[0]))
        f.readline()
        count, fields = None, []
        for line in head[0].decode("ascii").splitlines():
            parts = line.split()
            if parts[:1] == ["element"]:
                if count is not None:
                    break
                if parts[1] != "vertex":
                    raise ValueError("Expected vertices first")
                count = int(parts[2])
            elif parts[:1] == ["property"]:
                fmt = {"float":"<f4", "float32":"<f4", "uchar":"u1", "half":"<f2"}
                if b"Adobe NeuralCG" in head[0]:
                    fmt["uint16"] = "<f2"
                if parts[1] not in fmt:
                    raise ValueError(f"Unsupported PLY property {line}")
                fields.append((parts[2], fmt[parts[1]]))
        dtype = np.dtype(fields)
        if not count or count < 0 or not dtype.itemsize or count*dtype.itemsize > path.stat().st_size-f.tell():
            raise ValueError("Invalid PLY size")
        data = np.fromfile(f, dtype=dtype, count=count)

    def vector(prefix, n):
        return np.stack([data[f"{prefix}_{k}"] for k in range(n)], axis=1).astype(float)
    xyz = np.stack([data[k] for k in "xyz"], axis=1).astype(float)
    rgb = np.clip(.5 + vector("f_dc", 3) / math.sqrt(4*math.pi), 0, 1)
    alpha = 1/(1 + np.exp(-data["opacity"].astype(float).clip(-80, 80)))
    return xyz, np.exp(vector("scale", 3)), vector("rot", 4), rgb, alpha


def rotations(q):
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Invalid rotation")
    w, x, y, z = (q / norm).T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], axis=1).reshape(-1, 3, 3)


def frame(xyz, axes, colors, alpha, size, camera, focal, background=None):
    # Perspective Jacobian applied to each rotated, scaled local basis.
    x, y, z = xyz.T
    gain = focal / z
    u, v = x*gain + size/2, y*gain + size/2
    ax = (camera[0] - (x/z)[:, None]*camera[2]) * gain[:, None]
    ay = (camera[1] - (y/z)[:, None]*camera[2]) * gain[:, None]
    a = np.einsum("ni,nij->nj", ax, axes)
    b = np.einsum("ni,nij->nj", ay, axes)
    xx, xy, yy = (a*a).sum(1)+.25, (a*b).sum(1), (b*b).sum(1)+.25
    det = xx*yy - xy*xy
    rx, ry = 3*np.sqrt(xx), 3*np.sqrt(yy)
    left, right, top, bottom = [np.clip(t, 0, size).astype(int)
                                for t in (u-rx, u+rx+1, v-ry, v+ry+1)]
    areas = (right-left)*(bottom-top)
    order = np.argsort(z)
    order = order[areas[order] > 0]
    image = np.zeros((size*size, 3))
    transmission = np.ones(size*size)
    # Chunk by pixel visits. Stable pixel sorting preserves near-to-far order.
    ends = areas[order].cumsum()
    start = 0
    while start < len(order):
        stop = max(start+1, ends.searchsorted(ends[start]-areas[order[start]]+300000))
        ids = order[start:stop]
        start = stop
        i = np.repeat(ids, areas[ids])
        offsets = np.arange(len(i)) - np.repeat(areas[ids].cumsum()-areas[ids], areas[ids])
        dy, dx = np.divmod(offsets, right[i]-left[i])
        col, row = left[i]+dx, top[i]+dy
        dx, dy = col+.5-u[i], row+.5-v[i]
        r2 = (yy[i]*dx*dx - 2*xy[i]*dx*dy + xx[i]*dy*dy) / det[i]
        pixel = row*size + col
        sort = np.argsort(pixel, kind="stable")
        p = pixel[sort]
        first = np.r_[0, np.flatnonzero(np.diff(p))+1]
        pixel = p[first]
        opacity = np.minimum(alpha[i]*np.exp(-.5*r2), .99999)[sort]
        log_t = np.log1p(-opacity)
        before = log_t.cumsum()-log_t
        before -= np.repeat(before[first], np.diff(np.r_[first, len(p)]))
        weight = opacity*np.exp(before)
        image[pixel] += transmission[pixel, None]*np.add.reduceat(colors[i[sort]]*weight[:, None], first, axis=0)
        transmission[pixel] *= np.exp(np.add.reduceat(log_t, first))
    if not np.isfinite(image).all() or transmission.min() == 1:
        raise ValueError("Invalid or empty camera view")
    if background is not None:
        image += transmission[:, None] * background
    return Image.fromarray((image.reshape(size, size, 3).clip(0, 1)*255).round().astype(np.uint8))


def render(job, source, out):
    xyz, scale, q, rgb, alpha = read_scan(source)
    if any(not np.isfinite(a).all() for a in (xyz, scale, q, rgb, alpha)) or (scale <= 0).any():
        raise ValueError("Invalid Gaussian attributes")
    keep = (alpha >= job["min_opacity"]) & (alpha > 0)
    if keep.sum() < 4:
        raise ValueError("Need four or more visible splats")
    basis = {"y": np.eye(3), "z": np.array([[1,0,0],[0,0,1],[0,-1,0]]),
             "-y": np.diag([1,-1,-1])}[job["up"]]
    world = xyz[keep] @ basis.T
    axes = basis @ rotations(q[keep]) * scale[keep, None, :]
    rgb, alpha = rgb[keep], alpha[keep]
    background = plan.background(job)
    if background == "auto":
        # Pick the more contrasting of black and grey once for the whole orbit.
        luma = np.average(rgb @ [0.2126, 0.7152, 0.0722], weights=alpha)
        background = "#a0a0a0" if luma < 80 / 255 else "#000000"
    behind = None if background == "#000000" else np.array(ImageColor.getrgb(background)) / 255
    center = np.array(job.get("target", (world.min(0)+world.max(0))/2))
    extent = np.linalg.norm(world-center, axis=1).max()
    half = math.radians(job["fov"]*.5)
    distance = job.get("distance", 1.05*extent/math.sin(half))
    angles = np.linspace(-.5, .5, job["frames"])*job["arc"] + job["yaw"]
    pitch = math.radians(job["pitch"])
    size = job["size"]
    frames = []
    for yaw in np.deg2rad(angles):
        right = np.array([math.cos(yaw), 0, -math.sin(yaw)])
        back = np.array([math.cos(pitch)*math.sin(yaw), math.sin(pitch), math.cos(pitch)*math.cos(yaw)])
        camera = np.array([right, np.cross(right, back), -back])
        local = (world-center-distance*back) @ camera.T
        visible = local[:, 2] > 0
        frames.append(frame(local[visible], axes[visible], rgb[visible], alpha[visible],
                            size, camera, size/(2*math.tan(half)), background=behind))
    frames[0].save(out, save_all=True, append_images=frames[1:]+frames[-2:0:-1],
                   duration=round(1000/job["fps"]), loop=0, lossless=True, method=2)
    return world, dict(count=len(xyz), retained=len(world), target=center.tolist(), distance=distance,
                       yaw=angles.tolist(), pitch=job["pitch"], fov=job["fov"], fps=job["fps"],
                       scan_to_glb=basis.tolist(), background=background)
