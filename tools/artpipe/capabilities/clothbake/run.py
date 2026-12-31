"""Position-based cloth with edge constraints and kinematic sphere contacts."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from asset25d import VERSION
from capabilities.clothbake.plan import newton_python
from capabilities.retexture import raster


def mesh(step, resolve):
    if "mesh" in step:
        data = json.loads(resolve(step["mesh"]).read_text(encoding="utf-8-sig"))
        xyz, faces = np.asarray(data["vertices"], float), np.asarray(data["triangles"])
    else:
        cols, rows, *dims = step["grid"]
        w, h = dims or (1, 1)
        xyz = np.array([[w*(i/(cols-1)-0.5), h*(1-j/(rows-1)), 0]
                        for j in range(rows) for i in range(cols)])
        a = np.arange(cols*rows).reshape(rows, cols)[:-1, :-1].flatten()
        faces = np.vstack([np.stack([a, a+cols, a+1], 1),
                           np.stack([a+1, a+cols, a+cols+1], 1)])
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(xyz)
            or max(step["pins"]) >= len(xyz)):
        raise ValueError("Expected finite xyz vertices, valid triangle indices and pins")
    a, b, c = xyz[faces].transpose(1, 0, 2)
    if np.any(np.linalg.norm(np.cross(b-a, c-a), axis=1) == 0):
        raise ValueError("Degenerate rest triangle")
    return xyz, faces


def batches(edges, free):
    """Partition into independent edges for vectorized Gauss-Seidel projections."""
    groups = []
    for i, (a, b) in enumerate(edges):
        for seen, indices in groups:
            if a not in seen and b not in seen:
                break
        else:
            seen, indices = set(), []
            groups.append((seen, indices))
        seen.update((a, b))
        indices.append(i)
    for _, group in groups:
        a, b = edges[group].T
        weight = free[a].astype(int) + free[b]
        yield a, b, group, np.maximum(1, weight)[:, None]


def spheres(step, t):
    for sphere in step["proxies"]:
        points = sphere["centers"]
        f = (len(points)-1)*t
        a, b = np.array(points[math.floor(f)]), np.array(points[math.ceil(f)])
        yield a+(b-a)*(f % 1), sphere["radius"]


def simulate_newton(step, rest, faces):
    py = newton_python()
    if not py.is_file():
        raise RuntimeError(f"solver newton needs {py}; ./art describe clothbake says how to install it, or use solver pbd")
    cache_dir = py.parents[2] / "warp-cache"
    worker = Path(__file__).with_name("newton_worker.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", WARP_CACHE_PATH=str(cache_dir))
    env.setdefault("OMP_NUM_THREADS", "1")
    with tempfile.TemporaryDirectory(prefix="clothbake-newton-") as tmp:
        in_p = Path(tmp) / "in.json"
        out_p = Path(tmp) / "out.json"
        in_p.write_text(
            json.dumps({"rest": rest.tolist(), "faces": faces.tolist(), "step": step,
                        "warp_cache": str(cache_dir)}),
            encoding="utf-8",
        )
        proc = subprocess.run([str(py), "-I", str(worker), str(in_p), str(out_p)],
                              env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            raise RuntimeError(f"Newton cloth solver failed: {msg[-400:]}")
        data = json.loads(out_p.read_text(encoding="utf-8"))
    return np.asarray(data["frames"], dtype=float), dict(stretch=float(data["stretch"]),
                                                         loop_jump=float(data["loop_jump"]))


def simulate(step, rest, faces):
    if step.get("solver", "pbd") == "newton":
        return simulate_newton(step, rest, faces)
    x = rest.copy()
    free = np.ones(len(x), bool)
    free[step["pins"]] = False
    edges = np.unique(np.sort(np.vstack([faces[:, [i, (i+1) % 3]] for i in range(3)]), axis=1), axis=0)
    lengths = np.linalg.norm(x[edges[:, 1]]-x[edges[:, 0]], axis=1)
    constraints = list(batches(edges, free))
    # Vertices on a sphere of radius r still let a triangle's face dip inside.
    # A face whose vertices lie at sqrt(r^2 + rho^2), rho its circumradius,
    # stays outside, so collide against that radius using the longest rest edge.
    reach = (lengths.max() / math.sqrt(3)) ** 2
    sub = step["substeps"]
    delta = np.array(step["acceleration"]) / (step["fps"]*sub)**2
    previous = x.copy()
    frames = [x.copy()]
    total = (step["frames"]-1)*sub
    for k in range(1, total+1):
        prediction = x + (x-previous)*(1-step["damping"]) + delta
        previous = x.copy()
        prediction += (rest-prediction)*step["memory"]
        x[free] = prediction[free]
        contacts = list(spheres(step, k/total))
        for _ in range(step["iterations"]):
            for a, b, group, w in constraints:
                d = x[b]-x[a]
                length = np.linalg.norm(d, axis=1)
                offset = d*(1-lengths[group]/np.maximum(length, 1e-15))[:, None]/w
                x[a] += offset*free[a, None]
                x[b] -= offset*free[b, None]
            for center, radius in contacts:
                radius = math.sqrt(radius*radius + reach)
                d = x-center
                length = np.linalg.norm(d, axis=1)
                hit = free & (length < radius)
                d[length == 0] = [0, 0, 1]
                length[length == 0] = 1
                x[hit] = center + radius*d[hit]/length[hit, None]
        if k % sub == 0:
            frames.append(x.copy())

    frames = np.stack(frames)
    span = np.linalg.norm(frames[:, edges[:, 1]]-frames[:, edges[:, 0]], axis=2)
    return frames, dict(stretch=float((span/lengths).max()-1),
                        loop_jump=float(np.linalg.norm(frames[-1]-rest, axis=1).max()))


def intersections(step, frames, faces):
    count = 0
    for i, frame in enumerate(frames):
        for center, radius in spheres(step, i/(len(frames)-1)):
            from trimesh.triangles import closest_point
            near = closest_point(frame[faces], np.tile(center, (len(faces), 1)))
            count += int((np.linalg.norm(near-center, axis=1) < radius*(1-1e-9)).sum())
    return count


STILL = 0.03             # a cloth that never gets further from its start than this share of its size hangs at rest
LAMP = -0.6, -0.7        # the lamp stands left of and above the camera, so folds have a light and a dark side


def camera(yaw, elevation=0):
    angle, up = math.radians(yaw), math.radians(elevation)
    return [math.sin(angle)*math.cos(up), math.sin(up), math.cos(angle)*math.cos(up)]


def plane(view):
    """Directions of a picture seen along `view`: right and down."""
    right = np.cross([0, 1, 0], view)
    right /= np.linalg.norm(right)
    return np.stack([right, -np.cross(view, right)])


def shown_through(step, frames, faces, size=320):
    """Largest share of the visible cloth in a picture of the sheet where a sphere comes out through it."""
    worst = 0
    for yaw in step["angles"]:
        view = np.array(camera(yaw, step.get("elevation", 0)))
        axes = plane(view)
        low, wide = (frames @ axes.T).min((0, 1)), np.ptp(frames @ axes.T, axis=(0, 1)).max()
        for i, frame in enumerate(frames):
            xy = (frame @ axes.T-low)/max(wide, 1e-12)*size
            seen, _, _, depth = raster.fill(xy[faces], (size, size), -(frame @ view)[faces])
            y, x = np.nonzero(seen >= 0)
            at = (np.stack([x, y], 1)+.5)/size*wide+low
            depth, out = -depth[y, x], np.zeros(len(x), bool)
            for center, radius in spheres(step, i/(len(frames)-1)):
                inside = radius**2-((at-axes @ center)**2).sum(1)
                half = np.sqrt(np.maximum(inside, 0))
                out |= (inside > 0) & (abs(depth-center @ view) < half*(1-1e-6))
            worst = max(worst, out.sum()/max(len(x), 1))
    return float(worst)


def sheet(step, frames, faces, dest):
    size = step["size"]
    page = Image.new("RGBA", (size*len(frames), size*len(step["angles"])))
    tone = np.array([int(step["color"][i:i+2], 16) for i in (1, 3, 5)])/255 if step.get("color") else np.ones(3)
    balls = [[] for _ in frames]
    if step.get("draw_proxies"):
        import trimesh
        shape = trimesh.creation.icosphere(3)
        for i, found in enumerate(balls):
            found += [shape.triangles*radius+center for center, radius in spheres(step, i/(len(frames)-1))]
    every = np.concatenate([frames.reshape(-1, 3), *(b.reshape(-1, 3) for found in balls for b in found)])
    centre = (every.min(0)+every.max(0))/2
    scale = (size-1)/(2*np.linalg.norm(every-centre, axis=1).max())
    for row, yaw in enumerate(step["angles"]):
        view = camera(yaw, step.get("elevation", 0))
        axes = plane(view)
        lamp = view + np.array(LAMP) @ axes
        lamp /= np.linalg.norm(lamp)
        for col, frame in enumerate(frames):
            shown = np.concatenate([frame[faces], *balls[col]])-centre
            xy = shown @ axes.T*scale + size/2
            a, b, c = shown.transpose(1, 0, 2)
            normals = np.cross(b-a, c-a)
            normals *= np.where(normals @ view < 0, -1, 1)[:, None]          # both sides of a cloth are lit
            light = np.maximum(0, normals @ lamp)/np.maximum(1e-15, np.linalg.norm(normals, axis=1))
            paint = np.where((np.arange(len(shown)) < len(faces))[:, None], tone, (.62, .6, .56))
            colours = np.column_stack([(64+184*light)[:, None]*paint, np.full(len(shown), 255)]).astype(np.uint8)
            # Each pixel shows the nearest surface. Triangles drawn by their middle would show a ball through near cloth.
            seen = raster.fill(xy*3, (size*3, size*3), -(shown @ view))[0]  # drawn larger, for smooth edges
            canvas = Image.fromarray(np.where((seen >= 0)[..., None], colours[seen], 0).astype(np.uint8), "RGBA")
            canvas = canvas.convert("RGBa").resize((size, size), Image.Resampling.BOX).convert("RGBA")
            page.paste(canvas, (col*size, row*size))
    page.save(dest/"sheet.png")
    return centre.tolist(), float(scale)


def run(step, dest, resolve, render):
    rest, faces = mesh(step, resolve)
    frames, metrics = simulate(step, rest, faces)
    metrics["intersections"] = intersections(step, frames, faces)
    metrics["shown_through"] = shown_through(step, frames, faces)
    metrics["movement"] = float(np.linalg.norm(frames-rest, axis=2).max()/np.linalg.norm(np.ptp(rest, axis=0)))
    centre, scale = sheet(step, frames, faces, dest)
    path = dest/"cloth.json"
    path.write_text(json.dumps(dict(frames=frames.tolist(), triangles=faces.tolist(), pins=step["pins"],
                                    fps=step["fps"], center=centre, pixels_per_unit=scale,
                                    proxies=step["proxies"], metrics=metrics), allow_nan=False))
    return path


def measure(step, path):
    data = json.loads(path.read_text())
    frames = np.asarray(data["frames"])
    pins = data["pins"]
    return dict(**data["metrics"], fixed_indices=bool(
        frames.ndim == 3 and frames.shape[2] == 3 and np.isfinite(frames).all()
        and np.all(frames[:, pins] == frames[0, pins])
        and np.max(data["triangles"]) < frames.shape[1]))


def warnings(step, dest):
    moved = json.loads((dest/"cloth.json").read_text())["metrics"]["movement"]
    if moved >= STILL:
        return []
    return [f"The cloth hangs still: no point moves further than {moved:.1%} of its size. For wind give `acceleration` a "
            "sideways part such as [2,-9.81,6], pin fewer points, or let a sphere in `proxies` push it."]


def asset(step, path, provenance):
    n, size, fps = step["frames"], step["size"], step["fps"]
    directions, frames, clips = [], [], []
    for row, angle in enumerate(step["angles"]):
        directions.append(dict(id=str(row), vector=camera(angle, step.get("elevation", 0))))
        keys = []
        for i in range(n):
            duration = round((i+1)*1000/fps)-round(i*1000/fps)
            keys.append(dict(frame=len(frames), duration_ms=duration))
            frames.append(dict(page=0, rect=[i*size, row*size, size, size]))
        clips.append(dict(name="cloth", direction=str(row), loop=False, keys=keys))
    page = dict(image="sheet.png", alpha="straight", size=[size*n, size*len(directions)], maps={})
    return dict(schema=VERSION, provenance=provenance, pages=[page], frames=frames,
                directions=directions, clips=clips, pivot=[0.5, 0.5], attachments={"mesh": path.name},
                pixels_per_unit=json.loads(path.read_text())["pixels_per_unit"])
