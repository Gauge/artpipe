"""Orthographic proof views of the same named solids, including an exploded view.

These are diagram renders with a depth buffer, not new guesses at hidden geometry.
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageOps

from . import parts


def _fragments(vertices, size):
    """Produce covered pixel indices, depths and face indices in bounded scan-line batches."""
    x, y, z = vertices.transpose(2, 1, 0)
    bottom = np.ceil(y.min(0)).clip(0, size).astype(int)
    counts = np.ceil(y.max(0)).clip(0, size).astype(int) - bottom
    start = np.cumsum(counts) - counts
    ix = np.repeat(np.arange(len(bottom)), counts)
    rows = np.arange(len(ix)) + (bottom - start)[ix]
    x0, x1, x2 = x
    y0, y1, y2 = y
    z0, z1, z2 = z
    det = (x1-x0)*(y2-y0)-(y1-y0)*(x2-x0)
    dx = ((z1-z0)*(y2-y0)-(z2-z0)*(y1-y0))/det
    dy = ((x1-x0)*(z2-z0)-(x2-x0)*(z1-z0))/det
    for i in range(0, len(ix), 16384):
        idx, v = ix[i:i+16384], rows[i:i+16384]
        edges = []
        for j in range(3):
            a, b = y[j-1, idx], y[j, idx]
            inside = (v >= np.minimum(a, b)) & (v < np.maximum(a, b))
            t = (v-a)/np.where(inside, b-a, 1)
            edges.append(np.where(inside, x[j-1, idx]+t*(x[j, idx]-x[j-1, idx]), np.nan))
        limits = np.array(edges)
        left = np.ceil(np.nanmin(limits, axis=0)).clip(0, size).astype(int)
        n = np.ceil(np.nanmax(limits, axis=0)).clip(0, size).astype(int) - left
        group = np.repeat(np.arange(len(n)), n)
        u = np.arange(len(group)) + (left-np.cumsum(n)+n)[group]
        vv, f = v[group], idx[group]
        depth = z0[f]+dx[f]*(u-x0[f])+dy[f]*(vv-y0[f])
        yield vv*size + u, depth, f


def _render(items, angle, elevation, side, exploded=False, framing=None):
    a, e = np.radians([angle, elevation])
    eye = np.array([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)])
    right = np.array([np.cos(a), np.sin(a), 0])
    matrix = np.array([right, -np.cross(eye, right), eye]).T
    blocks, colors = [], []
    for xyz, faces, mat, offset in items:
        pts = (xyz + offset if exploded else xyz) @ matrix
        tri = pts[faces]
        normal = np.cross(tri[:, 2] - tri[:, 0], tri[:, 1] - tri[:, 0])
        show = normal[:, 2] > 1e-9
        if not show.any():
            continue
        n = normal[show]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        diffuse = .55 + .38*np.maximum(0, n @ [-.48, -.6, .64])
        gloss = np.maximum(0, n @ [.22, -.28, .934]) ** (5/max(.1, mat["roughness"]))
        tint = np.array(ImageColor.getrgb(mat["color"]))
        colors.append(diffuse[:, None]*tint + gloss[:, None]*(55+35*mat["metallic"]))
        blocks.append(tri[show])
    if not blocks:
        raise ValueError("no visible triangles")
    tris, colors = np.vstack(blocks), np.clip(np.vstack(colors), 0, 255).astype("uint8")
    low, high = tris.min((0, 1)), tris.max((0, 1))
    midpoint, scale = framing or ((low+high)/2, .9*side/max(high-low) if len(items) == 1 else .9*side/max((high-low)[:2]))
    tris[:, :, :2] = (tris[:, :, :2]-midpoint[:2])*scale + side/2
    depth = np.full(side*side, -np.inf)
    faces = np.full(side*side, -1, int)
    for pixel, z, f in _fragments(tris, side):
        np.maximum.at(depth, pixel, z)
        near = z >= depth[pixel]
        faces[pixel[near]] = f[near]
    rgb = np.full((side*side, 3), [228, 229, 231], np.uint8)
    rgb[faces >= 0] = colors[faces[faces >= 0]]
    return Image.fromarray(rgb.reshape(side, side, 3))


def _spread(items):
    """Limit all offsets together so the exploded view keeps the same depth order."""
    lower = np.min([v.min(0) for v, _, _, _ in items.values()], axis=0)
    upper = np.max([v.max(0) for v, _, _, _ in items.values()], axis=0)
    limit = .5*max(upper-lower)
    spread = max(np.linalg.norm(offset) for _, _, _, offset in items.values())
    if spread > limit:
        for _, _, _, offset in items.values():
            offset *= limit/spread


def geometry(machine, folder):
    from . import model

    items = {}
    centers = np.array([p["at"] for p in machine["parts"]])
    center = (centers.min(0) + centers.max(0))/2
    for part in machine["parts"]:
        s = part["shape"]
        if "mesh" in s:
            import trimesh
            obj = trimesh.load(Path(folder)/s["mesh"], force="mesh", process=False)
            vertices = obj.vertices[:, [0, 2, 1]] * [1000, -1000, 1000]
            faces = obj.faces
        else:
            vertices, faces = parts.build(part)
        frame = model.frame(part)
        xyz = vertices @ frame[:3, :3].T + frame[:3, 3]
        offset = (np.asarray(part["at"])-center) * [0.25, 6, 0.25]
        items[part["id"]] = xyz, faces, machine["materials"][part["material"]], offset
    _spread(items)
    return items


def sheet(machine, folder, dest, size=1500, alone=False):
    """Render a registered front plus side, back, top, three-quarter and opened views."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    items = geometry(machine, folder)
    picture = machine.get("pictures", {}).get("front")
    framing = None
    if picture and "mm_per_px" in picture and "origin_px" in picture:
        if picture.get("size_px"):
            w, h = picture["size_px"]
        else:
            with Image.open(Path(folder)/picture["file"]) as reference:
                w, h = reference.size
        u, v = picture["origin_px"]
        factor = picture["mm_per_px"]
        framing = (np.array([w/2-u, h/2-v])*factor, size/(max(w, h)*factor))
    views = [("front", 0, 0), ("right", 90, 0), ("back", 180, 0), ("top", 0, 90),
             ("three_quarter", 38, 22), ("exploded", 52, 18)]
    cell = min(720, size)
    page = Image.new("RGB", (3*cell, 2*(cell+36)), "#e4e5e7")
    pen = ImageDraw.Draw(page)
    for i, (name, angle, tilt) in enumerate(views):
        im = _render(items.values(), angle, tilt, size, name == "exploded", framing if i == 0 else None)
        im.save(dest/(name+".png"))
        x, y = i%3*cell, i//3*(cell+36)
        page.paste(im.resize((cell, cell), Image.Resampling.LANCZOS), (x, y))
        pen.text((x+20, y+cell+4), name.replace("_", " ").title(), fill="#303941", font_size=20)
    page.save(dest/"sheet.jpg", quality=92)
    if alone:
        (dest/"alone").mkdir(exist_ok=True)
        for key, item in items.items():
            _render([item], 26, 18, size).save(dest/"alone"/(key+".jpg"), quality=91)
    if picture and (Path(folder)/picture["file"]).is_file():
        with Image.open(Path(folder)/picture["file"]) as ref, Image.open(dest/"front.png") as made:
            both = Image.new("RGB", (size*2, size), "#e4e5e7")
            both.paste(ImageOps.pad(ref.convert("RGB"), (size, size), color="#e4e5e7"), (0, 0))
            both.paste(made, (size, 0))
            both.save(dest/"beside.jpg", quality=93)
    return dest/"sheet.jpg"
