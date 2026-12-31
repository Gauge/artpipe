"""Guide-based alpha ribbons. Texture coordinates use glTF's top-left origin on disk."""
import json
import math

import numpy as np
from PIL import Image, ImageDraw

import atlaspack


def sample(points, t):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or len(p) < 2:
        raise ValueError("Each guide requires at least two finite xyz points")
    length = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.any(length == 0):
        raise ValueError("Repeated guide point")
    s = np.r_[0, length.cumsum()]/length.sum()
    return np.stack([np.interp(t, s, axis) for axis in p.T], axis=1)


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.min(length) < 1e-12:
        raise ValueError("Collapsed strand or reversed guide. Check root order")
    return v/length


def ribbon(curves, normal, widths):
    center = curves.mean(axis=0)
    tangent = unit(np.gradient(center, axis=0))
    # Transport the width axis to avoid flips at changes of curvature.
    axis = np.cross(normal, tangent[0])
    sides = []
    for direction in tangent:
        axis = axis - axis.dot(direction)*direction
        if np.linalg.norm(axis) < 1e-9:
            axis = np.cross(np.eye(3)[np.argmin(abs(direction))], direction)
        axis = unit(axis)
        sides.append(axis)
    sides = np.array(sides)
    half = widths[:, None]*sides/2
    points = np.stack([center-half, center+half], axis=1)
    offsets = np.sum((curves-center)*sides, axis=2)/widths
    return points, tangent, offsets


def join_edges(cards):
    """Match both edges at the same arc fraction, preserving card UVs and weights."""
    centers = cards.mean(axis=2)
    direction = np.diff(centers, axis=0)
    sides = cards[:, :, 1] - cards[:, :, 0]
    # Each width axis points either along the guide ordering or against it.
    signs = np.sign((direction[0] * sides[0]).sum(axis=-1))
    if np.any(signs != signs[0]) or not signs[0]:
        raise ValueError("Order guides across the strip without crossings")
    for i, delta in enumerate(direction):
        dots = (sides[i:i+2] * delta).sum(axis=-1)
        if np.any(dots * signs[0] <= 0):
            raise ValueError("Order guides across the strip with consistent width axes")
        mid = (centers[i] + centers[i+1]) / 2
        column = int(signs[0] > 0)
        cards[i, :, column] = mid
        cards[i+1, :, 1-column] = mid


def strand_colors(count, h, color, tip_color=None):
    """Root-to-tip sRGB of every strand. Neighbours differ a little in brightness, as hair does."""
    root, tip = (np.frombuffer(bytes.fromhex(c[1:]), np.uint8) for c in (color, tip_color or color))
    fade = np.linspace(0, 1, h)[:, None, None]
    # The golden ratio spreads the shades evenly without two alike side by side.
    shade = .8 + .4*(np.arange(count)*.618034 % 1)
    return np.clip((root + (tip.astype(float)-root)*fade) * shade[:, None], 0, 255)


def texture(tangent, offsets, w, h, color=None, tip_color=None):
    t = np.linspace(0, 1, len(tangent))
    y = np.linspace(0, 1, h)
    directions = unit(np.stack([np.interp(y, t, col) for col in tangent.T], axis=1))
    encoded = np.rint((directions+1)*127.5).astype(np.uint8)
    flow = Image.fromarray(np.repeat(encoded[:, None], w, axis=1))
    # Distribute strokes across each clump and follow projected guide deviations.
    x = (np.arange(w)+.5)/w
    alpha = np.zeros((h, w))
    count = max(len(offsets), w//3)
    nearest = np.full((h, w), np.inf)
    owner = np.zeros((h, w), int)
    for i in range(count):
        strand = np.interp(y, t, offsets[i % len(offsets)])
        u = (i+.5)/count + np.clip(strand, -.5, .5)*.25
        distance = abs(x-u[:, None])*count
        alpha = np.maximum(alpha, np.clip(1.5-y[:, None]-distance, 0, 1))
        owner[distance < nearest] = i
        nearest = np.minimum(nearest, distance)
    strip = Image.new("RGBA", (w, h), "white")
    if color:
        # Clear pixels keep the colour too, so filtering leaves no pale rim.
        colors = strand_colors(count, h, color, tip_color)
        strip = Image.fromarray(np.rint(colors[np.arange(h)[:, None], owner]).astype(np.uint8)).convert("RGBA")
    strip.putalpha(Image.fromarray(np.rint(255*alpha).astype(np.uint8)))
    return strip, flow


def coverage(cards, angles, dest):
    side = 160
    image = Image.new("RGB", (side*len(angles), side))
    centered = cards - (cards.min((0, 1, 2))+cards.max((0, 1, 2)))/2
    centered *= (side/2-2)/np.linalg.norm(centered, axis=-1).max()
    reports = []
    for i, yaw in enumerate(angles):
        a = math.radians(yaw)
        projected = centered @ np.array([[math.cos(a), 0], [0, -1], [-math.sin(a), 0]]) + side/2
        layers = np.zeros((side, side), int)
        for card in projected:
            mask = Image.new("1", (side, side))
            draw = ImageDraw.Draw(mask)
            for (p, q), (r, s) in zip(card, card[1:]):
                draw.polygon([tuple(v) for v in (p, q, s, r)], 1)
            layers += np.asarray(mask)
        occupied = layers > 0
        spans = (np.maximum.accumulate(occupied, 1)
                 & np.maximum.accumulate(occupied[:, ::-1], 1)[:, ::-1])
        gaps = spans & ~occupied
        reports.append(dict(yaw=yaw, gap=float(gaps.sum()/spans.sum()),
                            overdraw=float(layers.sum()/occupied.sum()-1)))
        rgb = np.zeros((side, side, 3), np.uint8)
        rgb[occupied] = (180, 200, 225)
        rgb[layers > 1] = (255, 180, 30)
        rgb[gaps] = (255, 60, 60)
        image.paste(Image.fromarray(rgb), (side*i, 0))
    image.save(dest/"coverage.png")
    return reports


def run(step, dest, resolve, render):
    import trimesh
    from scipy.cluster.hierarchy import cut_tree, linkage

    source = json.loads(resolve(step["input"]).read_text(encoding="utf-8-sig")) if "input" in step else step["guides"]
    n, segments = step["cards"], step["segments"]
    if not isinstance(source, list) or n > len(source):
        raise ValueError("Expected at least one guide per card")
    if step.get("join") and (n < 2 or n != len(source)):
        raise ValueError("join needs at least two cards and one ordered guide per card")
    t = np.linspace(0, 1, segments+1)
    curves = np.stack([sample(points, t) for points in source])
    labels = np.arange(n)
    if n < len(curves):
        tree = linkage(curves.reshape(len(curves), -1), method="average")
        labels = cut_tree(tree, n_clusters=n).ravel()
    w, h = step["strip"]
    items = [dict(index=i, filename=str(i), tw=w, th=h) for i in range(n)]
    edge = math.ceil(math.sqrt(n))
    page, = atlaspack.pack_rects(items, max_size=((w+2)*edge, (h+2)*edge), padding=0)
    atlas = Image.new("RGBA", (page["w"], page["h"]))
    flow = Image.new("RGB", atlas.size)
    cards, faces, uvs, records = [], [], [], []
    widths = step["width"]*(1-t+t*step["taper"])
    for i, box in enumerate(sorted(page["placements"], key=lambda p: p["index"])):
        indices = np.flatnonzero(labels == i)
        normal = curves[indices].mean(axis=(0, 1)) - step["around"] if step.get("around") else step["normal"]
        points, tangents, offsets = ribbon(curves[indices], normal, widths)
        cards.append(points)
        x, y = box["fx"], box["fy"]
        for target, strip in zip((atlas, flow), texture(tangents, offsets, w, h, step.get("color"),
                                                            step.get("tip_color"))):
            padded = np.pad(np.asarray(strip), ((1, 1), (1, 1), (0, 0)), mode="edge")
            target.paste(Image.fromarray(padded), (x-1, y-1))
        first = len(uvs)
        for j, u in enumerate(t):
            if j < segments:
                a = first + 2*j
                faces.extend([[a, a+2, a+1], [a+1, a+2, a+3]])
            for col in (x+.5, x+w-.5):
                uvs.append([col/atlas.width, 1-(y+.5+u*(h-1))/atlas.height])
        records.append(dict(guides=indices.tolist(), rect=[x, y, w, h], first_vertex=first,
                            root_weights=np.repeat(1-t, 2).tolist()))
    cards = np.asarray(cards)
    if step.get("join"):
        join_edges(cards)
    atlas.save(dest/"strips.png")
    flow.save(dest/"direction.png")
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=atlas, metallicFactor=0,
                                                   alphaMode="BLEND", doubleSided=True)
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    mesh = trimesh.Trimesh(cards.reshape(-1, 3), faces, visual=visual, process=False)
    mesh.vertex_attributes["_ROOT_WEIGHT"] = np.tile(np.repeat(1-t, 2), n).astype("f4")[:, None]
    path = dest/"cards.glb"
    mesh.export(path)
    views = coverage(cards, step["angles"], dest)
    (dest/"cards.json").write_text(json.dumps(dict(cards=records, views=views, atlas="strips.png",
                                                  direction="direction.png"), allow_nan=False))
    return path


def measure(step, path):
    import trimesh

    data = json.loads(path.with_suffix(".json").read_text())
    mesh = trimesh.load(path, force="mesh", process=False)
    weights = np.concatenate([r["root_weights"] for r in data["cards"]])
    actual = mesh.vertex_attributes["_ROOT_WEIGHT"].ravel()
    return dict(ribbons=bool(np.allclose(weights, actual) and len(mesh.vertices) == len(weights)
                             and len(mesh.faces) == len(weights)-2*len(data["cards"])),
                **{key: max(v[key] for v in data["views"]) for key in ("gap", "overdraw")})
