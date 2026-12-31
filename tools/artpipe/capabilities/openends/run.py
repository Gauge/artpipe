"""Cut the way of a limb out of a closed model: slices, one hollow, one clean cut."""
import json

FINE = 260          # slices over the height
ZONE = .25          # a slanted opening may reach this far down
SLOPE = 1.7         # a lid up to about 50 degrees counts as a lid, steeper is wall
GAP = 4             # slits up to twice this many cells do not make a tube open to the side
HOLLOW = .15        # a solid model has no hollow at all
FREE = .4           # an end is open when this share of the way is seen from outside: closed ones 0 to .01, a low shoe .56, boots .85


def slices(solid, low, step, shape):
    """The material of a closed model and the same without its hollows, as blocks of cells [height, depth, width]; up is z."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage
    block, full = np.zeros(shape, bool), np.zeros(shape, bool)
    rims = np.zeros(shape, bool)
    for k in range(shape[0]):
        for ring in solid.slice(low[2] + (k + .5) * step).to_polygons():
            sheet, line = Image.new("1", (shape[2], shape[1])), Image.new("1", (shape[2], shape[1]))
            ring = [tuple(p) for p in (np.asarray(ring) - low[:2]) / step - .5]
            ImageDraw.Draw(sheet).polygon(ring, fill=1)
            ImageDraw.Draw(line).line([*ring, ring[0]], fill=1)
            block[k] ^= np.asarray(sheet)
            full[k] |= np.asarray(sheet)
            rims[k] |= np.asarray(line)      # walls thinner than a cell stay closed
        full[k] = ndimage.binary_fill_holes(ndimage.binary_closing(full[k] | rims[k], iterations=GAP)) if rims[k].any() else full[k]
    return block | rims, full | rims


def way(block, full, wall):
    """Cells the limb passes inside the model, without the ends. A hollow model keeps its own hollow."""
    import numpy as np
    from scipy import ndimage
    core = ndimage.distance_transform_edt(np.pad(full, 1))[1:-1, 1:-1, 1:-1] > wall + .5
    empty = core & ~block
    hollow = bool(empty.sum() > HOLLOW * core.sum())      # a thick sole or toe leaves a shoe hollow all the same
    marks, n = ndimage.label(empty if hollow else core)
    if not n:
        raise ValueError("The model is thinner than two walls everywhere: there is no room for a limb")
    return marks == 1 + np.argmax(np.bincount(marks.ravel())[1:]), hollow


def seen(block, core, full, wall):
    """How much of the way lies open to the last slice: hollow columns with nothing above them, against the way's own cross-section there."""
    import numpy as np
    from scipy import ndimage
    n = len(block)
    clear = ~np.logical_or.accumulate(block[::-1], 0)[::-1]
    deep = (clear & full).sum(0) > max(3 * wall, .15 * n)
    marks, count = ndimage.label(ndimage.binary_opening(deep, iterations=2))
    if not count:
        return 0.
    areas = core.sum((1, 2))
    high = np.flatnonzero(areas).max()
    return min(1., float(np.bincount(marks.ravel())[1:].max() / max(1, np.median(areas[max(0, high - n // 4):high + 1]))))


def opening(block, core, full, wall, hollow):
    """The end at the last slice: cells between the way and the open air, and how much of them is free already."""
    import numpy as np
    from scipy import ndimage
    n = len(block)
    level = np.arange(n)[:, None, None]
    last = np.where(core, level, -1).max(0)                     # where the way ends in each column
    top = np.flatnonzero(full.any((1, 2))).max()
    near = (last >= 0) & (last >= top - ZONE * n)
    thick = (block & (level > last)).sum(0)
    # The lid is as thick as the model is over the middle of its end; the rim round it is thicker and stays.
    depth = ndimage.distance_transform_edt(np.pad(near, 1))[1:-1, 1:-1]
    middle = thick[(depth > .5 * depth.max()) & near]
    lidded = float(np.median(middle)) if hollow and len(middle) else wall      # a solid model has just been given its wall
    inside = np.stack([ndimage.distance_transform_edt(np.pad(s, 1))[1:-1, 1:-1] if s.any() else np.zeros(s.shape) for s in full])
    clear = np.take_along_axis(inside, np.maximum(last, 0)[None], 0)[0] > wall
    hole = near & clear & (thick <= SLOPE * max(lidded, 1) + 2)
    marks, count = ndimage.label(ndimage.binary_opening(hole, iterations=2))
    if not count:
        return np.zeros_like(block), 0
    hole = ndimage.binary_fill_holes(marks == 1 + np.argmax(np.bincount(marks.ravel())[1:])) & near
    return (level > last - 2) & hole, int(hole.sum())      # begins a little inside the way, so that no skin stays between


def smooth_solid(cells, low, step, mf):
    """A closed surface round the marked cells, without their steps."""
    import numpy as np
    from scipy import ndimage
    from skimage.measure import marching_cubes
    field = ndimage.gaussian_filter(np.pad(cells, 4).astype(np.float32), 1.2) - .5
    origin = low + (.5 - 4) * step      # middle of the first padded cell
    points, faces, _, _ = marching_cubes(field, 0)
    points = points[:, ::-1] * step + origin
    return mf.Manifold(mf.Mesh64(points.astype(np.float64), faces.astype(np.uint64))).simplify(step * .25)


def neck_clear(block, core, columns):
    import numpy as np
    clear = ~np.logical_or.accumulate(block[::-1], axis=0)[::-1]
    return float((clear & core).any(axis=0)[columns].mean())


def neckline(guide, shape, bounds, low, cell):
    """Sweep the drawn opening back only as far as the collar in profile."""
    import numpy as np

    # Slice coordinates are up, back, right. Extend the first row past the crown.
    axes = []
    for n, a, limits in zip(shape, (2, 1, 0), bounds.T):
        axes.append((low[a] + (np.arange(n) + .5) * cell - limits[0]) / np.ptp(limits))
    up, back, right = axes
    level, left, end = np.asarray(guide["rows"]).T
    lo = np.interp(1 - up, level, left)
    hi = np.interp(1 - up, level, end)
    mask = (right >= lo[:, None]) & (right <= hi[:, None]) & (1 - up[:, None] <= level[-1])
    return mask[:, None, :] & (back[None, :, None] <= guide["depth"])


def run(step, dest, resolve, render):
    import numpy as np
    import trimesh as tm
    from capabilities.fracture.run import manifold
    import spatial

    from .plan import validate
    validate(step)
    mf = manifold()
    scene = tm.load_scene(resolve(step["input"]), process=False, allow_remote=False)
    if len(scene.graph.nodes_geometry) != 1:
        raise ValueError(f"Expected one mesh, found {len(scene.graph.nodes_geometry)}")
    turn, name = scene.graph[scene.graph.nodes_geometry[0]]
    source = scene.geometry[name]
    points, faces = tm.transform_points(source.vertices, turn), np.asarray(source.faces)
    # Colour seams split the points; the closed body needs them joined.
    _, first, joined = np.unique(np.rint(points / 1e-6), axis=0, return_index=True, return_inverse=True)
    body, tri = points[first], joined.reshape(-1)[faces]
    kept = np.flatnonzero((tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2]))
    up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])      # y up becomes z up, for the slices
    mine = mf.Manifold.reserve_ids(1)      # as_original() would number the triangles anew and lose their colours
    solid = mf.Manifold(mf.Mesh64((body @ up.T).astype(np.float64), tri[kept].astype(np.uint64), face_id=kept.astype(np.uint64),
                                  run_index=np.array([0, 3 * len(kept)], np.uint64), run_original_id=np.array([mine], np.uint32)))
    if solid.is_empty():
        raise ValueError(f"The model is not closed ({solid.status()}). Run meshfix with solid:true first.")

    high = np.ptp(points[:, 1])
    millimetre = high / step["height"] if step["height"] else .001
    wall = step["wall"] * millimetre
    cell = max(high / FINE, wall / 3)
    low = (body @ up.T).min(0) - 6 * cell
    shape = tuple(int(np.ceil(n / cell)) + 12 for n in np.ptp(body @ up.T, axis=0)[[2, 1, 0]])
    block, full = slices(solid, low, cell, shape)
    core, hollow = way(block, full, wall / cell)
    ends, cut, was = {"both": ("top", "bottom"), "top": ("top",), "bottom": ("bottom",)}[step["ends"]], None, {}
    neck_columns = None
    for end in ends:
        view = slice(None) if end == "top" else slice(None, None, -1)
        free = seen(block[view], core[view], full[view], wall / cell)
        was[end] = round(free, 3)
        if guide := step.get("neckline"):
            if not hollow:
                raise ValueError("A drawn neckline requires an existing hollow garment.")
            cut = neckline(guide, shape, np.array(solid.bounding_box()).reshape(2, 3)[:, [2, 1, 0]], low, cell)
            # Only the top of the drawn V must admit the neck. Comparing its
            # area to the entire torso would reject even a fully clear neck.
            # Armholes break the horizontal fill above the chest. Look down
            # to the first enclosed section below them.
            neck_columns = core.any(axis=0) & cut.any(axis=0)
            if not neck_columns.any():
                raise ValueError("The neckline does not reach the hollow.")
            was[end] = round(neck_clear(block, core, neck_columns), 3)
            if was[end] >= FREE:
                cut = None
            break
        if free >= FREE:
            continue
        gone, size = opening(block[view], core[view], full[view], wall / cell, hollow)
        if not size:
            raise ValueError(f"The {end} shows no opening: the object must stand upright, with the limb running up and down")
        cut = ((np.zeros_like(core) if hollow else core.copy()) if cut is None else cut) | gone[view]
    result, now, share = solid, dict(was), 0
    if cut is not None:
        result = solid - smooth_solid(cut, low, cell, mf)
        parts = sorted(result.decompose(), key=lambda p: -p.volume())
        share = sum(p.volume() for p in parts[1:]) / max(result.volume(), 1e-12)
        result, lids = parts[0], sum(v < FREE for v in was.values())
        handles = round(result.genus() - solid.genus())      # every lid that goes may add one way through, nothing else
        if step.get("neckline") and (handles != 1 or share > .01):
            raise ValueError("The neckline must open one passage without tearing off the shoulders.")
        if handles > lids:
            raise ValueError(f"The cut would tear {handles - lids} more holes than the {lids} it should open. The model is left as it was; look at its ends")
        after, _ = slices(result, low, cell, shape)
        for end in ends:
            view = slice(None) if end == "top" else slice(None, None, -1)
            now[end] = round(seen(after[view], core[view], full[view], wall / cell), 3)
        if neck_columns is not None:
            now["top"] = round(neck_clear(after, core, neck_columns), 3)
            if now["top"] < FREE:
                raise ValueError("The neckline still blocks the neck. Check its drawing and depth.")
    raw = result.to_mesh64()
    out, triangles, face = np.asarray(raw.vert_properties)[:, :3] @ up, np.asarray(raw.tri_verts).astype(int), np.asarray(raw.face_id).astype(int)
    inner = np.zeros(len(triangles), bool)
    for start, stop, owner in zip(raw.run_index, raw.run_index[1:], raw.run_original_id):
        inner[start // 3:stop // 3] = owner != mine

    plain = tm.Scene()
    plain.add_geometry(tm.Trimesh(out, triangles, process=False), node_name="object", geom_name="object")
    plain.export(dest / "surface.glb", tree_postprocessor=spatial.plain_surface)
    corners = out[triangles[~inner]]
    material, uv = getattr(source.visual, "material", None), getattr(source.visual, "uv", None)
    model, tone = tm.Scene(), np.array([110, 110, 110])
    outside = tm.Trimesh(corners.reshape(-1, 3), np.arange(corners.size // 3).reshape(-1, 3), process=False)
    if uv is not None and material is not None:
        own = np.repeat(face[~inner], 3)
        weight = tm.triangles.points_to_barycentric(points[faces[own]], corners.reshape(-1, 3))
        outside.visual = tm.visual.TextureVisuals(uv=np.einsum("pk,pkx->px", weight, uv[faces[own]]), material=material)
        if getattr(material, "baseColorTexture", None) is not None:
            tone = np.median(tm.visual.color.uv_to_color(outside.visual.uv, material.baseColorTexture)[:, :3], axis=0)
    model.add_geometry(outside, node_name="object", geom_name="object")
    if inner.any():
        lining = tm.Trimesh(out, triangles[inner], process=False)
        dark = [int(v) for v in 255 * (tone / 255 * .6) ** 2.2] + [255]
        lining.visual = tm.visual.TextureVisuals(material=tm.visual.material.PBRMaterial(name="lining", baseColorFactor=dark, metallicFactor=0, roughnessFactor=.95))
        model.add_geometry(lining, node_name="lining", geom_name="lining")
    path = dest / "open.glb"
    model.export(path)
    (dest / "openends.json").write_text(json.dumps({
        **({"neckline": step["neckline"]} if step.get("neckline") else {}),
        "schema": "artpipe.openends/1", "ends": list(ends), "was_hollow": hollow, "free_before": was, "free": now, "changed": cut is not None,
        "wall_mm": None if hollow else step["wall"], "wall_model_units": None if hollow else wall, "dropped_volume_share": round(share, 5),
        "faces": len(triangles), "lining_faces": int(inner.sum())}, indent=1) + "\n", encoding="utf-8")
    return path


def measure(step, path):
    data = json.loads((path.parent / "openends.json").read_text(encoding="utf-8"))
    return {"open": all(v >= FREE for v in data["free"].values())}
