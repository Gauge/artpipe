"""Blender-side static targets and per-part UV evidence for meshprep."""
import numpy as np


def target(job, key, select):
    import bpy
    before = set(bpy.context.scene.objects)
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=job[key]):
        raise ValueError(f"Cannot load {key}")
    parts = sorted((o for o in bpy.context.scene.objects if o not in before and
                    o.type == "MESH" and o.data.polygons), key=lambda o: o.name)
    if not parts:
        raise ValueError(f"No triangles in {key}")
    select(*parts)
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True, isolate_users=True)
    names = []
    if key == "low":
        for index, obj in enumerate(parts):
            mesh = obj.data
            layers = mesh.uv_layers
            uv_set = job.get("uv_set", 0)
            if len(layers) <= uv_set:
                raise ValueError(f"Missing UV set {uv_set} on {obj.name}")
            selected = layers[uv_set].name
            for i in reversed(range(len(layers))):
                if layers[i].name != selected:
                    layers.remove(layers[i])
            layers[0].name = "UVMap"
            if "uv_tile" in job:
                from mathutils import Vector
                for loop in layers[0].data:
                    loop.uv -= Vector(job["uv_tile"])
            attr = mesh.attributes.new("artpipe_part", "INT", "FACE")
            attr.data.foreach_set("value", np.full(len(mesh.polygons), index, np.int32))
            names.append(obj.name)
    if len(parts) > 1:
        bpy.ops.object.join()
    obj = parts[0]
    if any(len(p.vertices) != 3 for p in obj.data.polygons):
        raise ValueError("Supply triangulated GLBs")
    return obj, names


def analyse(low, parts, ids, uvs, triangles, missed, maps, dest):
    """Strict interior samples avoid double-counting shared UV triangle edges."""
    import bpy
    from mathutils.bvhtree import BVHTree
    from projection import covered_samples, surface_areas
    mesh = low.data
    size = missed.shape[0]
    area = surface_areas(triangles)
    if (area <= 0).any():
        raise ValueError("Degenerate target geometry")
    delta = uvs[:, 1:] - uvs[:, :1]
    uv_area = abs(np.linalg.det(delta)) * .5
    if (uv_area <= 1e-12).any():
        raise ValueError("Degenerate target UVs")
    world = triangles[:, 1:] - triangles[:, :1]
    singular = np.linalg.svd(np.linalg.solve(delta, world), compute_uv=False)
    stretch = singular[:, 0] / singular[:, 1]
    labels = np.array([v.value for v in mesh.attributes["artpipe_part"].data])
    extent = max(low.dimensions)
    tree = BVHTree.FromObject(low, bpy.context.evaluated_depsgraph_get()) if "thickness" in maps else None
    planes = {m: np.zeros_like(missed, np.float32) for m in maps}
    counts = np.zeros_like(missed, np.uint32)
    report = []
    if "ids" in maps and max(ids) > 255:
        raise ValueError("ids supports at most 255 target materials")

    def interior(uv):
        rows, cols = covered_samples(uv, np.array([size, size]))
        points = np.stack((cols+.5, rows+.5), axis=-1) / size
        st = (points - uv[0]) @ np.linalg.inv(uv[1:] - uv[0])
        valid = (st.min(-1) > 1e-7) & (st.sum(-1) < 1-1e-7)
        return rows[valid], cols[valid]

    for i, uv in enumerate(uvs):
        counts[interior(uv)] += 1
        if not planes:
            continue
        sample = covered_samples(uv, np.array([size, size]))
        face = mesh.polygons[i]
        if tree:
            eps = extent * 1e-6
            _, hit, _, d = tree.ray_cast(face.center - face.normal*eps, -face.normal)
            if hit is not None and hit.dot(face.normal) < 0:
                planes["thickness"][sample] = min(1, (d+eps)/extent)
        if "curvature" in maps:
            # Mean normal change per edge length, signed by the direction of bending.
            vs = [mesh.vertices[j] for j in face.vertices]
            bends = []
            for a, b in zip(vs, vs[1:]+vs[:1]):
                edge = b.co - a.co
                bends.append((b.normal-a.normal).dot(edge) / max(1e-12, edge.length_squared))
            planes["curvature"][sample] = .5 + np.arctan(np.mean(bends)*extent)/np.pi
        if "ids" in maps:
            planes["ids"][sample] = ids[i] / 255
    for index, part in enumerate(parts):
        mask = labels == index
        coverage = np.zeros_like(missed)
        for uv in uvs[mask]:
            coverage[covered_samples(uv, np.array([size, size]))] = True
        report.append(dict(part=part, triangles=int(mask.sum()), covered_pixels=int(coverage.sum()),
                           overlap_pixels=int(((counts > 1) & coverage).sum()),
                           miss_pixels=int((missed & coverage).sum()),
                           max_stretch=float(stretch[mask].max()),
                           texels_per_unit=float(size*np.sqrt(uv_area[mask].sum()/area[mask].sum()))))
    for name, values in planes.items():
        image = bpy.data.images.new(name, width=size, height=size, alpha=False, is_data=True)
        image.pixels.foreach_set(np.dstack((values, values, values, np.ones_like(values))).ravel())
        image.filepath_raw = str(dest / (name + ".png"))
        image.file_format = "PNG"
        image.save()
    return dict(parts=report, thickness_scale=extent, overlap_pixels=int((counts > 1).sum()))
