"""Blender rest-surface correspondence and full-weight intersection diagnostics."""
from mathutils import geometry
from mathutils.bvhtree import BVHTree


def surface(objects, name=None):
    points, faces = [], []
    for obj in objects:
        data = obj.data
        vertices = data.shape_keys.key_blocks[name].data if name else data.vertices
        start = len(points)
        points.extend(obj.matrix_world @ v.co for v in vertices)
        data.calc_loop_triangles()
        faces.extend(tuple(start+i for i in tri.vertices) for tri in data.loop_triangles)
    return points, faces, BVHTree.FromPolygons(points, faces, all_triangles=True)


def intersections(meshes, name=None):
    """Count intersecting triangles, excluding neighbours including unwelded seams."""
    points, faces, tree = surface(meshes, name)
    return sum(1 for i, j in tree.overlap(tree) if i < j and
               not any(points[a] == points[b] for a in faces[i] for b in faces[j]))


def transfer_shapes(body, garments, names):
    source = body.data.shape_keys
    if not source or any(n not in source.key_blocks or source.key_blocks[n] == source.reference_key
                         for n in names):
        raise ValueError("Select existing non-basis body morphs for transfer_morphs")
    points, faces, tree = surface([body])
    report = []
    maps = {}
    for obj in garments:
        if not obj.data.shape_keys:
            obj.shape_key_add(name="Basis", from_mix=False)
        maps[obj] = []
        for vertex in obj.data.vertices:
            hit, _, index, distance = tree.find_nearest(obj.matrix_world @ vertex.co)
            if hit is None:
                raise ValueError("No donor triangle found")
            maps[obj].append((index, hit, distance))
    rest = len(tree.overlap(surface(garments)[2]))
    basis = body.matrix_world.to_3x3()
    for name in names:
        shape = source.key_blocks[name]
        deltas = [basis @ (v.co - base.co)
                  for v, base in zip(shape.data, source.reference_key.data)]
        for obj, mapping in maps.items():
            if name in obj.data.shape_keys.key_blocks:
                raise ValueError(f"Garment {obj.name} already has {name}")
            key = obj.shape_key_add(name=name, from_mix=False)
            key.value = shape.value
            inverse = obj.matrix_world.to_3x3().inverted()
            for v, (index, hit, _) in zip(key.data, mapping):
                tri = faces[index]
                delta = geometry.barycentric_transform(hit, *(points[i] for i in tri), *(deltas[i] for i in tri))
                v.co += inverse @ delta
        overlaps = len(surface([body], name)[2].overlap(surface(garments, name)[2]))
        report.append(dict(name=name, full_intersections=overlaps))
    return dict(rest_intersections=rest, targets=report,
                max_surface_distance_m=max(d for mapping in maps.values() for _, _, d in mapping))
