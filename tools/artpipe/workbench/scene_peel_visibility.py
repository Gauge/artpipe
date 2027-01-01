"""Opaque camera visibility and stable output triangle ranges for scene peeling."""

import numpy as np

from capabilities.retexture import raster
from spatial import write_json
from workbench.part_edit_scene import EditScene
from workbench.sight import Sight
from workbench.verify_edit import active_meshes

DEPTH_MM = .0002
MAX_RAYS = 16_000_000


def geometry(scene, entries):
    """Preserve the output asset's node and triangle order in the camera pass."""
    points, sided, ranges = [], [], []
    start = 0
    for name, (index, select) in entries.items():
        count, first = 0, 0
        for batch in scene.geometry(index, shading=False):
            material = scene.doc["materials"][batch.material] if batch.material is not None else {}
            if material.get("alphaMode", "OPAQUE") != "OPAQUE" or material.get("extensions", {}).get(
                "KHR_materials_transmission", {}
            ).get("transmissionFactor", 0.) != 0.:
                raise ValueError(f"{name}: camera visibility requires opaque surface materials")
            end = first + len(batch.points)
            triangles = batch.points if select is None else batch.points[select[first:end]]
            points.append(triangles)
            sided.append(np.full(len(triangles), material.get("doubleSided", False), dtype=bool))
            count += len(triangles)
            first = end
        ranges.append((name, start, count))
        start += count
    return np.concatenate(points), np.concatenate(sided), ranges


def camera(row, count):
    cam = Sight.read(dict(row))
    if (cam.pixel.shape != (2,) or cam.at.shape != (3,) or not np.isfinite(cam.pixel).all()
            or not np.isfinite(cam.at).all() or not np.isfinite(cam.back).all()
            or not np.isfinite(cam.scale) or cam.scale <= 0
            or (cam.distance is not None and (not np.isfinite(cam.distance) or cam.distance <= 0))):
        raise ValueError(f"{row['name']}: invalid camera calibration")
    if cam.size[0] * cam.size[1] * count > MAX_RAYS:
        raise ValueError(f"{row['name']}: reduce the camera size for the number of assets")
    return cam


def raster_asset(asset, cam):
    points, sided, _ = asset
    normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    if cam.distance is None:
        facing = normal @ cam.back
    else:
        if ((points - cam.at) @ cam.back >= cam.distance).any():
            raise ValueError("a perspective camera intersects or is behind modeled geometry")
        eye = cam.at + cam.distance * cam.back
        facing = np.einsum("ij,ij->i", normal, eye - points[:, 0])
    use = np.flatnonzero(sided | (facing > 0))
    if not len(use):
        blank = (cam.size[1], cam.size[0])
        return np.full(blank, -1, dtype=np.int64), np.full(blank, np.inf)
    xy, z = cam.project(points[use])
    face, _, _, depth = raster.fill(xy, cam.size, z)
    visible = face >= 0
    face[visible] = use[face[visible]]
    if cam.distance:
        depth[visible] = -cam.distance / depth[visible]
    return face, depth


def nearest(depths, *, omit=None):
    """Return the nearest sample and mark pixels with multiple plausible owners."""
    depth = np.full(depths[0].shape, np.inf)
    for i, z in enumerate(depths):
        np.minimum(depth, z, out=depth, where=True if omit is None else omit != i)
    owner = np.full(depth.shape, -1, dtype=np.int32)
    tied = np.zeros(depth.shape, dtype=bool)
    for i, z in enumerate(depths):
        eligible = np.isfinite(z) if omit is None else np.isfinite(z) & (omit != i)
        near = eligible & (z <= depth + DEPTH_MM)
        tied |= near & (owner >= 0)
        owner[near & (owner < 0)] = i
    return owner, depth, tied


def pixel_runs(mask):
    border = np.pad(mask, ((0, 0), (1, 1)), constant_values=False)
    y, x = np.nonzero(border[:, 1:] & ~border[:, :-1])
    _, stop = np.nonzero(~border[:, 1:] & border[:, :-1])
    return np.column_stack((y, x, stop - x)).tolist()


def ranges(indices):
    if not len(indices):
        return []
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return [(int(run[0]), len(run)) for run in runs]


def record_regions(removal, target, triangles, target_ranges):
    rows = []
    for state, ids in triangles.items():
        index = np.fromiter(sorted(ids), dtype=np.int64)
        for node, start, count in target_ranges:
            local = index[(index >= start) & (index < start + count)] - start
            if len(local):
                rows.append({"id": f"{removal}:{target}:{node}:{state}", "part": node,
                             "triangles": [{"node": node, "first": first, "count": size}
                                           for first, size in ranges(local)]})
    return rows


def welded_boundaries(original, groups):
    """Find original shared edges whose opposite face leaves on removal."""
    from collections import defaultdict
    from workbench.scene_peel import face_indices, primitives

    marked = [(group["id"], next(iter(group["meshes"].values()))) for group in groups if group["meshes"]]
    if not marked or marked[0][1][1] is None:
        return {}, []
    node = marked[0][1][0]
    points = np.concatenate([batch.points for batch in original.geometry(node, shading=False)])
    streams, source_faces = {}, []
    cursor = 0
    mirrored = np.linalg.slogdet(original.world(node)[:3, :3])[0] < 0
    for primitive in primitives(original, node):
        position = primitive["attributes"]["POSITION"]
        if position not in streams:
            streams[position] = cursor
            cursor += original.doc["accessors"][position]["count"]
        indices = face_indices(original, primitive)
        source_faces.append((indices[:, ::-1] if mirrored else indices).astype(np.int64) + streams[position])
    source_faces = np.concatenate(source_faces)
    vertices, ids = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    corners = [[0, 1], [1, 2], [2, 0]]
    edges = np.sort(faces[:, corners].reshape(-1, 2), axis=1)
    source_edges = np.sort(source_faces[:, corners].reshape(-1, 2), axis=1)
    ends, mapping, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(mapping, kind="stable")
    split = np.r_[0, np.cumsum(counts[:-1])]
    owner = np.empty(len(faces), dtype=np.int32)
    local = np.empty(len(faces), dtype=np.int64)
    for i, (_, (_, mask)) in enumerate(marked):
        owner[mask] = i
        local[mask] = np.arange(mask.sum())
    known = defaultdict(lambda: {"edges_mm": [], "triangles": set()})
    ambiguous = []
    for i in np.flatnonzero(counts > 1):
        end, first, count = ends[i], split[i], counts[i]
        incidences = order[first:first + count]
        adjacent = np.unique(incidences // 3)
        owners = set(owner[adjacent])
        if len(owners) < 2:
            continue
        segment = vertices[end].tolist()
        if (len(adjacent) != 2 or count != 2 or end[0] == end[1]
                or not np.array_equal(source_edges[incidences[0]], source_edges[incidences[1]])):
            ambiguous.append({"edge_mm": segment, "objects": sorted(marked[i][0] for i in owners)})
            continue
        a, b = adjacent
        for removed, stays in ((a, b), (b, a)):
            removal, target = marked[owner[removed]][0], marked[owner[stays]][0]
            row = known[(removal, target)]
            row["edges_mm"].append(segment)
            row["triangles"].add(int(local[stays]))
    return known, ambiguous


def visibility(original, groups, rows, views, stage):
    by_group = {group["id"]: group for group in groups}
    source = [geometry(original, by_group[row["id"]]["meshes"]) for row in rows]
    rebuilt = EditScene(stage / "rebuilt.glb")
    nodes = active_meshes(rebuilt)
    restored = [geometry(rebuilt, {name: (nodes[name], None) for name in row["nodes"]}) for row in rows]
    boundaries, ambiguous_edges = welded_boundaries(original, groups)
    reports, removals = [], {
        i: {"version": 1, "object": row["id"], "scene_recipe": "recipe.json",
            "cameras": views, "views": [], "targets": {}}
        for i, row in enumerate(rows) if row["reveal"] is not None
    }

    def target_for(report, j):
        return report["targets"].setdefault(j, {
            "id": rows[j]["id"], "file": rows[j]["file"], "matrix": rows[j]["matrix"],
            "nodes": rows[j]["nodes"], "views": [],
            "triangles": {"revealed": set(), "occluded": set(), "boundary": set()},
            "boundary_edges_mm": [],
        })

    for row in views:
        try:
            view = camera(row, len(rows))
            expected, expected_depth, expected_ties = nearest([raster_asset(asset, view)[1] for asset in source])
            samples = [raster_asset(asset, view) for asset in restored]
        except (ValueError, KeyError, TypeError) as error:
            reports.append({"view": row["name"], "status": "not checked", "why": str(error)})
            continue
        depth = [sample[1] for sample in samples]
        owner, front, front_ties = nearest(depth)
        exposed, _, exposed_ties = nearest(depth, omit=owner)
        visible = (expected >= 0) & (owner >= 0)
        differs = (expected != owner) | (expected_ties != front_ties)
        differs[visible] |= np.abs(expected_depth[visible] - front[visible]) > DEPTH_MM
        status = "fail" if differs.any() else "pass" if visible.any() else "not checked"
        reports.append({"view": row["name"], "status": status, "compared_pixels": int(visible.sum()),
                        "different_pixels": int(differs.sum()), "locations": pixel_runs(differs)})
        if status != "pass":
            continue
        for index, report in removals.items():
            taken = (owner == index) & ~front_ties
            ambiguous = (front_ties & (depth[index] <= front + DEPTH_MM)) | (taken & exposed_ties)
            report["views"].append({"camera": row["name"], "removed_pixels": int(taken.sum()),
                                    "unbacked": pixel_runs(taken & (exposed < 0)),
                                    "ambiguous": pixel_runs(ambiguous)})
            taken &= ~exposed_ties
            for j, (faces, _) in enumerate(samples):
                if j == index:
                    continue
                known = taken & (faces >= 0)
                if not known.any():
                    continue
                reveals = known & (exposed == j)
                covered = known & (exposed != j)
                target = target_for(report, j)
                target["views"].append({"camera": row["name"], "revealed": pixel_runs(reveals),
                                        "occluded": pixel_runs(covered)})
                for name, mask in (("revealed", reveals), ("occluded", covered)):
                    target["triangles"][name].update(np.unique(faces[mask]).tolist())
    summaries = []
    for index, report in removals.items():
        report["ambiguous_shared_edges"] = [edge for edge in ambiguous_edges if report["object"] in edge["objects"]]
        for j, row in enumerate(rows):
            boundary = boundaries.get((report["object"], row["id"]))
            if boundary:
                target = target_for(report, j)
                target["boundary_edges_mm"] = boundary["edges_mm"]
                target["triangles"]["boundary"] = boundary["triangles"]
        for j, target in report["targets"].items():
            target["regions"] = record_regions(report["object"], target["id"], target.pop("triangles"),
                                               restored[j][2])
        report["targets"] = list(report["targets"].values())
        file = rows[index]["reveal"]
        write_json(stage / file, report)
        summaries.append({"object": report["object"], "file": file,
                          "targets": len(report["targets"]),
                          "boundary_edges": sum(len(t["boundary_edges_mm"]) for t in report["targets"]),
                          "removal_pixels": sum(v["removed_pixels"] for v in report["views"])})
    write_json(stage / "camera-check.json", {"depth_tolerance_mm": DEPTH_MM, "views": reports})
    verdicts = {r["status"] for r in reports}
    status = "fail" if "fail" in verdicts else "not checked" if "not checked" in verdicts else "pass"
    return {"status": status, "cameras": "camera-check.json", "reveals": summaries}
