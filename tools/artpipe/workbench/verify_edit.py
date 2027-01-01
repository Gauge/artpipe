"""Compare protected triangle and base-colour records across a static GLB edit."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
from itertools import repeat, zip_longest
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

from workbench.part_edit_scene import EditScene

CHANNELS = ("shape", "colour")
STATES = {"seen": 1, "inferred": 2, "generated": 3}
EXIT = {"pass": 0, "fail": 1, "not checked": 2}
PROTECTED, BORDER, ALLOWED = range(3)
DECIMALS = 6
CORNER_BYTES = 3 * np.dtype("<f8").itemsize
ROTATIONS = np.array(((0, 1, 2), (1, 2, 0), (2, 0, 1)))


def fields(row, required, optional=()):
    if not isinstance(row, dict) or not set(required) <= row.keys() or row.keys() - set(required) - set(optional):
        raise ValueError(f"expected {', '.join(required)} with optional fields: {', '.join(optional) or 'none'}")


def names(values):
    if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError("expected a list of nonempty names")
    if len(set(values)) != len(values):
        raise ValueError("a name is repeated in a list")
    return values


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def active_meshes(scene):
    roots = scene.doc["scenes"][scene.doc.get("scene", 0)].get("nodes", [])
    stack = [(index, None) for index in roots]
    parents = defaultdict(list)
    for index, node in enumerate(scene.nodes):
        for child in node.get("children", ()):
            parents[child].append(index)
    visited, meshes = set(), {}
    while stack:
        index, parent = stack.pop()
        if index in visited or parents[index] != ([] if parent is None else [parent]):
            raise ValueError("the active scene has a shared or cyclic node, or a root with a parent")
        visited.add(index)
        node = scene.nodes[index]
        stack.extend((child, index) for child in node.get("children", ()))
        if "mesh" in node:
            name = node.get("name")
            if not isinstance(name, str) or not name.strip() or name in meshes:
                raise ValueError("active meshes need unique nonempty names")
            meshes[name] = index
    return meshes


def order_parts(parts, models):
    if not isinstance(parts, list) or not parts:
        raise ValueError("parts must be a nonempty list")
    mapped = {"before": set(), "after": set()}
    by_id = {}
    for row in parts:
        fields(row, ("id", "before", "after"))
        part, = names([row["id"]])
        if part in by_id or not (row["before"] or row["after"]):
            raise ValueError(f"{part}: repeated or empty part mapping")
        for side, inventory in models.items():
            entries = set(names(row[side]))
            bad = (entries - inventory.keys()) | (entries & mapped[side])
            if bad:
                raise ValueError(f"{part}: unknown or already mapped {side} nodes: {', '.join(sorted(bad))}")
            mapped[side].update(entries)
        by_id[part] = row
    for side, inventory in models.items():
        missing = inventory.keys() - mapped[side]
        if missing:
            raise ValueError(f"{side} nodes omitted from part map: {', '.join(sorted(missing))}")
    return by_id


def regions(rows, parts):
    if not isinstance(rows, list):
        raise ValueError("regions must be a list")
    seen = set()
    grouped = defaultdict(list)
    for row in rows:
        fields(row, ("id", "part"), ("box_mm", "triangles", "before_triangles", "allow", *CHANNELS))
        label, part = names([row["id"]])[0], row["part"]
        if label in seen or not isinstance(part, str) or part not in parts:
            raise ValueError(f"{label}: repeated region or unknown part ID")
        seen.add(label)
        allowed = names(row.get("allow", []))
        if set(allowed) - set(CHANNELS):
            raise ValueError(f"{label}: allow only accepts shape and colour")
        for channel in row.keys() & set(CHANNELS):
            if not isinstance(row[channel], str) or row[channel] not in STATES:
                raise ValueError(f"{label}: {channel} needs seen, inferred or generated")
        box = row.get("box_mm")
        ranged = "triangles" in row or "before_triangles" in row
        if "box_mm" in row:
            coords = np.asarray(box)
            if ranged or coords.shape != (2, 3) or coords.dtype.kind not in "fiu":
                raise ValueError(f"{label}: use a box with two XYZ corners or triangle ranges")
            if not np.isfinite(coords).all() or (coords[0] > coords[1]).any():
                raise ValueError(f"{label}: box corners must be finite and ordered")
        else:
            if not (row.get("triangles") or row.get("before_triangles")):
                raise ValueError(f"{label}: give box_mm or nonempty triangle ranges")
            for side, key in (("before", "before_triangles"), ("after", "triangles")):
                ranges = row.get(key, [])
                if not isinstance(ranges, list):
                    raise ValueError(f"{label}: {key} needs a list")
                for span in ranges:
                    fields(span, ("node", "first", "count"))
                    if (span["node"] not in parts[part][side] or type(span["first"]) is not int
                            or type(span["count"]) is not int or span["first"] < 0 or span["count"] < 1):
                        raise ValueError(f"{label}: invalid {side} triangle range")
        grouped[part].append(row)
    return grouped


def selection(row, node, side, low, high):
    if "box_mm" in row:
        lo, hi = np.asarray(row["box_mm"])
        overlap = ((high >= lo) & (low <= hi)).all(axis=1)
        inside = ((low >= lo) & (high <= hi)).all(axis=1)
        return np.where(inside, ALLOWED, np.where(overlap, BORDER, PROTECTED)).astype(np.uint8)
    marks = np.zeros(len(low), dtype=np.uint8)
    for span in row.get("triangles" if side == "after" else "before_triangles", []):
        if span["node"] == node:
            first, end = span["first"], span["first"] + span["count"]
            if end > len(low):
                raise ValueError(f"{row['id']}: {side} range exceeds the triangle count of {node}")
            marks[first:end] = ALLOWED
    return marks


class BaseColour:
    def __init__(self, scene):
        self.scene = scene
        self.doc = scene.doc
        self.textures = {}
        self.materials = {}

    def texture(self, index):
        if index not in self.textures:
            row = self.doc["textures"][index]
            if row.get("extensions"):
                return None
            image = self.doc["images"][row["source"]]
            if image.get("mimeType") not in {"image/png", "image/jpeg"}:
                return None
            payload = self.scene.view_bytes(image["bufferView"])
            if not payload:
                return None
            sampler = self.doc["samplers"][row["sampler"]] if "sampler" in row else {}
            settings = tuple(sampler.get(k, default) for k, default in (
                ("wrapS", 10497), ("wrapT", 10497), ("minFilter", None), ("magFilter", None)))
            self.textures[index] = (hashlib.sha256(payload).hexdigest(), settings)
        return self.textures[index]

    def material(self, index):
        if index not in self.materials:
            row = self.doc["materials"][index] if index is not None else {}
            pbr = row.get("pbrMetallicRoughness", {})
            factor = np.asarray(pbr.get("baseColorFactor", [1., 1., 1., 1.]), dtype=float)
            info = pbr.get("baseColorTexture")
            supported = not row.get("extensions") and factor.shape == (4,) and np.isfinite(factor).all()
            texture = self.texture(info["index"]) if supported and info and not info.get("extensions") else None
            alpha = row.get("alphaMode", "OPAQUE")
            mode = (alpha, row.get("alphaCutoff", .5) if alpha == "MASK" else None,
                    row.get("doubleSided", False))
            self.materials[index] = (
                ((tuple(factor), mode), texture, f"TEXCOORD_{info.get('texCoord', 0)}" if info else None)
                if supported and (not info or texture is not None) else None
            )
        return self.materials[index]

    def attributes(self, batch):
        material = self.material(batch.material)
        if material is None:
            return None
        factor, texture, coord = material
        vertex = batch.attrs.get("COLOR_0")
        if vertex is not None and vertex.shape[-1] == 3:
            vertex = np.concatenate((vertex, np.ones((*vertex.shape[:-1], 1))), axis=-1)
        uv = batch.attrs.get(coord) if coord else None
        if ((vertex is not None and (vertex.shape != (*batch.points.shape[:-1], 4) or not np.isfinite(vertex).all()))
                or (coord and (uv is None or uv.shape != (*batch.points.shape[:-1], 2) or not np.isfinite(uv).all()))):
            return None
        return factor, texture, uv, vertex


@dataclass(slots=True)
class Face:
    node: str
    triangle: int
    shape: int
    colour: int
    paint: tuple | None


def canonical_corners(points):
    """Choose a cyclic start in bulk, retaining winding and per-corner correspondence."""
    rounded = points.round(DECIMALS)
    if not np.isfinite(rounded).all():
        raise ValueError("triangle coordinates exceed the rounding range")
    for a, b in ((0, 1), (1, 2), (2, 0)):
        merged = (rounded[:, a] == rounded[:, b]).all(axis=1)
        if np.any(merged & (points[:, a] != points[:, b]).any(axis=1)):
            raise ValueError("triangle edges collapse at the verifier's coordinate rounding")
    best = rounded.reshape(-1, 9).copy()
    start = np.zeros(len(points), dtype=np.intp)
    for turn in (1, 2):
        candidate = rounded[:, ROTATIONS[turn]].reshape(-1, 9)
        take = np.zeros(len(points), dtype=bool)
        for a, b in zip(candidate.T[::-1], best.T[::-1]):
            take = (a < b) | ((a == b) & take)
        best[take] = candidate[take]
        start[take] = turn
    return best, ROTATIONS[start]


def packed_rows(rows):
    values = np.ascontiguousarray(rows, dtype="<f8")
    # Use the same representation for both signs of zero.
    values[values == 0] = 0
    return [row.tobytes() for row in values]


def paints(attrs, turns):
    if attrs is None:
        return repeat(None, len(turns))
    factor, texture, uv, vertex = attrs
    indices = np.arange(len(turns))[:, None]
    vertices = (packed_rows(vertex[indices, turns]) if vertex is not None
                else repeat(np.ones(12, dtype="<f8").tobytes(), len(turns)))
    textures = ((texture, row) for row in packed_rows(uv[indices, turns])) if texture else repeat(None)
    return ((factor, colour, binding) for colour, binding in zip(vertices, textures))


def mapped_faces(scene, nodes, group, side, declarations, recorded, colours):
    faces = defaultdict(list)
    for node in group[side]:
        batches = scene.geometry(nodes[node], shading=False)
        count = sum(len(batch.points) for batch in batches)
        selected = np.zeros((2, count), dtype=np.uint8)
        states = np.zeros_like(selected)
        low = high = None
        if declarations:
            points = np.concatenate([batch.points for batch in batches])
            low, high = points.min(axis=1), points.max(axis=1)
        for row in declarations:
            mark = selection(row, node, side, low, high)
            for channel, which in enumerate(CHANNELS):
                if which in row.get("allow", []):
                    np.maximum(selected[channel], mark, out=selected[channel])
                if side == "after" and which in row:
                    state = STATES[row[which]]
                    hit = mark == ALLOWED
                    if ((states[channel, hit] != 0) & (states[channel, hit] != state)).any():
                        raise ValueError(f"{row['id']}: conflicting {which} provenance on {node}")
                    states[channel, hit] = state
            if side == "after":
                recorded[row["id"]]["after_triangles"] += int((mark == ALLOWED).sum())
                recorded[row["id"]]["crossing_triangles"] += int((mark == BORDER).sum())
        start = 0
        for batch in batches:
            attrs = colours.attributes(batch)
            corners, turns = canonical_corners(batch.points)
            keys = packed_rows(corners)
            end = start + len(keys)
            shape_marks, colour_marks = selected[:, start:end].tolist()
            for i, (key, shape, colour, paint) in enumerate(zip(keys, shape_marks, colour_marks, paints(attrs, turns))):
                face = Face(node, start + i, shape, colour, paint)
                if key in faces:
                    faces[key].append(face)
                else:
                    faces[key] = [face]
            start = end
    return faces


def turn_paint(paint, offset):
    if paint is None or not offset:
        return paint
    factor, vertex, textured = paint
    vertex = vertex[32 * offset:] + vertex[:32 * offset]
    if textured:
        texture, uv = textured
        textured = texture, uv[16 * offset:] + uv[:16 * offset]
    return factor, vertex, textured


def align_faces(before, after, tolerance, aligned):
    """Match whole oriented triangles, keeping nearby seams from borrowing corners."""
    from scipy.spatial import cKDTree

    targets = sorted(key for key in before if len(before[key]) > len(after.get(key, ())))
    pending = sorted(key for key in after if len(after[key]) > len(before.get(key, ())))
    if not targets or not pending:
        return 0.
    available = {key: len(before[key]) - len(after.get(key, ())) for key in targets}
    goal = np.frombuffer(b"".join(targets), dtype="<f8").reshape(-1, 3, 3)
    tree = cKDTree(goal.mean(axis=1))
    maximum = 0.
    for key in pending:
        corners = unpack_corners(key)
        nearby = tree.query_ball_point(corners.mean(axis=0), np.nextafter(float(tolerance), np.inf),
                                       workers=1, return_sorted=True)
        if not nearby:
            continue
        current = after[key]
        exact_count = len(before.get(key, ()))
        mappings = []
        for index in nearby:
            candidate = targets[index]
            if not available[candidate]:
                continue
            for turn in range(3):
                rotated = corners[ROTATIONS[turn]]
                distance = float(np.linalg.norm(rotated - goal[index], axis=1).max())
                if distance <= tolerance:
                    mappings.append((distance, candidate, turn))
        while mappings and len(current) > exact_count:
            distance, closest, turn = min(mappings)
            mappings.remove((distance, closest, turn))
            if not available[closest]:
                continue
            count = min(len(current) - exact_count, available[closest])
            transferred = current[-count:]
            del current[-count:]
            for face in transferred:
                face.paint = turn_paint(face.paint, turn)
                if aligned is not None:
                    aligned[id(face)] = closest
            after[closest].extend(transferred)
            available[closest] -= count
            maximum = max(maximum, distance)
    return maximum


def unpack_corners(key):
    return np.frombuffer(key, dtype="<f8").reshape(3, 3)


def place(corners, face, side):
    return {"side": side, "node": face.node, "triangle": face.triangle,
            "at_mm": unpack_corners(corners).mean(axis=0).round(DECIMALS).tolist()}


def surface_crossings(before_keys, edited, protected, aligned):
    """Find new proper crossings with matched protected triangles at their edited positions."""
    if not edited or not protected:
        return
    from scipy.spatial import cKDTree

    from workbench.inside.mesh_intersections import CROSSING, contact

    def original(key, face):
        # Canonical corners start at the same vertex for either winding.
        first, second = CORNER_BYTES, 2 * CORNER_BYTES
        if key in before_keys or key[:first] + key[second:] + key[first:second] in before_keys:
            return key
        return aligned.get(id(face))

    previous = [original(key, face) for key, _, face in edited]
    geometry_changed = np.asarray([key != old for (key, _, _), old in zip(edited, previous)])
    protected = [(key, face, old) for key, face in protected if (old := original(key, face)) is not None]
    if not protected or (not geometry_changed.any() and all(key == old for key, _, old in protected)):
        return

    changed = np.frombuffer(b"".join(key for key, *_ in edited), dtype="<f8").reshape(-1, 3, 3)
    walls = np.frombuffer(b"".join(key for key, _, _ in protected), dtype="<f8").reshape(-1, 3, 3)

    def unit_normals(triangles):
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        length = np.linalg.norm(normal, axis=1)
        normal /= np.where(length > 0, length, 1)[:, None]
        return normal, length > 0

    low, high = changed.min(axis=1), changed.max(axis=1)
    wall_low, wall_high = walls.min(axis=1), walls.max(axis=1)
    normals, valid = unit_normals(changed)
    wall_normals, wall_valid = unit_normals(walls)
    tree = cKDTree((low + high) / 2)
    half_width = ((high - low) / 2).max()
    mm = 10. ** -DECIMALS
    for i in np.flatnonzero(wall_valid):
        wall_key, wall_face, old_wall = protected[i]
        centre = (wall_low[i] + wall_high[i]) / 2
        # The sum of the half widths bounds centres whose boxes could meet.
        reach = ((wall_high[i] - wall_low[i]) / 2).max() + half_width + mm
        nearby = np.asarray(tree.query_ball_point(centre, reach, p=np.inf, return_sorted=True), dtype=np.intp)
        overlap = ((low[nearby] <= wall_high[i] + mm) & (high[nearby] >= wall_low[i] - mm)).all(axis=1)
        if wall_key == old_wall:
            overlap &= geometry_changed[nearby]
        for j in nearby[overlap & valid[nearby]]:
            # Proper crossings require both triangles to straddle each other's planes.
            # That excludes legal seams and contacts even across independent GLB nodes.
            if contact(changed[j], walls[i], normals[j], wall_normals[i], 0, mm) != CROSSING:
                continue
            if (old_edit := previous[j]) is not None:
                pair = np.stack((unpack_corners(old_edit), unpack_corners(old_wall)))
                old_normal, old_valid = unit_normals(pair)
                if old_valid.all() and contact(*pair, *old_normal, 0, mm) == CROSSING:
                    continue
            yield edited[j], (wall_key, wall_face)


def compare(original, edited, add_issue, matched):
    for corners in sorted(original.keys() | edited.keys()):
        before, after = original.get(corners, []), edited.get(corners, [])
        if len(before) == len(after) == 1:
            a, b = before[0], after[0]
            if a.paint is not None and a.paint == b.paint:
                matched["shape"] += min(a.shape, b.shape) != ALLOWED
                matched["colour"] += min(a.colour, b.colour) != ALLOWED
                continue
        for a, b in zip_longest(sorted(before, key=lambda f: f.shape), sorted(after, key=lambda f: f.shape)):
            if a is not None and b is not None:
                matched["shape"] += min(a.shape, b.shape) != ALLOWED
            else:
                face, side = (a, "before") if a is not None else (b, "after")
                if face.shape == PROTECTED:
                    add_issue("fail", "shape", "protected oriented triangle removed" if a else
                              "protected oriented triangle added", corners, face, side)
                elif face.shape == BORDER:
                    add_issue("not checked", "shape", "changed triangle crosses the allowed box", corners, face, side)

        buckets = defaultdict(list)
        for face in sorted(after, key=lambda f: -f.colour):
            if face.paint is not None:
                buckets[face.paint].append(face)
        left, used = [], set()
        for face in sorted(before, key=lambda f: f.colour):
            same = buckets.get(face.paint)
            if same:
                mate = same.pop()
                used.add(id(mate))
                matched["colour"] += min(face.colour, mate.colour) != ALLOWED
            else:
                left.append(face)
        right = sorted((face for face in after if id(face) not in used), key=lambda f: f.colour)
        for a, b in zip_longest(left, right):
            if all(f.colour == ALLOWED for f in (a, b) if f is not None):
                continue
            witness = (corners, b or a, "after" if b else "before")
            if a is None or b is None:
                add_issue("not checked", "colour", "no matching oriented triangle for colour", *witness)
            elif BORDER in (a.colour, b.colour):
                add_issue("not checked", "colour", "changed colour crosses the allowed box", *witness)
            elif a.paint is None or b.paint is None:
                add_issue("not checked", "colour", "unsupported base-colour binding", *witness)
            elif (a.paint[:2] == b.paint[:2] and a.paint[2] and b.paint[2]
                  and a.paint[2][1] == b.paint[2][1] and a.paint[2][0][1] == b.paint[2][0][1]
                  and a.paint[2][0][0] != b.paint[2][0][0]):
                add_issue("not checked", "colour", "texture payload changed on a protected triangle", *witness)
            else:
                add_issue("fail", "colour", "protected base-colour binding changed", *witness)


def check(order_path):
    path = Path(order_path)
    doc = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    fields(doc, ("version", "before", "after", "parts", "regions"), ("position_tolerance_mm",))
    if type(doc["version"]) is not int or doc["version"] != 1:
        raise ValueError("version must be 1")
    tolerance = doc.get("position_tolerance_mm", 0.)
    if type(tolerance) not in (float, int) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("position_tolerance_mm needs a finite nonnegative distance")
    scenes = {}
    for side in ("before", "after"):
        file = doc[side]
        if not isinstance(file, str) or not file.strip() or Path(file).suffix.lower() != ".glb":
            raise ValueError(f"{side}: provide a GLB path")
        scenes[side] = EditScene(path.parent / file)
    nodes = {side: active_meshes(scene) for side, scene in scenes.items()}
    parts = order_parts(doc["parts"], nodes)
    groups = regions(doc["regions"], parts)
    recorded = {r["id"]: {**r, "after_triangles": 0, "crossing_triangles": 0} for r in doc["regions"]}
    colours = {side: BaseColour(scene) for side, scene in scenes.items()}
    issues, matched = {}, dict.fromkeys(CHANNELS, 0)
    max_alignment = 0.
    check_crossings = any("shape" in row.get("allow", ()) for row in doc["regions"])
    before_keys, edited, protected = set(), [], []
    aligned = {} if check_crossings else None
    for part, group in parts.items():
        def add(status, channel, why, corners, face, side):
            key = (status, part, channel, why)
            if key not in issues:
                issues[key] = {"status": status, "part": part, "channel": channel,
                               "why": why, "location": place(corners, face, side), "count": 0}
            issues[key]["count"] += 1

        before = mapped_faces(scenes["before"], nodes["before"], group, "before", groups[part], recorded, colours["before"])
        after = mapped_faces(scenes["after"], nodes["after"], group, "after", groups[part], recorded, colours["after"])
        if check_crossings:
            # Keep the edited coordinates before alignment rekeys matched faces for the drift check.
            before_keys.update(before)
            for key, faces in after.items():
                for face in faces:
                    if face.shape != PROTECTED and (tolerance or key not in before):
                        edited.append((key, part, face))
                    if face.shape != ALLOWED:
                        protected.append((key, face))
        if tolerance:
            max_alignment = max(max_alignment, align_faces(before, after, tolerance, aligned))
        compare(before, after, add, matched)
        del before, after
    crossings = 0
    for (key, part, face), (wall_key, wall_face) in surface_crossings(before_keys, edited, protected, aligned):
        why = "edited triangle crosses a protected surface"
        issue_key = ("fail", part, "shape", why, wall_face.node)
        if issue_key not in issues:
            issues[issue_key] = {"status": "fail", "part": part, "channel": "shape", "why": why, "other": wall_face.node,
                                 "location": place(key, face, "after"),
                                 "protected_location": place(wall_key, wall_face, "after"), "count": 0}
        issues[issue_key]["count"] += 1
        crossings += 1
    checks = {}
    for channel, count in matched.items():
        statuses = {row["status"] for row in issues.values() if row["channel"] == channel}
        status = "fail" if "fail" in statuses else "not checked" if statuses or not count else "pass"
        checks[channel] = {"status": status, "matched_protected_triangles": count}
        if not count:
            checks[channel]["note"] = "no matching protected triangles established"
    checks["shape"]["surface_crossing_pairs"] = crossings
    statuses = {row["status"] for row in checks.values()}
    status = "fail" if "fail" in statuses else "not checked" if "not checked" in statuses else "pass"
    return {"status": status, "coordinate_rounding_mm": 10.**-DECIMALS,
            "position_tolerance_mm": float(tolerance), "max_aligned_corner_mm": max_alignment,
            "checks": checks, "issues": list(issues.values()), "regions": list(recorded.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", type=Path)
    args = parser.parse_args(argv)
    try:
        result = check(args.order)
    except (OSError, ValueError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as error:
        result = {"status": "not checked", "why": str(error)}
    print(json.dumps(result, allow_nan=False))
    return EXIT[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
