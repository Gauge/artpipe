"""Faults in a readable GLB that make it look wrong or vanish in a game. Used by the glbcheck step.

`find` returns errors (a value no engine can use) and warnings (allowed, but hardly wanted). Every line names the thing and says
what to do with it. Compressed and sparse data are left out.
"""
from __future__ import annotations

import io

import numpy as np

KNOWN = {"KHR_draco_mesh_compression", "KHR_mesh_quantization", "KHR_texture_basisu", "KHR_texture_transform",
         "KHR_materials_unlit", "KHR_materials_emissive_strength", "KHR_lights_punctual", "KHR_animation_pointer",
         "KHR_node_visibility", "KHR_materials_variants", "EXT_meshopt_compression", "KHR_meshopt_compression",
         "EXT_texture_webp", "EXT_texture_avif", "EXT_mesh_gpu_instancing", "MSFT_texture_dds", "VRMC_vrm"}
FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "AVIF": "image/avif"}
SMALL, LARGE = .001, 1000.   # metres; outside, the unit is probably wrong
TURN = np.cos(np.radians(60) / 2)   # half angle, as quaternions count it


class _File:
    def __init__(self, doc, sections, valid, buffers, matrices, parents):
        self.doc, self.valid, self.raw, self.parents = doc, valid, buffers, parents
        self.__dict__.update(sections)
        self.errors, self.warnings, self.worlds, self.seen, self.plain = [], [], {}, {}, set()
        for i in range(len(matrices)):
            m, at, steps = np.eye(4), i, 0
            while at is not None and steps <= len(matrices):
                m, at, steps = matrices[at] @ m, parents.get(at), steps + 1
            self.worlds[i] = m
        self.shown = set()
        scenes = self.scenes or [{"nodes": [i for i in range(len(self.nodes)) if i not in parents]}]
        todo = list(scenes[doc.get("scene", 0)].get("nodes", []))
        while todo:
            i = todo.pop()
            if i not in self.shown:
                self.shown.add(i)
                todo += self.nodes[i].get("children", [])
        self.placed = {}
        for i in sorted(self.shown):
            if "mesh" in self.nodes[i]:
                self.placed.setdefault(self.nodes[i]["mesh"], []).append(i)

    def read(self, index):
        """Values of an accessor as numbers, or None when they are compressed, sparse or absent."""
        from glbcheck import _COMPONENT_TYPES, _read_accessor_array
        if index not in self.seen:
            data = None
            acc = self.accessors[index] if type(index) is int and 0 <= index < len(self.accessors) and self.valid[index] else {}
            if "bufferView" in acc and "sparse" not in acc and "EXT_meshopt_compression" not in (
                    self.bufferViews[acc["bufferView"]].get("extensions") or {}):
                if acc["type"] == "MAT4":
                    view = self.bufferViews[acc["bufferView"]]
                    if acc["componentType"] == 5126 and self.raw[view["buffer"]] is not None:
                        step = view.get("byteStride", 64)
                        data = np.ndarray((acc["count"], 16), "<f4", self.raw[view["buffer"]],
                                          view.get("byteOffset", 0) + acc.get("byteOffset", 0), (step, 4))
                else:
                    data = _read_accessor_array(index, self.accessors, self.bufferViews, self.raw)
                if data is not None and acc.get("normalized") and acc["componentType"] != 5126:
                    data = np.maximum(data / np.iinfo(_COMPONENT_TYPES[acc["componentType"]][1]).max, -1)
            self.seen[index] = data
        return self.seen[index]

    def primitives(self):
        for m, mesh in enumerate(self.meshes):
            for p, prim in enumerate(mesh["primitives"]):
                yield m, f"meshes[{m}].primitives[{p}]", prim


def _finite(data):
    return data is None or data.dtype.kind != "f" or bool(np.isfinite(data).all())


def _textures(f, value, where):
    """Every texture slot of a material, extensions included."""
    if isinstance(value, dict):
        for key, inner in value.items():
            if key.endswith("Texture") and isinstance(inner, dict) and type(inner.get("index")) is int:
                yield f"{where}.{key}", inner
            else:
                yield from _textures(f, inner, where)


def _pictures(f):
    """Decode every picture completely. Opening one only reads its header. Returns the highest alpha and a small copy of each."""
    from PIL import Image
    from glbcheck import _decode_data_uri
    seen = {}
    for i, img in enumerate(f.images):
        if "uri" in img:
            raw, kind = _decode_data_uri(img["uri"], f"images[{i}]")
        else:
            view = f.bufferViews[img["bufferView"]]
            buf, start = f.raw[view["buffer"]], view.get("byteOffset", 0)
            raw, kind = None if buf is None else buf[start:start + view["byteLength"]], None
        kind = img.get("mimeType", kind)
        if raw is None or kind in ("image/ktx2", "image/vnd-ms.dds"):
            continue
        try:
            with Image.open(io.BytesIO(raw)) as pic:
                real = FORMATS.get(pic.format, pic.format)
                pic.load()
                alpha = pic.convert("RGBA").getchannel("A").getextrema()[1] / 255 if pic.mode != "RGB" else 1.
                seen[i] = alpha, np.asarray(pic.convert("RGB").resize((64, 64), Image.Resampling.NEAREST), float) / 127.5 - 1
        except Exception as exc:
            f.errors.append(f"images[{i}] is damaged and cannot be decoded to the end ({exc}). Embed the picture again.")
            continue
        if raw.rstrip(b"\0")[-2:] != b"\xff\xd9" and real == "image/jpeg":
            f.errors.append(f"images[{i}] is damaged: the JPEG stops before its end. Embed the picture again.")
        if kind and kind != real:
            f.errors.append(f"images[{i}] is {real}, but the file calls it {kind}. Correct mimeType.")
    return seen


def _bumps(small):
    """Whether a picture holds directions, as a normal map does."""
    length = np.linalg.norm(small, axis=2)
    return float(np.mean((length > .5) & (length < 1.4) & (small[..., 2] > 0))) > .7


def _materials(f, seen):
    """Broken texture links and materials nobody can see. Returns the texture slots of each material."""
    slots = {}
    for i, mat in enumerate(f.materials):
        slots[i] = list(_textures(f, mat, f"materials[{i}]"))
        for where, slot in slots[i]:
            if not 0 <= slot["index"] < len(f.textures):
                f.errors.append(f"{where} asks for texture {slot['index']}, but the file has {len(f.textures)}.")
        mode = mat.get("alphaMode", "OPAQUE")
        if mode not in ("OPAQUE", "MASK", "BLEND"):
            f.errors.append(f"materials[{i}].alphaMode {mode!r} is unknown. Use OPAQUE, MASK or BLEND.")
        pbr = mat.get("pbrMetallicRoughness", {})

        def picture(slot):
            index = slot.get("index")
            return seen.get(f.textures[index].get("source")) if type(index) is int and 0 <= index < len(f.textures) else None

        base, normal = picture(pbr.get("baseColorTexture", {})), picture(mat.get("normalTexture", {}))
        alpha = pbr.get("baseColorFactor", [1])[-1] * (base[0] if base else 1)
        if mode == "BLEND" and alpha == 0 or mode == "MASK" and alpha < mat.get("alphaCutoff", .5):
            f.warnings.append(f"materials[{i}] is fully transparent, so its parts are invisible.")
        if normal and not _bumps(normal[1]):
            f.warnings.append(f"materials[{i}]: the picture used as normal map does not hold normals. Check for swapped pictures.")
    return slots


def _scene(f):
    if f.meshes and not f.placed:
        f.errors.append("The scene shows no mesh. Add the model's node to the scene.")
    left = len(f.meshes) - len(f.placed)
    if f.placed and left and not any("Collision" in str(s.get("name")) for s in f.scenes):
        f.warnings.append(f"{left} of {len(f.meshes)} meshes are not in the scene and will not show.")
    moved = {(c.get("target") or {}).get("node") for a in f.animations for c in a.get("channels", ())
             if (c.get("target") or {}).get("path") == "scale"}
    for i in sorted(x for nodes in f.placed.values() for x in nodes):
        above, at = [], i
        while at is not None and len(above) <= len(f.nodes):
            above.append(at)
            at = f.parents.get(at)
        if "skin" not in f.nodes[i] and not moved & set(above):
            size = np.linalg.norm(f.worlds[i][:3, :3], axis=0)
            if size.min() <= 1e-6 * max(size.max(), 1e-12):
                f.warnings.append(f"nodes[{i}] has a scale of 0, so its mesh is flat or invisible.")
    for i, node in enumerate(f.nodes):
        turn = node.get("rotation")
        if turn and abs(np.linalg.norm(turn) - 1) > .01:
            f.warnings.append(f"nodes[{i}].rotation has length {np.linalg.norm(turn):.3g} instead of 1. Engines turn it differently.")


def _size(f, bounds):
    if not bounds or not f.placed or any("skin" in f.nodes[n] for nodes in f.placed.values() for n in nodes):
        return   # joints move a skinned mesh, its stored points say little about the size
    longest = max(bounds["size"])
    away = float(np.linalg.norm((np.array(bounds["min"]) + bounds["max"]) / 2))
    if longest and not SMALL <= longest <= LARGE:
        f.warnings.append(f"The model is {longest:.3g} m long. glTF counts in metres, so the unit is probably wrong.")
    elif away > 100 * max(longest, 1):
        f.warnings.append(f"The model stands {away:.3g} m from the origin. Move it to the origin.")


def _attributes(f, where, prim, count):
    """Counts and values of one primitive. Returns its readable attributes."""
    data = {}
    morphs = [(f"targets[{i}].{k}", k, a) for i, t in enumerate(prim.get("targets") or ()) for k, a in t.items()]
    for label, name, index in [(k, k, a) for k, a in prim["attributes"].items()] + morphs:
        if type(index) is not int or not 0 <= index < len(f.accessors) or not f.valid[index]:
            if label != name:
                f.errors.append(f"{where}.{label} asks for accessor {index!r}, which is not usable.")
            continue
        have = f.accessors[index]["count"]
        if have != count:
            f.errors.append(f"{where}.{label} has {have} values for {count} vertices.")
            continue
        values = f.read(index)
        if not _finite(values):
            if name != "POSITION" or label != name:   # the inspector reports positions
                f.errors.append(f"{where}.{label} contains NaN or infinite values.")
            continue
        if label == name and values is not None:
            data[name] = values
    return data


def _bounds(f, where, prim, pos):
    acc = f.accessors[prim["attributes"]["POSITION"]]
    if acc.get("normalized") or acc["componentType"] != 5126:
        return
    low, high = acc.get("min"), acc.get("max")
    if not (isinstance(low, list) and isinstance(high, list) and len(low) == len(high) == 3):
        f.warnings.append(f"{where} does not declare the bounds of its positions. Some engines need them to show it.")
        return
    room = 1e-4 * max(float(np.ptp(pos, axis=0).max()), 1e-6)
    if (np.abs(pos.min(axis=0) - low) > room).any() or (np.abs(pos.max(axis=0) - high) > room).any():
        f.warnings.append(f"{where} declares wrong bounds, so engines may hide it while it is in view. Export it again.")


def _shape(f, where, data, faces, textured):
    pos = data["POSITION"].astype(np.float64)
    a, b, c = pos[faces].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    area = np.linalg.norm(face, axis=1)
    if "NORMAL" in data and area.sum():
        normal = data["NORMAL"].astype(np.float64)
        length = np.linalg.norm(normal, axis=1)
        used = np.unique(faces)
        gone = float(np.mean(length[used] < .01))
        if gone > .01:
            f.warnings.append(f"{where}: {gone:.0%} of the normals have length 0, so the shading is black or random there.")
        else:
            away = np.einsum("ij,ij->i", face, normal[faces].sum(axis=1)) < 0
            share = float(area[away].sum() / area.sum())
            if share > .6:
                f.warnings.append(f"{where}: normals and faces point opposite ways on {share:.0%} of the surface. "
                                  "It shows inside out or lit from the wrong side.")
    for name in sorted(textured):
        if name not in data or not area.sum():
            continue
        uv = data[name].astype(np.float64)[faces]
        u, v = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        flat = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) < 1e-14
        if area[flat].sum() > .9 * area.sum() and np.ptp(uv.reshape(-1, 2), axis=0).max() < 1e-3:
            f.plain.add(where)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def _skin(f, node, prims):
    skin = f.skins[node["skin"]] if type(node.get("skin")) is int and 0 <= node["skin"] < len(f.skins) else {}
    joints = len(skin.get("joints") or ())
    for where, data in prims:
        weights = [k for k in data if k.startswith("WEIGHTS_")]
        if not joints or not weights:
            continue
        total = sum(data[k].astype(np.float64).sum(axis=1) for k in weights)
        off = float(np.mean(np.abs(total - 1) > .02))
        if any((data[k] < 0).any() for k in weights):
            f.errors.append(f"{where} has negative skin weights.")
        elif off > .001:
            f.errors.append(f"{where}: the skin weights of {off:.1%} of the vertices do not add up to 1, so they tear or shrink. "
                            "Normalize the weights.")
        for key in weights:
            index = data.get("JOINTS" + key[7:])
            if index is not None and (index[data[key] > 0] >= joints).any():
                f.errors.append(f"{where}: JOINTS{key[7:]} asks for joint {int(index[data[key] > 0].max())}, but the skin has {joints}.")


def _rest(f, node, prims):
    """Share of edges the skin stretches or crushes threefold in the pose the file rests in."""
    skin = f.skins[node["skin"]]
    joints, inverse = skin.get("joints") or [], f.read(skin.get("inverseBindMatrices"))
    if inverse is None or len(inverse) < len(joints) or not _finite(inverse):
        return 0.
    bone = np.stack([f.worlds[j] for j in joints]) @ np.asarray(inverse[:len(joints)], float).reshape(-1, 4, 4).transpose(0, 2, 1)
    before, after = [], []
    for data, faces in prims:
        if "JOINTS_0" not in data or "WEIGHTS_0" not in data or (data["JOINTS_0"] >= len(joints)).any():
            continue
        faces = faces[::max(1, len(faces) // 20000)]
        used, tri = np.unique(faces, return_inverse=True)
        pos = np.c_[data["POSITION"][used].astype(float), np.ones(len(used))]
        weight = data["WEIGHTS_0"][used].astype(float)
        moved = np.einsum("ij,ijkl,il->ik", weight, bone[data["JOINTS_0"][used].astype(int)], pos)[:, :3]
        tri = tri.reshape(-1, 3)
        for old, new in ((pos[:, :3], before), (moved, after)):
            new.append(np.linalg.norm(old[tri] - old[np.roll(tri, 1, axis=1)], axis=2).ravel())
    if not before:
        return 0.
    before, after = np.concatenate(before), np.concatenate(after)
    ratio = after[before > 0] / before[before > 0]
    ratio /= max(np.median(ratio), 1e-9)
    return float(np.mean((ratio > 3) | (ratio < 1 / 3)))


def _skins(f, readable, pieces):
    for m, nodes in f.placed.items():
        bound = [f.nodes[n] for n in nodes if "skin" in f.nodes[n]]
        weighted = any("JOINTS_0" in d for _, d in readable.get(m, ()))
        if weighted and not bound:
            f.warnings.append(f"meshes[{m}] has skin weights, but no skin is attached to it. It will not follow the bones.")
        if bound and readable.get(m) and not weighted and all("JOINTS_0" not in p["attributes"] for p in f.meshes[m]["primitives"]):
            f.warnings.append(f"meshes[{m}] is attached to a skin, but has no weights. It will not follow the bones.")
        if bound:
            faulty = len(f.errors)
            _skin(f, bound[0], readable.get(m, ()))
            if len(f.errors) == faulty and type(bound[0]["skin"]) is int and (share := _rest(f, bound[0], pieces.get(m, ()))) > .05:
                f.warnings.append(f"meshes[{m}]: the skin distorts {share:.0%} of the mesh even at rest. Joints and bind matrices "
                                  "do not belong together, or are in a different order. Export the skin again.")
    for i, skin in enumerate(f.skins):
        inverse = f.read(skin.get("inverseBindMatrices"))
        joints = [j for j in skin.get("joints") or () if type(j) is int and 0 <= j < len(f.nodes)]
        if inverse is None or len(inverse) < len(joints):
            continue
        if not _finite(inverse):
            f.errors.append(f"skins[{i}]: the bind matrices contain NaN or infinite values.")


def _spike(keys):
    """A key turned far from both neighbours that nearly agree with each other."""
    q = keys / np.maximum(np.linalg.norm(keys, axis=1, keepdims=True), 1e-9)
    if len(q) < 4:
        return None
    step = np.abs(np.einsum("ij,ij->i", q[:-1], q[1:]))
    over = np.abs(np.einsum("ij,ij->i", q[:-2], q[2:]))
    bad = np.flatnonzero((step[:-1] < TURN) & (step[1:] < TURN) & (over > np.cos(np.radians(15) / 2)))
    usual = np.median(step)
    return int(bad[0]) + 1 if len(bad) == 1 and usual > np.cos(np.radians(15) / 2) else None


def _leap(keys, reach):
    """A key far from both neighbours, measured against all other movement and the length of the bones."""
    if len(keys) < 5:
        return None
    step = np.linalg.norm(np.diff(keys, axis=0), axis=1)
    at = int(np.argmax(np.minimum(step[:-1], step[1:]))) + 1
    others = np.delete(keys, at, axis=0)
    away = min(step[at - 1], step[at])
    return at if away > 5 * np.linalg.norm(np.ptp(others, axis=0)) and away > reach / 2 else None


def _animations(f):
    reach = max((float(np.linalg.norm(n["translation"])) for n in f.nodes if "translation" in n), default=0.) or 1.
    still, moving = [], False
    for a, anim in enumerate(f.animations):
        name = f"Animation {anim.get('name') or a!r}"
        moves, known, slow, broken, long, spikes, ends = False, False, False, 0, 0, [], set()
        for channel in anim.get("channels", ()):
            target, samplers = channel.get("target") or {}, anim.get("samplers", ())
            path, node = target.get("path"), target.get("node")
            if type(channel.get("sampler")) is not int or not 0 <= channel["sampler"] < len(samplers):
                continue
            sampler = samplers[channel["sampler"]]
            if type(node) is int and 0 <= node < len(f.nodes) and path in ("translation", "rotation", "scale") and "matrix" in f.nodes[node]:
                f.errors.append(f"{name} moves nodes[{node}], which holds a fixed matrix. Engines ignore one of the two.")
            times, keys = f.read(sampler.get("input")), f.read(sampler.get("output"))
            if times is not None and len(times):
                slow = slow or len(times) >= 10 and float(np.median(np.diff(times))) > 5
                ends |= {float(times[0]), float(times[-1])}
            if keys is None or path not in ("translation", "rotation", "scale", "weights"):
                moves = moves or keys is None or path == "pointer"
                continue
            known = True
            if not _finite(keys):
                broken += 1
                continue
            cubic = sampler.get("interpolation") == "CUBICSPLINE"
            keys = np.asarray(keys, np.float64)
            if cubic and len(keys) % 3 == 0:
                keys = keys.reshape(-1, 3, *keys.shape[1:])[:, 1]
            if path == "weights":
                count = len(times) if times is not None else 1
                keys = keys.reshape(count, -1) if count and keys.size % count == 0 else keys.reshape(-1, 1)
            moves = moves or bool(np.ptp(keys, axis=0).max(initial=0) > 1e-5)
            if path == "rotation" and keys.ndim == 2 and keys.shape[1] == 4:
                long += bool((np.abs(np.linalg.norm(keys, axis=1) - 1) > .02).any())
            find_jump = {"rotation": _spike, "translation": lambda k: _leap(k, reach)}.get(path)
            if find_jump and keys.ndim == 2 and sampler.get("interpolation") != "STEP" and (at := find_jump(keys)) is not None:
                spikes.append((node, at))
        if broken:
            f.errors.append(f"{name} contains NaN or infinite values on {broken} channel(s).")
        if long:
            f.warnings.append(f"{name}: rotations on {long} channel(s) do not have length 1. Engines turn them differently.")
        if ends and max(ends) <= min(ends):
            still.append(f"{name} has no length, all its keys lie at one time.")
            moves = False
        elif known and not moves and not broken:
            still.append(f"{name} does not move anything, every key holds the same value.")
        moving = moving or moves
        if slow:
            f.warnings.append(f"{name} lasts {max(ends) - min(ends):.0f} s with keys seconds apart. glTF counts in seconds, not milliseconds or frames.")
        if spikes:
            node, at = spikes[0]
            f.warnings.append(f"{name}: {len(spikes)} joint(s) jump away for a single key, first {f.nodes[node].get('name') or node!r} at key {at}.")
    if still and not moving:   # beside clips that move, a still clip is a held pose
        f.warnings.append(still[0])


def _torn(pos, faces):
    """Many small holes, or borders that meet in knots. A surface left open on purpose has few and long borders."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from mesh_quality import weld_labels
    label = weld_labels(pos)
    tri = label[faces]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    keys, counts = np.unique(edges[:, 0].astype(np.int64) << 32 | edges[:, 1], return_counts=True)
    border = keys[counts == 1]
    if len(border) < 60:
        return False
    ends = np.concatenate([border >> 32, border & 0xffffffff])
    knots = int(np.count_nonzero(np.bincount(ends) > 2))
    a, b, count = border >> 32, border & 0xffffffff, int(label.max()) + 1
    links = coo_matrix((np.ones(len(a), np.int8), (a, b)), (count, count))
    _, root = connected_components(links, directed=False)
    size = np.bincount(root[a], minlength=len(root))
    # The rim of a leaf or card is as short as a hole, but all its faces touch it.
    inside = np.zeros(len(root), bool)
    inside[tri] = True
    inside[ends] = False
    beyond = np.zeros(len(root), bool)
    for near, far in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        beyond[root[tri[inside[tri[:, far]], near]]] = True
    small = int(np.count_nonzero((size > 0) & (size <= 6) & beyond))
    return small > 1000 or knots > max(60, len(tri) * .005)


def _meshes(f, slots, codes, topology):
    from glbcheck import _triangle_indices
    opened, codes = "MESH_TORN" in codes, codes - {"MESH_TORN"}
    readable, volume, pieces = {}, {}, {}
    for m, where, prim in f.primitives():
        attrs = prim["attributes"]
        if not f.valid[attrs["POSITION"]]:
            continue
        data = _attributes(f, where, prim, f.accessors[attrs["POSITION"]]["count"])
        readable.setdefault(m, []).append((where, data))
        used = {f"TEXCOORD_{s.get('texCoord', 0)}" for _, s in slots.get(prim.get("material"), ())}
        missing = sorted(u for u in used - set(attrs) if u != "TEXCOORD_0")   # the inspector reports set 0
        if missing:
            f.errors.append(f"{where}: its material reads {', '.join(missing)}, which the mesh does not have.")
        if "POSITION" not in data or not len(data["POSITION"]):
            continue
        _bounds(f, where, prim, data["POSITION"])
        index = f.read(prim["indices"]) if "indices" in prim else np.arange(len(data["POSITION"]))
        if prim.get("mode", 4) not in (4, 5, 6) or index is None or not len(index) or int(index.max()) >= len(data["POSITION"]):
            continue
        faces = _triangle_indices(prim.get("mode", 4), index)
        if not len(faces):
            continue
        volume[m] = volume.get(m, 0.) + _shape(f, where, data, faces, used)
        pieces.setdefault(m, []).append((data, faces))
    for m, parts in pieces.items():
        parts = [(d["POSITION"], x) for d, x in parts]
        start = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
        pos, faces = np.concatenate([p for p, _ in parts]), np.concatenate([x + s for (_, x), s in zip(parts, start)])
        if opened and _torn(pos, faces):
            codes.add("MESH_TORN")
            f.warnings.append(f"meshes[{m}] is torn: many small holes or loose edges. `meshfix` closes it.")
        if "NORMAL" not in f.meshes[m]["primitives"][0]["attributes"]:
            from mesh_quality import topology_summary
            shape = topology_summary(pos, faces)
            if not shape["open_edges"] and not shape["winding_conflicts"] and volume[m] < 0:
                f.warnings.append(f"meshes[{m}] is inside out: its faces point inward.")
    painted = {where for _, where, p in f.primitives() if slots.get(p.get("material"))}
    if painted and painted <= f.plain:   # single parts often take one colour of a palette
        f.warnings.append("All UVs lie on one point, so the texture shows as a single colour. Unwrap the mesh again.")
    if opened and "MESH_TORN" not in codes:
        codes.add("MESH_OPEN")
    if topology["winding_conflicts"] > .02 * topology["triangles"] and any("NORMAL" not in p["attributes"] for _, _, p in f.primitives()):
        f.warnings.append("Neighbouring faces point opposite ways, so parts of the surface vanish or shade wrongly. `meshfix` turns them.")
    return readable, pieces, codes


def find(doc, sections, valid, buffers, matrices, parents, bounds, codes, topology):
    """Look at a file whose container, indices and nodes the inspector already accepted.

    Returns errors, warnings and the mesh codes, with MESH_OPEN in place of MESH_TORN where the surface merely ends somewhere.
    """
    f = _File(doc, sections, valid, buffers, matrices, parents)
    needed = [x for x in doc.get("extensionsRequired", ()) if x not in KNOWN and not x.startswith("KHR_")]
    if needed:
        f.warnings.append(f"The file cannot be opened without {', '.join(needed)}, which few engines know.")
    _scene(f)
    _size(f, bounds)
    slots = _materials(f, _pictures(f))
    readable, pieces, codes = _meshes(f, slots, set(codes), topology)
    _skins(f, readable, pieces)
    _animations(f)
    return f.errors, f.warnings, codes
