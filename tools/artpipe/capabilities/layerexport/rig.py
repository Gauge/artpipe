"""Bones for bends with a joint and baked deforms for other motion, for Spine 4.2, DragonBones 5.5 and a Live2D sidecar."""

import json

import numpy as np

import layer_motion
import layer_tree

FPS = 32
KEYS = 33
SWING = 15               # degrees both ways of the clip of a bone


def _write(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def _flat(xy):
    return np.round(xy, 4).ravel().tolist()


def _clip_grid(group, box, extent):
    """Clip a common grid to a sprite rectangle, retaining shared triangles at cuts."""
    rest, _, triangles = layer_motion.bend_grid(group, extent)
    low, high = np.asarray(box[:2]), np.asarray(box[2:])
    mesh, weights, indices, lookup = [], [], [], {}
    for tri in triangles.reshape(-1, 3):
        corners = rest[tri]
        if np.any(corners.max(axis=0) < low) or np.any(corners.min(axis=0) > high):
            continue
        poly = list(np.eye(3))
        for axis, edge, sign in ((0, low[0], 1), (1, low[1], 1), (0, high[0], -1), (1, high[1], -1)):
            if not poly:
                break
            clipped = []
            prev = poly[-1]
            last = sign * (prev @ corners[:, axis] - edge)
            for cur in poly:
                at = sign * (cur @ corners[:, axis] - edge)
                if (at >= 0) != (last >= 0):
                    clipped.append(prev + last / (last - at) * (cur - prev))
                if at >= 0:
                    clipped.append(cur)
                prev, last = cur, at
            poly = clipped
        if len(poly) < 3:
            continue
        cell = []
        for weight in poly:
            p = weight @ corners
            key = tuple(np.round(p, 5))
            if key not in lookup:
                lookup[key] = len(mesh)
                mesh.append(p)
                weights.append((tri, weight))
            cell.append(lookup[key])
        for k in range(1, len(cell) - 1):
            face = (cell[0], cell[k], cell[k + 1])
            if len(set(face)) == 3:
                indices.extend(face)
    xy = np.asarray(mesh)
    x, y = xy.T
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    distance = np.select([np.isclose(y, top), np.isclose(x, right), np.isclose(y, bottom), np.isclose(x, left)],
                         [x - left, w + y - top, w + h + right - x, 2 * w + h + bottom - y], default=np.inf)
    order = np.argsort(distance, kind="stable")
    remap = np.empty(len(xy), dtype=int)
    remap[order] = np.arange(len(xy))
    return xy[order], rest, [weights[i] for i in order], remap[indices].tolist(), int(np.isfinite(distance).sum())


def _bones(tree):
    """{name: {parent, at, range, row}} in the order of the tree, parents first: one bone for each part that bends at a joint of its own, as a
    lifted arm does. What lies past the bend turns about the middle of its line, so the bone stands there."""
    rows, groups = layer_tree.row_map(tree), layer_motion.bend_members(tree)
    found = [name for name, row in rows.items() if name not in groups and row.get("joint") and (row.get("motion") or {}).get("kind") == "bend"]
    chains = {name: [row["name"] for row in layer_motion.motion_chain(tree, name, rows, groups) if row["name"] in found] for name in found}
    bones = {}
    for name in sorted(found, key=lambda name: len(chains[name])):
        line, (low, high) = np.asarray(rows[name]["motion"]["line"], float), rows[name]["motion"]["range"]
        steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
        way = np.r_[0, np.cumsum(steps)]
        bones[name] = {"parent": (chains[name][1:] or ["root"])[0], "row": rows[name], "range": [max(low, -SWING), min(high, SWING)],
                       "at": np.array([np.interp(way[-1] / 2, way, line[:, k]) for k in (0, 1)])}
    return bones


def _meshes(tree, parts, bones):
    groups = layer_motion.bend_members(tree)
    boxes = layer_motion.bend_boxes(groups, {part["name"]: part for part in parts})
    rows = layer_tree.row_map(tree)
    movers = {}
    result = {}
    for part in parts:
        name = part["name"]
        if name not in rows:
            continue
        chain = layer_motion.motion_chain(tree, name, rows, groups)
        motions = [row for row in chain if row["name"] in groups
                   or ((row.get("motion") or {}).get("kind") in {"turn", "swing", "slide", "scale_from"}
                       and not row["motion"].get("plane"))]
        held = [] if part.get("seen_of") else [row["name"] for row in chain if row["name"] in bones]
        if not motions and not held:
            continue
        movers.update((row["name"], row["motion"]["range"]) for row in motions)
        group = next((groups[row["name"]] for row in motions if row["name"] in groups), None)
        x, y, w, h = (part[k] for k in ("x", "y", "width", "height"))
        rect = (x, y, x + w, y + h)
        if held and not group:
            motion = bones[held[0]]["row"]["motion"]
            group = {"zone": [motion["line"][0], motion["line"][-1]], "pivot": motion["line"][0], "beyond": motion.get("beyond") or len(motion["line"]) > 2}
            xy, grid, weights, triangles, hull = _clip_grid(group, rect, rect)
        elif group:
            xy, grid, weights, triangles, hull = _clip_grid(group, rect, boxes[group["driver"]] if name in groups else rect)
        else:
            xy = grid = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=float)
            triangles, hull = [0, 2, 1, 0, 3, 2], 4
            weights = [(np.array([i]), np.array([1.])) for i in range(4)]
        skin, left = [], np.ones(len(xy))
        for bone, inner in zip(held[::-1], [*held[::-1][1:], None]):
            share = layer_motion.bend_share(bones[bone]["row"], xy)
            if not skin:
                skin.append(("root", 1 - share))
            left = left * share
            skin.append((bone, left * (1 - layer_motion.bend_share(bones[inner]["row"], xy)) if inner else left))
        result[name] = {"xy": xy, "skin": skin, "grid": grid, "tri": triangles, "hull": hull,
                        "drivers": {row["name"] for row in motions},
                        "uv": _flat(np.clip((xy - [x, y]) / [w, h], 0, 1)),
                        "indices": np.asarray([ids for ids, _ in weights]),
                        "weights": np.asarray([weight for _, weight in weights])}
    return result, movers


def _left_out(tree, parts, movers):
    """Motions of the exported parts that these rigs do not carry, in plain words."""
    rows, groups = layer_tree.row_map(tree), layer_motion.bend_members(tree)
    out = {}
    for part in parts:
        for row in layer_motion.motion_chain(tree, part["name"], rows, groups) if part["name"] in rows else ():
            motion = row.get("motion") or {}
            if motion and row["name"] not in movers:
                out[row["name"]] = (f"{motion['kind']} is seen at an angle" if motion.get("plane") else
                                    "a bend needs a joint or an entry in bend_groups" if motion["kind"] == "bend" else
                                    f"{motion['kind']} has no counterpart in this export") + "; the part rests here"
    for part in parts:
        row = rows.get(part["name"], {})
        if row.get("clip_to"):
            prefix = out.get(part["name"])
            notice = f"clip_to {row['clip_to']!r} is only in the Artpipe sidecar"
            out[part["name"]] = f"{prefix}; {notice}" if prefix else notice
    return out


def _rest_seconds(bounds):
    if bounds[0] < 0 < bounds[1]:
        # Keep the uniform clock for DragonBones. Rest is either an exact key
        # or an interpolated pose when its angle falls between two keys.
        return -bounds[0] / (bounds[1] - bounds[0])
    return 0 if bounds[0] == 0 else 1 if bounds[1] == 0 else None


def _skin(mesh, order):
    """For each vertex [(index of the bone, weight), ...]"""
    return [[(order.index(bone), round(float(weight[i]), 4)) for bone, weight in mesh["skin"] if weight[i] > 1e-4] for i in range(len(mesh["xy"]))]


def _clips(tree, meshes, movers):
    for driver, bounds in movers.items():
        # One second spans the configured range. Scrub to the rest key at value zero.
        samples = np.linspace(*bounds, KEYS).tolist()
        offsets = {}
        for name, mesh in meshes.items():
            if driver not in mesh["drivers"]:
                continue
            xy, grid = mesh["xy"], mesh["grid"]
            offsets[name] = [
                np.einsum("nki,nk->ni", layer_motion.points(tree, name, {driver: angle}, grid)[mesh["indices"]],
                          mesh["weights"]) - xy
                for angle in samples
            ]
        yield driver, {"range": bounds, "rest_seconds": _rest_seconds(bounds), "offsets": offsets}


def _beside(bone, bones):
    """Where `bone` stands, seen from its parent"""
    return bone["at"] - (bones[bone["parent"]]["at"] if bone["parent"] in bones else 0)


def _spine(dest, source, parts, meshes, clips, bones):
    root = {"skeleton": {"spine": "4.2.0", "images": "../parts_export/"},
            "bones": [{"name": "root"}, *({"name": name, "parent": bone["parent"], **dict(zip("xy", _flat(_beside(bone, bones) * [1, -1])))}
                                         for name, bone in bones.items())], "slots": [], "skins": [], "animations": {}}
    attachments, order, stands = {}, ["root", *bones], np.array([[0, 0], *(bone["at"] for bone in bones.values())])
    for part in parts:
        name, x, y, w, h = (part[k] for k in ("name", "x", "y", "width", "height"))
        slot = {"name": name, "bone": "root", "attachment": name}
        blend = {"add": "additive", "multiply": "multiply", "screen": "screen"}.get(part["blend"])
        if blend:
            slot["blend"] = blend
        if part["opacity"] != 1:
            slot["color"] = f"ffffff{round(part['opacity'] * 255):02x}"
        root["slots"].append(slot)
        entry = {"path": str(part["image"]).removesuffix(".png"), "width": w, "height": h}
        if name in meshes:
            mesh = meshes[name]
            entry.update(type="mesh", uvs=mesh["uv"], triangles=mesh["tri"], hull=mesh["hull"],
                         vertices=_flat(mesh["xy"] * [1, -1]))
            if mesh["skin"]:
                entry["vertices"] = [v for xy, held in zip(mesh["xy"], _skin(mesh, order))
                                     for v in (len(held), *(v for k, weight in held for v in (k, *_flat((xy - stands[k]) * [1, -1]), weight)))]
        else:
            entry.update(x=x + w / 2, y=-(y + h / 2))
        attachments[name] = {name: entry}
    root["skins"].append({"name": "default", "attachments": attachments})
    for name, bone in bones.items():
        low, high = bone["range"]
        root["animations"][name] = {"bones": {name: {"rotate": [{"time": 0, "value": -low}, {"time": 1, "value": -high}]}},
                                    "slots": {rest: {"attachment": [{"time": 0, "name": None}]} for rest in _only_at_rest(parts)}}
    for driver, clip in clips.items():
        # A vertex held by several bones takes its offset once for each.
        held = {name: [len(row) for row in _skin(meshes[name], order)] if meshes[name]["skin"] else 1 for name in clip["offsets"]}
        deform = {name: {name: {"deform": [
            {"time": i / FPS, "vertices": _flat(np.repeat(offset * [1, -1], held[name], axis=0))} for i, offset in enumerate(offsets)
        ]}} for name, offsets in clip["offsets"].items()}
        root["animations"][driver] = {"attachments": {"default": deform}}
    _write(dest / "skeleton.json", root)
    width, height, regions = _atlas(dest, source, parts)
    page = ["texture.png", f"size: {width},{height}", "filter: Linear,Linear", "pma: false"]
    for part, region in zip(parts, regions):
        page.extend([str(part["image"]).removesuffix(".png"),
                     "bounds: {x},{y},{width},{height}".format(**region)])
    (dest / "texture.atlas").write_text("\n".join(page) + "\n", encoding="utf-8")


def _only_at_rest(parts):
    return [part["name"] for part in parts if part.get("seen_of")]


def _atlas(dest, source, parts):
    from PIL import Image

    limit = max(2048, max((p["width"] + 2 for p in parts), default=2))
    x = y = 1
    row_height = width = 0
    regions = []
    for part in parts:
        w, h = part["width"], part["height"]
        if x + w + 1 > limit:
            x, y, row_height = 1, y + row_height + 2, 0
        regions.append({"name": part["name"], "x": x, "y": y, "width": w, "height": h})
        x += w + 2
        width, row_height = max(width, x), max(row_height, h)
    atlas = Image.new("RGBA", (max(width, 1), y + row_height + 1))
    for part, region in zip(parts, regions):
        with Image.open(source / part["image"]) as image:
            atlas.paste(image, (region["x"], region["y"]))
    atlas.save(dest / "texture.png")
    return atlas.width, atlas.height, regions


def _dragonbones(dest, source, parts, meshes, clips, bones):
    armature = {"name": "artpipe", "type": "Armature", "frameRate": FPS,
                "bone": [{"name": "root"}, *({"name": name, "parent": bone["parent"], "transform": dict(zip("xy", _flat(_beside(bone, bones))))}
                                            for name, bone in bones.items())], "slot": [], "skin": [], "animation": []}
    skin = {"name": "default", "slot": []}
    armature["skin"].append(skin)
    order = ["root", *bones]
    for part in parts:
        name, x, y, w, h = (part[k] for k in ("name", "x", "y", "width", "height"))
        slot = {"name": name, "parent": "root"}
        if part["blend"] in {"add", "multiply", "screen"}:
            slot["blendMode"] = part["blend"]
        if part["opacity"] != 1:
            slot["color"] = {"aM": part["opacity"] * 100}
        armature["slot"].append(slot)
        display = {"name": name, "path": name, "type": "image", "transform": {"x": x + w / 2, "y": y + h / 2}}
        if name in meshes:
            mesh = meshes[name]
            display = {"name": name, "path": name, "type": "mesh", "vertices": _flat(mesh["xy"]),
                       "uvs": mesh["uv"], "triangles": mesh["tri"]}
            if mesh["skin"]:
                display.update(slotPose=[1, 0, 0, 1, 0, 0],
                               bonePose=[v for name, _ in mesh["skin"] for v in (order.index(name), 1, 0, 0, 1, *(_flat(bones[name]["at"]) if name in bones else (0, 0)))],
                               weights=[v for held in _skin(mesh, order) for v in (len(held), *(v for one in held for v in one))])
        skin["slot"].append({"name": name, "display": [display]})
    for name, bone in bones.items():
        low, high = bone["range"]
        armature["animation"].append({"name": name, "duration": KEYS, "playTimes": 1, "bone": [{"name": name, "rotateFrame": [
            {"duration": KEYS - 1, "tweenEasing": 0, "rotate": low}, {"duration": 1, "rotate": high}]}],
            "slot": [{"name": rest, "displayFrame": [{"duration": KEYS, "value": -1}]} for rest in _only_at_rest(parts)]})
    for driver, clip in clips.items():
        timelines = [{"skin": "default", "slot": name, "name": name, "frame": [
            {"duration": 1, "tweenEasing": 0, "vertices": _flat(offset)} for offset in offsets
        ]} for name, offsets in clip["offsets"].items()]
        armature["animation"].append({"name": driver, "duration": KEYS, "playTimes": 1, "ffd": timelines})
    _write(dest / "skeleton.json", {"version": "5.5", "compatibleVersion": "5.5", "name": "artpipe",
                                    "frameRate": FPS, "armature": [armature]})
    width, height, regions = _atlas(dest, source, parts)
    _write(dest / "texture.json", {"name": "artpipe", "imagePath": "texture.png",
                                  "width": width, "height": height, "SubTexture": regions})


def write(tree, dest, parts_path, formats):
    """Write requested packages. The setup pose retains each painted part."""
    doc = json.loads(parts_path.read_text(encoding="utf-8"))
    parts = [part for part in doc["parts"] if part["visible"] and part["opacity"] > 0]
    tree = tree or {}
    bones = _bones(tree) if tree else {}
    meshes, movers = _meshes(tree, parts, bones)
    clips = dict(_clips(tree, meshes, movers))
    left_out = _left_out(tree, parts, movers | bones)
    index = {name: {key: value for key, value in clip.items() if key != "offsets"} for name, clip in clips.items()}
    swings = {name: {"range": bone["range"], "rest_seconds": _rest_seconds(bone["range"]), "bone": name} for name, bone in bones.items()}
    paths = {}
    for kind, writer in (("spine", _spine), ("dragonbones", _dragonbones)):
        if kind not in formats:
            continue
        folder = dest / kind
        folder.mkdir(exist_ok=True)
        writer(folder, parts_path.parent, parts, meshes, clips, bones)
        _write(folder / "bend-parameters.json", {"fps": FPS, "last_key_seconds": 1, "drivers": index | swings,
                                                    "left_out": left_out})
        paths[kind] = f"{kind}/skeleton.json"
    if "psd" in formats and tree.get("bend_groups"):
        _write(dest / "live2d.bends.json", {"schema": "artpipe.live2d-bends/1", "canvas": doc["canvas"],
               "groups": tree["bend_groups"], "drivers": index, "fps": FPS,
               "parts": {name: {"vertices": _flat(mesh["xy"]), "uvs": mesh["uv"], "triangles": mesh["tri"],
                                "offsets": {driver: [_flat(v) for v in clip["offsets"][name]]
                                            for driver, clip in clips.items() if name in clip["offsets"]}}
                         for name, mesh in meshes.items() if mesh["drivers"]}})
        paths["live2d_bends"] = "live2d.bends.json"
    return paths, left_out
