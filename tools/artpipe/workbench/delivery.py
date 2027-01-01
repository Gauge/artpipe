"""Reduce, bake, compare or deliver levels of a named-part GLB."""
import argparse
from copy import deepcopy
from fnmatch import fnmatchcase
from functools import partial
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

from glbcheck import _parse_glb_container, _inspect
from refbrief import sha256
from spatial import GLBuffer, write_json
from workbench import closed, delivery_review as review
from workbench.part_edit_scene import fitted_tangent, texture_fields
from workbench.posed import Model, scene_clips, scene_nodes
from workbench.sight import from_glb


def parse(path):
    doc, data, _ = _parse_glb_container(path)
    return doc, data


def input_glb(path):
    try:
        parsed = _parse_glb_container(path)
        _, errors = _inspect(path, allow_open=True, check_quality=False, parsed=parsed, measure_topology=False)
    except (ValueError, IndexError, KeyError, OverflowError, RecursionError, TypeError) as error:
        raise ValueError(f"{path.name}: invalid GLB structure ({error})") from error
    if errors:
        raise ValueError(f"{path.name}: {' '.join(errors[:3])}")
    doc, _, _ = parsed
    if doc.get("skins") or any(p.get("targets") for m in doc.get("meshes", []) for p in m["primitives"]):
        raise ValueError(f"{path.name} contains skins or morph targets. Supply a rigid mesh")
    unsupported = {"KHR_draco_mesh_compression", "EXT_meshopt_compression", "EXT_mesh_gpu_instancing",
                   "KHR_animation_pointer", "KHR_materials_variants", "KHR_texture_basisu"}
    if unsupported.intersection(doc.get("extensionsUsed", []) + doc.get("extensionsRequired", [])):
        raise ValueError(f"{path.name} uses unsupported compression, variants, instancing or animation pointers")
    if any("uri" in row for key in ("images", "buffers") for row in doc.get(key, [])):
        raise ValueError(f"Embed all images and buffers in {path.name}")
    if any("sparse" in accessor for accessor in doc.get("accessors", [])):
        raise ValueError(f"Expand sparse accessors in {path.name} before delivery")
    if (len(doc.get("scenes", [])) != 1 or doc.get("scene", 0) != 0
            or any(n.get("extensions") for n in doc.get("nodes", []))):
        raise ValueError(f"{path.name} needs one scene with plain transform and mesh nodes")
    roots = doc["scenes"][0].get("nodes", [])
    active = scene_nodes(doc)
    children = {child for i in active for child in doc["nodes"][i].get("children", [])}
    if len(set(roots)) != len(roots) or children.intersection(roots):
        raise ValueError(f"{path.name}: scenes[0].nodes must list distinct roots of the scene")
    for i in active:
        if doc["nodes"][i].get("rotation") == [0, 0, 0, 0]:
            raise ValueError(f"{path.name}: nodes[{i}].rotation is a zero quaternion")
    names = [node.get("name") for i in active if "mesh" in (node := doc["nodes"][i])]
    if not names or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise ValueError(f"Name every mesh node uniquely in {path.name}")
    for i, mesh in enumerate(doc["meshes"]):
        for j, prim in enumerate(mesh["primitives"]):
            if prim.get("mode", 4) != 4:
                raise ValueError(f"Triangulate every mesh in {path.name}")
            used = [prim["attributes"]["POSITION"]]
            if "indices" in prim:
                used.append(prim["indices"])
            for index in used:
                if type(index) is not int or "bufferView" not in doc["accessors"][index]:
                    raise ValueError(f"{path.name}: meshes[{i}].primitives[{j}] requires stored positions and indices")
    return doc, names


def compact_scene(doc):
    ids = scene_nodes(doc)
    index = {old: new for new, old in enumerate(ids)}
    doc["nodes"] = [doc["nodes"][old] for old in ids]
    for node in doc["nodes"]:
        if "children" in node:
            node["children"] = [index[i] for i in node["children"]]
    scene = doc["scenes"][doc.get("scene", 0)]
    scene["nodes"] = [index[i] for i in scene["nodes"]]
    clips = []
    for clip, channels in scene_clips(doc, index):
        samplers = sorted({row["sampler"] for row in channels})
        sampler_indices = {old: new for new, old in enumerate(samplers)}
        for row in channels:
            row["target"]["node"] = index[row["target"]["node"]]
            row["sampler"] = sampler_indices[row["sampler"]]
        clips.append({**clip, "channels": channels, "samplers": [clip["samplers"][i] for i in samplers]})
    if clips:
        doc["animations"] = clips
    else:
        doc.pop("animations", None)
    return ids


def node_alias(index):
    return f"delivery_node_{index:06d}"


def material_alias(index):
    return f"delivery_material_{index:06d}"


def stage_files(inputs, dest, *, preserve_materials=False):
    names, aliases = {}, {}
    for key, path in inputs.items():
        filename = key + path.suffix
        names[key] = staged = f"/in/{filename}"
        doc, data = parse(path)
        doc.pop("animations", None)
        ids = compact_scene(doc)
        if preserve_materials:
            for i, material in enumerate(doc.get("materials", [])):
                material["name"] = material_alias(i)
        aliases[staged] = {}
        for i, node in zip(ids, doc["nodes"], strict=True):
            if "mesh" in node:
                aliases[staged][node["name"]] = node_alias(i)
            node["name"] = node_alias(i)
        buffer = GLBuffer()
        buffer.data = bytearray(data)
        buffer.views = doc["bufferViews"]
        buffer.write(dest / filename, doc)
    return names, aliases


def blender(out, script, job, inputs, threads, *, preserve_materials=False):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".delivery-in-", dir=out.parent) as temp:
        names, aliases = stage_files(inputs, Path(temp), preserve_materials=preserve_materials)
        request = job(names)
        request["aliases"] = aliases
        write_json(out / "request.json", request)
        helper = out / "projection.py" if script == "delivery_mesh.py" else None
        if helper is not None:
            shutil.copyfile(Path(__file__).resolve().parents[1] / "projection.py", helper)
        try:
            done = closed.run("blender", closed.INSIDE / script, out, inputs=temp,
                              seconds=None, memory=10000, threads=threads, disk=8192)
        finally:
            if helper is not None:
                helper.unlink(missing_ok=True)
    if not done["ok"]:
        raise ValueError(f"{done['error']['what']} (see {out / closed.LOG})")
    return {k: done[k] for k in ("seconds", "peak_mib")}


def fill_tangents(model, buffer):
    """Repair zero tangents from Blender's exporter using the incident UV triangles."""
    fixed = 0
    for mesh in model.doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "TANGENT" not in attrs:
                continue
            tangent = model.read(attrs["TANGENT"])
            bad = np.flatnonzero(~np.isclose(np.linalg.norm(tangent[:, :3], axis=1), 1, atol=3e-4))
            if not len(bad):
                continue
            points = model.read(attrs["POSITION"])
            uv = model.read(attrs["TEXCOORD_0"])
            normals = model.read(attrs["NORMAL"])
            faces = (model.read(prim["indices"]).reshape(-1, 3) if "indices" in prim
                     else np.arange(len(points)).reshape(-1, 3))
            acc = model.doc["accessors"][attrs["TANGENT"]]
            view = model.doc["bufferViews"][acc["bufferView"]]
            start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            target = np.ndarray(tangent.shape, "<f4", buffer=buffer.data, offset=start,
                                strides=(view.get("byteStride", 16), 4))
            for vertex in bad:
                normal = normals[vertex]
                incident = faces[(faces == vertex).any(axis=1)]
                corners = points[incident]
                edges = corners[:, 1:] - corners[:, :1]
                delta = uv[incident][:, 1:] - uv[incident][:, :1]
                valid = abs(np.linalg.det(delta)) > 1e-12
                along, sign = np.eye(3)[np.argmin(abs(normal))], tangent[vertex, 3]
                if valid.any():
                    edges, delta = edges[valid], delta[valid]
                    best = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1).argmax()
                    u, v = np.linalg.solve(delta[best], edges[best])
                    if np.linalg.norm(np.cross(normal, u)) > 1e-8:
                        along, sign = u, float(np.dot(np.cross(normal, u), v))
                target[vertex] = fitted_tangent(np.r_[along, sign], normal)
            fixed += len(bad)
    return fixed


def authored_materials(old, data, fresh, buffer):
    """Restore stable glTF material bindings and copy the authored image bytes."""
    materials = old.get("materials", [])
    by_alias = {material_alias(i): i for i in range(len(materials))}
    exported = fresh.get("materials", [])
    for mesh in fresh["meshes"]:
        for primitive in mesh["primitives"]:
            if "material" not in primitive:
                continue
            alias = exported[primitive["material"]].get("name")
            if alias not in by_alias:
                raise ValueError(f"Blender changed the material binding {alias!r}")
            index = primitive["material"] = by_alias[alias]
            for texture in texture_fields(materials[index]):
                transform = texture.get("extensions", {}).get("KHR_texture_transform", {})
                coord = transform.get("texCoord", texture.get("texCoord", 0))
                if f"TEXCOORD_{coord}" not in primitive["attributes"]:
                    raise ValueError(f"Blender lost texture coordinates for material {materials[index].get('name')!r}")

    for key in ("materials", "textures", "samplers", "images"):
        if key in old:
            fresh[key] = old[key]
        else:
            fresh.pop(key, None)

    # Blender's images are now unreferenced. Copy only the views needed by
    # its geometry and the original images, retaining their exact encoding.
    packed = GLBuffer()

    def move(refs, views, payload):
        indices = {}
        for ref in refs:
            index = ref["bufferView"]
            if index not in indices:
                view = views[index]
                start = view.get("byteOffset", 0)
                indices[index] = packed.append(payload[start:start + view["byteLength"]], view.get("target"))
                if "byteStride" in view:
                    packed.views[-1]["byteStride"] = view["byteStride"]
            ref["bufferView"] = indices[index]

    refs = [a for a in fresh["accessors"] if "bufferView" in a]
    for accessor in fresh["accessors"]:
        if "sparse" in accessor:
            refs.extend(accessor["sparse"][key] for key in ("indices", "values"))
    move(refs, buffer.views, buffer.data)
    move(fresh.get("images", []), old["bufferViews"], data)

    def extensions(value):
        if isinstance(value, dict):
            yield from value.get("extensions", {})
            for key, item in value.items():
                if key != "extras":
                    yield from extensions(item)
        elif isinstance(value, list):
            for item in value:
                yield from extensions(item)

    used = set(extensions(fresh))
    required = used.intersection(old.get("extensionsRequired", []) + fresh.get("extensionsRequired", []))
    for key, names in (("extensionsUsed", used), ("extensionsRequired", required)):
        if names:
            fresh[key] = sorted(names)
        else:
            fresh.pop(key, None)
    return packed


def keep_scene(source, generated, *, pivot_changed=False, staged_aliases=False, preserve_materials=False):
    """Keep the reachable node order, hierarchy, names, extras and rigid animation buffers."""
    old, data = parse(source)
    ids = compact_scene(old)
    fresh, payload = parse(generated)
    before, after = Model(source, scene_only=True), Model(generated, scene_only=True)
    pairs = [(i, node, node_alias(i) if staged_aliases else node.get("name"))
             for i, node in zip(ids, old["nodes"], strict=True)]
    by_name = {n.get("name"): (i, n) for i, n in enumerate(after.nodes) if i in after.active and "mesh" in n}
    if {name for _, node, name in pairs if "mesh" in node} != set(by_name):
        raise ValueError("Blender changed the set of mesh nodes")
    for i, node, name in pairs:
        if "mesh" in node:
            j, exported = by_name[name]
            if not pivot_changed and not np.allclose(before.rest[i], after.rest[j], atol=2e-6, rtol=1e-6):
                raise ValueError(f"Blender moved the frame of part {node['name']}")
            node["mesh"] = exported["mesh"]
    if pivot_changed:
        # A moved parent can change local transforms of children even when
        # their world frames stay in place.
        new_nodes = {node.get("name"): node for node in fresh["nodes"]}
        for _, node, name in pairs:
            other = new_nodes[name]
            for key in ("matrix", "translation", "rotation", "scale"):
                node.pop(key, None)
                if key in other:
                    node[key] = other[key]
    fresh["nodes"], fresh["scenes"] = old["nodes"], old["scenes"]
    fresh["scene"] = old.get("scene", 0)
    if "cameras" in old:
        fresh["cameras"] = old["cameras"]
    buffer = GLBuffer()
    buffer.data = bytearray(payload)
    buffer.views = fresh["bufferViews"]
    fixed_tangents = fill_tangents(after, buffer)
    if old.get("animations"):
        accessors, views = {}, {}
        for clip in old["animations"]:
            for sampler in clip["samplers"]:
                for key in ("input", "output"):
                    index = sampler[key]
                    if index not in accessors:
                        row = deepcopy(old["accessors"][index])
                        if "sparse" in row:
                            raise ValueError("Expand sparse animation channels before delivery")
                        if "bufferView" in row:
                            view = row["bufferView"]
                            if view not in views:
                                spec = old["bufferViews"][view]
                                start = spec.get("byteOffset", 0)
                                views[view] = buffer.append(data[start:start + spec["byteLength"]])
                                if "byteStride" in spec:
                                    buffer.views[-1]["byteStride"] = spec["byteStride"]
                            row["bufferView"] = views[view]
                        accessors[index] = len(fresh["accessors"])
                        fresh["accessors"].append(row)
                    sampler[key] = accessors[index]
        fresh["animations"] = old["animations"]
    if preserve_materials:
        buffer = authored_materials(old, data, fresh, buffer)
    fd, temp = tempfile.mkstemp(suffix=".glb", dir=generated.parent)
    os.close(fd)
    try:
        buffer.write(Path(temp), fresh)
        os.replace(temp, generated)
    finally:
        Path(temp).unlink(missing_ok=True)
    return fixed_tangents


def pivot_settings(path, source, names):
    if path is None:
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or any(
        n not in names or not isinstance(point, list) or len(point) != 3
        or any(not isinstance(x, (float, int)) or not math.isfinite(x) for x in point)
        for n, point in value.items()
    ):
        raise ValueError("The pivot file maps part names to [x, y, z] in Z-up millimetres")
    if value and any(scene_clips(source, set(scene_nodes(source)))):
        raise ValueError("Pivot overrides need a source with no active animation")
    return value


def reduce(model, budgets, out, *, keep=(), sharp=50, pivot=None, threads=1):
    src, names = input_glb(model)
    pivots = pivot_settings(pivot, src, names)
    if any(not any(fnmatchcase(n, p) for n in names) for p in keep):
        raise ValueError("--keep patterns must match named parts")
    if any(b < 1 for b in budgets) or not 0 < sharp < 180:
        raise ValueError("Use positive triangle budgets and a sharp angle in (0, 180)")
    runtime = blender(out, "delivery_mesh.py",
                      lambda paths: dict(action="reduce", model=paths["source"], names=names, budgets=budgets,
                                         keep=list(keep), sharp=sharp, pivot=pivots), {"source": model}, threads,
                      preserve_materials=True)
    paths = [out / f"lod{i}.glb" for i in range(len(budgets))]
    repairs = {}
    for path in paths:
        fixed = keep_scene(model, path, pivot_changed=bool(pivots), staged_aliases=True, preserve_materials=True)
        if fixed:
            repairs[str(path)] = fixed
    if repairs:
        runtime["repaired_tangent_vertices"] = repairs
    return paths, runtime


def pack_options(args):
    size = args.texture_size
    if not 32 <= size <= 4096 or not 1 <= args.padding <= size // 8:
        raise ValueError("Use a texture size in [32, 4096] and padding in [1, texture-size/8]")
    if not 1 < args.chart < 90:
        raise ValueError("Use a chart angle between 1 and 90 degrees")
    return dict(size=size, padding=args.padding, packing=args.packing, chart=args.chart)


def pack(model, out, options, threads):
    _, names = input_glb(model)
    runtime = blender(out, "delivery_mesh.py",
                      lambda inputs: dict(action="pack", model=inputs["source"], names=names, **options),
                      {"source": model}, threads)
    path = out / "model.glb"
    keep_scene(model, path, staged_aliases=True)
    sidecar = out / "uv.json"
    data = json.loads(sidecar.read_text())
    write_json(sidecar, {**data, "target_sha256": sha256(path)})
    return path, runtime


def bake_options(args):
    options = pack_options(args)
    recipe = json.loads(args.settings.read_text()) if args.settings else None
    if recipe is not None and (not isinstance(recipe, dict) or not isinstance(recipe.get("parts"), dict)):
        raise ValueError("A workbench finish recipe needs a parts table")
    if args.samples < 1:
        raise ValueError("Use a positive bake sample count")
    limits = {key: getattr(args, key) for key in ("max_miss_fraction", "max_fallback_fraction", "max_part_fallback_fraction")}
    if not all(0 <= value <= 1 for value in limits.values()):
        raise ValueError("Use projection limits between zero and one")
    for cage in (args.cage, args.appearance_cage):
        if cage is not None and (not math.isfinite(cage) or cage <= 0):
            raise ValueError("Use a positive projection cage in millimetres")
    if getattr(args, "packed", None):
        saved = json.loads(args.packed.read_text())
        try:
            records, padding, packing = saved["sets"], saved["padding"], saved["packing"]
            valid = packing in ("atlas", "part") and type(padding) is int and records and all(
                type(r["size"]) is int and 32 <= r["size"] <= 4096 and 1 <= padding <= r["size"] // 8
                and r.get("parts") and isinstance(r.get("set"), str) and Path(r["set"]).name == r["set"]
                and r["set"] not in (".", "..") for r in records)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("Supply uv.json produced by the pack command") from error
        if not valid:
            raise ValueError("Supply uv.json produced by the pack command")
        options.update(uv_plan=records, padding=padding, packing=packing, target_sha256=saved.get("target_sha256"))
    return dict(options, **limits, samples=args.samples, cage=args.cage, appearance_cage=args.appearance_cage, recipe=recipe)


def check_uv_plan(models, options):
    if options.get("uv_plan") is not None:
        if len(models) != 1 or options.get("target_sha256") != sha256(models[0]):
            raise ValueError("The UV plan does not match the packed GLB. Run pack again on the target")


def bake(master, models, out, options, *, appearance=None, threads=1):
    check_uv_plan(models, options)
    _, names = input_glb(master)
    model_names = []
    for model in [*models, *([appearance] if appearance else [])]:
        _, low = input_glb(model)
        if set(low) != set(names):
            raise ValueError(f"Parts of {model.name} differ from the master: {sorted(set(low) ^ set(names))}")
        model_names.append(low)
    inputs = {"master": master, **{f"low{i}": path for i, path in enumerate(models)}}
    if appearance:
        inputs["appearance"] = appearance
    runtime = blender(out, "delivery_mesh.py",
                      lambda paths: dict(action="bake", high=paths["master"], names=names, appearance=paths.get("appearance"),
                                         models=[paths[f"low{i}"] for i in range(len(models))],
                                         model_names=model_names[:len(models)], **options), inputs, threads)
    results = [out / (f"lod{i}/model.glb" if len(models) > 1 else "model.glb") for i in range(len(models))]
    repairs = {}
    for low, path in zip(models, results):
        fixed = keep_scene(low, path, staged_aliases=True)
        if fixed:
            repairs[str(path)] = fixed
    if repairs:
        runtime["repaired_tangent_vertices"] = repairs
    return results, runtime


def stats(path):
    doc, binary = parse(path)
    instances = Model(path, scene_only=True)
    vertex_views = {doc["accessors"][idx]["bufferView"] for mesh in doc["meshes"] for prim in mesh["primitives"]
                    for idx in [*prim["attributes"].values(), *([prim["indices"]] if "indices" in prim else [])]
                    if "bufferView" in doc["accessors"][idx]}
    images = []
    for img in doc.get("images", []):
        view = doc["bufferViews"][img["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(binary[start:start + view["byteLength"]])) as pixels:
            w, h = pixels.size
        mip_bytes, x, y = 0, w, h
        while True:
            mip_bytes += 4 * x * y
            if x == y == 1:
                break
            x, y = max(1, x // 2), max(1, y // 2)
        images.append(dict(name=img.get("name", ""), size=[w, h], encoded_bytes=view["byteLength"], rgba8_mip_bytes=mip_bytes))
    geometry_bytes = sum(doc["bufferViews"][idx]["byteLength"] for idx in vertex_views)
    texture_bytes = sum(i["rgba8_mip_bytes"] for i in images)
    return dict(file=str(path), triangles=sum(len(f) for _, f in instances.parts.values()),
                parts=[dict(name=name, triangles=len(f)) for name, (_, f) in instances.parts.items()],
                glb_bytes=path.stat().st_size, geometry_bytes=geometry_bytes, images=images,
                rgba8_mip_bytes=texture_bytes, estimated_resident_bytes=geometry_bytes + texture_bytes)


def validate(path, result, folder, validator=None):
    checked, errors = _inspect(path, allow_open=True, check_quality=False)
    result["glbcheck"] = dict(errors=errors, warnings=checked["warnings"], topology=checked["geometry"]["topology"])
    command = validator or shutil.which("gltf_validator") or shutil.which("gltf-validator")
    if command:
        run = subprocess.run([str(Path(command).resolve()), "-o", "-r", str(path.resolve())], capture_output=True, text=True)
        log = folder / "khronos.log"
        log.write_text(run.stderr)
        try:
            evidence = json.loads(run.stdout)
        except ValueError:
            result["khronos"] = dict(status="not checked", reason="validator did not produce a report", log=str(log))
        else:
            report = folder / "khronos.json"
            write_json(report, evidence)
            result["khronos"] = dict(status="pass" if run.returncode == 0 else "failed",
                                     errors=evidence["issues"]["numErrors"], warnings=evidence["issues"]["numWarnings"],
                                     report=str(report), log=str(log))
    else:
        result["khronos"] = {"status": "not checked", "reason": "validator unavailable"}


def assess(master, paths, out, args, runtime):
    candidates = [*paths, *([args.appearance] if args.appearance else [])]
    for path in (master, *candidates):
        input_glb(path)
    model = Model(master, scene_only=True)

    def part_bounds(parts):
        return [(points.min(0), points.max(0)) for points, _ in parts.values()]

    limits = part_bounds(model.parts)
    for path in candidates:
        limits.extend(part_bounds(Model(path, scene_only=True).parts))
    bounds = np.min(limits, axis=(0, 1)), np.max(limits, axis=(0, 1))
    whole, closeups = review.plan(model, args, bounds=bounds)
    lighting = deepcopy(review.LIGHTING)
    lighting["render"]["samples"] = args.render_samples
    pictures = out / "pictures"
    models = {"master": master, **{f"level{i:02}": path for i, path in enumerate(paths)}}
    if args.appearance:
        models["appearance"] = args.appearance
    recipe = json.loads(args.settings.read_text()) if args.settings else None
    runtime["pictures"] = blender(pictures, "delivery_render.py",
                                  lambda names: dict(models=names, views=[v for row in whole for v in row] + closeups,
                                                     lighting=lighting, recipe=recipe), models, args.threads)
    return report_pictures(master, paths, pictures, whole, closeups, args, runtime)


def report_pictures(master, paths, pictures, whole, closeups, args, runtime):
    import cv2
    from workbench.apart_check import check
    cv2.setNumThreads(args.threads)
    check_active = partial(check, scene_only=True)
    model = Model(master, scene_only=True)
    plan_file = json.loads(args.apart.read_text()) if args.apart else None
    master_stats = stats(master)
    cams = {v["name"]: v for v in [*(v for group in whole for v in group), *closeups]}
    master_parts = {n: (from_glb(p), f) for n, (p, f) in model.parts.items()}
    appearance_parts = {n: (from_glb(p), f) for n, (p, f) in Model(args.appearance, scene_only=True).parts.items()} if args.appearance else {}
    def check_motion(path, model):
        if plan_file is None:
            return {"status": "not checked", "required": False, "why": "No clearance plan was supplied"}
        return {**review.motion(check_active, path, model, plan_file, args.threads), "required": True}

    master_stats["movement"] = check_motion(master, model)
    master_stats["feature_clearance"] = review.feature_clearance(plan_file, master_stats["movement"])
    levels = []
    for i, path in enumerate(paths):
        name = f"level{i:02}"
        folder = pictures / name
        result = stats(path)
        if (path.parent / "bake.json").is_file():
            result["bake"] = json.loads((path.parent / "bake.json").read_text())
        validate(path, result, folder, validator=args.validator)
        level = Model(path, scene_only=True)
        result["animation"] = review.animation_integrity(model, level)
        level_parts = {n: (from_glb(p), f) for n, (p, f) in level.parts.items()}
        result["movement"] = check_motion(path, level)
        result["feature_clearance"] = review.feature_clearance(plan_file, result["movement"])
        result["part_order_matches_master"] = list(level.parts) == list(model.parts)
        result["pivots_m"] = {node["name"]: level.rest[j][:3, 3].tolist()
                              for j, node in enumerate(level.nodes) if j in level.active and "mesh" in node}
        result["distances"] = []
        def compare(views, reference="master"):
            return [dict(view=v["name"], **review.metrics(pictures / reference / (v["name"] + ".png"),
                                                  folder / (v["name"] + ".png"))) for v in views]

        for distance, views in zip(args.distances, whole):
            row = dict(distance_m=distance, **review.score(compare(views), args))
            review.locate(row, cams, master_parts, level_parts)
            if args.appearance:
                row["appearance"] = review.score(compare(views, "appearance"), args)
                review.locate(row["appearance"], cams, appearance_parts, level_parts)
            result["distances"].append(row)
        result["closeups"] = review.score(compare(closeups), args, close=True)
        review.locate(result["closeups"], cams, master_parts, level_parts)
        if args.appearance:
            result["appearance_closeups"] = review.score(compare(closeups, "appearance"), args, close=True)
            review.locate(result["appearance_closeups"], cams, appearance_parts, level_parts)
        result["colour_jumps"] = review.seams(
            path, whole[0] + closeups, pictures / ("appearance" if args.appearance else "master"), folder)
        levels.append(result)
    return dict(master=master_stats, levels=levels, switches=review.switches(levels, args), runtime=runtime,
                appearance=stats(args.appearance) if args.appearance else None,
                switch_reference={"outline": "master", "colour": "appearance" if args.appearance else "master"},
                switch_scope={"pictures": "screen-space at the sampled distances", "closeups_required": getattr(args, "require_closeups", False),
                              "clearance_plan": "supplied" if plan_file is not None else "not checked"},
                picture_pose="rest pose",
                pictures=str(pictures), view_size=args.view_size, close_size=closeups[0]["size"][0],
                horizontal_fov_deg=args.fov,
                limits={"patch_delta_e": args.difference, "silhouette_px": args.edge_error})


def add_reduce(parser):
    parser.add_argument("--keep", action="append", default=[], metavar="PART_PATTERN")
    parser.add_argument("--pivot", type=Path, metavar="JSON")
    parser.add_argument("--sharp", type=float, default=50, metavar="DEGREES")


def add_pack(parser):
    parser.add_argument("--texture-size", type=int, default=1024)
    parser.add_argument("--padding", type=int, default=6, metavar="PIXELS")
    parser.add_argument("--chart", type=float, default=58, metavar="DEGREES")
    parser.add_argument("--packing", choices=("atlas", "part"), default="atlas")


def add_bake(parser):
    parser.add_argument("--samples", type=int, default=4, help="Cycles bake samples")
    parser.add_argument("--cage", type=float, metavar="MM")
    parser.add_argument("--appearance-cage", type=float, metavar="MM")
    parser.add_argument("--settings", type=Path, metavar="FINISH_JSON")
    parser.add_argument("--max-miss-fraction", type=float, default=.5, help="maximum raw miss fraction for each part and texture set")
    parser.add_argument("--max-fallback-fraction", type=float, default=.05, help="maximum unresolved fraction for a texture set after filling")
    parser.add_argument("--max-part-fallback-fraction", type=float, default=.5, help="maximum unresolved fraction for each part after filling")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("reduce", "pack", "bake", "assess", "lod"):
        one = actions.add_parser(action)
        one.add_argument("master", type=lambda p: Path(p).resolve())
        one.add_argument("--out", required=True, type=lambda p: Path(p).resolve())
        one.add_argument("--threads", type=int, default=1)
        if action in ("reduce", "lod"):
            one.add_argument("--triangles", type=int, required=True, nargs="+" if action == "lod" else None)
            add_reduce(one)
        if action == "bake":
            one.add_argument("--low", type=lambda p: Path(p).resolve(), required=True)
            one.add_argument("--packed", type=Path, metavar="UV_JSON")
        if action in ("pack", "bake", "lod"):
            add_pack(one)
        if action in ("bake", "lod"):
            add_bake(one)
        if action in ("bake", "assess", "lod"):
            one.add_argument("--appearance", type=lambda p: Path(p).resolve(), metavar="GLB")
        if action == "assess":
            one.add_argument("--level", type=lambda p: Path(p).resolve(), nargs="+", required=True)
            one.add_argument("--settings", type=Path, metavar="FINISH_JSON")
        one.add_argument("--validator", type=Path, metavar="PROGRAM")
        if action in ("assess", "lod"):
            review.add_review(one)
        if action == "lod":
            one.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.threads < 1:
            raise ValueError("Use at least one thread")
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError("Choose an empty output folder")
        out, source = args.out, args.master
        runtime, paths = {}, []
        if args.action in ("reduce", "lod"):
            budgets = [args.triangles] if args.action == "reduce" else args.triangles
            if any(a <= b for a, b in zip(budgets, budgets[1:])):
                raise ValueError("List triangle budgets in decreasing order")
            paths, runtime["reduce"] = reduce(source, budgets, out if args.action == "reduce" else out / "reduced",
                                               keep=args.keep, sharp=args.sharp, pivot=args.pivot, threads=args.threads)
            actual = [sum(len(f) for _, f in Model(path, scene_only=True).parts.values()) for path in paths]
            for path, count, budget in zip(paths, actual, budgets):
                if count > budget:
                    raise ValueError(f"{path.name} exceeded the {budget} triangle budget")
            if any(a <= b for a, b in zip(actual, actual[1:])):
                raise ValueError("The requested budgets produced duplicate or inverted levels. Use more widely spaced budgets")
        if args.action == "pack":
            path, runtime["pack"] = pack(source, out, pack_options(args), args.threads)
            paths = [path]
        if args.action == "bake" or (args.action == "lod" and not args.geometry_only):
            paths, runtime["bake"] = bake(source, [args.low] if args.action == "bake" else paths,
                                           out if args.action == "bake" else out / "baked", bake_options(args),
                                           appearance=args.appearance, threads=args.threads)
        if args.action in ("assess", "lod"):
            if args.action == "assess":
                paths = args.level
            result = assess(source, paths, out, args, runtime)
        else:
            levels = []
            for path in paths:
                row = stats(path)
                validate(path, row, out, validator=args.validator)
                if args.action == "bake":
                    row["bake"] = json.loads((out / "bake.json").read_text())
                elif args.action == "pack":
                    row["uv"] = json.loads((out / "uv.json").read_text())
                levels.append(row)
            result = dict(levels=levels, runtime=runtime)
        write_json(out / "report.json", result)
        print(json.dumps({"ok": True, "report": str(out / "report.json"), "levels": [str(path) for path in paths]}))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
