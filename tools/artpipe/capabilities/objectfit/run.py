"""Fit object-only pieces from inside to outside and bind the result."""
import json
import shutil
import sys
from pathlib import Path
import re

from PIL import Image
import numpy as np
import trimesh

import glbcheck
import spatial
from capabilities.garmentextract.marks import FIGURE_PAGE_LIGHT, file_marks, load_mesh, number, rendered, vector
from capabilities.garmentextract.projection import project
from .accessories import fit_accessory
from .arms import align_sleeves, positions
from .band import fitted_band
from .blender import version as blender_version
from .character import staged
from .skin_shell import fit_close, fit_close_hair
from .wrap_module import fit_layer, layer_mark, recess_loose_layer
from .regions import anatomical_joints, joint_region
from .states import render_states
from .stack import Surfaces, audit_colour, drawing_tone, hand_boundary
from .hair_volume import on_built_head
from .long_hair import fit_long_hair
from .hairline import scalp_texture
from .inpaint import donor, solve as inpaint, weld
from scipy.spatial import cKDTree
from .core import clearance, cloth_shape, drawing_scores, limit_terraces, place_pair, placed, placed_from_marks, reference_error


def judge_registration(fit, limit_mm):
    from .drawing_agreement import outline_limit

    measured = {a: row["p95_mm"] for a, row in fit["after"].items() if row["p95_mm"] is not None}
    conflicts = fit.get("drawings_disagree", [])
    fit["needs_review"] = bool(conflicts or not measured)
    fit["passes"] = bool(measured) and all(
        error <= outline_limit(a, limit_mm, conflicts) for a, error in measured.items())
    fit["status"] = ("pass" if fit["passes"] else "retry") if measured else "not measured"


def fitted_grown_panel(item, mark, camera, base, joints, raw_joints, lower, press_lower=True):
    from .wrap_module.grown_surface import Opening, drawn_hem, grow_panel, torso_openings
    from .wrap_module.cardinal_cut import DrawingOutline, complete_outline
    from .wrap_module.closed_rims import _outline_mask, smooth_outline
    from .wrap_module.panel_shell import back_panel_evidence, reflected_rear
    from .wrap_module.panel_depth_gate import profile_gate
    from scipy.ndimage import binary_erosion

    settings = item["grown_panel"]
    masks = mark["masks"]
    if "000" not in masks or not masks["000"].any() or "hips" not in joints:
        raise ValueError("A grown panel needs a registered front mark and the hips joint.")
    hem = settings.get("hem_m")
    if hem is None:
        hem = drawn_hem(masks["000"], camera, joints["hips"])
    bone = settings.get("bone")
    if settings.get("binding") == "stiff" and bone not in raw_joints:
        raise ValueError("The grown panel's rigid bone is missing. Use a joint from the accepted rig.")
    edges = {}
    for angle, filename in settings.get("own_edges", {}).items():
        with Image.open(filename) as image:
            if angle not in camera["views"] or image.size != tuple(camera["image_size"]):
                raise ValueError("An own-edge mark must use its calibrated view and image size.")
            edges[angle] = np.asarray(image.convert("L")) > 127
    completed = None
    rear = "open"
    if not settings.get("front_open", False):
        def outline(key):
            mask = masks[key]
            own = edges.get(key, mask & ~binary_erosion(mask))
            return smooth_outline(complete_outline(mask, own, camera["views"][key]["axis_column"]))[0]

        front = outline("000")
        completed = {"000": front}
        if settings["coverage"] != "front_panel" and "180" in camera["views"]:
            points = reflected_rear(front.points, camera)
            footprint = _outline_mask(points, front.mask.shape)
            hidden = None
            if "rear_occluders" in settings:
                with Image.open(settings["rear_occluders"]) as image:
                    if image.size != tuple(camera["image_size"]):
                        raise ValueError("Rear occluders must use the rear camera's image size.")
                    hidden = np.asarray(image.convert("L")) > 127
            rear = back_panel_evidence(footprint, seen=masks.get("180"), occluded=hidden)
            if rear == "measured":
                completed["180"] = outline("180")
            elif rear == "occluded":
                completed["180"] = DrawingOutline(points, np.zeros(len(points), bool),
                                                   np.ones(len(points), bool), footprint)
    front_only = (rear == "open" if completed is not None else settings["coverage"] == "front_panel")
    openings = (Opening((0., hem, 0.), (0., -1., 0.), join=True),) if front_only else torso_openings(joints, hem)
    bounds = base.bounds.copy()
    bounds[0, 1] = hem - .085
    top = joints.get("neck")
    if top is not None:
        bounds[1, 1] = top[1] + .085
    lower_mesh, lower_anchors = lower or (None, None)
    fitted = grow_panel(base, camera, {"000": masks["000"]} if front_only else masks, openings,
                      support=lower_mesh, support_anchors=lower_anchors, region=bounds, own_edges=edges,
                      thickness=item.get("thickness_mm", 3.) / 1000, binding=settings.get("binding", "soft"),
                      bone=bone, open_panel=front_only, front_open=settings.get("front_open", False),
                      press_lower=press_lower, completed_outlines=completed)
    profiles = {angle: mask for angle, mask in masks.items() if angle in camera["views"]
                and abs(np.sin(np.deg2rad(camera["views"][angle]["turn"]))) >= np.cos(np.deg2rad(12))}
    fitted.report["profile_depth"] = profile_gate(fitted.outer, camera, profiles, hidden=mark.get("unknown"))
    if completed is not None:
        fitted.report["rear_panel_evidence"] = rear
    return fitted


def read_poses(file):
    poses = json.loads(Path(file).read_text())
    if not isinstance(poses, dict) or not poses or len(poses) > 32:
        raise ValueError("The poses file must map pose names to joint Euler XYZ degrees")
    if "rest" in poses:
        raise ValueError("The pose name rest is reserved for the neutral pose")

    def rotation(degrees, target):
        if not isinstance(degrees,list) or len(degrees)!=3:
            raise ValueError(f"{target}: use three XYZ Euler angles in degrees")
        for value in degrees:
            number(value,-360,360,target)

    for label, record in poses.items():
        if not re.fullmatch(r"[a-z0-9_-]{1,48}", label) or not isinstance(record, dict) or not record:
            raise ValueError(f"{label}: supply at least one joint rotation")
        if "clip" in record or "frame" in record:
            if (set(record) != {"clip","frame"} or not isinstance(record["clip"], str)
                    or not record["clip"] or len(record["clip"]) > 80):
                raise ValueError(f"{label}: a clip pose needs a clip name and a frame")
            number(record["frame"], 0, 100000, f"{label}.frame")
            continue
        fields={"joints","shapes","world_joints","shift_m"}
        if fields & record.keys():
            if set(record) - fields:
                raise ValueError(f"{label}: use joints, shapes, world_joints and shift_m in a structured pose")
            joints, shapes = record.get("joints",{}), record.get("shapes",{})
        else:
            joints, shapes = record, {}
        world, shift=record.get("world_joints",{}),record.get("shift_m",{})
        if any(not isinstance(part,dict) for part in (joints,shapes,world,shift)):
            raise ValueError(f"{label}: joints, world_joints, shift_m and shapes must be objects")
        for joint, degrees in joints.items():
            rotation(degrees, f"{label}.{joint}")
        for target, value in shapes.items():
            number(value,0,1,f"{label}.{target}")
        for joint, deg in world.items():
            rotation(deg,f"{label}.{joint}")
        for joint, delta in shift.items():
            v=vector(delta,f"{label}.{joint}")
            if any(abs(n)>1 for n in v):
                raise ValueError(f"{label}.{joint}: keep world shifts within 1 metre")
        poses[label]={"joints":joints,"shapes":shapes,"world_joints":world,"shift_m":shift}
    return poses


def choose(item, reference, camera, mark, coverage_floor, ground=None, *, uniform=False):
    path = item.get("shape")
    if path is None or not path.is_file():
        raise ValueError("No object-only shape was supplied or its file has not arrived")
    source = load_mesh(path)
    if item.get("kind", "cloth") == "cloth":
        source = cloth_shape(source)
    if side := item.get("mirror_side"):
        floor=ground if item.get("kind")=="foot" and not item.get("card_solid") else None
        candidate, transforms = place_pair(source,camera,mark,side,item.get("turn_degrees",0),floor,
                                           uniform=uniform)
        placement = "paired_drawing_masks"
    else:
        candidate, matrix = (placed(source,reference,uniform=uniform) if reference is not None
                             else placed_from_marks(source,camera,mark,uniform=uniform))
        transforms = matrix.tolist()
        placement = "dressed_cut" if reference is not None else "drawing_masks"
    metrics = drawing_scores(candidate, camera, mark)
    reference_views = drawing_scores(reference, camera, mark) if reference is not None else {}
    coverage_faults = []
    for angle, checked in metrics.items():
        baseline = reference_views.get(angle)
        threshold = min(coverage_floor, baseline["coverage"] - .12) if baseline else coverage_floor
        if not item.get("card_solid") and checked["coverage"] < threshold:
            coverage_faults.append(angle)
    error = reference_error(candidate,reference) if reference is not None else {}
    return candidate, {"source":"object", "transform":transforms,"placement":placement,
                       "source_turn_degrees":item.get("turn_degrees",0),
                       "before_clearance_views":metrics, "coverage_faults":coverage_faults, **error}


def finished_texture(path):
    document,_,_ = glbcheck._parse_glb_container(path)
    return any("baseColorTexture" in material.get("pbrMetallicRoughness",{})
               for material in document.get("materials",[]))


def preserve_corrective_drivers(source, exported, blob, path):
    """Retain driver metadata associated with the original named body morphs."""
    drivers = [mesh["extras"] for mesh in source.get("meshes", [])
               if mesh.get("extras", {}).get("correctives")]
    if not drivers:
        return
    from rigging import write_glb

    for source_extra in drivers:
        matches = [mesh for mesh in exported["meshes"] if
                   mesh.get("extras", {}).get("targetNames") == source_extra.get("targetNames")]
        if not matches:
            raise ValueError("The fitted GLB lost the body morph names needed for the rig corrective drivers")
        for mesh in matches:
            mesh["extras"]["correctives"] = source_extra["correctives"]
    write_glb(path, exported, blob)


def shell_check(mesh, needs_closed=True):
    physical = mesh
    if mesh.visual.kind == "texture" or not mesh.is_watertight:
        physical = mesh.copy()
        physical.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=7)
    counts = np.bincount(physical.edges_unique_inverse.ravel())
    faults = int(np.count_nonzero(counts != 2))
    consistent = bool(physical.is_winding_consistent)
    return dict(welded_vertices=len(physical.vertices), nonmanifold_edges=faults,
                winding_consistent=consistent, requires_closed=bool(needs_closed),
                passes=consistent and (not needs_closed or not faults))


def alpha_hair(doc, hair_names, unlit_hair):
    materials = doc.setdefault("materials", [])
    index = len(materials)
    materials.append({"name":"Close hair", "alphaMode":"MASK", "alphaCutoff":.5,
                      "pbrMetallicRoughness":{"metallicFactor":0.,"roughnessFactor":.9}})
    if unlit_hair:
        materials.append({**materials[index],"name":"Flat drawn hair",
                          "extensions":{"KHR_materials_unlit":{}}})
        used = doc.setdefault("extensionsUsed",[])
        if "KHR_materials_unlit" not in used:
            used.append("KHR_materials_unlit")
    for node in doc["nodes"]:
        if node.get("name") in hair_names and "mesh" in node:
            for primitive in doc["meshes"][node["mesh"]]["primitives"]:
                source = primitive.get("material")
                if source is not None and "baseColorTexture" in materials[source].get("pbrMetallicRoughness", {}):
                    # The atlas carries both strand colour and the cutout.
                    # Clone it so a shared non-hair material stays intact.
                    mat = dict(materials[source],alphaMode="MASK",alphaCutoff=.5)
                    if node["name"] in unlit_hair:
                        mat["extensions"] = {**mat.get("extensions",{}),"KHR_materials_unlit":{}}
                    primitive["material"] = len(materials)
                    materials.append(mat)
                else:
                    primitive["material"] = index+int(node["name"] in unlit_hair)

def report_values(value):
    """Convert numeric measurements without rounding or coercing other objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key:report_values(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [report_values(item) for item in value]
    return value


def run(step, dest, resolve, render, *, return_review=False, surfaces=None):
    """Fit the staged layers. surfaces names a folder that keeps painted garments between runs."""
    blender = blender_version()
    generated = [resolve(value) for value in step.get("shapes",[])]
    inventory = resolve(step["inventory"])
    base_path, marks_path, objects, approved = staged(inventory,dest,generated)
    wrap_options = {row["id"]:row for row in json.loads(inventory.read_text())["layers"]}
    for item in objects:
        if item["kind"] in {"wrap","shoulders"}:
            item.update({key:value for key,value in wrap_options[item["name"]].items()
                         if key in {"loose","gather_to","belt_from","hem_from","section_from","visible_hem_from","shoulder_band","neck_from_front","smooth_chest","profile_accent_lead","side_panels"}})
    if approved.is_file():
        poses = read_poses(approved)
    else:
        from .character import clip_poses

        poses = clip_poses(approved.with_name("rig.json"), step.get("required_poses", []))
    marks = file_marks(marks_path)
    # Eyes and teeth can be separate open meshes in a reviewed rig. Only
    # the selected body must be a closed fitting and collision surface.
    glbcheck.inspect_glb(base_path, require_skin=True, check_quality=False)
    base_doc, base_blob, _ = glbcheck._parse_glb_container(base_path)
    raw_joints = positions(base_doc)
    rest_joints = anatomical_joints(raw_joints)
    skinned=[n.get("name") for n in base_doc["nodes"] if "skin" in n]
    body_node=step.get("body")
    if not body_node:
        body_node=skinned[0] if len(skinned)==1 else next((n for n in skinned if n and n.casefold()=="skin"),None)
    base = load_mesh(base_path, dummy=True, node=body_node)
    points, faces, _, _ = weld(base.vertices, base.faces)
    body_surface = trimesh.Trimesh(points, faces, process=False)
    if not body_surface.is_volume or len(faces) != len(base.faces):
        raise ValueError("The selected skin must be a closed body surface with nondegenerate triangles")
    skin_study = None
    if any(item.get("kind") == "wrap" and not item.get("prefit") for item in objects):
        spatial.write_json(dest/"clearance-input.json",{"base":str(base_path),"body":body_node,"poses":poses})
        spatial.run_blender(dest,"capabilities/objectfit/scene.py","skin-clearance")
        (dest/"blender.log").replace(dest/"skin-clearance.log")
        with np.load(dest/"skin-clearance.npz") as measured:
            skin_study = {key:measured[key] for key in measured.files}
    camera = marks["camera"]
    static = trimesh.Scene()
    layers = {}
    baked = {}
    bindings = {}
    skin_arrays = None
    results = {}
    skin_anchors = {}
    hair_bindings = {}
    scalp_paint = None
    hair_bones = []
    wrap_rims = {}
    wrap_openings = {}
    band_rails = {}
    band_buckles = {}
    band_closed = {}
    stack_kinds, stack_rims, supports, trunk_bands = {}, {}, {}, []
    plate_masks, bib_stops = {}, {}
    before_press, mount_records, pressed_authored = {}, {}, {}
    reseated_parts = []
    authored, trim, trim_axes, rigid_bones, shoulder_bindings = {}, {}, {}, {}, {}
    native, native_maps, shaft_profiles, surface_mounts, tones = {}, {}, {}, {}, {}
    body_pressure = np.zeros(len(base.vertices))
    body_over_limit = np.zeros(len(base.vertices),dtype=bool)
    stack = None
    if step.get("stack"):
        skin_arrays = skin_arrays if skin_arrays is not None else donor(base_doc,base_blob,body_node)
        stack = Surfaces(skin_arrays)

    def update_pressed_layer(lower_name, original, tucked, seated, diagnostics):
        if not np.array_equal(original.vertices,tucked.vertices):
            before_press.setdefault(lower_name,original)
        index = cKDTree(original.vertices)
        for records in (wrap_rims,stack_rims,wrap_openings):
            if lower_name in records:
                records[lower_name] = tucked.vertices[index.query(records[lower_name])[1]]
        if lower_name in skin_anchors:
            skin_anchors[lower_name][:,:3] = tucked.vertices
        baked[lower_name] = tucked
        if lower_name in authored:
            prior = pressed_authored.get(lower_name)
            source_points = original.vertices if prior is None else prior[:,:3]
            pressed_authored[lower_name] = np.c_[source_points,tucked.vertices]
        elif lower_name in native_maps:
            placement = native_maps[lower_name]
            placement[:,3:] = tucked.vertices[index.query(placement[:,3:])[1]]
        else:
            static.geometry[lower_name].vertices = tucked.vertices
        if seated is not None:
            supports[lower_name] = seated
        saved_surface = dest/"surfaces"/f"{lower_name}.glb"
        if saved_surface.is_file():
            tucked.export(saved_surface)
        results[lower_name]["covered_recess"] = diagnostics

    work = list(objects)
    waist_mounts = set()
    necks = set()
    if stack is not None:
        levels = {item["name"]:item["layer"] for item in objects}
        waist_mounts = {item["name"] for item in objects if item["kind"] == "band" and item.get("trunk")}
        necks = {item["name"] for item in objects if item.get("neck_band")}
        neck_level = max((levels[name] for name in necks), default=-1)
        work.sort(key=lambda item: max(item["layer"], levels.get(item.get("over"),-1)+.5,
                                       neck_level+.5 if item["kind"] == "long_hair" else -1))
    for item in work:
        name = item["name"]
        layer = item["layer"]
        kind = item.get("kind", "cloth")
        solid = item.get("card_solid", False)
        registration_camera = item.get("registration_camera",camera)
        try:
            underneath = [mesh for n,mesh in baked.items() if layers[n] < layer]
            if stack is not None and item.get("with") in waist_mounts:
                underneath = [mesh for mesh in underneath if stack.supports_region(mesh,0)]
            anchors = None
            long_weights = {}
            if kind == "close_hair" and item.get("prefit"):
                pieces = {name:load_mesh(item["prefit"])}
                result = {"source":"bound_close_hair","artifact":str(item["prefit"])}
            elif kind == "close_hair":
                mesh, anchors, diagnostics = fit_close_hair(base, camera, marks["pieces"][name],
                                                           item["colour"], drawings=item.get("drawings"))
                pieces, result = {name: mesh}, {"source":"head_surface", "close_hair":diagnostics}
                if reason := item.get("prefit_rejected"):
                    result["prefit_rejected"] = reason
            elif kind=="close" and item.get("neck_band"):
                from .neck_band import neck_wrap
                mesh,anchors,diagnostics=neck_wrap(base,camera,marks["pieces"][name],item["pictures"],rest_joints["neck"])
                pieces,result={name:mesh},{"source":"skin_surface","close":diagnostics}
            elif kind == "close":
                thickness = number(item.get("thickness_mm", 2.), .25, 8., f"{name}.thickness_mm")/1000
                hand = None
                if stack is not None and item.get("hands"):
                    hand = lambda points: hand_boundary(points, rest_joints, stack)
                mesh, anchors, diagnostics = fit_close(base, camera, marks["pieces"][name], item["pictures"],
                                                       item.get("cuffs", {}), thickness, item.get("straight"), rest_joints, hand)
                pieces, result = {name: mesh}, {"source":"skin_surface", "close":diagnostics}
            elif kind == "long_hair":
                alternatives = (("head",),("neck","neck_01"),("upperChest","chest","spine_03","spine"))
                hair_bones = [next((key for key in choices if key in raw_joints),None) for choices in alternatives]
                needs_body = item["line"] is None or item["line"].get("locks")
                if hair_bones[0] is None or needs_body and any(bone is None for bone in hair_bones):
                    raise ValueError("Long hair needs the head joint and hanging locks need neck and upper-body joints")
                hair_bones = [bone or hair_bones[0] for bone in hair_bones]
                skin_arrays = skin_arrays if skin_arrays is not None else donor(base_doc,base_blob,body_node)
                head_skin = (skin_arrays[0].vertices,skin_arrays[1][:,skin_arrays[2].index(hair_bones[0])])
                targets = necks | {item.get("over")}
                hair_supports = [mesh for label,mesh in baked.items()
                                 if layers[label]<layer or label.split(" ")[0] in targets]
                pigment = {}
                hair_masks, moved = marks["pieces"][name]["masks"], {}
                if item.get("bald_pictures") and not (item["line"] or {}).get("locks"):
                    item, hair_masks, moved = on_built_head(item,hair_masks,base,camera,dest/f"{name}-on-head")
                fitted_hair, weights, diagnostics = fit_long_hair(base,hair_supports,camera,hair_masks,
                                                                   item["line"],item["cap_swatch"],item.get("lock_swatch"),
                                                                   [rest_joints[k] for k in hair_bones],head_skin,
                                                                   item.get("cap_pictures"),item.get("lock_pictures"),
                                                                   item.get("sheet_pictures"),pigment,
                                                                   scalp_labels=item.get("scalp_labels"),
                                                                   ear_vertices=item.get("ear_vertices"))
                if pigment and (atlas := scalp_texture(base,pigment,pigment["tint"])) is not None:
                    scalp_paint = "painted-scalp.png"
                    atlas.save(dest/scalp_paint)
                diagnostics["scalp_atlas"] = scalp_paint
                if moved:
                    diagnostics["drawn_head_to_built_head"] = moved
                pieces = {f"{name} {key}":mesh for key,mesh in fitted_hair.items()}
                long_weights = {f"{name} {key}":w for key,w in weights.items()}
                result = {"source":"scalp_and_measured_locks", "long_hair":diagnostics}
                if "trace_report" in item:
                    result["source"] = "scalp_and_automatic_drawing_traces"
                    result["hair_traces"] = item["trace_report"]
                    if item.get("hair_audit"):
                        from .hair_coverage import coverage as hair_coverage, coverage_review

                        diagnostics["label_coverage"] = hair_coverage(
                            base,fitted_hair,camera,item["hair_audit"],other=hair_supports)
                        diagnostics["label_review"] = coverage_review(diagnostics["label_coverage"])
            elif item.get("grown_panel"):
                lower_name = item.get("over")
                original = baked.get(lower_name)
                if lower_name and original is None:
                    raise ValueError(f"{name}: fit the named underlayer {lower_name} before the grown panel")
                lower = supports.get(lower_name, (original, None)) if original is not None else None
                fitted_panel = fitted_grown_panel(item, marks["pieces"][name], camera, base,
                                                  rest_joints, raw_joints, lower,
                                                  press_lower=stack_kinds.get(lower_name) in {"cloth", "wrap", "close"}
                                                  and lower_name not in rigid_bones)
                pieces = {name: fitted_panel.mesh}
                result = {"source": "grown_support_volume", "wrap": fitted_panel.report}
                anchors = fitted_panel.anchors
                if fitted_panel.rigid_bone:
                    rigid_bones[name] = fitted_panel.rigid_bone
                else:
                    supports[name] = fitted_panel.outer, fitted_panel.outer_anchors
                wrap_rims[name] = fitted_panel.outer.vertices[fitted_panel.rim[:, 0]]
                chains = fitted_panel.join_chains()
                np.savez(dest / f"{name}-join.npz", outer=fitted_panel.outer.vertices,
                         edges=fitted_panel.join_edges,
                         chain_vertices=np.concatenate(chains) if chains else np.empty(0, dtype=int),
                         chain_offsets=np.r_[0, np.cumsum([len(chain) for chain in chains], dtype=int)])
                if fitted_panel.pressed is not None:
                    if original is lower[0]:
                        tucked, pressure = fitted_panel.pressed, fitted_panel.report["press"]
                    else:
                        from .wrap_module.press import press_under
                        tucked, pressure = press_under(original, fitted_panel.lining, base)
                    seated = (fitted_panel.pressed, lower[1]) if lower_name in supports else None
                    update_pressed_layer(lower_name, original, tucked, seated, pressure)
            elif kind in {"wrap","shoulders"}:
                if skin_arrays is None:
                    skin_arrays = donor(base_doc,base_blob,body_node)
                if item.get("over"):
                    lower = [supports[item["over"]]] if item["over"] in supports else []
                else:
                    lower = [support for other,support in supports.items() if layers[other]<layer]
                if item.get("shoulder_panels") and not item.get("prefit"):
                    lower.extend((baked[o["name"]],None) for o in objects
                                 if o.get("neck_band") and o["name"] in baked)
                seat, surfaces_below = None, []
                if stack is not None and underneath:
                    surfaces_below = [supports[n][0] if n in supports else mesh for n,mesh in baked.items()
                                      if layers[n]<layer]
                    seat = lambda inner,normals,source: stack.seat(inner,normals,source,surfaces_below)
                lower_item = next((entry for entry in reversed(objects)
                                   if entry.get("coverage")=="lower" and entry["name"] in supports),None)
                lower_wrap = supports[lower_item["name"]] if lower_item else None
                mark = layer_mark(item,marks["pieces"],camera,rest_joints)
                recesses = []
                plate_rim = item.get("recess_underlay") and "plate" in item.get("trim",{}).values()
                if item.get("recess_underlay") and not plate_rim:
                    from .wrap_module.recess import recess_covered_layer, visible_profiles

                    lower_name = item.get("over")
                    if lower_name not in supports or lower_name not in skin_anchors:
                        raise ValueError(f"{name}: recess_underlay needs an explicitly fitted wrap beneath it")
                    original = baked[lower_name]
                    lower_surface, lower_skin = supports[lower_name]
                    profiles = visible_profiles(item.get("pictures",{}),mark["masks"])
                    settings = {"profiles":profiles,"paths":item.get("shoulder_profile_paths")}
                    tucked, diagnostics = recess_covered_layer(original,base,camera,mark["masks"],**settings)
                    seated,_ = recess_covered_layer(lower_surface,base,camera,mark["masks"],**settings)
                    lower[0] = (seated,lower_skin)
                    recesses.append((lower_name,original,tucked,(seated,lower_skin),diagnostics))
                from .surface_cache import surface
                fitted_wrap = surface(fit_layer,kind,item,cache=surfaces,rig=base_path,poses=poses,seating=surfaces_below,
                                        blender=blender,
                                        body=base,mark=mark,camera=camera,
                                        joints=rest_joints,skin=skin_arrays,study=skin_study,supports=lower,
                                        destination=dest,seat=seat,lower_wrap=lower_wrap)
                pieces, result = {name:fitted_wrap.mesh},fitted_wrap.report
                if lower_item and lower_item.get("loose") and fitted_wrap.skirt_sections is not None:
                    lower_name = lower_item["name"]
                    original = baked[lower_name]
                    hem = result["wrap"]["hem_y_m"]
                    tucked = recess_loose_layer(original,fitted_wrap.skirt_sections,hem)
                    index = cKDTree(original.vertices)
                    for records in (wrap_rims,stack_rims,wrap_openings):
                        if lower_name in records:
                            records[lower_name] = tucked.vertices[index.query(records[lower_name])[1]]
                    skin_anchors[lower_name][:,:3] = tucked.vertices
                    baked[lower_name] = tucked
                    static.geometry[lower_name].vertices = tucked.vertices
                    lower_surface,lower_skin = lower_wrap
                    supports[lower_name] = (
                        recess_loose_layer(lower_surface,fitted_wrap.skirt_sections,hem),lower_skin)
                    results[lower_name]["hem_recess_mm"] = round(float(np.linalg.norm(tucked.vertices-original.vertices,axis=1).max(initial=0))*1000,2)
                if plate_rim:
                    from .wrap_module.press import collar_foot, press_under

                    panel = fitted_wrap.mesh
                    lining_faces = panel.metadata.get("plate_lining_faces")
                    if lining_faces is None and "plate_outer" in panel.metadata:
                        length = len(panel.metadata["plate_outer"])
                        lining_faces = panel.faces[length:2*length]
                    lining = panel
                    if lining_faces is not None:
                        lining = trimesh.Trimesh(panel.vertices,lining_faces,process=False)
                    press_layers = {item.get("over"),*(low for low,mode in item["trim"].items() if mode=="plate")}
                    press_layers.update(label for label in baked if stack_kinds.get(label)=="close" and layers[label]<layer)
                    for lower_name in baked:
                        if lower_name not in press_layers:
                            continue
                        original = baked[lower_name]
                        tucked,diagnostics = press_under(original,lining,base,gap=.0035)
                        foot_only = stack_kinds.get(lower_name)=="close"
                        if foot_only:
                            weight = collar_foot(fitted_wrap.rim,original)
                            tucked.vertices = original.vertices+weight[:,None]*(tucked.vertices-original.vertices)
                            diagnostics["pressed_vertices"] = int(np.count_nonzero(
                                np.linalg.norm(tucked.vertices-original.vertices,axis=1)>1.e-6))
                        seated = None
                        if lower_name in supports:
                            lower_surface,lower_skin = supports[lower_name]
                            pressed,_ = press_under(lower_surface,lining,base,gap=.0035)
                            if foot_only:
                                weight = collar_foot(fitted_wrap.rim,lower_surface)
                                pressed.vertices = (lower_surface.vertices+
                                                    weight[:,None]*(pressed.vertices-lower_surface.vertices))
                            seated = pressed,lower_skin
                        recesses.append((lower_name,original,tucked,seated,diagnostics))
                for recess in recesses:
                    update_pressed_layer(*recess)
                anchors = fitted_wrap.anchors
                if fitted_wrap.rim.size:
                    wrap_rims[name] = fitted_wrap.rim
                if fitted_wrap.openings is not None:
                    wrap_openings[name] = fitted_wrap.openings
                if fitted_wrap.support is not None:
                    supports[name] = fitted_wrap.support
            elif kind == "band":
                distances = {}
                pieces, rails, weights, mounts = fitted_band(item["prefit"],name,item["band"],distances=distances)
                for label, (rail,closed) in rails.items():
                    band_rails[label], band_closed[label] = rail,closed
                    if item.get("trunk"):
                        trunk_bands.append(label)
                for label, attachment in mounts.items():
                    band_buckles[label] = attachment
                for label, (points, influence, joint_names) in weights.items():
                    bindings[label] = f"skin-weights-{len(bindings)}.npz"
                    np.savez(dest/bindings[label],points=points,weights=influence,names=joint_names)
                result = {"source":"fitted_band_object","rail_checks":distances,"artifact":str(item["prefit"])}
            else:
                reference = load_mesh(item["reference"]) if "reference" in item else None
                shape_file = item.get("shape")
                rigid = kind not in {"cloth","wrap","shoulders"}
                source_texture = (rigid and shape_file and shape_file.suffix.lower()==".glb"
                                  and shape_file.is_file() and finished_texture(shape_file))
                fit_mark = marks["pieces"][name]
                if item.get("surface_mount"):
                    if kind != "rigid" or item.get("mirror_side"):
                        raise ValueError(f"{name}: surface_mount needs a single rigid fitting")
                    if (wearer := item.get("with")) and not any(
                            row["name"]==wearer and row["kind"]=="band" and row["layer"]<layer for row in objects):
                        raise ValueError(f"{name}: a surface mount with an attachment needs a lower band")
                    reference = None
                body_press_limit = item.get("body_press_mm")
                locked = body_press_limit is not None
                placement_item = {**item,"reserve":False} if source_texture or locked else item
                register = rigid and (item.get("register_rigid") or locked) and not item.get("surface_mount")
                if locked and (not rigid or item.get("surface_mount")):
                    raise ValueError(f"{name}: body_press_mm needs a rigid shell")
                candidate, result = choose(placement_item, reference, registration_camera, fit_mark,
                                           0. if register else step.get("front_coverage",.72),
                                           ground=float(base.bounds[0,1]),uniform=bool(solid or source_texture or register or item.get("surface_mount")))
                if solid and not locked and kind == "foot" and isinstance(result["transform"], dict):
                    from .rigid_cards import contact_pose
                    supplied = load_mesh(shape_file)
                    contact_transforms, scores = contact_pose(supplied, result["transform"], registration_camera, inventory.parent.parent / "1-sheet", fit_mark)
                    result.update(transform=contact_transforms, contact_fit=scores)
                    candidate = trimesh.util.concatenate([supplied.copy().apply_transform(np.asarray(pose)) for pose in contact_transforms.values()])
                elif register and result["source"]=="object":
                    from .rigid_registration import place_rigid
                    from .wrap_module.press import press_under

                    inner = [(label,mesh) for label,mesh in baked.items() if layers[label]<layer]
                    clearance_gap = step.get("clearance",3)/1000
                    outline_limit = item.get("rigid_outline_mm", 8.)
                    outline_mm = number(outline_limit,.1,100.,f"{name}.rigid_outline_mm")
                    candidate, transform, fit = place_rigid(candidate,registration_camera,marks["pieces"][name],
                                                            supports=() if locked else [("body",base),*inner],
                                                            gap=clearance_gap,fixed_scale=bool(item.get("fixed_rigid_scale")),
                                                            outline_limit_mm=outline_mm)
                    press_limit = number(body_press_limit,.1,10.,f"{name}.body_press_mm")/1000. if locked else None
                    if locked:
                        protected = np.zeros(len(base.vertices),dtype=bool)
                        for angle,keep in marks.get("body_keep",{}).items():
                            uv,_ = project(base.vertices,registration_camera,registration_camera["views"][angle])
                            x,y = np.floor(uv).astype(int).T
                            in_frame = (x>=0)&(y>=0)&(x<keep.shape[1])&(y<keep.shape[0])
                            protected[in_frame] |= keep[y[in_frame],x[in_frame]]
                        samples = {}
                        _,fit["body_press"] = press_under(base,candidate,base,gap=.001,max_penetration=press_limit,
                                                         protected=protected,metrology=samples)
                        if samples:
                            indices = samples["indices"]
                            body_pressure[indices] = np.maximum(body_pressure[indices],samples["pressure"])
                            body_over_limit[indices] |= samples["over_limit"]|samples["protected"]
                            deep = np.flatnonzero(samples["over_limit"])
                            if len(deep):
                                worst = deep[np.argsort(samples["outer"][deep])[:16]]
                                fit["body_press"]["over_limit_locations"] = [
                                    {"position_m":base.vertices[indices[i]].tolist(),
                                     "crossing_mm":round(float(-samples["outer"][i])*1000,2),
                                     "lining_move_mm":round(float(-samples["lining"][i])*1000,2)}
                                    for i in worst]
                    previous = result["transform"]
                    result["transform"] = ({side:(transform@matrix).tolist() for side,matrix in previous.items()}
                                           if isinstance(previous,dict) else (transform@previous).tolist())
                    fit["outline_limit_mm"] = outline_mm
                    expected_views = {f"{angle:03}" for angle in range(0, 360, 45)}
                    fit["view_status"] = {
                        angle: ("measured" if angle in fit["after"] else
                                "covered" if angle in item.get("occluded_views", ()) else "not drawn")
                        for angle in sorted(expected_views)
                    }
                    judge_registration(fit, outline_mm)
                    result["rigid_registration"] = fit
                    for lower_name,original in inner:
                        residual = locked or fit["supports"][lower_name]["below_clearance_samples"]
                        if not residual or stack_kinds.get(lower_name) not in {"cloth","wrap","close"}:
                            continue
                        press_options = {"gap":.001,"max_penetration":press_limit} if locked else {"gap":clearance_gap}
                        tucked, diagnostics = press_under(original,candidate,base,**press_options)
                        seated = None
                        if lower_name in supports:
                            surface, weights = supports[lower_name]
                            pressed,_ = press_under(surface,candidate,base,**press_options)
                            seated = pressed,weights
                        update_pressed_layer(lower_name,original,tucked,seated,diagnostics)
                unseated = candidate.vertices
                if item.get("surface_mount"):
                    from .mount import seat

                    lower = {"body":body_surface, **{label:mesh for label,mesh in baked.items() if layers[label] < layer}}
                    plate = None
                    meta = shape_file.with_name("shape.json") if shape_file else None
                    shape_info = json.loads(meta.read_text()) if meta and meta.is_file() else {}
                    if shape_info.get("plate"):
                        from .mount import relief_plate
                        plate = relief_plate(candidate,item)
                    parent = results.get(item.get("with"),{})
                    rails = [band_rails[key] for key in parent.get("pieces",[]) if key in band_rails]
                    candidate, surface_mounts[name] = seat(candidate,lower,camera,marks["pieces"][name],
                                                            plate=plate,rails=rails,reference=shape_info.get("reference"))
                    if plate:
                        result["plate"] = plate
                    result["surface_mount"] = surface_mounts[name]
                if kind=="cloth":
                    candidate, result["sleeves"] = align_sleeves(candidate, rest_joints)
                    pieces = {name: limit_terraces(candidate, step.get("terrace", 1.5))}
                else:
                    thickness=step.get("thickness", 5)/1000
                    tucks = {lower:mode for lower,mode in item.get("trim",{}).items()
                             if mode in {"shaft","wrist"}}
                    separate = (not locked and not solid and kind in {"foot","forearm"} and bool(tucks or
                                ((stack is not None or source_texture) and item.get("mirror_side"))))
                    if separate:
                        from .stiff import seats
                        from .tuck_openings import write_tuck_appearance

                        tucked_layers = [baked[lower] for lower in tucks if lower in baked]
                        opened = next(iter(tucks.values()),None)
                        made, result["stiff_fit"], axes, origins, profiles, opening_paint = seats(
                            candidate,body_surface,rest_joints,kind,tuck_cloth=any(
                                lower!="body" for lower in tucks),opening=opened,lining_supports=tucked_layers,
                            source=shape_file)
                        labels = {title:f"{name} {title}" if len(made)>1 or item.get("mirror_side") else name
                                  for title in made}
                        pieces = {labels[title]:mesh for title,mesh in made.items()}
                        trim_axes.update({labels[title]:axis.tolist() for title,axis in axes.items()})
                        shaft_profiles.update({labels[title]:profile for title,profile in profiles.items()})
                        if all(detail.get("low_shoe") for detail in result["stiff_fit"].values()):
                            item["trim"] = {key:mode for key,mode in tucks.items() if key=="body"}
                        for title,mesh in made.items():
                            label = labels[title]
                            if kind == "foot":
                                from .stiff import boot_binding
                                solved = boot_binding(mesh.vertices, title.split()[0], raw_joints)
                                bindings[label] = f"skin-weights-{len(bindings)}.npz"
                                np.savez(dest / bindings[label], **solved)
                            if title in opening_paint:
                                repaint = dest/"tuck-paint"/f"{label}.glb"
                                write_tuck_appearance(repaint,mesh,*opening_paint[title])
                                native[label] = str(repaint)
                                native_maps[label] = np.c_[mesh.vertices,mesh.vertices]
                            elif source_texture and result["source"] == "object":
                                side = title.split()[0]
                                transform = result["transform"]
                                if isinstance(transform,dict):
                                    transform = transform[side]
                                inverse = np.linalg.inv(np.asarray(transform))
                                source = trimesh.transform_points(origins[title],inverse)
                                native[label] = str(shape_file)
                                native_maps[label] = np.c_[source,mesh.vertices]
                            if label in native:
                                result["paint"] = "native_texture"
                        if kind == "forearm":
                            for title,label in labels.items():
                                side = title.split()[0]
                                bone = next((key for key in (side+"LowerArm", "lowerarm_"+side[0]) if key in raw_joints),None)
                                if bone is None:
                                    region = ("arm",1 if side=="left" else 2,"forearm")
                                    alternatives = [key for key in raw_joints if joint_region(key)==region]
                                    bone = min(alternatives,key=len,default=None)
                                if bone is not None:
                                    rigid_bones[label] = bone
                    elif (solid or source_texture) and result["source"] == "object":
                        # A baked texture stays on its authored surface. The
                        # rig checks clearance on the intact fitted accessory.
                        transforms = result["transform"]
                        if isinstance(transforms,dict):
                            pieces = {}
                            midpoint = np.median(body_surface.vertices[:,0])
                            side = candidate.vertices[candidate.faces,0] > midpoint
                            if np.any(side.any(1) != side.all(1)):
                                raise ValueError("The painted mirror pair crosses the body centre")
                            for hand,faces in (("left",side.all(1)),("right",~side.any(1))):
                                label = f"{name} {hand}"
                                part = candidate.submesh([faces],append=True,repair=False)
                                inverse = np.linalg.inv(np.asarray(transforms[hand]))
                                pieces[label] = part
                                if solid and kind=="foot":
                                    from .stiff import boot_binding
                                    bindings[label] = f"skin-weights-{len(bindings)}.npz"
                                    np.savez(dest / bindings[label], **boot_binding(part.vertices, hand, raw_joints))
                                native[label] = str(shape_file)
                                native_maps[label] = np.c_[trimesh.transform_points(part.vertices,inverse),
                                                           part.vertices]
                        else:
                            inverse = np.linalg.inv(np.asarray(transforms))
                            row = wrap_options[name]
                            # Unpaired front panel spanning the waist, clear of the back.
                            waist = (.6*rest_joints["hips"][1]+.4*rest_joints["chest"][1]
                                     if not solid and {"hips","chest"} <= rest_joints.keys() else None)
                            front = fit_mark.get("masks", {}).get("000")
                            rear = fit_mark.get("masks", {}).get("180")
                            if (waist is not None and front is not None and front.any()
                                    and (rear is None or rear.sum() < .15*front.sum())
                                    and candidate.bounds[0,1] < waist < candidate.bounds[1,1]
                                    and candidate.bounds[0,0] < rest_joints["hips"][0] < candidate.bounds[1,0]):
                                from .bib import register

                                candidate.vertices, result["bib"] = register(
                                    candidate.vertices,camera,fit_mark["masks"]["000"],waist)
                                if any(o.get("over") and o["kind"]=="band" and
                                       not wrap_options[o["name"]].get("trunk", False)
                                       for o in objects if results.get(o["name"],{}).get("pieces")):
                                    from .bib import plate_rim

                                    stop = result["bib"]["fastener_y"]
                                    candidate.metadata["stack_rim"] = plate_rim(candidate.vertices,candidate.faces,stop)
                                    bib_stops[name] = stop
                                    plate_masks[name] = fit_mark["masks"]["000"]
                                    for lower in baked:
                                        if wrap_options.get(lower,{}).get("coverage")=="upper":
                                            item.setdefault("trim",{})[lower] = "plate"
                            native[name] = str(shape_file)
                            native_maps[name] = np.c_[trimesh.transform_points(unseated,inverse),
                                                      candidate.vertices]
                            pieces = {name:candidate}
                        result["paint"] = "native_texture"
                    elif name in surface_mounts or ("rigid_registration" in result and (kind=="rigid" or locked)):
                        pieces = {name:candidate}
                    else:
                        made, result["accessory"] = fit_accessory(candidate, base, kind=kind, thickness=thickness, supports=underneath)
                        if not made:
                            raise ValueError(result["accessory"].get("reason","The accessory fitting needs another shape"))
                        pieces = {name if len(made)==1 else f"{name} {n}": mesh for n,mesh in made.items()}
            if item.get("shoulder_binding")=="pair" and set(pieces)=={name}:
                pair = pieces[name]
                right = pair.vertices[pair.faces,0]<base.centroid[0]
                if np.any(right.any(axis=1)!=right.all(axis=1)) or not (right.all(axis=1).any() and (~right.any(axis=1)).any()):
                    raise ValueError(f"{name}: a paired shoulder needs two surfaces separated by the body centre")
                pieces = {}
                for side, select in (("left",~right.any(axis=1)),("right",right.all(axis=1))):
                    label = f"{name} {side}"
                    part = pair.submesh([select],append=True,repair=False)
                    pieces[label] = part
                    if name in native_maps:
                        placement = native_maps[name]
                        picked = cKDTree(placement[:,3:]).query(part.vertices)[1]
                        native_maps[label] = placement[picked]
                        native[label] = native[name]
                native_maps.pop(name,None)
                native.pop(name,None)
            fitted = {}
            for label, piece in pieces.items():
                if label in baked:
                    raise ValueError(f"Duplicate fitted node name {label}")
                if kind in {"close_hair", "close", "wrap", "shoulders"}:
                    skin_report = result.get(kind,{})
                    mesh, pressure = piece, {"skin_gap_mm": skin_report.get("skin_gap_mm"), "check":"posed triangles"}
                elif kind == "long_hair" or "stiff_fit" in result or label in native or label in surface_mounts:
                    mesh, pressure = piece, {"check":"posed triangles"}
                else:
                    mesh, pressure = clearance(piece, [base, *underneath], step.get("clearance", 3)/1000,
                                               rigid=kind!="cloth")
                if solid:
                    from .rigid_cards import audit
                    placement = result.get("transform")
                    hand = label.rsplit(" ",1)[-1] if isinstance(placement,dict) else None
                    turn_ok = True
                    if hand and kind == "foot":
                        forward = np.asarray(placement[hand])[:3,2]
                        yaw = np.degrees(np.arctan2(forward[0],forward[2]))
                        turn_ok = 0 <= yaw*(1 if hand=="left" else -1) <= 35.001
                    measured = audit(mesh,registration_camera,marks["pieces"][name],[body_surface,*underneath],hand,kind=="foot",turn_ok,inventory.parent.parent / "1-sheet")
                    result.setdefault("rigid_checks",{})[label]=measured
                    if not measured["passed"] or measured.get("needs_review"):
                        measured["status"] = "needs review"
                # Keep the fitted UVs and joint order. Weld only the audit copy.
                needs_closed = not result.get("waist_trimmed") and not (kind == "close_hair" and item.get("prefit"))
                result.setdefault("shell_checks", {})[label] = shell_check(mesh, needs_closed)
                if kind == "cloth":
                    if skin_arrays is None:
                        skin_arrays = donor(base_doc,base_blob,body_node)
                    weights, proof = inpaint(mesh, *skin_arrays, step.get("max_influences",4))
                    bindings[label] = f"skin-weights-{len(bindings)}.npz"
                    np.savez(dest / bindings[label], points=mesh.vertices, weights=weights, names=skin_arrays[2])
                    result.setdefault("weight_inpainting", {})[label] = proof
                if stack is not None:
                    references = item.get("paint_sources", [])
                    if kind == "band" and "buckle" in label:
                        references = item.get("buckle",[])
                    reference = drawing_tone(references)
                    correct = item.get("tone", True) and not item.get("prefit") and (kind in {"foot","forearm","rigid","close","close_hair"} or "buckle" in label)
                    if kind == "long_hair":
                        is_cap = label.endswith(" cap")
                        swatch = item["cap_swatch"] if is_cap else item.get("lock_swatch")
                        pictures = item.get("cap_pictures",{}) if is_cap else {}
                        actual = [p for p in pictures.values() if not p.stem.startswith("outline_")]
                        reference = None if label.endswith(" tie") else drawing_tone(actual or [swatch])
                        correct = False
                    calibrated = item.get("tone") and any(
                        path.stem.startswith("object_") for path in item.get("paint_sources", []))
                    if "stiff_fit" not in result and label not in native and not calibrated:
                        reading = audit_colour(mesh,reference,correct=correct and kind!="long_hair")
                        if kind == "long_hair":
                            lit = result.get("long_hair",{}).get("cap",{}).get("page_colour",{})
                            views = [value for value in lit.values() if isinstance(value,dict) and "delta_Lab" in value]
                            reading["unlit_comparison_status"] = reading["status"]
                            if views:
                                reading["lit_hair_check"] = True
                                reading["status"] = "pass" if all(
                                    np.linalg.norm(value["delta_Lab"])<=3. and value["lit_p99_channel"]<245.
                                    for value in views) else "retry"
                            else:
                                visual = mesh.visual.to_color() if mesh.visual.kind=="texture" else mesh.visual
                                page_bound = visual.vertex_colors[:,:3].max()*sum(FIGURE_PAGE_LIGHT)
                                reading["status"] = "pass" if page_bound < 245 else "retry"
                                reading["figure_page_max_bound"] = round(float(page_bound),2)
                        result.setdefault("paint_L",{})[label] = reading
                    stack_kinds[label] = kind
                    if "stack_rim" in mesh.metadata:
                        stack_rims[label] = mesh.metadata.pop("stack_rim")
                    if kind in {"foot","forearm"} and label not in stack_rims:
                        y = mesh.vertices[:,1]
                        near = y >= np.quantile(y,.98)-.006
                        if kind == "forearm":
                            near |= y <= np.quantile(y,.02)+.006
                        stack_rims[label] = mesh.vertices[near]
                fitted[label] = mesh
                result.setdefault("clearance", {})[label] = pressure
            if wearer := item.get("with"):
                parent = results.get(wearer,{})
                traces = {label:band_rails[label] for label in parent.get("pieces",[]) if label in band_rails}
                if not traces and parent.get("source") == "fitted_band_object":
                    label = max(parent["pieces"],key=lambda k:baked[k].area)
                    traces[label] = baked[label].vertices
                if not traces or kind != "rigid":
                    raise ValueError(f"{name}: with must refer to a lower band carrying a rigid fitting")
                for label,mesh in fitted.items():
                    vertices = np.asarray(mesh.vertices)
                    upper = vertices[vertices[:,1] >= np.quantile(vertices[:,1],.75)]
                    upper = np.median(upper,axis=0)
                    rail = min(traces,key=lambda k:np.linalg.norm(traces[k]-upper,axis=1).min())
                    samples = traces[rail]
                    distances = np.linalg.norm(samples-upper,axis=1)
                    if distances.min() > .095:
                        raise ValueError(f"{name}: the rigid attachment is too far from {wearer}")
                    band_buckles[label] = {"band":rail,"point":samples[distances.argmin()].tolist()}
                result["rigid_mount"] = wearer
            if item.get("prefit") and kind in {"close_hair","wrap","shoulders"}:
                authored[name] = str(item["prefit"])
            worn_supports = [label for label in baked if layers[label]<layer and
                             stack_kinds.get(label) in {"cloth","wrap","close","shoulders"}]
            specified = item.get("seat_on")
            if isinstance(specified,str):
                specified = [specified]
            if specified is None:
                specified = [item["over"]] if item.get("over") else worn_supports
            elif not isinstance(specified,list) or not all(isinstance(label,str) for label in specified):
                raise ValueError(f"{name}: seat_on must name one or more fitted supports")
            for stack_index, (label,mesh) in enumerate(fitted.items()):
                if kind=="band" and label in band_rails and specified:
                    mount_records[label] = {"kind":"band","supports":specified,"rail":band_rails[label]}
                    if item.get("seat_on") and len(specified)==1:
                        mount_records[label]["ordered_support"] = specified[0]
                elif label in band_buckles:
                    fixture = band_buckles[label]
                    mount_records[label] = {"kind":"rigid","supports":[fixture["band"]],"anchor":fixture["point"]}
                elif kind=="rigid" and (item.get("surface_mount") or item.get("seat_on")) and specified:
                    mount_records[label] = {"kind":"rigid","supports":specified,"upright":bool(item.get("upright"))}
                if label in mount_records:
                    record = mount_records[label]
                    result.setdefault("support_mounts",{})[label] = {key:record[key] for key in
                        ("kind","supports","anchor","ordered_support") if key in record}
                if binding := item.get("shoulder_binding"):
                    if binding not in {"left","right","pair"} or kind!="rigid":
                        raise ValueError(f"{name}: shoulder_binding needs a rigid left, right or paired shoulder")
                    if binding=="pair":
                        binding = "left" if mesh.centroid[0]>base.centroid[0] else "right"
                    shoulder_bindings[label] = binding
                if item.get("trim"):
                    trim[label] = item["trim"]
                baked[label] = mesh
                layers[label] = layer + (.001*stack_index if kind == "band" else 0.)
                if item.get("tone", label in native or kind=="shoulders" or (kind=="band" and label in band_rails)):
                    references = {}
                    for source in item.get("paint_sources", []):
                        if not source.stem.startswith("object_"):
                            continue
                        angle = source.stem.removeprefix("object_")
                        picture = source if kind=="wrap" else item.get("sheet_pictures", {}).get(angle, source)
                        references[angle] = {"picture":str(picture if picture.is_file() else source), "mask":str(source),
                                             "zones":{key.rsplit("_",1)[0]:str(path) for key,path in
                                                      item.get("material_marks",{}).items() if key.endswith("_"+angle)}}
                    if references:
                        tones[label] = {"views":references,"kind":kind,"layer":name}
                picture = inventory.parent/name/"object_000.png"
                if label in native and picture.is_file() and mesh.visual.kind=="texture":
                    from .detail_registration import paint_front

                    with Image.open(picture) as image:
                        detail = paint_front(mesh,camera,np.array(image.convert("RGBA")))
                    result.setdefault("raised_details",{})[label] = detail
                    if detail.get("pixels"):
                        painted = dest/f"detail-{len(baked)}.glb"
                        mesh.export(painted)
                        native[label] = str(painted)
                        native_maps[label] = np.c_[mesh.vertices,mesh.vertices]
                glb_mesh = mesh
                if label in long_weights:
                    hair_bindings[label] = np.c_[mesh.vertices,long_weights[label]]
                if mesh.visual.kind=="vertex" and ((stack is not None and not item.get("prefit")) or label in long_weights):
                    # glTF colour attributes are linear, while the supplied PNG and review colours are sRGB.
                    glb_mesh = mesh.copy()
                    rgba = glb_mesh.visual.vertex_colors.copy()
                    srgb = rgba[:,:3]/255.
                    linear = np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
                    rgba[:,:3] = np.rint(linear*255).astype(np.uint8)
                    glb_mesh.visual.vertex_colors = rgba
                if label not in authored and label not in native:
                    static.add_geometry(glb_mesh, node_name=label, geom_name=label)
            outline_geometry = fitted[f"{name} cap"] if kind == "long_hair" else trimesh.util.concatenate(list(fitted.values()))
            result["final_views"] = drawing_scores(outline_geometry,camera,marks["pieces"][name])
            if anchors is not None:
                skin_anchors[name] = np.c_[fitted[name].vertices, anchors]
            result["pieces"] = list(fitted)
            result["status"] = "placed"
            if item.get("skipped"):
                result["skipped"] = item["skipped"]
            results[name] = result
            if stack is not None and kind in {"wrap","shoulders"}:
                folder = dest/"surfaces"
                folder.mkdir(exist_ok=True)
                # Export the seated support immediately for downstream routing.
                # The final object.glb also carries the character skin.
                fitted[name].export(folder/f"{name}.glb")
        except (ValueError, OSError, TypeError, RuntimeError, KeyError, IndexError) as issue:
            results[name] = {"status":"stop", "reason":str(issue)}
    if before_press and mount_records:
        from .wrap_module.reseat import reseat_supported

        affected = set(before_press)
        for _ in mount_records:
            reached = {label for label,record in mount_records.items()
                       if affected.intersection(record["supports"])}
            if reached <= affected:
                break
            affected.update(reached)
        mounted = {label:record for label,record in mount_records.items()
                   if label in affected}
        press_surfaces = {label:(before_press.get(label,mesh),mesh) for label,mesh in baked.items()}
        for label,seated in reseat_supported(baked,press_surfaces,mounted).items():
            reseated_parts.append(label)
            points = seated.mesh.vertices
            original = baked[label]
            index = cKDTree(original.vertices)
            if label in authored:
                prior = pressed_authored.get(label)
                source_points = original.vertices if prior is None else prior[:,:3]
                pressed_authored[label] = np.c_[source_points,points]
            elif label in native_maps:
                placement = native_maps[label]
                placement[:,3:] = points[index.query(placement[:,3:])[1]]
            else:
                static.geometry[label].vertices = points
            if label in bindings:
                file = dest/bindings[label]
                with np.load(file) as saved:
                    data = dict(saved)
                data["points"] = points[index.query(data["points"])[1]]
                if len(data.get("rim",())):
                    data["rim"] = points[index.query(data["rim"])[1]]
                np.savez(file,**data)
            if seated.rail is not None:
                band_rails[label] = seated.rail
            if label in band_buckles:
                fixture = band_buckles[label]
                rotation = np.asarray(seated.report["rotation"])
                fixture["point"] = (rotation@fixture["point"]+seated.report["translation"]).tolist()
            baked[label] = seated.mesh
            owner = next((result for result in results.values() if label in result.get("pieces",())),None)
            if owner is not None:
                owner.setdefault("reseated",{})[label] = seated.report
    if trim:
        from .wrap_module.rim_checks import supported_rim

        for upper,rules in trim.items():
            if upper not in baked:
                continue
            for lower,mode in rules.items():
                if mode not in {"wrist","shaft"} or lower not in wrap_rims or lower not in results:
                    continue
                wrapped = results[lower].get("wrap")
                if wrapped is None or "rim_check" not in wrapped:
                    continue
                rim = wrap_rims[lower]
                if "hem_y_m" in wrapped:
                    rim = rim[rim[:,1]>wrapped["hem_y_m"]+.004]
                previous = wrapped["rim_check"]
                checked = supported_rim(rim,[base,baked[upper]],camera,marks["pieces"][lower])
                checked["free_hem_points_excluded"] = previous.get("free_hem_points_excluded",0)
                checked["supporting_overlap"] = upper
                wrapped["rim_check"] = checked
    report = {"status":"stop" if any(row["status"]=="stop" for row in results.values()) else "retry",
              "blender":blender, "objects":results}
    if stack is not None and not step.get("supports_only") and "standing" not in poses:
        from .standing import measure

        try:
            stance = measure(objects,results,baked,rest_joints,camera,inventory.parent.parent/"1-sheet")
        except (OSError,ValueError,KeyError) as error:
            report["standing_warning"] = str(error)
        else:
            if stance:
                report["standing"] = stance
                poses["standing"] = dict(joints={},shift_m={},shapes={},world_joints={
                    side+"UpperLeg":[0,sign*stance["degrees"],0] for side,sign in (("left",1),("right",-1))})
    spatial.write_json(dest / "fit.json", report_values(report))

    if not baked:
        raise ValueError("No object could be fitted. See fit.json.")
    hair_names = {name for name,result in results.items() if result.get("source") == "head_surface"} | hair_bindings.keys()
    unlit_hair = {name for name,mesh in baked.items() if mesh.metadata.get("flat_hair")}

    if static.geometry:
        static.export(dest / "placed.glb", include_normals=True,
                      tree_postprocessor=(lambda doc: alpha_hair(doc,hair_names,unlit_hair)) if hair_names else None)
    if hair_bindings:
        np.savez(dest / "hair-binding.npz", **hair_bindings)
    if band_rails:
        np.savez(dest / "band-rails.npz", **band_rails)
    if skin_anchors:
        np.savez(dest / "skin-anchors.npz", **skin_anchors)
    if wrap_rims:
        np.savez(dest / "wrap-rims.npz", **wrap_rims)
    if wrap_openings:
        np.savez(dest / "wrap-openings.npz", **wrap_openings)
    if stack is not None:
        np.savez(dest / "stack-rims.npz", **stack_rims)
    if plate_masks:
        np.savez(dest/"plate-masks.npz",**plate_masks)
    if native_maps:
        np.savez(dest/"native-placement.npz",**{n:v for n,v in native_maps.items() if n in baked})
    if pressed_authored:
        np.savez(dest/"pressed-authored.npz",**pressed_authored)
    body_pressure[body_over_limit] = 0.
    from .hidden_skin import prepare

    delta = -body_pressure[:,None]*base.vertex_normals
    report["hidden_skin"] = prepare(base, marks, objects, results, baked, delta, body_over_limit)
    pressed_body = bool(delta.any())
    if pressed_body:
        samples = np.c_[base.vertices,base.vertices+delta]
        np.savez(dest/"pressed-body.npz",samples=samples)
    spatial.write_json(dest / "binding.json", {"pressed_body":pressed_body,"pressed_authored":list(pressed_authored),"reseated":reseated_parts,"bib_stops":bib_stops,"stack_kinds":stack_kinds,"trunk_bands":trunk_bands,"authored":authored,"trim":trim,"trim_axes":trim_axes,
                                              "armholes":[o["name"] for o in objects if o.get("coverage")=="upper" and not step.get("supports_only")],
                                              "rigid_bones":rigid_bones,"shoulder_bindings":shoulder_bindings,"surface_mounts":surface_mounts,"camera":camera,
                                              "tone":tones,"tone_python":sys.executable,"shaft_profiles":shaft_profiles,
                                              "native":{n:p for n,p in native.items() if n in baked},
                                              "base":str(base_path), "body":body_node,"scalp_paint":scalp_paint,
                                              "unlit_hair":sorted(unlit_hair),
                                              "layers":layers, "poses":poses, "skin_shells":list(skin_anchors),
                                              "bands":{n:closed for n,closed in band_closed.items() if n in baked},
                                              "buckles":{n:data for n,data in band_buckles.items() if n in baked},
                                              "weights":bindings, "hair_bones":hair_bones, "wraps":list(wrap_rims),
                                              "objects":{n:r["pieces"] for n,r in results.items() if "pieces" in r},
                                              "max_influences":step.get("max_influences",4)})
    spatial.run_blender(dest, "capabilities/objectfit/scene.py")
    pose_results = json.loads((dest / "poses.json").read_text())
    report["poses"] = pose_results
    if stack is not None:
        report["stack"] = json.loads((dest/"stack.json").read_text())
    checked_wraps = {o["name"]:o["coverage"] for o in objects if o.get("coverage") and o["name"] in wrap_rims}
    if checked_wraps:
        from .wrap_module.proof import coverage_proof
        report["coverage_pixels"] = coverage_proof(dest,camera,marks,rest_joints,checked_wraps)
        report["coverage_retry"] = any(value for piece in report["coverage_pixels"]["rest"].values()
                                       for view in piece.values() for value in view.values())
    if band_rails:
        stats = json.loads((dest / "band-lengths.json").read_text())
        report["band_pose_strain"] = stats
        stretched = [pose for pose, rows in stats.items()
                     if any(row["length_change_percent"] > 2.5 or row["segment_p95_percent"] > 4.
                            for row in rows.values())]
    else:
        stretched = []
    if skin_anchors:
        for name, morphs in json.loads((dest / "skin-morphs.json").read_text()).items():
            mode = next((key for key in ("wrap","close","close_hair","shoulders") if key in results[name]), None)
            if mode is None:
                results[name]["inherited_shapes"] = morphs
                continue
            results[name][mode]["inherited_shapes" if mode in {"wrap","shoulders"} else "inherited_face_shapes"] = morphs
    visibility = json.loads((dest / "body-visibility.json").read_text())
    report["covered_body_faces"] = {pose:len(ids) for pose,ids in visibility.items()}
    report["exported_hidden_body_faces"] = json.loads((dest / "body-cover-count.json").read_text())
    output = dest / "fitted.glb"
    doc, blob, _ = glbcheck._parse_glb_container(output)
    preserve_corrective_drivers(base_doc,doc,blob,output)
    names = {n["name"] for n in doc["nodes"] if "skin" in n and "name" in n}
    if not set(baked) <= names:
        raise ValueError("Export lost a garment's transferred skin")
    if stack is not None:
        from rigging import write_glb
        from .stack import full_scenes

        write_glb(output, full_scenes(doc), blob)
        if "standing" in report and not any(a.get("name")=="standing" for a in doc.get("animations",[])):
            from finer_skin import File
            from .standing import add_standing

            rig = File(output)
            add_standing(rig,report["standing"]["degrees"])
            rig.save(output)
    failed = [pose for pose, fitted in pose_results.items()
              if any(count > 0 for piece in fitted.values() for count in piece.values())]
    report["collision_poses"] = failed
    approved = set(step.get("required_poses", []))
    finished = {name.split("@")[0] for name in pose_results}
    report["missing_approved_poses"] = sorted(approved-finished)
    report["hair_label_retry"] = [f"{name}/{failure}" for name,row in results.items()
                                  for failure in row.get("long_hair",{}).get("label_review",{}).get("retry",[])]
    report["hair_colour_retry"] = [
        f"{name}/{angle}"
        for name,row in results.items()
        for angle,value in row.get("long_hair",{}).get("cap",{}).get("page_colour",{}).items()
        if isinstance(value,dict) and "delta_Lab" in value and (
            np.linalg.norm(value["delta_Lab"])>3. or value["lit_p99_channel"]>=245.)
    ]
    if (tone_path := dest/"tone.json").is_file():
        report["tone"] = json.loads(tone_path.read_text())
        report["paint_rebuild"] = report["tone"].pop("_rebuild", {})
    exposure = None
    if stack is not None and step.get("check_exposure", True):
        exposure = report["stack"]["exposure"] = {}
    necks = [item["name"] for item in objects if item.get("neck_band")]
    render_proofs(dest, camera, neutral=bool(hair_bindings), exposure=exposure, necks=necks)
    if "tone" in report and (dest/"tone-positions.npz").exists():
        from .tone import rendered_regions
        with np.load(dest/"tone-positions.npz") as sample_positions:
            report["tone_retry"] = rendered_regions(report["tone"],sample_positions,dest/"proof")
    if stack is not None:
        from .stiff import paint_proof

        for item in objects:
            result = results[item["name"]]
            if "stiff_fit" in result or result.get("paint")=="native_texture":
                if item["name"] in report.get("tone",{}) or any(label in report.get("tone",{}) for label in result["pieces"]):
                    continue
                parts = {label:baked[label] for label in result["pieces"]}
                result["rendered_material_L"] = paint_proof(parts,camera,item.get("paint_sources",[]),
                                                            dest/"proof",item.get("material_marks",{}))
    if stack is not None:
        from .front_match import check_artwork
        from .visible_change import compare, check_hem
        if (dest/"waist.json").exists():
            report["waist"] = json.loads((dest/"waist.json").read_text())
        report["hem_width"] = check_hem(dest/"proof",inventory.parent,wrap_options)
        report["front_artwork"] = check_artwork(dest/"proof",inventory.parent,results,camera["views"])
        report["visibility"] = compare(dest/"proof",step.get("accepted_proof"),inventory.parent)
        spatial.write_json(dest/"visible-pixels.json",report["visibility"])
    from .verdict import judge
    judge(report, pose_results, stretched)
    spatial.write_json(dest / "fit.json", report_values(report))
    spatial.write_json(dest / "step.json", {key: report[key] for key in (
        "drawings_disagree", "profile_depth_review", "needs_review"
    )})
    groups = {item["name"]:{n:baked[n] for n in results[item["name"]]["pieces"]}
              for item in objects if "pieces" in results[item["name"]]}
    state_options = {"angles": (0,), "size": (700, 1040)} if stack is not None else {}
    render_states(dest / "review.png", groups, base, camera, order=list(groups),
                  complete=report["status"]=="pass", **state_options)
    if return_review:
        return report
    if report["status"]!="pass":
        raise ValueError(f"Step 6 {report['status']}: {report.get('reason','one or more pieces could not be fitted')}. See fit.json.")
    return output


def render_proofs(dest, camera, *, neutral=False, exposure=None, necks=()):
    proofs = dest / "proof"
    proofs.mkdir(exist_ok=True)
    poses = json.loads((dest / "pose-graphics.json").read_text())
    binding = dest / "binding.json"
    trim = json.loads(binding.read_text()).get("trim",{}) if binding.is_file() else {}
    for neck in necks:
        trim.setdefault(neck, {})["body"] = "neck"
    size = camera["image_size"]
    views = camera["views"]
    textures = {}
    for path in dest.glob("wrap-texture-*.png"):
        with Image.open(path) as item:
            textures[path.stem.removeprefix("wrap-texture-")] = np.asarray(item.convert("RGB"))
    native = {int(path.stem.removeprefix("native-colour-")):np.load(path)
              for path in dest.glob("native-colour-*.npy")}
    rest = {}
    if exposure is not None and (dest/"tuck-check.npz").exists():
        with np.load(dest/"tuck-check.npz") as saved:
            rest = dict(saved)
    for name, path in poses.items():
        with np.load(dest / (path + ".npz")) as source:
            data = dict(source, **rest)
            model = trimesh.Trimesh(data["points"], data["faces"], process=False,
                                    vertex_colors=data["colors"] if "colors" in data else None)
        def photo(view, target):
            if (textures or native) and "face_uv" in data:
                from .wrap_module.proof import textured_proof
                return textured_proof(model,data,camera,view,textures,native,proofs/"owners"/target.name,trim,exposure,name)
            return rendered(model,camera,view,size,smooth=True,neutral=neutral)

        for angle in ("000","090","180"):
            if angle in views:
                target = proofs / f"pose_{name}_{angle}.png"
                photo(views[angle], target).save(target)
        if name == ("standing" if "standing" in poses else "rest"):
            default = views.get("000", next(iter(views.values())))
            for turn in range(0, 360, 45):
                angle = f"{turn:03d}"
                view = views.get(angle, dict(default,turn=turn))
                target = proofs / f"turn_{angle}.png"
                if angle in ("000","090","180") and angle in views:
                    shutil.copyfile(proofs / f"pose_{name}_{angle}.png", target)
                    for ext in (".png", ".json"):
                        source = proofs/"owners"/f"pose_{name}_{angle}{ext}"
                        if source.is_file():
                            shutil.copyfile(source, source.with_name(target.stem+ext))
                else:
                    photo(view, target).save(target)
