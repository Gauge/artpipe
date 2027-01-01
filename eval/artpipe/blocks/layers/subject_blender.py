"""Multi-pass headless Blender Cycles renderer for `layer_subjects` exact layer stacks.

For every scene, renders with the exact same 3D camera, world HDRI, and directional key light:
1. Clean unoccluded, unshadowed background (`bg_rgb`, opaque `H x W x 3`).
2. Complete amodal straight-RGBA (`fg_rgb`, `alpha`) of each placed subject rendered ALONE over
   transparent vacuum (`film_transparent = True`, float32 OpenEXR unpremultiplied in linear light),
   preserving intra-object self-shadowing, glass/amber transmission, and specular highlights while
   excluding inter-object indirect bounce light and cross-object cast shadows.
3. Exact 2D amodal submesh part masks (`{part_name: mask_u8}`) for multi-part 3D assets.
4. Per-object ray-traced receiver cast shadow (`shadow_rgba`, `blend='multiply'`), rendered with
   `visible_camera = False` and `visible_shadow = True` onto a Lambertian receiver copy of the ground
   and back wall so the cast shadow continues cleanly underneath the caster with zero footprint hole.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (HERE, ROOT / "tools/artpipe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import subject_assets  # noqa: E402


BLENDER_MULTI_WORKER = r'''
import json, math, os, random, re, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

manifest_path = Path(sys.argv[sys.argv.index("--") + 1])
cfg = json.loads(manifest_path.read_text(encoding="utf-8"))
subjects_dir = Path(cfg["subjects_dir"]) if cfg.get("subjects_dir") else None
assets_home = Path(cfg["assets_home"]) if cfg.get("assets_home") else None
threads = int(cfg.get("threads", 24))
synthetic_fallback = bool(cfg.get("synthetic_fallback", False))
exr_scratch = Path(cfg["exr_scratch"])
exr_scratch.mkdir(parents=True, exist_ok=True)


def linear_to_srgb_u8(lin):
    c = np.clip(lin, 0.0, None)
    c = np.where(c > 0.85, 0.85 + 0.15 * (1.0 - np.exp(-(c - 0.85) * 2.1)), c)
    c = np.clip(c, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * (np.maximum(c, 1e-12) ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def purge_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for col in list(bpy.data.collections):
        if col != bpy.context.scene.collection:
            bpy.data.collections.remove(col)
    for block_list in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.armatures,
                       bpy.data.cameras, bpy.data.lights, bpy.data.curves, bpy.data.worlds):
        for b in list(block_list):
            if b.users == 0:
                try:
                    block_list.remove(b)
                except Exception:
                    pass


def setup_render(width, height, samples=18):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.adaptive_min_samples = 6
    sc.cycles.max_bounces = 3
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 4
    sc.cycles.transparent_max_bounces = 6
    sc.cycles.volume_bounces = 0
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.cycles.use_denoising = True
    except Exception:
        sc.cycles.use_denoising = False
    sc.cycles.sample_clamp_direct = 5.0
    sc.cycles.sample_clamp_indirect = 2.0
    sc.cycles.filter_width = 1.30
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    sc.render.resolution_percentage = 100
    sc.render.resolution_x = int(width)
    sc.render.resolution_y = int(height)
    sc.render.use_persistent_data = True
    sc.render.use_compositing = False
    sc.render.use_sequencer = False
    sc.render.dither_intensity = 0.0
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "32"
    # Scratch EXRs are read back immediately. Uncompressed float32 preserves the same pixels.
    sc.render.image_settings.exr_codec = "NONE"
    return sc


def render_exr_rgba(sc, tag):
    exr_p = exr_scratch / f"{tag}.exr"
    sc.render.filepath = str(exr_p)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(exr_p), check_existing=False)
    w, h = img.size
    pixels = np.empty(h * w * 4, dtype=np.float32)
    img.pixels.foreach_get(pixels)
    arr = pixels.reshape((h, w, 4))[::-1]
    bpy.data.images.remove(img)
    try:
        exr_p.unlink()
    except OSError:
        pass
    return arr


def set_camera_visibility(obj, vis):
    if hasattr(obj, "visible_camera"):
        obj.visible_camera = vis
    if hasattr(obj, "cycles_visibility"):
        obj.cycles_visibility.camera = vis


def make_procedural_mat(name, kind, seed):
    rng = random.Random(seed)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")

    if kind == "meadow_ground":
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 3.6 + rng.uniform(-0.6, 0.8)
        noise.inputs["Detail"].default_value = 7.0
        noise.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.28
        ramp.color_ramp.elements[0].color = (0.14, 0.27, 0.11, 1.0)
        ramp.color_ramp.elements[1].position = 0.72
        ramp.color_ramp.elements[1].color = (0.34, 0.44, 0.18, 1.0)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.88
    elif kind in ("courtyard_ground", "street_ground"):
        brick = nt.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.5
        brick.inputs["Scale"].default_value = 4.5 if kind == "courtyard_ground" else 3.2
        brick.inputs["Mortar Size"].default_value = 0.025
        if kind == "courtyard_ground":
            brick.inputs["Color1"].default_value = (0.48, 0.43, 0.36, 1.0)
            brick.inputs["Color2"].default_value = (0.38, 0.35, 0.30, 1.0)
            brick.inputs["Mortar"].default_value = (0.24, 0.22, 0.20, 1.0)
        else:
            brick.inputs["Color1"].default_value = (0.22, 0.23, 0.25, 1.0)
            brick.inputs["Color2"].default_value = (0.27, 0.28, 0.30, 1.0)
            brick.inputs["Mortar"].default_value = (0.16, 0.17, 0.18, 1.0)
        nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
        nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.82
    elif kind == "interior_floor":
        brick = nt.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.5
        brick.inputs["Scale"].default_value = 5.5
        brick.inputs["Brick Width"].default_value = 0.85
        brick.inputs["Row Height"].default_value = 0.18
        brick.inputs["Mortar Size"].default_value = 0.012
        brick.inputs["Color1"].default_value = (0.38, 0.24, 0.14, 1.0)
        brick.inputs["Color2"].default_value = (0.46, 0.30, 0.17, 1.0)
        brick.inputs["Mortar"].default_value = (0.18, 0.11, 0.07, 1.0)
        nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
        nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.38
    elif kind == "harbor_water":
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 7.5
        noise.inputs["Detail"].default_value = 5.0
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (0.06, 0.20, 0.30, 1.0)
        ramp.color_ramp.elements[1].position = 0.78
        ramp.color_ramp.elements[1].color = (0.15, 0.36, 0.46, 1.0)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.18
    elif kind == "backdrop_wall":
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        # Map world (X, Z, Y) into Brick Texture so vertical walls have true horizontal masonry courses!
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(geo.outputs["Position"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], comb.inputs["X"])
        nt.links.new(sep.outputs["Z"], comb.inputs["Y"])
        nt.links.new(sep.outputs["Y"], comb.inputs["Z"])
        brick = nt.nodes.new("ShaderNodeTexBrick")
        brick.offset = 0.5
        brick.inputs["Scale"].default_value = 2.4
        brick.inputs["Brick Width"].default_value = 0.65
        brick.inputs["Row Height"].default_value = 0.28
        brick.inputs["Mortar Size"].default_value = 0.018
        hue = rng.choice([
            ((0.40, 0.35, 0.29, 1.0), (0.33, 0.29, 0.24, 1.0)),
            ((0.31, 0.36, 0.42, 1.0), (0.26, 0.31, 0.37, 1.0)),
            ((0.42, 0.28, 0.23, 1.0), (0.34, 0.23, 0.19, 1.0)),
        ])
        brick.inputs["Color1"].default_value = hue[0]
        brick.inputs["Color2"].default_value = hue[1]
        brick.inputs["Mortar"].default_value = (0.22, 0.21, 0.19, 1.0)
        nt.links.new(comb.outputs["Vector"], brick.inputs["Vector"])
        nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.84
    return mat


def build_environment(sc, env_kind, seed):
    rng = random.Random(seed)
    bg_meshes = []

    # World HDRI + sky lighting
    world = bpy.data.worlds.new("SceneWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    w_out = nt.nodes.new("ShaderNodeOutputWorld")
    w_bg = nt.nodes.new("ShaderNodeBackground")
    hdri_name = "venice_sunset.hdr" if env_kind in ("street", "harbor") else "kiara_1_dawn.hdr"
    hdr_path = assets_home / "data/artpipe/corpus/sources" / hdri_name if assets_home else None
    w_strength = 0.65 if env_kind == "interior" else 0.78
    w_bg.inputs["Strength"].default_value = w_strength
    if hdr_path and hdr_path.is_file():
        env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
        env_tex.image = bpy.data.images.load(str(hdr_path))
        nt.links.new(env_tex.outputs["Color"], w_bg.inputs["Color"])
    else:
        w_bg.inputs["Color"].default_value = (0.58, 0.66, 0.78, 1.0)
    nt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    # Key SUN light (shared across background, isolated objects, and receiver shadow pass!)
    sun_az = rng.uniform(-0.55, 0.55)
    bpy.ops.object.light_add(type="SUN", location=(3.2, -3.0, 5.0), rotation=(0.78, 0.16, 0.48 + sun_az * 0.3))
    key_sun = bpy.context.object
    key_sun.data.energy = 1.65 if env_kind == "interior" else 2.15
    key_sun.data.angle = 0.085

    # Soft fill light from opposite side
    bpy.ops.object.light_add(type="AREA", location=(-3.5, -2.8, 2.8), rotation=(1.05, -0.25, -0.55))
    fill_light = bpy.context.object
    fill_light.data.energy = 42.0 if env_kind == "interior" else 26.0
    fill_light.data.size = 3.5

    # Ground plane
    bpy.ops.mesh.primitive_plane_add(size=22.0, location=(0.0, 2.0, 0.0))
    ground = bpy.context.object
    ground.name = "EnvGround"
    if env_kind == "meadow":
        ground.data.materials.append(make_procedural_mat("MeadowMat", "meadow_ground", seed))
        # Distant rolling hills
        for hi, (hx, hy, hr) in enumerate(((-2.8, 6.8, 2.4), (1.9, 7.4, 2.9), (0.1, 8.2, 3.2))):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=hr, segments=32, ring_count=16, location=(hx, hy, -hr * 0.52))
            hill = bpy.context.object
            hill.scale = (1.6, 0.9, 0.58)
            hill.data.materials.append(make_procedural_mat(f"HillMat_{hi}", "meadow_ground", seed + hi + 11))
            bg_meshes.append(hill)
    elif env_kind == "courtyard":
        ground.data.materials.append(make_procedural_mat("CourtMat", "courtyard_ground", seed))
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 4.2, 1.35))
        wall = bpy.context.object
        wall.scale = (14.0, 0.25, 2.7)
        wall.data.materials.append(make_procedural_mat("CourtWall", "backdrop_wall", seed + 7))
        bg_meshes.append(wall)
    elif env_kind == "street":
        ground.data.materials.append(make_procedural_mat("StreetMat", "street_ground", seed))
        # Sidewalk curb + backdrop wall
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 2.9, 0.06))
        curb = bpy.context.object
        curb.scale = (16.0, 2.4, 0.12)
        curb.data.materials.append(make_procedural_mat("CurbMat", "courtyard_ground", seed + 3))
        bg_meshes.append(curb)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 4.6, 2.0))
        wall = bpy.context.object
        wall.scale = (16.0, 0.3, 4.0)
        wall.data.materials.append(make_procedural_mat("StreetWall", "backdrop_wall", seed + 19))
        bg_meshes.append(wall)
    elif env_kind == "interior":
        ground.data.materials.append(make_procedural_mat("WoodFloor", "interior_floor", seed))
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 2.65, 1.85))
        wall = bpy.context.object
        wall.scale = (12.0, 0.2, 3.7)
        wall.data.materials.append(make_procedural_mat("RoomWall", "backdrop_wall", seed + 29))
        bg_meshes.append(wall)
        # Baseboard trim
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 2.53, 0.12))
        trim = bpy.context.object
        trim.scale = (12.0, 0.06, 0.24)
        trim.data.materials.append(make_procedural_mat("RoomTrim", "interior_floor", seed + 31))
        bg_meshes.append(trim)
    elif env_kind == "harbor":
        ground.data.materials.append(make_procedural_mat("HarborWater", "harbor_water", seed))
        # Wooden pier deck in foreground (y <= 0.45)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.85, -0.03))
        pier = bpy.context.object
        pier.scale = (14.0, 2.6, 0.08)
        pier.data.materials.append(make_procedural_mat("PierWood", "interior_floor", seed + 41))
        bg_meshes.append(pier)

    bg_meshes.insert(0, ground)
    shadow_tint = (108, 100, 94) if env_kind == "interior" else (88, 98, 122)
    return bg_meshes, world, w_bg, w_strength, key_sun, fill_light, shadow_tint


def build_synthetic_subject(category, seed):
    """Articulated multi-part 3D assembly used ONLY in offline unit tests (`synthetic_fallback=True`)."""
    rng = random.Random(seed)
    created = []
    col_a = (rng.uniform(0.25, 0.85), rng.uniform(0.25, 0.80), rng.uniform(0.25, 0.85), 1.0)
    col_b = (rng.uniform(0.18, 0.65), rng.uniform(0.20, 0.65), rng.uniform(0.20, 0.70), 1.0)

    def make_mat(nm, c):
        m = bpy.data.materials.new(nm)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = c
        bsdf.inputs["Roughness"].default_value = 0.45
        return m

    ma, mb = make_mat("SynA", col_a), make_mat("SynB", col_b)
    if category == "animal":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0, 0, 0.55))
        body = bpy.context.object; body.name = "syn_body"; body.scale = (0.7, 1.2, 0.65); body.data.materials.append(ma)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.22, location=(0, -0.45, 0.78))
        head = bpy.context.object; head.name = "syn_head"; head.data.materials.append(mb)
        created.extend([body, head])
        for lx, ly in ((-0.18, -0.25), (0.18, -0.25), (-0.18, 0.25), (0.18, 0.25)):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=0.48, location=(lx, ly, 0.24))
            leg = bpy.context.object; leg.name = "syn_leg"; leg.data.materials.append(mb); created.append(leg)
    elif category == "vehicle":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.36))
        ch = bpy.context.object; ch.name = "syn_chassis"; ch.scale = (0.85, 1.55, 0.36); ch.data.materials.append(ma)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -0.05, 0.68))
        cab = bpy.context.object; cab.name = "syn_cabin"; cab.scale = (0.72, 0.85, 0.30); cab.data.materials.append(mb)
        created.extend([ch, cab])
        for wx, wy in ((-0.44, -0.48), (0.44, -0.48), (-0.44, 0.48), (0.44, 0.48)):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.18, depth=0.14, location=(wx, wy, 0.18), rotation=(0, math.pi/2, 0))
            wh = bpy.context.object; wh.name = "syn_wheel"; wh.data.materials.append(mb); created.append(wh)
    else:
        bpy.ops.mesh.primitive_cylinder_add(radius=0.34, depth=0.95, location=(0, 0, 0.48))
        base = bpy.context.object; base.name = "syn_base"; base.data.materials.append(ma)
        bpy.ops.mesh.primitive_cone_add(radius1=0.46, radius2=0.06, depth=0.62, location=(0, 0, 1.22))
        top = bpy.context.object; top.name = "syn_top"; top.data.materials.append(mb)
        created.extend([base, top])
    return created


def evaluated_bbox(meshes):
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    mins, maxs = [], []
    for o in meshes:
        eo = o.evaluated_get(deps)
        try:
            me = eo.to_mesh()
        except Exception:
            me = None
        if me is not None and len(me.vertices) > 0:
            nv = len(me.vertices)
            buf = np.empty(nv * 3, dtype=np.float32)
            me.vertices.foreach_get("co", buf)
            pts = buf.reshape((nv, 3))
            mw = np.array(eo.matrix_world, dtype=np.float32)
            wpts = pts @ mw[:3, :3].T + mw[:3, 3]
            mins.append(wpts.min(axis=0))
            maxs.append(wpts.max(axis=0))
            eo.to_mesh_clear()
        else:
            corners = np.array([list(o.matrix_world @ Vector(c)) for c in o.bound_box], dtype=np.float32)
            mins.append(corners.min(axis=0))
            maxs.append(corners.max(axis=0))
    mn = np.min(np.stack(mins, axis=0), axis=0)
    mx = np.max(np.stack(maxs, axis=0), axis=0)
    return float(mn[0]), float(mn[1]), float(mn[2]), float(mx[0]), float(mx[1]), float(mx[2])


def load_and_place_object(sc, p_cfg, asset_cfg, idx):
    before = set(bpy.data.objects)
    rel = asset_cfg["rel_path"]
    if asset_cfg["source_root"] == "assets":
        fpath = (assets_home / rel) if assets_home else None
    else:
        fpath = (subjects_dir / rel) if subjects_dir else None

    if fpath is not None and fpath.is_file():
        bpy.ops.import_scene.gltf(filepath=str(fpath))
        new_objs = [o for o in bpy.data.objects if o not in before]
    elif synthetic_fallback:
        new_objs = build_synthetic_subject(asset_cfg["category"], int(p_cfg["seed"]))
    else:
        raise FileNotFoundError(f"Missing required 3D subject asset: {fpath} ({asset_cfg['id']})")

    keep_set = set(asset_cfg.get("keep_meshes") or ())
    drop_prefixes = tuple(s.lower() for s in (asset_cfg.get("drop_meshes_prefix") or ()))

    active_meshes = []
    for o in new_objs:
        if o.type != "MESH":
            continue
        base_nm = re.sub(r"\.\d+$", "", o.name)
        low_nm = base_nm.lower()
        hide = False
        if base_nm.startswith("Icosphere"):
            hide = True
        elif keep_set and base_nm not in keep_set:
            hide = True
        elif drop_prefixes and any(low_nm.startswith(pref) for pref in drop_prefixes):
            hide = True
        if hide:
            o.hide_render = True
            o.hide_viewport = True
        else:
            active_meshes.append(o)

    if not active_meshes:
        active_meshes = [o for o in new_objs if o.type == "MESH" and not o.name.startswith("Icosphere")]
        for o in active_meshes:
            o.hide_render = False

    # Parent top-level imported objects under a fresh identity Empty so rigs & transforms scale together cleanly
    root = bpy.data.objects.new(f"SubjectRoot_{idx}_{p_cfg['name']}", None)
    sc.collection.objects.link(root)
    bpy.context.view_layer.update()
    new_set = set(new_objs)
    for o in new_objs:
        if o.parent is None or o.parent not in new_set:
            mw = o.matrix_world.copy()
            o.parent = root
            o.matrix_parent_inverse = root.matrix_world.inverted()
            o.matrix_world = mw

    # 1. Yaw rotation
    yaw = float(asset_cfg.get("yaw_offset_deg", 0.0)) + float(p_cfg.get("yaw_deg", 0.0))
    root.rotation_euler = (0.0, 0.0, math.radians(yaw))
    # 2. Scale to target_height * scale
    xmin, ymin, zmin, xmax, ymax, zmax = evaluated_bbox(active_meshes)
    cur_h = max(zmax - zmin, 1e-4)
    desired_h = float(asset_cfg["target_height"]) * float(p_cfg.get("scale", 1.0))
    s = desired_h / cur_h
    root.scale = (s, s, s)
    # 3. Align horizontal center to (x, y) and base to z
    xmin, ymin, zmin, xmax, ymax, zmax = evaluated_bbox(active_meshes)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    root.location += Vector((float(p_cfg["x"]) - cx, float(p_cfg["y"]) - cy, float(p_cfg.get("z", 0.0)) - zmin))
    bpy.context.view_layer.update()
    return root, active_meshes


# Distinct part-ID palette (linear float RGB, well separated for nearest-color decode)
PART_PALETTE = [
    (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0),
    (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 0.5, 0.0), (0.5, 0.0, 1.0),
    (0.0, 0.5, 1.0), (0.5, 1.0, 0.0),
]


for job in cfg["jobs"]:
    purge_scene()
    w, h = job["size"]
    sc = setup_render(w, h, samples=26)
    bg_meshes, world, w_bg, w_strength, key_sun, fill_light, shadow_tint = build_environment(
        sc, job["environment"], int(job["seed"])
    )

    # Camera setup
    cam_data = bpy.data.cameras.new("SceneCam")
    cam_data.lens = float(job.get("lens_mm", 50.0))
    cam = bpy.data.objects.new("SceneCam", cam_data)
    sc.collection.objects.link(cam)
    cam.location = Vector((0.0, -float(job["cam_dist"]), float(job["cam_elev"])))
    target = Vector((0.0, 0.20, float(job["cam_target_z"])))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    # Load all foreground objects once so shared camera/lights/geometry are frozen
    groups = []
    for idx, p_cfg in enumerate(job["placements"]):
        asset_cfg = cfg["assets"][p_cfg["subject_id"]]
        root, meshes = load_and_place_object(sc, p_cfg, asset_cfg, idx)
        groups.append((p_cfg, asset_cfg, root, meshes))

    # ---- PASS 0: Clean unoccluded, unshadowed background ----
    is_photo = job.get("style") in ("photoreal", "painterly")
    beauty_spp = 18 if is_photo else 12
    for _, _, _, meshes in groups:
        for m in meshes:
            m.hide_render = True
    for bm in bg_meshes:
        bm.hide_render = False
    sc.render.film_transparent = False
    sc.cycles.samples = 16 if is_photo else 10
    bg_exr = render_exr_rgba(sc, f"{job['id']}_bg")
    bg_u8 = linear_to_srgb_u8(bg_exr[..., :3])

    # ---- PASSES 1..N: Complete amodal isolated render per object (plus submesh part-ID pass) ----
    for bm in bg_meshes:
        bm.hide_render = True
    sc.render.film_transparent = True
    sc.cycles.film_transparent_glass = True

    npz_payload = {
        "bg_rgb": bg_u8,
        "shadow_tint": np.array(shadow_tint, dtype=np.uint8),
    }

    for idx, (p_cfg, asset_cfg, _, meshes) in enumerate(groups):
        for j, (_, _, _, other_m) in enumerate(groups):
            hide_o = (j != idx)
            for m in other_m:
                m.hide_render = hide_o
                set_camera_visibility(m, True)

        sc.cycles.samples = beauty_spp
        sc.cycles.max_bounces = 3 if is_photo else 2
        sc.cycles.filter_width = 1.30
        obj_exr = render_exr_rgba(sc, f"{job['id']}_obj_{idx}")
        a = np.clip(obj_exr[..., 3], 0.0, 1.0)
        a = np.where(a < (1.0 / 255.0), 0.0, a)
        rgb_lin = np.where(a[..., None] > 1e-5, obj_exr[..., :3] / np.maximum(a[..., None], 1e-5), 0.0)
        fg_u8 = linear_to_srgb_u8(rgb_lin)
        a_u8 = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
        npz_payload[f"obj_{idx}_fg"] = fg_u8
        npz_payload[f"obj_{idx}_alpha"] = a_u8

        # Optional 1-sample flat emission submesh part-ID pass
        sub_map = asset_cfg.get("submesh_parts") or []
        if sub_map and len(meshes) > 1 and np.any(a_u8 > 0):
            part_names = []
            for _, pnm in sub_map:
                if pnm not in part_names:
                    part_names.append(pnm)
            saved_mats = []
            part_mats = {}
            for pi, pnm in enumerate(part_names[:len(PART_PALETTE)]):
                pm = bpy.data.materials.new(f"PartID_{idx}_{pnm}")
                pm.use_nodes = True
                pnt = pm.node_tree
                pnt.nodes.clear()
                pout = pnt.nodes.new("ShaderNodeOutputMaterial")
                pem = pnt.nodes.new("ShaderNodeEmission")
                c = PART_PALETTE[pi]
                pem.inputs["Color"].default_value = (c[0], c[1], c[2], 1.0)
                pnt.links.new(pem.outputs["Emission"], pout.inputs["Surface"])
                part_mats[pnm] = (pi, pm)

            matched_any = False
            for m in meshes:
                orig = list(m.data.materials)
                saved_mats.append((m, orig))
                low = re.sub(r"\.\d+$", "", m.name).lower()
                chosen = None
                for sub_k, pnm in sub_map:
                    if sub_k in low and pnm in part_mats:
                        chosen = part_mats[pnm][1]
                        matched_any = True
                        break
                m.data.materials.clear()
                if chosen is not None:
                    m.data.materials.append(chosen)

            if matched_any:
                prev_denoise = sc.cycles.use_denoising
                sc.cycles.use_denoising = False
                w_bg.inputs["Strength"].default_value = 0.0
                key_sun.hide_render = True
                fill_light.hide_render = True
                sc.cycles.samples = 1
                sc.cycles.use_adaptive_sampling = False
                sc.cycles.max_bounces = 0
                sc.cycles.filter_width = 0.01
                pid_exr = render_exr_rgba(sc, f"{job['id']}_pid_{idx}")
                pa = pid_exr[..., 3] > 0.5
                prgb = np.where(pa[..., None], pid_exr[..., :3] / np.maximum(pid_exr[..., 3:4], 1e-4), 0.0)
                pal = np.array([PART_PALETTE[i] for i in range(len(part_mats))], dtype=np.float32)
                d2 = np.sum((prgb[..., None, :] - pal[None, None, :, :]) ** 2, axis=-1)
                nearest = np.argmin(d2, axis=-1)
                min_d2 = np.min(d2, axis=-1)
                valid_px = pa & (min_d2 < 0.18) & (a_u8 > 0)
                for pnm, (pi, _) in part_mats.items():
                    pmask = (valid_px & (nearest == pi)).astype(np.uint8) * 255
                    if np.any(pmask):
                        npz_payload[f"obj_{idx}_part__{pnm}"] = pmask

                w_bg.inputs["Strength"].default_value = w_strength
                key_sun.hide_render = False
                fill_light.hide_render = False
                sc.cycles.use_adaptive_sampling = True
                sc.cycles.use_denoising = prev_denoise

            for m, orig in saved_mats:
                m.data.materials.clear()
                for om in orig:
                    m.data.materials.append(om)

    # ---- SHADOW PASSES 1..N: Ray-traced receiver cast shadow per object (`visible_camera = False`) ----
    white_mat = bpy.data.materials.new("ShadowReceiverWhite")
    white_mat.use_nodes = True
    wnt = white_mat.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputMaterial")
    wdiff = wnt.nodes.new("ShaderNodeBsdfDiffuse")
    wdiff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    wnt.links.new(wdiff.outputs["BSDF"], wout.inputs["Surface"])

    for bm in bg_meshes:
        bm.hide_render = False
        bm.data.materials.clear()
        bm.data.materials.append(white_mat)
    for _, _, _, meshes in groups:
        for m in meshes:
            m.hide_render = True

    w_bg.inputs["Strength"].default_value = 0.0
    fill_light.hide_render = True
    key_sun.hide_render = False
    key_sun.data.angle = 0.0   # Point-direction sun ray: zero Monte Carlo penumbra noise at 2 spp!
    sc.render.film_transparent = False
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.samples = 2
    sc.cycles.max_bounces = 0
    sc.cycles.filter_width = 1.25

    lit_exr = render_exr_rgba(sc, f"{job['id']}_sh_lit")
    lit_lum = 0.2126 * lit_exr[..., 0] + 0.7152 * lit_exr[..., 1] + 0.0722 * lit_exr[..., 2]
    lit_valid = lit_lum > 0.02

    for idx, (_, _, _, meshes) in enumerate(groups):
        for j, (_, _, _, other_m) in enumerate(groups):
            if j == idx:
                for m in other_m:
                    m.hide_render = False
                    set_camera_visibility(m, False)
            else:
                for m in other_m:
                    m.hide_render = True
                    set_camera_visibility(m, True)

        sh_exr = render_exr_rgba(sc, f"{job['id']}_sh_{idx}")
        sh_lum = 0.2126 * sh_exr[..., 0] + 0.7152 * sh_exr[..., 1] + 0.0722 * sh_exr[..., 2]
        occ = np.where(lit_valid, np.clip(1.0 - (sh_lum / np.maximum(lit_lum, 1e-4)), 0.0, 1.0), 0.0)
        sh_a = np.clip(np.rint(occ * 148.0), 0, 165).astype(np.uint8)
        sh_a[sh_a < 6] = 0
        npz_payload[f"obj_{idx}_shadow_alpha"] = sh_a

    out_npz = Path(job["out_npz"])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(f".{out_npz.name}.tmp.npz")
    np.savez_compressed(tmp_npz, **npz_payload)
    os.replace(tmp_npz, out_npz)
    print("SCENE_RENDER_OK", job["id"], len(groups), flush=True)
'''


def _capped_threads(requested: int = 12) -> int:
    import time
    from capacity import threads

    hr = time.localtime().tm_hour
    cap = 8 if hr >= 23 or hr < 6 else 12
    return max(1, min(int(requested), cap, threads(cap)))


def render_scenes_batch(
    specs: list[subject_assets.SceneSpec],
    cache_dir: Path,
    *,
    subjects_dir: Path | None = None,
    assets_home: Path | None = None,
    synthetic_fallback: bool = False,
    fresh: bool = False,
    threads: int = 12,
    batch_chunk: int = 16,
) -> dict[str, Path]:
    """Render any uncached scenes in persistent headless Blender chunks; returns `{scene_id: npz_path}`."""
    import capacity

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for sp in specs:
        npz_p = cache_dir / f"{sp.id}.npz"
        if fresh or not npz_p.is_file():
            todo.append(sp)

    if todo:
        worker_threads = _capped_threads(threads)
        assets_dict = {
            aid: {
                "id": a.id,
                "category": a.category,
                "rel_path": a.rel_path,
                "source_root": a.source_root,
                "target_height": a.target_height,
                "keep_meshes": list(a.keep_meshes),
                "drop_meshes_prefix": list(a.drop_meshes_prefix),
                "yaw_offset_deg": a.yaw_offset_deg,
                "submesh_parts": [list(pair) for pair in a.submesh_parts],
            }
            for aid, a in subject_assets.SUBJECT_ASSETS.items()
        }
        ocio = (ROOT / "tools/artpipe/sprite.ocio").resolve()
        tmp_base = cache_dir / "_tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)

        for start in range(0, len(todo), batch_chunk):
            chunk = todo[start:start + batch_chunk]
            with tempfile.TemporaryDirectory(dir=str(tmp_base), prefix="subj3d-") as td:
                td_p = Path(td)
                benv = {}
                for k, sub in [("TMPDIR", "tmp"), ("TEMP", "tmp"), ("TMP", "tmp"),
                               ("XDG_CACHE_HOME", "cache"), ("XDG_CONFIG_HOME", "config"),
                               ("XDG_DATA_HOME", "data"), ("BLENDER_USER_CONFIG", "config"),
                               ("BLENDER_USER_SCRIPTS", "scripts"), ("BLENDER_USER_EXTENSIONS", "extensions"),
                               ("PYTHONPYCACHEPREFIX", "cache/pycache")]:
                    p = td_p / sub
                    p.mkdir(parents=True, exist_ok=True)
                    benv[k] = str(p)
                benv["OCIO"] = str(ocio)

                script_path = td_p / "worker.py"
                manifest_path = td_p / "jobs.json"
                script_path.write_text(BLENDER_MULTI_WORKER, encoding="utf-8")

                jobs_json = [
                    {
                        "id": sp.id,
                        "style": sp.style,
                        "size": list(sp.size),
                        "seed": sp.seed,
                        "environment": sp.environment,
                        "cam_dist": sp.cam_dist,
                        "cam_elev": sp.cam_elev,
                        "cam_target_z": sp.cam_target_z,
                        "lens_mm": sp.lens_mm,
                        "out_npz": str((cache_dir / f"{sp.id}.npz").resolve()),
                        "placements": [
                            {
                                "name": pl.name,
                                "subject_id": pl.subject_id,
                                "x": pl.x,
                                "y": pl.y,
                                "z": pl.z,
                                "scale": pl.scale,
                                "yaw_deg": pl.yaw_deg,
                                "seed": sp.seed + pi * 37,
                            }
                            for pi, pl in enumerate(sp.placements)
                        ],
                    }
                    for sp in chunk
                ]
                manifest_path.write_text(
                    json.dumps({
                        "subjects_dir": str(Path(subjects_dir).resolve()) if subjects_dir else None,
                        "assets_home": str(Path(assets_home).resolve()) if assets_home else None,
                        "threads": worker_threads,
                        "synthetic_fallback": synthetic_fallback,
                        "exr_scratch": str((td_p / "exr").resolve()),
                        "assets": assets_dict,
                        "jobs": jobs_json,
                    }),
                    encoding="utf-8",
                )

                cmd = capacity.blender_command(env=benv, root=ROOT)
                if cmd and Path(cmd[0]).name == "flatpak":
                    idx = cmd.index("org.blender.Blender")
                    mounts = [
                        f"--filesystem={td_p.resolve()}:rw",
                        f"--filesystem={cache_dir.resolve()}:rw",
                        f"--filesystem={ocio.parent}:ro",
                    ]
                    if subjects_dir:
                        mounts.append(f"--filesystem={Path(subjects_dir).resolve()}:ro")
                    if assets_home:
                        mounts.append(f"--filesystem={Path(assets_home).resolve()}:ro")
                    cmd[idx:idx] = mounts
                cmd += [
                    "-b", "-t", str(worker_threads), "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                    "--python", str(script_path), "--", str(manifest_path),
                ]

                host_env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
                host_env.update(benv)
                proc = subprocess.run(cmd, env=host_env, capture_output=True, text=True, timeout=900)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Blender subject batch failed (rc={proc.returncode}):\n"
                        f"{proc.stdout[-2500:]}\n{proc.stderr[-2500:]}"
                    )

    return {sp.id: cache_dir / f"{sp.id}.npz" for sp in specs}
