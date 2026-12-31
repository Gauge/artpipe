"""Headless Blender Cycles 3D true-alpha element renderer (`film_transparent = True`, float32 OpenEXR).

Renders 3D elements (`photoreal` and `toon_3d` styles) in one persistent headless Blender batch using
`capacity.blender_command()` (`--unshare=network` when flatpak). Each render is saved as a 32-bit float
RGBA OpenEXR over pure transparent vacuum (`film_transparent = True`, `film_transparent_glass = True`),
unpremultiplied in linear float32 (`rgb_lin = rgb_pre / alpha`) before sRGB conversion so semi-transparent
hair strands, glass, volumetric smoke and motion-blur trails suffer zero backdrop contamination and zero
8-bit unpremultiplication quantization noise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import soft_elements  # noqa: E402


BLENDER_WORKER_SCRIPT = r'''
import json, math, os, random, sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector, Euler

manifest_path = Path(sys.argv[sys.argv.index("--") + 1])
cfg = json.loads(manifest_path.read_text(encoding="utf-8"))
assets_home = Path(cfg["assets_home"]) if cfg.get("assets_home") else None
threads = int(cfg.get("threads", 16))


def linear_to_srgb_u8(lin):
    c = np.clip(lin, 0.0, None)
    # Gentle highlight roll-off above 0.85 so bright HDRI speculars stay crisp without flat clipping
    c = np.where(c > 0.85, 0.85 + 0.15 * (1.0 - np.exp(-(c - 0.85) * 2.2)), c)
    c = np.clip(c, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * (np.maximum(c, 1e-12) ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def clear_scene(samples=32, res=420, motion_blur=False, glass_alpha=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.max_bounces = 6
    sc.cycles.transmission_bounces = 6
    sc.cycles.transparent_max_bounces = 8
    sc.cycles.volume_bounces = 2
    sc.cycles.use_denoising = False
    sc.cycles.sample_clamp_direct = 6.0
    sc.cycles.sample_clamp_indirect = 2.5
    sc.cycles.filter_width = 1.35
    sc.render.threads_mode = "FIXED"
    sc.render.threads = threads
    sc.render.film_transparent = True
    sc.cycles.film_transparent_glass = glass_alpha
    sc.render.use_motion_blur = motion_blur
    if motion_blur:
        sc.render.motion_blur_shutter = 0.85
    sc.render.resolution_percentage = 100
    sc.render.resolution_x = res
    sc.render.resolution_y = res
    sc.render.use_compositing = False
    sc.render.use_sequencer = False
    sc.render.dither_intensity = 0.0
    sc.view_settings.view_transform = "Standard"
    return sc


def add_hdri_or_lights(sc, hdri_name="kiara_1_dawn.hdr", strength=1.15, sun_energy=2.5):
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    hdr_path = assets_home / "data/artpipe/corpus/sources" / hdri_name if assets_home else None
    if hdr_path and hdr_path.is_file():
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdr_path))
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (0.72, 0.78, 0.88, 1.0)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bpy.ops.object.light_add(type="SUN", location=(3.0, -3.5, 4.5), rotation=(0.85, 0.15, 0.55))
    bpy.context.object.data.energy = sun_energy
    bpy.context.object.data.angle = 0.12


def add_camera(sc, loc=(0.0, -3.2, 0.0), target=(0.0, 0.0, 0.0), lens=55.0, ortho_scale=None, dof_fstop=None):
    cam_data = bpy.data.cameras.new("Cam")
    if ortho_scale is not None:
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
    else:
        cam_data.lens = lens
    cam = bpy.data.objects.new("Cam", cam_data)
    sc.collection.objects.link(cam)
    cam.location = Vector(loc)
    direction = Vector(target) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    if dof_fstop is not None:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = direction.length
        cam_data.dof.aperture_fstop = dof_fstop
    sc.camera = cam
    return cam


def new_principled(name, base_color=(0.8, 0.4, 0.2, 1.0), metallic=0.0, roughness=0.35, transmission=0.0, ior=1.45, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = transmission
    elif "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = transmission
    bsdf.inputs["IOR"].default_value = ior
    if "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = alpha
    return mat


def new_toon_mat(name, c_lit, c_mid, c_dark, rim_dark=(0.04, 0.03, 0.05, 1.0), alpha=1.0):
    """Stylized 3-band toon/cel shader with Fresnel dark ink rim for 3D-looking toon assets."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = (0.48, -0.62, 0.62)
    nt.links.new(geo.outputs["Normal"], dot.inputs[0])
    ma = nt.nodes.new("ShaderNodeMapRange")
    ma.inputs["From Min"].default_value = -0.6
    ma.inputs["From Max"].default_value = 0.95
    nt.links.new(dot.outputs["Value"], ma.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = c_dark
    ramp.color_ramp.elements[1].position = 0.36
    ramp.color_ramp.elements[1].color = c_mid
    e2 = ramp.color_ramp.elements.new(0.74)
    e2.color = c_lit
    nt.links.new(ma.outputs["Result"], ramp.inputs["Fac"])

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.28
    rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rim_ramp.color_ramp.interpolation = "LINEAR"
    rim_ramp.color_ramp.elements[0].position = 0.62
    rim_ramp.color_ramp.elements[0].color = (0, 0, 0, 1)
    rim_ramp.color_ramp.elements[1].position = 0.78
    rim_ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

    mix = nt.nodes.new("ShaderNodeMixRGB")
    nt.links.new(rim_ramp.outputs["Color"], mix.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs["Color1"])
    mix.inputs["Color2"].default_value = rim_dark

    if alpha >= 0.999:
        emit = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(mix.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    else:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(mix.outputs["Color"], em.inputs["Color"])
        ms = nt.nodes.new("ShaderNodeMixShader")
        ms.inputs["Fac"].default_value = alpha
        nt.links.new(tr.outputs["BSDF"], ms.inputs[1])
        nt.links.new(em.outputs["Emission"], ms.inputs[2])
        nt.links.new(ms.outputs["Shader"], out.inputs["Surface"])
    return mat


def add_tapered_curve(sc, name, points_radii, mat, bevel_res=3):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 1.0
    cu.bevel_resolution = bevel_res
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(points_radii) - 1)
    for idx, (x, y, z, r) in enumerate(points_radii):
        sp.points[idx].co = (x, y, z, 1.0)
        sp.points[idx].radius = r
    obj = bpy.data.objects.new(name, cu)
    obj.data.materials.append(mat)
    sc.collection.objects.link(obj)
    return obj


def build_scene(kind, seed):
    rng = random.Random(seed)

    if kind == "photo_glass_goblet":
        sc = clear_scene(samples=96, res=420, glass_alpha=True)
        add_hdri_or_lights(sc, "venice_sunset.hdr", strength=1.25, sun_energy=3.0)
        add_camera(sc, loc=(0.0, -3.75, 0.02), target=(0.0, 0.0, -0.02), lens=58.0)
        # Revolved goblet profile
        prof = [(0.0, -0.92), (0.44, -0.92), (0.42, -0.86), (0.08, -0.80), (0.065, -0.22),
                (0.14, -0.10), (0.46, 0.25), (0.50, 0.62), (0.46, 0.88), (0.43, 0.88),
                (0.465, 0.60), (0.42, 0.26), (0.10, -0.06), (0.0, -0.08)]
        cu = bpy.data.curves.new("GobletProfile", "CURVE")
        cu.dimensions = "3D"
        sp = cu.splines.new("POLY")
        sp.points.add(len(prof) - 1)
        for i, (r, z) in enumerate(prof):
            sp.points[i].co = (r, 0.0, z, 1.0)
        gob = bpy.data.objects.new("Goblet", cu)
        sc.collection.objects.link(gob)
        scr = gob.modifiers.new("Screw", "SCREW")
        scr.steps = 56
        scr.render_steps = 56
        glass_mat = bpy.data.materials.new("CrystalGlass")
        glass_mat.use_nodes = True
        nt = glass_mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        gl = nt.nodes.new("ShaderNodeBsdfGlass")
        gl.inputs["Color"].default_value = (0.94, 0.98, 1.0, 1.0)
        gl.inputs["Roughness"].default_value = 0.035
        gl.inputs["IOR"].default_value = 1.52
        nt.links.new(gl.outputs["BSDF"], out.inputs["Surface"])
        gob.data.materials.append(glass_mat)

        # Ruby liquid body inside bowl + solid brass stem collar ring so opaque + translucent coexist
        liq_prof = [(0.0, -0.06), (0.11, -0.04), (0.41, 0.26), (0.45, 0.48), (0.0, 0.47)]
        cu2 = bpy.data.curves.new("LiquidProf", "CURVE")
        cu2.dimensions = "3D"
        sp2 = cu2.splines.new("POLY")
        sp2.points.add(len(liq_prof) - 1)
        for i, (r, z) in enumerate(liq_prof):
            sp2.points[i].co = (r, 0.0, z, 1.0)
        liq = bpy.data.objects.new("Liquid", cu2)
        sc.collection.objects.link(liq)
        scr2 = liq.modifiers.new("Screw", "SCREW")
        scr2.steps = 48
        scr2.render_steps = 48
        liq_mat = new_principled("RubyWine", base_color=(0.72, 0.08, 0.16, 1.0), roughness=0.04, transmission=0.72, ior=1.34)
        liq.data.materials.append(liq_mat)

        bpy.ops.mesh.primitive_torus_add(location=(0, 0, -0.22), major_radius=0.095, minor_radius=0.035)
        ring = bpy.context.object
        ring.data.materials.append(new_principled("GoldCollar", base_color=(0.85, 0.62, 0.22, 1.0), metallic=0.92, roughness=0.18))
        return sc, 1.15

    if kind == "toon_knight_hard":
        sc = clear_scene(samples=36, res=420, glass_alpha=False)
        sc.cycles.max_bounces = 2
        sc.cycles.filter_width = 0.01  # crisp hard silhouette
        add_hdri_or_lights(sc, "kiara_1_dawn.hdr", strength=1.15, sun_energy=2.6)
        add_camera(sc, loc=(1.05, -4.25, 1.30), target=(0.0, 0.0, 1.02), lens=54.0)
        glb = assets_home / "data/artpipe/corpus/sources/Knight.glb"
        bpy.ops.import_scene.gltf(filepath=str(glb))
        return sc, 1.05

    if kind == "photo_hair_tress":
        sc = clear_scene(samples=32, res=420)
        add_hdri_or_lights(sc, "kiara_1_dawn.hdr", strength=1.15, sun_energy=3.2)
        add_camera(sc, loc=(0.0, -2.85, 0.05), target=(0.0, 0.0, 0.0), lens=58.0)
        hair_mat = bpy.data.materials.new("HairBSDF")
        hair_mat.use_nodes = True
        nt = hair_mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        try:
            hbsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
            if "Melanin" in hbsdf.inputs:
                hbsdf.inputs["Melanin"].default_value = 0.58
            if "Roughness" in hbsdf.inputs:
                hbsdf.inputs["Roughness"].default_value = 0.26
            if "Radial Roughness" in hbsdf.inputs:
                hbsdf.inputs["Radial Roughness"].default_value = 0.34
            nt.links.new(hbsdf.outputs["BSDF"], out.inputs["Surface"])
        except Exception:
            hair_mat = new_principled("HairFallback", base_color=(0.28, 0.14, 0.07, 1.0), roughness=0.32)

        # Tortoiseshell barrette clip anchoring 200 wavy 3D hair curves
        bpy.ops.mesh.primitive_cube_add(location=(0.0, -0.04, 0.72), scale=(0.34, 0.06, 0.07))
        clip = bpy.context.object
        clip.data.materials.append(new_principled("Clip", base_color=(0.76, 0.52, 0.18, 1.0), metallic=0.82, roughness=0.22))
        for i in range(210):
            u = (i / 209.0) * 2.0 - 1.0
            fly = i >= 165
            x0 = u * (0.42 if fly else 0.32) + rng.uniform(-0.04, 0.04)
            y0 = rng.uniform(-0.05, 0.05)
            z0 = 0.76 + rng.uniform(-0.04, 0.05)
            phase = u * 2.2 + rng.uniform(-0.6, 0.6)
            length = rng.uniform(1.25, 1.72)
            pts = []
            for k in range(22):
                s = k / 21.0
                ang = phase + s * 4.6
                amp = (0.14 if not fly else 0.24) * (s ** 0.85)
                x = x0 * (1.0 + 0.45 * s) + amp * math.sin(ang)
                y = y0 + 0.10 * math.cos(ang) * s
                z = z0 - s * length
                r = (0.0085 if fly else 0.017) * (1.0 - 0.84 * (s ** 1.1))
                pts.append((x, y, z, max(0.0012, r)))
            add_tapered_curve(sc, f"Strand_{i}", pts, hair_mat, bevel_res=2)
        return sc, 1.12

    if kind == "photo_pine_sprig":
        sc = clear_scene(samples=28, res=420)
        add_hdri_or_lights(sc, "kiara_1_dawn.hdr", strength=1.15, sun_energy=3.0)
        add_camera(sc, loc=(0.0, -2.9, 0.0), target=(0.0, 0.0, 0.0), lens=58.0)
        bark = new_principled("Bark", base_color=(0.24, 0.14, 0.08, 1.0), roughness=0.72)
        needle_mat = new_principled("Needle", base_color=(0.09, 0.30, 0.11, 1.0), roughness=0.32)
        stem = [(-0.72 + 1.44 * (k / 24.0), 0.04 * math.sin(k * 0.3), -0.68 + 1.36 * (k / 24.0) + 0.08 * math.sin(k * 0.22),
                 0.036 * (1.0 - 0.58 * k / 24.0)) for k in range(25)]
        add_tapered_curve(sc, "MainStem", stem, bark, bevel_res=3)
        for i in range(220):
            s = rng.uniform(0.08, 0.98)
            idx = min(len(stem) - 1, int(s * (len(stem) - 1)))
            bx, by, bz, _ = stem[idx]
            phi = i * 2.39996  # golden angle phyllotaxis
            nlen = rng.uniform(0.28, 0.48) * (1.0 - 0.32 * s)
            dx = 0.42 * nlen + 0.72 * nlen * math.cos(phi) * 0.65
            dy = 0.72 * nlen * math.sin(phi) * 0.65
            dz = 0.44 * nlen + 0.35 * nlen * math.cos(phi * 0.7)
            pts = [(bx, by, bz, 0.0085),
                   (bx + dx * 0.55, by + dy * 0.55, bz + dz * 0.6, 0.0062),
                   (bx + dx, by + dy, bz + dz, 0.0018)]
            add_tapered_curve(sc, f"Needle_{i}", pts, needle_mat, bevel_res=1)
        return sc, 1.10

    if kind == "photo_lace_fabric":
        sc = clear_scene(samples=28, res=420)
        add_hdri_or_lights(sc, "venice_sunset.hdr", strength=1.1, sun_energy=2.8)
        add_camera(sc, loc=(0.0, -2.75, 0.35), target=(0.0, 0.0, 0.0), lens=58.0)
        thread_mat = new_principled("SilkThread", base_color=(0.94, 0.90, 0.84, 1.0), roughness=0.45)
        # Woven 3D draped grid of silk threads + picot loops
        def drape(u, v):
            z_fold = 0.12 * math.sin(u * 4.2 + v * 1.5) + 0.07 * math.cos(v * 5.0)
            return (u * 0.86, z_fold, v * 0.86 - 0.06 * u * u)
        for i in range(17):
            u = -1.0 + 2.0 * (i / 16.0)
            pts = [(*drape(u + 0.03 * math.sin(k * 0.8), -1.0 + 2.0 * (k / 28.0)), 0.011 if i in (0, 8, 16) else 0.0065)
                   for k in range(29)]
            add_tapered_curve(sc, f"Warp_{i}", pts, thread_mat, bevel_res=2)
        for j in range(17):
            v = -1.0 + 2.0 * (j / 16.0)
            pts = [(*drape(-1.0 + 2.0 * (k / 28.0), v + 0.03 * math.cos(k * 0.8)), 0.011 if j in (0, 8, 16) else 0.0065)
                   for k in range(29)]
            add_tapered_curve(sc, f"Weft_{j}", pts, thread_mat, bevel_res=2)
        for m in range(12):
            ang = 2 * math.pi * m / 12.0
            cx, cz = 0.52 * math.cos(ang), 0.52 * math.sin(ang)
            ring = [(*drape(cx + 0.16 * math.cos(2 * math.pi * k / 18.0), cz + 0.16 * math.sin(2 * math.pi * k / 18.0)), 0.013)
                    for k in range(19)]
            add_tapered_curve(sc, f"Eyelet_{m}", ring, thread_mat, bevel_res=2)
        return sc, 1.05

    if kind == "photo_volume_plume":
        sc = clear_scene(samples=44, res=420)
        add_hdri_or_lights(sc, "kiara_1_dawn.hdr", strength=1.05, sun_energy=3.8)
        add_camera(sc, loc=(0.0, -3.15, 0.12), target=(0.0, 0.0, 0.08), lens=58.0)
        bpy.ops.mesh.primitive_cylinder_add(location=(0, 0, -0.72), radius=0.34, depth=0.18)
        dish = bpy.context.object
        dish.data.materials.append(new_principled("Brazier", base_color=(0.12, 0.10, 0.10, 1.0), metallic=0.82, roughness=0.36))

        bpy.ops.mesh.primitive_cone_add(location=(0, 0, 0.10), vertices=28, radius1=0.34, radius2=0.76, depth=1.58)
        dom = bpy.context.object
        vmat = bpy.data.materials.new("SmokeVol")
        vmat.use_nodes = True
        nt = vmat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 4.6
        noise.inputs["Detail"].default_value = 8.0
        noise.inputs["Roughness"].default_value = 0.65
        if "Distortion" in noise.inputs:
            noise.inputs["Distortion"].default_value = 1.35
        nt.links.new(tc.outputs["Generated"], noise.inputs["Vector"])

        dx = nt.nodes.new("ShaderNodeMath"); dx.operation = "SUBTRACT"; dx.inputs[1].default_value = 0.5
        dy = nt.nodes.new("ShaderNodeMath"); dy.operation = "SUBTRACT"; dy.inputs[1].default_value = 0.5
        dz = nt.nodes.new("ShaderNodeMath"); dz.operation = "SUBTRACT"; dz.inputs[1].default_value = 0.45
        nt.links.new(sep.outputs["X"], dx.inputs[0])
        nt.links.new(sep.outputs["Y"], dy.inputs[0])
        nt.links.new(sep.outputs["Z"], dz.inputs[0])
        dx2 = nt.nodes.new("ShaderNodeMath"); dx2.operation = "POWER"; dx2.inputs[1].default_value = 2.0
        dy2 = nt.nodes.new("ShaderNodeMath"); dy2.operation = "POWER"; dy2.inputs[1].default_value = 2.0
        dz2 = nt.nodes.new("ShaderNodeMath"); dz2.operation = "POWER"; dz2.inputs[1].default_value = 2.0
        nt.links.new(dx.outputs[0], dx2.inputs[0])
        nt.links.new(dy.outputs[0], dy2.inputs[0])
        nt.links.new(dz.outputs[0], dz2.inputs[0])
        rxy = nt.nodes.new("ShaderNodeMath"); rxy.operation = "ADD"
        nt.links.new(dx2.outputs[0], rxy.inputs[0]); nt.links.new(dy2.outputs[0], rxy.inputs[1])
        r3 = nt.nodes.new("ShaderNodeMath"); r3.operation = "ADD"
        nt.links.new(rxy.outputs[0], r3.inputs[0]); nt.links.new(dz2.outputs[0], r3.inputs[1])
        mul_r = nt.nodes.new("ShaderNodeMath"); mul_r.operation = "MULTIPLY"; mul_r.inputs[1].default_value = 4.6
        nt.links.new(r3.outputs[0], mul_r.inputs[0])
        fall = nt.nodes.new("ShaderNodeMath"); fall.operation = "SUBTRACT"; fall.use_clamp = True; fall.inputs[0].default_value = 1.0
        nt.links.new(mul_r.outputs[0], fall.inputs[1])

        prod = nt.nodes.new("ShaderNodeMath"); prod.operation = "MULTIPLY"
        nt.links.new(fall.outputs[0], prod.inputs[0]); nt.links.new(noise.outputs["Fac"], prod.inputs[1])
        sub_t = nt.nodes.new("ShaderNodeMath"); sub_t.operation = "SUBTRACT"; sub_t.use_clamp = True; sub_t.inputs[1].default_value = 0.24
        nt.links.new(prod.outputs[0], sub_t.inputs[0])
        dens = nt.nodes.new("ShaderNodeMath"); dens.operation = "MULTIPLY"; dens.inputs[1].default_value = 18.0
        nt.links.new(sub_t.outputs[0], dens.inputs[0])

        pvol = nt.nodes.new("ShaderNodeVolumePrincipled")
        pvol.inputs["Color"].default_value = (0.58, 0.62, 0.68, 1.0)
        pvol.inputs["Emission Strength"].default_value = 0.08
        pvol.inputs["Emission Color"].default_value = (1.0, 0.42, 0.12, 1.0)
        nt.links.new(dens.outputs[0], pvol.inputs["Density"])
        nt.links.new(pvol.outputs["Volume"], out.inputs["Volume"])
        dom.data.materials.append(vmat)
        return sc, 1.10

    if kind == "photo_motion_gyro":
        sc = clear_scene(samples=40, res=420, motion_blur=True)
        add_hdri_or_lights(sc, "venice_sunset.hdr", strength=1.2, sun_energy=3.0)
        add_camera(sc, loc=(0.0, -3.0, 0.55), target=(0.0, 0.0, 0.0), lens=58.0)
        brass = new_principled("Brass", base_color=(0.88, 0.64, 0.24, 1.0), metallic=0.92, roughness=0.20)
        teal = new_principled("EnamelTeal", base_color=(0.12, 0.54, 0.62, 1.0), metallic=0.25, roughness=0.22)
        crimson = new_principled("EnamelRed", base_color=(0.78, 0.18, 0.16, 1.0), metallic=0.25, roughness=0.22)

        # Stationary pedestal + axle, spinning rotor & gimbal rings with keyframes on frames 1..3
        bpy.ops.mesh.primitive_cylinder_add(location=(0, 0, -0.82), radius=0.32, depth=0.10)
        bpy.context.object.data.materials.append(brass)
        bpy.ops.mesh.primitive_cylinder_add(location=(0, 0, 0.0), radius=0.038, depth=1.65)
        bpy.context.object.data.materials.append(brass)

        bpy.ops.mesh.primitive_torus_add(location=(0, 0, 0.05), major_radius=0.72, minor_radius=0.055)
        outer = bpy.context.object
        outer.data.materials.append(brass)
        outer.rotation_euler = (0.35, 0.15, 0.0)
        outer.keyframe_insert(data_path="rotation_euler", frame=1)
        outer.rotation_euler = (0.35, 0.58, 0.45)
        outer.keyframe_insert(data_path="rotation_euler", frame=3)

        bpy.ops.mesh.primitive_torus_add(location=(0, 0, 0.05), major_radius=0.52, minor_radius=0.05)
        inner = bpy.context.object
        inner.data.materials.append(teal)
        inner.rotation_euler = (1.1, -0.4, 0.0)
        inner.keyframe_insert(data_path="rotation_euler", frame=1)
        inner.rotation_euler = (1.1, 0.45, -0.75)
        inner.keyframe_insert(data_path="rotation_euler", frame=3)

        for k in range(4):
            bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0.05), scale=(0.48, 0.055, 0.025))
            spoke = bpy.context.object
            spoke.data.materials.append(crimson if k % 2 == 0 else brass)
            spoke.rotation_euler = (0.25, 0.0, k * math.pi / 4.0)
            spoke.keyframe_insert(data_path="rotation_euler", frame=1)
            spoke.rotation_euler = (0.25, 0.0, k * math.pi / 4.0 + 0.92)
            spoke.keyframe_insert(data_path="rotation_euler", frame=3)
        sc.frame_set(2)
        return sc, 1.12

    if kind == "photo_feather_plume":
        sc = clear_scene(samples=36, res=420)
        add_hdri_or_lights(sc, "kiara_1_dawn.hdr", strength=1.15, sun_energy=2.8)
        add_camera(sc, loc=(0.0, -2.8, 0.0), target=(0.0, 0.0, 0.0), lens=65.0, dof_fstop=1.8)
        quill_mat = new_principled("Quill", base_color=(0.94, 0.91, 0.85, 1.0), roughness=0.35)
        barb_base = new_principled("BarbTeal", base_color=(0.16, 0.48, 0.56, 1.0), roughness=0.38)
        barb_tip = new_principled("BarbGold", base_color=(0.82, 0.56, 0.22, 1.0), roughness=0.38)
        rachis = [(-0.55 + 1.10 * (k / 30.0), 0.0, -0.82 + 1.64 * (k / 30.0) + 0.12 * math.sin(k / 9.0),
                   0.028 * (1.0 - 0.78 * k / 30.0)) for k in range(31)]
        add_tapered_curve(sc, "Rachis", rachis, quill_mat, bevel_res=2)
        for i in range(170):
            s = 0.12 + 0.86 * (i / 169.0)
            idx = min(len(rachis) - 1, int(s * (len(rachis) - 1)))
            bx, by, bz, _ = rachis[idx]
            for sgn in (-1.0, 1.0):
                blen = 0.44 * math.sin(math.pi * (0.08 + 0.86 * s)) ** 0.72
                # Downy plumulaceous fluff near base + sleek barbs above
                fluff = rng.uniform(-0.12, 0.12) if s < 0.28 else rng.uniform(-0.015, 0.015)
                y_dof = rng.uniform(-0.22, 0.22) if (s < 0.25 or s > 0.82) else rng.uniform(-0.04, 0.04)
                pts = [(bx, by, bz, 0.0055),
                       (bx + sgn * blen * 0.52 + 0.12 * blen, by + y_dof * 0.5, bz + 0.20 * blen + fluff, 0.0042),
                       (bx + sgn * blen * 0.92 + 0.24 * blen, by + y_dof, bz + 0.42 * blen + fluff, 0.0012)]
                add_tapered_curve(sc, f"Barb_{i}_{int(sgn)}", pts, barb_tip if s > 0.62 else barb_base, bevel_res=1)
        return sc, 1.10

    if kind == "toon_plume_crest":
        sc = clear_scene(samples=24, res=420)
        add_camera(sc, loc=(0.85, -2.85, 0.20), target=(0.0, 0.05, 0.05), ortho_scale=2.15)
        bronze = new_toon_mat("ToonBronze", (0.95, 0.76, 0.34, 1), (0.76, 0.52, 0.18, 1), (0.42, 0.26, 0.09, 1))
        dark_iron = new_toon_mat("ToonVisor", (0.26, 0.28, 0.36, 1), (0.14, 0.16, 0.22, 1), (0.06, 0.07, 0.10, 1))
        crimson = new_toon_mat("ToonPlume", (0.96, 0.32, 0.30, 1), (0.78, 0.16, 0.18, 1), (0.44, 0.08, 0.12, 1))
        bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 0, -0.22), radius=0.46, segments=32, ring_count=20)
        helm = bpy.context.object
        helm.scale = (0.82, 1.04, 0.98)
        helm.data.materials.append(bronze)
        bpy.ops.mesh.primitive_torus_add(location=(0, -0.04, -0.26), major_radius=0.44, minor_radius=0.05, rotation=(0.18, 0, 0))
        bpy.context.object.data.materials.append(dark_iron)
        for i in range(220):
            s = i / 219.0
            ang = -0.65 + s * 2.15
            rx = rng.uniform(-0.05, 0.05)
            ry = 0.46 * math.sin(ang)
            rz = -0.20 + 0.50 * math.cos(ang)
            plen = 0.48 + 0.20 * math.sin(s * math.pi)
            pts = []
            for k in range(6):
                t = k / 5.0
                droop = 0.26 * (t ** 2)
                px = rx + rng.uniform(-0.08, 0.08) * t
                py = ry + (0.75 * plen * math.sin(ang) + 0.28 * t) * t
                pz = rz + (0.82 * plen * math.cos(ang)) * t - droop
                pts.append((px, py, pz, max(0.0010, 0.0095 * (1.0 - 0.88 * t))))
            add_tapered_curve(sc, f"Plume_{i}", pts, crimson, bevel_res=1)
        return sc, 1.0

    if kind == "toon_lantern_cage":
        sc = clear_scene(samples=20, res=420)
        add_camera(sc, loc=(0.4, -2.9, 0.2), target=(0.0, 0.0, 0.0), ortho_scale=2.05)
        iron = new_toon_mat("ToonIron", (0.44, 0.50, 0.60, 1), (0.26, 0.30, 0.38, 1), (0.13, 0.15, 0.20, 1))
        gold = new_toon_mat("ToonCore", (1.0, 0.92, 0.54, 1), (0.96, 0.68, 0.22, 1), (0.82, 0.42, 0.12, 1))
        bpy.ops.mesh.primitive_cylinder_add(location=(0, 0, -0.68), radius=0.42, depth=0.12)
        bpy.context.object.data.materials.append(iron)
        bpy.ops.mesh.primitive_cone_add(location=(0, 0, 0.58), radius1=0.48, radius2=0.06, depth=0.28)
        bpy.context.object.data.materials.append(iron)
        bpy.ops.mesh.primitive_ico_sphere_add(location=(0, 0, -0.08), subdivisions=2, radius=0.22)
        bpy.context.object.data.materials.append(gold)
        for i in range(12):
            a = 2 * math.pi * i / 12.0
            pts = [((0.36 + 0.14 * math.sin(math.pi * k / 18.0)) * math.cos(a + 0.25 * k / 18.0),
                    (0.36 + 0.14 * math.sin(math.pi * k / 18.0)) * math.sin(a + 0.25 * k / 18.0),
                    -0.64 + 1.14 * (k / 18.0), 0.015) for k in range(19)]
            add_tapered_curve(sc, f"Rib_{i}", pts, iron, bevel_res=2)
        for z_ring in (-0.36, -0.04, 0.28):
            bpy.ops.mesh.primitive_torus_add(location=(0, 0, z_ring), major_radius=0.46, minor_radius=0.014)
            bpy.context.object.data.materials.append(iron)
        for c in range(4):
            bpy.ops.mesh.primitive_torus_add(location=(0, 0, 0.76 + c * 0.10), major_radius=0.07, minor_radius=0.015,
                                             rotation=(1.57 if c % 2 == 0 else 0.0, 0.0, 0.78 if c % 2 else 0.0))
            bpy.context.object.data.materials.append(iron)
        return sc, 1.0

    if kind == "toon_lattice_buckler":
        sc = clear_scene(samples=20, res=420)
        add_camera(sc, loc=(0.35, -2.8, 0.25), target=(0.0, 0.0, 0.0), ortho_scale=2.0)
        silver = new_toon_mat("ToonSilver", (0.88, 0.92, 0.98, 1), (0.60, 0.68, 0.80, 1), (0.32, 0.38, 0.48, 1))
        azure = new_toon_mat("ToonAzure", (0.34, 0.66, 0.94, 1), (0.18, 0.42, 0.76, 1), (0.10, 0.22, 0.48, 1))
        for r, mat, mr in ((0.82, silver, 0.055), (0.56, azure, 0.032), (0.30, silver, 0.030)):
            bpy.ops.mesh.primitive_torus_add(location=(0, 0, 0), major_radius=r, minor_radius=mr, rotation=(1.5708, 0, 0))
            bpy.context.object.data.materials.append(mat)
        bpy.ops.mesh.primitive_uv_sphere_add(location=(0, -0.06, 0), radius=0.17)
        bpy.context.object.data.materials.append(azure)
        for i in range(16):
            a = 2 * math.pi * i / 16.0
            pts = [((0.16 + 0.66 * (k / 16.0)) * math.cos(a + 0.42 * math.sin(k / 5.0)),
                    -0.04 * math.sin(math.pi * k / 16.0),
                    (0.16 + 0.66 * (k / 16.0)) * math.sin(a + 0.42 * math.sin(k / 5.0)), 0.017) for k in range(17)]
            add_tapered_curve(sc, f"Tracery_{i}", pts, silver, bevel_res=2)
            pts2 = [((0.16 + 0.66 * (k / 16.0)) * math.cos(a - 0.42 * math.sin(k / 5.0)),
                     -0.04 * math.sin(math.pi * k / 16.0),
                     (0.16 + 0.66 * (k / 16.0)) * math.sin(a - 0.42 * math.sin(k / 5.0)), 0.014) for k in range(17)]
            add_tapered_curve(sc, f"TraceryB_{i}", pts2, azure, bevel_res=2)
        return sc, 1.0

    if kind == "toon_crystal_flask":
        sc = clear_scene(samples=24, res=420, glass_alpha=True)
        add_camera(sc, loc=(0.45, -2.85, 0.35), target=(0.0, 0.0, 0.05), ortho_scale=2.0)
        glass_t = new_toon_mat("ToonGlass", (0.82, 0.96, 1.0, 1), (0.56, 0.82, 0.96, 1), (0.34, 0.56, 0.78, 1), alpha=0.42)
        potion_t = new_toon_mat("ToonPotion", (0.28, 0.98, 0.78, 1), (0.12, 0.76, 0.62, 1), (0.06, 0.46, 0.44, 1), alpha=0.80)
        cork_t = new_toon_mat("ToonCork", (0.82, 0.58, 0.34, 1), (0.62, 0.40, 0.22, 1), (0.38, 0.22, 0.12, 1))
        bpy.ops.mesh.primitive_ico_sphere_add(location=(0, 0, -0.18), subdivisions=1, radius=0.62)
        bpy.context.object.data.materials.append(glass_t)
        bpy.ops.mesh.primitive_ico_sphere_add(location=(0, 0, -0.24), subdivisions=1, radius=0.48)
        bpy.context.object.data.materials.append(potion_t)
        bpy.ops.mesh.primitive_cylinder_add(location=(0, 0, 0.50), vertices=8, radius=0.20, depth=0.38)
        bpy.context.object.data.materials.append(glass_t)
        bpy.ops.mesh.primitive_torus_add(location=(0, 0, 0.66), major_radius=0.23, minor_radius=0.045)
        bpy.context.object.data.materials.append(cork_t)
        bpy.ops.mesh.primitive_cylinder_add(location=(0, 0, 0.78), vertices=10, radius=0.17, depth=0.22)
        bpy.context.object.data.materials.append(cork_t)
        return sc, 1.0

    if kind == "toon_mage_orb":
        sc = clear_scene(samples=40, res=420)
        sc.cycles.max_bounces = 2
        add_hdri_or_lights(sc, "kiara_1_dawn.hdr", strength=1.1, sun_energy=2.5)
        add_camera(sc, loc=(0.95, -4.35, 1.35), target=(0.08, 0.0, 1.08), lens=54.0)
        glb = assets_home / "data/artpipe/corpus/sources/Mage.glb"
        bpy.ops.import_scene.gltf(filepath=str(glb))
        # Volumetric glowing arcane aura sphere centred on the Mage's staff orb (viewer's left)
        bpy.ops.mesh.primitive_uv_sphere_add(location=(-0.72, -0.35, 0.78), radius=0.44, segments=32, ring_count=20)
        orb = bpy.context.object
        vmat = bpy.data.materials.new("ArcaneAura")
        vmat.use_nodes = True
        nt = vmat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        dist = nt.nodes.new("ShaderNodeVectorMath"); dist.operation = "DISTANCE"; dist.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(tc.outputs["Generated"], dist.inputs[0])
        ma = nt.nodes.new("ShaderNodeMapRange")
        ma.inputs["From Min"].default_value = 0.0; ma.inputs["From Max"].default_value = 0.48
        ma.inputs["To Min"].default_value = 7.5; ma.inputs["To Max"].default_value = 0.0
        nt.links.new(dist.outputs["Value"], ma.inputs["Value"])
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Color"].default_value = (0.35, 0.85, 1.0, 1.0)
        pv.inputs["Emission Strength"].default_value = 3.2
        pv.inputs["Emission Color"].default_value = (0.28, 0.82, 1.0, 1.0)
        nt.links.new(ma.outputs["Result"], pv.inputs["Density"])
        nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
        orb.data.materials.append(vmat)
        return sc, 1.05

    if kind == "toon_spin_shuriken":
        sc = clear_scene(samples=36, res=420, motion_blur=True)
        add_camera(sc, loc=(0.0, -2.8, 0.65), target=(0.0, 0.0, 0.0), ortho_scale=2.05)
        steel = new_toon_mat("StarSteel", (0.86, 0.92, 1.0, 1), (0.52, 0.62, 0.78, 1), (0.26, 0.32, 0.46, 1))
        red = new_toon_mat("StarRed", (0.98, 0.34, 0.32, 1), (0.78, 0.18, 0.20, 1), (0.45, 0.08, 0.12, 1))
        bpy.ops.mesh.primitive_torus_add(location=(0, 0, 0), major_radius=0.22, minor_radius=0.065)
        hub = bpy.context.object
        hub.data.materials.append(red)
        for k in range(4):
            bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.20, radius2=0.01, depth=0.72, location=(0, 0, 0))
            blade = bpy.context.object
            blade.scale = (1.0, 0.26, 1.0)
            blade.data.materials.append(steel if k % 2 == 0 else red)
            a0 = k * math.pi / 2.0
            blade.location = (0.48 * math.cos(a0), 0.48 * math.sin(a0), 0.0)
            blade.rotation_euler = (0.0, math.pi / 2.0, a0 + math.pi / 2.0)
            blade.keyframe_insert(data_path="location", frame=1)
            blade.keyframe_insert(data_path="rotation_euler", frame=1)
            a1 = a0 + 0.68
            blade.location = (0.48 * math.cos(a1), 0.48 * math.sin(a1), 0.0)
            blade.rotation_euler = (0.0, math.pi / 2.0, a1 + math.pi / 2.0)
            blade.keyframe_insert(data_path="location", frame=3)
            blade.keyframe_insert(data_path="rotation_euler", frame=3)
        sc.frame_set(2)
        return sc, 1.0

    if kind == "toon_cloud_cluster":
        sc = clear_scene(samples=32, res=420)
        add_hdri_or_lights(sc, "kiara_1_dawn.hdr", strength=1.2, sun_energy=3.2)
        add_camera(sc, loc=(0.0, -2.9, 0.15), target=(0.0, 0.0, 0.0), ortho_scale=2.05)
        gold = new_toon_mat("StarCharm", (1.0, 0.88, 0.36, 1), (0.92, 0.66, 0.18, 1), (0.66, 0.40, 0.10, 1))
        bpy.ops.mesh.primitive_ico_sphere_add(location=(0.38, -0.35, 0.24), subdivisions=1, radius=0.22)
        bpy.context.object.data.materials.append(gold)
        vmat = bpy.data.materials.new("ToonCloudVol")
        vmat.use_nodes = True
        nt = vmat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tc = nt.nodes.new("ShaderNodeTexCoord")
        dist = nt.nodes.new("ShaderNodeVectorMath"); dist.operation = "DISTANCE"; dist.inputs[1].default_value = (0.5, 0.5, 0.5)
        nt.links.new(tc.outputs["Generated"], dist.inputs[0])
        ma = nt.nodes.new("ShaderNodeMapRange")
        ma.inputs["From Min"].default_value = 0.18; ma.inputs["From Max"].default_value = 0.49
        ma.inputs["To Min"].default_value = 14.0; ma.inputs["To Max"].default_value = 0.0
        nt.links.new(dist.outputs["Value"], ma.inputs["Value"])
        pv = nt.nodes.new("ShaderNodeVolumePrincipled")
        pv.inputs["Color"].default_value = (0.95, 0.94, 0.98, 1.0)
        pv.inputs["Emission Strength"].default_value = 0.35
        pv.inputs["Emission Color"].default_value = (0.92, 0.86, 0.98, 1.0)
        nt.links.new(ma.outputs["Result"], pv.inputs["Density"])
        nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
        for lx, ly, lz, rad in ((0.0, 0.0, 0.05, 0.56), (-0.42, 0.04, -0.08, 0.42), (0.42, 0.02, -0.10, 0.40),
                                (-0.18, -0.12, 0.24, 0.38), (0.20, 0.06, 0.22, 0.36)):
            bpy.ops.mesh.primitive_uv_sphere_add(location=(lx, ly, lz), radius=rad, segments=24, ring_count=16)
            bpy.context.object.data.materials.append(vmat)
        return sc, 1.05

    if kind == "photo_fur_tuft":
        sc = clear_scene(samples=28, res=420)
        add_hdri_or_lights(sc, "venice_sunset.hdr", strength=1.15, sun_energy=3.0)
        add_camera(sc, loc=(0.0, -2.75, 0.1), target=(0.0, 0.0, 0.0), lens=60.0)
        core_mat = new_principled("Undercoat", base_color=(0.34, 0.22, 0.13, 1.0), roughness=0.65)
        guard_dark = new_principled("GuardDark", base_color=(0.20, 0.12, 0.07, 1.0), roughness=0.34)
        guard_light = new_principled("GuardTip", base_color=(0.76, 0.62, 0.44, 1.0), roughness=0.30)
        bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 0, -0.08), radius=0.44, segments=28, ring_count=18)
        core = bpy.context.object
        core.scale = (0.95, 0.75, 1.12)
        core.data.materials.append(core_mat)
        for i in range(360):
            phi = i * 2.39996
            u = -0.82 + 1.68 * (i / 359.0)
            r_lat = math.sqrt(max(0.0, 1.0 - u * u))
            nx, ny, nz = r_lat * math.cos(phi), -abs(r_lat * math.sin(phi)) * 0.75 - 0.15, u
            rx, ry, rz = nx * 0.38, ny * 0.30, 0.06 + nz * 0.44
            glen = rng.uniform(0.30, 0.50)
            pts = []
            for k in range(6):
                t = k / 5.0
                swirl = 0.08 * math.sin(phi * 2.0 + t * 2.5) * t
                pts.append((rx + (nx * glen + swirl) * t,
                            ry + ny * glen * 0.75 * t,
                            rz + nz * glen * 0.70 * t - 0.28 * (t ** 1.8),
                            max(0.0009, 0.0090 * (1.0 - 0.88 * t))))
            add_tapered_curve(sc, f"Fur_{i}", pts, guard_light if (i % 3 == 0 or u > 0.35) else guard_dark, bevel_res=1)
        return sc, 1.12

    raise ValueError(f"Unknown 3D kind: {kind}")


for job in cfg["jobs"]:
    out_png = Path(job["out_png"])
    if out_png.is_file() and not cfg.get("fresh"):
        continue
    kind = job["kind"]
    seed = int(job["seed"])
    sc, exposure = build_scene(kind, seed)
    sc.cycles.seed = seed % 2147483647
    exr_path = out_png.with_suffix(".exr")
    sc.render.filepath = str(exr_path)
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "32"
    bpy.ops.render.render(write_still=True)

    im = bpy.data.images.load(str(exr_path))
    w, h = im.size[0], im.size[1]
    # Blender stores image.pixels bottom-to-top in linear float premultiplied RGBA
    arr = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1].copy()
    bpy.data.images.remove(im)
    try:
        exr_path.unlink()
    except OSError:
        pass

    a = np.clip(arr[..., 3], 0.0, 1.0)
    if job.get("harden_binary"):
        a = np.where(a >= 0.5, 1.0, 0.0)
    else:
        a = np.where(a < (1.0 / 255.0), 0.0, a)
    rgb_lin = np.where(a[..., None] > 1e-5, (arr[..., :3] * exposure) / np.maximum(a[..., None], 1e-5), 0.0)
    fg_u8 = linear_to_srgb_u8(rgb_lin)
    a_u8 = np.clip(np.rint(a * 255.0), 0, 255).astype(np.uint8)
    rgba = np.dstack([fg_u8, a_u8])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    # Save via Blender Image or raw PNG? Blender Image converts colour spaces; write raw numpy `.npz` for exactness!
    np.savez_compressed(out_png.with_suffix(".npz"), fg=fg_u8, alpha=a_u8)
    print("BLENDER_JOB_OK", job["id"], int((a_u8 > 0).sum()), int(((a_u8 > 0) & (a_u8 < 255)).sum()), flush=True)
'''


def render_3d_batch(jobs: list[dict], cache_dir: Path, *, assets_home: Path | None = None,
                    fresh: bool = False, threads: int = 16) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Render requested 3D jobs in one headless Blender invocation and return `{id: (fg_u8, alpha_u8)}`."""
    import capacity

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for job in jobs:
        png = cache_dir / f"{job['id']}.png"
        if not png.is_file() or fresh:
            todo.append({**job, "out_png": str(png)})

    if todo:
        ocio = (ROOT / "tools/artpipe/sprite.ocio").resolve()
        tmp_base = cache_dir / "_tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_base), prefix="soft3d-") as td:
            td_p = Path(td)
            benv = {}
            for k, sub in [("TMPDIR", "tmp"), ("TEMP", "tmp"), ("TMP", "tmp"), ("XDG_CACHE_HOME", "cache"),
                           ("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                           ("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                           ("BLENDER_USER_EXTENSIONS", "extensions"), ("PYTHONPYCACHEPREFIX", "cache/pycache")]:
                p = td_p / sub
                p.mkdir(parents=True, exist_ok=True)
                benv[k] = str(p)
            benv["OCIO"] = str(ocio)

            script_path = td_p / "worker.py"
            manifest_path = td_p / "jobs.json"
            script_path.write_text(BLENDER_WORKER_SCRIPT, encoding="utf-8")
            manifest_path.write_text(json.dumps({
                "assets_home": str(assets_home) if assets_home else None,
                "threads": min(threads, os.cpu_count() or 16),
                "fresh": fresh,
                "jobs": todo,
            }), encoding="utf-8")

            cmd = capacity.blender_command(env=benv, root=ROOT)
            if cmd and Path(cmd[0]).name == "flatpak":
                # Grant exact filesystem mounts needed for assets, cache output and temp scripts
                idx = cmd.index("org.blender.Blender")
                mounts = [f"--filesystem={td_p}:rw", f"--filesystem={cache_dir.resolve()}:rw",
                          f"--filesystem={ocio.parent}:ro"]
                if assets_home:
                    mounts.append(f"--filesystem={Path(assets_home).resolve()}:ro")
                cmd[idx:idx] = mounts
            cmd += ["-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                    "--python", str(script_path), "--", str(manifest_path)]

            host_env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
            host_env.update(benv)
            proc = subprocess.run(cmd, env=host_env, capture_output=True, text=True, timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(f"Blender 3D batch failed (rc={proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")

        for job in todo:
            npz = Path(job["out_png"]).with_suffix(".npz")
            with np.load(npz) as data:
                fg, alpha = soft_elements.trim_and_clean(data["fg"], data["alpha"])
            Image.fromarray(np.dstack([fg, alpha]), "RGBA").save(job["out_png"], compress_level=6)
            npz.unlink(missing_ok=True)

    out = {}
    for job in jobs:
        png = cache_dir / f"{job['id']}.png"
        with Image.open(png) as im:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        fg = soft_elements.bleed_rgb(rgba[..., :3], rgba[..., 3])
        out[job["id"]] = (fg, rgba[..., 3].copy())
    return out
