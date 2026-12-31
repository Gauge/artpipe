"""Run inside Blender via spatial.run_blender. Keep one fixed orthographic view."""
import json
import math
from pathlib import Path
import random
import sys
import tempfile

import bpy
from mathutils import Vector


def linear(hex_color):
    def channel(offset):
        c = int(hex_color[offset:offset + 2], 16) / 255
        return c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4
    return tuple(channel(i) for i in (1, 3, 5)) + (1.,)


def setup(scene, job):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = job["samples"]
    scene.cycles.max_bounces = 0
    scene.cycles.use_denoising = False
    scene.cycles.seed = job["seed"] % 2147483647
    render = scene.render
    render.threads_mode = "FIXED"
    render.threads = job["threads"]
    render.film_transparent = True
    render.resolution_percentage = 100
    render.resolution_x = render.resolution_y = job["resolution"]
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGBA"
    render.image_settings.color_depth = "8"
    render.use_persistent_data = True
    render.use_compositing = render.use_sequencer = False
    render.dither_intensity = 0
    scene.view_settings.view_transform = "Standard"
    scene.world = None
    top = job["camera"] == "top"
    bpy.ops.object.camera_add(location=(0, 0, 8) if top else (0, -8, 0),
                              rotation=(0, 0, 0) if top else (math.pi / 2, 0, 0))
    scene.camera = bpy.context.object
    scene.camera.data.type = "ORTHO"
    scene.camera.data.ortho_scale = 4.8 if job["resolution"] < 48 else 4.5


def material(name):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    mat.node_tree.nodes.clear()
    output = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
    return mat, mat.node_tree.nodes.new, mat.node_tree.links.new, output


def volume(colors, effect, density_scale):
    """Use the simulated flame and density grids for emission and opacity."""
    mat, node, link, output = material("Gas")
    fields = node("ShaderNodeVolumeInfo").outputs

    def math_node(op, left, right):
        calc = node("ShaderNodeMath")
        calc.operation = op
        link(left, calc.inputs[0])
        if isinstance(right, float):
            calc.inputs[1].default_value = right
        else:
            link(right, calc.inputs[1])
        return calc.outputs[0]

    smoke_density = math_node("MULTIPLY", fields["Density"], float(density_scale))
    if effect == "smoke":
        density = smoke_density
        heat = smoke_density
    else:
        heat = math_node("ADD", fields["Flame"], math_node("MULTIPLY", smoke_density, .38))
        density = math_node("ADD", smoke_density, fields["Flame"])
    amount = math_node("MULTIPLY", density, 2.6)
    ramp = node("ShaderNodeValToRGB")
    ramp.color_ramp.elements.new(.4)
    for stop, color in zip(ramp.color_ramp.elements, colors):
        stop.color = color
    link(heat, ramp.inputs[0])
    absorb = node("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (0, 0, 0, 1)
    emit = node("ShaderNodeEmission")
    link(amount, absorb.inputs["Density"])
    link(amount, emit.inputs["Strength"])
    link(ramp.outputs["Color"], emit.inputs["Color"])
    gas = node("ShaderNodeAddShader")
    link(absorb.outputs[0], gas.inputs[0])
    link(emit.outputs[0], gas.inputs[1])
    link(gas.outputs[0], output.inputs["Volume"])
    return mat


def bake_gas(scene, job, colors, rng, count, cache):
    effect = job["effect"]
    burst = effect == "explosion"
    smoke = effect == "smoke"
    # Fixed simulation interval, independent of playback fps.
    warmup, span = (0, 12) if burst else (5, 14)
    steps = max(count - 1, span)
    start = 1 + round(warmup * steps / span)
    scene.frame_end = start + steps
    times = [start + round(i * steps / (count - 1)) for i in range(count)]
    sources = 7 if burst else 3
    for i in range(sources):
        angle = math.tau * (i / sources + rng.uniform(-.05, .05))
        direction = Vector((math.cos(angle), math.sin(angle), rng.uniform(-1., 1.)))
        pos = direction * (.29 if burst else .21)
        if not burst:
            pos.z -= .95
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rng.uniform(.18, .29), location=pos)
        emitter = bpy.context.object
        emitter.display_type = "WIRE"
        emitter.hide_render = True
        modifier = emitter.modifiers.new("Source", "FLUID")
        modifier.fluid_type = "FLOW"
        flow = modifier.flow_settings
        flow.flow_type = "SMOKE" if smoke else "BOTH"
        flow.flow_behavior = "GEOMETRY" if burst else "INFLOW"
        flow.volume_density = 1
        flow.density = .8
        flow.fuel_amount = 1.2 if burst else 1.
        flow.temperature = 2. if not burst else 1.
        flow.use_initial_velocity = True
        velocity = direction * (6. if burst else .4)
        if not burst:
            velocity.z += rng.uniform(2., 3.5)
        flow.velocity_coord = velocity
    bpy.ops.mesh.primitive_cube_add(size=4)
    domain = bpy.context.object
    domain.data.materials.append(volume(colors, effect, job["density"]))
    modifier = domain.modifiers.new("Gas domain", "FLUID")
    modifier.fluid_type = "DOMAIN"
    gas = modifier.domain_settings
    gas.domain_type = "GAS"
    gas.resolution_max = job["sim_resolution"]
    gas.cache_directory = cache
    gas.cache_type = "ALL"
    gas.cache_frame_start = 1
    gas.cache_frame_end = scene.frame_end
    gas.vorticity = .45
    gas.flame_vorticity = .4
    gas.burning_rate = .6 if burst else 1.15
    gas.beta = 1. if burst else 2.
    gas.alpha = 0.
    gas.time_scale = span / steps
    gas.use_dissolve_smoke = True
    gas.dissolve_speed = 24 if smoke or burst else 9
    scene.frame_set(1)
    if "FINISHED" not in bpy.ops.fluid.bake_all() or not gas.has_cache_baked_data:
        raise RuntimeError("Mantaflow did not bake the gas domain")
    return times


def instancer(scene, color):
    """Geometry Nodes streaks. The point mesh carries per-particle size and orientation."""
    mesh = bpy.data.meshes.new("Particles")
    obj = bpy.data.objects.new("Streaks", mesh)
    scene.collection.objects.link(obj)
    mat, node, link, output = material("Light")
    emission = node("ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    link(emission.outputs[0], output.inputs["Surface"])

    tree = bpy.data.node_groups.new("Particle instances", "GeometryNodeTree")
    obj.modifiers.new("Streaks", "NODES").node_group = tree
    for direction in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    node, link = tree.nodes.new, tree.links.new
    instance = node("GeometryNodeInstanceOnPoints")
    shape = node("GeometryNodeMeshIcoSphere")
    shape.inputs["Subdivisions"].default_value = 2
    shader = node("GeometryNodeSetMaterial")
    shader.inputs["Material"].default_value = mat
    link(shape.outputs[0], shader.inputs["Geometry"])
    link(shader.outputs[0], instance.inputs["Instance"])
    link(node("NodeGroupInput").outputs[0], instance.inputs["Points"])
    for name in ("Scale", "Rotation"):
        attr = node("GeometryNodeInputNamedAttribute")
        attr.data_type = "FLOAT_VECTOR"
        attr.inputs["Name"].default_value = name
        link(attr.outputs["Attribute"], instance.inputs[name])
    link(instance.outputs[0], node("NodeGroupOutput").inputs[0])
    return mesh


def update_points(mesh, streaks):
    mesh.clear_geometry()
    if not streaks:
        return
    points, scales, angles = zip(*streaks)
    mesh.from_pydata(points, [], [])
    for name, vectors in (("Scale", scales), ("Rotation", angles)):
        attr = mesh.attributes.new(name, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", [v for vec in vectors for v in vec])
    mesh.update()


def particles(effect, seed, t, top=False):
    # Replay the same initial conditions at each sample. No particle caches.
    rng = random.Random(seed)
    groups = [[], [], []]

    def streak(group, center, tangent, length, width):
        angle = tangent.to_track_quat("X", "Z").to_euler()
        groups[group].append((center, (length, width, width), angle))

    if effect in ("sparks", "explosion"):
        burst = effect == "explosion"
        for _ in range(32 if burst else 64):
            az = rng.uniform(0, math.tau)
            tilt = math.acos(rng.uniform(-1, 1)) if burst else rng.uniform(.2, 1.85)
            radial = Vector((math.cos(az) * math.sin(tilt), math.sin(az) * math.sin(tilt), math.cos(tilt)))
            speed = rng.uniform(.9, 1.85)
            # Burst cinders slow as the gas expands. Free sparks arc under gravity.
            age = 1 - .8 * (1 - t)**2 if burst else t * .84 + rng.uniform(-.18, .16)
            width = rng.uniform(.022, .05) * (1 - .55 * age)
            if age <= 0:
                continue
            center = radial * (speed * age)
            tangent = radial
            if not burst:
                center.z -= .36 + .6 * age**2
                tangent = (radial * speed - Vector((0, 0, 1.2 * age))).normalized()
            length = (.04 + speed * .062) * (1. - .42 * age)
            streak(0, center - tangent * length, tangent, length, width * .66)
            streak(1, center, tangent, length * .7, width)
            streak(2, center + tangent * length * .5, tangent, width, width)
    else:
        # Two counter-rotating bands of broken arcs. From the front the plane is tilted, from above the ring lies flat.
        up = Vector((0, 1, 0)) if top else Vector((0, .6, .8))
        right = Vector((1, 0, 0))
        normal = right.cross(up)
        phase = rng.uniform(0, math.tau)
        for ring, radius in enumerate((1.42, 1.16)):
            for i in range(144):
                j = i % 36
                if j < (3 if ring == 0 else 12):
                    continue
                a = phase + math.tau * (i / 144 + (.21 if ring == 0 else -.24) * t)
                radial = right * math.cos(a) + up * math.sin(a)
                tangent = up * math.cos(a) - right * math.sin(a)
                center = radial * radius + normal * (.1 * math.cos(3 * a + math.tau * t))
                band = 2 if j >= 32 else (1 if j >= 18 else 0)
                streak(band, center, tangent, .048, (.015 + .028 * j / 36) * (1 - .35 * ring))
                if j == 35:
                    streak(2, center, radial, .18, .035)
                    streak(2, center, tangent, .12, .045)
        for i in range(52):
            a = rng.uniform(0, math.tau) + t * 2
            radius = rng.uniform(.65, 1.74)
            elevation = rng.uniform(-.28, .28)
            p = (right * math.cos(a) + up * math.sin(a)) * radius + normal * elevation
            r = rng.uniform(.016, .058) * (.72 + .28 * math.sin(i + 8 * t))
            streak(i % 3, p, right, r, r)
    return groups


def visible(path):
    """Left, bottom, right and top of a render's visible part, as fractions of the frame from its centre."""
    import numpy as np

    image = bpy.data.images.load(path)
    w, h = image.size
    pixels = np.empty(w * h * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    ys, xs = np.nonzero(pixels.reshape(h, w, 4)[..., 3] > 1 / 255)
    if not len(xs):
        return None
    return xs.min() / w - .5, ys.min() / h - .5, (xs.max() + 1) / w - .5, (ys.max() + 1) / h - .5


def frame_up(scene, boxes, resolution, spread):
    """Move and scale the one camera so all frames together fill the picture, with room for blur and glow."""
    boxes = [b for b in boxes if b]
    if not boxes:
        return
    left, bottom = (min(b[i] for b in boxes) for i in (0, 1))
    right, top = (max(b[i] for b in boxes) for i in (2, 3))
    camera = scene.camera
    view = camera.data.ortho_scale
    offset = Vector(((left + right) / 2, (bottom + top) / 2, 0)) * view
    camera.location += camera.rotation_euler.to_matrix() @ offset
    room = max(.6, 1 - 2 * (spread + 2) / resolution - .06)
    camera.data.ortho_scale = min(view, view * max(right - left, top - bottom) / room)


def main(dest):
    job = json.loads((dest / "vfx3d.json").read_text())
    frames = dest / "frames"
    frames.mkdir()
    scene = bpy.context.scene
    setup(scene, job)
    colors = [linear(c) for c in job["palette"]]
    count = job["frames"] + job["overlap"]
    effect = job["effect"]
    with tempfile.TemporaryDirectory(dir=dest) as cache:
        times = range(1, count + 1)
        if effect in ("smoke", "fire", "explosion"):
            times = bake_gas(scene, job, colors, random.Random(job["seed"]), count, cache)
        meshes = []
        if effect in ("magic_ring", "sparks", "explosion"):
            meshes = [instancer(scene, color) for color in colors]

        def shoot(i, path):
            scene.frame_set(times[i])
            if meshes:
                groups = particles(effect, job["seed"], i / (count - 1), job["camera"] == "top")
                for mesh, group in zip(meshes, groups):
                    update_points(mesh, group)
            scene.render.filepath = path
            bpy.ops.render.render(write_still=True)

        if effect != "magic_ring":
            # Gas and sparks spread as the seed and settings let them, so look at every frame small before choosing the view.
            render, final = scene.render, (job["resolution"], job["samples"])
            render.resolution_x = render.resolution_y = 96
            scene.cycles.samples = 4
            boxes = []
            for i in range(count):
                path = str(Path(cache) / f"probe-{i:04d}.png")
                shoot(i, path)
                boxes.append(visible(path))
            render.resolution_x = render.resolution_y = final[0]
            scene.cycles.samples = final[1]
            spread = 3 * job.get("blur", 0) + (.07 * final[0] if job.get("glow") else 0)
            frame_up(scene, boxes, final[0], spread)
        for i in range(count):
            shoot(i, str(frames / f"{i:04d}.png"))


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--") + 1]))
