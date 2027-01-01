"""Take pictures of a GLB on transparency with flat cameras, on the processor. For Blender in the closed work area.

/work/render.json: {"model": "/in/x.glb", "size": 1024, "samples": 48, "height": metres, "scale": pixels per metre,
"views": [{"name", "yaw", "pitch", "centre": [right, up], "scale", "size"}]}. Writes NAME.png for each view."""
import json
import math
from mathutils import Matrix, Vector
import bpy

from job_paths import WORK, job_path


def setup(job):
    scene = bpy.context.scene
    scene.frame_set(0)
    for body in scene.objects:
        if body.animation_data:
            body.animation_data_clear()
    scene.render.engine = "CYCLES"
    scene.render.use_persistent_data = True
    scene.cycles.device = "CPU"
    scene.cycles.samples = job.get("samples", 48)
    scene.cycles.use_denoising = True
    scene.cycles.seed = 17
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    if "diffuse_probe" in job:
        probe = bpy.data.materials.new("calibrated diffuse probe")
        probe.use_nodes = True
        nodes = probe.node_tree.nodes
        nodes.clear()
        diffuse = nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs["Color"].default_value = (job["diffuse_probe"],)*3 + (1.,)
        probe.node_tree.links.new(diffuse.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
        bpy.context.view_layer.material_override = probe
    world = scene.world = bpy.data.worlds.new("room")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (.8, .85, .9, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = .75
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type, scene.camera = "ORTHO", camera
    scene.collection.objects.link(camera)
    lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "SUN"))
    lamp.data.energy, lamp.data.angle = 2.2, .2
    scene.collection.objects.link(lamp)
    recipe = job.get("lighting")
    if recipe:
        render = recipe["render"]
        scene.cycles.samples = render["samples"]
        scene.cycles.seed = render["seed"]
        scene.cycles.use_denoising = render["denoise"]
        for setting in ("max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces"):
            setattr(scene.cycles, setting, render[setting])
        world.node_tree.nodes["Background"].inputs[0].default_value = (*recipe["environment"]["linear_rgb"], 1)
        world.node_tree.nodes["Background"].inputs[1].default_value = recipe["environment"]["strength"]
        lamp.data.energy = recipe["sun"]["strength_watts_per_square_metre"]
        lamp.data.angle = recipe["sun"]["angular_diameter_radians"]
        scene.view_settings.exposure = recipe["exposure_stops"]
        scene.view_settings.look = recipe["look"]
        scene.view_settings.gamma = recipe["gamma"]
        scene.display_settings.display_device = recipe["display"]
        scene.render.film_transparent = recipe["transparent_background"]
    if "diffuse_probe" in job:
        scene.cycles.samples = max(16, scene.cycles.samples)
    return scene, camera, lamp


def pictures(job, scene, camera, lamp, folder):
    recipe = job.get("lighting")
    high = job.get("height")
    default_near_clip = camera.data.clip_start
    for view in job["views"]:
        if recipe:
            scene.cycles.samples = view.get("samples", recipe["render"]["samples"])
            if "diffuse_probe" in job:
                scene.cycles.samples = max(16, scene.cycles.samples)
            right, up, back = map(Vector, view["basis"])
            turn = Matrix([right, up, back]).transposed().to_4x4()
            camera.matrix_world = Matrix.Translation(Vector(view["eye"])) @ turn
            camera.data.clip_end = view["clip_end"]
            camera.data.clip_start = view.get("clip_start", default_near_clip)
            width, height = view["size"]
            camera.data.type = view["camera_type"]
            camera.data.sensor_fit = "HORIZONTAL"
            if camera.data.type == "ORTHO":
                camera.data.ortho_scale = view["ortho_scale"]
                camera.data.shift_x = camera.data.shift_y = 0.
            else:
                camera.data.lens = camera.data.sensor_width * view["focal_px"] / width
                camera.data.shift_x = view["shift"][0]
                camera.data.shift_y = view["shift"][1]
            direction = turn.to_3x3() @ Vector(view["sun_direction_camera"])
            lamp.rotation_euler = direction.to_track_quat("Z", "Y").to_euler()
            scene.render.resolution_x, scene.render.resolution_y = width, height
            border = view.get("border")
            scene.render.use_border = border is not None
            if border is not None:
                scene.render.use_crop_to_border = False
                (scene.render.border_min_x, scene.render.border_min_y,
                 scene.render.border_max_x, scene.render.border_max_y) = border
            scene.render.filepath = str(folder / f"{view['name']}.png")
            bpy.ops.render.render(write_still=True)
            continue
        # glTF directions (Y up) of the flat camera, then to Blender's Z up.
        a, e = math.radians(view["yaw"]), math.radians(view["pitch"])
        back, right = Vector((math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e))), Vector((math.cos(a), 0, -math.sin(a)))
        up = back.cross(right)
        lift = lambda v: Vector((v.x, -v.z, v.y))
        turn = Matrix([lift(right), lift(up), lift(back)]).transposed().to_4x4()
        place = lift(right) * view["centre"][0] + lift(up) * view["centre"][1] + lift(back) * 6 * high
        camera.matrix_world = Matrix.Translation(place) @ turn
        camera.data.ortho_scale = view["size"] / view["scale"]
        camera.data.clip_end = 20 * high
        lamp.matrix_world = turn @ Matrix.Rotation(math.radians(-35), 4, "X") @ Matrix.Rotation(math.radians(30), 4, "Y")
        scene.render.resolution_x = scene.render.resolution_y = view["size"]
        scene.render.filepath = str(folder / f"{view['name']}.png")
        bpy.ops.render.render(write_still=True)

def main():
    job = json.loads((WORK / "render.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(job_path(job["model"])))
    pictures(job, *setup(job), WORK)


if __name__ == "__main__":
    main()
