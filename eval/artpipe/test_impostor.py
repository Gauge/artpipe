"""Grid, CLI, real GLB/atlas and view-dependent Cycles card tests."""
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import capacity
import impostor


def render_fixture(dest):
    """One headless process for GLB export, Cycles bake and both card views."""
    import bpy
    from mathutils import Vector

    runpy.run_path(str(ROOT / "tools/artpipe/lathe_scene.py"))
    bpy.ops.wm.read_factory_settings()
    runpy.run_path(str(ROOT / "tools/artpipe/impostor_scene.py"))
    # These exact RGBA bytes become albedo.png when the Blender process returns.
    pixels = np.load(dest / "albedo.npy", allow_pickle=False)
    height, width, _ = pixels.shape
    meta = json.loads((dest / "bake.json").read_text())
    size, pad = meta["size"], meta["padding"]
    inner = size - 2 * pad
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.pixel_filter_type = "BOX"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = capacity.threads(8)
    scene.render.resolution_x = scene.render.resolution_y = inner
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 2
    bpy.ops.mesh.primitive_plane_add(size=2)
    card = bpy.context.object
    mat = bpy.data.materials.new("Card")
    mat.use_nodes = True
    card.data.materials.append(mat)
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.new("Atlas", width=width, height=height, alpha=True)
    tex.image.pixels.foreach_set((pixels[::-1].astype(np.float32) / 255).ravel())
    tex.image.update()
    tex.interpolation = "Closest"
    emit = nodes.new("ShaderNodeEmission")
    link(tex.outputs["Color"], emit.inputs["Color"])
    cutout = nodes.new("ShaderNodeMath")
    cutout.operation = "GREATER_THAN"
    link(tex.outputs["Alpha"], cutout.inputs[0])
    cutout.inputs[1].default_value = .5
    mix = nodes.new("ShaderNodeMixShader")
    link(cutout.outputs[0], mix.inputs[0])
    link(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    link(emit.outputs[0], mix.inputs[2])
    link(mix.outputs[0], mat.node_tree.get_output_node("ALL").inputs["Surface"])
    selected = []
    # Exact grid directions exercise lookup and orientation without cross-fading.
    for i, position in enumerate(((0, -1, 0), (-1, 0, 2))):
        cam.location = Vector(position).normalized() * 5
        cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
        card.rotation_euler = cam.rotation_euler
        view = (cam.location.x, cam.location.z, -cam.location.y)
        col, row = map(round, impostor.coordinates(meta["mode"], meta["grid"], view))
        selected.append([col, row])
        for loop in card.data.loops:
            x, y, _ = card.data.vertices[loop.vertex_index].co
            u = (col * size + pad + (x + 1) * inner / 2) / width
            v = (row * size + pad + (1 - y) * inner / 2) / height
            card.data.uv_layers.active.data[loop.index].uv = (u, 1 - v)
        card.data.update()
        scene.render.filepath = str(dest / f"card-{i}.png")
        bpy.ops.render.render(write_still=True)
    (dest / "selected.json").write_text(json.dumps(selected))


class ImpostorTests(unittest.TestCase):
    def test_direction_round_trip_including_seams_and_poles(self):
        for mode in impostor.MODES:
            for grid in (3, 4, 9):
                rows = 1 if mode == "cylindrical" else grid
                # A coincident eye has no direction. Its fallback must still
                # address a real tile for every grid and projection.
                with self.subTest(mode=mode, grid=grid, view="zero"):
                    u, v = impostor.coordinates(mode, grid, (0, 0, 0))
                    self.assertTrue(0 <= u < grid and 0 <= v < rows)
                for row in range(rows):
                    for col in range(grid):
                        eye = impostor.direction(mode, grid, col, row)
                        self.assertAlmostEqual(math.hypot(*eye), 1)
                        if mode == "hemi":
                            self.assertGreaterEqual(eye[1], -1e-10)
                        a, b = impostor.coordinates(mode, grid, eye)
                        # The folded lower edges and south-pole corners have duplicates.
                        np.testing.assert_allclose(impostor.direction(mode, grid, a, b), eye, atol=1e-7)
        self.assertEqual(impostor.direction("full", 5, 0, 0), [0, -1, 0])
        self.assertEqual(impostor.direction("hemi", 5, 2, 2), [0, 1, 0])
        self.assertEqual(impostor.coordinates("hemi", 5, (1, -1, 0)), (4, 4))
        self.assertAlmostEqual(impostor.coordinates("cylindrical", 4, (-1, 0, 1))[0], 3.5)

    def test_contract(self):
        import contract
        import main
        schema = contract.describe()["impostor"]
        self.assertEqual(schema["required"], ["input"])
        self.assertEqual(set(schema["fields"]), {"input", "mode", "grid", "size", "padding", "passes", "samples"})
        self.assertEqual(set(schema["passes"]), set(impostor.PASSES))
        self.assertNotIn("shaders", schema["defaults"])
        slots = {}
        job = main.validate({"goal": "impostor", "input": "$source"}, slots=slots)
        self.assertEqual(slots, {"source": ["glb"]})
        deps = main.steer.dependencies(job["steps"], [])
        self.assertTrue(deps["blender"])
        self.assertEqual(deps["packages"], ["PIL", "numpy"])
        self.assertFalse(deps["nodes"])
        steps = [{"id": "glb", "kind": "lathe", "profile": [[0, 0.2], [1, 0.2]]},
                 {"id": "lod", "kind": "impostor", "input": "@glb", "passes": ["albedo"]}]
        main.validate({"steps": steps + [{"id": "map", "kind": "tile", "input": "@lod/albedo.png"}]})
        with self.assertRaisesRegex(ValueError, "unavailable"):
            main.validate({"steps": steps + [{"id": "map", "kind": "tile", "input": "@lod/depth.png"}]})
        with self.assertRaisesRegex(ValueError, "glb"):
            main.validate({"steps": [{"id": "glb", "kind": "particles"}, steps[1]]})
        for key, value in (("grid", True), ("grid", 0), ("mode", "other"), ("size", 64.0),
                           ("padding", -1), ("padding", 32), ("samples", 0), ("passes", []),
                           ("passes", ["normal", "normal"]), ("passes", ["unknown"]), ("passes", "depth")):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                main.validate({"steps": [steps[0], {**steps[1], "size": 64, key: value}]})


class BlenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cmd = capacity.blender_command()
            if len(cmd) > 1 and subprocess.run([cmd[0], "info", "org.blender.Blender"],
                                               capture_output=True, timeout=300).returncode:
                raise unittest.SkipTest("Blender Flatpak unavailable")
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
            raise unittest.SkipTest(f"Blender unavailable: {exc}") from exc

    def test_lantern_and_cards(self):
        from PIL import Image
        import spatial
        import main

        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(scratch.cleanup)
        folder = Path(scratch.name)
        job = main.validate(json.loads((ROOT / "workflows/artpipe/impostor.json").read_text()))
        source, step = job["steps"]
        spatial.write_json(folder / "lathe.json", source)
        launch = spatial.run_blender

        def fixture(dest, script):
            self.assertEqual(script, "impostor_scene.py")
            try:
                launch(dest, Path(__file__).resolve())
            except RuntimeError:
                self.fail((dest / "blender.log").read_text()[-2000:])

        with (mock.patch.object(spatial, "ROOT", folder),
              mock.patch.object(spatial, "run_blender", fixture)):
            path = impostor.bake(step, folder, folder / "prop.glb")
        self.assertEqual(path.name, "impostor.json")
        meta = json.loads(path.read_text())
        json.dumps(meta, allow_nan=False)
        self.assertEqual((meta["grid"], meta["mode"], meta["size"]), (4, "hemi", 64))
        self.assertEqual(len(meta["frames"]), 16)
        self.assertEqual(meta["atlas_size"], [256, 256])
        self.assertGreater(meta["bounding_sphere"]["radius"], .25)
        np.testing.assert_allclose(meta["bounding_sphere"]["center"], [0, .25, 0], atol=.001)
        np.testing.assert_allclose(meta["pivot"], [0, 0, 0], atol=.001)
        self.assertEqual(set(meta["passes"]), set(impostor.PASSES))
        maps = {}
        for name, file in meta["passes"].items():
            with Image.open(folder / file) as image:
                self.assertEqual(image.size, (256, 256))
                maps[name] = np.asarray(image)
        alpha = maps["albedo"][:, :, 3]
        opaque = alpha == 255
        self.assertGreater(opaque.sum(), 1000)
        for pixels in maps.values():
            np.testing.assert_array_equal(pixels[:, :, 3], alpha)
        tiles = alpha.reshape(4, 64, 4, 64)
        self.assertTrue(tiles.any(axis=(1, 3)).all())
        self.assertFalse(tiles[:, [0, 1, -2, -1]].any() or tiles[:, :, :, [0, 1, -2, -1]].any())
        normals = maps["normal"][opaque, :3] / 127.5 - 1
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=.007)
        self.assertGreater(normals[:, 2].min(), 0)
        self.assertGreater(normals[:, 0].std(), .1)
        depth = maps["depth"][:, :, 0] / 255.
        self.assertTrue(np.isfinite(depth).all() and depth.min() >= 0 and depth.max() <= 1)
        self.assertGreater(np.ptp(depth[opaque]), .4)
        self.assertGreater(maps["orm"][opaque, 2].std(), 5)
        self.assertGreater(maps["emissive"][opaque, 1].max(), 100)
        self.assertNotIn("shaders", meta)

        selected = json.loads((folder / "selected.json").read_text())
        self.assertEqual(selected, [[0, 3], [1, 1]])
        masks = []
        for i, (col, row) in enumerate(selected):
            with Image.open(folder / f"card-{i}.png") as image:
                actual = np.asarray(image)[:, :, 3] > 127
            y, x = 64 * row + 2, 64 * col + 2
            expected = alpha[y:y + 60, x:x + 60] > 127
            self.assertGreater((actual & expected).sum() / (actual | expected).sum(), .98)
            masks.append(actual)
        self.assertGreater(np.count_nonzero(masks[0] != masks[1]), 200)


if __name__ == "__main__":
    if "--" in sys.argv:
        render_fixture(Path(sys.argv[sys.argv.index("--") + 1]))
    else:
        unittest.main()
