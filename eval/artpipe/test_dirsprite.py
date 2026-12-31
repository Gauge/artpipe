"""Exercise real glTF skins, clip registration and the engine-facing passes in CPU Cycles."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import capacity
import contract
import dirsprite
import dirsprite_passes
import flipbook
import main
import spatial
import sprites
import vid2sheet


RIG = """
import bpy
from pathlib import Path
import sys

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
scene = bpy.context.scene
scene.render.fps = 12
scene.frame_start, scene.frame_end = 0, 3
bpy.ops.object.armature_add(enter_editmode=True)
rig = bpy.context.object
body = rig.data.edit_bones[0]
body.name = "Base"
arm = rig.data.edit_bones.new("Arm")
arm.head, arm.tail, arm.parent = (0, 0, 1), (0, 0, 1.7), body
bpy.ops.object.mode_set(mode='OBJECT')

def finish(name, bone, rgb, glow=0):
    obj = bpy.context.object
    obj.name = name
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Metallic"].default_value = .25
    shader.inputs["Roughness"].default_value = .6
    if glow:
        shader.inputs["Emission Color"].default_value = (*rgb, 1)
        shader.inputs["Emission Strength"].default_value = glow
    obj.data.materials.append(mat)
    obj.parent = rig
    obj.modifiers.new("Skin", "ARMATURE").object = rig
    obj.vertex_groups.new(name=bone).add(list(range(len(obj.data.vertices))), 1, "REPLACE")

for name, radius, height, z, rgb in [
    ("Plinth", .82, .16, .08, (.048, .105, .148)),
    ("Drum", .75, .56, .44, (.048, .44, .45)),
    ("Rim", .78, .11, .775, (.9, .4, .08)),
    ("Neck", .42, .24, .95, (.048, .105, .148)),
]:
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=radius, depth=height, location=(0, 0, z))
    finish(name, "Base", rgb)
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=.08, depth=.72, location=(0, 0, 1.36))
finish("Mast", "Arm", (.8, .68, .4))
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.19, location=(0, 0, 1.72))
finish("Beacon", "Arm", (.93, .17, .025), .8)
bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=.1, location=(0, -.72, .65))
finish("Marker", "Base", (.9, .85, .58))

rig.animation_data_create()
base, arm = rig.pose.bones["Base"], rig.pose.bones["Arm"]
arm.rotation_mode = "XYZ"
for name, travel, angles in [("Sweep", 0, [0, .58, -.58, 0]), ("Move", .18, [0, 0, 0, 0])]:
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    rig.animation_data.action = action
    for frame, angle in enumerate(angles):
        base.location = (travel * frame, 0, 0)
        base.keyframe_insert("location", frame=frame)
        arm.rotation_euler.z = angle
        arm.keyframe_insert("rotation_euler", frame=frame)
scene.frame_set(0)
bpy.ops.export_scene.gltf(filepath=str(Path(sys.argv[-1]) / "rig.glb"), export_format="GLB",
                          export_animations=True, export_animation_mode="ACTIONS", export_frame_range=True)
"""


# Run all cases in the fixture process, resetting Blender and its scene binding
# between cases. No per-test process or independent Blender version probe.
BATCH = f"""
import importlib
sys.path.insert(0, {str(ROOT / "tools/artpipe")!r})
import dirsprite_studio
import dirsprite_scene
for job in sorted(Path(sys.argv[-1]).glob("*/bake.json")):
    bpy.ops.wm.read_factory_settings(use_empty=False)
    importlib.reload(dirsprite_studio)
    importlib.reload(dirsprite_scene)
    dirsprite_scene.main(job.parent)
"""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pixels(path):
    with Image.open(path) as image:
        return np.array(image)


class DirectionContracts(unittest.TestCase):
    def test_keyed_poses_with_action_and_stride(self):
        step = dict(poses={"a": {}, "b": {"neck": [10, 0, 0]}}, stride=2,
                    clips=[{"name": "nod", "keys": ["a", "b", "b"]}, {"name": "Walk", "frames": 3}])
        dirsprite.validate(step)
        data = {"animations": [{"name": "Walk"}, {"name": "nod"}]}
        clips = dirsprite.select_clips(step, data)
        self.assertEqual([c["end"] for c in clips], [2, 4])
        nod, walk = dirsprite.sample_ranges(step)
        self.assertIn("Whole clip", nod)
        self.assertIn("omit", walk)
        step["clips"][0]["keys"].append("missing")
        with self.assertRaisesRegex(ValueError, "pose keys"):
            dirsprite.validate(step)

    def test_render_pass_names_across_blender_versions(self):
        def exr(channel):
            def attr(name, kind, data):
                return name + b"\0" + kind + b"\0" + struct.pack("<I", len(data)) + data
            listed = channel.encode() + b"\0" + struct.pack("<i4xii", 2, 1, 1) + b"\0"
            head = (b"\x76\x2f\x31\x01" + struct.pack("<I", 2) + attr(b"channels", b"chlist", listed)
                    + attr(b"compression", b"compression", b"\0")
                    + attr(b"dataWindow", b"box2i", struct.pack("<4i", 0, 0, 0, 0)) + b"\0")
            return head + struct.pack("<QiIf", len(head) + 8, 0, 4, .25)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "passes.exr"
            for written, read in (("AO.R", "Ambient Occlusion.R"), ("Emit.G", "Emission.G"),
                                  ("IndexOB.X", "Object Index.X"), ("Ambient Occlusion.R", "Ambient Occlusion.R"),
                                  ("albedo.B", "albedo.B")):
                with self.subTest(channel=written):
                    path.write_bytes(exr("ViewLayer." + written))
                    self.assertEqual(dirsprite_passes.read_passes(path, (1, 1))[read][0, 0], .25)

    def test_standalone(self):
        steps = main.validate({"goal": "dirsprite", "input": "$model"}, slots={})["steps"]
        self.assertEqual(main.steer.resources(steps), ["blender"])
        self.assertEqual(main.steer.runtime_packages(steps), ["PIL", "numpy"])
        spec = contract.describe()["dirsprite"]
        self.assertEqual(spec["required"], ["input"])
        self.assertIn("root_motion", spec["options"]["clips"])
        self.assertIn("orm", spec["options"]["passes"])
        self.assertEqual(dirsprite.views({"directions": 7}), 7)
        self.assertEqual(dirsprite.views({"directions": 16, "mirror": True}), 9)
        self.assertTrue(main.plan(main.read_job("workflows/artpipe/dirsprite.json"))["ok"])

    def test_invalid_options(self):
        for bad in [
                {"directions": False}, {"directions": 0}, {"angle": "45"}, {"elevation": -91},
                {"camera": "wide"}, {"camera": "perspective", "ortho_scale": 2}, {"distance": -2},
                {"clips": []}, {"clips": ["Run", "Run"]}, {"clips": [{"name": "Run", "fps": 0}]},
                {"start": 2, "end": 1}, {"frames": 2, "end": 3}, {"root_motion": "lock"},
                {"sockets": [3]}, {"clips": [{"name": "A", "events": [{"frame": -1, "tag": "x"}]}]},
                {"size": [64, 8], "padding": 4}, {"pivot": [.5, 1.1]}, {"passes": ["other"]},
                {"normal_space": "object"}, {"pixelize": {"input": "x"}}, {"outline": "red"}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.validate({"goal": "dirsprite", "input": "$source", **bad}, slots={})
        with self.assertRaisesRegex(ValueError, "static"):
            main.validate({"steps": [{"id": "a", "kind": "lathe", "profile": [[0, 0.2], [1, 0.2]]},
                                     {"id": "b", "kind": "dirsprite", "input": "@a", "clips": ["Run"]}]})
        with self.assertRaisesRegex(ValueError, "missing"):
            dirsprite.select_clips({"clips": ["Run"]}, {"animations": [{"name": "Walk"}]})

    def test_references(self):
        render = {"id": "view", "kind": "dirsprite", "input": "@model", "mirror": True,
                  "directions": 8, "passes": ["normal"], "pixelize": {"size": 48}}
        for ref in ("clips/00/04/frames", "clips/00/04/frames.json", "clips/00/04/pixel/frames.json",
                    "clips/00/00/normal"):
            steps = [{"id": "model", "kind": "lathe", "profile": [[0, 0.2], [1, 0.2]]}, render,
                     {"id": "pack", "kind": "atlas", "input": "@view/" + ref}]
            self.assertTrue(main.plan({"steps": steps})["ok"])
        steps[-1]["input"] = "@view/clips/00/05/frames"
        with self.assertRaisesRegex(ValueError, "unavailable"):
            main.validate({"steps": steps})

    def test_deterministic_passes_ordering(self):
        """Extra pass files are listed sorted, whatever the requested order (not set iteration order,
        which varies between processes), so plans are byte-identical run to run."""
        passes = ["emissive", "albedo", "normal", "depth", "orm"]
        expected = ["albedo.png", "depth.png", "emissive.png", "normal.png", "orm.png"]
        for order in (passes, passes[::-1], ["color", *passes]):
            keys = list(dirsprite.outputs({"directions": 8, "passes": order}))
            self.assertEqual([k for k in keys if k in expected], expected)


class EmptyViews(unittest.TestCase):
    """Flat cards seen edge on leave some views empty."""

    def package(self, drawn, **options):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dest = Path(folder.name)
        opts = {**dirsprite.DEFAULTS, "seed": 1, "size": [16, 16], "directions": 2, "passes": ["color"], **options}
        clip = {"name": "still", "count": 1, "fps": 12, "loop": True, "events": []}
        view = {"camera_to_world": np.eye(4).tolist()}
        (dest / "dirsprite.json").write_text(json.dumps({"clips": [clip], "directions": [view, view], "camera": {}}))
        for d in range(2):
            frames = dest / f"clips/00/{d:02d}/frames"
            frames.mkdir(parents=True)
            (frames / "0000.exr").touch()

        def decode(job, raw, rotation, camera):
            color = np.zeros((16, 16, 4), "uint8")
            if int(raw.parents[1].name) in drawn:
                color[4:12, 4:12] = (200, 80, 40, 255)
            return {"color": color}

        with mock.patch.object(dirsprite_passes, "decode", decode):
            dirsprite.package(opts, dest)
        return json.loads((dest / "dirsprite.json").read_text()), dest

    def test_an_empty_view_is_listed_and_keeps_its_place(self):
        info, dest = self.package({0})
        self.assertEqual(info["empty_frames"], [1])
        self.assertEqual(len(json.loads((dest / "atlas.json").read_text())["frames"]), 2)
        self.assertNotIn("empty_frames", self.package({0, 1})[0])

    def test_pixel_frames_of_an_empty_view_are_blank(self):
        _, dest = self.package({0}, pixelize={"size": 8})
        frames = [np.asarray(Image.open(dest / f"clips/00/{d:02d}/pixel/frames/0000.png").convert("RGBA")) for d in range(2)]
        self.assertEqual(frames[0].shape, frames[1].shape)
        self.assertTrue(frames[0].any())
        self.assertFalse(frames[1].any())

    def test_only_empty_views_stop_the_step(self):
        with self.assertRaisesRegex(ValueError, "Every sprite is empty"):
            self.package(set())


class DirectionBlender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not capacity.blender_available():
            raise unittest.SkipTest("Blender unavailable")
        command = capacity.blender_command()
        if len(command) > 1 and subprocess.run([command[0], "info", "org.blender.Blender"],
                                               capture_output=True).returncode:
            raise unittest.SkipTest("Blender Flatpak unavailable")
        temp = ROOT / "data/artpipe/tmp"
        temp.mkdir(parents=True, exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=temp)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        source = cls.folder / "rig.glb"
        tracks = {"animations": [{"name": "Move"}, {"name": "Sweep"}]}
        material = dict(directions=1, clips=["Move"], frames=1, elevation=25, samples=8,
                        passes=list(dirsprite.PASSES), normal_space="world", ortho_scale=3.1, distance=5,
                        toon=True, outline="#102030", pixelize={"size": 24, "palette": ["#ffaa04", "#095555"]})
        cases = {
            "sweep": dict(directions=4, clips=["Sweep"], fps=12, start=0, end=3, elevation=0,
                          events=[{"frame": 1, "tag": "peak"}], sockets=["Base", "Arm"],
                          passes=["normal", "depth"], columns=4),
            "motion": dict(directions=4, angle=30, mirror=True, camera="perspective", elevation=25,
                           size=[64, 72], pivot=[.5, .75], sockets=["Base"],
                           clips=[{"name": "Move", "root_motion": "in-place", "root": "Base", "fps": 8, "start": 1},
                                  {"name": "Sweep", "fps": 12, "start": 1, "end": 2}]),
            "whole": dict(directions=3, clips=["Sweep"], fps=12, elevation=30, sockets=["Base"], samples=1,
                          events=[{"frame": 3, "tag": "end"}]),
            "material": material,
            "repeat": material,
        }
        for name, settings in cases.items():
            folder = cls.folder / name
            folder.mkdir()
            job = {"kind": "dirsprite", "size": 64, "samples": 4, "padding": 4,
                   "seed": 17, "preview": False, **settings}
            dirsprite.validate(job)
            spatial.write_json(folder / "bake.json", dirsprite.prepare(job, source, tracks))
        script = cls.folder / "fixture.py"
        script.write_text(RIG + BATCH)
        try:
            with mock.patch.object(spatial, "ROOT", cls.folder):
                spatial.run_blender(cls.folder, script)
        except RuntimeError as exc:
            raise RuntimeError((cls.folder / "blender.log").read_text()[-2000:]) from exc

    def bake(self, name):
        folder = self.folder / name
        dirsprite.package(read(folder / "bake.json"), folder)
        self.assertFalse(list(folder.rglob("*.exr")))
        return folder

    def test_plan_shows_sample_times_and_keeps_fixed_steps(self):
        views = dict(id="views", kind="dirsprite", input=str((self.folder / "rig.glb").relative_to(ROOT)),
                     frames=8, require_animation=True)
        job = {"steps": [views]}
        note, = main.plan(job, brief=True)["sample_ranges"]["views"]
        self.assertIn("0..7", note)
        self.assertIn("0.000..0.583 s", note)
        self.assertIn("omit", note)
        views.update(start=2, stride=3, clips=[{"name": "Sweep", "end": 10}, "Move"])
        run, walk = main.plan(job)["sample_ranges"]["views"]
        self.assertIn("Sweep", run)
        self.assertIn("2..8", run)
        self.assertIn("stride 3", run)
        self.assertIn("2..23", walk)

    def test_result_and_status_include_the_actual_sample_range(self):
        import runs

        step = dict(id="preview", kind="dirsprite", input=str((self.folder / "rig.glb").relative_to(ROOT)),
                    directions=1, size=32, samples=1, clips=["Sweep"], fps=12, frames=2)
        with mock.patch.object(main, "OUT", self.folder / "output/artpipe"):
            result = main.run({"steps": [step]})
            status = runs.Run(ROOT, result["manifest"], self.folder).summary()
        note, = result["sample_ranges"]["preview"]
        self.assertIn("0..1 (0.000..0.083 s) of 0.250 s", note)
        self.assertEqual(status["sample_ranges"], result["sample_ranges"])

    def test_directions_and_frames(self):
        folder = self.bake("sweep")
        info = read(folder / "dirsprite.json")
        self.assertEqual([a["angle"] for a in info["directions"]], list(range(0, 360, 90)))
        self.assertEqual(info["pivot"], [.5, 60/64])
        self.assertAlmostEqual(info["camera"]["pixels_per_unit"], 56 / 1.91, places=3)
        clip, = info["clips"]
        self.assertEqual((clip["count"], clip["name"], clip["loop_match"]), (4, "Sweep", True))
        self.assertEqual(clip["durations_ms"], [83, 84, 83, 83])
        self.assertEqual(len(clip["directions"]), 4)
        self.assertEqual(len(info["frameTags"]), 4)
        self.assertEqual(info["frameTags"][-1]["to"], 15)
        self.assertEqual([event["frame"] for event in info["events"]], list(range(1, 16, 4)))
        for d in clip["directions"]:
            seq = folder / d["folder"]
            defaults, files = vid2sheet.read_sequence(seq / "frames.json")
            self.assertEqual(defaults["pivot"], info["pivot"])
            self.assertEqual(len(files), 4)
            self.assertEqual(len(d["sockets"]), 4)
            for f in files:
                rgba = pixels(f)
                mask = rgba[:, :, 3] > 0
                self.assertFalse(rgba[~mask].any())
                y, x = np.where(mask)
                self.assertAlmostEqual((x.min() + x.max() + 1) / 2, 32, delta=1)
                self.assertAlmostEqual(y.max()+1, 60, delta=1)
                self.assertAlmostEqual(x.max()-x.min()+1, 48, delta=2)
                normal = pixels(seq / "normal" / f.name)
                np.testing.assert_array_equal(normal[:, :, 3], rgba[:, :, 3])
                vectors = normal[mask, :3].astype(float) / 127.5 - 1
                np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=.007)
                self.assertGreater(normal[47, 32, 2], 245)
                depth = pixels(seq / "depth" / f.name)
                self.assertEqual(depth.dtype, np.uint16)
                # A horizontal ray from the near pole across a cylindrical wall.
                self.assertTrue((np.diff(depth[47, 33:52:3].astype(int)) > 0).all())
            self.assertEqual(files[0].read_bytes(), files[-1].read_bytes())
        self.assertNotEqual(files[0].read_bytes(), files[1].read_bytes())
        dest = self.folder / "one"
        dest.mkdir()
        sprites._atlas({"input": seq / "frames.json", "preview": False}, dest, Path)
        one = flipbook.convert(read(dest / "atlas.json"))
        self.assertEqual(one["timeline"]["durations_ms"], clip["durations_ms"])
        all_views = read(flipbook.flipbook({"input": str(folder / "atlas.json")}, dest, Path, None))
        self.assertEqual(all_views["timeline"]["count"], 16)
        self.assertEqual(all_views["pivot"], info["pivot"])
        self.assertEqual(pixels(folder / "depth.png").dtype, np.uint16)
        self.assertEqual(pixels(folder / "normal.png").shape, pixels(folder / "atlas.png").shape)

    def test_a_whole_loop_leaves_out_its_closing_frame_and_stands_on_its_pivot(self):
        info = read(self.bake("whole") / "dirsprite.json")
        clip, = info["clips"]
        note, = dirsprite.sample_ranges({"clips": ["Sweep"]}, self.folder / "whole")
        self.assertIn("0..2 (0.000..0.167 s) of 0.250 s. Whole clip.", note)
        self.assertEqual((clip["count"], clip["loop"], clip["events"][0]["frame"]), (3, True, 0))
        self.assertEqual(len(info["frameTags"]), 3)
        self.assertLess(info["pivot"][1] * 64, 58)
        for d in clip["directions"]:            # the foot of the rig is on the pivot in every view
            np.testing.assert_allclose(d["sockets"][0]["Base"], [64 * v for v in info["pivot"]], atol=1)

    def test_clip_timing_motion_and_mirrors(self):
        folder = self.bake("motion")
        info = read(folder / "dirsprite.json")
        self.assertEqual([d["source"] for d in info["directions"]], [0, 1, 2, 1])
        self.assertEqual([d["angle"] for d in info["directions"]], [30, 120, 210, 300])
        self.assertTrue(info["directions"][-1]["mirror_x"])
        self.assertEqual(info["camera"]["type"], "perspective")
        self.assertEqual(info["pivot"], [.5, .75])
        move, sweep = info["clips"]
        self.assertEqual(move["durations_ms"], [125]*2)
        self.assertTrue(move["loop_match"])
        self.assertFalse(sweep["loop_match"])
        self.assertEqual(sweep["durations_ms"], [83, 84])
        np.testing.assert_allclose(move["root_motion"], [[0]*4, [.27, 0, 0, 0]], atol=1.e-5)
        for clip in (move, sweep):
            self.assertEqual(len(clip["directions"]), 3)
            for d in clip["directions"]:
                sockets = np.asarray([item["Base"] for item in d["sockets"]])
                np.testing.assert_allclose(sockets - sockets[0], 0, atol=.001)
                other = move["directions"][d["index"]]["sockets"][0]["Base"]
                np.testing.assert_allclose(sockets[0], other, atol=.001)
        self.assertEqual(flipbook.convert(read(folder / "atlas.json"))["timeline"]["count"], 12)

    def test_registered_materials_and_determinism(self):
        first = self.bake("material")
        second = self.bake("repeat")
        for leaf in ["dirsprite.json", "atlas.json", *read(first / "dirsprite.json")["passes"].values()]:
            self.assertEqual((first / leaf).read_bytes(), (second / leaf).read_bytes(), leaf)
        info = read(first / "dirsprite.json")
        self.assertEqual(info["camera"]["distance"], 5)
        self.assertEqual(info["camera"]["ortho_scale"], 3.1)
        self.assertFalse(info["clips"][0]["loop_match"])
        folder = first / "clips/00/00"
        ids = pixels(folder / "id/0000.png")[:, :, 0]
        drum = int(next(k for k, v in info["objects"].items() if v == "Drum"))
        self.assertGreater((ids == drum).sum(), 30)
        self.assertGreater(pixels(first / "shadow.png")[:, :, 3].max(), 0)
        self.assertGreater(pixels(first / "emissive.png")[:, :, 0].max(), 80)
        base = pixels(folder / "albedo/0000.png")
        np.testing.assert_allclose(np.median(base[ids == drum, :3], axis=0), [62, 177, 179], atol=3)
        orm = pixels(folder / "orm/0000.png")
        np.testing.assert_allclose(np.median(orm[ids == drum, 1:3], axis=0), [153, 64], atol=2)
        np.testing.assert_array_equal(orm[:, :, 0], pixels(folder / "ao/0000.png")[:, :, 0])
        tangent = pixels(folder / "tangent/0000.png")
        np.testing.assert_allclose(np.median(tangent[ids == drum, :3], axis=0), [128, 128, 255], atol=1)
        _, pixel_files = vid2sheet.read_sequence(folder / "pixel/frames.json")
        self.assertEqual(pixels(pixel_files[0]).shape, (24, 24, 4))
        self.assertEqual(set(np.unique(pixels(pixel_files[0])[:, :, 3])), {0, 255})


if __name__ == "__main__":
    unittest.main()
