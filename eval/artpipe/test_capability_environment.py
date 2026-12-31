import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.environment.projection import cube_faces, diffuse, directions, grounded, linear_srgb, references, twilight
from capabilities.environment import brackets, plan, run
from capabilities.environment.plan import accept_file
from PIL import Image
import main
import contract


class EnvironmentTests(unittest.TestCase):
    def test_matched_axes_and_peak(self):
        np.testing.assert_allclose(linear_srgb(np.array([0., .01, .5, 1.])),
                                   [0., .01 / 12.92, .21404114, 1.])
        rays = directions(64)[0].reshape(32, 64, 3)
        sky = 1 + rays
        sky[9, 4] = (1, 8, 2)
        result = references(sky, diffuse(sky, 24))
        np.testing.assert_allclose(result["peak_luminance"]["toward"], rays[9, 4])
        self.assertEqual(result["peak_luminance"]["pixel_xy"], [4, 9])
        np.testing.assert_allclose(result["axes"]["nz"]["sky"], [1, 1, 0], atol=.005)
        np.testing.assert_allclose(result["axes"]["px"]["diffuse"], [5/3, 1, 1], atol=.03)
        # Band means follow the vertical ramp and keep a uniform sky exact.
        greens = [band["rgb"][1] for band in result["bands"]]
        self.assertEqual([b["degrees"][0] for b in result["bands"]], [-90, -10, 0, 10, 30])
        self.assertTrue(all(a < b for a, b in zip(greens, greens[1:])))
        flat = references(np.full((32, 64, 3), .25), np.full((32, 64, 3), .25))
        np.testing.assert_allclose([b["rgb"] for b in flat["bands"]], .25, atol=1e-12)
        # The minimum width 16 has no row centre within 10 degrees of the horizon.
        coarse = references(np.full((8, 16, 3), .5), np.full((8, 16, 3), .5))
        np.testing.assert_allclose([b["rgb"] for b in coarse["bands"]], .5, atol=1e-12)

    def test_the_ground_sends_back_its_share_of_the_sky_light(self):
        sky = np.zeros((32, 64, 3))
        sky[:16] = (1, 2, 4)
        lit = grounded(sky, .3)
        np.testing.assert_array_equal(lit[:16], sky[:16])
        np.testing.assert_allclose(lit[16:], np.broadcast_to([.3, .6, 1.2], (16, 64, 3)))
        self.assertFalse(grounded(sky, 0)[16:].any())
        self.assertFalse(sky[16:].any())
        step = {"width": 64, "filter_width": 4, "input": "sky.hdr", "ground": .5}
        with self.assertRaisesRegex(ValueError, "ground apply only to physical skies"):
            plan.validate(step)

    def test_an_evening_sky_has_no_black_hill_opposite_the_sun(self):
        height = np.linspace(1, 0, 32, endpoint=False)[:, None]              # 1 at the zenith, near 0 at the horizon
        sun = (1 - np.cos(np.linspace(0, 2*np.pi, 64, endpoint=False))) / 2  # 0 opposite the sun, 1 below it
        shade = np.clip(height / np.maximum(.3 * (1 - sun), 1e-6), 0, 1)     # the shadow of the earth
        sky = np.zeros((64, 64, 3), np.float32)
        sky[:32] = (.02 + .1 * sun * (1-height))[..., None] * shade[..., None] * np.array([.8, .9, 1.2])
        lit = twilight(sky, -4)[:32].mean(axis=2)
        self.assertLess(sky[31, 0].mean(), .2 * sky[0, 0].mean(), "the hill is there before")
        self.assertGreater(lit[31, 0], .8 * lit[0, 0])
        self.assertGreater(lit[:, 0].min(), .8 * lit[0, 0])
        np.testing.assert_array_equal(twilight(sky, -4)[:, 32], sky[:, 32])   # under the sun nothing changes
        self.assertIs(twilight(sky, 0), sky)
        self.assertLess(abs(twilight(sky, -.01) - sky).max(), .001)           # no jump at sunset

    def test_hdr_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.hdr"
            path.write_bytes(b"#?RADIANCE\n")
            self.assertTrue(accept_file("input", path))
            job = dict(kind="dirsprite", hdri=path.name)
            contract.check_inputs(job, {}, path.parent.joinpath)
            path.write_bytes(b"junk")
            with self.assertRaisesRegex(ValueError, "header"):
                contract.check_inputs(job, {}, path.parent.joinpath)

    def test_projection_and_energy(self):
        rays = directions(64)[0].reshape(32, 64, 3)
        centers = [face[2, 2] for _, face in cube_faces(rays, 5)]
        expected = [[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]]
        np.testing.assert_allclose(centers, expected, atol=.05)
        np.testing.assert_allclose(diffuse(3 + rays, 64), 3 + rays * 2/3, atol=1e-5)
        with self.assertRaisesRegex(ValueError, "width"):
            main.plan({"goal":"environment", "width":29})

    def test_brackets_shifts_motion_and_clipping(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            truth = np.random.default_rng(45).uniform(.05, .55, (48, 96, 3))
            truth[6:10, 9:12] = 2
            truth[13, 40] = (7, 0, 0)
            step = dict(brackets=["a.png", "b.png", "c.png"], exposures=[-2, 0, 1], width=96)
            for i, (name, stop) in enumerate(zip(step["brackets"], step["exposures"])):
                rgb = truth.copy()
                if i == 2:
                    rgb[24:29, 51:55] = .001
                linear = (rgb * 2.**stop).clip(0, 1)
                frame = np.where(linear <= .0031308, linear*12.92, 1.055*linear**(1/2.4)-.055)
                Image.fromarray(np.roll(np.rint(frame*255).astype(np.uint8), (1-i, i-1),
                                        axis=(0, 1))).save(dest / name)
            image, report = brackets.stitch(step, dest, dest.joinpath)
            self.assertEqual([f["shift_px"] for f in report["stacks"][0]["frames"]],
                             [[1, -1], [0, 0], [-1, 1]])
            self.assertAlmostEqual(image[7, 10, 0], 2, delta=.018)
            self.assertEqual(report["ghost_pixels"], 20)
            np.testing.assert_allclose(image[24:29, 51:55], truth[24:29, 51:55], atol=.005)
            self.assertEqual(report["highlight_pixels"], 1)
            self.assertEqual(report["shadow_pixels"], 1)
            with Image.open(dest / "clipped.png") as im:
                self.assertEqual(im.getpixel((40, 13)), (255, 0, 255))

    def test_oriented_stacks_and_holes(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            dirs = [[y, p, 0, 105] for y, p in
                    [(0, 0), (90, 0), (180, 0), (270, 0), (0, 90), (0, -90)]]
            files = []
            for i in range(6):
                for gain in (1, 2):
                    name = f"{i}_{gain}.png"
                    byte = round(255*(1.055*((i+1)*gain/16)**(1/2.4)-.055))
                    Image.new("RGB", (24, 24), (byte,)*3).save(dest / name)
                    files.append(name)
            step = dict(width=64, exposures=[0, 1], directions=dirs, brackets=files)
            rgb, _ = brackets.stitch(step, dest, dest.joinpath)
            np.testing.assert_allclose(rgb[[16,16,16,16,0,31], [32,48,0,16,32,32], 0],
                                       np.arange(1,7)/16, atol=.004)
            with self.assertRaisesRegex(ValueError, "uncovered"):
                brackets.stitch(dict(step, directions=dirs[:-1]), dest, dest.joinpath)
            # A second, clipped view of the same direction must not spoil
            # a region recovered at the original exposure.
            Image.new("RGB", (24, 24), "white").save(dest / "white.png")
            duplicate = dict(step, directions=[dirs[0]]+dirs,
                             brackets=["white.png", "white.png"]+files)
            recovered, report = brackets.stitch(duplicate, dest, dest.joinpath)
            np.testing.assert_allclose(recovered, rgb)
            self.assertEqual(report["highlight_pixels"], 0)

    def test_bracket_contract(self):
        base = dict(width=64, filter_width=4, elevation=30, rotation=0, samples=8,
                    brackets=["a", "b"], exposures=[0, 1])
        plan.validate(base)
        for options in (dict(exposures=[0, 0]), dict(brackets=["a"]), dict(input="a"),
                        dict(directions=[[0, 91, 0, 100]]), dict(samples=7)):
            with self.assertRaises(ValueError):
                plan.validate(dict(base, **options))
        self.assertIn("ghost.png", plan.outputs(dict(base, ktx2=False)))

    def bracket_stack(self, exposures, directions=None):
        stacks = len(directions) if directions else 1
        step = {"width": 64, "filter_width": 4, "elevation": 30, "rotation": 0, "samples": 8,
                "exposures": exposures,
                "brackets": [f"stop{index}.png" for index in range(stacks * len(exposures))]}
        return (step | {"directions": directions}) if directions else step

    def test_condition_rules_name_the_fields_they_gate(self):
        self.assertEqual(set(plan.CONDITIONS),
                         {"elevation,rotation,samples,ground", "exposures,directions", "heading"})

    def test_accept_file_reads_the_openexr_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.exr"
            path.write_bytes(b"v/1\x01\x2a\x00\x00\x00")
            self.assertTrue(accept_file("input", path))

    def test_accept_file_refuses_an_hdr_outside_the_input_role(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.hdr"
            path.write_bytes(b"#?RADIANCE\n")
            self.assertIs(accept_file("brackets", path), False)

    def test_sun_controls_on_an_input_step_are_refused(self):
        with self.assertRaisesRegex(ValueError, "physical skies"):
            plan.validate(dict(width=64, filter_width=4, input="room.hdr",
                               elevation=30, rotation=0, samples=7))

    def test_heading_requires_input_or_brackets(self):
        with self.assertRaisesRegex(ValueError, "heading requires input or brackets"):
            plan.validate(dict(width=64, filter_width=4, heading=90))

    def test_exposures_and_directions_require_brackets(self):
        for options in ({"exposures": [0, 1]}, {"directions": [[0, 0, 0, 90]]}):
            with self.subTest(options=options), self.assertRaisesRegex(
                    ValueError, "exposures and directions require brackets"):
                plan.validate(dict(width=64, filter_width=4, **options))

    def test_exposure_limits_are_inclusive(self):
        plan.validate(self.bracket_stack([-32, 32]))

    def test_exposures_beyond_the_ev_limits_are_refused(self):
        for exposures in ([-32.5, 0], [0, 32.5], [0, 40]):
            with self.subTest(exposures=exposures), self.assertRaisesRegex(
                    ValueError, "two or more distinct exposures"):
                plan.validate(self.bracket_stack(exposures))

    def test_a_stack_needs_two_exposures(self):
        with self.assertRaisesRegex(ValueError, "two or more distinct exposures"):
            plan.validate(self.bracket_stack([1]))

    def test_direction_edges_are_allowed(self):
        plan.validate(self.bracket_stack([0, 1], directions=[[0, -90, 0, 1], [180, 90, 0, 179]]))

    def test_direction_values_beyond_the_limits_are_refused(self):
        for direction in ([0, -90.5, 0, 90], [0, 0, 0, 0], [0, 0, 0, 180], [0, 0, 0, 180.5]):
            with self.subTest(direction=direction), self.assertRaisesRegex(
                    ValueError, "yaw, pitch, roll, horizontal FOV"):
                plan.validate(self.bracket_stack([0, 1], directions=[direction]))

    def test_directions_are_four_plain_numbers(self):
        for direction in ([0, 0, 0, 90, 1], [0, 0, True, 90]):
            with self.subTest(direction=direction), self.assertRaisesRegex(
                    ValueError, "yaw, pitch, roll, horizontal FOV"):
                plan.validate(self.bracket_stack([0, 1], directions=[direction]))

    def test_every_direction_gets_its_own_stack(self):
        directions = [[0, 0, 0, 90], [90, 0, 0, 90]]
        step = self.bracket_stack([0, 1], directions=directions)
        plan.validate(step)
        with self.assertRaisesRegex(ValueError, "one complete exposure stack per direction"):
            plan.validate(dict(step, brackets=step["brackets"][:2]))


class EnvironmentRunTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dest = self.root / "out"
        self.dest.mkdir()
        self.preview = np.arange(16*8*3, dtype=np.uint16).astype(np.uint8).reshape(8, 16, 3)
        self.step = {"width": 16, "ktx2": False}

    def render_scene(self, dest, path):
        self.assertEqual((dest, path), (self.dest, "capabilities/environment/scene.py"))
        (dest / "preview.raw").write_bytes(self.preview.tobytes())
        (dest / "environment.exr").write_bytes(b"fixture radiance")

    def test_direct_hdr_resolves_for_the_scene_without_changing_the_original_step(self):
        step = self.step | {"input": "room.hdr"}
        resolve = Mock(side_effect=self.root.joinpath)
        with (
            patch.object(run.spatial, "run_blender", side_effect=self.render_scene) as scene,
            patch.object(run.shutil, "which", side_effect=AssertionError("KTX is disabled")),
        ):
            self.assertEqual(run.run(step, self.dest, resolve, None), self.dest / "environment.exr")
        scene.assert_called_once_with(self.dest, "capabilities/environment/scene.py")
        resolve.assert_called_once_with("room.hdr")
        self.assertEqual(step["input"], "room.hdr")
        self.assertEqual(json.loads((self.dest / "request.json").read_text()),
                         self.step | {"input": str(self.root / "room.hdr")})
        self.assertFalse((self.dest / "preview.raw").exists())
        with Image.open(self.dest / "preview.png") as preview:
            self.assertEqual((preview.mode, preview.size), ("RGB", (16, 8)))
            np.testing.assert_array_equal(preview, self.preview)

    def test_bracket_panorama_and_capture_report_reach_blender_then_temporary_pixels_are_removed(self):
        panorama = self.preview.astype(np.float32)/16
        capture = {"stacks": [{"frames": [{"exposure": -.5}, {"exposure": .5}]}], "highlight_pixels": 5}
        step = self.step | {"brackets": ["a.png", "b.png"], "exposures": [-.5, .5]}
        seen = None

        def scene(dest, path):
            nonlocal seen
            seen = json.loads((dest / "request.json").read_text())
            np.testing.assert_array_equal(np.load(dest / "linear.npy"), panorama)
            self.render_scene(dest, path)

        with (
            patch.object(brackets, "stitch", return_value=(panorama, capture)) as stitch,
            patch.object(run.spatial, "run_blender", side_effect=scene),
        ):
            output = run.run(step, self.dest, self.root.joinpath, None)
        self.assertEqual(output.read_bytes(), b"fixture radiance")
        self.assertEqual(stitch.call_args.args[:2], (step | {"capture": capture}, self.dest))
        self.assertIsNot(stitch.call_args.args[0], step)
        self.assertEqual(stitch.call_args.args[2]("a.png"), self.root / "a.png")
        self.assertNotIn("capture", step)
        self.assertEqual(seen, step | {"capture": capture})
        self.assertFalse((self.dest / "linear.npy").exists())

    def test_ktx_creation_uses_pinned_face_order_and_validates_with_the_same_binary(self):
        pinned = self.root / "packages/ktx/bin/ktx"
        binary = str(self.root / "bin/ktx")
        for installed in (True, False):
            with (
                self.subTest(installed=installed),
                patch.object(run, "runtime_home", self.root),
                patch.object(run.spatial, "run_blender", side_effect=self.render_scene),
                patch.object(run.shutil, "which", side_effect=lambda name: binary if name == "ktx" or installed else None) as which,
                patch.object(run.subprocess, "run") as shell,
            ):
                run.run(self.step | {"ktx2": True}, self.dest, self.root.joinpath, None)
            self.assertEqual([call.args for call in which.call_args_list], [(str(pinned),)] + ([] if installed else [("ktx",)]))
            cube = self.dest / "cube.ktx2"
            self.assertEqual([call.args[0] for call in shell.call_args_list], [
                [binary, "create", "--cubemap", "--format", "R32G32B32A32_SFLOAT",
                 *(self.dest / "cube" / f"{name}.exr" for name in ("px", "nx", "py", "ny", "pz", "nz")), cube],
                [binary, "validate", cube],
            ])
            self.assertEqual([call.kwargs for call in shell.call_args_list], [{"check": True}]*2)
        with (
            patch.object(run.spatial, "run_blender", side_effect=self.render_scene),
            patch.object(run.shutil, "which", return_value=None),
            patch.object(run.subprocess, "run") as shell,
            self.assertRaisesRegex(RuntimeError, "^Install KTX Tools or disable ktx2$"),
        ):
            run.run(self.step | {"ktx2": True}, self.dest, self.root.joinpath, None)
        shell.assert_not_called()
