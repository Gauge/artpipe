"""Sheet checks against small manufactured cases with known defects."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import WeakSet

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]

import assemble
import quads as q
import glb_maps
from spatial import GLBuffer
from workbench import apart_check, closed, delivery, detail_check, finish_check, match, moves, outline_check, place, sheet_render, sides, touch
from workbench.check_surface import Surface
from workbench.delivery_review import motion as delivery_motion
from workbench.posed import Model
from workbench.sides import Scene, registered_sheet
from workbench.sight import Sight
from capabilities.retexture.raster import nearest_faces


class Checks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def model(self, name, parts):
        path = self.folder / (name + ".glb")
        q.write(path, parts)
        return path

    def sheet(self, model, angles=((0, 0),), rgb=(140, 140, 140), **rules):
        scene = Scene(model)
        views = []
        for i, (yaw, pitch) in enumerate(angles):
            camera = Sight(yaw, pitch, 0, 2, (0, 0, 0), (64, 64))
            xy, depth = camera.project(scene.points)
            face = nearest_faces(xy, scene.faces, depth, (128, 128))
            rgba = np.zeros((128, 128, 4), np.uint8)
            rgba[face >= 0] = (*rgb, 255)
            image = f"view{i}.png"
            Image.fromarray(rgba).save(self.folder / image)
            views.append({"name": f"view{i}", "image": image, **camera.told()})
        path = self.folder / "sheet.json"
        path.write_text(json.dumps({"views": views, **rules}))
        return path

    def test_drive_requires_parts_and_enough_input_rotation(self):
        source = self.model("drive", {"input": q.block((20, 20, 10)),
                                      "output": q.block((20, 20, 10), at=(0, 0, 10))})
        parts = Model(source).parts
        rule = {"a": "input", "b": "output", "frame": "input", "axis": [0, 1, 0], "ratio": 2}
        limits = match.LIMITS["percent"]
        with patch.object(moves, "GRID", 24):
            stationary = moves.check(parts, [], .02, limits, drives=[rule])
            self.assertEqual(stationary["status"], "not checked")
            self.assertEqual(stationary["unchecked_drives"][0]["input_turn_degrees"], 0)
            self.assertEqual(moves.check(parts, [], .02, limits, drives=[{**rule, "frame": None}])["status"], "not checked")
            for field, name in (("b", "absent gear"), ("frame", "absent frame")):
                missing = moves.check(parts, [], .02, limits, drives=[{**rule, field: name}])
                self.assertEqual(missing["status"], "fail")
                self.assertEqual(missing["wrong_movement"][0]["missing"], [name])

    def test_placement_mask_decodes_alpha_and_native_grayscale(self):
        shape = np.zeros((6, 6), dtype=np.uint8)
        shape[2:4, 1:5] = 1
        indexed = Image.fromarray(shape).convert("P")
        indexed.putpalette([255, 255, 255, 0, 0, 0])
        grayscale_alpha = Image.merge("LA", (Image.new("L", (6, 6)), Image.fromarray(shape * 255)))
        images = [(indexed, {"transparency": 0}), (grayscale_alpha, {}),
                  (Image.fromarray(np.where(shape, 65535, 1024).astype("uint16")), {}),
                  (Image.fromarray(shape * 255), {})]
        for image, options in images:
            with self.subTest(mode=image.mode):
                path = self.folder / "part mask.png"
                image.save(path, **options)
                np.testing.assert_array_equal(place.mask(path, 6), shape.astype(bool))

    def test_placement_names_missing_mask_views(self):
        source = self.model("box", {"box": q.block((3, 4, 5))})
        sheet = self.folder / "views.json"
        sheet.write_text(json.dumps({"views": [{"name": "front", "yaw": 0, "pitch": 0,
                                               "size": 64, "scale": 800, "centre": [0, 0]}]}))
        parts = self.folder / "parts.json"
        for masks, expected in (({"side": "side mask.png"}, "register the mask views: side"),
                                ({}, "give masks from two registered views")):
            parts.write_text(json.dumps({"box": {"mesh": source.name, "masks": masks}}))
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(place.main([str(sheet), str(parts)]), 1)
            self.assertIn(expected, json.loads(output.getvalue())["error"])

    def test_movement_range_rejects_a_missing_reference_part(self):
        path = self.model("slider", {"slider": q.block((20, 20, 10))})
        parts = Model(path).parts
        rule = {"part": "slider", "axis": [1, 0, 0], "move": .005}
        poses = [{"slider": assemble.move(x)} for x in (0, .006)]
        with patch.object(moves, "GRID", 24):
            self.assertEqual(moves.check(parts, poses, .02, match.LIMITS["percent"], ranges=[rule])["status"], "pass")
            result = moves.check(parts, poses, .02, match.LIMITS["percent"], ranges=[{**rule, "to": "absent frame"}])
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["wrong_movement"][0]["missing_to"], "absent frame")

    def test_movement_broad_phase_allocates_grids_only_for_candidate_pairs(self):
        a = q.block((10, 10, 10))
        mesh = self.model("many", {
            "first": a, "second": q.block((10, 10, 10), at=(10, 0, 0)),
            "third": q.block((10, 10, 10), at=(100, 0, 0)),
            "fourth": q.block((10, 10, 10), at=(125, 0, 0)),
            "isolated": q.block((10, 10, 10), at=(200, 0, 0)),
        })
        parts = Model(mesh).parts
        live, builds = WeakSet(), []
        solid_type = moves.Solid
        def track(points, faces, room):
            solid = solid_type(points, faces, room)
            live.add(solid)
            builds.append((round(points[:, 0].mean(), 3), len(live)))
            return solid

        rest = dict.fromkeys(parts, np.eye(4))
        next_pose = {**rest, "fourth": assemble.move(-.015)}
        with patch.object(moves, "Solid", side_effect=track), patch.object(moves, "GRID", 16):
            result = moves.check(parts, [rest, next_pose], .01, match.LIMITS["percent"])
        self.assertEqual(result["status"], "fail")
        self.assertEqual(sorted(x for x, _ in builds), [0., .01, .1, .125])
        self.assertEqual(max(count for _, count in builds), 2)
        self.assertEqual(len(live), 0)
        self.assertTrue(result["loose"])

    def test_movement_reports_pairs_that_exceed_memory_budget(self):
        mesh = self.model("contact", {"first": q.block((10, 10, 10)),
                                      "second": q.block((10, 10, 10), at=(10, 0, 0))})
        parts = Model(mesh).parts
        with (patch.object(moves, "_physical_ram_mib", return_value=0, create=True),
              patch.object(moves, "GRID", 16), patch.object(moves, "Solid", wraps=moves.Solid) as solid):
            result = moves.check(parts, [], .01, match.LIMITS["percent"])
            failure = moves.check(parts, [], .01, match.LIMITS["percent"],
                                  ranges=[{"part": "first", "axis": [1, 0, 0], "move": .001}])
        self.assertEqual(result["status"], "not checked")
        pair, = result["unchecked_pairs"]
        self.assertEqual(pair["parts"], ["first", "second"])
        self.assertEqual(pair["status"], "not checked")
        self.assertIn("memory", pair["reason"])
        self.assertEqual(result["loose"], [])
        self.assertEqual(failure["status"], "fail")
        self.assertTrue(failure["wrong_movement"])
        self.assertEqual(failure["unchecked_pairs"], [pair])
        solid.assert_not_called()

    def test_movement_keeps_local_clearance_with_scaled_poses(self):
        mesh = self.model("scaled", {"first": q.block((10, 10, 10)),
                                    "second": q.block((10, 10, 10), at=(10.025, 0, 0))})
        parts = Model(mesh).parts
        pose = dict.fromkeys(parts, np.diag([10, 1, 1, 1]))
        with patch.object(moves, "GRID", 16):
            result = moves.check(parts, [pose], .01, match.LIMITS["percent"])
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["loose"], [])

    def movement_report(self, shapes, poses, order, height=1., grid=16):
        """Movement check at one pose, the parts given in `order`, with a 1 % reach (shapes in millimetres)."""
        whole = Model(self.model("scaled", shapes)).parts
        limits = {**match.LIMITS["percent"], "loose": 1, "clash": .1}
        with patch.object(moves, "GRID", grid):
            return moves.check({n: whole[n] for n in order}, [{n: poses[n] for n in order}], height, limits)

    def lump_claims(self, result):
        """The lump reports of a result, and whether any whole part was told loose."""
        return [r for r in result["loose"] if "lumps" in r], any("lumps" not in r for r in result["loose"])

    def test_scaled_part_keeps_lumps_attached_to_a_neighbour_that_is_near_in_the_world(self):
        # A part scaled down by its pose, and a neighbour in the world frame that lies over both lumps. The gap is
        # half the reach in the world, and far more than the reach in the frame of the scaled part.
        for scale in (.05, .1, .25, .5):
            wide = 2 * 2300 * scale
            shapes = {"split": q.joined(q.block((600, 1000, 1000), at=(-2000, 0, 0)), q.block((600, 1000, 1000), at=(2000, 0, 0))),
                      "neighbor": q.block((wide, 50, 100), at=(0, 500 * scale + 5 + 25, 0))}
            poses = {"split": np.diag([scale, scale, scale, 1]), "neighbor": np.eye(4)}
            for order in (("split", "neighbor"), ("neighbor", "split")):
                with self.subTest(scale=scale, order=order):
                    self.assertEqual(self.movement_report(shapes, poses, order, grid=32)["loose"], [])

    def test_scaled_part_reports_lumps_and_parts_that_are_far_in_both_frames(self):
        # The neighbour is three reaches away in the world and in the frame of the scaled part; a unit scale is no exception.
        for scale in ((.1, .1, .1), (4, 1, 1), (1, 1, 1)):
            shapes = {"split": q.joined(q.block((200, 200, 200)), q.block((200, 200, 200), at=(800, 0, 0))),
                      "neighbor": q.block((100, 100, 100), at=(0, 100 * scale[1] + 50 + 30, 0))}
            poses = {"split": np.diag([*scale, 1]), "neighbor": np.eye(4)}
            for order in (("split", "neighbor"), ("neighbor", "split")):
                with self.subTest(scale=scale, order=order):
                    result = self.movement_report(shapes, poses, order)
                    self.assertEqual(self.lump_claims(result)[0], [{"part": "split", "pose": 0, "lumps": 2, "of": 2}])
                    self.assertEqual(result["status"], "fail")

    def test_two_neighbours_of_one_scaled_lump_leave_the_far_lump_loose_in_every_order(self):
        # Two lumps, 4x in x; two boxes overlap opposite sides of the first lump, and the second lies 3.2 away.
        shapes = {"split": q.joined(q.block((200, 200, 200)), q.block((200, 200, 200), at=(800, 0, 0))),
                  "north": q.block((100, 100, 100), at=(0, 145, 0)), "south": q.block((100, 100, 100), at=(0, -145, 0))}
        poses = {"split": np.diag([4, 1, 1, 1]), "north": np.eye(4), "south": np.eye(4)}
        for order in itertools.permutations(shapes):
            with self.subTest(order=order):
                result = self.movement_report(shapes, poses, order)
                self.assertEqual(self.lump_claims(result), ([{"part": "split", "pose": 0, "lumps": 1, "of": 2}], False))
        for name in ("north", "south"):
            for order in itertools.permutations(("split", name)):
                with self.subTest(single=name, order=order):
                    result = self.movement_report(shapes, poses, order)
                    self.assertEqual(self.lump_claims(result), ([{"part": "split", "pose": 0, "lumps": 1, "of": 2}], False))

    def test_lumps_count_contact_at_the_first_pose_only(self):
        shapes = {"split": q.joined(q.block((200, 200, 200)), q.block((200, 200, 200), at=(800, 0, 0))),
                  "slider": q.block((100, 100, 100), at=(0, 300, 0))}
        whole = Model(self.model("slides", shapes)).parts
        home = {"split": np.eye(4), "slider": np.eye(4)}
        touching = {"split": np.eye(4), "slider": assemble.move(0, -.2, 0)}
        limits = {**match.LIMITS["percent"], "loose": 1, "clash": .1}
        with patch.object(moves, "GRID", 16):
            result = moves.check(whole, [home, touching], 1., limits)
        # Touching the first lump from the second pose on does not attach it at the first pose.
        self.assertEqual(self.lump_claims(result)[0], [{"part": "split", "pose": 0, "lumps": 2, "of": 2}])

    def test_unchecked_pair_withholds_lump_claims_and_keeps_the_budget_report(self):
        shapes = {"split": q.joined(q.block((200, 200, 200)), q.block((200, 200, 200), at=(800, 0, 0))),
                  "north": q.block((100, 100, 100), at=(0, 145, 0))}
        poses = {"split": np.diag([4, 1, 1, 1]), "north": np.eye(4)}
        with patch.object(moves, "_physical_ram_mib", return_value=0, create=True):
            result = self.movement_report(shapes, poses, ("split", "north"))
        self.assertEqual(self.lump_claims(result)[0], [])
        self.assertEqual(result["unchecked_pairs"][0]["parts"], ["split", "north"])
        self.assertEqual(result["status"], "not checked")

    def test_ordinary_pairs_without_lumps_cost_one_collision_probe_each(self):
        shapes = {str(i): q.block((300, 300, 20), at=(0, 0, 19 * i)) for i in range(8)}
        poses = {name: np.eye(4) for name in shapes}
        with patch.object(moves, "collision_probes", wraps=moves.collision_probes) as probes:
            result = self.movement_report(shapes, poses, tuple(shapes), height=.2)
        self.assertEqual((result["status"], result["loose"]), ("pass", []))
        self.assertEqual(probes.call_count, 7)

    @staticmethod
    def boxed(specs):
        """Closed boxes in metres: {name: (scale, box size, centres)} gives parts in their own frame and the poses that scale them."""
        from trimesh.creation import box
        from trimesh.util import concatenate
        parts, poses = {}, {}
        for name, (scale, size, centres) in specs.items():
            pose = np.diag([*scale, 1.])
            meshes = [box(size) for _ in centres]
            for mesh, centre in zip(meshes, centres):
                mesh.apply_translation(centre)
            whole = concatenate(meshes)
            whole.apply_transform(np.linalg.inv(pose))
            parts[name], poses[name] = (whole.vertices, whole.faces), pose
        return parts, poses

    def boxed_check(self, parts, poses, order, limits=None):
        return moves.check({n: parts[n] for n in order}, [{n: pose[n] for n in order} for pose in poses], 1.,
                           limits or match.LIMITS["percent"])

    def test_scaled_lumps_near_in_the_world_but_far_from_the_nearest_local_sample_stay_attached(self):
        # Two lumps per part, scaled unequally. One box pair is 8 mm apart in the world at the 10 mm reach, but the sample that
        # is nearest in the frame of the part lies 35 mm away in the world, so only a world-nearest search sees the contact.
        size = (.008, 1., .0015)
        a = [(0., 0., 0.), (.035, 0., .0095)]
        b = [(0., 0., .0095), (.035, 0., 0.)]
        parts, pose = self.boxed({"a": ((2., 20., .1), size, a), "b": ((2., 17., .125), size, b)})
        for order in (("a", "b"), ("b", "a")):
            with self.subTest(order=order):
                result = self.boxed_check(parts, [pose], order)
                self.assertEqual((result["loose"], result["clashes"], result["open_surfaces"]), ([], [], []))
                self.assertEqual(result["status"], "pass")

    def test_scaled_lumps_parted_in_the_world_are_still_loose_and_a_rigid_pair_is_judged_as_before(self):
        size = (.008, 1., .0015)
        for gap, loose in ((.0085, False), (.012, True)):       # the world gap in metres, at a 10 mm reach
            parts, pose = self.boxed({"a": ((2., 20., .1), size, [(0., 0., 0.), (.035, 0., .0095)]),
                                      "b": ((2., 17., .125), size, [(0., 0., .0015 + gap), (.035, 0., 0.)])})
            for order in (("a", "b"), ("b", "a")):
                with self.subTest(gap=gap, order=order):
                    self.assertEqual(bool(self.boxed_check(parts, [pose], order)["loose"]), loose)
        for gap, loose in ((.007, False), (.015, True)):
            parts, pose = self.boxed({"a": ((1., 1., 1.), (.05, 1., .05), [(0., 0., 0.)]),
                                      "b": ((1., 1., 1.), (.05, 1., .05), [(0., 0., .05 + gap)])})
            with self.subTest(rigid=gap):
                self.assertEqual(bool(self.boxed_check(parts, [pose], ("a", "b"))["loose"]), loose)

    def test_contact_of_a_part_under_a_tiny_pose_scale_is_kept_in_both_orders(self):
        # Two closed 100 mm world cubes, one posed by a uniform tiny scale with inverse-scaled vertices. The 8 mm gap is within
        # the 10 mm reach and must not depend on the part order or on how far below 1e-6 the smallest scale lies.
        from trimesh.creation import box
        for scale, gap, loose in ((1e-6, .008, False), (1e-7, .008, False), (1e-9, .008, False),
                                  (1e-6, .012, True), (1e-7, .012, True), (1e-9, .012, True)):
            world = {n: box((.1, .1, .1)) for n in ("scaled", "rigid")}
            world["rigid"].apply_translation((.1 + gap, 0., 0.))
            pose = {"scaled": np.diag([scale, scale, scale, 1.]), "rigid": np.eye(4)}
            parts = {n: (moves.put(np.linalg.inv(pose[n]), m.vertices), m.faces) for n, m in world.items()}
            for order in itertools.permutations(parts):
                with self.subTest(scale=scale, gap=gap, order=order):
                    result = self.boxed_check(parts, [pose], order)
                    self.assertEqual((result["clashes"], bool(result["loose"])), ([], loose))
                    self.assertEqual(result["status"], "fail" if loose else "pass")

    def test_contact_keeps_the_lower_room_bound_when_the_first_part_is_scaled_up_more_than_the_second(self):
        # Two closed 100 mm world cubes, posed by uniform scales `big` and `small` with inverse-scaled vertices. The first part's
        # local frame measures the reach as `reach` in its own units, so at scale 10 a 50 mm world gap is still contact and a
        # 200 mm gap is not. The scale ratio is below one there, and neither part order may prune the contact.
        from trimesh.creation import box
        for big, small, gap, loose in ((10., 1., .012, False), (10., 1., .05, False), (10., .1, .05, False),
                                       (100., 1., .2, False), (10., 1., .2, True), (10., 1., .8, True),
                                       (1e100, 1e-100, .008, False), (1e-100, 1e100, .008, False)):
            world = {n: box((.1, .1, .1)) for n in ("first", "second")}
            world["second"].apply_translation((.1 + gap, 0., 0.))
            pose = {"first": np.diag([big, big, big, 1.]), "second": np.diag([small, small, small, 1.])}
            parts = {n: (moves.put(np.linalg.inv(pose[n]), m.vertices), m.faces) for n, m in world.items()}
            for order in itertools.permutations(parts):
                with self.subTest(big=big, small=small, gap=gap, order=order):
                    result = self.boxed_check(parts, [pose], order)
                    self.assertEqual((result["clashes"], bool(result["loose"])), ([], loose))

    def test_reaches_finds_the_world_nearest_sample_apart_from_the_local_nearest(self):
        from scipy.spatial import cKDTree
        # Probe at the origin; the local-nearest sample (.3, 0, 0) is .3 away in the world too, and (0, 0, .5) is .005 away under z x.01.
        points = np.array([[.3, 0., 0.], [0., 0., .5]])
        linear = np.diag([1., 1., .01])
        hit, nearest = moves.reaches(points, cKDTree(points), linear, np.zeros((1, 3)), .1)
        self.assertEqual((hit.tolist(), nearest.tolist()), ([True], [1]))
        hit, _ = moves.reaches(points, cKDTree(points), linear, np.array([[0., .2, 0.]]), .1)
        self.assertEqual(hit.tolist(), [False])

    def test_rigid_poses_search_no_second_tree(self):
        from scipy.spatial import cKDTree
        points = np.random.default_rng(1).random((50, 3))
        tree = cKDTree(points)
        turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        with patch.object(moves, "cKDTree", side_effect=AssertionError("built a tree")):
            moves.reaches(points, tree, turn, points[:5] + .001, .1)
            moves.reaches(points, tree, 2 * turn, points[:5] + .001, .1)
        with patch.object(moves, "cKDTree", wraps=cKDTree) as built:
            moves.reaches(points, tree, .5 * turn, points[:5] + 2, .1)
        self.assertEqual(built.call_count, 1)

    def test_a_shared_scale_change_with_an_unchanged_relative_pose_is_checked_again(self):
        # Touching boxes at 8.49 mm (pass) and 12.73 mm (loose) world gap: the relative pose is the same, the metric is not.
        dimensions = (.004, 1., .004)
        parts, near = self.boxed({name: ((.001, .2, .001), dimensions, [centre])
                                  for name, centre in (("a", (0., 0., 0.)), ("b", (.01, 0., .01)))})
        stretch = np.diag([1.5, 1., 1.5, 1.])
        far = {name: stretch @ pose for name, pose in near.items()}
        for order in (("a", "b"), ("b", "a")):
            with self.subTest(order=order):
                self.assertEqual(self.boxed_check(parts, [near], order)["status"], "pass")
                self.assertEqual(self.boxed_check(parts, [far], order)["status"], "fail")
                for sequence in ([near, far], [far, near]):
                    result = self.boxed_check(parts, sequence, order)
                    self.assertEqual(result["status"], "fail")
                    self.assertTrue(result["loose"])

    def test_per_pose_keys_tell_each_parts_metric_apart_and_leave_rigid_poses_one_probe(self):
        # The scaled part at either side of the pair is a different pair of metrics, and a rigid series is one measured pose.
        solid = moves.Solid(*self.boxed({"a": ((1., 1., 1.), (.1, .1, .1), [(0., 0., 0.)])})[0]["a"], .001)
        way = np.eye(4)
        squash = np.diag([.001, 1., 1.])
        metres = np.eye(3)
        with patch.object(moves, "penetration", wraps=moves.penetration) as probed:
            moves.measure_pair(solid, solid, [(0, way), (1, way)], .01, 1., [(squash, metres), (metres, squash)])
            self.assertEqual(probed.call_count, 2)
            probed.reset_mock()
            moves.measure_pair(solid, solid, [(0, way), (1, way)], .01, 1., [(metres, metres), (metres, metres)])
            self.assertEqual(probed.call_count, 1)
            probed.reset_mock()
            moves.measure_pair(solid, solid, [(0, way), (1, way)], .01, 1., [(.001 * metres, metres), (.0015 * metres, metres)])
            self.assertEqual(probed.call_count, 2)

    def test_movement_grid_cache_releases_old_grids_to_fit_a_new_pair(self):
        class Grid:
            pass

        active = WeakSet()
        def build(_points, _faces, _room):
            grid = Grid()
            active.add(grid)
            self.assertLessEqual(len(active), 2)
            return grid

        parts = dict.fromkeys(("first", "second", "third"), (None, None))
        with (patch.object(moves, "_physical_ram_mib", return_value=4),
              patch.object(moves, "grid_memory", return_value=(2**19, 0)),
              patch.object(moves, "Solid", side_effect=build) as solid):
            cache = moves.GridCache(parts, dict.fromkeys(parts), .01)
            cache.pair("first", "second")
            cache.pair("first", "third")
            self.assertNotIn("second", cache.cache)
            self.assertEqual(solid.call_count, 3)
            self.assertEqual(cache.bytes, cache.budget)

    def test_placement_uses_the_width_and_height_of_each_registered_view(self):
        path = self.model("box", {"box": q.block((3, 4, 5))})
        front = np.zeros((20, 40), dtype="uint8")
        front[4:12, 9:25] = 255
        side = np.zeros((60, 30), dtype="uint8")
        side[20:35, 10:16] = 255
        masks = {"front": front, "side": side}
        for name, pixels in masks.items():
            Image.fromarray(pixels).save(self.folder / f"{name} mask.png")
        views = {"height": .02, "views": [
            {"name": "front", "yaw": 0, "pitch": 0, "size": [40, 20], "scale": 1000,
             "centre": [.01, .02]},
            {"name": "side", "yaw": 90, "pitch": 0, "size": [30, 60], "scale": 500,
             "at": [0, .02, .01], "pixel": [13, 28]}]}
        parts = {"box": {"mesh": path.name, "masks": {name: f"{name} mask.png" for name in masks}}}

        def solve(_points, picked, cameras):
            for name, wanted in masks.items():
                np.testing.assert_array_equal(picked[name], wanted > 0)
            ends = [vector for _, vector in cameras["front"].mask_ends(picked["front"])]
            np.testing.assert_allclose(ends, [[-.001, .015], [.018, .026]], atol=1e-12)
            ends = [vector for _, vector in cameras["side"].mask_ends(picked["side"])]
            np.testing.assert_allclose(ends, [[-.016, -.004], [.006, .036]], atol=1e-12)
            return 1., np.zeros(3)

        with (patch.object(place, "fit", side_effect=solve),
              patch.object(place, "render", side_effect=lambda _p, _f, cam: (masks[cam.name] > 0, None))):
            result = place.place(views, parts, self.folder)
        self.assertEqual(result["off_pct"], {"box": {"front": 0., "side": 0.}})

    def test_drive_ratio_is_measured_relative_to_the_moving_frame(self):
        source = self.model("drive", {name: q.block((20, 20, 10), at=(0, 0, i * 10))
                                      for i, name in enumerate(("frame", "input", "output"))})
        parts = Model(source).parts
        rule = {"a": "input", "b": "output", "frame": "frame", "axis": [0, 1, 0], "ratio": 2}
        poses = [{name: assemble.turn([0, 1, 0], [0, 0, 0], i * rate)
                  for name, rate in (("frame", 20), ("input", 25), ("output", 30))}
                 for i in range(4)]
        with patch.object(moves, "GRID", 24):
            found = moves.check(parts, poses, .03, match.LIMITS["percent"], drives=[rule])
        self.assertEqual(found["wrong_movement"], [])
        self.assertEqual(found["unchecked_drives"], [])

    def test_animation_interpolates_rotation_at_constant_angular_speed(self):
        path = self.folder / "rotation.glb"
        box = q.block((3, 4, 5))
        poses = [{"box": assemble.turn([0, 0, 1], [0, 0, 0], angle)} for angle in (0, 170)]
        assemble.write(path, {"box": assemble.part((box["points"], box["faces"]))}, poses=poses)
        matrices = [world[0] for world in Model(path).moments(5)]
        angles = [np.degrees(np.arctan2(m[0, 2], m[0, 0])) for m in matrices]
        np.testing.assert_allclose(angles, np.linspace(0, 170, 5), atol=1e-5)

    def test_cad_mesh_import_refuses_untriangulated_primitives(self):
        source = self.model("box", {"box": q.block((3, 4, 5))})
        self.assertEqual(len(assemble.load(source, "box")[1]), 12)
        asset = Model(source)
        doc = asset.doc
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(asset.data), doc["bufferViews"]
        primitive = doc["meshes"][0]["primitives"][0]
        indices = np.arange(6, dtype="<u4")
        accessor = doc["accessors"][primitive["indices"]]
        accessor.update(bufferView=buffer.append(indices.tobytes(), 34963), count=6)
        primitive["mode"] = 5
        strip = self.folder / "strip.glb"
        buffer.write(strip, doc)
        with self.assertRaisesRegex(ValueError, "triangulate"):
            assemble.load(strip, "box")

    def test_movement_checks_authored_keys_and_both_sides_of_steps(self):
        path = self.folder / "stepped.glb"
        box = q.block((3, 4, 5))
        pose = {"box": np.eye(4)}
        assemble.write(path, {"box": assemble.part((box["points"], box["faces"]))},
                       poses=[pose, pose, pose, pose], seconds=1.)
        model = Model(path)
        doc = model.doc
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), doc["bufferViews"]
        step, spin = doc["animations"][0]["samplers"]
        times = np.array([0., .5001, .5002, 1.], dtype="<f4")
        base = model.read(step["output"])[0]
        travel = np.array([base, base + [.1, 0, 0], base, base], dtype="<f4")
        doc["accessors"][step["input"]]["bufferView"] = buffer.append(times.tobytes())
        doc["accessors"][step["output"]]["bufferView"] = buffer.append(travel.tobytes())
        # A different sampler has a key at a different time.
        angles = np.deg2rad([0., 30., 5., 0.])
        rotation = np.column_stack((np.zeros(4), np.sin(angles / 2), np.zeros(4), np.cos(angles / 2))).astype("<f4")
        spin["input"] = len(doc["accessors"])
        doc["accessors"].append({**doc["accessors"][step["input"]],
                                 "bufferView": buffer.append(np.array([0., .23, .77, 1.], dtype="<f4").tobytes())})
        doc["accessors"][spin["output"]]["bufferView"] = buffer.append(rotation.tobytes())
        step["interpolation"] = "STEP"
        buffer.write(path, doc)

        with patch.object(match, "outlines", return_value={}), patch.object(moves, "GRID", 24):
            found = match.compare(path, {"height": .1}, self.folder, poses=2)
        summary = found["movement"]
        self.assertEqual(summary["poses"], 9)
        self.assertEqual(summary["between_poses"], "not checked")
        samples = list(Model(path).moments(2, include_keys=True))
        np.testing.assert_allclose([world[0][0, 3] - base[0] for world in samples],
                                   [0., 0., 0., .1, .1, 0., 0., 0., 0.], atol=1e-7)
        self.assertAlmostEqual(samples[1][0][0, 2], .5, places=6)

    def test_contact_uses_only_the_active_scene_and_its_descendants(self):
        source = self.model("scenes", {"control": q.block((20, 20, 20)),
                                      "selected": q.block((20, 20, 20), (500, 0, 0))})
        model = Model(source)
        self.assertEqual(set(model.parts), {"control", "selected"})
        doc = model.doc
        doc["nodes"].append({"name": "parent", "children": [1]})
        doc.update(scene=1, scenes=[{"nodes": [0]}, {"nodes": [2]}])
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), doc["bufferViews"]
        selected = self.folder / "selected.glb"
        buffer.write(selected, doc)
        result = touch.touch(selected)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["touches"], {"selected": []})

    def test_match_uses_a_solved_camera_and_the_reference_image_dimensions(self):
        reference = self.model("registered", {"body": q.block((20, 16, 20), (6, 4, 10))})
        wrong = self.model("too_wide", {"body": q.block((33, 16, 20), (6, 4, 10))})
        scene = Scene(reference)
        camera = Sight(24, 12, 17, 2.8, [6, 4, 10], [87, 52], 75, (160, 120))
        xy, depth = camera.project(scene.points)
        face = nearest_faces(xy, scene.faces, depth, camera.size)
        rgba = np.zeros((120, 160, 4), np.uint8)
        rgba[face >= 0] = (140, 140, 140, 255)
        Image.fromarray(rgba).save(self.folder / "reference.png")
        sheet = {"views": [{"name": "solved", "image": "reference.png", **camera.told()}]}
        exact = match.compare(reference, sheet, self.folder)
        self.assertEqual(exact["outline"]["worst_pct"], 0.)
        self.assertGreater(match.outlines(Model(wrong), sheet, self.folder)["worst_pct"], 10.)

    def test_match_refuses_duplicate_names_before_a_reference_can_disappear(self):
        model = self.model("panel", {"panel": q.block((10, 10, 10))})
        correct = np.zeros((16, 16, 4), np.uint8)
        correct[3:13, 3:13, 3] = 255
        wrong = np.roll(correct, 3, axis=1)
        for name, pixels in (("wrong.png", wrong), ("correct.png", correct)):
            Image.fromarray(pixels).save(self.folder / name)
        camera = {"name": "front", **Sight(0, 0, 0, 1, (0, 0, 0), (8, 8)).told()}
        sheet = {"views": [{**camera, "image": name} for name in ("wrong.png", "correct.png")]}
        mask = correct[..., 3] > 0
        with patch.object(match, "render", return_value=(mask, np.where(mask, 0, -1))):
            with self.assertRaisesRegex(ValueError, "duplicate view name.*front"):
                match.outlines(Model(model), sheet, self.folder, details=False)

    def test_outline_reports_a_missing_reference_without_losing_the_other_views(self):
        model = self.model("panel", {"panel": q.block((10, 10, 10))})
        mask = np.zeros((32, 32), bool)
        mask[6:26, 6:26] = True
        pixels = np.zeros((*mask.shape, 4), np.uint8)
        pixels[mask] = (40, 40, 40, 255)
        Image.fromarray(pixels).save(self.folder / "front.png")
        camera = Sight(0, 0, 0, 1, (0, 0, 0), (16, 16)).told()
        sheet = self.folder / "sheet.json"
        sheet.write_text(json.dumps({"views": [
            {**camera, "name": "front", "image": "front.png"},
            {**camera, "yaw": 90, "name": "side", "image": "missing side.png"},
        ]}))
        with patch.object(outline_check, "nearest_faces", return_value=np.where(mask, 0, -1)):
            result = outline_check.check(model, sheet)
        self.assertEqual(result["status"], "not checked")
        self.assertEqual(result["views"][0]["error_pct"], 0)
        self.assertEqual(result["views"][1]["view"], "side")
        self.assertIn("missing side.png", result["views"][1]["why"])

    def test_surface_uses_the_authored_texture_address_modes(self):
        maps = self.folder / "maps"
        maps.mkdir()
        Image.fromarray(np.array([[[255, 0, 0], [0, 255, 0]]], np.uint8)).save(maps / "color.png")
        Image.new("RGB", (2, 1)).save(maps / "orm.png")
        shape = q.mesh([(-10, 0, -10), (10, 0, -10), (10, 0, 10)],
                       [(0, 1, 2)], [((1.25, .5),) * 3])
        source = self.folder / "panel.glb"
        q.write(source, {"panel": shape}, {"*": {"maps": str(maps)}})
        model = Model(source)
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), model.doc["bufferViews"]
        for mode, expected in ((10497, [1., 0., 0.]), (33071, [0., 1., 0.]), (33648, [0., 1., 0.])):
            with self.subTest(mode=mode):
                model.doc["samplers"][0]["wrapS"] = mode
                path = self.folder / f"sampler-{mode}.glb"
                buffer.write(path, model.doc)
                base = Surface(path).samples(np.array([0]), np.full((1, 3), 1 / 3))[0]
                np.testing.assert_allclose(base[0], expected, atol=1e-6)

    def test_surface_filters_base_colour_in_linear_space(self):
        maps = self.folder / "maps"
        maps.mkdir()
        Image.fromarray(np.array([[[0, 0, 0], [255, 255, 255]]], np.uint8)).save(maps / "color.png")
        Image.new("RGB", (2, 1)).save(maps / "orm.png")
        shape = q.mesh([(-10, 0, -10), (10, 0, -10), (10, 0, 10)], [(0, 1, 2)], [((.5, .5),) * 3])
        model = self.folder / "panel.glb"
        q.write(model, {"panel": shape}, {"*": {"maps": str(maps)}})
        base = Surface(model).samples(np.array([0]), np.full((1, 3), 1 / 3))[0]
        np.testing.assert_allclose(base[0], [.735357] * 3, atol=1e-6)

    def test_surface_samples_use_an_authored_tangent_including_reflections(self):
        maps = self.folder / "maps"
        maps.mkdir()
        for name, rgb in (("color", (140, 140, 140)), ("orm", (255, 160, 0)), ("normal", (220, 166, 190))):
            Image.new("RGB", (4, 4), rgb).save(maps / f"{name}.png")
        shape = q.mesh([(-10, 0, -10), (10, 0, -10), (10, 0, 10), (-10, 0, 10)],
                       [(0, 1, 2, 3)], [((0, 0), (1, 0), (1, 1), (0, 1))])
        source = self.folder / "panel.glb"
        q.write(source, {"panel": shape}, {"*": {"maps": str(maps)}})
        face, weights = np.array([0]), np.full((1, 3), 1 / 3)
        _, _, local, implicit, _, valid = Surface(source).samples(face, weights)
        self.assertTrue(valid[0])
        self.assertGreater(abs(implicit[0, 0]), .65)
        model = Model(source)
        doc = model.doc
        attributes = doc["meshes"][0]["primitives"][0]["attributes"]
        count = doc["accessors"][attributes["POSITION"]]["count"]
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), doc["bufferViews"]
        attributes["TANGENT"] = len(doc["accessors"])
        tangent = np.tile([0, 1, 0, 1], (count, 1)).astype("<f4")
        doc["accessors"].append({"bufferView": buffer.append(tangent.tobytes(), target=34962),
                                 "type": "VEC4", "componentType": 5126, "count": count})
        x, y, z = local[0]
        path = self.folder / "authored.glb"
        for reflected in (False, True):
            with self.subTest(reflected=reflected):
                if reflected:
                    doc["nodes"][0]["scale"] = [-1, 1, 1]
                buffer.write(path, doc)
                _, _, _, normal, _, valid = Surface(path).samples(face, weights)
                self.assertTrue(valid[0])
                np.testing.assert_allclose(normal[0], [y if reflected else -y, -z, x], atol=1e-6)

    def test_palette_transparency_is_equivalent_to_rgba_for_outline_checks(self):
        model = self.model("panel", {"panel": q.block((28, 12, 20))})
        sheet = self.sheet(model)
        reference = self.folder / "view0.png"
        with Image.open(reference) as image:
            rgba = image.copy()
        options = {"px": 50, "turns": [(0, 0)]}
        controls = outline_check.check(model, sheet)
        output = self.folder / "preview.png"
        preview = sides.sheet(model, output, sheet, **options)
        before = output.read_bytes()
        self.assertEqual(controls["views"][0]["status"], "pass")
        self.assertEqual(preview["outline_shared"], 1.)
        rgba.quantize(colors=4).save(reference)
        with Image.open(reference) as indexed:
            self.assertEqual(indexed.mode, "P")
            self.assertEqual(indexed.convert("RGBA").getchannel("A").getextrema(), (0, 255))
        with self.subTest(check="outline"):
            self.assertEqual(outline_check.check(model, sheet), controls)
        with self.subTest(check="preview"):
            indexed = self.folder / "indexed.png"
            self.assertEqual(sides.sheet(model, indexed, sheet, **options), {**preview, "file": str(indexed)})
            self.assertEqual(indexed.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "already exists"):
                sides.sheet(model, output, sheet, **options)
            self.assertEqual(output.read_bytes(), before)
        Image.new("RGB", rgba.size, (140, 140, 140)).save(reference)
        self.assertEqual(outline_check.check(model, sheet)["views"][0]["status"], "not checked")
        self.assertNotIn("outline_shared", sides.sheet(model, self.folder / "opaque.png", sheet, **options))

    def test_outline_union_measurement_location_and_sections(self):
        reference = self.model("ref", {"body": q.block((20, 20, 20))})
        build = self.model("wide", {"body": q.block((25, 20, 20))})
        sheet = self.sheet(reference)
        miss = outline_check.check(build, sheet)
        self.assertEqual(miss["status"], "fail")
        self.assertAlmostEqual(miss["worst"]["error_pct"], 20.)
        self.assertEqual(miss["worst"]["where"]["nearest_part"], "body")
        self.assertEqual(miss["worst"]["sections"]["spans"][0]["build_mm"], 25.)
        right = outline_check.check(reference, sheet)
        self.assertEqual(right["status"], "not checked")
        self.assertEqual(right["directions"]["045"], "not checked")
        self.assertEqual(right["directions"]["000"], "pass")
        self.assertEqual(right["views"][0]["sections"], {"status": "not checked", "spans": []})
        covered = self.sheet(reference, [(i, 0) for i in range(0, 360, 45)] + [(45, 40), (225, 40), (0, 90), (0, -90)])
        doc = json.loads(covered.read_text())
        for view in doc["views"]:
            view["section_rows_px"] = [64]
            if view["pitch"]:
                view["section_columns_px"] = [64]
        covered.write_text(json.dumps(doc))
        complete = outline_check.check(reference, covered)
        self.assertEqual(complete["status"], "pass")
        self.assertEqual(complete["directions"]["below"], "pass")
        self.assertEqual(complete["directions"]["raised_045"], "pass")
        doc = json.loads(covered.read_text())
        full_views = doc["views"]
        covered.write_text(json.dumps({**doc, "views": full_views[:-1]}))
        missing_bottom = outline_check.check(reference, covered)
        self.assertEqual(missing_bottom["status"], "not checked")
        self.assertEqual(missing_bottom["directions"]["below"], "not checked")
        doc["views"][1]["reference"] = False
        covered.write_text(json.dumps(doc))
        self.assertEqual(outline_check.check(reference, covered)["directions"]["045"], "not checked")

    def test_outline_reports_incompatible_opposed_pixel_masks(self):
        model = self.model("opposed", {"frame": q.block((20, 8, 20))})
        sheet = self.sheet(model, [(0, 90), (0, -90)])
        good = outline_check.check(model, sheet)["opposed_reference_masks"]
        self.assertEqual(good, [{"views": ["view0", "view1"], "reference_error_pct": 0.,
                                 "minimum_worst_error_pct": 0.}])
        image = self.folder / "view1.png"
        with Image.open(image) as source:
            pixels = np.asarray(source)
            shifted = np.roll(pixels, 2, axis=0)
        Image.fromarray(shifted).save(image)
        report = outline_check.check(model, sheet)
        row = report["opposed_reference_masks"][0]
        self.assertEqual(report["status"], "fail")
        self.assertAlmostEqual(row["reference_error_pct"], 100 * 4/18, places=5)
        self.assertAlmostEqual(row["minimum_worst_error_pct"], 100 * 2/18, places=5)
        doc = json.loads(sheet.read_text())
        doc["views"][1]["pixel"][1] += .5
        sheet.write_text(json.dumps(doc))
        self.assertEqual(outline_check.check(model, sheet)["opposed_reference_masks"], [])

    def test_outline_takes_the_object_from_an_even_ground(self):
        """A picture without transparency is read like the same picture with it; where that fails the way to a mask is named."""
        reference = self.model("wide", {"body": q.block((30, 30, 30))})
        build = self.model("narrow", {"body": q.block((25, 30, 30))})
        sheet = self.sheet(reference, [(0, 0)])
        clear = outline_check.check(build, sheet)["views"][0]["error_pct"]
        image = sheet.parent / json.loads(sheet.read_text())["views"][0]["image"]
        with Image.open(image) as source:
            alpha = np.asarray(source.convert("RGBA"))[..., 3:] / 255
        rng = np.random.default_rng(1)
        for name, ground in (("even", np.full((*alpha.shape[:2], 3), 230.)), ("busy", rng.uniform(0, 255, (*alpha.shape[:2], 3)))):
            Image.fromarray(np.rint(alpha * (90, 60, 40) + (1 - alpha) * ground).astype("u1")).save(image)
            view = outline_check.check(build, sheet)["views"][0]
            if name == "even":
                self.assertAlmostEqual(view["error_pct"], clear, delta=1.5)
            else:
                self.assertEqual(view["status"], "not checked")
                self.assertIn("art route cutout", view["why"])

    def test_outline_proposes_only_exposed_part_sections_without_certifying_them(self):
        parts = {"case": q.block((30, 30, 30)), "insert": q.block((10, 10, 10))}
        model = self.model("case", parts)
        sheet = self.sheet(model)
        result = outline_check.check(model, sheet, parts={"parts": ["case", "insert", "absent"]})
        view = result["views"][0]
        self.assertEqual(view["sections"]["status"], "not checked")
        self.assertEqual({p["part"] for p in view["proposed_sections"]}, {"case"})
        self.assertEqual(result["missing_proposal_parts"], ["absent"])

    def test_explicit_section_measures_a_thin_extension_at_the_requested_row(self):
        reference = np.zeros((24, 80), dtype=bool)
        reference[:, 5:30] = True
        reference[11:13, 30:75] = True
        model = reference.copy()
        model[10, 30:75] = True
        camera = Sight(0, 0, 0, 1, (0, 0, 0), (40, 12))
        expected = {"row_px": 11, "sheet_mm": 70., "build_mm": 70., "status": "pass"}
        result = outline_check.cross_sections(reference, model, camera, 8, [11])
        self.assertEqual(result["spans"], [expected])
        model[11, 30:75] = False
        result = outline_check.cross_sections(reference, model, camera, 8, [11])
        self.assertEqual(result["spans"], [{**expected, "build_mm": 25., "status": "fail"}])

    def test_explicit_section_does_not_hide_an_adjacent_persistent_error(self):
        reference = np.zeros((24, 80), dtype=bool)
        reference[:, 5:50] = True
        model = reference.copy()
        model[4:20, 36:50] = False
        model[2, 36:50] = False
        model[4, 36:50] = True
        camera = Sight(0, 0, 0, 1, (0, 0, 0), (40, 12))
        result = outline_check.cross_sections(reference, model, camera, 8, [4])
        witnesses = {row["row_px"]: row["status"] for row in result["spans"]}
        self.assertEqual(witnesses[4], "pass")
        self.assertIn("fail", witnesses.values())

    def test_disassembly_finds_compiler_in_runtime_library(self):
        lib = self.folder / "packages" / "altvisual" / "lib"
        lib.mkdir(parents=True)
        (lib / "numba.py").write_text(
            "def njit(**kwargs):\n"
            "    def decorate(function):\n"
            "        function.runtime_compiler = True\n"
            "        return function\n"
            "    return decorate\n")
        script = """
from importlib.machinery import PathFinder
import sys
from paths import runtime_path

class UseFixtureCompiler:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numba":
            lib = str(runtime_path("packages/altvisual/lib"))
            return PathFinder.find_spec(fullname, [lib] if lib in sys.path else [])

sys.meta_path.insert(0, UseFixtureCompiler())
from workbench.triangle_tree import nearest
assert getattr(nearest, "runtime_compiler", False)
"""
        result = subprocess.run([sys.executable, "-c", script], cwd=ROOT / "tools/artpipe",
                                env={**os.environ, "ARTPIPE_HOME": str(self.folder)},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


    def test_outline_rejects_transmitted_light_at_a_tight_joint(self):
        tight = self.model("tight", {"floor": q.block((40, 30, 4))})
        gap = self.model("gap", {"left": q.block((19.7, 30, 4), at=(-10.15, 0, 0)),
                                 "right": q.block((19.7, 30, 4), at=(10.15, 0, 0))})
        around = self.sheet(tight, [(0, 90), (0, -90)])
        doc = json.loads(around.read_text())
        doc["views"][0]["tight_joint_px"] = [[64, 64]]
        around.write_text(json.dumps(doc))
        result = outline_check.check(gap, around)
        self.assertEqual(result["status"], "fail")
        self.assertTrue(all(view["error_pct"] < 3 for view in result["views"]))
        for view in result["views"]:
            self.assertGreater(view["through_light"]["extra_light_pixels"], 20)
        self.assertEqual(result["views"][0]["through_light"]["tight_joint_witnesses"][0]["status"], "fail")
        self.assertEqual(outline_check.check(tight, around)["views"][0]["through_light"]["status"], "pass")
        reference_with_gap = self.sheet(gap, [(0, 90)])
        result = outline_check.check(tight, reference_with_gap)
        self.assertGreater(result["views"][0]["through_light"]["blocked_light_pixels"], 20)

    def test_registered_closeups_have_shared_camera_and_can_witness_shape(self):
        ring = self.model("ring", {"body": q.turned([(6, 0), (12, 0), (12, 2), (6, 2)], 64, ring=True)})
        path = self.sheet(ring, [(0, 0), (0, 90)])
        doc = json.loads(path.read_text())
        closeup = doc["views"].pop()
        standard = closeup.pop("image")
        closeup.pop("name")
        low_side = "raking.png"
        with Image.open(self.folder / standard) as image:
            image.save(self.folder / low_side)
        doc["details"] = [{"name": "mouth", "standard": standard, "low_side": low_side, "camera": closeup}]
        path.write_text(json.dumps(doc))
        mark = {"name": "bore", "part": "body", "view": "mouth", "kind": "opening",
                "feature_px": [[64, 64]], "rim_px": [[64, 46], [81, 64], [64, 81]]}
        self.assertEqual(detail_check.check(ring, path, {"features": [mark]})["status"], "pass")
        mark["view"] = "mouth (low side)"
        self.assertEqual(detail_check.check(ring, path, {"features": [mark]})["status"], "pass")
        out = self.folder / "paired.png"
        self.assertEqual(registered_sheet(ring, out, path, 40)["rows"], 3)
        with Image.open(out) as image:
            self.assertEqual(image.size, (240, 260))

    def test_detail_can_use_fastener_carrier_for_rim(self):
        base = q.block((30, 30, 4), at=(0, 0, 2))
        head = q.turned([(0, 4), (3, 4), (3, 6), (0, 8)], 32)
        model = self.model("fastener", {"plate": base, "head": head})
        sheet = self.sheet(model, [(0, 90)])
        mark = {"name": "head", "part": "head", "rim_part": "plate", "view": "view0", "kind": "raised",
                "feature_px": [[64, 64]], "rim_px": [[64, 52], [76, 64], [64, 76]], "depth_mm": 2}
        self.assertEqual(detail_check.check(model, sheet, {"features": [mark]})["status"], "pass")

    def test_registered_can_pair_each_clay_panel_with_its_greyscale_photo(self):
        model = self.model("block", {"body": q.block((24, 12, 16))})
        path = self.sheet(model, [(0, 0)])
        entry = json.loads(path.read_text())["views"][0]
        source = self.folder / entry["image"]
        with Image.open(source) as image:
            size = image.size
        Image.new("RGBA", size, (208, 86, 31, 255)).save(source)
        out = self.folder / "paired.png"
        registered_sheet(model, out, path, 40, grey_reference=True)
        with Image.open(out) as image:
            self.assertEqual(image.size, (160, 60))
            self.assertEqual(image.getpixel((20, 40)), (208, 86, 31))
            self.assertEqual(image.getpixel((100, 40)), (116, 116, 116))


    def test_registered_preview_points_each_light_in_the_recorded_direction(self):
        block = self.model("block", {"body": q.block((20, 30, 25))})
        path = self.sheet(block, [(45, 30)])
        doc = json.loads(path.read_text())
        view = doc["views"][0]
        doc["details"] = [{"name": "corner", "standard": view["image"], "low_side": view["image"],
                           "camera": view}]
        doc["lighting"] = {"image_mapping": {"views": "standard", "details.standard": "standard",
                                            "details.low_side": "low_side_override"},
                           "sun": {"direction_camera": [0, 0, 1]},
                           "low_side_override": {"sun_direction_camera": [1, 0, 0]}}
        path.write_text(json.dumps(doc))
        with patch("workbench.sides.light_surface", side_effect=lambda color, *_: color) as shade:
            result = registered_sheet(block, self.folder / "preview.png", path, 40)
        self.assertEqual(result["rows_with_recorded_sun"], 3)
        camera = Sight.read(view, (128, 128))
        directions = [call.args[-2] for call in shade.call_args_list]
        np.testing.assert_allclose(directions, [camera.back] * 4 + [camera.right] * 2)

    def test_apart_checks_a_closed_film_thinner_than_a_voxel(self):
        backing = q.block((100, 50, 12), at=(0, 0, 6))
        sitting = q.block((90, 45, .08), at=(0, 0, 12.09))
        sunk = q.block((90, 45, .08), at=(0, 0, 10.3))
        plan = {"remove": [{"part": "film", "move_mm": [0, 0, 16]}], "leave": ["backing"]}
        good = self.model("good", {"backing": backing, "film": sitting})
        bad = self.model("bad", {"backing": backing, "film": sunk})
        self.assertEqual(apart_check.check(good, plan)["status"], "pass")
        self.assertEqual(apart_check.check(bad, plan)["status"], "fail")

    def test_triangle_queries_discover_the_workbench_runtime_accelerator(self):
        library = self.folder / "packages/altvisual/lib"
        library.mkdir(parents=True)
        (library / "numba.py").write_text("def njit(**kwargs):\n    return lambda function: function\n")
        script = (
            "import os, sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from workbench import triangle_tree\n"
            "import numba\n"
            "home = Path(os.environ['ARTPIPE_HOME'])\n"
            "assert str(home / 'packages/altvisual/lib') in sys.path\n"
            "assert triangle_tree.njit is numba.njit\n"
            "assert Path(os.environ['NUMBA_CACHE_DIR']) == home / 'data/artpipe/cache/numba'\n"
        )
        env = dict(os.environ, ARTPIPE_HOME=str(self.folder))
        env.pop("NUMBA_CACHE_DIR", None)
        result = subprocess.run([sys.executable, "-E", "-c", script, str(ROOT / "tools/artpipe")],
                                env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_apart_resolves_subvoxel_overlap_between_two_films(self):
        backing = q.block((224, 40, .8))
        film = q.block((190, 50, .8), at=(0, 0, .4))
        plan = {"remove": [{"part": "film", "move_mm": [0, 0, 4]}], "leave": ["backing"]}
        model = self.model("two_films", {"backing": backing, "film": film})
        result = apart_check.check(model, plan)
        self.assertEqual(result["status"], "fail")
        self.assertGreater(result["issues"][0]["depth_mm"], .3)
        self.assertEqual(result["triangle_checks"][0]["status"], "fail")

    def test_coincident_films_share_interior_volume(self):
        film = q.block((90, 48, .8))
        model = self.model("coincident_films", {"left": film, "right": film})
        plan = {"remove": [{"part": "left", "move_mm": [.04, 0, 0]}], "leave": ["right"]}
        result = apart_check.check(model, plan)
        self.assertEqual(result["status"], "fail")
        self.assertGreater(result["issues"][0]["depth_mm"], .3)

    def test_open_carrier_reports_why_clearance_is_unchecked(self):
        shell = q.block((8, 7, 6))
        shell["faces"].pop()
        shell["uv"].pop()
        model = self.model("open_carrier", {"shell": shell, "insert": q.block((3, 3, 3))})
        plan = {"remove": [{"part": "insert", "move_mm": [0, 0, 10]}], "leave": ["shell"]}
        result = apart_check.check(model, plan)
        self.assertEqual(result["status"], "not checked")
        self.assertIn("shell is open or non-manifold", result["not_checked"][0]["why"])

    def test_an_open_part_is_told_by_its_edges(self):
        lid = q.block((20, 20, 4), at=(0, 0, 11))
        lid["faces"], lid["uv"] = lid["faces"][1:], lid["uv"][1:]
        model = self.model("open_lid", {"box": q.block((20, 20, 18)), "lid": lid})
        why = apart_check.check(model, {"remove": [{"part": "lid", "move_mm": [0, 0, -30]}], "leave": ["box"]})["not_checked"][0]["why"]
        self.assertIn("4 edges with one face only", why)
        self.assertIn("in 1 places", why)
        self.assertRegex(why, r"\[-?\d+\.\d, -?\d+\.\d, (9|13)\.0\]")

    def test_closed_preserves_a_script_named_like_the_runner_log(self):
        job = self.folder / "job"
        job.mkdir()
        source = job / closed.LOG
        source.write_text("print('original source')", encoding="utf-8")
        with (patch.object(closed.shutil, "which", return_value="bwrap"),
              patch.object(closed, "command", return_value=[]),
              patch.object(closed.os, "sched_getaffinity", return_value={0}, create=True),
              patch.object(closed.subprocess, "Popen") as process):
            with self.assertRaisesRegex(ValueError, "runner log"):
                closed.run("cad", source, job, threads=1)
        process.assert_not_called()
        self.assertEqual(source.read_text(encoding="utf-8"), "print('original source')")

    def test_delivery_loads_one_candidate_at_a_time_for_camera_bounds(self):
        live, counts = WeakSet(), []
        class Candidate:
            def __init__(self, path, scene_only):
                offset = int(path.stem)
                self.parts = {"part": (np.array([[offset, 0., 0.], [offset + 1., 1., 1.]]), None)}
                live.add(self)
                counts.append(len(live))

        paths = [self.folder / f"{i}.glb" for i in range(4)]
        args = SimpleNamespace(appearance=paths[-1], settings=None, render_samples=1, threads=1)
        with (patch.object(delivery, "Model", Candidate), patch.object(delivery, "input_glb"),
              patch.object(delivery.review, "plan", return_value=([], [])) as plan,
              patch.object(delivery, "blender"), patch.object(delivery, "report_pictures")):
            delivery.assess(paths[0], paths[1:-1], self.folder, args, {})
        self.assertEqual(counts, [1, 2, 2, 2])
        np.testing.assert_array_equal(plan.call_args.kwargs["bounds"], [[0, 0, 0], [4, 1, 1]])

    def test_delivery_checks_a_screw_pivot_after_the_earlier_move(self):
        def clear(_path, _plan, threads):
            return {"status": "pass", "tolerance_mm": .3, "issues": [], "not_checked": []}

        path = self.model("stud", {"stud": q.block((2, 2, 3))})
        model = Model(path)
        screw = {"axis": [0, 0, 1], "at_mm": [0, 0, 0], "turns": 2, "pitch_mm": 3}
        plan = {"remove": [{"parts": ["stud"], "moves": [{"move_mm": [12, 0, 0]}, {"screw": screw}]}]}
        fail = delivery_motion(clear, path, model, plan, 1)
        self.assertEqual(fail["status"], "fail")
        self.assertEqual(fail["issues"][0]["move"], 2)
        self.assertAlmostEqual(fail["issues"][0]["axis_offset_mm"], 12)
        screw["at_mm"] = [12, 0, 0]
        self.assertEqual(delivery_motion(clear, path, model, plan, 1)["screw_axis_alignment"]["status"], "pass")

    def test_a_removal_in_two_moves(self):
        """A slab under a roof: straight up it strikes, to the side and then up it is free, too short a first move still strikes."""
        model = self.model("drawer", {"slab": q.block((20, 20, 4)), "roof": q.block((20, 24, 2), at=(0, 0, 6))})
        done = lambda row: apart_check.check(model, {"remove": [{"part": "slab", **row}], "leave": ["roof"]})
        self.assertEqual(done({"move_mm": [0, 0, 40]})["status"], "fail")
        self.assertEqual(done({"moves": [{"move_mm": [25, 0, 0]}, {"move_mm": [0, 0, 40]}]})["status"], "pass")
        short = done({"moves": [{"move_mm": [12, 0, 0]}, {"move_mm": [0, 0, 40]}]})
        self.assertEqual((short["status"], short["issues"][0]["move"]), ("fail", 2))
        self.assertGreater(short["issues"][0]["at_mm"][0], 1.5)
        with self.assertRaisesRegex(ValueError, "stands alone"):
            done({"move_mm": [0, 0, 1], "moves": []})
        cavity = {"cavities": [{"part": "slab", "name": "inside", "at_mm": [0, 0, 0], "radius_mm": 1}]}       # read where the slab was, not where it went
        self.assertIn("solid", apart_check.check(model, {"remove": [{"part": "slab", "moves": [{"move_mm": [25, 0, 0]}, {"move_mm": [0, 0, 40]}]}], "leave": ["roof"], **cavity})["issues"][0]["what"])

    def test_one_missing_triangle_is_open_even_with_clear_disassembly_bounds(self):
        block = q.block((100, 100, 100))
        open_block = q.taken(block["points"], q.triangles(block)[:-1])
        neighbor = q.block((10, 10, 10), (56, 0, 0))
        plan = {"remove": [{"part": "block", "move_mm": [-50, 0, 0]}], "leave": ["neighbor"]}
        for shape, status, open_names in ((block, "pass", []), (open_block, "not checked", ["block"])):
            path = self.model("block", {"block": shape, "neighbor": neighbor})
            with self.subTest(check="disassembly", status=status):
                result = apart_check.check(path, plan)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["triangle_checks"], [])
            with self.subTest(check="movement", status=status):
                result = moves.check(Model(path).parts, [], .1, match.LIMITS["percent"])
                self.assertEqual(result["open_surfaces"], open_names)

    def test_clear_motion_inside_closed_cavity_does_not_prove_removal(self):
        outer = q.block((20, 18, 16))
        inner = q.block((13, 11, 10))
        count = len(outer["points"])
        faces = outer["faces"] + [tuple(i + count for i in reversed(face)) for face in inner["faces"]]
        uv = outer["uv"] + [list(reversed(row)) for row in inner["uv"]]
        cage = q.mesh(np.vstack((outer["points"], inner["points"])), faces, uv)
        model = self.model("captive", {"cage": cage, "key": q.block((3.6, 4.1, 2.3), at=(1, .2, .4))})
        short = {"remove": [{"part": "key", "move_mm": [1, 0, 0]}], "leave": ["cage"]}
        result = apart_check.check(model, short)
        self.assertEqual(result["status"], "not checked")
        self.assertIn("path ends inside", result["not_checked"][0]["why"])
        short["remove"][0]["move_mm"] = [22, 0, 0]
        self.assertEqual(apart_check.check(model, short)["status"], "fail")

    def test_subtolerance_contact_does_not_prove_removal(self):
        model = self.model("film", {"body": q.block((12, 12, 10)),
                                     "film": q.block((6, 6, .1), at=(0, 0, 5.11))})
        plan = {"leave": ["body"], "remove": [{"part": "film", "move_mm": [0, 0, -.09]}]}
        result = apart_check.check(model, plan)
        self.assertEqual(result["status"], "not checked")
        self.assertIn("path ends inside", result["not_checked"][0]["why"])
        plan["remove"][0]["move_mm"] = [0, 0, .09]
        self.assertEqual(apart_check.check(model, plan)["status"], "pass")

    def test_touching_boards_slide_without_penetration(self):
        boards = {"moving": q.block((16, 9, 1.4), at=(0, 0, .7)),
                  "fixed": q.block((18, 11, 1.8), at=(0, 0, -.9))}
        placed = {name: q.placed(mesh, axis=(1., .2, 2.)) for name, mesh in boards.items()}
        model = self.model("touching_boards", placed)
        travel = 25*q.frame((1., .2, 2.))[:,0]
        plan = {"remove": [{"part": "moving", "move_mm": travel.tolist()}], "leave": ["fixed"]}
        # Exercise the narrow phase as well as the public slab shortcut.
        with patch.object(apart_check, "translation_span", return_value=(0., 1.)):
            result = apart_check.check(model, plan)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["triangle_checks"][0]["status"], "pass")

    def test_stave_is_wedged_until_the_hoop_comes_off(self):
        model = self.model("hooped_stave", {
            "stave": q.block((3, 3, 15), at=(18.4, 0, 7.5)),
            "hoop": q.turned([(20,4), (22,4), (22,8), (20,8)], 72, ring=True),
        })
        pull = {"part": "stave", "move_mm": [7, 0, 0]}
        trapped = apart_check.check(model, {"remove": [pull], "leave": ["hoop"]})
        self.assertEqual(trapped["status"], "fail")
        self.assertEqual(trapped["issues"][0]["parts"], ["stave", "hoop"])
        off = {"part": "hoop", "move_mm": [0, 0, -10]}
        free = apart_check.check(model, {"remove": [off, pull]})
        self.assertEqual(free["status"], "pass")
        self.assertEqual(free["not_checked"], [])

    def test_threaded_cap_turns_free_but_cannot_be_pulled(self):
        pitch = 2.4
        levels = np.linspace(0, 7.2, 31)
        male = q.turned([(0, 0), *[(6.2,z) for z in levels], (0,7.2)], 48)
        cap = q.turned([(0,9.4), (9.,9.4), (9.,0), *[(6.6,z) for z in levels],
                        (6.6,8.4), (0,8.4)], 48)
        for part, radius in ((male,6.2), (cap,6.6)):
            points = part["points"]
            selected = np.isclose(np.linalg.norm(points[:,:2],axis=1),radius)
            x,y,z = points[selected].T
            angle = np.arctan2(y,x)
            phase = (z/pitch-angle/(2*np.pi))%1.
            thread = 1.25*np.maximum(0.,1.-3.8*abs(phase-.5))
            points[selected,:2] *= (1.+thread/radius)[:,None]
        tilt = q.unit([1., .2, 2.])
        centre = [5., 2., 3.]
        model = self.model("threaded_cap", {"cap": q.placed(cap, at=centre, axis=tilt),
                                            "neck": q.placed(male, at=centre, axis=tilt)})
        axis = {"axis": tilt.tolist(), "at_mm": centre, "turns": 4, "pitch_mm": pitch}
        turning = apart_check.check(model, {"remove": [{"part": "cap", "screw": axis}], "leave": ["neck"]})
        self.assertEqual(turning["status"], "pass")
        self.assertGreater(turning["triangle_checks"][0]["samples"], 2)
        pulled = apart_check.check(model, {"remove": [{"part": "cap", "move_mm": (9.6*tilt).tolist()}], "leave": ["neck"]})
        self.assertEqual(pulled["status"], "fail")

    def test_collision_between_clear_endpoints(self):
        model = self.model("crossing", {
            "fixed": q.block((.9, 4, 4), at=(12.3, 0, 0)),
            "moving": q.block((.8, 2, 2)),
        })
        plan = {"remove": [{"part": "moving", "move_mm": [70, 0, 0]}], "leave": ["fixed"]}
        with patch.object(apart_check, "translation_span", return_value=(0., 1.)):
            result = apart_check.check(model, plan)
            parallel = apart_check.check(model, plan, threads=2)
        self.assertEqual(result, parallel)
        self.assertEqual(result["status"], "fail")
        self.assertTrue(10. < result["issues"][0]["along_pct"] < 25.)
        self.assertGreater(result["triangle_checks"][0]["samples"], 5)

    def test_apart_progress_keeps_the_json_verdict_on_stdout(self):
        model = self.model("overlap", {
            "pin": q.block((4, 4, 4)),
            "stop": q.block((4, 4, 4), at=(1, 0, 0)),
        })
        plan = {"remove": [{"part": "pin", "move_mm": [10, 0, 0]}], "leave": ["stop"]}
        plan_path = self.folder / "apart.json"
        plan_path.write_text(json.dumps(plan))
        stdout, stderr = StringIO(), StringIO()
        argv = ["apart_check.py", str(model), str(plan_path), "--progress"]
        with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(apart_check.main(), 1)
        self.assertEqual(json.loads(stdout.getvalue()), apart_check.check(model, plan))
        self.assertEqual(stderr.getvalue().splitlines(), [
            "Removal 1: pin",
            "  Checking pin against stop",
        ])

    def test_zero_pitch_hinge_proves_and_exports_the_turned_pose(self):
        model = self.model("hinge", {"lid": q.block((4, 8, 1), (0, -5, 4)),
                                     "box": q.block((4, 10, 3), (0, -5, 1.5))})
        plan = {"remove": [{"part": "lid", "screw": {"axis": [1, 0, 0], "at_mm": [0, 0, 4],
                                                          "turns": -.25, "pitch_mm": 0}}], "leave": ["box"]}
        pose = Path(model).with_name("open.glb")
        result = apart_check.check(model, plan, pose=pose)
        self.assertEqual(result["status"], "pass", result)
        from workbench.part_edit_scene import EditScene

        original, turned = EditScene(model), EditScene(pose)
        np.testing.assert_array_equal(turned.geometry(turned.find("box"))[0].points,
                                      original.geometry(original.find("box"))[0].points)
        self.assertGreater(turned.geometry(turned.find("lid"))[0].points[..., 2].mean(), 8)

    def test_screw_turn_changes_the_clearance_path(self):
        pin = q.block((1.1, 1.1, 1.1), at=(4, 0, 0))
        front = self.model("front_stop", {"pin": pin, "stop": q.block((2, 2, 2), at=(4, 0, 3))})
        back = self.model("back_stop", {"pin": pin, "stop": q.block((2, 2, 2), at=(-4, 0, 3))})
        screw = {"axis": [0, 0, 1], "at_mm": [0, 0, 0], "pitch_mm": 6, "turns": 1}
        plan = {"remove": [{"part": "pin", "screw": screw}], "leave": ["stop"]}
        self.assertEqual(apart_check.check(front, plan)["status"], "pass")
        self.assertEqual(apart_check.check(back, plan)["status"], "fail")
        pull = plan | {"remove": [{"part": "pin", "move_mm": [0, 0, 6]}]}
        self.assertEqual(apart_check.check(front, pull)["status"], "fail")

    def test_named_stl_screw_uses_mm_and_preserves_clearance_path(self):
        import trimesh

        files = {}
        for name, position in (("pin", (4, 0, 0)), ("stop", (-4, 0, 3))):
            mesh = trimesh.creation.box(extents=(1.1, 1.1, 1.1) if name == "pin" else (2, 2, 2))
            mesh.apply_translation(position)
            files[name] = name + ".stl"
            mesh.export(self.folder / files[name])
        manifest = self.folder / "stl.json"
        manifest.write_text(json.dumps({"units": "mm", "stl": files}))
        plan = {"remove": [{"part": "pin", "screw": {"axis": [0, 0, 1], "at_mm": [0, 0, 0],
                                                     "pitch_mm": 6, "turns": 1}}], "leave": ["stop"]}
        result = apart_check.check(manifest, plan)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["issues"][0]["what"], "collision")
        manifest.write_text(json.dumps({"units": "inch", "stl": files}))
        with self.assertRaisesRegex(ValueError, "millimetres"):
            apart_check.check(manifest, plan)

    def test_apart_bounds_close_long_cad_faces_and_screw_in_wide_plate(self):
        # Long flat CAD faces sitting 1.8 mm clear must certify as pass rather than exhausting budget.
        wall = q.block((300, 20, 80), at=(0, 0, 40))
        lid_clear = q.block((300, 120, 12), at=(0, 0, 87.8))
        lid_hit = q.block((300, 120, 12), at=(0, 0, 85.4))
        plan_lift = {"remove": [{"part": "lid", "move_mm": [0, 0, 20]}], "leave": ["wall"]}
        clear_model = self.model("cad_clear", {"wall": wall, "lid": lid_clear})
        hit_model = self.model("cad_hit", {"wall": wall, "lid": lid_hit})
        self.assertEqual(apart_check.check(clear_model, plan_lift)["status"], "pass")
        self.assertEqual(apart_check.check(hit_model, plan_lift)["status"], "fail")
        # A screw plug turning out of a bore in a wide plate (coarse voxel cell) must also certify cleanly.
        plate = q.turned([(13.5, -4), (150, -4), (150, 4), (13.5, 4)], 32, ring=True)
        stem = q.turned([(0, -4), (11.5, -4), (11.5, 4.7), (15.5, 4.7), (15.5, 8.7), (0, 8.7)], 24)
        sunk = q.turned([(0, -4), (11.5, -4), (11.5, 3.4), (15.5, 3.4), (15.5, 7.4), (0, 7.4)], 24)
        screw = {"axis": [0, 0, 1], "at_mm": [0, 0, 0], "pitch_mm": 20, "turns": 1}
        plan_screw = {"remove": [{"part": "plug", "screw": screw}], "leave": ["plate"]}
        clear_screw = self.model("screw_clear", {"plate": plate, "plug": stem})
        hit_screw = self.model("screw_hit", {"plate": plate, "plug": sunk})
        self.assertEqual(apart_check.check(clear_screw, plan_screw)["status"], "pass")
        self.assertEqual(apart_check.check(hit_screw, plan_screw)["status"], "fail")

    def test_swept_boxes_clear_disjoint_travel_before_solid_queries(self):
        model = self.model("swept", {"mover": q.block((2, 2, 2)),
                                    "obstacle": q.block((2, 2, 2), at=(0, 8, 0))})
        plan = {"remove": [{"part": "mover", "move_mm": [8, 8, 0]}], "leave": ["obstacle"]}
        with patch.object(apart_check, "TriangleTree", side_effect=AssertionError("boxes already exclude interference")):
            self.assertEqual(apart_check.check(model, plan)["status"], "pass")

    def test_screw_axial_slabs_clear_a_tilted_collar(self):
        axis = q.unit([1, 0, 2])
        model = self.model("cap_with_collar", {
            "cap": q.turned([(0, .08), (12, .08), (12, 8), (0, 8)], 32, axis=axis),
            "collar": q.turned([(7, -2), (12, -2), (12, 0), (7, 0)], 32, axis=axis, ring=True),
        })
        screw = {"axis": axis.tolist(), "at_mm": [0, 0, 0], "pitch_mm": 4, "turns": 2}
        plan = {"remove": [{"part": "cap", "screw": screw}], "leave": ["collar"]}
        with patch.object(apart_check, "TriangleTree", side_effect=AssertionError("axial slab proves clearance")):
            self.assertEqual(apart_check.check(model, plan)["status"], "pass")

    def test_oblique_face_proves_touching_wedges_pull_apart(self):
        moving = q.plate([(-6, 0), (8, 0), (7, 13), (-4, 6)], 0, 2)
        fixed = q.plate([(-6, 0), (-3, -5), (4, -14), (8, 0)], 0, 2)
        angle = np.deg2rad(27)
        turn = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        for part in (moving, fixed):
            part["points"] = part["points"] @ turn.T
        model = self.model("wedges", {"moving": moving, "fixed": fixed})
        shift = turn @ [6, 2, 0]
        plan = {"remove": [{"part": "moving", "move_mm": shift.tolist()}], "leave": ["fixed"]}
        with (patch.object(apart_check, "face_axes", return_value=np.empty((0, 3))),
              patch.object(apart_check, "TriangleTree", side_effect=RuntimeError("box axes cannot separate this joint"))):
            with self.assertRaisesRegex(RuntimeError, "box axes cannot separate"):
                apart_check.check(model, plan)
        with patch.object(apart_check, "TriangleTree", side_effect=AssertionError("joint plane proves clearance")):
            self.assertEqual(apart_check.check(model, plan)["status"], "pass")
        into_joint = plan | {"remove": [{"part": "moving", "move_mm": (-shift).tolist()}]}
        self.assertEqual(apart_check.check(model, into_joint)["status"], "fail")

    def test_removal_cavity_bore_and_permanent_group(self):
        pin = q.block((3, 3, 16))
        good = self.model("bored", {"pin": pin, "body": q.bay(18, 18, 12, 3, 5, at=(0, 0, -6))})
        solid = self.model("solid", {"pin": pin, "body": q.block((18, 18, 12))})
        plan = {"remove": [{"part": "pin", "move_mm": [0, 0, 22]}], "leave": ["body"],
                "bores": [{"name": "shaft", "part": "body", "from_mm": [0, 0, -7],
                           "to_mm": [0, 0, 7], "radius_mm": 2}],
                "cavities": [{"name": "access", "part": "body", "at_mm": [0, 0, 0], "radius_mm": 3}]}
        self.assertEqual(apart_check.check(good, plan)["status"], "pass")
        bad = apart_check.check(solid, plan)
        self.assertEqual({r["what"] for r in bad["issues"]},
                         {"collision", "solid where a hollow is needed", "blocked or missing fastener bore"})
        sideways = plan | {"remove": [{"part": "pin", "move_mm": [22, 0, 0]}]}
        self.assertTrue(any(r["what"] == "collision" for r in apart_check.check(good, sideways)["issues"]))
        permanent = plan | {"permanent": [["pin", "body"]]}
        self.assertTrue(any("permanent joint" in r["what"] for r in apart_check.check(good, permanent)["issues"]))

    def test_cavity_rejects_an_obstruction_between_probes(self):
        shell = q.joined(q.block((30, 30, 30)), q.flipped(q.block((24, 24, 24))))
        obstacle = q.block((1.6, 1.6, 1.6), at=(1.25, 1.25, 1.25))
        plan = {"leave": ["body"], "cavities": [
            {"name": "clearance sphere", "part": "body", "at_mm": [0, 0, 0], "radius_mm": 10}]}
        good = apart_check.check(self.model("clear", {"body": shell}), plan)
        self.assertEqual(good["status"], "pass")
        blocked = apart_check.check(self.model("blocked", {"body": q.joined(shell, obstacle)}), plan)
        self.assertEqual(blocked["status"], "fail")
        failure, = blocked["issues"]
        self.assertEqual(failure["what"], "solid where a hollow is needed")
        self.assertTrue(np.all(abs(np.array(failure["at_mm"]) - 1.25) < .8))

    def test_clear_cavity_does_not_need_distant_wall_distances(self):
        hollow = q.turned([(0,0), (16,0), (16,24), (14,24), (14,2), (0,2)], 48)
        path = self.model("axial_cavity", {"body": hollow})
        plan = {"leave": ["body"],
                "cavities": [{"name": "open volume", "part": "body", "at_mm": [0,0,12], "radius_mm": 5}]}
        with patch.object(apart_check, "nearest_squared", wraps=apart_check.nearest_squared) as distance:
            self.assertEqual(apart_check.check(path, plan)["status"], "pass")
            self.assertEqual(distance.call_count, 1)
        blocked = self.model("blocked_cavity", {"body": q.block((32,32,24), at=(0,0,12))})
        self.assertEqual(apart_check.check(blocked, plan)["status"], "fail")

    def test_bore_rejects_a_web_between_axial_stations(self):
        clear = q.turned([(12,0), (16,0), (16,320), (12,320)], 32, ring=True)
        web = q.turned([(0,104), (12,104), (12,0), (16,0), (16,320),
                        (12,320), (12,106), (0,106)], 32)
        plan = {"leave": ["sleeve"], "bores": [
            {"name": "shaft", "part": "sleeve", "from_mm": [0,0,0],
             "to_mm": [0,0,320], "radius_mm": 10}]}
        self.assertEqual(apart_check.check(self.model("clear", {"sleeve": clear}), plan)["status"], "pass")
        result = apart_check.check(self.model("web", {"sleeve": web}), plan)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["issues"][0]["what"], "blocked or missing fastener bore")

    def test_finish_reports_material_values_mismatch_and_opaque_glass(self):
        body = q.block((50, 40, 40))
        path = self.model("window", {"window": body})
        sheet = self.sheet(path, rgb=(30, 210, 70),
                           part_finish={"window": {"glass": True, "roughness": [.05, .20]}})
        result = finish_check.check(str(path), str(sheet))
        mat = result["materials"][0]
        self.assertEqual(result["status"], "fail")
        self.assertGreater(mat["pixels"], 50)
        self.assertGreater(mat["stored_colour"]["colour_distance"], 25)
        self.assertNotIn("matched_light", mat)
        self.assertIn("does not record its lighting", result["lighting"]["not_checked"][0]["why"])
        self.assertGreater(result["coverage"]["face_count"], 0)
        what = {issue["what"] for issue in mat["issues"]}
        self.assertIn("glass exported as opaque", what)
        self.assertIn("roughness outside declared range", what)
        self.assertNotIn("visible finish differs under the recorded light", what)

    def test_finish_checks_both_parts_when_they_share_one_material(self):
        model = self.model("shared", {"A gloss": q.block((12, 4, 16), (-9, 0, 0)),
                                      "Z matte": q.block((12, 4, 16), (9, 0, 0))})
        rules = {"A gloss": {"roughness": [.03, .13]}, "Z matte": {"roughness": [.5, .7]}}
        sheet = self.sheet(model, part_finish=rules)
        with Image.open(self.folder / "view0.png") as image:
            pixels = np.array(image)
        with patch.object(finish_check, "matched_renders", return_value=({0: pixels}, {})):
            result = finish_check.check(model, sheet, size=128)
            self.assertEqual(result["status"], "fail")
            issues = result["materials"][0]["issues"]
            self.assertEqual([(issue["part"], issue["what"]) for issue in issues],
                             [("A gloss", "roughness outside declared range")])
            rules["A gloss"]["roughness"] = [.55, .65]
            sheet = self.sheet(model, part_finish=rules)
            self.assertEqual(finish_check.check(model, sheet, size=128)["materials"][0]["status"], "pass")

    def test_finish_uses_matched_render_pixels_and_includes_both_detail_lights(self):
        model = self.model("surface", {"body": q.block((30, 12, 25))})
        sheet = self.sheet(model, rgb=(35, 175, 65), part_finish={"body": {"roughness": [.55, .65]}})
        doc = json.loads(sheet.read_text())
        camera = doc["views"][0].copy()
        camera.pop("name")
        camera.pop("image")
        doc["details"] = [{"name": "seam", "standard": "view0.png", "low_side": "view0.png", "camera": camera}]
        sheet.write_text(json.dumps(doc))
        seen = []

        def recorded_images(path, surface, doc, folder, entries, size, threads):
            seen.extend(entry.get("lighting_role", "views") for entry in entries)
            source = np.array(Image.open(folder / "view0.png"))
            return dict(enumerate([source, source, source])), {}

        with patch.object(finish_check, "matched_renders", side_effect=recorded_images):
            result = finish_check.check(model, sheet)
        self.assertEqual(seen, ["views", "details.standard", "details.low_side"])
        self.assertEqual(result["status"], "not checked")
        self.assertEqual(result["materials"][0]["matched_light"]["colour_distance"], 0)
        self.assertGreater(result["materials"][0]["stored_colour"]["colour_distance"], 20)
        missing = result["coverage"]["parts"][0]
        self.assertEqual(missing["part"], "body")
        self.assertLess(missing["face_count"], 12)

    def test_finish_cannot_pass_with_unobserved_faces(self):
        model = self.model("coverage", {"body": q.block((30, 24, 20))})
        directions = [(0, 0), (90, 0), (180, 0), (270, 0), (0, 90), (0, -90)]
        sheet = self.sheet(model, directions, part_finish={"body": {"roughness": [.55, .65]}})
        doc = json.loads(sheet.read_text())

        def reference_as_render(_path, _surface, _doc, folder, entries, _size, _threads):
            images = {}
            for i, entry in enumerate(entries):
                with Image.open(folder / entry["image"]) as picture:
                    images[i] = np.array(picture)
            return images, {}

        with patch.object(finish_check, "matched_renders", side_effect=reference_as_render):
            self.assertEqual(finish_check.check(model, sheet, size=128)["status"], "pass")
            doc["views"] = doc["views"][:1]
            sheet.write_text(json.dumps(doc))
            result = finish_check.check(model, sheet, size=128)
            self.assertGreater(result["coverage"]["face_count"], 0)
            self.assertEqual(result["status"], "not checked")

    def test_finish_does_not_compare_with_an_even_ground(self):
        """The model reaches further than the object in an opaque picture: what lies beside it there is ground, not paint."""
        sheet = self.sheet(self.model("small", {"body": q.block((22, 12, 25))}), rgb=(35, 175, 65), part_finish={"body": {"roughness": [.55, .65], "from": "look.json"}})
        model = self.model("wide", {"body": q.block((34, 12, 25))})
        with Image.open(self.folder / "view0.png") as image:
            paper = Image.new("RGB", image.size, (230, 230, 230))
            paper.paste(image, mask=image.getchannel("A"))
        paper.save(self.folder / "view0.png")
        render = lambda *_: ({0: np.dstack((np.full((128, 128, 3), (35, 175, 65), np.uint8), np.full((128, 128), 255, np.uint8)))}, {})
        with patch.object(finish_check, "matched_renders", side_effect=render):
            result = finish_check.check(model, sheet)
            self.assertEqual(result["status"], "not checked")
            self.assertEqual(result["materials"][0]["status"], "pass")
            self.assertIn("look.json", result["materials"][0]["calibrated_properties"])
            Image.new("RGB", (128, 128), (35, 175, 65)).save(self.folder / "view0.png")       # a close-up filled by the object counts whole
            self.assertGreater(finish_check.check(model, sheet)["materials"][0]["pixels"], 2500)

    def test_matched_renderer_preserves_offset_camera_and_low_side_direction(self):
        cam = Sight(45, 40, 12, 2.1, [10, -15, 8], [43, 72], size=(120, 96))
        points = np.array([[-50, -50, -50], [50, 50, 50]])
        recipe = {"image_mapping": {"details.low_side": "low_side_override"},
                  "low_side_override": {"sun_direction_camera": [1, 0, 0]}}
        sun = sheet_render.sun_for(recipe, "details.low_side")
        data = sheet_render.camera_for(cam, points, "offset", sun)
        right, up, back = np.array(data["basis"])
        eye = np.array(data["eye"]) * 1000
        world = cam.at - eye
        scale = data["size"][0] / (1000 * data["ortho_scale"])
        np.testing.assert_allclose([60 + world @ right * scale, 48 - world @ up * scale], cam.pixel)
        np.testing.assert_allclose(np.array(sun) @ np.array(data["basis"]), cam.right)
        self.assertAlmostEqual(back @ cam.back, 1.)
        with self.assertRaisesRegex(ValueError, "does not record a light"):
            sheet_render.sun_for(recipe, "details.standard")

    def test_matched_camera_does_not_clip_a_near_thin_panel(self):
        points = np.array([[-20, -4, -20], [20, 4, 20]])
        for distance in (None, 35):
            with self.subTest(distance=distance):
                cam = Sight(0, 0, 0, 2., (0, 0, 0), (64, 64), distance, (128, 128))
                data = sheet_render.camera_for(cam, points, "front", [0, 0, 1])
                depths = (np.asarray(data["eye"]) - points / 1000) @ cam.back
                self.assertLess(depths.min(), .1)
                self.assertGreater(data["clip_start"], 0.)
                self.assertLess(data["clip_start"], depths.min())
                self.assertGreater(data["clip_end"], depths.max())

    def test_matched_renderer_resumes_only_unfinished_views_after_time_limit(self):
        model = self.model("body", {"body": q.block((20, 20, 20))})
        sheet = self.sheet(model, [(0, 0), (90, 0)])
        doc = json.loads(sheet.read_text())
        recipe = {
            "image_mapping": {"views": "standard"},
            "sun": {"direction_camera": [0, 0, 1]},
        }
        runs = []

        def interrupted_run(_engine, _script, work, **_settings):
            job = json.loads((work / "render.json").read_text())
            names = [view["name"] for view in job["views"]]
            runs.append(names)
            Image.new("RGBA", (128, 128), (120, 120, 120, 255)).save(work / (names[0] + ".png"))
            if len(runs) == 1:
                return {"ok": False, "stopped": "time: over 300 s", "error": {"what": "timed out"}}
            return {"ok": True}

        with patch.object(sheet_render, "recipe_for", return_value=recipe), \
                patch.object(sheet_render.closed, "run", side_effect=interrupted_run):
            frames, missing = sheet_render.matched_renders(model, finish_check.Surface(model), doc,
                                                           sheet.parent, doc["views"], None, 1)
        self.assertEqual(runs, [["view_0", "view_1"], ["view_1"]])
        self.assertEqual(sorted(frames), [0, 1])
        self.assertEqual(missing, {})

    def test_finish_local_error_cannot_hide_in_material_median(self):
        model = self.model("surface", {"body": q.block((40, 12, 40))})
        sheet = self.sheet(model, part_finish={"body": {"roughness": [.55, .65]}})
        with Image.open(self.folder / "view0.png") as image:
            pixels = np.array(image)
        pixels[45:61, 45:61, :3] = [25, 40, 175]
        with patch.object(finish_check, "matched_renders", return_value=({0: pixels}, {})):
            result = finish_check.check(model, sheet)
        row = result["materials"][0]
        self.assertEqual(row["matched_light"]["colour_distance"], 0)
        self.assertEqual(result["status"], "fail")
        issue = next(issue for issue in row["issues"] if issue["what"] == "local finish differs under the recorded light")
        self.assertGreater(issue["colour_distance"], 14)

    def test_highlight_needs_two_views_of_same_surface(self):
        cam1 = Sight(0, 0, 0, 2, (0, 0, 0), (32, 32))
        cam2 = Sight(45, 0, 0, 2, (0, 0, 0), (32, 32))
        y, x = np.indices((64, 64))
        x, y = x.ravel(), y.ravel()
        index = np.arange(len(x)).reshape(64, 64)
        ref = np.full((len(x), 3), 50., dtype=float)
        bright = ref.copy()
        patch = (abs(x - 32) <= 2) & (abs(y - 32) <= 2)
        bright[patch, 0] = 90.
        def view(cam, outcome, name):
            point, _ = cam.rays(np.column_stack((x, y)) + .5)
            return {"base": bright, "target": outcome, "cam": cam, "index": index, "x": x, "y": y,
                    "points": point, "normal": np.broadcast_to(cam1.back, point.shape),
                    "material": np.zeros(len(x), int), "rm": np.tile([.25, .75], (len(x), 1)),
                    "source_scale": 1, "name": name}
        a, b = view(cam1, bright, "first"), view(cam2, ref, "second")
        self.assertEqual(finish_check.fixed_highlights([a]), {})
        self.assertGreaterEqual(finish_check.fixed_highlights([a, b])[0]["support_pixels"], 5)

    def test_detail_detects_through_opening_and_refuses_flat_substitute(self):
        ring = self.model("ring", {"carrier": q.bay(30, 30, 10, 4, 6)})
        filled = self.model("flat", {"carrier": q.block((30, 30, 10))})
        sheet = self.sheet(ring, [(0, 90)])
        mark = {"name": "opening", "part": "carrier", "view": "view0", "kind": "opening",
                "feature_px": [[64, 64], [62, 62], [64, 66]],
                "rim_px": [[34, 64], [92, 64], [64, 35], [64, 92]]}
        present = detail_check.check(str(ring), str(sheet), {"features": [mark]})
        self.assertEqual(present["features"][0]["representation"], "shape")
        missing = detail_check.check(filled, sheet, {"features": [mark]})
        self.assertEqual(missing["status"], "fail")
        self.assertEqual(missing["features"][0]["shape_mark_count"], 0)
        mark["view"] = "not a reference"
        self.assertEqual(detail_check.check(filled, sheet, {"features": [mark]})["status"], "not checked")

    def test_vent_marks_outside_the_panel_cannot_witness_an_opening(self):
        ring = self.model("vent", {"carrier": q.bay(30, 30, 10, 4, 6)})
        shortened = self.model("shortened", {"carrier": q.block((10, 30, 10), at=(-10, 0, 0))})
        sheet = self.sheet(ring, [(0, 90)])
        marks = {"features": [{"name": "vent", "part": "carrier", "view": "view0", "kind": "vent",
                              "feature_px": [[64, 64], [67, 65]],
                              "rim_px": [[35, 51], [36, 63], [35, 77]]}]}
        control = detail_check.check(ring, sheet, marks)
        self.assertEqual(control["status"], "pass", control)
        result = detail_check.check(shortened, sheet, marks)
        self.assertEqual(result["status"], "not checked")
        self.assertEqual(result["features"][0]["shape_mark_count"], 0)

    def test_painted_letter_on_a_flat_export_is_not_shape(self):
        # Give the entire visible face a single image so its central marks land on the painted stripe.
        face = q.mesh([(-20, -5, -20), (20, -5, -20), (20, -5, 20), (-20, -5, 20)],
                      [(0, 1, 2, 3)], [((0, 0), (1, 0), (1, 1), (0, 1))])
        flat = self.model("flat", {"sign": face})
        paint = np.full((64, 64, 3), 210, dtype=np.uint8)
        paint[:, 29:35] = 35
        stripe = self.folder / "stripe.glb"
        glb_maps.replace(flat, {0: {"base_color": Image.fromarray(paint)}}, stripe)
        sheet = self.sheet(stripe)
        mark = {"name": "painted stroke", "part": "sign", "view": "view0", "kind": "letter",
                "feature_px": [[64, 53], [64, 64], [64, 75]],
                "rim_px": [[54, 56], [73, 56], [54, 72], [73, 72]]}
        row = detail_check.check(stripe, sheet, {"features": [mark]})["features"][0]
        self.assertEqual(row["status"], "fail")
        self.assertEqual(row["representation"], "contrast in colour")

    def test_too_deep_recess_reports_shape_not_paint(self):
        surround = q.bay(30, 30, 10, 4, 6)
        backing = q.block((30, 30, 4))
        path = self.model("deep", {"carrier": q.joined(surround, backing)})
        sheet = self.sheet(path, [(0, 90)])
        mark = {"name": "recess", "part": "carrier", "view": "view0", "kind": "recess",
                "feature_px": [[64, 64]], "rim_px": [[36, 64],[92, 64],[64, 36],[64, 92]],
                "depth_mm": 1.0, "max_depth_mm": 4.0}
        row = detail_check.check(path, sheet, {"features": [mark]})["features"][0]
        self.assertEqual(row["representation"], "shape exceeds marked relief depth")

    def test_detail_maximum_depth_applies_to_every_mark(self):
        cam = Sight(0, 0, 0, 1, (0, 0, 0), (0, 0), size=(16, 16))
        on, rim = [(3, 3), (4, 3), (5, 3)], [(1, 1), (6, 1), (1, 6)]
        marks = np.array(on + rim)
        low = marks.min(axis=0)
        face = np.full((28, 28), -1, dtype=int)
        weight = np.zeros((*face.shape, 3))
        x, y = ((marks - low) * 4 + 2).T
        face[y, x] = np.arange(len(marks))
        weight[y, x, 0] = 1
        points = cam.rays(marks + .625)[0] - np.array([2., 2., 6., 0., 0., 0.])[:, None] * cam.back
        surface = SimpleNamespace(parts=[SimpleNamespace(name="body")], owner=np.zeros(len(marks), int),
                                  position=np.repeat(points[:, None, :], 3, axis=1),
                                  rasterize=lambda *args: (face, weight, None))
        row = {"part": "body", "kind": "recess", "feature_px": on, "rim_px": rim, "depth_mm": 1., "max_depth_mm": 4.}
        with patch.object(detail_check, "picture", return_value=(cam, None)):
            report = detail_check.check_one(surface, self.folder, {}, row)
        self.assertEqual(report["depth_mm"], [2., 2., 6.])
        self.assertEqual(report["status"], "fail")
