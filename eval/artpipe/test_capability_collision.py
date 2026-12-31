import json
import math
import tempfile
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import trimesh as tm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
import main
import registry
from capabilities.collision import geometry, run


class CollisionTests(unittest.TestCase):
    def test_convex_settings_and_library_are_declared_by_the_plan(self):
        from unittest.mock import patch
        from capabilities.collision import plan

        plan.validate({"mode": "convex", "max_hulls": 4, "threshold": .1})
        for option in ({"threshold": .1}, {"max_hulls": 4}):
            with self.subTest(option=option), self.assertRaisesRegex(
                ValueError, "^threshold and max_hulls require convex mode$",
            ):
                plan.validate({"mode": "box", **option})
        with self.assertRaisesRegex(ValueError, "^threshold must be positive$"):
            plan.validate({"mode": "convex", "threshold": 0})
        with patch.object(plan, "runtime_path", side_effect=Path):
            self.assertEqual(plan.needs({"mode": "box"}), {})
            self.assertEqual(plan.needs({"mode": "convex"}),
                             {"commands": ["packages/gapkit/coacd-1.0.14/coacd/lib_coacd.so"]})

    def test_modes(self):
        source = {"kind": "lathe", "id": "source", "profile": [[0, 0.2], [1, 0.2]]}
        step = {"kind": "collision", "id": "fit", "input": "@source"}
        for mode in ("convex", "box", "sphere", "capsule"):
            job = main.plan({"steps": [source, {**step, "mode": mode}]})
            self.assertEqual(bool(registry.needs(job["steps"][1]).get("commands")), mode == "convex")
        for extra in ({"mode": "box", "threshold": 0.1}, {"max_hulls": 0}, {"threshold": 0}):
            with self.assertRaises(ValueError):
                main.plan({"steps": [source, {**step, **extra}]})

    @patch.object(run.glbcheck, "_parse_glb_container")
    def test_inventory_and_limits(self, parse):
        parse.return_value = ({"nodes": [{"name": "part", "mesh": 0}]}, None, {})
        path = Mock()
        path.with_suffix.return_value.read_text.return_value = json.dumps(
            {"hull_count": 1, "hulls": [{"name": "part"}], "volume_coverage": 0.99, "max_deviation": 0.02})
        spec = registry.PLUGINS["collision"]
        acceptance.Gates({}, {}).measure(spec, run, path)
        for options in ({"max_deviation": 0}, {"min_coverage": 1}):
            with self.assertRaises(acceptance.Rejected):
                acceptance.Gates(options, {}).measure(spec, run, path)
        parse.return_value[0]["nodes"][0]["name"] = "other"
        with self.assertRaisesRegex(acceptance.Rejected, "hulls"):
            acceptance.Gates({}, {}).measure(spec, run, path)


class CollisionGeometryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_scene_extraction_applies_world_transform_and_splits_closed_components(self):
        red = tm.creation.box([2, 4, 6]).apply_translation([3, 0, 0])
        blue = tm.creation.box([1, 2, 3]).apply_translation([-2, 0, 0])
        transform = np.diag([2, 3, 4, 1.])
        transform[:3, 3] = [10, -8, 6]
        scene = tm.Scene()
        scene.add_geometry(tm.util.concatenate([red, blue]), node_name="tracked", transform=transform)
        path = self.root / "world.glb"
        scene.export(path)
        init = tm.Trimesh.__init__
        split = tm.Trimesh.split
        with (
            patch.object(geometry.tm, "load_scene", wraps=tm.load_scene) as load,
            patch.object(geometry.tm.Trimesh, "__init__", autospec=True, side_effect=init) as construct,
            patch.object(geometry.tm.Trimesh, "split", autospec=True, side_effect=split) as split_mesh,
        ):
            pieces = list(geometry.parts(path))
        self.assertTrue(any(call.kwargs.get("process") is True and call.kwargs.get("validate") is True
                            for call in construct.call_args_list))
        self.assertEqual(split_mesh.call_args.kwargs, {"only_watertight": False, "repair": False})
        load.assert_called_once_with(path, skip_materials=True, allow_remote=False)
        self.assertEqual([name for name, _ in pieces], ["tracked", "tracked"])
        bodies = sorted((mesh for _, mesh in pieces), key=lambda mesh: mesh.volume)
        np.testing.assert_allclose([body.center_mass for body in bodies], [[6, -8, 6], [16, -8, 6]], atol=1e-12)
        np.testing.assert_allclose([body.extents for body in bodies], [[2, 6, 12], [4, 12, 24]], atol=1e-12)
        np.testing.assert_allclose([body.volume for body in bodies], [144, 1152], atol=1e-12)

    def test_open_mesh_and_external_resources_are_refused_while_embedded_uris_are_allowed(self):
        triangle = tm.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], process=False)
        scene = tm.Scene()
        scene.add_geometry(triangle, node_name="open")
        path = self.root / "surface.glb"
        scene.export(path)
        with self.assertRaisesRegex(ValueError, "^open needs closed, consistently wound solids. meshfix closes holes"):
            list(geometry.parts(path))
        for group in ("buffers", "images"):
            with (
                patch.object(geometry.glbcheck, "_parse_glb_container", return_value=({group: [{"uri": "external.bin"}]}, None, None)),
                patch.object(geometry.tm, "load_scene") as load,
            ):
                with self.assertRaisesRegex(ValueError, "^Provide a self-contained GLB$"):
                    list(geometry.parts(path))
                load.assert_not_called()
        doc = {"buffers": [{"uri": "data:application/octet-stream;base64,AA=="}, {}]}
        with (
            patch.object(geometry.glbcheck, "_parse_glb_container", return_value=(doc, None, None)),
            patch.object(geometry.tm, "load_scene", return_value=SimpleNamespace(
                graph=SimpleNamespace(nodes_geometry=[]), geometry={})),
        ):
            self.assertEqual(list(geometry.parts(path)), [])
        fake = SimpleNamespace(graph={"primitive": (np.eye(4), "cloud")}, geometry={"cloud": SimpleNamespace()})
        class Graph(dict):
            nodes_geometry = ["primitive"]
        fake.graph = Graph(fake.graph)
        with patch.object(geometry.tm, "load_scene", return_value=fake):
            with self.assertRaisesRegex(ValueError, "^primitive needs a triangle mesh$"):
                list(geometry.parts(path))

    def test_open_parts_get_hulls_without_coacd(self):
        half = tm.creation.icosphere(subdivisions=3)
        bowl = tm.Trimesh(*tm.intersections.slice_faces_plane(half.vertices, half.faces, [0, 0, -1], [0, 0, 0])[:2])
        corner = tm.creation.box([2, 2, 2])
        corner.update_faces(corner.face_normals.max(axis=1) < .5)  # three walls that meet
        sheet = tm.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]])
        rng = np.random.default_rng(3)
        with patch.object(geometry, "coacd", side_effect=AssertionError("CoACD needs a closed mesh")):
            for name, part, fewest, most in (("bowl", bowl, 1, 16), ("corner", corner, 3, 16), ("sheet", sheet, 1, 1)):
                with self.subTest(name):
                    shapes = [shape for shape, _ in geometry.fit(part, {"mode": "convex", "seed": 5})]
                    self.assertTrue(fewest <= len(shapes) <= most, len(shapes))
                    self.assertTrue(all(shape.is_volume and shape.is_convex for shape in shapes))
                    self.assertEqual(geometry.metrics(part, shapes, 256, rng)[0], 1)
            capped = list(geometry.fit(corner, {"mode": "convex", "seed": 5, "max_hulls": 2}))
            self.assertEqual(len(capped), 2)
            for mode in ("box", "sphere", "capsule"):
                (shape, _), = geometry.fit(sheet, {"mode": mode, "seed": 5})
                self.assertTrue(shape.is_volume, mode)
        self.assertLess(sum(shape.volume for shape, _ in geometry.fit(corner, {"mode": "convex", "seed": 5})), 2)

    def test_coacd_loader_uses_the_pinned_folder_and_is_cached(self):
        folder = self.root / "coacd"
        folder.mkdir()
        (folder / "__init__.py").write_text("levels = []\ndef set_log_level(level): levels.append(level)\n", encoding="utf-8")
        geometry.coacd.cache_clear()
        self.addCleanup(geometry.coacd.cache_clear)
        with patch.object(geometry, "needs", return_value={"commands": [str(folder / "lib_coacd.so")]}) as needs:
            module = geometry.coacd()
            self.assertIs(geometry.coacd(), module)
        needs.assert_called_once_with({"mode": "convex"})
        self.assertEqual((module.__name__, module.levels), ("coacd", ["error"]))

    def test_convex_mode_passes_limits_and_reduces_engine_parts_to_convex_hulls(self):
        part = tm.creation.box([2, 4, 6])
        engine = SimpleNamespace(Mesh=Mock(return_value="fixture mesh"),
                                 run_coacd=Mock(return_value=[(part.vertices, part.faces)]))
        with patch.object(geometry, "coacd", return_value=engine):
            default, = geometry.fit(part, {"mode": "convex", "seed": (1 << 32) + 89})
            tuned, = geometry.fit(part, {"mode": "convex", "seed": -8, "threshold": .22, "max_hulls": 3})
        self.assertEqual(engine.Mesh.call_count, 2)
        np.testing.assert_array_equal(engine.Mesh.call_args.args[0], part.vertices)
        np.testing.assert_array_equal(engine.Mesh.call_args.args[1], part.faces)
        self.assertEqual([call.kwargs for call in engine.run_coacd.call_args_list],
                         [dict(threshold=.05, max_convex_hull=-1, seed=89),
                          dict(threshold=.22, max_convex_hull=3, seed=(1 << 32)-8)])
        self.assertEqual([call.args for call in engine.run_coacd.call_args_list], [("fixture mesh",)]*2)
        for proxy, metadata in [default, tuned]:
            self.assertEqual(metadata, {})
            self.assertAlmostEqual(proxy.volume, 48.)
            self.assertTrue(proxy.is_convex)
            np.testing.assert_allclose(proxy.bounds, part.bounds)

    def test_proxy_fits_keep_world_center_and_exact_mode_dimensions(self):
        center = [3, -2, 5]
        part = tm.creation.box([2, 4, 10]).apply_translation(center)
        box, = geometry.fit(part, {"mode": "box"})
        self.assertEqual(box[1], dict(center=center, size=[2, 4, 10]))
        self.assertAlmostEqual(box[0].volume, 80.)
        np.testing.assert_allclose(box[0].bounds, part.bounds)
        sphere, = geometry.fit(part, {"mode": "sphere"})
        np.testing.assert_allclose(sphere[1]["center"], center, atol=1e-12)
        self.assertAlmostEqual(sphere[1]["radius"], math.sqrt(30))
        self.assertEqual(len(sphere[0].faces), 1280)
        capsule, = geometry.fit(part, {"mode": "capsule"})
        np.testing.assert_allclose(capsule[1]["center"], center, atol=1e-12)
        np.testing.assert_allclose(abs(np.asarray(capsule[1]["axis"])), [0, 0, 1], atol=1e-12)
        self.assertAlmostEqual(capsule[1]["height_between_centers"], 10 - 2*math.sqrt(5))
        self.assertAlmostEqual(capsule[1]["radius"], math.sqrt(10))
        self.assertEqual(len(capsule[0].faces), 1024)
        np.testing.assert_allclose(capsule[0].bounds.mean(axis=0), center, atol=1e-12)
        self.assertAlmostEqual(capsule[0].extents[2], 10 - 2*math.sqrt(5) + 2*math.sqrt(10))
        octahedron = tm.Trimesh([[5, 0, 0], [-5, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2]]).convex_hull
        oriented, = geometry.fit(octahedron, {"mode": "capsule"})
        self.assertAlmostEqual(oriented[1]["radius"], 2)
        self.assertAlmostEqual(oriented[1]["height_between_centers"], 6)
        np.testing.assert_allclose(oriented[0].extents, [10, 4, 4], atol=1e-12)
        cube = tm.creation.box([2, 2, 2]).apply_translation(center)
        fallback, = geometry.fit(cube, {"mode": "capsule"})
        self.assertEqual(fallback[1]["height_between_centers"], 0)
        self.assertAlmostEqual(fallback[1]["radius"], math.sqrt(3))
        self.assertEqual(len(fallback[0].faces), 1280)

    def test_surface_deviation_queries_every_vertex_and_sample_in_bounded_batches(self):
        vertices = np.array([[i, 0, 0] for i in range(8)], dtype=float)
        extra = np.array([[i, 0, 0] for i in range(8, 513)], dtype=float)
        part = SimpleNamespace(vertices=vertices)
        target = SimpleNamespace(nearest=SimpleNamespace(on_surface=Mock(side_effect=lambda points: (None, points[:, 0], None))))
        rng = np.random.default_rng(91)
        with patch.object(geometry.tm.sample, "sample_surface", return_value=(extra, None)) as surface:
            self.assertEqual(geometry.deviation(part, target, 505, rng), 512.)
        surface.assert_called_once_with(part, 505, seed=rng)
        chunks = [call.args[0] for call in target.nearest.on_surface.call_args_list]
        self.assertEqual([len(chunk) for chunk in chunks], [256, 256, 1])
        np.testing.assert_array_equal(np.vstack(chunks), np.arange(513)[:, None] * np.array([[1, 0, 0]]))

    def test_coverage_combines_hulls_and_measures_both_directions(self):
        part = tm.creation.box([2, 2, 2])
        larger = tm.creation.box([4, 4, 4])
        covered, farthest = geometry.metrics(part, [larger], 24, np.random.default_rng(17))
        self.assertEqual(covered, 1.)
        self.assertAlmostEqual(farthest, math.sqrt(3))
        left = tm.creation.box([1, 2, 2]).apply_translation([-.5, 0, 0])
        right = tm.creation.box([1, 2, 2]).apply_translation([.5, 0, 0])
        covered, _ = geometry.metrics(part, [left, right], 35, np.random.default_rng(32))
        self.assertEqual(covered, 1.)

    def test_coverage_uses_minimum_batch_extent_and_limits_empty_retries(self):
        primitive = SimpleNamespace(extents=np.array([2., 3., 4.]), transform=np.eye(4))
        part = SimpleNamespace(is_volume=True, bounding_box_oriented=SimpleNamespace(primitive=primitive))
        part.contains = Mock(side_effect=lambda points: np.zeros(len(points), dtype=bool))
        real_rng = np.random.default_rng(10)
        rng = Mock(wraps=real_rng)
        with self.assertRaisesRegex(ValueError, "^Too few interior samples to estimate coverage$"):
            geometry.metrics(part, [], 21, rng)
        self.assertEqual(rng.uniform.call_count, 128)
        self.assertEqual(rng.uniform.call_args.args, (-.5, .5, (64, 3)))
        expected = np.random.default_rng(10).uniform(-.5, .5, (64, 3)) * [2., 3., 4.]
        np.testing.assert_array_equal(part.contains.call_args_list[0].args[0], expected)
        for call in part.contains.call_args_list:
            self.assertTrue((abs(call.args[0]) <= [1., 1.5, 2.]).all())
        thin = SimpleNamespace(is_volume=True, bounding_box_oriented=part.bounding_box_oriented,
                               contains=lambda points: points[:, 0] > .97)  # 1.5 % of its box
        with patch.object(geometry, "deviation", return_value=0.):
            self.assertEqual(geometry.metrics(thin, [SimpleNamespace(contains=thin.contains, copy=Mock())], 2048,
                                              np.random.default_rng(12))[0], 1.)
        sphere = tm.creation.icosphere()
        rng = Mock(wraps=np.random.default_rng(11))
        with patch.object(geometry, "deviation", return_value=0.):
            covered, delta = geometry.metrics(sphere, [sphere], 40, rng)
        self.assertEqual(covered, 1.)
        self.assertAlmostEqual(delta, 0., places=12)
        self.assertEqual(rng.uniform.call_args_list[0].args, (-.5, .5, (80, 3)))
