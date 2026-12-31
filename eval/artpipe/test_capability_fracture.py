import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.fracture import run
import glbcheck


class FractureTests(unittest.TestCase):
    @unittest.skipUnless(Path(run.needs({})["commands"][0]).is_file(), "requires Manifold wheel")
    def test_bisector(self):
        import numpy as np
        from corpus_geometry import _box

        for scale in (.5, 5):
            verts, faces = _box()
            cells = list(run.fracture(verts*scale, faces, np.array([[-.3, 0, 0], [.3, 0, 0]])))
            self.assertEqual(len(cells), 2)
            for i, vertices, indices, cut in cells:
                self.assertTrue(cut.any() and not cut.all())
                self.assertEqual(np.count_nonzero(cut), 2)
                self.assertEqual(vertices.shape[1], 3)
                self.assertTrue(np.allclose(vertices[indices[cut], 0], 0))
                self.assertTrue((vertices[:, 0]*(2*i-1) >= -1e-12).all())
                a, b, c = vertices[indices].transpose(1, 0, 2)
                self.assertAlmostEqual(np.sum(a*np.cross(b, c))/6, 4*scale**3)


class SliverTests(unittest.TestCase):
    def test_sub_micrometre_split_collapses_back_to_a_closed_box(self):
        import numpy as np
        import trimesh as tm

        box = tm.creation.box()
        a, b, c = box.faces[0]
        m = len(box.vertices)
        vertices = np.vstack([box.vertices, box.vertices[a] + [2e-7, 1e-7, 0]])
        faces = np.vstack([box.faces[1:], [[a, b, m], [m, b, c], [a, m, c]]])
        self.assertTrue(tm.Trimesh(vertices, faces, process=False).is_volume)
        points, kept, keep = run.collapse_slivers(vertices, faces)
        self.assertEqual(int((~keep).sum()), 2)
        clean = tm.Trimesh(points, kept, process=False)
        self.assertTrue(clean.is_volume)
        self.assertAlmostEqual(clean.volume, box.volume, places=9)

    def test_welded_labels_remove_collinear_faces_and_keep_corner_order(self):
        points = [[2, 0, 0], [1, 0, 0], [1, 1, 0], [1.0000002, 0, 0], [3, 0, 0]]
        faces = [[0, 1, 2], [1, 3, 2], [0, 1, 4], [0, 4, 2]]
        points, faces, keep = run.collapse_slivers(points, np.array(faces))
        np.testing.assert_array_equal(points, [[1, 0, 0], [1, 1, 0], [2, 0, 0], [3, 0, 0]])
        np.testing.assert_array_equal(faces, [[2, 0, 1], [2, 3, 1]])
        np.testing.assert_array_equal(keep, [True, False, False, True])

    def test_offset_collinear_and_exact_area_threshold_faces_are_dropped(self):
        points = [[1, 2, 3], [2, 3, 4], [3, 4, 5], [0, 0, 0], [1e-6, 0, 0], [0, 1e-6, 0]]
        _, kept, mask = run.collapse_slivers(points, np.array([[0, 1, 2], [3, 4, 5]]))
        self.assertEqual(kept.shape, (0, 3))
        np.testing.assert_array_equal(mask, [False, False])


class FractureRuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = trimesh.creation.box(extents=[2, 4, 2]).apply_translation([3, 1, 2])
        self.input = self.root / "source.glb"
        self.source.export(self.input)
        self.job = dict(input="source.glb", cells=2, seed=23, frames=4, fps=8, spin=2., gravity=4., speed=3.)

    def test_loader_reuses_matching_build_and_rejects_a_different_one(self):
        self.addCleanup(run.manifold.cache_clear)
        library = "fixture/manifold.so"
        loaded = types.ModuleType("manifold3d")
        loaded.__file__ = library
        with mock.patch.object(run, "needs", return_value={"commands": [library]}), mock.patch.dict(sys.modules):
            sys.modules.pop("manifold3d", None)
            run.manifold.cache_clear()
            spec = types.SimpleNamespace(name="manifold3d", loader=mock.Mock())
            with (mock.patch.object(run.importlib.util, "spec_from_file_location", return_value=spec) as find,
                  mock.patch.object(run.importlib.util, "module_from_spec", return_value=loaded)):
                self.assertIs(run.manifold(), loaded)
                self.assertIs(run.manifold(), loaded)
                find.assert_called_once_with("manifold3d", library)
                spec.loader.exec_module.assert_called_once_with(loaded)
            run.manifold.cache_clear()
            self.assertIs(run.manifold(), loaded)
            run.manifold.cache_clear()
            loaded.__file__ = "other/manifold.so"
            with self.assertRaisesRegex(RuntimeError, "Another Manifold build"):
                run.manifold()

    def test_interior_sampler_returns_exact_count_and_fails_after_bounded_attempts(self):
        mesh = types.SimpleNamespace(bounds=(np.zeros(3), np.ones(3)), contains=mock.Mock())
        count = 35
        points = np.arange(70 * 3, dtype=float).reshape(70, 3)
        rng = mock.Mock()
        rng.uniform.return_value = points
        mesh.contains.return_value = np.arange(70) % 2 == 0
        np.testing.assert_array_equal(run.sites(mesh, count, rng), points[::2])
        rng.uniform.assert_called_once_with(*mesh.bounds, size=(70, 3))
        rng.reset_mock()
        mesh.contains.return_value = np.zeros(70, dtype=bool)
        with self.assertRaisesRegex(ValueError, "Could not sample interior points"):
            run.sites(mesh, count, rng)
        self.assertEqual(rng.uniform.call_count, 128)

    def test_fracture_rejects_invalid_solid_or_empty_cell(self):
        library = mock.Mock()
        solid = library.Manifold.return_value.as_original.return_value
        solid.status.return_value = "invalid fixture"
        vertices, faces = self.source.vertices, self.source.faces
        points = np.array([[2.5, 1, 2], [3.5, 1, 2]])
        with mock.patch.object(run, "manifold", return_value=library):
            solid.is_empty.return_value = True
            with self.assertRaisesRegex(ValueError, r"Cannot fracture mesh \(invalid fixture\)"):
                list(run.fracture(vertices, faces, points))
            solid.is_empty.return_value = False
            part = solid.trim_by_plane.return_value
            part.is_empty.return_value = True
            with self.assertRaisesRegex(ValueError, "Voronoi site 0 has no solid"):
                list(run.fracture(vertices, faces, points))
        normal, offset = solid.trim_by_plane.call_args.args
        np.testing.assert_array_equal(normal, [-1, 0, 0])
        self.assertEqual(offset, -3.)

    def read_motion(self, path):
        doc, data, _ = glbcheck._parse_glb_container(path)
        clip, = doc["animations"]
        self.assertEqual(clip["name"], "fracture")

        def read(index):
            return glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [data])

        motion = {}
        for channel in clip["channels"]:
            self.assertEqual(set(channel), {"sampler", "target"})
            node = doc["nodes"][channel["target"]["node"]]
            self.assertNotIn("matrix", node)
            sampler = clip["samplers"][channel["sampler"]]
            self.assertEqual(sampler["interpolation"], "LINEAR")
            timing = doc["accessors"][sampler["input"]]
            self.assertEqual({key: timing[key] for key in ("type", "count", "min", "max")},
                             {"type": "SCALAR", "count": 4, "min": [0], "max": [.375]})
            np.testing.assert_array_equal(read(sampler["input"]), [0, .125, .25, .375])
            motion[node["name"], channel["target"]["path"]] = read(sampler["output"])
        for view in doc["bufferViews"]:
            self.assertEqual(view.get("byteOffset", 0) % 4, 0)
        return motion

    def test_animated_glb_uses_aligned_accessors_and_analytic_motion(self):
        path = self.root / "clip.glb"
        scene = trimesh.Scene()
        for label in ("a", "b"):
            mesh = trimesh.creation.box()
            transform = trimesh.transformations.translation_matrix([5, 6, 7])
            scene.add_geometry(mesh, node_name=label, geom_name=label, transform=transform)
        scene.export(path)
        rows = [{"node": "a", "pivot": [1., 2., 3.], "velocity": [2., 3., 4.]},
                {"node": "b", "pivot": [-2., 3., 1.], "velocity": [0., 2., -4.]}]
        rng = mock.Mock()
        rng.normal.side_effect = [np.array([2., 0., 0.]), np.array([0., 3., 0.])]
        run.animate(path, rows, self.job, rng)
        motion = self.read_motion(path)
        self.assertEqual(len(motion), 4)
        np.testing.assert_array_equal(motion["a", "translation"], [
            [1., 2., 3.], [1.25, 2.34375, 3.5], [1.5, 2.625, 4.], [1.75, 2.84375, 4.5],
        ])
        np.testing.assert_array_equal(motion["b", "translation"][-1], [-2., 3.46875, -.5])
        for label, axis in (("a", 0), ("b", 1)):
            rotations = motion[label, "rotation"]
            self.assertEqual(rotations.shape, (4, 4))
            np.testing.assert_array_equal(rotations[0], [0, 0, 0, 1])
            np.testing.assert_allclose(rotations[:, axis], np.sin([0., .125, .25, .375]), atol=1e-7)
            np.testing.assert_allclose(rotations[:, 3], np.cos([0., .125, .25, .375]), atol=1e-7)

    def test_run_emits_reconstructing_fragments_and_distinct_face_materials(self):
        left = trimesh.creation.box(extents=[1, 4, 2]).apply_translation([2.5, 1, 2])
        right = trimesh.creation.box(extents=[1, 4, 2]).apply_translation([3.5, 1, 2])

        def cell(i, mesh):
            if i == 0:
                a, b, c = mesh.faces[0]
                m = len(mesh.vertices)
                vertices = np.vstack([mesh.vertices, mesh.vertices[a] + [0, 1e-7, 0]])
                faces = np.vstack([mesh.faces[1:], [[a, b, m], [m, b, c], [a, m, c]]])
            else:
                vertices, faces = mesh.vertices, mesh.faces
            return i, vertices, faces, np.all(vertices[faces, 0] == 3., axis=1)

        fragments = [cell(0, left), cell(1, right)]
        sample_sites = np.array([[2.5, 1, 2], [3.5, 1, 2]])
        with mock.patch.object(run, "sites", return_value=sample_sites), mock.patch.object(run, "fracture", return_value=fragments):
            path = run.run(self.job, self.root, self.root.__truediv__, None)
        self.assertEqual(path, self.root / "fragments.glb")
        report = json.loads((self.root / "fracture.json").read_text())
        self.assertEqual({key: report[key] for key in ("units", "up", "seed", "frames", "fps")},
                         dict(units="m", up="+Y", seed=23, frames=4, fps=8))
        self.assertEqual(report["source_volume"], 16.)
        self.assertEqual(report["fragment_volume"], 16.)
        self.assertAlmostEqual(report["rest_error"], 0., places=6)
        self.assertEqual(report["volume_error"], 0.)
        allowance = 4 * np.finfo(np.float32).eps * 4 + np.sqrt(3) * 1e-6
        self.assertAlmostEqual(report["rest_allowance"], allowance, places=12)
        self.assertAlmostEqual(report["volume_allowance"], (2 * (1 * 4 + 4 * 2 + 1 * 2)) * 2 * allowance / 16, places=12)
        doc, data, _ = glbcheck._parse_glb_container(path)
        motion = self.read_motion(path)
        self.assertEqual(len(report["fragments"]), 2)
        for i, row in enumerate(report["fragments"]):
            key = f"fragment_{i}"
            self.assertEqual((row["node"], row["part"], row["cell"], row["source"]), (key, 0, i, "geometry_0"))
            self.assertEqual(row["pivot"], [2.5 + i, 1., 2.])
            self.assertEqual(row["velocity"], [-3. + 6. * i, 0., 0.])
            np.testing.assert_array_equal(motion[key, "translation"][0], row["pivot"])
            node = next(node for node in doc["nodes"] if node.get("name") == key)
            prim, = doc["meshes"][node["mesh"]]["primitives"]
            color = glbcheck._read_accessor_array(prim["attributes"]["COLOR_0"], doc["accessors"], doc["bufferViews"], [data])
            indices = glbcheck._read_accessor_array(prim["indices"], doc["accessors"], doc["bufferViews"], [data]).reshape(-1, 3)
            self.assertEqual(len(color), 36)
            selected = np.zeros(12, dtype=bool)
            selected[row["interior"]] = True
            self.assertEqual(np.count_nonzero(selected), 2)
            expected = np.where(selected[:, None], [214, 130, 61, 255], [170, 176, 182, 255])
            np.testing.assert_array_equal(color[indices[:, 0]], expected)
        self.assertEqual(run.measure({}, path), {"reconstruction": True, "rest_error": report["rest_error"], "volume_error": 0.})
        from shadowproxy import _write_glb

        animation, = doc["animations"]
        channel = next(channel for channel in animation["channels"] if channel["target"]["path"] == "rotation")
        accessor = doc["accessors"][animation["samplers"][channel["sampler"]]["output"]]
        offset = doc["bufferViews"][accessor["bufferView"]]["byteOffset"]
        broken = bytearray(data)
        struct.pack_into("<4f", broken, offset, .5, .5, .5, .5)
        _write_glb(path, doc, broken)
        with self.assertRaisesRegex(ValueError, "Non-identity rest rotation"):
            run.check_rest(path, [self.source], report["fragments"])

    def test_outer_faces_keep_the_colour_of_the_model(self):
        from PIL import Image
        from trimesh.visual.material import PBRMaterial

        flat = trimesh.creation.box(extents=[1, 1, 1])
        flat.visual = trimesh.visual.TextureVisuals(uv=np.zeros((8, 2)), material=PBRMaterial(baseColorFactor=[10, 200, 30, 255]))
        painted = trimesh.creation.box(extents=[1, 1, 1]).apply_translation([3, 0, 0])
        painted.visual = trimesh.visual.TextureVisuals(
            uv=np.full((8, 2), .5), material=PBRMaterial(baseColorTexture=Image.new("RGB", (4, 4), (188, 0, 255))))
        plain = trimesh.creation.box(extents=[1, 1, 1]).apply_translation([6, 0, 0])
        path = self.root / "coloured.glb"
        trimesh.Scene([flat, painted, plain]).export(path)
        faces = np.array([[[0, 0, .5], [.3, 0, .5], [0, .3, .5]], [[3, 0, .5], [3.3, 0, .5], [3, .3, .5]],
                          [[6, 0, .5], [6.3, 0, .5], [6, .3, .5]]])
        np.testing.assert_allclose(run.painter(run.coat(path))(faces), [[10, 200, 30], [128, 0, 255], run.GREY[:3]], atol=1)

    def test_a_picture_stays_sharp_on_the_pieces(self):
        from PIL import Image
        from trimesh.visual.material import PBRMaterial

        half = Image.new("RGB", (64, 32), (200, 0, 0))
        half.paste((0, 0, 200), (32, 0, 64, 32))
        solid = trimesh.creation.box(extents=[2, 4, 2]).apply_translation([3, 1, 2])
        solid.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([(solid.vertices[:, 0] - 2) / 2 + 3, solid.vertices[:, 1] * 0 + .5]),
                                                     material=PBRMaterial(baseColorTexture=half, metallicFactor=0))
        solid.export(self.input)
        skin = run.Skin(run.coat(self.input))
        corners = np.array([[[2.2, 0, 3], [2.8, 0, 3], [2.5, 1, 3]], [[3.2, 0, 3], [3.8, 0, 3], [3.5, 1, 3]], [[3, 1, 2], [3, 2, 2], [3, 1, 3]]])
        seen = trimesh.visual.color.uv_to_color(skin.lay(corners, np.array([False, False, True])), skin.sheet)[:, :3]
        amber = np.rint(run.screen(np.array(run.AMBER[:3]) / 255) * 255)
        np.testing.assert_allclose(seen, [[200, 0, 0]] * 3 + [[0, 0, 200]] * 3 + [amber] * 3, atol=1)
        box = (0, solid.vertices, solid.faces, solid.faces[:, 0] < 0)
        with mock.patch.object(run, "sites"), mock.patch.object(run, "fracture", return_value=[box]):
            doc, _, _ = glbcheck._parse_glb_container(run.run(self.job, self.root, self.root.__truediv__, None))
        self.assertIn("TEXCOORD_0", doc["meshes"][0]["primitives"][0]["attributes"])
        self.assertEqual((len(doc["images"]), len(doc["materials"])), (1, 1))

    def test_run_keeps_original_when_cleanup_opens_the_fragment(self):
        cut = np.zeros(len(self.source.faces), bool)
        vertices = self.source.vertices
        faces = self.source.faces

        def invalid_cleanup(local, indices):
            shifted = local + [0.125, 0, 0]
            keep = np.ones(len(indices), dtype=bool)
            keep[-1] = False
            # Drop the last original face but retain its geometry using the duplicate corner.
            result = indices.copy()
            duplicate_corner = indices[-1, 0]
            altered = np.vstack([shifted, shifted[duplicate_corner] + [1e-10, 0, 0]])
            result[-1, 0] = len(shifted)
            return altered, result, keep

        with (
            mock.patch.object(run, "sites"),
            mock.patch.object(run, "fracture", return_value=[(0, vertices, faces, cut)]),
            mock.patch.object(run, "collapse_slivers", side_effect=invalid_cleanup),
        ):
            result = run.run(self.job, self.root, self.root.__truediv__, None)
        report = json.loads(result.with_name("fracture.json").read_text())
        self.assertLess(report["rest_error"], 1e-7)
        self.assertEqual(report["fragments"][0]["interior"], [])

    def test_run_rejects_nonfinite_reconstruction_metrics(self):
        fragment = (0, self.source.vertices, self.source.faces, np.zeros(len(self.source.faces), bool))
        with (
            mock.patch.object(run, "sites"),
            mock.patch.object(run, "fracture", return_value=[fragment]),
            mock.patch.object(run, "check_rest", return_value={"rest_error": float("nan")}),
            self.assertRaisesRegex(ValueError, "Out of range float values"),
        ):
            run.run(self.job, self.root, self.root.__truediv__, None)
        self.assertFalse((self.root / "fracture.json").exists())

    def test_run_rejects_missing_solids_or_open_fragments(self):
        from capabilities.collision import geometry

        with mock.patch.object(geometry, "parts", return_value=[]), self.assertRaisesRegex(ValueError, "No closed solids"):
            run.run(self.job, self.root, self.root.__truediv__, None)
        points = self.source.vertices
        faces = self.source.faces.copy()
        # A duplicate position used by only one face leaves the index topology open.
        enlarged = np.vstack([points, points[faces[0, 0]]])
        faces[0, 0] = len(points)
        with (
            mock.patch.object(run, "sites"),
            mock.patch.object(run, "fracture", return_value=[(0, enlarged, faces, np.zeros(len(faces), bool))]),
            self.assertRaisesRegex(ValueError, "Expected a closed fragment"),
        ):
            run.run(self.job, self.root, self.root.__truediv__, None)

    def test_measure_accepts_allowance_boundaries_and_requires_each_interior(self):
        path = self.root / "fracture.json"
        base = dict(rest_error=.2, rest_allowance=.2, volume_error=.1, volume_allowance=.1,
                    fragments=[{"interior": [0]}])
        for fields, valid in (({}, True), ({"rest_error": .3}, False), ({"volume_error": .2}, False),
                              ({"fragments": [{"interior": []}]}, False)):
            result = base | fields
            path.write_text(json.dumps(result))
            self.assertEqual(run.measure({}, self.root / "dummy.glb"),
                             {"reconstruction": valid, "rest_error": result["rest_error"], "volume_error": result["volume_error"]})


class FracturePlanTests(unittest.TestCase):
    def test_requires_positive_fps_and_names_the_pinned_manifold_dependency(self):
        from capabilities.fracture import plan

        self.assertIsNone(plan.validate({"fps": .5}))
        for rate in [0, -1]:
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "^fps must be positive$"):
                plan.validate({"fps": rate})
        with mock.patch.object(plan, "runtime_path", side_effect=Path) as locate:
            self.assertEqual(plan.needs({}), {
                "commands": ["packages/manifold3d-3.2.1/manifold3d.cpython-312-x86_64-linux-gnu.so"],
            })
        locate.assert_called_once_with("packages/manifold3d-3.2.1/manifold3d.cpython-312-x86_64-linux-gnu.so")
