import json
import struct
import sys
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.lod import plan, run
from test_glbcheck import _pack_glb


class LodTests(unittest.TestCase):
    def test_levels_keep_order_and_declare_deliverable_meshes(self):
        from capabilities.lod import plan

        step = {"levels": [[.9, 1], [.2, 5]], "preserve_materials": ["metal", "glass"]}
        plan.validate(step)
        self.assertEqual(plan.outputs(step), {
            "lod1.glb": {"type": "glb", "deliver": True}, "lod2.glb": {"type": "glb", "deliver": True},
        })
        with self.assertRaisesRegex(ValueError, "^Supply at least one reduction$"):
            plan.validate({"levels": []})
        for levels in ([[0, 1]], [[.5, 1], [.5, 2]], [[.5, 1], [.2, 1]], [[.5, 1, 2]], [(0.5, 1)],
                       [[True, 1]], [[.5, float("inf")]]):
            with self.subTest(levels=levels), self.assertRaises(ValueError) as error:
                plan.validate({"levels": levels})
            self.assertEqual(str(error.exception), "levels need decreasing ratios in (0,1) and increasing positive distances")

    def test_order_and_outputs(self):
        for bad in ([], [[1, 1]], [[.5, 2], [.4, 2]], [[.2, 1], [.4, 2]], [[.5, float("nan")]]):
            with self.assertRaises(ValueError):
                plan.validate({"levels": bad})
        job = {"levels": [[.5, 1], [.25, 4]]}
        plan.validate(job)
        self.assertEqual(list(plan.outputs(job)), ["lod1.glb", "lod2.glb"])

    def test_material_selection(self):
        step = {"levels": [[.5, 5]]}
        for names in ([""], [2], ["leaf", "leaf"], [{}]):
            with self.assertRaisesRegex(ValueError, "preserve_materials"):
                plan.validate(dict(step, preserve_materials=names))
        plan.validate(dict(step, preserve_materials=["leaf", "rim"]))


class LodExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def mesh(self, *, sparse=False, missing_buffer=False, selected=True):
        positions = struct.pack("<12f", 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 0)
        uv = struct.pack("<8f", 0, 0, 1, 0, 1, 1, 0, 1)
        indices = struct.pack("<4H", 2, 3, 0, 1)
        blob = positions + uv + indices
        views, offset = [], 0
        for data in (positions, uv, indices):
            views.append(dict(buffer=0, byteOffset=offset, byteLength=len(data)))
            offset += len(data)
        accessors = [
            dict(bufferView=0, componentType=5126, count=4, type="VEC3"),
            dict(bufferView=1, componentType=5126, count=4, type="VEC2"),
            dict(bufferView=2, componentType=5123, count=4, type="SCALAR"),
        ]
        doc = {
            "asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
            "accessors": accessors, "scenes": [{"nodes": []}, {"nodes": [0]}], "nodes": [
                {"translation": [2, 3, 5], "scale": [2, 3, 4], "children": [1]},
                {"translation": [1, 2, 3], "mesh": 0},
            ], "meshes": [{"primitives": [
                {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "mode": 6},
                {"attributes": {"POSITION": 0}},
            ]}],
        }
        if selected:
            doc["scene"] = 1
        if sparse:
            accessors[0]["sparse"] = {"count": 1, "indices": {"bufferView": 2}, "values": {"bufferView": 0}}
        if missing_buffer:
            del accessors[0]["bufferView"]
        path = self.root / "mesh.glb"
        path.write_bytes(_pack_glb(doc, blob))
        return path

    def test_geometry_uses_selected_scene_parent_transform_and_index_mode(self):
        both = list(run.geometry(self.mesh()))
        self.assertEqual(len(both), 2)
        indexed, implicit = both
        for positions, _, _ in both:
            np.testing.assert_array_equal(positions, [[4, 9, 17], [6, 9, 17], [6, 15, 17], [4, 15, 17]])
        np.testing.assert_array_equal(indexed[1], [[2, 3, 0], [2, 0, 1]])
        np.testing.assert_array_equal(indexed[2], [[0, 0], [1, 0], [1, 1], [0, 1]])
        np.testing.assert_array_equal(implicit[1], [[0, 1, 2]])
        self.assertIsNone(implicit[2])
        self.assertEqual(list(run.geometry(self.mesh(selected=False))), [])

    def test_geometry_rejects_sparse_or_unavailable_positions(self):
        for options in ({"sparse": True}, {"missing_buffer": True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "dense embedded mesh data"):
                list(run.geometry(self.mesh(**options)))

    def test_project_preserves_axis_order_and_counts_uv_degeneracy(self):
        points = np.array([[2, 4, 10], [8, 5, 11], [3, 9, 13], [5, 7, 14]])
        uv = np.array([[1., 2.], [3., 5.], [5., 8.], [2., 6.]])
        bounds = {"min": [2, 4, 10], "max": [8, 10, 16], "size": [6, 6, 6]}
        with mock.patch.object(run, "geometry", return_value=[
            (points, np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3]]), uv),
            (points, np.array([[0, 2, 3]]), None),
        ]):
            images, counts = run.project(self.root / "fixture.glb", bounds, 12)
        self.assertEqual(counts, {"triangles": 4, "missing_uv": 1, "flat_uv_triangles": 1})
        self.assertEqual(len(images), 3)
        for image, points_2d in zip(images, [
            [(3, 9), (9, 8), (4, 4), (6, 6)],
            [(3, 9), (4, 8), (6, 4), (7, 6)],
            [(3, 9), (9, 8), (4, 6), (6, 5)],
        ]):
            expected = Image.new("L", (12, 12))
            for face in ([0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]):
                ImageDraw.Draw(expected).polygon([points_2d[i] for i in face], fill=255)
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.tobytes(), expected.tobytes())

    def export(self, counts=(4, 2, 1), missing=(0, 0, 0), names=("rim",), action=None, gone=0, flaws=(), **options):
        src = self.root / "source.glb"
        src.write_bytes(b"fixture level zero")
        dest = self.root / "export"
        dest.mkdir(exist_ok=True)
        job = {"input": "source.glb", "levels": [[0.5, 3], [0.25, 7]], "require_uv": False, **options}
        action = action or {}
        readiness = {key: action.get(key, 0) for key in ("animation_count", "skin_count", "morph_target_primitives")}
        common = {"min": [0, 0, 0], "max": [1, 1, 1], "size": [1, 1, 1]}

        def inspect(path, allow_open=False, check_quality=True):
            self.assertTrue(allow_open, "an ordinary model with open edges is no broken input")
            if path == src or path.name == "lod0.glb":
                self.assertEqual(path.read_bytes(), src.read_bytes())
            else:
                self.assertEqual(path.read_text(), path.stem)
            bounds = common if path == src else {**common, "fixture_level": int(path.stem[-1])}
            return {"bounds": bounds, "action_readiness": readiness,
                    "geometry": {"topology": {"open_edges": 3, "nonmanifold_edges": 2}}}

        def kept(path, sources, allow_open=False):
            self.assertEqual(sources, [src], "a level is measured against the flaws of its source")
            return inspect(path, allow_open), list(flaws) if path.name == "lod2.glb" else [], False

        def export_fixtures(folder, script):
            self.assertEqual((folder, script), (dest, "capabilities/lod/scene.py"))
            self.assertEqual(json.loads((folder / "request.json").read_text()), {**job, "input": str(src)})
            for index in range(1, 3):
                (folder / f"lod{index}.glb").write_text(f"lod{index}")
            (folder / "moved.json").write_text("[0.01, 0.02]")

        def depth(path):
            level = int(path.stem[-1]) if path.stem != "source" else 0
            seen = np.zeros((40, 40))
            seen[:gone * level] = np.inf
            return seen

        def project(path, bounds, size):
            self.assertEqual((path.parent, bounds, size), (dest, common, 192))
            level = int(path.stem[-1])
            views = [Image.new("L", (size, size)) for _ in range(3)]
            for axis, im in enumerate(views):
                im.paste(255, (axis, 2, axis + 4 - level, 4))
            return views, {"triangles": counts[level], "missing_uv": missing[level], "flat_uv_triangles": level}

        with (
            mock.patch.object(run.glbcheck, "inspect_glb", side_effect=inspect),
            mock.patch.object(run.glbcheck, "inspect_kept", side_effect=kept),
            mock.patch.object(run.spatial, "glb_info", return_value={"materials": [{"name": name} for name in names]}),
            mock.patch.object(run.spatial, "run_blender", side_effect=export_fixtures),
            mock.patch.object(run, "project", side_effect=project),
            mock.patch.object(run, "looks", side_effect=lambda path, points=None: (None, [depth(path)])),
        ):
            return run.run(job, dest, self.root.__truediv__, None)

    def test_run_reports_measured_levels_and_assembles_silhouettes(self):
        path = self.export(preserve_materials=["rim"])
        self.assertEqual(path, self.root / "export/lod0.glb")
        report = json.loads(path.with_name("lod.json").read_text())
        self.assertEqual(report["preserve_materials"], ["rim"])
        levels = report["levels"]
        self.assertEqual([r["open_edges"] for r in levels], [3, 3, 3])
        self.assertEqual([r["nonmanifold_edges"] for r in levels], [2, 2, 2])
        self.assertEqual([(r["path"], r["ratio"], r["distance_m"], r["triangles"], r["bounds"]["fixture_level"])
                          for r in levels],
                         [("lod0.glb", 1, 0, 4, 0), ("lod1.glb", .5, 3, 2, 1), ("lod2.glb", .25, 7, 1, 2)])
        self.assertEqual([r["iou"] for r in levels], [[1.] * 3, [.75] * 3, [.5] * 3])
        self.assertEqual(run.measure({}, path), {"silhouette_iou": .5, "opened": 0, "flat_uv_triangles": 2})
        with Image.open(path.with_name("silhouettes.png")) as sheet:
            self.assertEqual(sheet.size, (576, 576))
            for row in range(3):
                for col in range(3):
                    self.assertEqual(sheet.crop((col * 192, row * 192, (col + 1) * 192, (row + 1) * 192)).getbbox(),
                                     (col, 2, col + 4 - row, 4))

    def test_a_level_with_flaws_its_source_did_not_have_is_refused(self):
        with self.assertRaisesRegex(ValueError, "^lod2.glb: MESH_NONMANIFOLD"):
            self.export(flaws=["MESH_NONMANIFOLD: severe"])

    def test_a_level_with_a_gap_is_refused(self):
        report = json.loads(self.export(gone=3).with_name("lod.json").read_text())
        np.testing.assert_allclose([r["opened"] for r in report["levels"]], [0, .075, .15], atol=.003)
        self.assertEqual([r["moved"] for r in report["levels"]], [0, .01, .02])
        with self.assertRaisesRegex(ValueError, "lod2.glb opens or loses 20% of the shape"):
            self.export(gone=4)
        self.export(gone=4, max_opened=.3)

    def test_a_missing_panel_shows_though_the_outline_is_the_same(self):
        front, back = np.full((40, 40), 1.), np.full((40, 40), np.inf)
        back[5:35, 5:35] = 1
        hollow = back.copy()
        hollow[10:30, 10:30] = 1.5
        self.assertAlmostEqual(run.opened([front, back], [front, hollow], 2), 396 / 900)  # its corners count as an outline
        self.assertEqual(run.opened([back], [np.where(np.isfinite(back), 1.05, np.inf)], 2), 0)  # a little deeper is detail

    def test_rejects_duplicate_material_animated_mesh_and_nonreducing_levels(self):
        for names in ((), ("rim", "rim")):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, "Expected one material named 'rim'"):
                self.export(names=names, preserve_materials=["rim"])
        for key in ("animation_count", "skin_count", "morph_target_primitives"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "static mesh without skins or morphs"):
                self.export(action={key: 1})
        for counts in ((4, 0, 1), (4, 2, 2)):
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, "did not reduce triangles"):
                self.export(counts=counts)
        with self.assertRaisesRegex(ValueError, "Missing UVs in lod2"):
            self.export(missing=(0, 0, 1))
        with self.assertRaisesRegex(ValueError, "Missing UVs in lod0"):
            self.export(missing=(1, 1, 1), require_uv=True)
        path = self.export(missing=(1, 1, 1))
        self.assertNotIn("preserve_materials", json.loads(path.with_name("lod.json").read_text()))
