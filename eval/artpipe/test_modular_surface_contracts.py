"""Portable GLB material bindings, UV density and buffer topology for modular parts."""
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.modular import surface
import glbcheck


def sheet_mesh():
    vertices = np.array([[0., 0., 0.], [2., 0., 0.], [2., 0., 3.], [0., 0., 3.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return SimpleNamespace(vertices=vertices, faces=faces, triangles=vertices[faces],
                           face_normals=np.array([[0., 1., 0.], [0., 1., 0.]]))


class ModularSurfaceContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_color_factors_preserve_linear_and_nonlinear_srgb_branches(self):
        np.testing.assert_allclose(surface.linear("#0a80ff"), [10 / 255 / 12.92, .21586050011389926, 1.],
                                   rtol=0., atol=1e-12)

    def test_projection_keeps_planes_aligned_and_uses_hull_major_axis(self):
        triangles = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 0., 3.]],
                              [[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]]])
        mesh = SimpleNamespace(triangles=triangles, face_normals=np.array([[0., 1., 0.], [.6, 0., .8]]))
        repeat = [2., 3.]
        planar = surface.projection(mesh, [.2, .8], repeat, False)
        np.testing.assert_allclose(planar, [[0., .2], [1., .2], [0., .8], [0., .8], [.8, .8], [0., .2]], atol=1e-12)
        hull = surface.projection(mesh, None, repeat, True)
        np.testing.assert_allclose(hull, [[0., 0.], [1., 0.], [0., 1.], [0., 0.], [1., 0.], [0., -1.]], atol=1e-12)
        for y, expected_u in ((.999999, 1.5), (.9999995, 0.)):
            n = np.array([[np.sqrt(1. - y * y), y, 0.]])
            uv = surface.projection(SimpleNamespace(triangles=triangles[:1], face_normals=n), None, repeat, False)
            self.assertAlmostEqual(uv[2, 0], -expected_u)
        h = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]],
                      [[0., 0., 2.], [1., 0., 2.], [0., 0., 3.]]])
        merged = surface.projection(SimpleNamespace(triangles=h, face_normals=np.array([[0., 1., 0.], [1e-8, 1., 0.]])),
                                    [0., 1.], [1., 1.], False)
        np.testing.assert_allclose(merged[:, 1], [0., 0., 1 / 3, 2 / 3, 2 / 3, 1.], atol=1e-12)

    def test_sheet_glb_records_material_bindings_uvs_and_exact_png_data(self):
        alpha_map = Image.new("LA", (4, 2), (133, 255))
        alpha_map.putpixel((1, 0), (170, 0))
        alpha_map.save(self.root / "color.png")
        Image.new("L", (4, 2), 125).save(self.root / "normal.png")
        Image.new("RGBA", (4, 2), (15, 26, 37, 255)).save(self.root / "orm.png")
        mat = {"id": "color-a", "color": "#0a80ff", "albedo": 0, "normal": 1, "orm": 2,
               "band": [.25, .75], "roughness": .3}
        options = {"part": "sheet", "depth": 3., "maps": ["color.png", "normal.png", "orm.png"],
                   "materials": {"surface": mat, "opaque": {"albedo": 2, "opacity": 1}, "cutout": {"opacity": .4}}}
        mesh = sheet_mesh()
        path = self.root / "panel.glb"
        report = {"texels_per_meter": 2}
        surface.export(path, options, self.root.joinpath,
                       [("panel", "body", mesh), ("opaque", "body", mesh), ("cutout", "body", mesh)], report)
        doc, blob, _ = glbcheck._parse_glb_container(path)
        self.assertEqual(doc["asset"], {"version": "2.0", "generator": "artpipe.modular"})
        records = doc["materials"]
        self.assertEqual(records[0], {
            "name": "color-a", "pbrMetallicRoughness": {
                "baseColorFactor": [10 / 255 / 12.92, .21586050011389926, 1., 1],
                "metallicFactor": 1, "roughnessFactor": .3, "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
            }, "doubleSided": True, "alphaMode": "BLEND", "normalTexture": {"index": 1},
            "occlusionTexture": {"index": 2},
        })
        self.assertNotIn("alphaMode", records[1])
        self.assertEqual((records[1]["pbrMetallicRoughness"]["metallicFactor"],
                          records[1]["pbrMetallicRoughness"]["roughnessFactor"]), (0, 1))
        self.assertEqual((records[2]["alphaMode"], records[2]["pbrMetallicRoughness"]["baseColorFactor"][-1]),
                         ("BLEND", .4))
        self.assertEqual(report["material_ids"], {"panel": "color-a", "opaque": "opaque", "cutout": "cutout"})
        self.assertEqual(report["materials"]["color-a"], {"metres_per_repeat": [2., 1.], **mat})
        self.assertEqual(doc["textures"], [{"source": i} for i in range(3)])

        def array(i):
            return glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"], [blob])

        self.assertEqual(doc["scenes"], [{"nodes": [0, 1, 2]}])
        prim = doc["meshes"][0]["primitives"][0]
        self.assertEqual(doc["accessors"][prim["attributes"]["POSITION"]]["min"], [0., 0., 0.])
        np.testing.assert_array_equal(array(prim["attributes"]["POSITION"]), mesh.vertices)
        np.testing.assert_array_equal(array(prim["attributes"]["NORMAL"]), [[0., 1., 0.]] * 4)
        np.testing.assert_array_equal(array(prim["attributes"]["TEXCOORD_0"]), [[0., .25], [1., .25], [1., .75], [0., .75]])
        np.testing.assert_array_equal(array(prim["indices"]).ravel(), [0, 1, 2, 0, 2, 3])
        index_view = doc["accessors"][prim["indices"]]["bufferView"]
        self.assertEqual(doc["bufferViews"][index_view]["target"], 34963)
        images = []
        for entry in doc["images"]:
            self.assertEqual(entry["mimeType"], "image/png")
            view = doc["bufferViews"][entry["bufferView"]]
            begin = view["byteOffset"]
            with Image.open(io.BytesIO(blob[begin:begin + view["byteLength"]])) as png:
                images.append((png.mode, png.size, png.getpixel((1, 0))))
        self.assertEqual(images, [("RGBA", (4, 2), (170, 170, 170, 0)),
                                  ("RGB", (4, 2), (125, 125, 125)), ("RGBA", (4, 2), (15, 26, 37, 255))])

    def test_non_sheet_duplicates_vertices_for_planar_normals(self):
        mesh = sheet_mesh()
        path = self.root / "body.glb"
        options = {"part": "block", "profile": {"smooth": False}, "materials": {"body": {"color": "#0a80ff"}}}
        surface.export(path, options, self.root.joinpath, [("panel", "body", mesh)], {"texels_per_meter": 256.})
        doc, blob, _ = glbcheck._parse_glb_container(path)
        prim = doc["meshes"][0]["primitives"][0]
        attrs = prim["attributes"]

        def array(i):
            return glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"], [blob])

        np.testing.assert_array_equal(array(attrs["NORMAL"]), [[0., 1., 0.]] * 6)
        np.testing.assert_array_equal(array(attrs["TEXCOORD_0"]), [[0., 0.], [1., 0.], [1., 1.5], [0., 0.], [1., 1.5], [0., 1.5]])
        np.testing.assert_array_equal(array(prim["indices"]).ravel(), np.arange(6))
        self.assertFalse(doc["materials"][0]["doubleSided"])
        self.assertNotIn("textures", doc)

    def test_material_map_sizes_and_unused_slots_are_rejected(self):
        Image.new("RGB", (4, 2)).save(self.root / "a.png")
        Image.new("RGB", (3, 2)).save(self.root / "n.png")
        parts = [("panel", "body", sheet_mesh())]
        prefix = {"part": "sheet", "maps": ["a.png", "n.png"]}
        report = {"texels_per_meter": 2}
        path = self.root / "bad.glb"
        mat = {"body": {"id": "fixture", "albedo": 0, "normal": 1}}
        with self.assertRaisesRegex(ValueError, "^Use aligned maps for fixture$"):
            surface.export(path, dict(prefix, materials=mat), self.root.joinpath, parts, report)
        with self.assertRaisesRegex(ValueError, r"^Unmatched material slots \['unused'\]$"):
            surface.export(path, dict(prefix, materials={"body": {}, "unused": {}}), self.root.joinpath, parts, report)
        self.assertFalse(path.exists())
