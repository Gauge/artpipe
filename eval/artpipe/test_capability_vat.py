from pathlib import Path
from copy import deepcopy
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import registry
from capabilities.vat import run
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb


class VatTests(unittest.TestCase):
    def test_frame_flattens_child_transforms_indices_and_vertex_ids(self):
        import numpy as np

        doc, blob = _minimal_triangle_doc_and_bin()
        mesh = doc["nodes"][0]
        mesh["scale"] = [-1, 1, 1]
        doc["nodes"].append({"translation": [3, 2, 1], "children": [0]})
        doc["scenes"] = [{"nodes": []}, {"nodes": [1]}]
        doc["scene"] = 1
        primitive = doc["meshes"][0]["primitives"][0]
        del primitive["attributes"]["NORMAL"]
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": 6})
        primitive["attributes"]["_ID"] = len(doc["accessors"])
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "type": "SCALAR",
                                 "componentType": 5123, "count": 3})
        ids = np.array([4, 8, 15], dtype="<u2")
        blob.extend(ids.tobytes())
        doc["buffers"][0]["byteLength"] = len(blob)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "posed.glb"
            path.write_bytes(_pack_glb(doc, blob))
            layout, faces, xyz, normal = run.frame(path)
            self.assertEqual(layout, [(0, "MeshNode_0", 3, ids.tobytes())])
            np.testing.assert_array_equal(faces, [[2, 1, 0]])
            np.testing.assert_array_equal(xyz, [[3, 2, 1], [2, 2, 1], [3, 3, 1]])
            np.testing.assert_array_equal(normal, [[0, 0, 1]] * 3)
            doc["nodes"].append({"name": "extra", "mesh": 0, "translation": [0, 0, 2]})
            doc["scenes"][1]["nodes"].append(2)
            path.write_bytes(_pack_glb(doc, blob))
            layout, faces, _, _ = run.frame(path)
            self.assertEqual([row[1] for row in layout], ["extra", "MeshNode_0"])
            np.testing.assert_array_equal(faces, [[0, 1, 2], [5, 4, 3]])
            doc["scenes"][1]["nodes"].append(0)
            path.write_bytes(_pack_glb(doc, blob))
            with self.assertRaisesRegex(ValueError, "^Repeated node in frame$"):
                run.frame(path)

    def test_frame_rejects_unsupported_scene_and_stream_shapes(self):
        import numpy as np

        doc, binary = _minimal_triangle_doc_and_bin()
        plain = deepcopy(doc)
        primitive = doc["meshes"][0]["primitives"][0]
        index = doc["accessors"][primitive["indices"]]
        view = doc["bufferViews"][index["bufferView"]]
        invalid_indices = bytearray(binary)
        invalid_indices[view["byteOffset"]:view["byteOffset"] + 6] = np.array([0, 1, 3], dtype="<u2").tobytes()
        zeros = bytearray(binary)
        normal = doc["bufferViews"][doc["accessors"][primitive["attributes"]["NORMAL"]]["bufferView"]]
        zeros[normal["byteOffset"]:normal["byteOffset"] + normal["byteLength"]] = bytes(normal["byteLength"])
        static = "^Use static self-contained GLB frames$"

        def rejected(model, blob, diagnostic):
            with (patch.object(run.glbcheck, "_parse_glb_container", return_value=(model, blob, [])),
                  self.assertRaisesRegex(ValueError, diagnostic)):
                run.frame(Path("fixture.glb"))

        for extra in ({"skins": [{}]}, {"images": [{"uri": "external.png"}]}, {"buffers": []}, {"animations": [{}]}):
            with self.subTest(extra=extra):
                rejected({**doc, **extra}, binary, static)
        rejected(doc, None, static)
        rejected(doc, invalid_indices, "^Index outside vertex range$")
        rejected(doc, zeros, "^Missing or invalid vertex normals$")
        doc["accessors"][0]["sparse"] = {}
        rejected(doc, binary, "^Sparse attributes require prior expansion$")
        doc = deepcopy(plain)
        doc["nodes"][0]["rotation"] = [0, 0, 0]
        rejected(doc, binary, "rotation")
        for change in ({"targets": [{"POSITION": 0}]}, {"mode": 3}):
            doc = deepcopy(plain)
            doc["meshes"][0]["primitives"][0].update(change)
            rejected(doc, binary, "^Supply indexed triangles with deformation already applied$")
        doc = deepcopy(plain)
        attributes = doc["meshes"][0]["primitives"][0]["attributes"]
        attributes["_ID"] = attributes["NORMAL"]  # Three equal IDs must fail even though the stream is dense.
        rejected(doc, binary, "^Expected unique _ID per vertex$")

    def test_vat_texture_and_lookup_schema(self):
        import cv2
        import numpy as np

        values = np.array([[[0, 1, .5], [1, 0, 0], [.25, .25, 1]]])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            texture = root / "packed.png"
            expected = np.array([[[0, 65535, 32768], [65535, 0, 0]], [[16384, 16384, 65535], [0, 0, 0]]])
            np.testing.assert_array_equal(np.rint(run.texture(texture, values, (2, 2)) * 65535), expected)
            with (patch.object(cv2, "imwrite", return_value=False),
                  self.assertRaisesRegex(ValueError, "^Could not encode VAT$")):
                run.texture(texture, values, (2, 2))
            with (patch.object(cv2, "imread", return_value=expected.astype("uint8")),
                  self.assertRaisesRegex(ValueError, "^Expected lossless RGB16 PNG$")):
                run.texture(texture, values, (2, 2))

            xyz = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]])
            normal = np.tile([[0, 0, 1]], (3, 1))
            faces = np.array([[0, 1, 2]])
            uv = [[.25, .25], [.75, .25], [.25, .75]]
            output = root / "lookup.glb"
            run.lookup(output, xyz, normal, faces, uv)
            doc, blob, _ = run.glbcheck._parse_glb_container(output)
            self.assertEqual(doc["asset"], {"version": "2.0"})
            self.assertEqual(doc["nodes"], [{"mesh": 0}])
            prim = doc["meshes"][0]["primitives"][0]
            index = doc["accessors"][prim["indices"]]
            self.assertEqual((index["componentType"], index["type"], index["min"], index["max"]),
                             (5125, "SCALAR", [0], [2]))
            pos = doc["accessors"][prim["attributes"]["POSITION"]]
            self.assertEqual((pos["type"], pos["min"], pos["max"]), ("VEC3", [0, 0, 0], [2, 1, 0]))
            self.assertEqual(doc["bufferViews"][pos["bufferView"]]["target"], 34962)

    def test_run_reports_texel_layout_and_rejects_one_axis_readback_drift(self):
        import numpy as np

        base = [[0, 0, 0], [2, 0, 0], [0, 1, 0]]
        shifted = [[.37, 0, 0], [2.37, 0, 0], [.37, 1, 0]]
        positions = np.array([base, shifted])
        # The decoded RGB16 vector rounds to a dot product one ULP above one.
        direction = np.array([51287, 39743, 58884]) / 65535 * 2 - 1
        direction /= np.linalg.norm(direction)
        normal = np.tile(direction, (2, 3, 1))
        face = np.array([[0, 1, 2]])
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            step = {"meshes": ["a.glb", "b.glb"], "fps": 8, "width": 2}
            with patch.object(run, "sequence", return_value=(positions, normal, face)):
                output = run.run(step, dest, Path, None)
                report = run.measure(step, output)
                fields = {"size": [2, 4], "rows_per_frame": 2, "frames": 2, "vertices": 3, "duration_s": .25,
                          "frame_v": .5, "up": "+Y", "origin": "top left", "roundtrip": True}
                self.assertEqual({key: report[key] for key in fields}, fields)
                self.assertEqual(report["max_degrees"], 0)
                x = positions[:, :, 0]
                quantized = np.rint(x / 2.37 * 65535) / 65535 * 2.37
                self.assertAlmostEqual(report["rms_error"], float(np.sqrt(np.mean((x - quantized)**2))), places=12)

                lookup = run.lookup

                def shift_x(path, pos, normals, faces, uv):
                    shifted_uv = uv.copy()
                    shifted_uv[:, 0] = 1 - shifted_uv[:, 0]
                    lookup(path, pos, normals, faces, shifted_uv)

                with patch.object(run, "lookup", side_effect=shift_x):
                    output = run.run(step, dest, Path, None)
                self.assertIs(run.measure(step, output)["roundtrip"], False)

    def test_roundtrip_and_topology(self):
        import corpus_geometry
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            a, b = folder / "a.glb", folder / "b.glb"
            for tags in (["box"], ["card"]):
                a.write_bytes(corpus_geometry.scene(dict(tags=tags)))
                b.write_bytes(corpus_geometry.scene(dict(tags=tags+["nonuniform"])))
                job = registry.normalize(dict(kind="vat", meshes=[a, b], width=3))
                path = run.run(job, folder, lambda p: p, None)
                report = run.measure(job, path)
                self.assertTrue(report["roundtrip"])
                diagonal = np.linalg.norm(np.subtract(report["max"], report["min"]))
                self.assertLessEqual(report["max_error"], diagonal/131070 + 1e-12)
                self.assertLessEqual(report["max_degrees"], np.degrees(np.arcsin(np.sqrt(3)/65535)))
                # Connectivity is identical after this re-indexing, but vertex
                # identity is broken even though every normal remains valid.
                doc, blob, _ = run.glbcheck._parse_glb_container(a)
                blob = bytearray(blob)

                def read(i):
                    return run.glbcheck._read_accessor_array(
                        i, doc["accessors"], doc["bufferViews"], [blob])

                read(0)[:] = read(0)[::-1]
                read(1)[:] = len(read(0))-1-read(1)
                b.write_bytes(corpus_geometry._glb(doc, blob))
                with self.assertRaisesRegex(ValueError, "vertex order"):
                    run.sequence([a, b])


class VatPlanTests(unittest.TestCase):
    def test_requires_two_meshes_and_a_positive_fractional_fps(self):
        from capabilities.vat import plan

        fixed = {"meshes": ["first.glb", "second.glb"], "fps": .5}
        self.assertIsNone(plan.validate(fixed))
        for changes in [{"meshes": ["first.glb"]}, {"fps": 0}, {"fps": -1}]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "^Supply at least two frames and a positive fps$"):
                plan.validate(fixed | changes)
