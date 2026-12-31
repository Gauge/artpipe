"""Retargeted skin seam groups, corrected buffers and topology gates."""
import base64
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, sentinel

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import retarget_skin as skin
from spatial import GLBuffer


class RetargetSkinContracts(unittest.TestCase):
    def setUp(self):
        self.positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                                   [1., 0., 0.], [0., 0., 0.], [1., -1., 0.]], dtype="<f4")
        self.faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint16)
        self.joints = np.array([[3, 5, 0, 0], [1, 4, 0, 0], [2, 0, 0, 0],
                                [7, 4, 0, 0], [6, 5, 0, 0], [3, 0, 0, 0]], dtype=np.uint8)
        self.weights = np.array([[.75, .25, 0, 0], [.6, .4, 0, 0], [1, 0, 0, 0],
                                 [.55, .45, 0, 0], [.1, .9, 0, 0], [1, 0, 0, 0]], dtype="<f4")

    def test_seam_requires_exactly_two_opposite_edges_and_reweights_to_original_cap(self):
        self.assertEqual(sorted(sorted(group) for group in skin.seam_groups(self.positions, self.faces)),
                         [[0, 4], [1, 3]])
        self.assertEqual(list(skin.seam_groups(self.positions, self.faces[[0, 1, 1]])), [])
        same = self.faces.copy()
        same[1] = same[1, ::-1]
        self.assertEqual(list(skin.seam_groups(self.positions, same)), [])
        self.assertEqual(skin.reconcile(self.positions, self.faces, self.joints, self.weights), 2)
        np.testing.assert_array_equal(self.joints, [[5, 3, 0, 0], [4, 1, 0, 0], [2, 0, 0, 0],
                                                    [4, 1, 0, 0], [5, 3, 0, 0], [3, 0, 0, 0]])
        np.testing.assert_allclose(self.weights, [[1.15 / 1.9, .75 / 1.9, 0, 0], [.85 / 1.45, .6 / 1.45, 0, 0],
                                                  [1, 0, 0, 0], [.85 / 1.45, .6 / 1.45, 0, 0],
                                                  [1.15 / 1.9, .75 / 1.9, 0, 0], [1, 0, 0, 0]], atol=1e-7)
        self.assertEqual(list(skin.split_weight_groups(self.positions, self.faces, self.joints, self.weights)), [])

    def test_first_edge_and_weight_ties_remain_deterministic(self):
        positions = self.positions.copy()
        positions[[2, 5], 0] = 2.
        self.assertEqual(sorted(sorted(group) for group in skin.seam_groups(positions, self.faces)), [[0, 4], [1, 3]])
        collapsed = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
        self.assertEqual(list(skin.seam_groups(collapsed, np.array([[0, 1, 2]]))), [[2, 0]])
        fan = np.array([[0., 0., 0.], [1., 0., 0.], [.3, 1., 0.], [-.4, 1., 0.], [-1., 0., 0.]])
        positions = fan[[0, 1, 2, 0, 2, 3, 0, 3, 4]]
        faces = np.array([[3, 4, 5], [8, 6, 7], [2, 0, 1]])
        joints = np.c_[np.arange(9), np.zeros((9, 3), dtype=int)]
        weights = np.c_[np.ones(9), np.zeros((9, 3))]
        self.assertEqual(skin.reconcile(positions, faces, joints, weights), 3)
        np.testing.assert_array_equal(joints[[5, 7], 0], [5, 5])

    def test_edge_pairing_keeps_large_integer_vertex_labels_distinct(self):
        class SparseLabels:
            # Store just the referenced labels from a large welded vertex table.
            values = np.array([0, 2**27, 4, 2**27, 0, 5, 1, 2**27, 6, 2**27, 1, 7], dtype=np.int64)

            def reshape(self, size):
                return self

            def __len__(self):
                return 2**28

            def __getitem__(self, index):
                return self.values[index]

        faces = np.arange(12).reshape(4, 3)
        with patch.object(skin.np, "unique", return_value=(None, SparseLabels())):
            groups = list(skin.seam_groups(np.zeros((12, 3)), faces))
        self.assertEqual(sorted(sorted(group) for group in groups), [[0, 4], [1, 3], [6, 10], [7, 9]])

    def fixture(self, dtype):
        buf = GLBuffer()
        accessors = []
        for data, gl_type, shape, target in (
            (self.positions, 5126, "VEC3", 34962), (self.faces.ravel(), 5123, "SCALAR", 34963),
            (self.joints.astype(dtype), 5121 if dtype == "u1" else 5123, "VEC4", 34962),
            (np.rint(self.weights * 255).astype("u1"), 5121, "VEC4", 34962),
        ):
            idx = buf.append(data.tobytes(), target)
            accessors.append({"bufferView": idx, "type": shape, "componentType": gl_type, "count": len(data)})
        packed = bytes(buf.data)
        doc = {"bufferViews": buf.views, "accessors": accessors, "buffers": [{"byteLength": len(packed)}],
               "meshes": [{"primitives": [{"mode": 4, "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
                                          "indices": 1}]}]}
        return doc, packed

    def test_stitch_appends_only_skin_accessors_and_preserves_joint_width_and_geometry(self):
        for dtype, component in (("u1", 5121), ("<u2", 5123)):
            with self.subTest(dtype=dtype):
                doc, blob = self.fixture(dtype)
                old = list(skin.primitives(doc, blob))[0]
                np.testing.assert_allclose(old[5], np.rint(self.weights * 255) / 255, atol=1e-7)
                updated, changed = skin.stitch(doc, blob)
                self.assertEqual(changed, 2)
                self.assertTrue(updated.startswith(blob))
                prim = doc["meshes"][0]["primitives"][0]
                self.assertEqual(prim, {"mode": 4, "indices": 1,
                                        "attributes": {"POSITION": 0, "JOINTS_0": 4, "WEIGHTS_0": 5}})
                self.assertEqual(doc["accessors"][4:], [
                    {"bufferView": 4, "componentType": component, "count": 6, "type": "VEC4"},
                    {"bufferView": 5, "componentType": 5126, "count": 6, "type": "VEC4"},
                ])
                j_size = 24 * np.dtype(dtype).itemsize
                self.assertEqual(doc["bufferViews"][4:], [
                    {"buffer": 0, "byteOffset": len(blob), "byteLength": j_size, "target": 34962},
                    {"buffer": 0, "byteOffset": len(blob) + j_size, "byteLength": 96, "target": 34962},
                ])
                _, _, pos, faces, joints, weight = list(skin.primitives(doc, updated))[0]
                np.testing.assert_array_equal(pos, self.positions)
                np.testing.assert_array_equal(faces, self.faces)
                self.assertEqual(list(skin.split_weight_groups(pos, faces, joints, weight)), [])
                self.assertEqual(skin.stitch(doc, updated), (updated, 0))

    def test_primitives_read_inline_buffers_and_leave_morph_seams_alone(self):
        doc, blob = self.fixture("u1")
        doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
        primitive = doc["meshes"][0]["primitives"][0]
        primitive.pop("mode")
        with patch.object(skin.glbcheck, "_decode_data_uri", wraps=skin.glbcheck._decode_data_uri) as decode:
            _, _, pos, faces, _, _ = list(skin.primitives(doc, b""))[0]
        np.testing.assert_array_equal(pos, self.positions)
        np.testing.assert_array_equal(faces, self.faces)
        decode.assert_called_once_with(doc["buffers"][0]["uri"], "skin")
        primitive["mode"] = 6
        self.assertEqual(len(list(skin.primitives(doc, b""))[0][3]), 4)
        primitive["mode"] = 7
        self.assertEqual(list(skin.primitives(doc, b"")), [])
        primitive["mode"] = 4
        primitive["targets"] = [{"POSITION": 0}]
        self.assertEqual(list(skin.primitives(doc, b""))[0][-2:], (None, None))

    def test_stitch_retains_complete_four_component_influence_streams(self):
        doc, blob = self.fixture("u1")
        primitive = doc["meshes"][0]["primitives"][0]
        for stream in (1, 2):
            for name, dtype, component_type, sample in (("JOINTS", "u1", 5121, 12), ("WEIGHTS", "<f4", 5126, .001)):
                arr = np.full((6, 4), sample, dtype=dtype)
                index = len(doc["bufferViews"])
                doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes})
                doc["accessors"].append({"bufferView": index, "componentType": component_type, "count": 6, "type": "VEC4"})
                primitive["attributes"][f"{name}_{stream}"] = index
                blob += arr.tobytes()
        updated, changed = skin.stitch(doc, blob)
        self.assertEqual(changed, 2)
        self.assertEqual(len(updated) - len(blob), (24 + 96) * 3)
        self.assertEqual(primitive["attributes"], {"POSITION": 0, "JOINTS_0": 8, "WEIGHTS_0": 9,
                                                   "JOINTS_1": 10, "WEIGHTS_1": 11, "JOINTS_2": 12, "WEIGHTS_2": 13})
        _, _, _, _, joints, weights = list(skin.primitives(doc, updated))[0]
        self.assertEqual((joints.shape, weights.shape), ((6, 12), (6, 12)))
        np.testing.assert_array_equal(joints[2, 4:], [12] * 8)

    def test_exact_geometry_and_conflict_deltas_determine_quality_codes(self):
        before = {"open_edges": 4, "components": 1, "nonmanifold_edges": 0, "max_edge_incidence": 2}
        original = {"geometry": {"topology": before}}
        geo = {(0, 0): ("position", "face")}
        source, output, dest = Path("source.glb"), Path("rigged.glb"), Path("receipt")

        def check(codes, observed, learned, *, strict=False):
            report = {"codes": ["MESH_TORN", "MESH_NONMANIFOLD", "FIXTURE"],
                      "geometry": {"topology": observed, "triangles": 6}}
            with patch.object(skin, "signature", side_effect=[(geo, set()), learned]), \
                    patch.object(skin.glbcheck, "glbcheck", return_value=sentinel.result) as inspect, \
                    patch("mesh_quality.quality_codes", return_value={"STRICT"}) as quality:
                skin.check_output(source, original, output, dest, strict)
                self.assertEqual(inspect.call_args.args[:4], ({"input": "rigged.glb", "require_skin": True,
                                                              "require_animation": True}, dest, Path, None))
                self.assertEqual(inspect.call_args.kwargs["topology_check"](report), codes)
                if strict:
                    quality.assert_called_once_with(observed, 6, strict=True)
            self.assertEqual(report["retarget_topology"]["new_split_weight_groups"], len(learned[1]))

        check({"FIXTURE", "STRICT"}, before, (geo, set()), strict=True)
        check({"FIXTURE", "MESH_TORN"}, dict(before, open_edges=5), (geo, set()))
        check({"FIXTURE", "MESH_TORN"}, dict(before, components=2), (geo, set()))
        check({"FIXTURE", "MESH_TORN"}, before, (geo, {((0, 0), (1, 3))}))
        check({"FIXTURE", "MESH_NONMANIFOLD"}, dict(before, max_edge_incidence=3), (geo, set()))
        check({"FIXTURE", "MESH_NONMANIFOLD"}, dict(before, nonmanifold_edges=1), (geo, set()))
