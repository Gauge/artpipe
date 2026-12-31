"""Standalone VRM animation hierarchy, expressions and byte-exact tracks."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.motionlayer import vrma


class VrmaContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.doc = {"nodes": [{"name": "Root", "children": [1], "matrix": np.eye(4).ravel().tolist()},
                              {"name": "Hip", "children": [2], "translation": [0, 1, 0], "skin": 0},
                              {"name": "Head", "children": [3], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
                              {"name": "Eye"}, {"name": "FaceA", "mesh": 0}, {"name": "FaceB", "mesh": 1}],
                    "meshes": [{"extras": {"targetNames": ["Blink", "Wave"]}}] * 2, "skins": [{"joints": [1, 2, 3]}]}
        self.bones = {"hips": 1, "head": 2, "leftEye": 3}
        self.keys = {
            0: np.array([0., .5, 1.], np.float32),
            1: np.array([[0., 1., 0.], [1., 1., 0.], [2., 1., 0.]], np.float32),
            2: np.array([[0., 0., 0., 1.]] * 3, np.float32),
            3: np.array([[0., 0., 0.]] * 3, np.float32),
            4: np.array([[1., 1., 1.]] * 3, np.float32),
            5: np.array([0., 1., .4, .25, 1., 0.], np.float32),
        }
        self.doc["animations"] = [{
            "name": "Gesture", "extras": {"targets": ["Blink", "Wave"]},
            "channels": [{"target": {"node": i, "path": kind}, "sampler": s} for i, kind, s in (
                (1, "translation", 0), (2, "rotation", 1), (2, "translation", 2),
                (1, "scale", 3), (3, "rotation", 1), (4, "weights", 4), (5, "weights", 4),
            )],
            "samplers": [{"input": 0, "output": i, "interpolation": "STEP" if i == 5 else "LINEAR"}
                         for i in range(1, 6)],
        }]
        self.options = {"clip": "Gesture", "expressions": {"Blink": "blink", "Wave": "wave-high"},
                        "bones": {"hips": "Hip"}}

    def export(self, options=None):
        path = self.root / "gesture.vrma"
        with patch.object(vrma.vrm, "human_bones", return_value=self.bones), \
                patch.object(vrma, "read", side_effect=lambda doc, buf, key: self.keys[key]):
            return vrma.export(self.doc, SimpleNamespace(data=b"fixture"), self.options if options is None else options, path)

    def test_hierarchy_copies_only_t_pose_transforms_and_wires_each_role(self):
        nodes, roots = [], []
        actual = vrma.hierarchy(self.doc, self.bones, nodes, roots)
        self.assertEqual(actual, {"hips": {"node": 1}, "head": {"node": 2}, "leftEye": {"node": 3}})
        self.assertEqual(roots, [0])
        self.assertEqual(nodes, [
            {"name": "Root", "children": [1], "matrix": np.eye(4).ravel().tolist()},
            {"name": "Hip", "children": [2], "translation": [0, 1, 0]},
            {"name": "Head", "children": [3], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "Eye"},
        ])

    def test_export_keeps_root_motion_and_deduplicates_shared_expression_curves(self):
        receipt = self.export()
        self.assertEqual(receipt, {"clip": "Gesture", "file": "gesture.vrma", "channels": 4,
                                   "expressions": ["blink", "wave-high"], "verified": True})
        doc, blob, _ = vrma.glbcheck._parse_glb_container(self.root / "gesture.vrma")
        self.assertEqual(doc["scene"], 0)
        self.assertEqual(doc["scenes"], [{"nodes": [0, 4, 5]}])
        self.assertEqual(doc["extensions"][vrma.EXT], {
            "specVersion": "1.0", "humanoid": {"humanBones": {"hips": {"node": 1}, "head": {"node": 2}, "leftEye": {"node": 3}}},
            "expressions": {"preset": {"blink": {"node": 4}}, "custom": {"wave-high": {"node": 5}}},
        })
        self.assertEqual([node["name"] for node in doc["nodes"][-2:]], ["blink", "wave-high"])
        action, = doc["animations"]
        self.assertEqual([track["target"] for track in action["channels"]],
                         [{"node": 1, "path": "translation"}, {"node": 2, "path": "rotation"},
                          {"node": 4, "path": "translation"}, {"node": 5, "path": "translation"}])
        self.assertEqual([sampler["interpolation"] for sampler in action["samplers"]], ["LINEAR", "LINEAR", "STEP", "STEP"])
        for i, sampler in enumerate(action["samplers"]):
            self.assertEqual((doc["accessors"][sampler["input"]]["min"], doc["accessors"][sampler["input"]]["max"]), ([0.], [1.]))
            actual = vrma.glbcheck._read_accessor_array(sampler["output"], doc["accessors"], doc["bufferViews"], [blob])
            expected = self.keys[i + 1] if i < 2 else np.c_[self.keys[5][i - 2::2], np.zeros((3, 2))]
            np.testing.assert_array_equal(actual, expected)

    def test_export_validates_source_humanoid_interpolation_key_times_and_gaze(self):
        original = deepcopy(self.doc)
        self.doc.pop("skins")
        with self.assertRaisesRegex(ValueError, "^VRMA joint animation requires a skinned humanoid in a VRM T-pose$"):
            self.export()
        self.doc = deepcopy(original)
        track = self.doc["animations"][0]["samplers"][0]
        track["interpolation"] = "CUBICSPLINE"
        with self.assertRaisesRegex(ValueError, "^VRMA export supports baked LINEAR or STEP tracks$"):
            self.export()
        track["interpolation"] = "LINEAR"
        self.keys[0][1] = 0.
        with self.assertRaisesRegex(ValueError, "^VRMA needs increasing key times$"):
            self.export()
        self.keys[0][1] = .5
        for value in ("lookUp", "lookRight"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "^Use non-gaze VRMA expressions"):
                self.export(dict(self.options, expressions={"Wave": value}))
        self.keys[5][-1] = 1.01
        with self.assertRaisesRegex(ValueError, "^Use non-gaze VRMA expressions"):
            self.export()
        self.keys[5][-1] = 0.
        with self.assertRaisesRegex(ValueError, "^VRMA expression mapping names absent targets$"):
            self.export(dict(self.options, expressions={"Missing": "custom"}))
        self.doc["meshes"] = [{"extras": {"targetNames": ["Blink", "Blink"]}}] * 2
        with self.assertRaisesRegex(ValueError, "^VRMA expressions need distinct glTF target names$"):
            self.export()
        self.doc["meshes"] = [{"extras": {"targetNames": ["Blink"]}}] * 2
        with self.assertRaisesRegex(ValueError, "^VRMA expressions need distinct glTF target names$"):
            self.export()

    def test_conflicting_duplicate_expression_metadata_is_rejected(self):
        for field in ("times", "mode", "values", "name"):
            before = deepcopy(self.doc)
            action = self.doc["animations"][0]
            action["channels"][-1]["sampler"] = 5
            action["samplers"].append(dict(action["samplers"][4]))
            track = action["samplers"][-1]
            opts = deepcopy(self.options)
            if field == "times":
                self.keys[6] = np.array([0., .25, 1.], np.float32)
                track["input"] = 6
            if field == "mode":
                track["interpolation"] = "LINEAR"
            if field == "values":
                self.keys[7] = np.array([0., 1., .6, .25, 1., 0.], np.float32)
                track["output"] = 7
            if field == "name":
                action["extras"]["targets"].append("Other")
                self.doc["meshes"] = [before["meshes"][0], {"extras": {"targetNames": ["Other", "Wave"]}}]
                opts["expressions"]["Other"] = "blink"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "^Conflicting VRMA curves for blink$"):
                self.export(opts)
            self.doc = before

    def test_saved_verification_checks_extension_targets_and_numeric_data(self):
        parse = vrma.glbcheck._parse_glb_container
        array = vrma.glbcheck._read_accessor_array
        for defect, reason in (
            ("extension", "^VRMA channel or extension mismatch$"),
            ("target", "^VRMA target mismatch$"), ("samples", "^VRMA sample mismatch$"),
        ):
            def reopen(path):
                doc, data, detail = parse(path)
                if defect == "extension":
                    doc["extensions"][vrma.EXT]["specVersion"] = "wrong"
                if defect == "target":
                    doc["animations"][0]["channels"][0]["target"]["node"] = 5
                return doc, data, detail

            def read(index, accessors, views, buffers):
                result = array(index, accessors, views, buffers)
                return result + 1 if defect == "samples" else result

            with self.subTest(defect=defect), patch.object(vrma.glbcheck, "_parse_glb_container", side_effect=reopen), \
                    patch.object(vrma.glbcheck, "_read_accessor_array", side_effect=read):
                with self.assertRaisesRegex(ValueError, reason):
                    self.export()

    def test_bone_override_is_passed_to_humanoid_mapping(self):
        with patch.object(vrma.vrm, "human_bones", return_value=self.bones) as resolve, \
                patch.object(vrma, "read", side_effect=lambda doc, buf, key: self.keys[key]):
            vrma.export(self.doc, SimpleNamespace(data=b"fixture"), self.options, self.root / "custom.vrma")
        resolve.assert_called_once_with(self.doc, {"hips": "Hip"})
