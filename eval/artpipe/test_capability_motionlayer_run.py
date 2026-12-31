"""Offline motion-layer sampling and output contracts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import glb_animation as animation
import glbcheck
import spatial
from capabilities.motionlayer import run
from test_capability_motionlayer import rig
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb


class MotionLayerRun(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = self.root / "rig.glb"
        self.names = rig(self.source)
        self.dest = self.root / "result"
        self.dest.mkdir()

    def layer(self, name="Move"):
        return {"name": name, "translations": {"hips": [[0, 0, 0, 0], [1, 4, -2, 8]]},
                "rotations": {"head": [[0, 0, 0, 0], [1, 0, 90, 0]]}}

    def step(self, **changes):
        return {"input": self.source, "fps": 4, "attachments": [], "retime": [],
                "layers": [], "vrma": [], **changes}

    def test_exact_clock_and_smoothstep_tracks(self):
        doc = spatial.glb_info(self.source)
        layer = self.layer()
        layer["translations"]["spine"] = [[0, 1, 2, 3], [1, 1, 2, 3]]
        doc["nodes"][self.names["spine"]].pop("translation")
        layer["rotations"]["head"] = [[0, 0, 0, 0], [.5, 0, 45, 0], [.75, 0, 90, 0]]
        doc["nodes"][self.names["head"]]["rotation"] = [0, np.sin(np.pi / 12), 0, np.cos(np.pi / 12)]
        times, tracks = run.keys(dict(layer, contacts=[{"joint": "leftFoot"}]), doc, 4)
        np.testing.assert_array_equal(times, [0, .25, .5, .75, 1])
        self.assertEqual(set(tracks), {(self.names["hips"], "translation"),
                                      (self.names["spine"], "translation"),
                                      (self.names["head"], "rotation")})
        np.testing.assert_array_equal(tracks[self.names["hips"], "translation"], [
            [0, 1, 0], [.625, .6875, 1.25], [2, 0, 4], [3.375, -.6875, 6.75], [4, -1, 8],
        ])
        np.testing.assert_array_equal(tracks[self.names["spine"], "translation"], [[1, 2, 3]] * 5)
        radians = np.radians([30, 52.5, 75, 120, 120]) / 2
        np.testing.assert_allclose(tracks[self.names["head"], "rotation"],
                                   np.array([np.zeros(5), np.sin(radians),
                                             np.zeros(5), np.cos(radians)]).T, atol=1e-12)
        for duration in (0, .29, .5001):
            with self.subTest(duration=duration), self.assertRaisesRegex(
                ValueError, "^Choose a whole number of frames for a layer with contacts$"
            ):
                run.keys({"contacts": [{}], "translations": {"hips": [[0, 0, 0, 0], [duration, 1, 0, 0]]}},
                         doc, 4)
        with self.assertRaisesRegex(ValueError, "^Curve times collapse on the glTF clock$"):
            run.keys({"translations": {"hips": [[0, 0, 0, 0], [1, 0, 0, 0], [1 + 1e-9, 1, 0, 0]]}},
                     doc, 4)

    def test_rejects_each_joint_edit_on_an_unskinned_model(self):
        doc, data = _minimal_triangle_doc_and_bin()
        unskinned = self.root / "bare.glb"
        unskinned.write_bytes(_pack_glb(doc, data))
        for changes in (
            {"attachments": [{"node": "MeshNode_0"}]},
            {"retime": [{"clip": "Move"}]},
            {"layers": [self.layer()]},
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "^Joint editing needs a skinned GLB$"):
                run.run(self.step(input=unskinned, **changes), self.dest, Path, None)

    def test_a_layer_that_moves_legs_under_a_simulated_skirt_is_a_warning(self):
        foot = self.names["leftFoot"]
        for legs, message in ((set(), False), ({foot}, True)):
            with patch.object(run, "leg_joints", return_value=legs):
                layer = dict(self.layer(), rotations={"leftFoot": [[0, 0, 0, 0], [1, 20, 0, 0]]})
                run.run(self.step(layers=[layer]), self.dest, Path, None)
            self.assertEqual(any("Move: the legs move" in w for w in run.warnings({}, self.dest)), message)

    def test_layer_report_distinguishes_new_replaced_and_contact_clips(self):
        layer = self.layer()
        first = run.run(self.step(layers=[layer]), self.dest, Path, None)
        second = self.root / "second"
        second.mkdir()
        default_root = dict(layer, contacts=[{"joint": "leftFoot"}])
        explicit_root = dict(default_root, name="Custom", root="spine")
        with patch.object(run.contacts, "fit_action", return_value=({"windows": ["fit"]}, None)) as fit, \
                patch.object(glbcheck, "inspect_glb", wraps=glbcheck.inspect_glb) as inspect:
            path = run.run(self.step(input=first, layers=[default_root, explicit_root],
                                     vrma=[{"clip": "Custom"}]), second, Path, None)
        self.assertEqual(len(fit.call_args_list), 2)
        for call, root, source_layer in zip(fit.call_args_list, ("hips", "spine"), (default_root, explicit_root)):
            _, _, action, settings, actual_root, count = call.args
            self.assertEqual((action["name"], settings, actual_root, count),
                             (source_layer["name"], dict(source_layer, fps=4), root, 5))
        self.assertEqual([(call.args, call.kwargs) for call in inspect.call_args_list], [
            ((first,), {"check_quality": False}),
            ((path,), {"require_animation": True, "check_quality": False}),
        ])
        doc = spatial.glb_info(path)
        for action in doc["animations"]:
            self.assertEqual(action["extras"], {"reference": "rest", "targets": []})
        report = json.loads((second / "layers.json").read_text())
        channels = [{"node": self.names["hips"], "path": "translation"},
                    {"node": self.names["head"], "path": "rotation"}]
        self.assertEqual(report["layers"], [
            {"name": "Move", "replaced": True, "contacts": {"windows": ["fit"]},
             "seconds": 1.0, "samples": 5, "channels": channels},
            {"name": "Custom", "replaced": False, "contacts": {"windows": ["fit"]},
             "seconds": 1.0, "samples": 5, "channels": channels},
        ])
        self.assertEqual(report["clips"], ["Move", "Custom"])
        self.assertEqual(len(report["vrma"]), 1)
        self.assertEqual(spatial.glb_info(second / "clip1.vrma")["animations"][0]["name"], "Custom")

    def test_live_springs_preserve_extensions_and_reject_a_second_bake(self):
        doc = spatial.glb_info(self.source)
        source = self.root / "with-extension.glb"
        doc["extensions"] = {"X_fixture": {"label": "kept"}}
        doc["extensionsUsed"] = ["X_fixture"]
        animation.binary_buffer(self.source, doc).write(source, doc)
        body = self.layer()
        follow = {"name": "Follow", "driver": "Move", "settle": .7,
                  "springs": [{"joints": ["strand", "link", "tip"], "stiffness": 2, "drag": .5,
                               "gravity": [.15, -.3, 0], "spheres": [{"joint": "spine", "radius": .05}]}]}
        run.run(self.step(input=source, layers=[body, follow], fps=12), self.dest, Path, None)
        live = self.dest / "spring.glb"
        payload = json.loads((self.dest / "springs.json").read_text())
        self.assertEqual(payload["specVersion"], "1.0")
        live_doc = spatial.glb_info(live)
        self.assertEqual(live_doc["extensions"], {"X_fixture": {"label": "kept"}, "VRMC_springBone": payload})
        self.assertEqual(live_doc["extensionsUsed"], ["X_fixture", "VRMC_springBone"])
        self.assertEqual([action["name"] for action in live_doc["animations"]], ["Move"])
        second = self.root / "second"
        second.mkdir()
        with self.assertRaisesRegex(ValueError, "^Bake springs from the original skin without VRMC_springBone$"):
            run.run(self.step(input=live, layers=[follow], fps=12), second, Path, None)
        self.assertFalse((second / "animated.glb").exists())
