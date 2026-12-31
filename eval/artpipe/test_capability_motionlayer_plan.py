"""Offline checks for motion-layer planning and output declarations."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.motionlayer import plan


class MotionlayerPlanTests(unittest.TestCase):
    def check(self, **options):
        plan.validate({"layers": [], "retime": [], "attachments": [], "vrma": [], **options})

    def rejects(self, diagnostic, **options):
        with self.assertRaises(ValueError) as error:
            self.check(**options)
        self.assertEqual(str(error.exception), diagnostic)

    def test_declarations_announce_spring_and_vrma_payloads(self):
        self.assertEqual(plan.NESTED["vrma"][0]["bones?"], {"*": "str"})
        spring = plan.NESTED["layers"][0]["springs?"][0]
        self.assertEqual(spring["radius?"], "num")
        self.assertEqual(spring["spheres?"][0]["offset?"], "num[3]")
        rows = {"vrma": [{"clip": "idle"}, {"clip": "step"}], "layers": []}
        animation = {"type": "vrma", "deliver": True}
        self.assertEqual(plan.outputs(rows), {"clip1.vrma": animation, "clip2.vrma": animation})
        self.assertEqual(plan.outputs({**rows, "layers": [{"springs": [{"joints": ["a", "b"]}]}]}), {
            "clip1.vrma": animation, "clip2.vrma": animation,
            "springs.json": {"type": "json", "deliver": True},
            "spring.glb": {"type": "glb", "deliver": True},
        })

    def test_attachment_and_retime_validation(self):
        attach = {"node": "body", "joint": "root", "primitive": 0, "vertices": [0]}
        self.check(attachments=[attach])
        for vertices in ([], [-1]):
            with self.subTest(vertices=vertices):
                self.rejects("Specify nonnegative primitive and vertex indices",
                             attachments=[{**attach, "vertices": vertices}])
        retime = {"clip": "idle", "joints": ["root"], "keys": [[0, 0], [.25, .5], [1, 1]]}
        self.check(retime=[retime, {**retime, "clip": "step"}])
        self.rejects("Retime needs joints on a clip that is not being replaced", retime=[{**retime, "joints": []}])
        self.rejects("Retime each joint once per clip", retime=[retime, retime])
        self.rejects("Retime keys must increase on both axes with fixed endpoints",
                     retime=[{**retime, "keys": [[0, 0], [.25, 0], [1, 1]]}])

    def test_springs_require_independent_chains_and_bound_values(self):
        chain = {"joints": ["hair1", "hair2"]}
        spring = {"name": "swing", "driver": "idle", "springs": [chain]}
        self.check(layers=[spring])
        self.check(layers=[{**spring, "settle": 0, "springs": [
            {**chain, "drag": 0, "stiffness": 0, "radius": 0},
            {"joints": ["cape1", "cape2"], "drag": 1, "spheres": [{"joint": "root", "radius": .1}]},
        ]}])
        diagnostic = "Use independent spring chains, nonnegative sizes and stiffness, drag in [0,1]"
        for changes in ({"joints": ["a"]}, {"drag": 1.1}, {"stiffness": -.1}, {"radius": -.1},
                        {"spheres": [{"joint": "root", "radius": 0}]}):
            with self.subTest(chain=changes):
                self.rejects(diagnostic, layers=[{**spring, "springs": [{**chain, **changes}]}])
        self.rejects(diagnostic, layers=[{**spring, "springs": [chain, {"joints": ["hair2", "hair3"]}]}])

    def test_layer_curves_and_contacts_are_checked_before_run(self):
        curve = {"name": "idle", "weights": {"face": [[0, 0], [.5, 1]]}}
        self.check(layers=[curve])
        self.check(layers=[{**curve, "root": "hips", "contacts": [{"joint": "foot", "start": 0, "end": 2}]}])
        self.rejects("Layer names must be unique", layers=[curve, curve])
        for change in ({"driver": "other"}, {"settle": 0}, {"root": "hips"}):
            with self.subTest(change=change):
                self.rejects("Use driver and settle with springs, root with contacts", layers=[{**curve, **change}])
        for weights in ({}, {"face": [[0, 0]]}, {"face": [[-1, 0], [0, 1]]},
                        {"face": [[0, 0], [0, 1]]}, {" ": [[0, 0], [1, 1]]}):
            with self.subTest(weights=weights):
                self.rejects("Expected named curves with at least two increasing nonnegative times",
                             layers=[{**curve, "weights": weights}])
        self.rejects("Weights must be in [0,1]", layers=[{**curve, "weights": {"face": [[0, 0], [1, 1.1]]}}])
        self.rejects("Unknown VRM bone role", vrma=[{"clip": "idle", "bones": {"helmet": "head"}}])
