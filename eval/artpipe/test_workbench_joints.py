"""Reversible exports and proven axes on small, static, named GLB assemblies."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from eval.artpipe import test_workbench_verify_edit as fixtures
from workbench.joints import main
from workbench.part_edit_scene import EditScene
from workbench.sight import from_glb, to_glb
from workbench.verify_edit import active_meshes


def tube(radius, z0, z1, *, inward=False, x=0, end_radius=None):
    angles = np.arange(12) * 2 * np.pi / 12
    xy = np.column_stack((x + radius * np.cos(angles), radius * np.sin(angles)))
    lo = np.column_stack((xy, np.full(len(xy), z0)))
    end = xy if end_radius is None else xy * (end_radius / radius)
    hi = np.column_stack((end, np.full(len(xy), z1)))
    triangles = []
    for i in range(len(xy)):
        j = (i + 1) % len(xy)
        for tri in ([lo[i], lo[j], hi[j]], [lo[i], hi[j], hi[i]]):
            triangles.append((tri[::-1] if inward else tri, fixtures.WHITE, None))
    return triangles


class JointTests(unittest.TestCase):
    model = fixtures.VerifyEditTests.model

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def order(self, operation, expected="pass", out="result", **values):
        path = self.root / "order.json"
        path.write_text(json.dumps({"version": 1, "operation": operation, "out": out, **values}))
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main([str(path)])
        report = json.loads(stdout.getvalue())
        self.assertEqual(expected, report["status"], report)
        self.assertEqual({"pass": 0, "fail": 1, "not checked": 2}[expected], code)
        return report

    def panels(self, *, rest=False):
        nodes = {"leaf": [(fixtures.LEFT, fixtures.WHITE, (67, 34, 78))],
                 "base": [(fixtures.RIGHT, fixtures.RED, None)]}
        if rest:
            nodes["other"] = [(fixtures.PATCH, fixtures.WHITE, None)]
        self.model("before.glb", nodes)

    def cylinders(self, *, bore_x=0, reverse=False):
        self.model("before.glb", {"pin": tube(3., 0., 10.),
                                  "base": tube(3.1, 2., 8., inward=not reverse, x=bore_x)})

    def witness(self):
        return {"pin": {"node": "pin", "first": 0, "count": 24},
                "bore": {"node": "base", "first": 0, "count": 24},
                "tolerance_mm": .002, "max_radial_play_mm": .2}

    def test_join_one_node_and_restore_exact_source_bytes(self):
        self.panels()
        original = (self.root / "before.glb").read_bytes()
        self.order("join", source="before.glb", parts=["base", "leaf"], name="one")
        joined = EditScene(self.root / "result/joined.glb")
        self.assertEqual(list(active_meshes(joined)), ["one"])
        self.assertEqual(len(joined.geometry(joined.find("one"))), 2)
        proof = json.loads((self.root / "result/verify-result.json").read_text())
        self.assertEqual(proof["checks"]["colour"]["matched_protected_triangles"], 2)
        self.order("restore", out="restore", bundle="result")
        self.assertEqual((self.root / "restore/restored.glb").read_bytes(), original)
        self.assertEqual((self.root / "before.glb").read_bytes(), original)

    def test_selected_join_retains_others_and_rejects_a_changed_bundle(self):
        self.panels(rest=True)
        self.order("join", source="before.glb", parts=["leaf", "base"], name="one")
        joined = self.root / "result/joined.glb"
        original = joined.read_bytes()
        self.assertEqual(set(active_meshes(EditScene(joined))), {"other", "one"})
        joined.write_bytes(original + b"change")
        report = self.order("restore", expected="fail", out="restore", bundle="result")
        self.assertIn("fingerprint", report["why"])
        self.assertFalse((self.root / "restore").exists())
        joined.write_bytes(original)
        archive = self.root / "result/original.glb"
        archive.write_bytes(archive.read_bytes() + b"change")
        self.order("restore", expected="fail", out="restore", bundle="result")

    def test_recover_uses_edited_primitives_and_keeps_material_ownership(self):
        self.panels()
        self.order("join", source="before.glb", parts=["leaf", "base"], name="one")
        bundle = self.root / "result"
        scene = EditScene(bundle / "joined.glb")
        joined = scene.nodes[scene.find("one")]
        leaf, base = scene.doc["meshes"][joined["mesh"]]["primitives"]
        paint = scene.doc["materials"][leaf["material"]]["pbrMetallicRoughness"]
        paint["baseColorFactor"] = [.125, .25, .5, 1.]
        coordinates = scene.read(base["attributes"]["POSITION"])
        coordinates[:, 0] += .004
        base["attributes"]["POSITION"] = scene.accessor(coordinates, bounds=True)
        scene.write(self.root / "changed.glb")
        self.order("recover", source="changed.glb", bundle="result", out="recover")
        separated = EditScene(self.root / "recover/recovered.glb")
        leaf_part, = separated.geometry(separated.find("leaf"))
        base_part, = separated.geometry(separated.find("base"))
        self.assertEqual(separated.doc["materials"][leaf_part.material]["pbrMetallicRoughness"]["baseColorFactor"],
                         [.125, .25, .5, 1.])
        np.testing.assert_allclose(base_part.points[0], np.array(fixtures.RIGHT) + [4, 0, 0], atol=1e-5)
        scene = EditScene(self.root / "changed.glb")
        scene.doc["materials"][0]["name"] = "renamed"
        scene.write(self.root / "lost-owner.glb")
        result = self.order("recover", expected="not checked", source="lost-owner.glb",
                            bundle="result", out="missing")
        self.assertIn("owner", result["why"])

    def test_accessor_values_survive_buffer_growth(self):
        self.panels()
        scene = EditScene(self.root / "before.glb")
        prim = scene.doc["meshes"][scene.nodes[scene.find("leaf")]["mesh"]]["primitives"][0]
        values = scene.read(prim["attributes"]["POSITION"])
        self.assertFalse(np.shares_memory(values, np.frombuffer(scene.buffer.data, dtype=np.uint8)))
        old = values.copy()
        for _ in range(4):
            scene.accessor(np.zeros((20000, 3)))
        np.testing.assert_array_equal(values, old)

    def test_recovery_refuses_a_missing_material_slot_even_if_each_part_is_present(self):
        self.model("before.glb", {"leaf": [(fixtures.LEFT, fixtures.WHITE, None),
                                           (fixtures.PATCH, fixtures.RED, None)],
                                  "base": [(fixtures.RIGHT, fixtures.RED, None)]})
        self.order("join", source="before.glb", parts=["leaf", "base"], name="one")
        scene = EditScene(self.root / "result/joined.glb")
        mesh = scene.doc["meshes"][0]
        prim = mesh["primitives"].pop(1)
        scene.doc["materials"][prim["material"]]["name"] = "edited in another application"
        index = scene.add_node("loose")
        scene.nodes[index]["mesh"] = len(scene.doc["meshes"])
        scene.doc["meshes"].append({"primitives": [prim]})
        scene.write(self.root / "loose.glb")
        result = self.order("recover", expected="not checked", source="loose.glb", bundle="result", out="recover")
        self.assertIn("missing", result["why"])

    def test_join_does_not_drop_a_camera_attached_to_a_mesh(self):
        self.panels()
        scene = EditScene(self.root / "before.glb")
        scene.doc["cameras"] = [{"type": "perspective", "perspective": {"yfov": .8, "znear": .01}}]
        scene.nodes[scene.find("leaf")]["camera"] = 0
        scene.write(self.root / "camera.glb")
        self.order("join", source="camera.glb", parts=["leaf", "base"], name="one")
        joined = EditScene(self.root / "result/joined.glb")
        self.assertEqual(joined.nodes[joined.find("leaf", mesh=False)]["camera"], 0)

    def test_join_with_different_node_transforms_verifies_world_coordinates(self):
        self.panels()
        scene = EditScene(self.root / "before.glb")
        scene.nodes[scene.find("base")]["translation"] = to_glb([20, 0, 0]).tolist()
        scene.write(self.root / "transformed.glb")
        self.order("join", source="transformed.glb", parts=["leaf", "base"], name="one")
        joined = EditScene(self.root / "result/joined.glb")
        xmax = max(b.points[..., 0].max() for b in joined.geometry(joined.find("one")))
        self.assertAlmostEqual(xmax, 32, places=5)

    def test_given_axis_reparents_moving_part_and_exports_both_groups(self):
        self.panels(rest=True)
        joint = {"name": "pivot", "at_mm": [1, 2, 3], "axis": [0, 1, 0]}
        result = self.order("separate", source="before.glb", moving=["leaf"], joint=joint)
        self.assertEqual(result["joint"]["source"], "given")
        assembly = EditScene(self.root / "result/assembly.glb")
        root = assembly.find("pivot", mesh=False)
        self.assertEqual(assembly.parent(assembly.find("leaf")), root)
        self.assertIsNone(assembly.parent(assembly.find("base")))
        world = assembly.world(root)
        np.testing.assert_allclose(from_glb(world[:3, 3]), [1, 2, 3], atol=1e-7)
        np.testing.assert_allclose(from_glb(world[:3, 2]) / 1000, [0, 1, 0], atol=1e-7)
        for side, expected in (("moving", {"leaf"}), ("fixed", {"base", "other"})):
            self.assertEqual(set(active_meshes(EditScene(self.root / f"result/{side}.glb"))), expected)
            proof = json.loads((self.root / f"result/verify-{side}-result.json").read_text())
            self.assertEqual(proof["status"], "pass")

    def test_paired_pin_and_bore_establish_the_axis_and_engagement(self):
        self.cylinders()
        result = self.order("separate", source="before.glb", moving=["pin"],
                            joint={"name": "hinge", "witness": self.witness()})
        joint = result["joint"]
        self.assertEqual(joint["source"], "mesh bands")
        np.testing.assert_allclose(joint["axis"], [0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(joint["at_mm"], [0, 0, 5], atol=1e-6)
        self.assertAlmostEqual(joint["engagement_mm"], 6., places=5)
        np.testing.assert_allclose(joint["radial_play_mm"], [.1, .1], atol=1e-6)

    def test_offset_reverse_wound_and_incomplete_witnesses_never_install_pivots(self):
        for x, reverse, count, reason in ((.04, False, 24, "common axis"),
                                          (0, True, 24, "inward bore"),
                                          (0, False, 20, "two closed boundary rings")):
            with self.subTest(x=x, reverse=reverse, count=count):
                self.cylinders(bore_x=x, reverse=reverse)
                witness = self.witness()
                witness["bore"]["count"] = count
                result = self.order("separate", expected="not checked", source="before.glb", moving=["pin"],
                                    joint={"name": "hinge", "witness": witness})
                self.assertIn(reason, result["why"])
                self.assertFalse((self.root / "result").exists())

    def test_mid_band_bulge_is_not_certified_from_two_round_rims(self):
        self.model("before.glb", {
            "pin": tube(3., 0., 40., end_radius=3.2) + tube(3.2, 40., 80., end_radius=3.),
            "base": tube(3.1, 2., 78., inward=True),
        })
        witness = self.witness()
        witness["pin"]["count"] = 48
        result = self.order("separate", expected="not checked", source="before.glb", moving=["pin"],
                            joint={"name": "hinge", "witness": witness})
        self.assertIn("radius", result["why"])
        self.model("before.glb", {
            "pin": tube(3., 0., 40.) + tube(3., 40., 80.),
            "base": tube(3.1, 2., 78., inward=True),
        })
        self.order("separate", source="before.glb", moving=["pin"],
                   joint={"name": "hinge", "witness": witness})

    def test_proposal_is_recorded_without_manipulating_the_scene(self):
        self.panels()
        proposal = {"at_mm": [0, 0, 1], "axis": [0, 0, 1]}
        result = self.order("separate", expected="not checked", source="before.glb", moving=["leaf"],
                            joint={"name": "pivot", "proposal": proposal})
        self.assertEqual(result["proposal"], proposal)
        self.assertFalse((self.root / "result").exists())


if __name__ == "__main__":
    unittest.main()
