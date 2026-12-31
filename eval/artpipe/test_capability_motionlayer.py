"""Offline clip and part-edit invariants on small GLBs. No Blender needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capabilities.motionlayer import edit, run
from face_fixture import face
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb
import glb_animation as animation
import glbcheck
import contacts
import registry
import spatial
import vrm


def rig(path):
    doc, blob = _minimal_triangle_doc_and_bin(with_skin=True, positions=(
        0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 2, 1, 0))
    del doc["skins"][0]["inverseBindMatrices"]
    doc["nodes"][1].update(name="hips", translation=[0, 1, 0])
    names = {"hips": 1}
    for role, parent in vrm.PARENTS.items():
        if not parent:
            continue
        names[role] = len(doc["nodes"])
        doc["nodes"][names[parent]].setdefault("children", []).append(names[role])
        doc["nodes"].append(dict(name=role, translation=[0, .1, 0]))
    for name, parent in [("strand", "head"), ("link", "strand"), ("tip", "link")]:
        names[name] = len(doc["nodes"])
        doc["nodes"][names[parent]].setdefault("children", []).append(names[name])
        doc["nodes"].append(dict(name=name, translation=[0, -.1, 0]))
    doc["skins"][0]["joints"] = list(names.values())[:-1]
    path.write_bytes(_pack_glb(doc, blob))
    return names


class LayerTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.src = self.folder / "rig.glb"
        self.names = rig(self.src)
        self.turn = dict(name="Turn", rotations={"head": [[0, 0, 0, 0], [.5, 0, 30, 0], [1, 0, 0, 0]]})

    def apply(self, src, index=1, **opts):
        folder = self.folder / str(index)
        folder.mkdir()
        step = dict(kind="motionlayer", input=str(src), **opts)
        registry.validate(step)
        return run.run(registry.normalize(step), folder, Path, None)

    def test_spring_and_body_roundtrip(self):
        spring = dict(joints=["strand", "link", "tip"], stiffness=2, drag=.5, gravity=[.15, -.3, 0],
                      spheres=[dict(joint="spine", radius=.05)])
        body = dict(name="Shift", translations={"hips": [[0, 0, 0, 0], [.5, .1, 0, 0], [1, 0, 0, 0]]})
        follow = dict(name="Loose", driver="Shift", springs=[spring], settle=.7)
        output = self.apply(self.src, layers=[body, self.turn, follow], vrma=[dict(clip="Shift"), dict(clip="Turn")])
        doc = spatial.glb_info(output)
        vrma = spatial.glb_info(output.with_name("clip1.vrma"))
        self.assertFalse({"skins", "meshes"} & vrma.keys())
        self.assertEqual(vrma["animations"][0]["name"], "Shift")
        self.assertEqual(len(doc["animations"][-1]["channels"]), 2)
        report = json.loads(output.with_name("layers.json").read_text())
        first, last = report["layers"][-1]["springs"]
        self.assertGreater(first["peak_deg"], 0)
        self.assertLess(last["final_deg"], last["peak_deg"])
        payload = json.loads(output.with_name("springs.json").read_text())
        live = output.with_name("spring.glb")
        rest = output.with_name("rest.vrm")
        self.assertEqual(len(spatial.glb_info(live)["animations"]), 2)
        vrm.export(live, rest, dict(name="Fixture", authors=["Artpipe"], licenseUrl=vrm.LICENSE))
        self.assertEqual(vrm.read(rest)[0]["extensions"]["VRMC_springBone"], payload)
        self.assertEqual(payload["springs"][0]["joints"][-1]["node"], self.names["tip"])
        self.assertEqual(payload["colliders"][0]["node"], self.names["spine"])
        self.assertEqual([a["name"] for a in doc["animations"]], ["Shift", "Turn", "Loose"])
        with self.assertRaisesRegex(ValueError, "Unsupported VRMA"):
            self.apply(output, 2, vrma=[dict(clip="Loose")])
        extracted = self.apply(output, 3, vrma=[dict(clip="Turn")])
        self.assertEqual(output.read_bytes(), extracted.read_bytes())

    def test_release_keeps_stance_and_unselected_frames(self):
        from scipy.spatial.transform import Rotation

        local = {i: np.tile(np.eye(4), (7, 1, 1)) for i in range(4)}
        for i in (2, 3):
            local[i][:, 1, 3] = -.4
        local[3][4:, :3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        raw = local[3].copy()
        window = dict(joint="foot", start=1, end=2, blend=3)
        result, _ = contacts.fit(local, {1: 0, 2: 1, 3: 2}, list(local), 0, [((1, 2, 3), window)], False)
        row, = result["windows"]
        self.assertLess(row["after"]["peak_rotation_step_deg"], row["before"]["peak_rotation_step_deg"])
        self.assertLess(row["after"]["max_slip_m"], 1e-9)
        np.testing.assert_allclose(local[3][[0, 1, 2, 6]], raw[[0, 1, 2, 6]], atol=1e-9)

    def test_retime_and_swap_preserve_existing_data(self):
        body = dict(name="Move", rotations={"spine": self.turn["rotations"]["head"],
                                            "head": self.turn["rotations"]["head"]})
        first = self.apply(self.src, layers=[self.turn, body, dict(body, name="Other")])
        row = dict(clip="Move", joints=["head"], keys=[[.2, .2], [.51, .4], [.8, .8]])
        second = self.apply(first, 2, retime=[row], layers=[dict(name="Turn", rotations={"spine": [[0]*4, [2]*4]})])
        before, raw, _ = glbcheck._parse_glb_container(first)
        after, blob, _ = glbcheck._parse_glb_container(second)
        self.assertTrue(blob.startswith(raw))
        self.assertEqual(before["animations"][2], after["animations"][2])
        self.assertEqual(before["animations"][1]["samplers"][0], after["animations"][1]["samplers"][0])
        self.assertNotEqual(before["animations"][0], after["animations"][0])
        self.assertEqual(after["animations"][0]["channels"][0]["target"]["node"], self.names["spine"])
        buf = animation.binary_buffer(second, after)
        times = edit.read(after, buf, after["animations"][1]["samplers"][1]["input"])
        self.assertEqual(len(times), 32)
        self.assertTrue(np.all(np.diff(times) > 0))
        self.assertAlmostEqual(times[16], .4)

    def test_face_only_and_shell_selection(self):
        path = self.folder / "head.glb"
        face(path)
        blink = dict(name="Close", weights={"Blink": [[0, 0], [.064, 1], [.2, 0]]})
        out = self.apply(path, layers=[blink], vrma=[dict(clip="Close", expressions={"Blink": "blink"})])
        model = spatial.glb_info(out.with_name("clip1.vrma"))
        self.assertEqual(model["extensions"]["VRMC_vrm_animation"]["expressions"],
                         {"preset": {"blink": {"node": 0}}})
        self.assertEqual(model["animations"][0]["channels"][0]["target"]["path"], "translation")
        panel = dict(node="MeshNode_0", primitive=0, vertices=[3], joint="head")
        out = self.apply(self.src, 2, attachments=[panel])
        doc = spatial.glb_info(out)
        attr = doc["meshes"][0]["primitives"][0]["attributes"]
        joints = edit.read(doc, animation.binary_buffer(out, doc), attr["JOINTS_0"])
        np.testing.assert_array_equal(joints[:, 0], [0]*3 + [self.names["head"]-1]*3)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.apply(self.src, 3, attachments=[panel, dict(panel, vertices=[5])])

    def test_invalid(self):
        for opts in [{}, dict(layers=[self.turn, self.turn]),
                     dict(layers=[dict(name="x", weights={"x": [[0, 2], [1, 0]]})]),
                     dict(layers=[dict(name="x", driver="x", springs=[dict(joints=["a", "b"])])]),
                     dict(retime=[dict(clip="x", joints=["y"], keys=[[0, 0], [.5, 2], [1, 1]])])]:
            with self.assertRaises(ValueError):
                registry.validate(dict(kind="motionlayer", **opts))


class EditTests(unittest.TestCase):
    """edit.py invariants on hand-built clips and buffers; run() covers the pipeline."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.src = self.folder / "rig.glb"
        self.names = rig(self.src)

    def clip_case(self, joint="hips", path="translation", times=(0., 1.), values=None,
                   interpolation=None):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        action = animation.add_clip(doc, "Rate")
        if values is None:
            values = np.zeros((len(times), 4 if path == "rotation" else 3))
        animation.append_tracks(buf, doc, action, 1, {(self.names[joint], path): values},
                                np.asarray(times, dtype="<f4"))
        if interpolation:
            action["samplers"][0]["interpolation"] = interpolation
        return doc, buf, action

    def retimed_input(self, doc, buf, action):
        sampler = action["samplers"][action["channels"][0]["sampler"]]
        return edit.read(doc, buf, sampler["input"])

    def test_joint_lookup_resolves_skin_joint_names(self):
        doc = animation.self_contained(self.src)
        self.assertEqual(edit.joint(doc, "hips"), self.names["hips"])
        with self.assertRaisesRegex(ValueError, "Missing or ambiguous joint"):
            edit.joint(doc, "tail")

    def test_read_refuses_sparse_accessors(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        doc["accessors"].append(dict(doc["accessors"][0], sparse={"count": 1}))
        with self.assertRaisesRegex(ValueError, "Expand sparse"):
            edit.read(doc, buf, len(doc["accessors"]) - 1)

    def test_read_refuses_accessors_without_data(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        doc["accessors"].append(dict(componentType=5126, count=3, type="VEC3"))
        with self.assertRaisesRegex(ValueError, "Expected dense embedded data"):
            edit.read(doc, buf, len(doc["accessors"]) - 1)

    def test_retime_rejects_knots_that_collapse_on_the_float32_clock(self):
        doc, buf, _ = self.clip_case()
        with self.assertRaisesRegex(ValueError, "Retime knots collapse"):
            edit.retime(doc, buf, dict(clip="Rate", joints=["hips"],
                                       keys=[[0, 0], [.1, .5], [.1 + 1e-9, .7], [1, 1]]))

    def test_retime_leaves_morph_weight_tracks_alone(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        action = animation.add_clip(doc, "Morph")
        action["channels"] = [dict(sampler=0, target=dict(node=self.names["hips"], path="weights"))]
        action["samplers"] = [dict(
            input=animation.accessor(buf, doc, np.array([0., 1.], dtype="<f4"), "SCALAR", bounds=True),
            output=animation.accessor(buf, doc, np.zeros(2, dtype="<f4"), "SCALAR"))]
        with self.assertRaisesRegex(ValueError, "Each retimed joint needs a TRS channel"):
            edit.retime(doc, buf, dict(clip="Morph", joints=["hips"], keys=[[0, 0], [.5, .5], [1, 1]]))

    def test_retime_rejects_samplers_without_linear_or_step(self):
        doc, buf, _ = self.clip_case(interpolation="CUBICSPLINE")
        with self.assertRaisesRegex(ValueError, "LINEAR or STEP"):
            edit.retime(doc, buf, dict(clip="Rate", joints=["hips"], keys=[[0, 0], [.5, .5], [1, 1]]))

    def test_retime_merges_knots_from_every_segment(self):
        doc, buf, action = self.clip_case(times=(0., .5, 1.))
        edit.retime(doc, buf, dict(clip="Rate", joints=["hips"],
                                   keys=[[0, 0], [.25, .25], [.75, .75], [1, 1]]))
        np.testing.assert_allclose(self.retimed_input(doc, buf, action), [0., .25, .5, .75, 1.])

    def test_retime_interpolates_values_between_keys(self):
        doc, buf, action = self.clip_case(times=(0., .7, 1.))
        edit.retime(doc, buf, dict(clip="Rate", joints=["hips"], keys=[[0, 0], [.5, .9], [1, 1]]))
        np.testing.assert_allclose(self.retimed_input(doc, buf, action), [0., .9, .94, 1.], atol=1e-5)

    def test_retime_refuses_collapsed_step_samples(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        action = animation.add_clip(doc, "Rate")
        action["channels"] = [dict(sampler=0, target=dict(node=self.names["hips"], path="translation"))]
        action["samplers"] = [dict(
            input=animation.accessor(buf, doc, np.array([0., 1., 1., 2.], dtype="<f4"), "SCALAR", bounds=True),
            output=animation.accessor(buf, doc, np.zeros((4, 3), dtype="<f4"), "VEC3"),
            interpolation="STEP")]
        with self.assertRaisesRegex(ValueError, "collapsed adjacent"):
            edit.retime(doc, buf, dict(clip="Rate", joints=["hips"], keys=[[0, 0], [.5, .5], [1, 1]]))

    def test_retime_rotates_with_slerp_not_component_averages(self):
        yaw = [0., np.sin(np.pi / 4), 0., np.cos(np.pi / 4)]
        doc, buf, action = self.clip_case(path="rotation", values=np.array([[0., 0., 0., 1.], yaw]))
        edit.retime(doc, buf, dict(clip="Rate", joints=["hips"], keys=[[0, 0], [.5, .5], [1, 1]]))
        sampler = action["samplers"][action["channels"][0]["sampler"]]
        output = edit.read(doc, buf, sampler["output"])
        mid = [0., np.sin(np.pi / 8), 0., np.cos(np.pi / 8)]
        np.testing.assert_allclose(output, [[0., 0., 0., 1.], mid, yaw], atol=1e-6)

    def test_retime_translation_samplers_stay_vec3(self):
        doc, buf, action = self.clip_case(values=np.array([[0., 0., 0.], [1., 0., 0.]]))
        edit.retime(doc, buf, dict(clip="Rate", joints=["hips"], keys=[[0, 0], [.5, .5], [1, 1]]))
        sampler = action["samplers"][action["channels"][0]["sampler"]]
        self.assertEqual(doc["accessors"][sampler["output"]]["type"], "VEC3")
        np.testing.assert_allclose(edit.read(doc, buf, sampler["output"]),
                                   [[0., 0., 0.], [.5, 0., 0.], [1., 0., 0.]])

    def test_retime_gives_shared_samplers_a_private_copy(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        action = animation.add_clip(doc, "Shared")
        animation.append_tracks(buf, doc, action, 1,
                                {(self.names["hips"], "translation"): np.zeros((2, 3)),
                                 (self.names["spine"], "translation"): np.zeros((2, 3))},
                                np.array([0., 1.], dtype="<f4"))
        action["channels"][1]["sampler"] = 0
        edit.retime(doc, buf, dict(clip="Shared", joints=["hips"], keys=[[0, 0], [.5, .5], [1, 1]]))
        np.testing.assert_allclose(self.retimed_input(doc, buf, action), [0., .5, 1.])

    def test_retime_needs_a_trs_channel_per_joint(self):
        doc, buf, _ = self.clip_case()
        with self.assertRaisesRegex(ValueError, "Each retimed joint needs a TRS channel"):
            edit.retime(doc, buf, dict(clip="Rate", joints=["spine"], keys=[[0, 0], [.5, .5], [1, 1]]))

    def test_attach_rejects_mesh_nodes_that_are_not_one_skinned_mesh(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        doc["nodes"].append(dict(name="Plain", mesh=0, translation=[0, 0, 0]))
        with self.assertRaisesRegex(ValueError, "Expected one skinned mesh node"):
            edit.attach(doc, buf, [dict(node="Plain", primitive=0, vertices=[0], joint="hips")])

    def test_attach_rejects_non_triangle_primitives(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        row = dict(node="MeshNode_0", primitive=0, vertices=[0], joint="hips")
        with self.assertRaisesRegex(ValueError, "triangle primitive"):
            edit.attach(doc, buf, [dict(row, primitive=1)])
        doc["meshes"][0]["primitives"][0]["mode"] = 0
        with self.assertRaisesRegex(ValueError, "triangle primitive"):
            edit.attach(doc, buf, [row])

    def test_attach_treats_a_modeless_primitive_as_triangles(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        del doc["meshes"][0]["primitives"][0]["mode"]
        report = edit.attach(doc, buf, [dict(node="MeshNode_0", primitive=0, vertices=[0], joint="hips")])
        self.assertEqual(report[0]["count"], 3)

    def test_attach_needs_skin_weights_on_the_primitive(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        del doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"]
        with self.assertRaisesRegex(ValueError, "needs skin weights"):
            edit.attach(doc, buf, [dict(node="MeshNode_0", primitive=0, vertices=[0], joint="hips")])

    def test_attach_follows_the_index_buffer(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        order = np.array([0, 2, 4, 1, 3, 5], dtype="<u2")
        view = buf.append(order.tobytes(), 34963)
        doc["accessors"].append(dict(bufferView=view, componentType=5123, count=6, type="SCALAR"))
        doc["meshes"][0]["primitives"][0]["indices"] = len(doc["accessors"]) - 1
        report = edit.attach(doc, buf, [dict(node="MeshNode_0", primitive=0, vertices=[0], joint="head")])
        self.assertEqual(report[0]["count"], 3)
        joints = edit.read(doc, buf, doc["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"])
        np.testing.assert_array_equal(joints[:, 0],
                                      [self.names["head"] - 1, 0, self.names["head"] - 1, 0,
                                       self.names["head"] - 1, 0])

    def test_attach_rejects_vertices_outside_the_primitive(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        with self.assertRaisesRegex(ValueError, "outside primitive"):
            edit.attach(doc, buf, [dict(node="MeshNode_0", primitive=0, vertices=[99], joint="hips")])

    def test_attach_joins_seam_copies_into_one_shell(self):
        doc = animation.self_contained(self.src)
        buf = animation.binary_buffer(self.src, doc)
        pos = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 0), (.5, -1, 0)], dtype="<f4")
        view = buf.append(pos.tobytes(), 34962)
        doc["accessors"].append(dict(bufferView=view, componentType=5126, count=6, type="VEC3"))
        doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"] = len(doc["accessors"]) - 1
        report = edit.attach(doc, buf, [dict(node="MeshNode_0", primitive=0, vertices=[0], joint="hips")])
        self.assertEqual(report[0]["count"], 6)
