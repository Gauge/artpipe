"""Transfer a procedural motion through BVH, FBX and GLB without network access."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import glbcheck
import main
import motions
import retarget_skin
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb


def channels(path):
    doc, blob, _ = glbcheck._parse_glb_container(path)
    anim, = doc["animations"]

    def data(index):
        return glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [blob])
    for ch in anim["channels"]:
        sampler = anim["samplers"][ch["sampler"]]
        node = doc["nodes"][ch["target"]["node"]]
        yield node.get("name"), ch["target"]["path"], data(sampler["input"]), data(sampler["output"])


class MotionTests(unittest.TestCase):
    def test_multipart_gate(self):
        # Three separate open panels. Each consists of two triangles with
        # duplicated vertices on their shared edge, like a glTF UV seam.
        points = [(x + u, v, 0) for x in (0, 2, 4)
                  for u, v in ((0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1))]
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            dest = Path(tmp)
            source, out = dest / "bound.glb", dest / "animated.glb"

            def write(path, split_skin=False):
                doc, blob = _minimal_triangle_doc_and_bin(
                    with_skin=True, with_animation=path == out, positions=np.ravel(points).tolist())
                # Two joints with identity bind transforms. Only the child moves.
                doc["nodes"][1]["children"] = [2]
                doc["nodes"].append({"name": "MovingJoint"})
                doc["skins"] = [{"joints": [1, 2], "skeleton": 1}]
                if path == out:
                    doc["animations"][0]["channels"][0]["target"]["node"] = 2
                if split_skin:
                    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
                    view = doc["accessors"][attrs["JOINTS_0"]]["bufferView"]
                    blob[doc["bufferViews"][view]["byteOffset"] + 3 * 4] = 1
                path.write_bytes(_pack_glb(doc, blob))

            def report():
                return json.loads((dest / "glbcheck.json").read_text())

            write(source)
            before = glbcheck.inspect_glb(source, require_skin=True, check_quality=False)
            write(out)
            retarget_skin.check_output(source, before, out, dest, False)
            self.assertTrue(report()["ok"])
            self.assertEqual(report()["retarget_topology"]["input"]["open_edges"], 12)
            self.assertEqual(report()["retarget_topology"]["delta"]["components"], 0)
            with self.assertRaisesRegex(ValueError, "MESH_TORN"):
                retarget_skin.check_output(source, before, out, dest, True)

            write(out, split_skin=True)
            with self.assertRaisesRegex(ValueError, "MESH_TORN"):
                retarget_skin.check_output(source, before, out, dest, False)
            result = report()["retarget_topology"]
            self.assertTrue(result["geometry_unchanged"])
            self.assertEqual(result["new_split_weight_groups"], 1)

            points[3] = (1.1, 0, 0)
            points[5] = (.1, 1, 0)
            write(out)
            with self.assertRaisesRegex(ValueError, "MESH_TORN"):
                retarget_skin.check_output(source, before, out, dest, False)
            self.assertFalse(report()["ok"])
            delta = report()["retarget_topology"]["delta"]
            self.assertEqual((delta["open_edges"], delta["components"]), (2, 1))

            # Closing a different panel must not hide the split in this one.
            points[9] = (3.1, 0, 0)
            points[11] = (2.1, 1, 0)
            points[3], points[5] = points[1], points[2]
            write(source)
            before = glbcheck.inspect_glb(source, require_skin=True, check_quality=False)
            with self.assertRaisesRegex(ValueError, "MESH_TORN"):
                retarget_skin.check_output(source, before, out, dest, False)
            result = report()["retarget_topology"]
            self.assertEqual(result["delta"]["open_edges"], 0)
            self.assertFalse(result["geometry_unchanged"])

    def test_split_edge_stays_closed_in_motion(self):
        # The triangles share a split edge (0, 1) / (4, 3). A third shell
        # only touches vertex 0 and must keep its independent rigid motion.
        pos = np.array([[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [0, -1],
                        [0, 0], [-1, 1], [-1, -1]])
        faces = np.arange(9).reshape(-1, 3)
        faces[1] = [4, 3, 5]
        joints = np.array([[0, 1]] * 3 + [[1, 2]] * 3 + [[2, 0]] * 3)
        weights = np.array([[.8, .2]] * 3 + [[.7, .3]] * 3 + [[1., 0.]] * 3)
        self.assertEqual(retarget_skin.reconcile(pos, faces, joints, weights), 2)
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
        offsets = np.array([[1, 0], [0, 1], [-1, 0]])
        moved = pos + (offsets[joints] * weights[:, :, None]).sum(axis=1)
        np.testing.assert_array_equal(moved[:2], moved[3:5])
        np.testing.assert_array_equal(moved[6], [-1, 0])
        self.assertEqual(retarget_skin.reconcile(pos, faces, joints, weights), 0)

    def test_contract(self):
        doc = {"goal": "retarget", "input": "$rig", "motion": "$clip"}
        slots = {}
        main.validate(doc, slots)
        self.assertEqual(slots, {"rig": ["glb"], "clip": ["bvh", "fbx", "glb"]})
        for opts in ({"library": "walk"}, {"trim": [3, 2]}, {"trim": [-1, 2]}, {"clip": 2},
                     {"auto_map": False}, {"bone_map": {"a": "z", "b": "z"}}, {"fps": 1.2},
                     {"root_motion": 0}, {"scale": 0}, {"loop": "yes"}, {"strict_topology": 1},
                     {"reference_pose": "last"}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                main.validate({**doc, **opts}, {})
        with self.assertRaisesRegex(ValueError, "library"):
            main.validate({"goal": "retarget", "input": "$rig", "library": "unknown"}, {})

    def test_no_arbitrary_fetch_or_overwrite(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            home = Path(tmp)
            self.assertEqual(motions.command(home, "show", "walk")["license"], "CC0-1.0")
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"invalid")) as urlopen:
                with self.assertRaises(ValueError):
                    motions.command(home, "fetch", "https://example.invalid/unlicensed")
                urlopen.assert_not_called()
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    motions.command(home, "fetch", "idle")
                self.assertEqual(urlopen.call_args.args[0], motions.SOURCE)
                path = motions.file(home)
                self.assertFalse(path.exists())
                path.write_bytes(b"existing")
                with self.assertRaises(ValueError):
                    motions.command(home, "fetch", "walk")
                self.assertEqual(path.read_bytes(), b"existing")


class RetargetChecks:
    """Run on the exact bound skeleton produced by the rig test session."""
    motion_cases = {
        "bvh": {"kind": "retarget", "motion": "source.bvh", "scale": .5,
                "fps": 8, "trim": [.25, .75], "bone_map": {"Chest": "spine"}},
        "loop": {"kind": "retarget", "motion": "bvh/animated.glb", "clip": "Motion", "fps": 16,
                 "loop": True, "root_motion": False, "reference_pose": "first"},
        "fbx": {"kind": "retarget", "motion": "source.fbx", "auto_map": False,
                "bone_map": {"Hips": "hips", "LeftArm": "upperarm.l"}},
    }

    def test_unnamed_skeleton(self):
        roles = json.loads((self.rigged.parent / "roles.json").read_text())
        self.assertEqual(len(roles), 16)
        for bone, role in roles.items():
            self.assertEqual(bone.replace(".", ""), role)

    def test_retarget_preserves_topology(self):
        # Even sub-pixel drift between coincident UV/normal splits opens seams.
        # Compare the actual vertices and indexed faces, not just their counts.
        def geometry(path):
            doc, blob, _ = glbcheck._parse_glb_container(path)

            def data(i):
                return glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"], [blob])

            return [(data(p["attributes"]["POSITION"]), data(p["indices"]))
                    for mesh in doc["meshes"] for p in mesh["primitives"]]

        original = geometry(self.rigged)
        for case in self.motion_cases:
            with self.subTest(case=case):
                result = geometry(self.dest / case / "animated.glb")
                self.assertEqual(len(original), len(result))
                for (verts, faces), (out_verts, out_faces) in zip(original, result):
                    np.testing.assert_array_equal(out_verts, verts)
                    np.testing.assert_array_equal(out_faces, faces)

    def test_bvh_scale_trim_and_glb_loop(self):
        path = self.dest / "bvh/animated.glb"
        info = json.loads((path.parent / "mapping.json").read_text())
        self.assertEqual(info["map"], {"Chest": "spine", "Hips": "hips", "LeftArm": "upperarm.l"})
        self.assertEqual(info["frames"], 5)
        self.assertAlmostEqual(info["displacement"][0], 1., places=4)
        values = {(name, kind): (times, v) for name, kind, times, v in channels(path)}
        times, trans = values["hips", "translation"]
        self.assertAlmostEqual(times[-1] - times[0], .5)
        self.assertAlmostEqual(trans[-1, 0] - trans[0, 0], 1., places=4)
        self.assertGreater(np.ptp(values["upperarm.l", "rotation"][1], axis=0).max(), .1)
        loop = self.dest / "loop/animated.glb"
        info = json.loads((loop.parent / "mapping.json").read_text())
        self.assertEqual(info["frames"], 9)
        self.assertEqual(info["displacement"], [0., 0., 0.])
        original, _, _ = glbcheck._parse_glb_container(self.rigged)
        rest = {n.get("name"): n.get("rotation", [0, 0, 0, 1]) for n in original["nodes"]}
        for name, kind, t, v in channels(loop):
            if kind == "rotation":
                self.assertAlmostEqual(abs(float(v[0] @ rest[name])), 1., places=5)
                self.assertAlmostEqual(abs(float(v[0] @ v[-1])), 1., places=5)
            else:
                np.testing.assert_allclose(v[0], v[-1], atol=1e-5)
            if name == "hips" and kind == "translation":
                self.assertLess(np.ptp(v[:, 0]), 1e-5)
                self.assertGreater(np.ptp(v[:, 1]), .01)

    def test_fbx_manual_only(self):
        path = self.dest / "fbx/animated.glb"
        report = glbcheck.inspect_glb(path, require_animation=True, require_skin=True)
        self.assertEqual(report["action_readiness"]["valid_animation_count"], 1)
        self.assertTrue(any(np.ptp(values, axis=0).max() > .1
                            for _, _, _, values in channels(path)))
        info = json.loads((path.parent / "mapping.json").read_text())
        self.assertEqual(len(info["map"]), 2)
