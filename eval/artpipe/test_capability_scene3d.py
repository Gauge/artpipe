import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import glbcheck
import spatial
from capabilities.scene3d import plan, run


def slab(path, size, colour=(1, 0, 0, 1), clip=False):
    """An axis-aligned box from the origin to size, with a named material."""
    x, y, z = size
    points = np.array([[a, b, c] for a in (0, x) for b in (0, y) for c in (0, z)], "<f4")
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    index = np.array([i for a, b, c, d in faces for i in (a, b, c, a, c, d)], "<u2")
    buffer = spatial.GLBuffer()
    rows = [(points, "VEC3", 5126), (index, "SCALAR", 5123)]
    if clip:
        rows += [(np.array([0, 1], "<f4"), "SCALAR", 5126), (np.array([[0, 0, 0], [0, 1, 0]], "<f4"), "VEC3", 5126)]
    doc = dict(asset={"version": "2.0"}, scene=0, scenes=[{"nodes": [0]}], nodes=[{"mesh": 0, "name": "Body"}],
               materials=[{"name": path.stem, "pbrMetallicRoughness": {"baseColorFactor": list(colour)}}],
               meshes=[{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
               accessors=[dict(bufferView=buffer.append(v.tobytes()), componentType=c, count=len(v), type=t,
                               min=np.atleast_1d(v.min(0)).tolist(), max=np.atleast_1d(v.max(0)).tolist())
                          for v, t, c in rows])
    if clip:
        doc["animations"] = [{"name": "Hop", "samplers": [{"input": 2, "output": 3}],
                              "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]}]
    buffer.write(path, doc)
    return path


def rigged(path, size, scale):
    """The slab on two bones below an armature with its own scale, as animal packs have it. The upper half hangs on the second bone."""
    slab(path, size)
    doc, blob, _ = glbcheck._parse_glb_container(path)
    buffer = spatial.GLBuffer()
    buffer.data, buffer.views = bytearray(blob), doc["bufferViews"]
    binds = np.tile(np.eye(4, dtype="<f4"), (2, 1, 1))
    binds[1, 3, 1] = -size[1]  # glTF stores columns: the second bone sits at the top
    upper = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])[:, 1]
    for name, data, kind, number in (("JOINTS_0", np.column_stack((upper, *[upper * 0] * 3)).astype("u1"), "VEC4", 5121),
                                     ("WEIGHTS_0", np.tile(np.array([255, 0, 0, 0], "u1"), (8, 1)), "VEC4", 5121),
                                     ("", binds, "MAT4", 5126)):
        if name:
            doc["meshes"][0]["primitives"][0]["attributes"][name] = len(doc["accessors"])
        doc["accessors"].append(dict(bufferView=buffer.append(data.tobytes()), componentType=number, count=len(data), type=kind))
        if name == "WEIGHTS_0":
            doc["accessors"][-1]["normalized"] = True
    doc["nodes"] = [{"mesh": 0, "skin": 0, "name": "Body", "scale": [7, 7, 7]},
                    {"name": "Armature", "scale": [scale] * 3, "children": [2]},
                    {"name": "low", "children": [3]}, {"name": "high", "translation": [0, size[1], 0]}]
    doc["skins"] = [{"joints": [2, 3], "inverseBindMatrices": len(doc["accessors"]) - 1}]
    doc["scenes"] = [{"nodes": [0, 1]}]
    buffer.write(path, doc)
    return path


class Scene3dTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.table = slab(self.root / "table.glb", (2, 1, 2))
        self.jug = slab(self.root / "jug.glb", (.2, .4, .2), clip=True)

    def build(self, place=(), **fields):
        step = dict(models=[self.table, self.jug], place=list(place), gap=.2, ground_color="#8A8A84", **fields)
        plan.validate(step)
        out = run.run(step, self.root, Path, None)
        return spatial.glb_info(out), json.loads((self.root / "scene.json").read_text())

    def test_a_rig_with_its_own_scale_gets_the_asked_height(self):
        self.jug = rigged(self.root / "horse.glb", (.2, .4, .2), 100)
        _, report = self.build([{"model": 0, "at": [0, 0], "name": "table"}, {"model": 1, "at": [0, 0], "height": .5, "on": "table"}])
        horse = report["objects"][1]
        self.assertAlmostEqual(horse["scale"], .5 / 40, places=6)
        np.testing.assert_allclose(np.ptp(horse["box_m"], axis=0), [.25, .5, .25], atol=1e-6)
        self.assertAlmostEqual(horse["box_m"][0][1], 1)

    def test_row_stands_side_by_side_without_overlap(self):
        doc, report = self.build()
        a, b = (r["box_m"] for r in report["objects"])
        self.assertEqual((a[0][1], b[0][1]), (0, 0))
        self.assertAlmostEqual(b[0][0] - a[1][0], .4)
        self.assertAlmostEqual(a[0][0], -b[1][0])
        self.assertEqual(report["overlapping_boxes"], [])
        self.assertEqual([m["name"] for m in doc["materials"]], ["table", "jug"])

    def test_object_stands_on_another_at_the_asked_height(self):
        doc, report = self.build([{"model": 0, "name": "table"},
                                  {"model": 1, "at": [.5, .5], "height": .8, "turn": 90, "on": "table", "name": "jug"},
                                  {"model": 1, "at": [3, 2, 0], "name": "spare"}], ground=10)
        low, high = report["objects"][1]["box_m"]
        np.testing.assert_allclose([low, high], [[.3, 1, .3], [.7, 1.8, .7]], atol=1e-6)
        self.assertEqual(report["objects"][2]["box_m"][0][1], 2)
        self.assertEqual(report["clips"], ["jug: Hop", "spare: Hop"])
        # A model placed twice shares its mesh, and each clip moves its own copy.
        targets = [a["channels"][0]["target"]["node"] for a in doc["animations"]]
        self.assertEqual({doc["nodes"][t]["mesh"] for t in targets}, {1})
        self.assertEqual(len(set(targets)), 2)
        self.assertEqual(doc["materials"][-1]["name"], "Ground")
        inspected, errors = glbcheck._inspect(self.root / "scene.glb", allow_open=True, check_quality=False)
        self.assertEqual(errors, [])
        np.testing.assert_allclose(inspected["bounds"]["size"], [10, 2.4, 10], atol=1e-5)

    def test_beside_the_support_is_refused_with_its_box(self):
        with self.assertRaisesRegex(ValueError, "beside table. Its box is"):
            self.build([{"model": 0, "name": "table"}, {"model": 1, "at": [5, 0], "on": "table"}])

    def test_texture_indices_move_but_strengths_do_not(self):
        material = {"normalTexture": {"index": 0, "scale": 2, "texCoord": 1},
                    "extensions": {"KHR_materials_clearcoat": {"clearcoatTexture": {"index": 1}, "clearcoatFactor": 1}}}
        run.shift(material, {"textures": 5, "bufferViews": 9})
        self.assertEqual(material["normalTexture"], {"index": 5, "scale": 2, "texCoord": 1})
        self.assertEqual(material["extensions"]["KHR_materials_clearcoat"],
                         {"clearcoatTexture": {"index": 6}, "clearcoatFactor": 1})

    def test_index_lists_it_cannot_move_are_refused(self):
        doc, blob, _ = glbcheck._parse_glb_container(self.jug)
        doc["extensionsUsed"] = ["EXT_mesh_gpu_instancing"]
        buffer = spatial.GLBuffer()
        buffer.data.extend(blob)
        buffer.views.extend(doc["bufferViews"])
        buffer.write(self.root / "many.glb", doc)
        step = {"models": [str(self.root / "many.glb")], "place": [], "gap": .2}
        with self.assertRaisesRegex(ValueError, "EXT_mesh_gpu_instancing. Run meshimport"):
            run.run(step, self.root, Path, None)

    def test_plan_refuses_bad_placements(self):
        for place, message in (([{"model": 2}], "must be 0 to 1"), ([{"model": 0, "at": [1]}], r"needs \[x, z\]"),
                               ([{"model": 0, "scale": 1, "height": 1}], "not both"),
                               ([{"model": 0, "scale": 0}], "above zero"),
                               ([{"model": 0, "on": "table"}], "earlier object"),
                               ([{"model": 0, "name": "a"}, {"model": 1, "name": "a"}], "its own name")):
            with self.assertRaisesRegex(ValueError, message):
                self.build(place)


if __name__ == "__main__":
    unittest.main()
