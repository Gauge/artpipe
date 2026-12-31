"""Small registered GLBs and sampled contacts without starting Blender."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contacts
import glb_animation
import glbcheck
import main
import morph_targets
import registry
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb


class CharacterTests(unittest.TestCase):
    def setUp(self):
        root = ROOT / "data/artpipe/tmp"
        root.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_registration(self):
        neutral, shape, result = (self.folder / f"{n}.glb" for n in ("body", "close", "out"))
        base = _pack_glb(*_minimal_triangle_doc_and_bin())
        neutral.write_bytes(base)
        doc, data = _minimal_triangle_doc_and_bin(positions=(0, 0, 0, .25, 0, 0, 0, 1, 0))
        shape.write_bytes(_pack_glb(doc, data))
        target = dict(name="Close", input=str(shape), pairs=[[0, 1]])
        row, = morph_targets.prepare(neutral, [target], result)
        self.assertEqual(row["pairs"][0]["neutral_m"], 1.)
        self.assertEqual(row["pairs"][0]["full_m"], .25)
        out, raw, _ = glbcheck._parse_glb_container(result)
        self.assertEqual(out["meshes"][0]["extras"]["targetNames"], ["Close"])
        prim = out["meshes"][0]["primitives"][0]
        delta = glbcheck._read_accessor_array(prim["targets"][0]["POSITION"], out["accessors"],
                                             out["bufferViews"], [raw])
        self.assertEqual(delta[1, 0], -.75)
        self.assertEqual(neutral.read_bytes(), base)
        index = glbcheck._read_accessor_array(prim["indices"], doc["accessors"], doc["bufferViews"], [data])
        index[1:] = [2, 1]
        shape.write_bytes(_pack_glb(doc, data))
        with self.assertRaisesRegex(ValueError, "triangle indices"):
            morph_targets.prepare(neutral, [target], result)

    def test_keep_bound_streams(self):
        neutral, shape, result = (self.folder / f"{n}.glb" for n in ("rig", "sculpt", "out"))
        doc, data = _minimal_triangle_doc_and_bin(with_skin=True)
        neutral.write_bytes(_pack_glb(doc, data))
        shape.write_bytes(_pack_glb(*_minimal_triangle_doc_and_bin()))
        morph_targets.prepare(neutral, [dict(name="Key", input=shape)], result)
        out, raw, _ = glbcheck._parse_glb_container(result)
        self.assertEqual(raw[:len(data)], data)
        self.assertEqual(doc["skins"], out["skins"])
        prim = doc["meshes"][0]["primitives"][0]
        self.assertEqual(out["meshes"][0]["primitives"][0]["indices"], prim["indices"])
        self.assertEqual(out["meshes"][0]["primitives"][0]["attributes"], prim["attributes"])
        main.validate(dict(steps=[dict(kind="rig", id="base", input="$source", skeleton="humanoid"),
                                  dict(kind="rig", id="face", input="@base", skeleton="existing",
                                       morph_targets=[dict(name="Close", input="$expression")])]), slots={})
        with self.assertRaisesRegex(ValueError, "existing"):
            main.validate(dict(goal="rig", input="$source", skeleton="existing"), slots={})

    def test_options(self):
        slots = {}
        target = dict(name="Close", input="$expression")
        rig = dict(goal="rig", input="$body", skinning="island", morph_targets=[target])
        main.validate(rig, slots=slots)
        self.assertEqual(slots["expression"], ["glb"])
        for entry in [dict(target, pairs=[[-1, 2]]), dict(target, pairs=[[1]]), dict(target, other=True)]:
            with self.assertRaises(ValueError):
                main.validate(dict(rig, morph_targets=[entry]), slots={})
        with self.assertRaises(ValueError):
            main.validate(dict(rig, morph_targets=[target, target]), slots={})
        hold = dict(start=1, end=2, joint="foot")
        for windows in [[dict(hold, target=[0, 1])], [dict(hold, end=0)], [dict(hold, blend=-1)],
                        [dict(hold, start=True)], [hold, dict(hold, start=3, end=5, blend=1)]]:
            with self.assertRaises(ValueError):
                main.validate(dict(goal="retarget", input="$rig", library="walk", contacts=windows), slots={})
            with self.assertRaises(ValueError):
                registry.validate(registry.normalize(dict(kind="mocap", contacts=windows)))
        with self.assertRaises(ValueError):
            registry.validate(registry.normalize(dict(kind="charfit", transfer_morphs=["A", "A"])))

    def test_vertical_reach_and_conflict(self):
        # A horizontal two-unit reach at full extension needs an exact vertical shift.
        local = {i: np.tile(np.eye(4), (2, 1, 1)) for i in range(4)}
        for i in (2, 3):
            local[i][:, 1, 3] = -1
        chain = (1, 2, 3)
        window = dict(start=0, end=1, target=[2, .3, 0])
        args = local, {1: 0, 2: 1, 3: 2}, range(4), 0
        report, _ = contacts.fit(*args, [(chain, window)], False)
        np.testing.assert_allclose(report["root_offsets_m"][0], [0, .3, 0], atol=1e-7)
        self.assertLess(report["windows"][0]["after"]["max_error_m"], 1e-7)
        # A farther mark cannot be met without horizontal travel.
        report, _ = contacts.fit(*args, [(chain, dict(window, target=[3, .3, 0]))], False)
        self.assertAlmostEqual(report["windows"][0]["after"]["max_error_m"], 1.)

    def test_baked_contact(self):
        path = self.folder / "bound.glb"
        doc, data = _minimal_triangle_doc_and_bin(with_skin=True)
        doc["nodes"][1].update(name="hips", children=[2])
        doc["nodes"].extend([dict(name="thigh", children=[3]),
                             dict(name="knee", children=[4], translation=[0, -1, 0]),
                             dict(name="foot", translation=[0, -1, 0])])
        doc["skins"][0]["joints"] = [1, 2, 3, 4]
        path.write_bytes(_pack_glb(doc, data))
        buffer = glb_animation.binary_buffer(path, doc)
        action = dict(name="Test", channels=[], samplers=[])
        doc["animations"] = [action]
        glb_animation.append_tracks(buffer, doc, action, 10,
                                    {(1, "translation"): [[i*.1, 0, 0] for i in range(6)]})
        buffer.write(path, doc)
        hold = dict(start=1, end=3, joint="foot", blend=1)
        report, _ = contacts.repair(path, dict(fps=10, contacts=[hold]), "Test", "hips", 6)
        row, = report["windows"]
        self.assertGreater(row["before"]["max_slip_m"], .09)
        self.assertLess(row["after"]["max_error_m"], 1e-6)
        self.assertGreater(np.linalg.norm(report["root_offsets_m"][3]), 0)
        out, raw, _ = glbcheck._parse_glb_container(path)
        local = contacts.samples(out, raw, out["animations"][0], np.arange(6)/10, range(1, 5))
        world = local[1] @ local[2] @ local[3] @ local[4]
        for t in (1, 2, 3):
            np.testing.assert_allclose(world[t, :3, 3], [.1, -2, 0], atol=1e-6)
            np.testing.assert_allclose(world[t, :3, :3], np.eye(3), atol=1e-6)
        np.testing.assert_allclose(world[5, :3, 3], [.5, -2, 0], atol=1e-6)
        self.assertEqual(len(out["animations"][0]["channels"]), 4)
        with self.assertRaisesRegex(ValueError, "last sample"):
            contacts.repair(path, dict(fps=10, contacts=[dict(hold, end=6)]), "Test", "hips", 6)
