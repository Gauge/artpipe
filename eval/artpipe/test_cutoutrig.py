import json
import sys
import tempfile
from PIL import Image
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.cutoutrig import run


class RigTests(unittest.TestCase):
    def test_rig_light_export(self):
        import animexport
        import litsprite
        import registry
        import sprites
        from capabilities.litscene.run import _card

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("rig", "lit", "sheet", "out"):
                (root / name).mkdir()
            image = Image.new("RGBA", (20, 16))
            image.paste("orange", (3, 2, 14, 12))
            image.save(root / "part.png")
            samples = [dict(x=.2, y=.5), None, dict(x=.4, y=.5, visible=False), None]
            step = registry.normalize(dict(
                kind="cutoutrig", images=["part.png"], layers={"base": {"image": 0}},
                bones={"body": {"pivot": [6, 12]}}, parts={"body": {"bone": "body", "layer": "base"}},
                facings={"front": {"order": ["body"]}}, count=4, fps=8,
                pivot=[.3, .75], height=.5, sockets={"lamp": samples}))
            registry.validate(step)
            path = run.run(step, root/"rig", root.joinpath, None)
            prov = dict(kind="cutoutrig", seed=1, code_sha256="a"*64, inputs=[], models=[])
            record = run.asset(step, path, prov)
            self.assertEqual((record["pivot"], record["pixels_per_unit"]), ([.3, .75], 20))
            package = path.with_name("25d.json")
            package.write_text(json.dumps(record))
            for options in ({}, {"height": .94}):
                card = _card(dict(options, yaw=0), package, root, root.joinpath)
                self.assertAlmostEqual(card["height"], options.get("height", .5))
                self.assertEqual(card["bottom"], 0)
                self.assertAlmostEqual(card["left"], -3*card["height"]/10)

            lit = litsprite.litsprite(dict(input="rig/frames", method="bevel"), root/"lit", root.joinpath, None)
            playback = json.loads(lit.read_text())["playback"]
            self.assertEqual(playback["sockets"]["lamp"], samples)
            self.assertEqual(playback["fps"], 8)
            sprites._atlas(dict(input="lit/albedo", preview=False), root/"sheet", root.joinpath)
            out = animexport.animexport(dict(input="sheet/atlas.json"), root/"out", root.joinpath, None)
            doc = json.loads(out.read_text())
            self.assertEqual((doc["pixels_per_unit"], doc["fps"]), (20, 8))
            self.assertEqual(doc["sockets"]["lamp"], samples)
            self.assertEqual(len(doc["clips"][0]["keys"]), len(samples))
            for i, key in enumerate(doc["clips"][0]["keys"]):
                self.assertEqual(key.get("sockets", {}).get("lamp"), samples[i])
                self.assertEqual(key["duration_ms"], 125)
                self.assertEqual(doc["frames"][key["frame"]]["pivot"], [.3, .75])

    def test_weights_and_rest(self):
        bones = {"top": {"pivot": [2, 2]}, "end": {"pivot": [2, 6], "parent": "top"}}
        part = {"bone": "top", "blend": "end"}
        for size, spacing in [((8, 8), 2), ((13, 11), 4), ((3, 12), 1)]:
            mesh = run.bind(part, bones, size, spacing)
            weights = np.asarray(mesh["weights"])
            self.assertTrue(np.allclose(weights.sum(axis=1), 1))
            self.assertTrue((weights >= 0).all())
            self.assertIn([.5, .5], mesh["weights"])
            self.assertEqual(mesh["vertices"][-1], list(size))
        step = {"bones": bones, "loop": False, "count": 1}
        self.assertTrue(np.array_equal(run.pose(step, 0)["end"], np.eye(3)))
        bones["top"]["keys"] = [{"frame": 0, "x": 2}]
        self.assertEqual((run.pose(step, 0)["end"] @ [4, 4, 1]).tolist(), [6, 4, 1])


class PlanTests(unittest.TestCase):
    def step(self, **overrides):
        """The smallest step the planner accepts: one image, one layer, one bone, one part, one facing."""
        return {"kind": "cutoutrig", "images": ["flat.png"], "count": 2, "fps": 8,
                "layers": {"body": {"image": 0}}, "bones": {"root": {"pivot": [4, 4]}},
                "parts": {"torso": {"bone": "root", "layer": "body"}},
                "facings": {"front": {"order": ["torso"]}}, **overrides}

    def validate(self, **overrides):
        registry.validate(self.step(**overrides))

    def test_describe_reports_the_skeleton(self):
        self.assertEqual(registry.detail(registry.PLUGINS["cutoutrig"])["nested"], {
            "layers": {"*": {"image": "int", "mask?": "int"}},
            "bones": {"*": {"pivot": "num[2]", "parent?": {"oneOf": ["str", "null"]},
                            "keys?": [{"frame": "int", "x?": "num", "y?": "num", "angle?": "num"}]}},
            "parts": {"*": {"bone": "str", "layer": "str", "blend?": "str"}},
            "facings": {"*": {"order": ["str"], "swaps?": {"*": "str"}}}})

    def test_describe_reports_conditions(self):
        self.assertEqual(registry.detail(registry.PLUGINS["cutoutrig"])["conditions"],
                         {"image,mask": "zero-based indices", "pivot": "absolute pixels",
                          "order": "every part once"})

    def test_documented_skeleton_fields_are_accepted(self):
        self.validate(images=["flat.png", "glove.png"], masks=["body.png"],
                      layers={"body": {"image": 0, "mask": 0}, "arm": {"image": 1}},
                      bones={"root": {"pivot": [4, 4]},
                             "arm": {"parent": "root", "pivot": [8, 8],
                                     "keys": [{"frame": 0, "angle": -12}, {"frame": 1, "x": 1, "y": 2}]},
                             "leg": {"pivot": [2, 6], "parent": None}},
                      parts={"torso": {"bone": "root", "layer": "body"},
                             "sleeve": {"bone": "arm", "layer": "arm", "blend": "leg"}},
                      facings={"front": {"order": ["torso", "sleeve"]},
                               "rear": {"order": ["sleeve", "torso"], "swaps": {"sleeve": "body"}}})

    def test_group_ids_are_lowercase(self):
        with self.assertRaises(ValueError):
            self.validate(bones={"Root": {"pivot": [4, 4]}}, parts={"torso": {"bone": "Root", "layer": "body"}})

    def test_layer_indices_stay_inside_their_lists(self):
        with self.assertRaises(ValueError):
            self.validate(layers={"body": {"image": 1}})

    def test_optional_step_keys_may_be_absent(self):
        self.validate()

    def test_canvas_pivot_is_normalized(self):
        self.validate(pivot=[0, 0])
        self.validate(pivot=[1, 1])
        with self.assertRaises(ValueError):
            self.validate(pivot=[.5, 1.5])

    def test_height_and_pixels_per_unit_are_exclusive(self):
        self.validate(height=.5)
        self.validate(pixels_per_unit=20)
        with self.assertRaises(ValueError):
            self.validate(height=.5, pixels_per_unit=20)

    def test_socket_samples_cover_every_frame(self):
        samples = [dict(x=.2, y=.5), None, dict(x=.4, y=.5), None]
        facings = {"front": {"order": ["torso"]}, "rear": {"order": ["torso"]}}
        self.validate(facings=facings, sockets={"lamp": samples})
        with self.assertRaises(ValueError):
            self.validate(facings=facings, sockets={"lamp": samples[:2]})

    def test_socket_samples_need_finite_coordinates(self):
        with self.assertRaises(ValueError):
            self.validate(sockets={"lamp": [{"x": "left"}, None]})

    def test_bone_parents_must_resolve(self):
        with self.assertRaises(ValueError):
            self.validate(bones={"root": {"pivot": [4, 4]}, "arm": {"pivot": [8, 8], "parent": "hand"}})
        with self.assertRaises(ValueError):
            self.validate(bones={"root": {"pivot": [4, 4], "parent": "arm"},
                                 "arm": {"pivot": [8, 8], "parent": "root"}})

    def test_layerset_plans_without_facings(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import contract
        import main
        import layerset
        import numpy as np

        step = {"id": "rig1", "kind": "cutoutrig", "layerset": "stack/layerset.json", "count": 6, "fps": 12, "play": {"*": True}}
        self.assertEqual(contract.frame_limit(step), 6)
        with tempfile.TemporaryDirectory() as tmp, patch.object(main, "ROOT", Path(tmp)), \
                patch.object(main, "diagnostic_hardware", return_value={"devices": []}):
            ls = layerset.LayerSet(32, 32)
            ls.add("bg", np.full((32, 32, 4), 255, np.uint8), role="background")
            ls.save(Path(tmp) / "stack")
            res = main.plan({"steps": [step]})
            self.assertTrue(res["ok"])
            self.assertEqual(res["runnability"][0]["id"], "rig1")
