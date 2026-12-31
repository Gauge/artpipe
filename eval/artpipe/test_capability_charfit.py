import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charfit import plan, run


class FitTests(unittest.TestCase):
    def test_plan_validates_named_styles_and_declares_artifacts(self):
        first = {"name": "base", "sockets": {"Pin": "Root"}, "morphs": {"Wide": 1}, "color": [0, .5, 1]}
        plan.validate({"styles": [first, {"name": "alt"}], "transfer_morphs": ["Wide"]})
        self.assertEqual(plan.outputs({"styles": [first, {"name": "alt"}]}),
                         dict.fromkeys(("style1.glb", "style2.glb"), {"type": "glb", "deliver": True}))
        for step, diagnostic in (
            ({"styles": [first], "transfer_morphs": ["Wide", "Wide"]},
             "^transfer_morphs needs unique nonempty body shape names$"),
            ({"styles": [first], "transfer_morphs": ("Wide",)},
             "^transfer_morphs needs unique nonempty body shape names$"),
            ({"styles": [first, first]}, "^Each style needs a unique name and only sockets, morphs or color$"),
            ({"styles": [{**first, "extra": 1}]}, "^Each style needs a unique name and only sockets, morphs or color$"),
            ({"styles": [{**first, "name": ""}]}, "^Each style needs a unique name and only sockets, morphs or color$"),
            ({"styles": [None]}, "^Each style needs a unique name and only sockets, morphs or color$"),
            ({"styles": [{**first, "sockets": []}]}, "^Invalid sockets mapping$"),
            ({"styles": [{**first, "sockets": {"Pin": ""}}]}, "^Invalid sockets mapping$"),
            ({"styles": [{**first, "morphs": {"": 1}}]}, "^Invalid morphs mapping$"),
            ({"styles": [{**first, "morphs": {"Wide": 1.1}}]}, "^Invalid morphs mapping$"),
            ({"styles": [{**first, "color": [0, 0, 1.1]}]}, r"^color needs three linear RGB values in \[0,1\]$"),
            ({"styles": [{**first, "color": (0, 0, 1)}]}, r"^color needs three linear RGB values in \[0,1\]$"),
        ):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, diagnostic):
                plan.validate(step)

    def test_a_figure_with_clips_keeps_all_of_them(self):
        import json
        import tempfile
        from unittest.mock import patch
        step = {"input": "figure.glb", "garment": "vest.glb", "styles": []}
        none = {"skin_count": 0, "animation_count": 0}
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)

            def inspect(path, **_):
                return {"action_readiness": none if path.name == "vest.glb" else {"skin_count": 1, "animation_count": 3}, "skin": {}}

            def blender(folder, script):
                self.assertEqual(json.loads((folder / "request.json").read_text())["clips"], 3)
                (folder / "fit.json").write_text('{"garments": ["Vest"]}')

            for clips, lost in ((3, False), (1, True)):
                doc = {"nodes": [{"name": "Vest", "skin": 0}], "bufferViews": [], "animations": [{}] * clips}
                with patch.object(run.glbcheck, "inspect_glb", side_effect=inspect), \
                        patch.object(run.glbcheck, "_parse_glb_container", return_value=(doc, b"", None)), \
                        patch.object(run.spatial, "run_blender", side_effect=blender):
                    if lost:
                        with self.assertRaisesRegex(ValueError, "has 3 clips, the fitted one 1"):
                            run.run(step, dest, Path, None)
                    else:
                        self.assertEqual(run.run(step, dest, Path, None), dest / "fitted.glb")

    def test_variant(self):
        doc = {"nodes": [{"name": "Root"}, {"name": "Vest", "mesh": 0}],
               "skins": [{"joints": [0]}], "meshes": [{"extras": {"targetNames": ["Wide", "Tall"]},
               "weights": [0, .2], "primitives": [{}]}]}
        style = {"name": "alternate", "sockets": {"Pin": "Root"}, "color": [1, 0, .4], "morphs": {"Wide": .5}}
        plan.validate({"styles": [style]})
        run.customize(doc, ["Vest"], style)
        self.assertEqual(doc["nodes"][0]["children"], [2])
        self.assertEqual(doc["nodes"][1]["weights"], [.5, .2])
        self.assertEqual(doc["meshes"][0]["primitives"][0]["material"], 0)
        with self.assertRaisesRegex(ValueError, "morph"):
            run.customize(doc, ["Vest"], {"morphs": {"Missing": 1}})
        with self.assertRaises(ValueError):
            plan.validate({"styles": [dict(style, color=[1, 0, -1])]})
