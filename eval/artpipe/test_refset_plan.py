import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.refset import plan
import refset
import visual


class RefsetPlanTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.style = dict(schema=refset.STYLE_SCHEMA, name="fixture", engine="klein", facts="neutral shading")
        self.step = {"style": self.style, "input": "portrait.png", "images": ["body_side"]}

    def test_context_resolves_file_overrides_pose_and_per_subject_expansion(self):
        spec = refset.load_spec()
        spec["conventions"]["fixture"] = "custom conventions loaded"
        (self.root / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        (self.root / "style.json").write_text(json.dumps(self.style | {"name": "from-file"}), encoding="utf-8")
        step = self.step | {
            "spec": "spec.json", "style_file": "style.json", "style": "unused",
            "engine": "qwenedit", "standing_pose": "relaxed", "items": ["Rope Bracelet"],
            "layers": ["Linen Coat"], "materials": ["Red Silk"],
            "images": ["swatch_red_silk", "item_rope_bracelet_side", "layer_0_linen_coat", "head_front"],
        }
        resolve = Mock(side_effect=self.root.joinpath)
        loaded, style, chosen = plan._context(step, resolve)
        self.assertEqual([c.args for c in resolve.call_args_list], [("spec.json",), ("style.json",)])
        self.assertEqual(loaded["conventions"]["fixture"], "custom conventions loaded")
        self.assertEqual(loaded["defaults"]["pose"], {"skeleton": "relaxed"})
        self.assertEqual(style, self.style | {"name": "from-file", "engine": "qwenedit"})
        self.assertEqual([im["name"] for im in chosen],
                         ["body_front", "head_front", "swatch_red_silk", "item_rope_bracelet_side", "layer_0_linen_coat"])
        self.assertEqual([im["subject"] for im in chosen[2:]], ["Red Silk", "Rope Bracelet", "Linen Coat"])
        self.assertEqual(chosen[-1]["layers"], ["Linen Coat"])
        self.assertEqual(plan._context(self.step)[1], self.style)
        self.assertEqual(refset.load_spec()["defaults"]["pose"], spec["defaults"]["pose"])

    def test_brief_falls_back_to_an_inline_klein_style_and_accepts_engine_override(self):
        step = {"brief": "brief.json", "input": "portrait.png", "images": ["body_front"]}
        for engine in ("klein", "qwenedit"):
            options = step if engine == "klein" else step | {"engine": engine}
            _, style, chosen = plan._context(options)
            self.assertEqual(style, dict(schema=refset.STYLE_SCHEMA, name="brief", engine=engine,
                                         facts="the art style, rendering and lighting named in the character brief"))
            self.assertEqual([im["name"] for im in chosen], ["body_front"])
        with self.assertRaisesRegex(ValueError, "^refset needs style, style_file or brief$"):
            plan._context({"input": "portrait.png"})

    def test_preflight_validation_has_field_specific_errors_and_defers_artifact_style_files(self):
        for field in ("images", "items", "layers", "materials"):
            for value in ([], [""], ["  "], [7]):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError) as raised:
                    plan.validate(self.step | {field: value})
                self.assertEqual(str(raised.exception), f"{field} must be a nonempty list of strings")
        with self.assertRaisesRegex(ValueError, "standing_pose must be one of"):
            plan.validate(self.step | {"standing_pose": "flapping"})
        with self.assertRaisesRegex(ValueError, "heads"):
            plan.validate(self.step | {"proportions": {"heads": 1}})
        for wrong in ("cfg=2", {"seed": 10}):
            with self.assertRaises(ValueError) as raised:
                plan.validate(self.step | {"front_settings": wrong})
            self.assertEqual(str(raised.exception), "front_settings takes only ['cfg', 'distill', 'steps', 'variant']")
        with self.assertRaisesRegex(ValueError, "matches no image"):
            plan.validate(self.step | {"images": ["unknown_view"]})
        self.assertIsNone(plan.validate(self.step | {"proportions": {"heads": 7.2}, "standing_pose": "relaxed",
                                                   "front_settings": {"steps": 9, "cfg": 1.2, "variant": "v", "distill": True}}))
        self.assertIsNone(plan.validate({"style_file": "@style/json", "images": ["body_front"]}))

    def test_outputs_list_canonical_view_dependency_and_only_known_dynamic_paths(self):
        expected = {"refset.json": {"type": "json", "deliver": True}}
        self.assertEqual(plan.outputs({"spec": "@custom/spec"}), expected)
        self.assertEqual(plan.outputs({"style_file": "@style/json"}), expected)
        views = {name: {"type": "image", "deliver": True} for name in ["body_front.png", "body_side.png"]}
        self.assertEqual(plan.outputs(self.step | {"sheet": False}), expected | views)
        self.assertEqual(plan.outputs(self.step), expected | views |
                         {"sheet.png": {"type": "image", "deliver": True}, "palette.png": {"type": "image", "deliver": True}})
        self.assertEqual(plan.needs(self.step), {"packages": ["PIL", "numpy", "cv2", "onnxruntime", "scipy"]})

    def test_same_slug_items_keep_separate_output_images(self):
        step = self.step | {"items": ["Blue jacket", "Blue-jacket"], "images": ["group:items"], "sheet": False}
        _, _, images = plan._context(step)
        names = [image["name"] for image in images]
        self.assertEqual(len(names), len(set(names)))
        by_subject = {subject: {image["name"] + ".png" for image in images if image.get("subject") == subject}
                      for subject in step["items"]}
        self.assertIn("item_blue_jacket.png", by_subject["Blue jacket"])
        self.assertEqual(len(by_subject["Blue jacket"]), len(by_subject["Blue-jacket"]))
        self.assertTrue(by_subject["Blue jacket"].isdisjoint(by_subject["Blue-jacket"]))
        self.assertEqual({name for name in plan.outputs(step) if name.startswith("item_")},
                         set.union(*by_subject.values()))

    def test_preflight_constructs_the_first_view_and_returns_only_the_local_graph(self):
        graph = {"node": {"class_type": "Fixture", "inputs": {}}}
        def build(job, dest, resolve, render):
            self.assertIsNone(dest)
            self.assertEqual(resolve("reference.png"), Path("reference.png"))
            return render(graph)
        for options, seed, description, refs in [
            ({}, 42, "", [("portrait.png", "the character reference"), ("control.png", "a pose skeleton")]),
            ({"seed": 25, "description": "soft shading", "control": False}, 25, "soft shading",
             [("portrait.png", "the character reference")]),
        ]:
            with (
                self.subTest(options=options),
                patch.object(refset, "job", return_value={"fixture": "job"}) as job,
                patch.object(visual, "visual", side_effect=build),
            ):
                self.assertIs(plan.preflight(self.step | options), graph)
            self.assertEqual(job.call_args.args[0]["name"], "body_front")
            self.assertEqual(job.call_args.kwargs, dict(refs=refs, seed=seed, description=description))
