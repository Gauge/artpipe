"""Check the planner's artifact declarations and option validation."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

from capabilities.fracture import plan as fracture_plan
from capabilities.vectorise import plan


class VectorisePlanTests(unittest.TestCase):
    def test_the_estimate_follows_the_colour_count(self):
        from paths import resolve_runtime_home
        import step_measure

        free, few = {"colors": None}, {"colors": 6}
        self.assertGreater(plan.seconds(free)[1], 139)           # a painting without a count took so long
        self.assertGreater(plan.seconds(free)[1], plan.seconds(few)[1])
        self.assertEqual(plan.seconds({"palette": ["#ffffff"]}), plan.seconds(few))
        self.assertEqual(plan.seconds({"mode": "lineart"}), (0.1, 45))
        keys = [next(step_measure.identities([{"id": "v", "kind": "vectorise", "input": "p.png", **step}],
                                             lambda _: "cpu", resolve_runtime_home()))
                for step in ({}, few, {"colors": 16}, {"palette": ["#ffffff"]})]
        self.assertEqual(len(set(keys)), 4)

    def test_preview_defaults_and_contour_output(self):
        self.assertEqual(plan.outputs({}), {
            f"previews/scale-{size}.png": {"type": "image", "deliver": False}
            for size in (32, 64, 128, 256)
        })
        self.assertEqual(plan.outputs({"contours": {}, "preview_sizes": [48], "optical_sizes": [24]}), {
            "previews/scale-48.png": {"type": "image", "deliver": False},
            "contours.json": {"type": "contours", "deliver": True},
            "optical": {"type": "directory", "deliver": True},
            "optical/metrics.json": {"type": "metadata", "deliver": False},
            "optical/24-icon.png": {"type": "image", "deliver": False},
            "optical/24-foreground.png": {"type": "image", "deliver": False},
            "optical/24-background.png": {"type": "image", "deliver": False},
        })

    def test_json_input_and_conditional_manifold_requirement(self):
        self.assertTrue(plan.accept_file("input", Path("shape.JSON")))
        self.assertFalse(plan.accept_file("input", Path("shape.png")))
        self.assertFalse(plan.accept_file("optical_inputs", Path("shape.json")))
        self.assertEqual(plan.needs({}), {})
        self.assertEqual(plan.needs({"contours": {}}), fracture_plan.needs({}))
        self.assertEqual(len(plan.needs({"contours": {}})["commands"]), 1)

    def test_validates_vector_and_optical_parameters(self):
        self.assertIsNone(plan.validate({"mode": "silhouette", "colors": 1, "optical_sizes": [24]}))
        for step, reason in (({"mode": "silhouette", "colors": 2}, "colors must be 1"),
                             ({"optical_sizes": [24, 24]}, "unique integers")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, reason):
                plan.validate(step)
