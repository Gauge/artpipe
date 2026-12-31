"""CPU-only planning tests for modular pieces."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.modular import plan


class ModularPlanTests(unittest.TestCase):
    def assert_invalid_plan(self, action, value, message):
        with self.assertRaises(ValueError) as error:
            action(value)
        self.assertEqual(str(error.exception), message)

    def test_planner_checks_grid_and_box_coverage(self):
        self.assert_invalid_plan(lambda grid: plan.check_grid([1, 0, 2], grid), 0, "A kit grid must be positive")
        plan.check_grid([1, 0, 2], 1)
        self.assert_invalid_plan(lambda size: plan.check_grid(size, 1), [2.5, 0, 2],
                                 "Use module dimensions that are multiples of the kit grid in metres")
        self.assert_invalid_plan(lambda size: plan.check_grid(size, 1), [1e-8, 0, 2],
                                 "Use module dimensions that are multiples of the kit grid in metres")

        box = ["a", [0, 0, 0], [1, 1, 1]]
        check = lambda rows: plan.blocks({"blocks": rows}, [1, 1, 1])
        check([box])
        limit = "Supply profile.blocks with 1..4096 named boxes"
        self.assert_invalid_plan(check, [], limit)
        self.assert_invalid_plan(check, [[f"box{i}", box[1], box[2]] for i in range(4097)], limit)
        malformed = "Expected unique [name, min XYZ, max XYZ] boxes inside the module"
        for rows in ([box[:2]], [[17, *box[1:]]], [box, box], [["bad id", *box[1:]]],
                     [["a", (0, 0, 0), [1, 1, 1]]]):
            with self.subTest(rows=rows):
                self.assert_invalid_plan(check, rows, malformed)
        self.assert_invalid_plan(check, [["a", [0, 0, 0], [.5, 1, 1]]],
                                 "The combined blocks must span the declared size")

    def test_section_defaults_and_exact_fit_boundaries(self):
        section = {"width": 3, "height": 2, "depth": 1, "bays": 2, "profile": {}}
        def measure(s):
            return plan.section({**section, **s})

        for part, expected in (
            ("wall", (.125, 0, 0)), ("door", (.125, 0, .006)), ("stairs", (.25, 0, 0)),
            ("sheet", (0, 0, 0)), ("hull", (0, 0, 0)), ("roof", (.125, 0, 0)),
        ):
            with self.subTest(part=part):
                opts = {"bays": 1, "profile": {"roundness": 1}} if part == "hull" else {}
                self.assertEqual(measure({"part": part, **opts}), expected)
        self.assertEqual(measure({"part": "wall", "width": 1.75, "profile": {"inset": 0, "thickness": .5}}),
                         (.5, 0, 0))
        self.assertEqual(measure({"part": "roof", "width": .5, "profile": {"thickness": .5}}), (.5, 0, 0))
        self.assertEqual(measure({"part": "sheet", "bays": 1024, "height": 0, "profile": {"rows": 1024}}),
                         (0, 0, 0))
        self.assertEqual(measure({"part": "gable", "bays": 1}), (0, 0, 0))
        for bad in (
            {"part": "stairs", "profile": {"inset": .5}}, {"part": "stairs", "profile": {"thickness": 1}},
            {"part": "table", "width": 1.5, "depth": 2, "profile": {"thickness": .5}},
            {"part": "table", "profile": {"thickness": .5}},
            {"part": "table", "width": 4, "depth": 4, "height": 1, "profile": {"thickness": 1}},
            {"part": "door", "width": 1.25, "profile": {"thickness": .25, "gap": .25}},
            {"part": "door", "height": .5, "profile": {"thickness": .25, "gap": .125}},
            {"part": "floor", "bays": 1, "profile": {"gap": .25}},
            {"part": "roof", "height": 1, "profile": {"thickness": 1}},
            {"part": "bridge", "height": 2, "depth": 2, "profile": {"thickness": .5}},
            {"part": "bridge", "height": 3, "profile": {"thickness": .5}},
            {"part": "fence", "height": 3, "depth": .25, "profile": {"thickness": .5}},
            {"part": "wall", "width": 1.5, "profile": {"thickness": .5}},
            {"part": "wall", "profile": {"inset": .5}},
            {"part": "window", "height": 1, "profile": {"thickness": .5}},
        ):
            with self.subTest(bad=bad):
                self.assert_invalid_plan(measure, bad, "Profile leaves no usable space within the module")
        for bad, diagnostic in (
            ({"part": "wall", "width": 0}, "Dimensions must be positive except sheet height may be zero"),
            ({"part": "wall", "profile": {"bevel": -.1}}, "bevel must be a nonnegative width in metres"),
            ({"part": "wall", "profile": {"wear": .5}}, "wear must be in [0,1] and needs a bevel"),
            ({"part": "gable"}, "bays is unused for blocks, hull and gable"),
            ({"part": "hull", "bays": 1, "profile": {"subdivisions": 6}},
             "Supply integer subdivisions 0..5 and boolean smooth"),
            ({"part": "hull", "bays": 1, "profile": {"roundness": 1.5}}, "roundness must be in [0,1]"),
            ({"part": "sheet", "bays": 1025, "profile": {"rows": 1024}},
             "Use positive sheet rows and at most 1048576 grid cells"),
        ):
            with self.subTest(bad=bad):
                self.assert_invalid_plan(measure, bad, diagnostic)

    def test_material_and_output_contract(self):
        step = {"part": "wall", "width": 2, "height": 1, "depth": 1, "bays": 1, "profile": {}}
        self.assertEqual(plan.needs(step), {"solid": True})
        self.assertEqual(plan.needs({**step, "part": "sheet"}), {"solid": False})
        plan.validate({**step, "materials": {"face": {"id": "panel", "color": "#aabbcc",
                                                      "roughness": .4, "metallic": 1, "normal": 0}},
                       "maps": ["$normal"]})
        for changes, diagnostic in (
            ({}, "Invalid material for face"),
            ({"id": ""}, "Use nonempty material IDs and #rrggbb colors"),
            ({"color": "grey"}, "Use nonempty material IDs and #rrggbb colors"),
            ({"normal": 0}, "normal needs a zero-based index into maps"),
            ({"roughness": -.01}, "roughness must be in [0,1]"),
            ({"metallic": 1.01}, "metallic must be in [0,1]"),
            ({"band": [0, 0]}, "Use band [top,bottom] in 0..1 on planar parts"),
        ):
            with self.subTest(changes=changes):
                self.assert_invalid_plan(plan.validate, {**step, "materials": {"face": changes}}, diagnostic)
        self.assert_invalid_plan(plan.validate, {**step, "maps": ["$map"], "materials": {}},
                                 "Reference every image in maps")
        self.assert_invalid_plan(plan.validate, {**step, "part": "hull", "materials": {"face": {"band": [0, 1]}}},
                                 "Use band [top,bottom] in 0..1 on planar parts")
        self.assert_invalid_plan(plan.validate, {**step, "materials": {"face": {"band": (0, 1)}}},
                                 "Use band [top,bottom] in 0..1 on planar parts")
        self.assert_invalid_plan(plan.validate, {**step, "materials": {"face": {"band": [False, 1]}}},
                                 "Use band [top,bottom] in 0..1 on planar parts")
        for key in ("uv_scale", "texels_per_meter"):
            with self.subTest(key=key):
                self.assert_invalid_plan(plan.validate, {**step, key: 0, "materials": {}},
                                         "uv_scale and texels_per_meter must be positive")
