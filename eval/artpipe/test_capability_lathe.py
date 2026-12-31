import json
import sys
from pathlib import Path
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
from capabilities.lathe import plan
import contract
import main
import registry
import spatial
import steer

SIMPLE_PROFILE = [[0, 0.2], [0.5, 0.3], [1, 0.15]]


class LatheTests(unittest.TestCase):
    def test_frame_needs_a_point_and_nonzero_direction_when_supplied(self):
        part = dict(type="lathe", profile=SIMPLE_PROFILE)
        plan.validate({"parts": [dict(part, at=[.4, -.3, 0], axis=[0, -5, 2])]})
        for field, value in (("at", 3), ("at", [1., 2.]), ("axis", [0, 0, 0]),
                             ("axis", [0, None, 1]), ("axis", [0, float("inf"), 1])):
            with self.assertRaisesRegex(ValueError, field):
                plan.validate({"parts": [dict(part, **{field: value})]})

    def test_requires_profile_or_parts_at_plan_time(self):
        with self.assertRaisesRegex(ValueError, "Supply profile.*or parts") as ctx:
            main.plan({"goal": "lathe"})
        self.assertNotIn("\n", str(ctx.exception))
        with self.assertRaisesRegex(ValueError, "Supply profile.*or parts"):
            main.plan({"goal": "lathe", "height": 0.4})
        with self.assertRaisesRegex(ValueError, "profile"):
            main.plan({"goal": "lathe", "shape": "custom"})

    def test_contract_describe_and_neutral_defaults(self):
        desc = contract.describe()["lathe"]
        self.assertIn("shape", desc["deprecated"])
        self.assertIn("profile", desc["deprecated"]["shape"])
        typed = steer.describe("lathe", desc)
        self.assertEqual(typed["deprecated"], desc["deprecated"])
        self.assertEqual(typed["types"]["body"], "str=#808080")
        self.assertEqual(typed["types"]["metal"], "str=#B0B0B0")
        self.assertEqual(typed["types"]["glow"], "str=#FFFFFF")
        self.assertEqual(typed["types"]["shape"], "str")
        self.assertIn("profile", typed["nested"])
        self.assertIn("parts", typed["nested"])
        self.assertIn("materials", typed["nested"])
        self.assertEqual(typed["conditions"]["parts"], "exclusive with profile and deprecated shape (except shape='custom')")
        self.assertEqual(typed["nested"]["parts"][0]["oneOf"][1]["smooth?"], "bool")
        # Guide stays in sync with manifest.
        registry.audit(registry.PLUGINS["lathe"], [])

    def test_part_validation_reports_geometry_errors(self):
        tube = {"type": "tube", "radius": .01, "points": [[0, 0, 0], [1, 0, .2], [0, 1, .3]]}
        band = {"type": "band", "sides": 8, "z": 0, "r": .5, "h": .1}
        bosses = {"type": "bosses", "z": 0, "r": .5, "count": 1, "size": .1}
        plan.validate({"parts": [tube, band, bosses, {"type": "lathe", "profile": SIMPLE_PROFILE}]})
        plan.validate({"parts": [dict(tube, loop=True)]})
        plan.validate({"parts": [dict(tube, sides=12)]})
        for value in (11, 12.5, True):
            with self.assertRaisesRegex(ValueError, "at least 12"):
                plan.validate({"parts": [dict(tube, sides=value)]})
        plan.validate({"profile": SIMPLE_PROFILE, "materials": {"body": {"roughness": 1}}})
        for options, diagnostic in (
            ({"profile": [[0, .5], [1, 0]]}, "profile needs at least two [height,radius] pairs with positive radii"),
            ({"parts": [{"type": "lathe", "profile": [["base", .5], [1, .4]]}]},
             "profile needs at least two [height,radius] pairs with positive radii"),
            ({"parts": [{"type": "lathe", "profile": [(0, .5), (1, .4)]}]},
             "profile needs at least two [height,radius] pairs with positive radii"),
            ({"parts": []}, "parts must be a nonempty list of geometry objects"),
            ({"parts": [{"type": "lathe"}]}, "parts[0] (lathe) needs profile and only optional name, material, sides, smooth, at, axis"),
            ({"parts": [{"type": "lathe", "profile": SIMPLE_PROFILE, "sides": 8.5}]},
             "parts[0].sides must be an integer in 8..96"),
            ({"profile": SIMPLE_PROFILE, "materials": {"body": {"roughness": 1.1}}},
             "materials.body.roughness must be in 0..1"),
            ({"parts": [dict(band, name=" ")]}, "parts[0].name must be nonempty text"),
            ({"parts": [dict(band, extra=7)]}, "parts[0] (band) needs z, r, and h"),
            ({"parts": [dict(band, sides=7)]}, "parts[0].sides must be an integer in 8..96"),
            ({"parts": [dict(bosses, count=0)]}, "parts[0] (bosses) needs positive r, size, and integer count >= 1"),
            ({"parts": [dict(bosses, size=0)]}, "parts[0] (bosses) needs positive r, size, and integer count >= 1"),
            ({"parts": [dict(tube, extra=7)]}, "parts[0] (tube) needs points and radius"),
            ({"parts": [dict(tube, loop=True, points=tube["points"][:2])]},
             "parts[0].points needs at least 3 [x,y,z] triples"),
            ({"parts": [dict(tube, loop=True, points=[*tube["points"], tube["points"][0]])]},
             "parts[0].points cannot repeat consecutive identical points"),
            ({"parts": [dict(tube, points=[tube["points"][0]] * 2)]},
             "parts[0].points cannot repeat consecutive identical points"),
            ({"parts": [dict(tube, radius=0)]}, "parts[0].radius must be positive"),
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as error:
                    plan.validate(options)
                self.assertEqual(str(error.exception), diagnostic)

    def test_plain_profile_and_dispatch(self):
        with self.assertRaisesRegex(ValueError, "sides"):
            main.plan({"goal": "lathe", "profile": SIMPLE_PROFILE, "sides": 7})
        for bad in (
            {"profile": [[0, 0.2]]},
            {"profile": [[0.1, 0.2], [1, 0.2]]},
            {"profile": [[0, 0.2], [0.8, 0.2]]},
            {"profile": [[0, 0], [1, 0.2]]},
            {"profile": [[0, 0.2], [0, 0.2], [1, 0.2]]},
            {"parts": []},
            {"parts": [{"type": "band", "z": 0.5, "r": 0.1, "h": 0.2}]},
            {"parts": [{"type": "lathe", "profile": SIMPLE_PROFILE, "material": "missing"}]},
            {"profile": SIMPLE_PROFILE, "parts": [{"type": "lathe", "profile": SIMPLE_PROFILE}]},
            {"profile": SIMPLE_PROFILE, "shape": "vase"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.plan({"goal": "lathe", **bad})

        job = main.plan({"goal": "lathe", "profile": SIMPLE_PROFILE, "height": 0.4})
        self.assertEqual(job["needs"], ["blender"])
        self.assertNotIn("warnings", job)
        step = registry.normalize(job["steps"][0])
        self.assertEqual(step["sides"], 40)
        self.assertEqual(step["body"], "#808080")
        self.assertEqual(step["metal"], "#B0B0B0")
        self.assertEqual(step["glow"], "#FFFFFF")
        with mock.patch("spatial.lathe", return_value=Path("prop.glb")) as render:
            registry.run_module("lathe").run(step, Path("dest"), None, None)
            render.assert_called_once_with(step, Path("dest"))

    def test_deprecated_shape_accepted_with_warning(self):
        for shape in ("vase", "flask", "lantern"):
            with self.subTest(shape=shape):
                planned = main.plan({"goal": "lathe", "shape": shape})
                self.assertTrue(planned["ok"])
                self.assertTrue(planned.get("warnings"))
                self.assertIn("Deprecated", planned["warnings"][0])
        custom = main.plan({"goal": "lathe", "shape": "custom", "profile": SIMPLE_PROFILE})
        self.assertTrue(custom["ok"])
        self.assertTrue(custom.get("warnings"))
        self.assertIn("Deprecated", custom["warnings"][0])

    def test_example_workflows_plan_cleanly_without_shape(self):
        for name in ("lathe-vase.json", "lathe-flask.json", "lathe-lantern.json"):
            with self.subTest(workflow=name):
                doc = json.loads((ROOT / "workflows/artpipe" / name).read_text(encoding="utf-8"))
                self.assertNotIn("shape", doc["steps"][0])
                planned = main.plan(doc)
                self.assertTrue(planned["ok"])
                self.assertNotIn("warnings", planned)

    def test_deprecated_shape_resolves_from_example_file(self):
        written = {}

        def fake_write(path, data):
            written[path.name] = data

        fake_glb = {
            "meshes": [{"primitives": [{"indices": 0}]}],
            "accessors": [{"count": 12}],
            "materials": [{"name": "Burnished blue"}],
        }
        with (mock.patch.object(spatial, "write_json", side_effect=fake_write),
              mock.patch.object(spatial, "run_blender"),
              mock.patch.object(spatial, "glb_info", return_value=fake_glb)):
            spatial.lathe({"kind": "lathe", "shape": "vase", "height": 0.5, "sides": 40}, Path("dest"))
        self.assertNotIn("shape", written["lathe.json"])
        self.assertIn("parts", written["lathe.json"])
        self.assertIn("warnings", written["mesh.json"])
        self.assertIn("Deprecated", written["mesh.json"]["warnings"][0])

    def test_deprecated_shape_keeps_example_colours_after_planning(self):
        # Planning fills neutral role colours. The flask must still render blue,
        # brass and glow from its example, while explicit colours win.
        written = {}
        fake_glb = {"meshes": [{"primitives": [{"indices": 0}]}], "accessors": [{"count": 12}], "materials": []}
        example = json.loads((ROOT / "workflows/artpipe/lathe-flask.json").read_text(encoding="utf-8"))["steps"][0]
        planned = main.plan({"goal": "lathe", "shape": "flask", "seed": 6123})["steps"][0]
        for job, body in ((planned, example["body"]), (dict(planned, body="#102030"), "#102030")):
            with (mock.patch.object(spatial, "write_json", side_effect=lambda p, d: written.update({p.name: d})),
                  mock.patch.object(spatial, "run_blender"),
                  mock.patch.object(spatial, "glb_info", return_value=fake_glb)):
                spatial.lathe(job, Path("dest"))
            self.assertEqual(written["lathe.json"]["body"], body)
            self.assertEqual((written["lathe.json"]["metal"], written["lathe.json"]["glow"]),
                             (example["metal"], example["glow"]))

    def test_solid_tolerance(self):
        data = {"geometry": {"triangles": 3, "primitives": 1, "topology": {"checked_primitives": 1,
                 "skipped_primitives": 0, "open_edges": 3, "nonmanifold_edges": 1}}}
        gates = acceptance.Gates({}, {})
        gates._geometry(data, True)
        gates.enforce()
        gates = acceptance.Gates({"integrity": {"max_open_edges": 0, "max_nonmanifold_edges": 0}}, {})
        gates._geometry(data, True)
        with self.assertRaisesRegex(acceptance.Rejected, "open_edges, nonmanifold_edges"):
            gates.enforce()
        gates = acceptance.Gates({"integrity": {"max_open_edges": 3, "max_nonmanifold_edges": None}}, {})
        gates._geometry(data, True)
        gates.enforce()
