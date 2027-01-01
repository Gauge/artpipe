"""Production CAD-runtime checks for the engineering export block."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]

if importlib.util.find_spec("build123d") is None:
    from workbench.closed import cad_python

    class PrecisionRuntime(unittest.TestCase):
        @unittest.skipUnless(cad_python().is_file(), "CAD tools are not installed")
        def test_with_pinned_cad_python(self):
            env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
            result = subprocess.run([str(cad_python()), "-B", __file__], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
else:
    import numpy as np
    import ezdxf
    from build123d import Box, Compound, Cylinder, Plane, Pos, Solid, Sphere, export_step

    import precision as p
    from precision_drawing import CutLine, Drawing, Paper, View, draw_view
    from precision_threads import ScrewMate, ThreadProfile
    import solid_mesh as meshes

    class PrecisionTests(unittest.TestCase):
        def setUp(self):
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            self.root = Path(temp.name)
            self.measurements = self.root / "readings.json"
            self.readings()

        def readings(self, *rows):
            self.measurements.write_text(json.dumps(rows), encoding="utf-8")

        def write(self, bodies, **options):
            return p.export(self.root / "checked", bodies, self.measurements, mesh_mm=0.03, **options)

        def test_named_mm_step_and_geometry_probes(self):
            first = p.CylinderAt("plate", (-5, 2, 0))
            second = p.CylinderAt("plate", (5, 2, 0))
            plate = Box(22, 20, 4) - Pos(-5, 0, 0) * Cylinder(2, 4) - Pos(5, 0, 0) * Cylinder(2, 4)
            self.readings({"name": "bore", "value": 3.995, "tolerance": [0.004, 0.006], "where": "left, midway"},
                          {"name": "spare.x", "value": 22, "tolerance": 0.1, "where": "opposed side faces",
                           "kind": "standard", "source": "reference drawing"},
                          {"name": "assembly.y", "value": 45, "tolerance": 0.1, "where": "outermost side faces"})
            report = self.write({"plate": plate, "spare": Pos(0, 25, 0) * plate},
                                dimensions=[p.diameter("bore", first), p.spacing("pitch", first, second),
                                            p.thickness("web", "plate", (0, 0, 0), (1, 0, 0))],
                                sections={"center": Plane.XZ})
            dims = report["dimensions"]
            self.assertEqual(dims["bore"]["evidence"], "measured")
            self.assertEqual(dims["spare.x"]["measurement"], "assumed")
            self.assertEqual(dims["spare.x"]["status"], "within tolerance")
            self.assertAlmostEqual(dims["assembly.y"]["cad"], 45)
            self.assertEqual(dims["pitch"]["evidence"], "assumed")
            self.assertEqual(dims["pitch"]["status"], "unchecked")
            self.assertAlmostEqual(dims["pitch"]["cad"], 10)
            self.assertAlmostEqual(dims["web"]["cad"], 6)
            self.assertAlmostEqual(dims["plate.volume"]["cad"], 22 * 20 * 4 - 32 * np.pi)
            for body in report["bodies"].values():
                self.assertTrue(body["stl"]["closed"])
                self.assertLessEqual(body["stl"]["surface_bound_mm"], 0.03)
            self.assertTrue((self.root / "checked" / "section-center.svg").is_file())
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.write({"plate": plate})

        def test_rejects_unknown_or_out_of_tolerance_readings(self):
            for name, reason in (("block.z", "outside tolerance"), ("blcok.z", "without geometry probes")):
                self.readings({"name": name, "value": 5, "tolerance": 0.01, "where": "outer faces"})
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, reason):
                    self.write({"block": Box(4, 4, 4)})
                self.assertFalse((self.root / "checked").exists())

        def test_rejects_duplicate_measurement_fields(self):
            for duplicate in ('"value": 5', '"tolerance": 10', '"kind": "assumed"'):
                row = f'[{{{duplicate}, "name":"block.z", "value":4, "tolerance":0, "where":"faces", "kind":"measured"}}]'
                self.measurements.write_text(row, encoding="utf-8")
                with self.subTest(field=duplicate), self.assertRaisesRegex(ValueError, "duplicate measurement field"):
                    p.read_measurements(self.measurements)

        def test_unrepresentable_reading_numbers_get_a_field_error(self):
            row = {"name": "block.z", "value": 4, "tolerance": 0.1, "where": "opposed faces"}
            for field, message in (("value", "positive finite value"), ("tolerance", "nonnegative tolerance")):
                self.readings(dict(row, **{field: 10**400}))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                    p.read_measurements(self.measurements)

        def test_rejects_wrong_step_units_changed_placement_and_open_body(self):
            shape = Box(4, 4, 4).solids()[0]
            shape.label = "block"
            path = self.root / "changed.step"
            export_step(Compound(children=[shape]), path)
            path.write_bytes(path.read_bytes().replace(b"SI_UNIT(.MILLI.,.METRE.)", b"SI_UNIT(.CENTI.,.METRE.)"))
            with self.assertRaisesRegex(ValueError, "expected millimetres"):
                p.read_step(path)
            export_step(Compound(children=[Pos(0, 0, 1) * shape]), path)
            with self.assertRaisesRegex(ValueError, "changed block"):
                p.roundtrip({"block": shape}, path)
            with self.assertRaisesRegex(ValueError, "valid closed solid"):
                self.write({"block": shape.faces()[0]})

        def test_step_rejects_a_moved_unprobed_bore(self):
            plate = Box(20, 12, 4) - Pos(-4, 0, 0) * Cylinder(1.5, 4)
            original = (plate - Pos(4, 2, 0) * Cylinder(1, 4)).solids()[0]
            moved = (plate - Pos(4, -2, 0) * Cylinder(1, 4)).solids()[0]
            moved.label = "plate"
            path = self.root / "moved.step"
            export_step(Compound(children=[moved]), path)
            same = p.diameter("first bore", p.CylinderAt("plate", (-4, 1.5, 0)))
            self.assertEqual(same.measure({"plate": original}), same.measure({"plate": moved}))
            with self.assertRaisesRegex(ValueError, "changed plate geometry"):
                p.roundtrip({"plate": original}, path)

        def test_press_fit_allows_only_the_mating_annulus(self):
            pin = Cylinder(2.01, 4)
            through = Box(8, 8, 4) - Cylinder(2, 4)
            blind = Pos(0, 0, 1) * Box(8, 8, 6) - Cylinder(2, 4)
            dims = [p.diameter("bore", p.CylinderAt("block", (0, 2, 0))),
                    p.diameter("pin", p.CylinderAt("pin", (0, 2.01, 0)))]
            fits = [p.Fit("seat", "press", "bore", "pin", (-0.03, -0.01))]
            with self.assertRaisesRegex(ValueError, "outside declared press-fit bands"):
                self.write({"block": through, "pin": pin}, dimensions=dims)
            # A longer pin overlaps the blind bottom beyond the cylinder's engagement interval.
            longer_pin = Pos(0, 0, 0.5) * Cylinder(2.01, 5)
            with self.assertRaisesRegex(ValueError, "outside declared press-fit bands"):
                self.write({"block": blind, "pin": longer_pin}, dimensions=dims, fits=fits)
            report = self.write({"block": through, "pin": pin}, dimensions=dims, fits=fits)
            self.assertGreater(report["overlap"][0]["interference_mm3"], 0)
            self.assertLessEqual(report["overlap"][0]["unallowed_mm3"], p.VOLUME_MM3)

        def test_rejects_a_bad_fit_at_tolerance_extremes(self):
            self.readings({"name": "bore", "value": 4, "tolerance": 0.05, "where": "center"},
                          {"name": "pin", "value": 3.98, "tolerance": 0.02, "where": "center"})
            dims = [p.diameter("bore", p.CylinderAt("block", (0, 2, 0))),
                    p.diameter("pin", p.CylinderAt("pin", (0, 1.99, 0)))]
            with self.assertRaisesRegex(ValueError, "tolerance stack"):
                self.write({"block": Box(8, 8, 4) - Cylinder(2, 4), "pin": Cylinder(1.99, 4)},
                           dimensions=dims, fits=[p.Fit("seat", "clearance", "bore", "pin", (0.001, 0.1))])

        def test_rejects_open_and_displaced_stl_triangles(self):
            exact = Box(2, 2, 2).solids()[0]
            groups = list(meshes.facet_groups(exact, 0.03))
            triangles = np.concatenate([facets for facets, _ in groups])
            with self.assertRaisesRegex(ValueError, "open"):
                meshes.check_mesh(triangles[1:])
            with self.assertRaisesRegex(ValueError, "exceeds"):
                meshes.check_deviation(groups, exact, triangles + (4, 0, 0), 0.03)

            cylinder = Cylinder(1, 2).solids()[0]
            angles = np.arange(3) * (2 * np.pi / 3)
            coarse = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(3)))[None, :, :]
            with self.assertRaisesRegex(ValueError, "exceeds"):
                meshes.check_deviation([(coarse, None)], cylinder, coarse, 0.03)

        def test_stl_rejects_crossing_or_coplanar_closed_skins(self):
            cube = Box(2, 2, 2).solids()[0]
            first = np.concatenate([facets for facets, _ in meshes.facet_groups(cube, 0.03)])
            self.assertAlmostEqual(meshes.check_mesh(first), 8)
            self.assertAlmostEqual(meshes.check_mesh(np.concatenate([first, first + (3, 0, 0)])), 16)
            with self.assertRaisesRegex(ValueError, "more than one fan"):
                meshes.check_mesh(np.concatenate([first, first + (2, 2, 2)]))
            for offset in ((1, 0.1, 0.2), (1, 0.1, 0)):
                with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "intersecting STL triangles"):
                    meshes.check_mesh(np.concatenate([first, first + offset]))

        def test_adaptive_bound_for_a_non_cylindrical_curved_face(self):
            report = self.write({"cone": Solid.make_cone(0.25, 0.14, 0.31)})["bodies"]["cone"]["stl"]
            self.assertGreater(report["adaptive_triangles"], 0)
            self.assertLessEqual(report["surface_bound_mm"], 0.03)

        def test_normal_sphere_gets_a_continuous_surface_bound(self):
            mesh = self.write({"ball": Sphere(5)})["bodies"]["ball"]["stl"]
            self.assertTrue(mesh["closed"])
            self.assertEqual(mesh["adaptive_triangles"], 0)
            self.assertLess(mesh["surface_bound_mm"], 0.015)

        def test_drawing_extent_labels_match_the_arrow_geometry(self):
            paths = [[(0, 0), (20, 0), (20, 10), (0, 10), (0, 0)]]
            values = {name: {"cad": value, "kind": kind, "unit": "mm", "measurement": "assumed"}
                      for name, value, kind in (("assembly.x", 20, "extent"), ("assembly.y", 20, "extent"),
                                                ("inner.x", 6, "extent"), ("bore", 4, "diameter"))}
            for name in ("assembly.y", "inner.x", "bore"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "extent"):
                    draw_view(Paper(), View("Plan", Plane.XY, axes=(name, None)), paths, [], 24, {}, values)
            paper = Paper()
            draw_view(paper, View("Plan", Plane.XY, axes=("assembly.x", None)), paths, [], 24, {}, values)
            self.assertTrue(any("20" in label[2] for label in paper.labels))

        def test_a4_drawing_roundtrips_labels_and_assumed_dimensions(self):
            self.readings({"name": "plate.x", "value": 16.1, "tolerance": 0.2, "where": "top image span",
                           "kind": "reference", "source": "sheet A", "uncertainty_mm": 0.4})
            drawing = Drawing("Plate", (View("Plan", Plane.XY, axes=("plate.x", "plate.y"),
                                              cut_line=CutLine("A", (-9, 0), (9, 0))),
                                         View("Section A-A", Plane.XZ, cut=True)))
            report = self.write({"plate": Box(16, 15, 4)}, drawing=drawing)
            self.assertEqual(report["dimensions"]["plate.x"]["uncertainty_mm"], 0.4)
            self.assertEqual(report["drawing"], [{"svg": "drawing.svg", "dxf": "drawing.dxf"}])
            folder = self.root / "checked"
            svg = (folder / "drawing.svg").read_text()
            self.assertIn('width="297mm" height="210mm"', svg)
            self.assertIn("16.10 ±0.2 A", svg)
            doc = ezdxf.readfile(folder / "drawing.dxf")
            self.assertEqual(doc.units, ezdxf.units.MM)
            paper = doc.layout("A4 Drawing")
            self.assertEqual((paper.dxf_layout.dxf.paper_width, paper.dxf_layout.dxf.paper_height), (297, 210))
            self.assertIn("ASSUMED", [item.dxf.text for item in paper.query("TEXT")])
            self.assertFalse(doc.audit().errors)

        def test_section_names_cannot_collide_case_insensitively(self):
            solid = Box(15, 6, 3).solids()[0]
            with patch.object(p, "ExportSVG") as writer:
                with self.assertRaisesRegex(ValueError, "section names.*case-insensitive"):
                    p.write_sections(self.root, {"block": solid}, {"Plan": Plane.XY, "PLAN": Plane.XY})
            writer.assert_not_called()

        def test_section_metadata_records_a_rotated_drawing_basis(self):
            shape = Box(15, 6, 3).solids()[0]
            standard = Plane.XY
            rotated = Plane((0, 0, 0), x_dir=(0, 1, 0), z_dir=(0, 0, 1))
            rows = p.write_sections(self.root, {"block": shape}, {"standard": standard, "rotated": rotated})
            a, b = rows["standard"], rows["rotated"]
            self.assertEqual(a["areas_mm2"], b["areas_mm2"])
            self.assertEqual(a["normal"], b["normal"])
            self.assertEqual(a.get("x_dir"), (1, 0, 0))
            self.assertEqual(b.get("x_dir"), (0, 1, 0))
            self.assertEqual(b.get("y_dir"), (-1, 0, 0))
            self.assertEqual(b.get("svg_y"), "negative plane Y")

        def test_sheet_keeps_digits_required_by_the_tolerance(self):
            self.readings({"name": "slab.z", "value": 1.000000004, "tolerance": 1e-9, "where": "parallel faces"})
            drawing = Drawing("Slab", (View("Front", Plane.XZ, axes=(None, "slab.z")),))
            self.write({"slab": Box(5, 5, 1.000000004)}, drawing=drawing)
            folder = self.root / "checked"
            lines = (folder / "measurements.md").read_text().splitlines()
            row = next(line for line in lines if line.startswith("| slab.z"))
            self.assertEqual(row.count("1.000000004 mm"), 2)
            self.assertIn("1.000000004 ±1e-09", (folder / "drawing.svg").read_text())

        def test_sheet_keeps_multiline_locations_in_one_row(self):
            self.readings({"name": "slab.z", "value": 1, "tolerance": 0.01,
                           "where": "station A\rstation B\r\nstation C\nstation D | vertical"})
            self.write({"slab": Box(5, 5, 1)})
            sheet = (self.root / "checked" / "measurements.md").read_bytes()
            self.assertNotIn(b"\r", sheet)
            self.assertIn(b"station A station B station C station D \\| vertical |", sheet)

        def test_thread_families_make_valid_internal_and_external_solids(self):
            metric = ThreadProfile.metric(12, 1.5, play_mm=0.16)
            pipe = ThreadProfile.parallel_pipe("G1/4", play_mm=0.16, hand="left")
            profiles = (metric, replace(metric, hand="left"), pipe, replace(pipe, hand="right"))
            for thread in profiles:
                with self.subTest(thread=thread.designation, hand=thread.hand):
                    length = 3.6 * thread.pitch_mm
                    core = thread.external(length - thread.pitch_mm)
                    collar = thread.internal(Solid.make_cylinder(9, length), length)
                    self.assertTrue(core.is_valid and collar.is_valid)
                    self.assertGreater(len(core.faces()), 6)
                    self.assertGreater(len(collar.faces()), 6)
                    mate = ScrewMate("test", "core", "collar", thread, 4, (0.04, 0.13))
                    removal = mate.removal()["screw"]
                    sign = 1 if thread.hand == "right" else -1
                    self.assertEqual(removal["pitch_mm"], sign * thread.pitch_mm)
                    self.assertAlmostEqual(removal["turns"] * removal["pitch_mm"], 4)

        def test_internal_thread_refuses_a_blank_with_no_stock_at_the_flanks(self):
            thread = ThreadProfile.parallel_pipe("G1/4", play_mm=0.16, hand="left")
            length = 2.7 * thread.pitch_mm
            ring = Solid.make_cylinder(9, length) - Solid.make_cylinder(7, length)
            with self.assertRaisesRegex(ValueError, "internal thread: helical flanks missing"):
                thread.internal(ring, length)


if __name__ == "__main__":
    unittest.main()
