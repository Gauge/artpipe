"""Geometry regressions for keyed, hollow and serialized print pieces."""

from importlib.util import find_spec
import os
from pathlib import Path
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
AVAILABLE = all(find_spec(name) for name in ("manifold3d", "trimesh", "rtree", "embreex", "numba", "PIL"))
if AVAILABLE:
    import manifold3d as mf
    import numpy as np
    import trimesh

    from paths import entry_name
    from workbench.printprep_export import CORE, export, filename
    from workbench.printprep_fit import split_to_fit
    from workbench.printprep_geometry import bound_distance, from_solid, ray_features, topology
    from workbench.printprep_ops import Job, hollow, solidify, split, verify
    from workbench.printprep_repair import exact_worker, repair_crossed_shell


@unittest.skipUnless(AVAILABLE, "print preparation geometry dependencies")
class PrintPreparation(unittest.TestCase):
    def settings(self, technology="fff"):
        return {"technology": technology, "nozzle_mm": 0.4, "min_drain_mm": 0.75, "min_wall_mm": 0.6,
                "min_detail_mm": 0.4, "layer_mm": 0.15, "overhang_degrees": 45}

    def make_job(self, source, technology="fff"):
        return solidify({name: from_solid(solid) for name, solid in source.items()},
                        {"target_height_mm": 20}, self.settings(technology),
                        groups=None, patch_mm=0, distance_mm=0.05, name="figure")

    def test_export_stl_names_are_portable(self):
        used = set()
        names = ("NUL", "com1.back cap", "LPT²", "flat base", "FLAT BASE", "piece-NUL")
        files = [filename(name, used) for name in names]
        for leaf in files:
            self.assertEqual(entry_name(leaf, "STL"), leaf)
        self.assertEqual(len({leaf.casefold() for leaf in files}), len(names))
        self.assertEqual(files[3], "flat-base.stl")

    def test_inspects_open_surfaces_and_refuses_unsafe_repairs(self):
        thin = mf.Manifold.cube((4, 4, .25))
        mesh = from_solid(thin)
        self.assertGreater(ray_features(mesh, .6, .4)["walls"]["below_threshold_samples"], 0)
        mesh.update_faces(mesh.face_normals[:, 2] < .9)
        info = topology(mesh)
        self.assertEqual(info["open_edges"], 4)
        self.assertEqual(info["simple_boundary_loops"], 1)
        with self.assertRaisesRegex(ValueError, "open edges"):
            solidify({"thin": mesh}, {}, self.settings(), groups=None,
                     patch_mm=0, distance_mm=0.05, name="fixture")

    def test_named_key_keeps_fit_and_export_after_bundle_roundtrip(self):
        base = mf.Manifold.cube((18, 14, 11)).translate((-9, -7, 0))
        cap = mf.Manifold.cube((12, 12, 12)).translate((-6, -6, 8))
        job = self.make_job({"base": base, "cap": cap})
        job = split(job, piece=None, mode="auto", joint=["base", "cap"], normal=None, offset=None,
                    radius=2.8, depth=2.9, play=0.24, anchor=None)
        self.assertEqual(job.joints[0]["source_joint"], ["base", "cap"])
        self.assertLess(job.joints[0]["possible_yaw_within_degrees"], 15)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "keyed.npz"
            job.save(path)
            job = Job.load(path)
            folder = Path(tmp) / "print"
            checks = export(job, folder, 20, (100, 100))
            for row in checks["pieces"].values():
                mesh = trimesh.load_mesh(folder / row["stl"])
                self.assertTrue(mesh.is_volume)
                self.assertGreater(mesh.volume, 0)
            with ZipFile(folder / "plate.3mf") as plate:
                model = ET.fromstring(plate.read("3D/3dmodel.model"))
            self.assertEqual(model.attrib["unit"], "millimeter")
            self.assertEqual([e.attrib["name"] for e in model.findall(f".//{{{CORE}}}object")],
                             ["figure--peg", "figure--socket"])
            self.assertEqual(checks["layout"]["figure--peg"]["tray_xy_mm"], [10, 10])
        self.assertTrue(checks["assembly"]["source_to_printed_surface_with_drain_bores_excluded"]["passed"])
        self.assertFalse(bound_distance(from_solid(base), from_solid(base.translate((0, 0, .15))), .05)["passed"])

    def test_two_drains_open_a_resin_cavity_after_serialization(self):
        stock = mf.Manifold.cube((20, 18, 16))
        job = self.make_job({"body": stock}, "resin")
        drains = [{"from_mm": [x, 6, -3], "to_mm": [x, 6, 5], "diameter_mm": 2}
                  for x in (5, 14)]
        with self.assertRaisesRegex(ValueError, "two disjoint"):
            hollow(job, piece="body", wall=2, step=0.8, drains=drains[:1], diameter=None)
        job = hollow(job, piece="body", wall=2, step=0.8, drains=drains, diameter=None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hollow.npz"
            job.save(path)
            checks = verify(Job.load(path))
        self.assertEqual(checks["pieces"]["body"]["sealed_cavities"], 0)
        self.assertTrue(checks["hollows"]["body"]["minimum_distance_check"]["passed"])
        self.assertLess(checks["pieces"]["body"]["volume_mm3"], stock.volume())
        self.assertEqual(len(checks["hollows"]["body"]["drains"]), 2)
        self.assertTrue(np.isclose(checks["hollows"]["body"]["drains"][0]["entry_mm"][2], 0))
        trapped = self.make_job({"body": stock - mf.Manifold.cube((4, 4, 4)).translate((5, 5, 5))}, "resin")
        with self.assertRaisesRegex(ValueError, "sealed cavities"):
            verify(trapped)

    def test_self_crossed_closed_tube_is_repaired_with_bounded_motion(self):
        t = np.arange(72) * (2 * np.pi / 72)
        path = np.c_[3*np.sin(t), 2.5*np.sin(2*t), .24*np.cos(t)]
        side = np.c_[5*np.cos(2*t), -3*np.cos(t), np.zeros(len(t))]
        side /= np.linalg.norm(side, axis=1)[:, None]
        ring = np.arange(12) * (2*np.pi/12)
        vertices = path[:, None] + .55 * (side[:, None] * np.cos(ring)[None, :, None] +
                                          np.sin(ring)[None, :, None] * [0, 0, 1])
        faces = []
        for i in range(len(t)):
            for j in range(len(ring)):
                a = i*len(ring) + j
                b = i*len(ring) + (j+1) % len(ring)
                c = ((i+1) % len(t))*len(ring) + j
                d = ((i+1) % len(t))*len(ring) + (j+1) % len(ring)
                faces.extend([(a, b, c), (b, d, c)])
        source = trimesh.Trimesh(vertices.reshape(-1, 3), faces, process=False)
        if source.volume < 0:
            source.invert()
        with self.assertRaisesRegex(ValueError, "needs --crossing-python"):
            solidify({"folded": source}, {}, self.settings(), groups=None,
                     patch_mm=0, distance_mm=0.05, name="fixture")
        python = os.environ.get("ARTPIPE_TEST_CROSSING_PYTHON")
        if not python:
            self.skipTest("set ARTPIPE_TEST_CROSSING_PYTHON to exercise opt-in CGAL repair")
        self.assertGreater(len(exact_worker(python, "audit", source)["crossings"]), 0)
        with self.assertRaisesRegex(ValueError, "exceeds or cannot certify"):
            repair_crossed_shell(source, "folded tube", .001, python)
        repaired, info = repair_crossed_shell(source, "folded tube", 1.3, python)
        self.assertTrue(from_solid(repaired).is_volume)
        self.assertEqual(len(exact_worker(python, "audit", from_solid(repaired))["crossings"]), 0)
        self.assertNotIn("igl", sys.modules)
        self.assertLessEqual(info["surface_bound_mm"], 1.300001)

    def test_repeated_fit_cuts_keep_earlier_keys_and_check_the_assembled_stack(self):
        job = self.make_job({"tower": mf.Manifold.cube((14, 12, 38))})
        job = split_to_fit(job, max_z=16, bed=(80, 80), gap=8, radius=1.8, depth=2.5, play=.22)
        self.assertGreaterEqual(len(job.joints), 2)
        self.assertTrue(all(np.ptp(np.reshape(piece.bounding_box(), (2, 3)), axis=0)[2] <= 16
                            for piece in job.pieces.values()))
        self.assertEqual(len(job.pieces), 1 + len(job.joints))
        checks = verify(job)
        self.assertTrue(all(row["straight_insertion_clear"] for row in checks["joints"]))
