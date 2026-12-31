import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import acceptance
import registry
from capabilities.clothbake import plan, run

SPEC = registry.PLUGINS["clothbake"]

# The unit 2x2 grid hangs from a longest rest edge of sqrt(2), which lifts a 0.2 m
# proxy to the radius a dipping face must clear: sqrt(radius**2 + reach).
CONTACT_SHELL = math.sqrt(.2**2 + 2/3)


def job(**kwargs):
    return registry.normalize(dict(kind="clothbake", seed=17, **kwargs))


class Cloth(unittest.TestCase):
    def test_contact_and_pins(self):
        for cols in (3, 5):
            step = job(grid=[cols, 3], pins=[0, cols-1], frames=3, size=20, iterations=2,
                       proxies=[dict(radius=.2, centers=[[0, .5, -.4], [0, .5, -.05]])])
            rest, faces = run.mesh(step, None)
            frames, metrics = run.simulate(step, rest, faces)
            self.assertEqual(frames.shape, (3, 3*cols, 3))
            self.assertTrue((frames[:, step["pins"]] == rest[step["pins"]]).all())
            self.assertGreater(frames[-1, cols+cols//2, 2], 0)
            self.assertGreater(metrics["loop_jump"], 0)

    def test_the_sheet_can_show_coloured_cloth_and_its_spheres(self):
        from PIL import Image
        shown = {}
        for name, more in (("plain", {}), ("red", dict(color="#C04030")), ("ball", dict(color="#C04030", draw_proxies=True))):
            step = job(grid=[5, 5], pins=[0, 4], frames=2, size=80, angles=[90], proxies=[dict(radius=.2, centers=[[0, .5, -.9], [0, .5, -.6]])], **more)
            registry.validate(step)
            with TemporaryDirectory() as folder:
                run.run(step, Path(folder), None, None)
                with Image.open(Path(folder)/"sheet.png") as image:
                    pixels = np.asarray(image).astype(int)
            shown[name] = pixels[pixels[..., 3] > 0]
        grey = {k: np.ptp(v[:, :3], axis=1) < 24 for k, v in shown.items()}
        self.assertTrue(grey["plain"].all())
        self.assertFalse(grey["red"].any())
        self.assertGreater(grey["ball"].sum(), 200)
        with self.assertRaisesRegex(ValueError, "color"):
            registry.validate(job(pins=[0], color="red"))

    def test_the_sheet_shows_a_ball_only_where_it_comes_through(self):
        from PIL import Image
        # A slanted cloth, nearer at the top. The ball is behind it, though nearer than the middle of its triangles.
        for z, slant, ball, radius, through in ((.1, 0, [-.2, .7, 0], .2, 1), (-.6, 1.2, [-.2, .85, .2], .12, 0)):
            step = job(grid=[2, 2], pins=[0, 1, 2, 3], frames=2, size=80, color="#C04030", draw_proxies=True,
                       angles=[0], proxies=[dict(radius=radius, centers=[ball])])
            rest, faces = run.mesh(step, None)
            frames = np.stack([rest + rest[:, 1:2]*[0, 0, slant] + [0, 0, z]]*2)
            share = run.shown_through(step, frames, faces)
            with TemporaryDirectory() as folder:
                run.sheet(step, frames, faces, Path(folder))
                with Image.open(Path(folder)/"sheet.png") as image:
                    pixels = np.asarray(image).astype(int)
            pixels = pixels[pixels[..., 3] > 200]
            grey = (np.ptp(pixels[:, :3], axis=1) < 24).sum()
            if through:     # the circle where the cloth cuts the ball
                self.assertAlmostEqual(share, math.pi*(.2**2-z**2), delta=.01)
                self.assertGreater(grey, 50)
                measured = SimpleNamespace(measure=lambda *_: dict(shown_through=share))
                with self.assertRaises(acceptance.Rejected):
                    acceptance.Gates(dict(max_shown_through=.01), {}).measure(SPEC, measured, None)
            else:
                self.assertEqual((share, grey), (0, 0))

    def test_a_raised_camera_looks_down(self):
        from PIL import Image
        np.testing.assert_allclose(run.camera(90, 30), [math.cos(math.pi/6), .5, 0], atol=1e-12)
        spots = []
        for elevation in (0, 40):
            step = job(grid=[3, 3], pins=[0], frames=2, size=80, angles=[0], elevation=elevation)
            with TemporaryDirectory() as folder:
                run.run(step, Path(folder), None, None)
                with Image.open(Path(folder)/"sheet.png") as image:
                    spots.append(np.ptp(np.nonzero(np.asarray(image)[:, :80, 3])[0]))
        self.assertLess(spots[1], spots[0]*.9)  # an upright sheet looks shorter from above

    def test_a_cloth_that_hangs_still_is_told_and_wind_shows_folds(self):
        from PIL import Image
        for wind, still in ((0, True), (6, False)):
            step = job(pins=[0, 2, 4, 6, 8], size=48, angles=[0], acceleration=[wind/3, -9.81, wind])
            with TemporaryDirectory() as folder:
                run.run(step, Path(folder), None, None)
                self.assertEqual(bool(run.warnings(step, Path(folder))), still)
                with Image.open(Path(folder)/"sheet.png") as image:
                    last = np.asarray(image)[:, -48:].astype(int)
            tones = last[..., 0][last[..., 3] == 255]
            self.assertEqual(np.ptp(np.percentile(tones, (5, 95))) < 5, still)

    def test_threshold(self):
        with TemporaryDirectory() as folder:
            step = job(grid=[3, 3], pins=[0], frames=2, size=20)
            path = run.run(step, Path(folder), None, None)
            self.assertTrue(run.measure(step, path)["fixed_indices"])
            with self.assertRaises(acceptance.Rejected):
                acceptance.Gates(dict(max_loop_jump=0), {}).measure(SPEC, run, path)

    def test_faces_clear_the_proxy_not_only_vertices(self):
        # A coarse grid draped over a moving sphere used to cross it with faces.
        step = job(pins=[0, 4, 8], frames=8, fps=8, size=20, acceleration=[0, -9, 0],
                   proxies=[dict(radius=.24, centers=[[-.3, .5, -.32], [.3, .5, .02]])])
        rest, faces = run.mesh(step, None)
        frames, _ = run.simulate(step, rest, faces)
        self.assertEqual(run.intersections(step, frames, faces), 0)

    def write_mesh(self, document, pins=(0,), **options):
        """Return a step and resolver that feed one mesh document to run.mesh."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "mesh.json"
        path.write_text(json.dumps(document))
        return job(pins=list(pins), mesh="mesh.json", **options), path

    def test_mesh_document_supplies_its_own_vertices_and_triangles(self):
        step, path = self.write_mesh({"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
                                      "triangles": [[0, 1, 2], [1, 3, 2]]})
        xyz, faces = run.mesh(step, lambda name: path)
        self.assertEqual(xyz.tolist(), [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        self.assertEqual(faces.tolist(), [[0, 1, 2], [1, 3, 2]])

    def test_grid_spans_one_metre_left_to_right_then_top_to_bottom(self):
        rest, _ = run.mesh(job(grid=[3, 3], pins=[0]), None)
        self.assertEqual(rest.tolist(), [[-.5, 1, 0], [0, 1, 0], [.5, 1, 0],
                                         [-.5, .5, 0], [0, .5, 0], [.5, .5, 0],
                                         [-.5, 0, 0], [0, 0, 0], [.5, 0, 0]])
        rest, _ = run.mesh(job(grid=[3, 2, .05, .25], pins=[0]), None)
        self.assertEqual(rest.tolist(), [[-.025, .25, 0], [0, .25, 0], [.025, .25, 0],
                                         [-.025, 0, 0], [0, 0, 0], [.025, 0, 0]])

    def test_grid_triangulates_every_cell_once(self):
        cols, rows = 3, 3
        _, faces = run.mesh(job(grid=[cols, rows], pins=[0]), None)
        self.assertEqual(len(faces), 2*(cols-1)*(rows-1))
        edges = set()
        for tri in faces.tolist():
            self.assertEqual(len(set(tri)), 3)
            edges.update((min(u, v), max(u, v))
                         for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])))
        lattice = {(j*cols+i, j*cols+i+1) for j in range(rows) for i in range(cols-1)}
        lattice |= {(j*cols+i, (j+1)*cols+i) for j in range(rows-1) for i in range(cols)}
        diagonal = {(j*cols+i+1, (j+1)*cols+i) for j in range(rows-1) for i in range(cols-1)}
        self.assertEqual(edges, lattice | diagonal)

    def test_malformed_mesh_documents_are_rejected_with_the_documented_error(self):
        documents = [
            ("flat vertices", {"vertices": [0, 0, 0], "triangles": [[0, 1, 2]]}, (0,)),
            ("stacked vertices", {"vertices": [[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                                               [[0, 0, 1], [1, 0, 1], [0, 1, 1]],
                                               [[0, 1, 0], [0, 1, 1], [1, 0, 0]]],
                                  "triangles": [[0, 1, 2]]}, (0,)),
            ("non-finite vertex", {"vertices": [[0, 0, 0], [1, 0, 0], [float("nan"), 0, 0]],
                                   "triangles": [[0, 1, 2]]}, (0,)),
            ("triangles of the wrong width",
             {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
              "triangles": [[1, 2], [3, 4]]}, (0,)),
            ("fractional triangle indices",
             {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "triangles": [[1.5, 2, 3]]}, (0,)),
            ("negative triangle index",
             {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "triangles": [[0, -1, 2]]}, (0,)),
            ("triangle index past the last vertex",
             {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "triangles": [[0, 1, 3]]}, (0,)),
            ("pin past the last vertex",
             {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "triangles": [[0, 1, 2]]}, (3,)),
        ]
        for label, document, pins in documents:
            with self.subTest(document=label):
                step, path = self.write_mesh(document, pins=pins)
                with self.assertRaises(ValueError) as raised:
                    run.mesh(step, lambda name: path)
                self.assertEqual(str(raised.exception),
                                 "Expected finite xyz vertices, valid triangle indices and pins")

    def test_degenerate_rest_triangle_is_rejected(self):
        step, path = self.write_mesh({"vertices": [[1, 0, 0], [1, 1, 0], [1, 2, 0]],
                                      "triangles": [[0, 1, 2]]})
        with self.assertRaises(ValueError) as raised:
            run.mesh(step, lambda name: path)
        self.assertEqual(str(raised.exception), "Degenerate rest triangle")

    def test_edge_weight_counts_the_free_endpoints(self):
        edges = np.array([[0, 1], [2, 3]])
        (a, b, _, weight), = run.batches(edges, np.array([True, True, False, True]))
        self.assertEqual(a.tolist(), [0, 2])
        self.assertEqual(b.tolist(), [1, 3])
        self.assertEqual(weight.ravel().tolist(), [2, 1])

    def test_proxy_centre_walks_the_whole_path(self):
        step = job(pins=[0], proxies=[dict(radius=.3, centers=[[0, 0, 0], [0, 1, 0],
                                                                [2, 0, 0], [2, 1, 0], [4, 1, 0]])])
        for t, centre in ((0, [0, 0, 0]), (7/8, [3, 1, 0]), (1, [4, 1, 0])):
            with self.subTest(t=t):
                (point, radius), = run.spheres(step, t)
                self.assertEqual(point.tolist(), centre)
                self.assertEqual(radius, .3)

    def test_free_vertex_rests_on_the_contact_shell(self):
        step = job(grid=[2, 2], pins=[0, 1, 2], frames=3, size=20, acceleration=[0, 0, 0],
                   iterations=1, proxies=[dict(radius=.2, centers=[[.5, .6, 0]])])
        rest, faces = run.mesh(step, None)
        frames, _ = run.simulate(step, rest, faces)
        for frame in frames[1:]:
            self.assertAlmostEqual(float(np.linalg.norm(frame[3] - [.5, .6, 0])), CONTACT_SHELL, places=9)

    def test_vertex_at_a_proxy_centre_is_pushed_out_along_plus_z(self):
        step = job(grid=[2, 2], pins=[0, 1, 2], frames=2, substeps=1, iterations=1, size=20,
                   acceleration=[0, 0, 0], proxies=[dict(radius=.2, centers=[[.5, 0, 0]])])
        rest, faces = run.mesh(step, None)
        frames, _ = run.simulate(step, rest, faces)
        np.testing.assert_allclose(frames[-1, 3], [.5, 0, CONTACT_SHELL], atol=1e-12)

    def test_damping_slows_an_unanchored_body(self):
        document = {"vertices": [[0, 1, 0], [.1, 1, 0], [0, 1.1, 0], [0, 0, 0], [.1, 0, 0], [0, .1, 0]],
                    "triangles": [[0, 1, 2], [3, 4, 5]]}
        drops = {}
        for damping in (0, .9):
            step, path = self.write_mesh(document, frames=6, substeps=2, damping=damping)
            rest, faces = run.mesh(step, lambda name: path)
            frames, _ = run.simulate(step, rest, faces)
            drops[damping] = float(frames[0, 3:, :].mean(axis=0)[1] - frames[-1, 3:, :].mean(axis=0)[1])
        self.assertLess(drops[.9], drops[0])

    def test_memory_keeps_the_cut(self):
        falls = {}
        for memory in (0, .05):
            step = job(grid=[3, 3], pins=[0], frames=8, memory=memory)
            rest, faces = run.mesh(step, None)
            frames, _ = run.simulate(step, rest, faces)
            falls[memory] = float(np.linalg.norm(frames[-1] - rest, axis=1).mean())
        self.assertLess(falls[.05], .5 * falls[0])

    def test_cloth_falls_under_gravity(self):
        step = job(grid=[5, 5], pins=[0, 4], frames=12, size=20)
        rest, faces = run.mesh(step, None)
        frames, _ = run.simulate(step, rest, faces)
        self.assertLess(frames[-1, 12, 1], rest[12, 1])
        self.assertLess(frames[-1, 24, 1], rest[24, 1])

    def test_solver_holds_the_cloth_near_its_rest_length(self):
        step = job(grid=[5, 5], pins=[0, 4], frames=3, size=20, iterations=16)
        rest, faces = run.mesh(step, None)
        _, metrics = run.simulate(step, rest, faces)
        self.assertGreaterEqual(metrics["stretch"], 0)
        self.assertLess(metrics["stretch"], .05)

    def test_intersections_count_a_proxy_that_arrives_with_the_last_frame(self):
        step = job(grid=[5, 5], pins=[0, 24], frames=2, size=20, fps=8, acceleration=[0, -9, 0],
                   proxies=[dict(radius=.3, centers=[[0, .5, -3], [0, .5, 0]])])
        rest, faces = run.mesh(step, None)
        frames, _ = run.simulate(step, rest, faces)
        self.assertGreater(run.intersections(step, frames, faces), 0)

    def test_a_face_touching_the_proxy_boundary_is_not_counted(self):
        # The count is strict: a face whose closest point sits exactly on the
        # tolerance boundary radius*(1-1e-9) touches the proxy without entering.
        edge = 1 - 1e-9
        step = job(pins=[0], proxies=[dict(radius=1, centers=[[0, 0, 0]])])
        faces = np.array([[0, 1, 2]])
        touching = np.array([[[0, 0, edge], [1, 0, edge], [0, 1, edge]]]*2)
        self.assertEqual(run.intersections(step, touching, faces), 0)
        self.assertEqual(run.intersections(step, touching*.5, faces), 2)

    def test_the_bake_reports_the_intersections_of_its_exported_frames(self):
        step = job(grid=[3, 3], pins=[0], frames=3, size=20)
        with TemporaryDirectory() as folder:
            data = json.loads(run.run(step, Path(folder), None, None).read_text())
        self.assertEqual(data["metrics"]["intersections"],
                         run.intersections(step, np.asarray(data["frames"]), np.asarray(data["triangles"])))

    def measure_export(self, document):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "cloth.json"
            path.write_text(json.dumps(document))
            return run.measure(job(grid=[3, 3], pins=[0, 2, 6]), path)["fixed_indices"]

    def test_measure_rejects_an_unsafe_frame_stack(self):
        export = dict(frames=[[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]]*2,
                      triangles=[[0, 1, 2]], pins=[0, 2], metrics=dict(stretch=0.0, loop_jump=0.0))
        self.assertTrue(self.measure_export(export))
        self.assertFalse(self.measure_export(export | {"frames": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]}))
        self.assertFalse(self.measure_export(export | {"frames":
                         [[[float("nan"), 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]]*2}))
        self.assertFalse(self.measure_export(export | {"frames":
                         [[[[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]]*2]}))

    def test_measure_rejects_pin_drift(self):
        export = dict(frames=[[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                              [[.5, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]],
                      triangles=[[0, 1, 2]], pins=[0, 2], metrics=dict(stretch=0.0, loop_jump=0.0))
        self.assertFalse(self.measure_export(export))


class ClothPlanTests(unittest.TestCase):
    def test_grid_pin_and_proxy_boundaries_accept_valid_geometry(self):
        fixed = job(grid=[2, 3], pins=[0, 5], angles=[0, -90, 22.5], acceleration=[0, -9.81, .2],
                    proxies=[{"radius": .05, "centers": [[0, -1, 2.5], [.5, 0, 2]]}])
        self.assertIsNone(plan.validate(fixed))
        self.assertIsNone(plan.validate(fixed | {"grid": [3, 2, .05, .25]}))
        self.assertIsNone(plan.validate(fixed | {"mesh": "mesh.glb", "pins": [0, 8]}))
        self.assertIsNone(plan.validate(fixed | {"proxies": []}))
        self.assertTrue(plan.numbers([0, 1.2, -3], 3))
        for values in ([True, 1, 2], ["1", 2, 3], [float("nan"), 2, 3], [float("inf"), 0, 1], [0, 1], (0, 1, 2)):
            with self.subTest(values=values):
                self.assertFalse(plan.numbers(values, 3))

    def test_bad_vectors_grid_and_pin_limits_identify_the_offending_option(self):
        fixed = job(grid=[3, 2], pins=[0, 5])
        groups = [
            ("grid", [(3, 2), [1, 2], [2, 1], [2.0, 3], [3, 2, 0, .5], [3, 2, .5, 0],
                      [3, 2, -.01, .5], [3, 2, .5, -.01], [3, 2, .5], [3, 2, .5, .5, .5], [3, 2, float("nan"), .5]],
             "grid requires columns and rows >= 2 and optional positive width and height"),
            ("pins", [[], [-1], [6], [True], [1.0]], "pins must reference cloth vertices"),
            ("angles", [[], (45,), [float("inf")], ["90"], [False]], "expected camera angles in degrees"),
            ("acceleration", [[], [0, 0], [0, 0, 1, 0], [0, False, 1], [-1, 0, float("nan")]], "expected acceleration [x,y,z]"),
        ]
        for field, values, message in groups:
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError) as raised:
                    plan.validate(fixed | {field: value})
                self.assertEqual(str(raised.exception), message)

    def test_sphere_proxy_requires_a_positive_radius_and_finite_center_vectors(self):
        fixed = job(grid=[2, 2], pins=[0])
        for sphere in [
            4, {}, {"radius": float("inf"), "centers": [[0, 0, 0]]}, {"radius": True, "centers": [[0, 0, 0]]},
            {"radius": 0, "centers": [[0, 0, 0]]}, {"radius": -1, "centers": [[0, 0, 0]]},
            {"radius": 1, "centers": ([0, 0, 0],)}, {"radius": 1, "centers": []},
            {"radius": 1, "centers": [[0, 0]]}, {"radius": 1, "centers": [[0, 0, 0], [0, 0, 0, 0]]},
        ]:
            with self.subTest(sphere=sphere), self.assertRaises(ValueError) as raised:
                plan.validate(fixed | {"proxies": [sphere]})
            self.assertEqual(str(raised.exception), "expected a positive radius and centers [[x,y,z], ...]")
