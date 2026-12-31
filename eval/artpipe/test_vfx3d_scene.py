"""Check deterministic particle frames without running a fluid bake or a render."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, intercept_render, run_checks

ROOT = Path(__file__).resolve().parents[2]


class VfxSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import json

    import bpy
    import numpy as np

    class ParticleChecks(unittest.TestCase):
        def test_magic_ring_camera_frame_count_and_point_attributes(self):
            dest = Path(sys.argv[-1])
            (dest / "vfx3d.json").write_text(json.dumps({
                "samples": 2, "seed": 23, "threads": 1, "resolution": 32,
                "camera": "top", "palette": ["#804000", "#40AA80", "#FFFFFF"],
                "frames": 2, "overlap": 1, "effect": "magic_ring",
            }))
            rendered = []

            def render(*, write_still):
                sc = bpy.context.scene
                self.assertTrue(write_still)
                self.assertEqual((sc.render.resolution_x, sc.render.resolution_y, sc.render.threads), (32, 32, 1))
                self.assertEqual(tuple(sc.camera.location), (0., 0., 8.))
                self.assertAlmostEqual(sc.camera.data.ortho_scale, 4.8, places=5)
                self.assertEqual((sc.cycles.samples, sc.cycles.seed, sc.cycles.device), (2, 23, "CPU"))
                meshes = [o.data for o in sc.objects if o.type == "MESH" and o.name.startswith("Streaks")]
                self.assertEqual([len(m.vertices) for m in meshes], [102, 129, 65])
                for mesh in meshes:
                    self.assertEqual(len(mesh.attributes["Scale"].data), len(mesh.vertices))
                    self.assertEqual(len(mesh.attributes["Rotation"].data), len(mesh.vertices))
                    self.assertAlmostEqual(mesh.attributes["Scale"].data[0].vector.x, .048, places=6)
                rendered.append((Path(sc.render.filepath).relative_to(dest).as_posix(), sc.frame_current,
                                 tuple(meshes[0].vertices[0].co)))

            values = intercept_render(ROOT / "tools/artpipe/vfx3d_scene.py", dest, render)
            self.assertEqual([item[:2] for item in rendered],
                             [("frames/0000.png", 1), ("frames/0001.png", 2), ("frames/0002.png", 3)])
            self.assertNotEqual(rendered[0][2], rendered[1][2])
            self.assertNotEqual(rendered[1][2], rendered[2][2])
            np.testing.assert_allclose(values["linear"]("#804000"), [.2158605, .05126946, 0., 1.], atol=1e-6)

        def test_magic_ring_is_round_from_above_and_never_flatter_than_from_the_front(self):
            from vfx3d_scene import particles

            def shape(top):
                # The last 18, 17 and 17 streaks are the loose motes.
                arcs = [group[:-18] for group in particles("magic_ring", 23, .4, top)]
                points = np.array([p[0] for group in arcs for p in group])
                across = np.ptp(points[:, 0])
                return np.ptp(points[:, 1 if top else 2]) / across      # the image's vertical axis

            self.assertGreater(shape(True), .95)
            self.assertGreater(shape(True), shape(False))

        def test_particle_seed_replays_burst_and_gravity_paths(self):
            from vfx3d_scene import particles

            fixtures = [
                ("sparks", 64, [-.33185253, -.67338355, -.47796760], [.06844620, .02321402, .02321402]),
                ("explosion", 32, [-.45690607, -.92713780, .71671586], [.05498435, .01830254, .01830254]),
            ]
            for effect, count, expected_center, expected_size in fixtures:
                with self.subTest(effect=effect):
                    tails, cores, tips = particles(effect, 19, .65)
                    self.assertEqual([len(group) for group in (tails, cores, tips)], [count] * 3)
                    center, scale, _ = cores[0]
                    np.testing.assert_allclose(center, expected_center, atol=1e-6)
                    np.testing.assert_allclose(scale, expected_size, atol=1e-6)
                    np.testing.assert_allclose(tuple(cores[0][0]), tuple(particles(effect, 19, .65)[1][0][0]))
                    self.assertGreater((cores[0][0] - tails[0][0]).length, 0.)
                    self.assertGreater((tips[0][0] - cores[0][0]).length, 0.)
                    self.assertAlmostEqual(tips[0][1][0], cores[0][1][1])
            early = particles("sparks", 19, 0.)
            self.assertEqual([len(group) for group in early], [18, 18, 18])

    check_in_blender(ParticleChecks)
