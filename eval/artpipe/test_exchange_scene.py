"""Check Blender exchange frame rates, axes and evaluated shape samples."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_scene_checks import check_in_blender, run_checks


class ExchangeSceneTests(unittest.TestCase):
    def test_scene(self):
        run_checks(__file__)


if __name__ == "__main__":
    import numpy as np

    import exchange_scene as scene

    class ExchangeChecks(unittest.TestCase):
        def test_sequence_reports_exact_frame_shapes_in_file_axes(self):
            sc = scene.scene(23.976)
            with self.assertRaisesRegex(ValueError, "No finite mesh"):
                scene.evaluated(sc, 0, triangles=True)
            native = np.array([
                [[1, 2, 3], [2, 2, 3], [1, 4, 3]],
                [[4, 3, 8], [5, 3, 8], [4, 5, 8]],
                [[6, 4, 9], [7, 4, 9], [6, 6, 9]],
            ])
            scene.sequence(sc, native, np.array([[0, 1, 2]]))
            self.assertEqual((sc.frame_start, sc.frame_end), (0, 2))
            for frame, expected in enumerate(native):
                points, faces = scene.evaluated(sc, frame, triangles=True)
                np.testing.assert_allclose(scene.yup(points), expected)
                np.testing.assert_array_equal(faces, [[0, 1, 2]])
                np.testing.assert_allclose(points[0], expected[0, [0, 2, 1]] * [1, -1, 1])
            report = scene.facts(sc, "gltf")
            self.assertAlmostEqual(report["fps"], 23.976, places=5)
            self.assertEqual(report["frame_range"], [0, 2])
            self.assertEqual(report["expected_file_up"], "+Y")
            self.assertEqual(report["morphs"], ["sample_1", "sample_2"])
            self.assertEqual(report["vertices"], 3)
            self.assertEqual(report["bounds_m"], {"min": [1, 2, 3], "max": [2, 4, 3], "size": [1, 2, 0]})
            np.testing.assert_allclose(report["motion_bounds_m"], [
                [[1, 2, 3], [2, 4, 3]], [[4, 3, 8], [5, 5, 8]], [[6, 4, 9], [7, 6, 9]],
            ])

    check_in_blender(ExchangeChecks)
