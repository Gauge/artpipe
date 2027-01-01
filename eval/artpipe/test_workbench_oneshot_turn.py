import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from capabilities.retexture import raster
from workbench import oneshot_turn


class OneShotTurnTests(unittest.TestCase):
    def test_keeps_source_pixels_and_builds_depth_along_upright_axis(self):
        size, scale, pitch = 96, 60, 24.
        angle = np.deg2rad(pitch)
        s, c = np.sin(angle), np.cos(angle)
        body = trimesh.creation.cylinder(radius=.23, height=.85, sections=64)
        body.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))

        def camera(mesh):
            x, y, z = mesh.vertices.T
            xy = np.stack([x, -(c * y - s * z)], axis=1) * scale + size / 2
            return xy[mesh.faces], -(s * y + c * z)[mesh.faces]

        def project(mesh):
            return raster.silhouette(camera(mesh)[0], (size, size))

        mask = project(body)
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        rgba[mask] = [120, 80, 20, 255]
        rgba[39:45, 44:49, :3] = [12, 91, 190]
        span = np.ptp(np.argwhere(mask), axis=0).max() + 1
        with tempfile.TemporaryDirectory() as directory:
            source, out = (Path(directory) / "cutout.png", Path(directory) / "completion.glb")
            Image.fromarray(rgba).save(source)
            report = oneshot_turn.complete(source, out, pitch, span / scale * 1000)
            self.assertTrue(report["ok"])
            self.assertGreater(report["rotation_support_pct"], 90)
            scene = trimesh.load_scene(out, process=False)
            result = scene.to_mesh()
            np.testing.assert_array_equal(project(result), mask)
            self.assertGreater(np.ptp(result.vertices[:, 2]), .35)
            self.assertLess(np.ptp(result.vertices[:, 2]), .55)
            observed = scene.geometry["observed"]
            xy, z = camera(observed)
            triangle, weights, _, _ = raster.fill(xy, (size, size), z)
            np.testing.assert_array_equal(triangle >= 0, mask)
            uv = (observed.visual.uv[observed.faces[triangle[mask]]] * weights[mask, :, None]).sum(axis=1)
            u, v = np.floor(uv * [size, -size] + [0, size]).astype(int).T
            texture = np.asarray(observed.visual.material.baseColorTexture)
            np.testing.assert_array_equal(texture[v, u], rgba[mask, :3])
            data = out.read_bytes()
            json_size = struct.unpack_from("<I", data, 12)[0]
            gltf = json.loads(data[20:20 + json_size])
            self.assertIn("KHR_materials_unlit", gltf["extensionsUsed"])

    def test_border_cannot_silently_define_a_turning_profile(self):
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba[:20, 8:24, 3] = 255
        with tempfile.TemporaryDirectory() as directory:
            source, out = (Path(directory) / "cutout.png", Path(directory) / "completion.glb")
            Image.fromarray(rgba).save(source)
            with self.assertRaisesRegex(ValueError, "border"):
                oneshot_turn.complete(source, out, 24.)
            self.assertFalse(out.exists())

    def test_turned_depth_follows_an_off_centre_cutout(self):
        y, x = np.indices((192, 192))
        centred = (x - 96) ** 2 + (y - 96) ** 2 <= 16 ** 2
        off_centre = np.roll(centred, -65, axis=0)
        near, far, coverage = oneshot_turn.turn_layers(centred, 100, 24)
        moved_near, moved_far, moved_coverage = oneshot_turn.turn_layers(off_centre, 100, 24)
        self.assertGreater(coverage, .9)
        self.assertAlmostEqual(coverage, moved_coverage, places=6)
        np.testing.assert_allclose((near - far)[centred], (moved_near - moved_far)[off_centre])

    def test_partial_alpha_cannot_silently_become_opaque(self):
        rgba = np.zeros((32, 32, 4), dtype=np.uint8)
        rgba[8:24, 8:24, 3] = 180
        with tempfile.TemporaryDirectory() as directory:
            source, out = (Path(directory) / "cutout.png", Path(directory) / "completion.glb")
            Image.fromarray(rgba).save(source)
            with self.assertRaisesRegex(ValueError, "binary alpha"):
                oneshot_turn.complete(source, out, 24.)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
