"""Projection audits of pixel centers, repairs and actual GLB texture bytes."""
import io
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import projection
from test_glbcheck import _pack_glb


class ProjectionContracts(unittest.TestCase):
    def test_texel_coverage_keeps_boundary_centers_and_subpixel_centroid(self):
        uv = np.array([[.25, .25], [.875, .375], [.375, .875]])
        expected = [[2, 2, 2, 2, 2, 3, 3, 4], [2, 3, 4, 5, 6, 3, 4, 3]]
        for triangle in (uv, uv[::-1]):
            np.testing.assert_array_equal(projection.covered_samples(triangle, np.array([8, 6])), expected)
        edge = np.array([[.125, .125], [.875, .125], [.125, .875]])
        np.testing.assert_array_equal(projection.covered_samples(edge, np.array([4, 4])),
                                      [[0, 0, 0, 0, 1, 1, 1, 2, 2, 3], [0, 1, 2, 3, 0, 1, 2, 0, 1, 0]])
        tiny = np.array([[.98, .98], [1., .98], [.98, 1.]])
        np.testing.assert_array_equal(projection.covered_samples(tiny, np.array([8, 6])), [[5], [7]])
        overshoot = np.array([[1.000001, .8], [1.000009, .8], [1.000001, .81]])
        np.testing.assert_array_equal(projection.covered_samples(overshoot, np.array([8, 6])), [[4], [7]])
        thin = np.array([[.99998, 0.], [1.00001, 0.], [1.00001, .75]])
        rows, cols = projection.covered_samples(thin, np.array([60000, 6]))
        self.assertEqual(int(cols.max()), 59999)
        self.assertEqual(int(rows.max()), 1)
        rows, cols = projection.covered_samples(thin[:, ::-1], np.array([6, 60000]))
        self.assertEqual((int(rows.max()), int(cols.max())), (59999, 1))

    def test_audit_weights_surface_area_and_reports_distinct_centroid_evidence(self):
        triangles = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]],
                              [[0., 0., 0.], [2., 1., 0.], [0., 0., 2.]]]) + [1., 2., 3.]
        uv = np.array([[[0., 0.], [.5, 0.], [0., .5]], [[.5, .5], [1., .5], [.5, 1.]]])
        np.testing.assert_allclose(projection.surface_areas(triangles), [1., math.sqrt(5)])
        blue = np.full((4, 8), 128, dtype=np.uint8)
        ao = np.ones_like(blue)
        miss = np.zeros_like(blue, bool)
        blue[0, 0] = 127
        blue[2:, 4:] = 0
        ao[0, 1] = ao[2, 5] = 0
        miss[2, 4] = True
        covered = np.zeros_like(miss)
        result = projection.projection_audit(triangles, uv, blue, ao, miss, covered,
                                              limits={"max_zero_ao_fraction": .25})
        self.assertEqual(result, {
            "ok": True, "codes": [], "triangles": 2, "samples": 8,
            "negative_z_fraction": (.25 + math.sqrt(5)) / (1 + math.sqrt(5)),
            "zero_ao_fraction": .25, "miss_fraction": .25 * math.sqrt(5) / (1 + math.sqrt(5)),
            "centroid_negative_z_fraction": math.sqrt(5) / (1 + math.sqrt(5)),
            "centroid_zero_ao_fraction": 1.,
        })
        np.testing.assert_array_equal(np.argwhere(covered), [[0, 0], [0, 1], [0, 2], [1, 0],
                                                              [2, 4], [2, 5], [2, 6], [3, 4]])
        audit = projection.projection_audit(triangles, uv, blue, ao, limits={"max_miss_fraction": 0})
        self.assertNotIn("miss_fraction", audit)
        self.assertTrue(audit["ok"])
        self.assertEqual(projection.projection_audit(triangles, uv, blue, ao, miss,
                                                    limits={"max_zero_ao_fraction": .249, "max_miss_fraction": .1})["codes"],
                         ["PROJECTION_ZERO_AO", "PROJECTION_MISSED"])

    def test_audit_enforces_map_shapes_uv_tolerance_and_nonzero_area(self):
        triangles = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        uv = np.array([[[-1e-5, 0.], [1.00001, 0.], [0., 1.]]])
        pixels = np.full((3, 5), 128, np.uint8)
        audit = projection.projection_audit(triangles, uv, pixels, pixels)
        self.assertEqual((audit["triangles"], audit["negative_z_fraction"]), (1, 0.))
        for position, value in (((0, 0, 0), -.0001), ((0, 1, 0), 1.0001), ((0, 0, 1), np.nan)):
            outside = uv.copy()
            outside[position] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "^MESH_UV_RANGE: invalid UV coordinates$"):
                projection.projection_audit(triangles, outside, pixels, pixels)
        with self.assertRaisesRegex(ValueError, "^Inconsistent projection maps or UV triangles$"):
            projection.projection_audit(triangles, uv, pixels, pixels[:, :-1])
        with self.assertRaisesRegex(ValueError, "^MESH_EMPTY: no surface area to inspect$"):
            projection.projection_audit(np.zeros_like(triangles), uv, pixels, pixels)
        edge = np.array([[[1.000001, .8], [1.000009, .8], [1.000001, .81]]])
        pixels[2, -1] = 127
        self.assertEqual(projection.projection_audit(triangles, edge, pixels, pixels)["centroid_negative_z_fraction"], 1.)

    def test_repair_uses_each_cardinal_neighbor_and_keeps_gutters_unfilled(self):
        for available in ([(2, 2), (2, 0), (3, 1), (1, 1)], [(2, 0)],
                          [(3, 1), (1, 1)], [(1, 1)]):
            coverage = np.zeros((4, 4), bool)
            coverage[2, 1] = coverage[0, 3] = True
            image = np.zeros_like(coverage, dtype=np.uint8)
            for y, x in available:
                coverage[y, x] = True
                image[y, x] = 10 * y + x
            rejected = coverage & (image == 0)
            expected = np.zeros_like(coverage)
            expected[0, 3] = True
            unresolved = projection.replace_rejected(coverage, rejected, (image,), 2)
            np.testing.assert_array_equal(unresolved, expected)
            y, x = available[0]
            self.assertEqual(image[2, 1], 10 * y + x)

    def test_glb_reads_the_referenced_accessors_and_exact_png_bounds(self):
        pos = np.array([[2., 4., 0.], [3., 4., 0.], [2., 5., 0.]], dtype="<f4")
        uv = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype="<f4")
        faces = np.array([0, 1, 2], dtype="<u2")
        across = np.full((3, 5, 3), [75, 200, 129], dtype=np.uint8)
        across[0, 0, 2] = 127
        normal = io.BytesIO()
        Image.fromarray(across).save(normal, format="PNG")
        across[:, :, :] = [127, 0, 0]
        across[0, 1, 0] = 0
        occlusion = io.BytesIO()
        Image.fromarray(across).save(occlusion, format="PNG")
        payloads = (pos.tobytes(), uv.tobytes(), faces.tobytes(), normal.getvalue(), occlusion.getvalue())
        views, blob = [], b""
        for payload in payloads:
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(payload)})
            blob += payload + b"\0" * (-len(payload) % 4)
        doc = {
            "asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
            "materials": [{"normalTexture": {"index": 1}, "occlusionTexture": {"index": 0}}],
            "textures": [{"source": 1}, {"source": 0}],
            "images": [{"bufferView": 3, "mimeType": "image/png"}, {"bufferView": 4, "mimeType": "image/png"}],
        }
        seen = []
        open_image = Image.open

        def capture(stream):
            seen.append(stream.getvalue())
            return open_image(stream)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Image, "open", capture):
            path = Path(tmp) / "mesh.glb"
            path.write_bytes(_pack_glb(doc, blob))
            result = projection.inspect_projection(path, limits={"max_negative_z_fraction": .10})
        self.assertEqual(seen, list(payloads[3:]))
        self.assertEqual(result, {
            "ok": False, "codes": ["PROJECTION_NEGATIVE_Z"], "triangles": 1, "samples": 8,
            "negative_z_fraction": .125, "zero_ao_fraction": .125,
            "centroid_negative_z_fraction": 0., "centroid_zero_ao_fraction": 0.,
        })

    def test_fallback_measures_texels_on_a_rectangular_map(self):
        triangles = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
        uv = np.array([[[0., 0.], [1., 0.], [0., 1.]]])
        unfilled = np.zeros((3, 5), bool)
        unfilled[0, 3] = True
        audit = {"ok": True, "codes": []}
        projection.audit_fallback(audit, triangles, uv, unfilled, max_fraction=.1)
        self.assertEqual(audit, {"ok": False, "codes": ["PROJECTION_FALLBACK"], "unfilled_texels": 1,
                                 "fallback_fraction": .125, "fallback_triangles": 1})
