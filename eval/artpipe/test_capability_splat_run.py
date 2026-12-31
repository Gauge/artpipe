"""Verify offline splat packaging and the collision mesh."""
from itertools import product
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import glbcheck
from capabilities.splat import run


class SplatRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.points = np.array(list(product((-.25, .25), (-2., 2.), (-3., 3.))))

    def test_preview_picks_one_background_for_the_orbit_and_preserves_scan_bytes(self):
        def preview(name, value, **options):
            path, dest = self.root / "scan.splat", self.root / name
            dest.mkdir()

            def point(xyz, shade, opacity):
                return struct.pack("<6f8B", *xyz, .08, .08, .08, shade, shade, shade, opacity, 255, 128, 128, 128)

            # Faint points on the other end of the scale should not decide the backdrop.
            original = b"".join(point(p, value, 255) + point(p, 255-value, 1) for p in self.points)
            path.write_bytes(original)
            step = dict(input=str(path), up="y", yaw=0, pitch=0, fov=40, arc=30, min_opacity=0,
                        frames=3, fps=8, size=64, proxy="box", **options)
            facts = json.loads(run.run(step, dest, Path, None).read_text())
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual((dest / facts["scan"]).read_bytes(), original)
            out = dest / facts["preview"]
            with Image.open(out) as im:
                for i in range(im.n_frames):
                    im.seek(i)
                    self.assertEqual(bytes(im.convert("RGB").getpixel((0, 0))).hex(), facts["background"][1:])
            return facts["background"], out.read_bytes()

        self.assertEqual(preview("dark", 20)[0], "#a0a0a0")
        self.assertEqual(preview("custom", 20, background="#12AB34")[0], "#12ab34")
        self.assertEqual(preview("forced", 20, background="#000000")[0], "#000000")
        self.assertEqual(preview("bright", 120), preview("black", 120, background="#000000"))

    def test_axis_aligned_proxy_names_extents_and_buffer_targets(self):
        path = self.root / "collision.glb"
        points = self.points + [1, 3, 5]
        run.collider(points, "aabb", path)
        doc, data, _ = glbcheck._parse_glb_container(path)
        self.assertEqual({key: doc[key] for key in ("scene", "scenes", "nodes", "meshes", "accessors")}, {
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "Collision"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 8,
                 "min": [.75, 1., 2.], "max": [1.25, 5., 8.]},
                {"bufferView": 1, "componentType": 5123, "type": "SCALAR", "count": 36},
            ],
        })
        self.assertEqual([view["target"] for view in doc["bufferViews"]], [34962, 34963])
        np.testing.assert_array_equal(np.frombuffer(data, "<f4", count=24).reshape(8, 3), points)
        triangles = np.frombuffer(data, "<u2", count=36, offset=96).reshape(12, 3)
        self.assertEqual(triangles.tolist(), [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ])
        with self.assertRaisesRegex(ValueError, "^Need nonzero collision extents$"):
            run.collider(points * [1, 0, 1], "aabb", path)

    def test_oriented_proxy_uses_right_handed_basis_and_preserves_tight_corners(self):
        ratio = 1 / np.sqrt(2)
        basis = np.array([[ratio, -ratio, 0], [ratio, ratio, 0], [0, 0, 1.]])
        origin = np.array([8, 6, 4])
        points = self.points @ basis.T + origin
        for i, axes in enumerate((basis, basis @ np.diag([-1, 1, 1]))):
            with self.subTest(i=i), patch.object(run.np.linalg, "eigh", return_value=(np.arange(3), axes.copy())):
                path = self.root / f"oriented{i}.glb"
                run.collider(points, "oriented", path)
                _, data, _ = glbcheck._parse_glb_container(path)
                np.testing.assert_allclose(np.frombuffer(data, "<f4", count=24).reshape(8, 3), points,
                                           rtol=0, atol=1e-6)

    def test_preserves_original_scan_and_packages_the_named_proxy_and_preview(self):
        source = self.root / "fixture.SPLAT"
        source.write_bytes(bytes(range(32)))
        dest = self.root / "output"
        dest.mkdir()
        with patch.object(run.preview, "render", return_value=(self.points, {"points": 8})) as preview:
            path = run.run({"input": source.name, "proxy": "aabb"}, dest, self.root.joinpath, None)
        args = preview.call_args.args
        self.assertEqual(args, ({"input": source.name, "proxy": "aabb"}, dest / "scan/source.splat",
                                dest / "preview.webp"))
        self.assertEqual((dest / "scan/source.splat").read_bytes(), source.read_bytes())
        self.assertEqual(path, dest / "backdrop.json")
        self.assertEqual(json.loads(path.read_text()), {
            "points": 8, "scan": "scan/source.splat", "collision": "collision.glb",
            "proxy": "aabb", "preview": "preview.webp",
        })
        glbcheck.inspect_glb(dest / "collision.glb", check_quality=False)
        invalid = self.root / "truncated.splat"
        invalid.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "^Empty or truncated splat$"):
            run.run({"input": invalid.name, "proxy": "aabb"}, dest, self.root.joinpath, None)
