"""Exact offline checks for proxy silhouettes, decal pixels, and GLB packaging."""
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import glbcheck
import shadowproxy as proxy


class ShadowProxyContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_configuration_defaults_and_endpoint_validation(self):
        defaults = proxy._parse({})
        self.assertEqual((defaults["thickness"], defaults["max_triangles"], defaults["lit_card"]),
                         (.25, 1500, True))
        proxy.validate({"proxy": "crossed", "cross_planes": 6, "max_triangles": 12, "decal_size": 2048})
        proxy.validate({"proxy": "hull", "max_triangles": 12, "decal_size": 32})
        for options, expected in (
            ({"proxy": "crossed", "cross_planes": 3, "max_triangles": 5},
             "crossed proxy with 3 planes requires max_triangles >= 6"),
            ({"proxy": "hull", "max_triangles": 11}, "hull proxy requires max_triangles >= 12"),
            ({"proxy": "capsule", "max_triangles": 50001}, "max_triangles must be an integer in 4..50000"),
            ({"decal_size": 2049}, "decal_size must be an integer in 32..2048"),
            ({"alpha_cutoff": 1}, "alpha_cutoff must be a finite number in (0, 1)"),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError) as failure:
                proxy.validate(options)
            self.assertEqual(str(failure.exception), expected)

    def test_depth_values_and_proportional_crop_preserve_exact_endpoints(self):
        path = self.root / "depth.png"
        Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)).save(path)
        np.testing.assert_array_equal(proxy._load_scalar_map(path), [[0, 32768 / 65535, 1.]])
        with patch("PIL.Image.open", return_value=Image.fromarray(np.array([[256, 65535]], dtype=np.int32))):
            np.testing.assert_array_equal(proxy._load_scalar_map(path), [[256 / 65535, 1.]])

        grid = Image.fromarray(np.arange(40, dtype=np.uint8).reshape(5, 8))
        for bbox, source, expected in (
            ((3, 2, 4, 3), (20, 11), [[9]]),
            ((2, 3, 9, 9), (12, 12), [[9, 10, 11, 12, 13], [17, 18, 19, 20, 21], [25, 26, 27, 28, 29]]),
            ((2, 1, 5, 3), (8, 5), [[10, 11, 12], [18, 19, 20]]),
            ((0, 9, 2, 10), (8, 10), [[32, 33]]),
        ):
            with self.subTest(bbox=bbox, source=source):
                np.testing.assert_array_equal(proxy._crop_proportional(grid, bbox, source), expected)

    def test_exact_distance_field_and_diagonal_topology(self):
        for cells in product((False, True), repeat=9):
            grid = np.array(cells).reshape(3, 3)
            expected = distance_transform_edt(np.pad(grid, 1))[1:-1, 1:-1]
            np.testing.assert_array_equal(proxy._exact_edt(grid), expected)
        np.testing.assert_array_equal(proxy._remove_pinches(np.array([[1, 0], [0, 1]], dtype=bool)),
                                      [[True, False], [True, True]])
        np.testing.assert_array_equal(proxy._remove_pinches(np.array([[0, 1], [1, 0]], dtype=bool)),
                                      [[False, True], [True, True]])
        self.assertEqual(proxy._hull_triangle_count(np.ones((1, 1), bool)), 12)
        self.assertEqual(proxy._hull_triangle_count(np.ones((2, 2), bool)), 32)

    def test_hull_exact_budget_coordinates_and_cutoff_equality(self):
        alpha = np.array([[1., 0., 0.], [1., 1., 1.], [0., 0., .5]])
        depth = np.full_like(alpha, .25)
        points, normals, uv, tris, shape = proxy._build_hull_mesh(alpha, depth, 3., 2., .4, .5, 100)
        self.assertEqual(shape, {"grid": [3, 3], "active_cells": 5})
        self.assertEqual((len(points), len(tris)), (24, 44))
        np.testing.assert_allclose(points[0], [-1.5, 2., .13625], atol=1e-7)
        np.testing.assert_allclose(np.vstack([points.min(0), points.max(0)]),
                                   [[-1.5, 0., -.13625], [1.5, 2., .13625]], atol=1e-7)
        np.testing.assert_allclose(uv[:4], [[0., 0.], [1 / 3, 0.], [0., 1 / 3], [1 / 3, 1 / 3]], atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), np.ones(len(points)), atol=1e-6)
        box = proxy._build_hull_mesh(np.ones((2, 3)), depth[:2], 3., 2., .4, .5, 12)
        self.assertEqual((len(box[0]), len(box[3]), box[-1]), (8, 12, {"grid": [1, 1], "active_cells": 1}))
        with self.assertRaisesRegex(ValueError, "Cannot build watertight hull within max_triangles=11"):
            proxy._build_hull_mesh(alpha, depth, 3., 2., .4, .5, 11)

    def test_hull_outline_follows_a_round_sprite_and_stays_closed(self):
        y, x = np.mgrid[:200, :200]
        disc = (np.hypot(x - 99.5, y - 99.5) < 100).astype(float)
        points, _, _, tris, _ = proxy._build_hull_mesh(disc, None, 2., 2., .4, .5, 600)
        rim = {}
        for tri in tris[tris.max(1) < len(points) // 2]:   # front half
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edge = tuple(sorted((int(tri[a]), int(tri[b]))))
                rim[edge] = rim.get(edge, 0) + 1
        outer = sorted({v for edge, n in rim.items() if n == 1 for v in edge})
        self.assertLess(abs(np.hypot(points[outer, 0], points[outer, 1] - 1) - 1).max(), .05)
        edges = np.sort(np.concatenate((tris[:, :2], tris[:, 1:], tris[:, ::2])), 1)
        self.assertEqual(set(np.unique(edges, axis=0, return_counts=True)[1]), {2})
        self.assertAlmostEqual(float(points[:, 1].min()), 0)

    def test_contact_shadow_lies_under_the_foot(self):
        alpha = np.zeros((80, 80))
        alpha[:60, 20:] = 1
        alpha[60:, 20:26] = 1
        middle, reach = proxy._standing(alpha)
        self.assertAlmostEqual(middle, 23 / 40 - 1)
        self.assertAlmostEqual(reach, 1 / 3)
        self.assertEqual(proxy._standing(np.ones((8, 8))), (0, 1))

    def test_hull_preserves_threshold_hits_and_scaled_foot_columns(self):
        alpha = np.array([[1, 0, .5, 1, 1], [.5, .5, .5, 1, .5], [.5, 1, 0, 1, 0],
                          [0, 1, 0, 0, 1], [.5, 0, 0, 0, .5]])
        _, _, _, triangles, shape = proxy._build_hull_mesh(alpha, None, 3., 2., .4, .5, 50)
        self.assertEqual((len(triangles), shape), (32, {"grid": [2, 2], "active_cells": 4}))
        alpha = np.array([[0, 1, 0, 0, 0], [1, 0, 0, .5, 1], [0, .5, 1, .5, 0]])
        points, _, _, triangles, shape = proxy._build_hull_mesh(alpha, None, 3., 2., .4, .5, 100)
        self.assertEqual((len(triangles), shape), (68, {"grid": [5, 3], "active_cells": 8}))
        np.testing.assert_allclose(points[(points[:, 1] == 0) & (points[:, 2] > 0), 0],
                                   [-.9, -.3, .3, .9], atol=1e-7)

    def test_smooth_normals_and_two_crossed_planes_keep_orientation(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 7]], dtype=float)
        np.testing.assert_array_equal(proxy._compute_smooth_normals(points, np.array([[0, 2, 1]])),
                                      [[0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, 1]])
        points, normals, uv, tris, info = proxy._build_crossed_mesh(4., 3., 2)
        np.testing.assert_allclose(points, [[-2, 0, 0], [2, 0, 0], [2, 3, 0], [-2, 3, 0],
                                           [0, 0, -2], [0, 0, 2], [0, 3, 2], [0, 3, -2]], atol=1e-10)
        np.testing.assert_allclose(normals, [[0, 0, 1]] * 4 + [[-1, 0, 0]] * 4, atol=1e-10)
        np.testing.assert_array_equal(uv, [[0, 1], [1, 1], [1, 0], [0, 0]] * 2)
        np.testing.assert_array_equal(tris, [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        self.assertEqual(info, {"planes": 2})
        _, normals, _, _, _ = proxy._build_capsule_mesh(np.ones((6, 3)), 2., 12, .5, 1000)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1, atol=1e-7)

    def test_contact_decal_owns_exact_radial_and_alpha_pixels(self):
        alpha = np.array([[.1, .3, 1., .5], [.3, .8, .7, .4], [1., .7, .4, 1.]])
        depth = np.tile(np.arange(4) / 4, (3, 1))
        coords = ([0, 7, 12, 14, 15, 16, 17, 20, 24, 25, 31], [16, 5, 8, 10, 18, 24, 13, 16, 17, 25, 16])
        for mode, expected, fraction in (
            ("radial", [0, 0, 75, 147, 166, 68, 166, 164, 65, 0, 0], .527344),
            ("alpha", [0, 1, 87, 143, 111, 164, 124, 38, 1, 1, 0], .529297),
        ):
            path = self.root / (mode + ".png")
            report = proxy.build_contact_decal(alpha, depth, path, mode=mode, size=32, softness=.6,
                                               opacity=.65, scale=1.25, world_w=2., thickness=.9)
            self.assertEqual(report, {"file": path.name, "mode": mode, "size": [32, 32],
                                     "softness": .6, "opacity": .65, "scale": 1.25, "stands_at": [0., 2.],
                                     "world_extents": [2.5, .2, 1.125], "max_alpha": 166,
                                     "nonzero_fraction": fraction})
            with Image.open(path) as image:
                array = np.asarray(image)
                self.assertFalse(array[..., :3].any())
                np.testing.assert_array_equal(array[coords][..., 3], expected)
                self.assertFalse(array[[0, -1], :, 3].any())
                self.assertFalse(array[:, [0, -1], 3].any())

    def test_lit_card_embeds_normals_sampler_and_exact_card_geometry(self):
        rgba = Image.new("RGBA", (4, 4), (4, 50, 83, 254))
        normal = Image.new("RGB", (4, 4), (128, 129, 254))
        path = self.root / "card.glb"
        report = proxy.build_lit_card_glb(rgba, normal, path, world_w=3., height=2., alpha_cutoff=.25,
                                         roughness=.55, filter_mode="nearest")
        self.assertEqual(report, {"file": "card.glb", "alpha_mode": "MASK", "alpha_cutoff": .25,
                                  "roughness": .55, "filter": "nearest", "has_normal_texture": True})
        doc, binary, _ = glbcheck._parse_glb_container(path)
        self.assertEqual(doc["asset"]["generator"], "artpipe/shadowproxy")
        self.assertEqual(doc["textures"], [{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}])
        self.assertEqual(doc["samplers"], [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}])
        self.assertEqual(doc["materials"][0]["extras"], {"artpipe_role": "visual_card", "cast_shadow": "off"})
        self.assertEqual(doc["materials"][0]["normalTexture"], {"index": 1, "scale": 1.})
        self.assertEqual(doc["accessors"][0]["max"], [1.5, 2., 0.])
        self.assertEqual([row.get("target") for row in doc["bufferViews"][:5]], [34962, 34962, 34962, 34963, 34962])
        self.assertEqual([row["byteOffset"] % 4 for row in doc["bufferViews"]], [0] * len(doc["bufferViews"]))
        faces = glbcheck._read_accessor_array(3, doc["accessors"], doc["bufferViews"], [binary])
        uv = glbcheck._read_accessor_array(2, doc["accessors"], doc["bufferViews"], [binary])
        np.testing.assert_array_equal(faces, [0, 1, 2, 0, 2, 3])
        np.testing.assert_array_equal(uv, [[0, 1], [1, 1], [1, 0], [0, 0]])
        with self.assertRaisesRegex(ValueError, "Out of range float values"):
            proxy._write_glb(self.root / "nan.glb", {"asset": {"version": "2.0"}, "invalid": float("nan")}, bytearray())

    def test_small_sprite_uses_proportional_depth_and_reports_hull_bounds(self):
        sprite = self.root / "sprite.png"
        paint = Image.new("RGBA", (8, 6))
        paint.paste((11, 44, 77, 255), (2, 1, 7, 5))
        paint.save(sprite)
        depth = self.root / "depth.png"
        Image.fromarray(np.arange(12, dtype=np.uint8).reshape(3, 4) * 20).save(depth)
        with patch.object(proxy, "_build_hull_mesh", wraps=proxy._build_hull_mesh) as mesh:
            out = proxy.shadowproxy({"input": sprite.name, "depth": depth.name, "height": 2.,
                                     "decal_size": 32, "lit_card": False}, self.root, self.root.joinpath, None)
        np.testing.assert_allclose(mesh.call_args.args[1], np.array([[20, 40, 60], [100, 120, 140]]) / 255, atol=1e-6)
        self.assertEqual(out, self.root / "proxy.glb")
        doc, _, _ = glbcheck._parse_glb_container(out)
        self.assertEqual(doc["materials"][0]["name"], "ShadowProxyHull")
        self.assertFalse(doc["materials"][0]["doubleSided"])
        self.assertEqual((doc["nodes"][0]["name"], doc["meshes"][0]["name"]),
                         ("ShadowProxyHull", "ShadowProxyHull"))
        self.assertEqual(doc["accessors"][0]["min"][:2], [-1.25, 0.])
        self.assertEqual(doc["accessors"][0]["max"][:2], [1.25, 2.])
        meta = json.loads((self.root / "shadowproxy.json").read_text())
        self.assertEqual(meta["proxy"]["bounds"]["min"][:2], [-1.25, 0.])

    def test_crossed_proxy_preserves_alpha_texture_and_glb_material(self):
        image = self.root / "sprite.png"
        Image.new("RGBA", (4, 4), (1, 2, 3, 255)).save(image)
        path = proxy.shadowproxy({"input": image.name, "proxy": "crossed", "decal_size": 32, "lit_card": False},
                                 self.root, self.root.joinpath, None)
        doc, _, _ = glbcheck._parse_glb_container(path)
        material, = doc["materials"]
        self.assertEqual(material["pbrMetallicRoughness"],
                         {"baseColorTexture": {"index": 0}, "metallicFactor": 0., "roughnessFactor": 1.})
        self.assertEqual(material["alphaMode"], "MASK")

    def test_diorama_upgrade_strips_unlit_and_adds_only_required_tangents(self):
        rgba = Image.new("RGBA", (4, 4), (4, 50, 83, 170))
        src = self.root / "src.glb"
        proxy.build_lit_card_glb(rgba, None, src, world_w=3., height=2., alpha_cutoff=.25, roughness=.55,
                                 filter_mode="linear")
        doc, binary, _ = glbcheck._parse_glb_container(src)
        src_material = doc["materials"][0]
        src_material.pop("alphaMode")
        src_material["extensions"] = {"KHR_materials_unlit": {}, "X_fixture": {}}
        doc["extensionsUsed"] = ["KHR_materials_unlit", "X_fixture"]
        doc["extensionsRequired"] = ["KHR_materials_unlit"]
        doc["textures"][0].pop("sampler")
        doc.pop("samplers")
        material2 = {**src_material, "extensions": {"X_fixture": {}}}
        doc["materials"].append(material2)
        one, = doc["meshes"][0]["primitives"]
        one["attributes"].pop("TANGENT")
        normal = self.root / "normal.png"
        Image.new("RGB", (4, 4), (128, 129, 255)).save(normal)
        original = doc["accessors"][0]
        points = glbcheck._read_accessor_array(0, doc["accessors"], doc["bufferViews"], [binary]).copy()
        points[:, 0] += 5
        payload = bytearray(binary)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(payload), "byteLength": points.nbytes,
                                    "target": 34962})
        payload.extend(points.astype("<f4").tobytes())
        access = len(doc["accessors"])
        doc["accessors"].append(dict(original, bufferView=len(doc["bufferViews"]) - 1,
                                     min=[3.5, 0., 0.], max=[6.5, 2., 0.]))
        attrs = dict(one["attributes"], POSITION=access)
        doc["meshes"][0]["primitives"].append(dict(one, material=1, attributes=attrs))
        proxy._write_glb(src, doc, payload)
        for i, (filter_mode, expected) in enumerate((("linear", 9729), ("nearest", 9728))):
            path = self.root / f"new{i}.glb"
            proxy.upgrade_diorama_glb(src, path, normal_paths=[normal, None], filter_mode=filter_mode)
            upgraded, _, _ = glbcheck._parse_glb_container(path)
            self.assertEqual(upgraded["samplers"], [{"minFilter": expected, "magFilter": expected,
                                                     "wrapS": 33071, "wrapT": 33071}])
            self.assertNotIn("extensionsRequired", upgraded)
            self.assertEqual(upgraded["extensionsUsed"], ["X_fixture"])
            first, second = upgraded["materials"]
            self.assertEqual((first["alphaMode"], second["alphaMode"]), ("MASK", "MASK"))
            self.assertEqual(first["normalTexture"], {"index": 1, "scale": 1.})
            self.assertNotIn("normalTexture", second)
            a, b = upgraded["meshes"][0]["primitives"]
            self.assertIn("TANGENT", a["attributes"])
            self.assertNotIn("TANGENT", b["attributes"])
