from pathlib import Path
import io
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import registry
import asset25d
import glbcheck
from capabilities.foliage import run as foliage
from capabilities.foliage.run import geometry
from capabilities.foliage.lod import sample


class FoliageTest(unittest.TestCase):
    def test_untrimmed_bands_set_exact_geometry_and_wind(self):
        mask = np.zeros((4, 6), dtype=bool)
        mask[:, 2] = True
        step = dict(segments=2, height=2.0, bend=.3, planes=2, trim=False, wind_power=2)
        pos, normals, uv, faces, weights = geometry(mask, step)
        np.testing.assert_allclose(pos[:3], [[-1.5, 2, 0], [0, 2, 0], [1.5, 2, 0]])
        np.testing.assert_allclose(pos[9:12], [[0, 2, -1.5], [0, 2, 0], [0, 2, 1.5]], atol=1e-7)
        np.testing.assert_allclose(normals[0], np.array([-.3, .3, 1]) / np.sqrt(1.18))
        np.testing.assert_allclose(normals[9], np.array([-1, .3, -.3]) / np.sqrt(1.18))
        self.assertEqual(uv[:9], [(u, v) for v in (0, .5, 1) for u in (0, .5, 1)])
        self.assertEqual(faces[:4], [(3, 4, 1), (3, 1, 0), (4, 5, 2), (4, 2, 1)])
        self.assertEqual(weights, ([1.] * 3 + [.25] * 3 + [0.] * 3) * 2)
        mask[-1, 5] = True
        _, _, trimmed_uv, _, _ = geometry(mask, {**step, "trim": True})
        self.assertEqual(trimmed_uv[:3], [(2/6, 0), (2.5/6, 0), (3/6, 0)])
        self.assertEqual(trimmed_uv[-3:], [(2/6, 1), (4/6, 1), (1., 1)])

    def test_run_writes_matching_meshes_wind_and_portable_asset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.png"
            dest = root / "output"
            dest.mkdir()
            rgba = np.zeros((12, 10, 4), np.uint8)
            rgba[3:9, 2:8] = (33, 96, 59, 255)
            rgba[1, 0] = (7, 7, 7, 254)
            Image.fromarray(rgba).save(source)
            capture = {
                "bounding_sphere": {"center": [1, 2, 3], "radius": 2.},
                "atlas_size": [64, 16], "frames": [{"direction": [0, 0, 1]} for _ in range(4)],
                "shaders": {"example": "engine shader"},
            }
            shader = dest / "legacy.shader"
            step = dict(input=str(source), height=2.0, bend=.3, segments=2, planes=1, wind_power=2,
                        trim=True, cutoff=1.0, size=16, views=4, transition=[4, 8], seed=19, samples=7)

            def bake(args, out, near):
                self.assertEqual(out, dest)
                self.assertEqual(near, dest / "foliage.glb")
                self.assertEqual(args, {"mode": "cylindrical", "grid": 4, "size": 16, "padding": 1,
                                        "passes": ["albedo"], "seed": 19, "samples": 7})
                self.assertTrue(near.is_file())
                Image.new("RGBA", (64, 16), (33, 96, 59, 255)).save(dest / "albedo.png")
                result = dest / "impostor.json"
                result.write_text(json.dumps(capture))
                return result

            render = Mock()
            with patch.object(foliage.impostor, "bake", side_effect=bake) as call:
                near = foliage.run(step, dest, Path, render)
                self.assertEqual(call.call_count, 1)
                shader.touch()
                with patch.object(foliage.impostor, "SHADERS",
                                  {"example": shader.name, "missing": "absent.shader"}, create=True):
                    foliage.distant(dest, step, near)
            render.assert_not_called()
            self.assertFalse(shader.exists())
            self.assertEqual(json.loads((dest / "impostor.json").read_text()),
                             {key: value for key, value in capture.items() if key != "shaders"})

            def read(path):
                doc, binary, _ = glbcheck._parse_glb_container(path)
                attrs = doc["meshes"][0]["primitives"][0]["attributes"]
                return doc, binary, attrs

            def data(doc, binary, accessor, dtype):
                row = doc["accessors"][accessor]
                view = doc["bufferViews"][row["bufferView"]]
                start = view.get("byteOffset", 0)
                return np.frombuffer(binary[start:start + view["byteLength"]], dtype=dtype)

            doc, binary, attrs = read(near)
            self.assertEqual(doc["materials"][0], {
                "doubleSided": True, "alphaMode": "MASK", "alphaCutoff": 1.0,
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0},
            })
            image = doc["images"][0]
            self.assertEqual(image["name"], "albedo")
            view = doc["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            with Image.open(io.BytesIO(binary[start:start + view["byteLength"]])) as tex:
                self.assertEqual((tex.mode, tex.size), ("RGBA", (6, 6)))
                self.assertEqual(tex.getpixel((0, 0)), (33, 96, 59, 255))
            for key, expected in (("COLOR_0", [255] * 9), ("COLOR_1", [255] * 3 + [64] * 3 + [0] * 3)):
                accessor = doc["accessors"][attrs[key]]
                self.assertEqual({k: accessor[k] for k in ("count", "type", "componentType", "normalized")},
                                 {"count": 9, "type": "VEC4", "componentType": 5121, "normalized": True})
                view = doc["bufferViews"][accessor["bufferView"]]
                self.assertEqual((view["buffer"], view["target"], view["byteLength"]), (0, 34962, 36))
                np.testing.assert_array_equal(data(doc, binary, attrs[key], np.uint8).reshape(9, 4),
                                              [[v, v, v, 255] for v in expected])

            doc, binary, attrs = read(dest / "distant.glb")
            np.testing.assert_array_equal(data(doc, binary, attrs["POSITION"], "<f4").reshape(-1, 3),
                                          [[-1, 0, 3], [3, 0, 3], [3, 4, 3], [-1, 4, 3]])
            np.testing.assert_array_equal(data(doc, binary, attrs["NORMAL"], "<f4").reshape(-1, 3), [[0, 0, 1]] * 4)
            np.testing.assert_array_equal(data(doc, binary, attrs["TEXCOORD_0"], "<f4").reshape(-1, 2),
                                          [[1/64, 15/16], [15/64, 15/16], [15/64, 1/16], [1/64, 1/16]])
            indices = doc["meshes"][0]["primitives"][0]["indices"]
            dtype = "<u2" if doc["accessors"][indices]["componentType"] == 5123 else "<u4"
            np.testing.assert_array_equal(data(doc, binary, indices, dtype)[:6], [0, 1, 2, 0, 2, 3])
            lod = json.loads((dest / "lod.json").read_text())
            self.assertEqual((lod["near"], lod["far"], lod["atlas"]), ("foliage.glb", "distant.glb", "impostor.json"))
            self.assertEqual(lod["transition"], [4, 8])
            self.assertEqual([(row["distance"], row["far_weight"]) for row in lod["samples"]], [(4, 0), (6., .5), (8, 1)])
            self.assertEqual(lod["billboard"], "yaw about center, +Y up")
            self.assertEqual(lod["far_weight"], "clamp((distance(eye,center)-begin)/(end-begin),0,1)")
            self.assertEqual(lod["uv_offset"], "round(yaw*views/(2*pi)) modulo views, divided by views")
            asset = foliage.asset(step, near, {"seed": 19})
            self.assertEqual(asset, {
                "schema": asset25d.VERSION, "pages": [{"image": "albedo.png", "size": [64, 16],
                                                      "alpha": "straight", "role": "albedo", "maps": {}}],
                "billboard": "vertical", "frames": [{"page": 0, "rect": [x, 1, 14, 14]} for x in (1, 17, 33, 49)],
                "directions": [{"id": str(i), "vector": [0, 0, 1]} for i in range(4)], "clips": [], "pivot": None,
                "pixels_per_unit": 3.5, "attachments": {
                    "near": "foliage.glb", "far": "distant.glb", "lod": "lod.json", "impostor": "impostor.json",
                }, "provenance": {"seed": 19},
            })

    def test_far_view_keeps_thin_tips_connected(self):
        def parts(mask):
            left, count = {tuple(p) for p in np.argwhere(mask)}, 0
            while left:
                count, stack = count + 1, [left.pop()]
                while stack:
                    y, x = stack.pop()
                    near = {(y+dy, x+dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)} & left
                    left -= near
                    stack.extend(near)
            return count

        # Eight times too large: a body and a blade that narrows to a third of a small pixel, slightly leaning.
        big = np.zeros((256, 256))
        big[176:240, 80:176] = 255
        for y in range(18, 176):
            x, half = 128 + (176-y)*.33, 4*(y-18)/158
            big[y, round(x-half):round(x+half)+1] = 255
        alpha = big.reshape(32, 8, 32, 8).mean(axis=(1, 3)).round().astype(np.uint8)
        plain, kept = alpha >= 128, foliage.keep_thin(alpha, .5) >= 128
        self.assertGreater(np.argwhere(plain)[:, 0].min(), 8, "the plain cut loses the tip")
        self.assertLessEqual(np.argwhere(kept)[:, 0].min(), 3)
        self.assertEqual(parts(kept), 1)
        self.assertTrue(kept[plain].all())
        self.assertLessEqual(kept[4:22].sum(axis=1).max(), 2, "the blade stays thin")
        self.assertFalse(foliage.keep_thin(np.zeros((8, 8), np.uint8), .5).any())
        faint = np.zeros((8, 8), np.uint8)
        faint[2:6, 2:6] = 200
        faint[1, 2:6] = 40                                                   # a soft rim is not a blade
        np.testing.assert_array_equal(foliage.keep_thin(faint, .5) >= 128, faint >= 128)

    def test_far_card_and_atlas_carry_the_kept_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            rgba = np.zeros((16, 32, 4), np.uint8)
            rgba[3:13, [5, 21]] = (40, 90, 45, 255)
            rgba[7, [5, 21], 3] = 60                                          # a blade with one weak pixel

            def bake(args, out, near):
                Image.fromarray(rgba).save(dest / "albedo.png")
                (dest / "impostor.json").write_text(json.dumps({"bounding_sphere": {"center": [0, 0, 0], "radius": 1}}))
                return dest / "impostor.json"
            step = dict(size=16, views=2, seed=1, samples=1, cutoff=.5, transition=[4, 8])
            with patch.object(foliage.impostor, "bake", side_effect=bake), patch.object(foliage, "_write") as write:
                foliage.distant(dest, step, None)
            for picture in (dest / "albedo.png", io.BytesIO(write.call_args.args[2])):
                with Image.open(picture) as raw:
                    self.assertTrue((np.asarray(raw)[3:13, [5, 21], 3] >= 128).all())

    def test_run_rejects_empty_alpha_before_building_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.png"
            Image.new("RGBA", (4, 5), (255, 0, 0, 0)).save(source)
            with patch.object(foliage, "_write") as write:
                with self.assertRaisesRegex(ValueError, "No visible foliage above cutoff"):
                    foliage.run({"input": str(source), "cutoff": 0.0}, root, Path, Mock())
            write.assert_not_called()

    def test_zero_cutoff_keeps_one_byte_of_alpha(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.png"
            image = Image.new("RGBA", (4, 5))
            image.putpixel((2, 3), (40, 90, 45, 1))
            image.save(source)
            step = dict(input=str(source), cutoff=0.0, trim=True, segments=2, planes=1,
                        height=2, bend=.3, wind_power=2)
            with (patch.object(foliage, "_write") as write, patch.object(foliage, "wind"),
                  patch.object(foliage, "distant")):
                self.assertEqual(foliage.run(step, root, Path, Mock()), root / "foliage.glb")
            with Image.open(io.BytesIO(write.call_args.args[2])) as texture:
                self.assertEqual((texture.size, texture.getpixel((0, 0))), ((1, 1), (40, 90, 45, 1)))

    def test_rgb_textures_are_promoted_to_opaque_rgba(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.png"
            Image.new("RGB", (3, 4), (40, 90, 45)).save(source)
            step = dict(input=str(source), cutoff=.5, trim=False, segments=2, planes=1,
                        height=2, bend=.3, wind_power=2)
            with (patch.object(foliage, "_write") as write, patch.object(foliage, "wind"),
                  patch.object(foliage, "distant")):
                foliage.run(step, root, Path, Mock())
            with Image.open(io.BytesIO(write.call_args.args[2])) as texture:
                self.assertEqual((texture.mode, texture.size, texture.getpixel((0, 0))),
                                 ("RGBA", (3, 4), (40, 90, 45, 255)))

    def test_bands_wind_and_transition(self):
        step = registry.normalize(dict(kind="foliage", input="tree.png", segments=4))
        with self.assertRaises(ValueError):
            registry.validate(dict(step, transition=[5, 5]))
        mask = np.zeros((8, 6), bool)
        mask[:4, :] = mask[:, 2:4] = True
        pos, normals, uv, faces, weights = geometry(mask, step)
        self.assertEqual(len(faces), 32)
        self.assertEqual(uv[12], (2/6, 1))
        self.assertEqual((weights[0], weights[12]), (1, 0))
        self.assertGreater(normals[0][1], 0)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)
        for a, b, c in faces:
            self.assertGreater(np.dot(np.cross(pos[b]-pos[a], pos[c]-pos[a]), normals[a]), 0)
        lod = dict(center=[0, 1, 0], views=8, transition=[4, 8])
        self.assertEqual(sample(lod, [-6, 1, 0])["cell"], 6)
        for distance, weight in [(1, 0), (6, 0.5), (9, 1)]:
            self.assertEqual(sample(lod, [0, 1, distance])["far_weight"], weight)
