"""Character material edits and texture values with an in-memory glTF asset."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch, sentinel

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.charlook import surface


class Asset:
    def __init__(self):
        self.doc = {"materials": [{"name": "body", "doubleSided": True}],
                    "textures": [], "accessors": [{"count": 3}]}
        self.images = [Image.new("RGBA", (2, 1), (90, 120, 220, 128)),
                       Image.new("RGBA", (2, 1), (64, 80, 110, 255))]
        self.embedded = []
        self.used = []
        self.buf = SimpleNamespace(data=b"fixture")
        self.primitives = {}

    def image(self, index):
        return self.images[index].copy()

    def texture(self, index):
        return self.embedded[index][1].copy()

    def embed(self, image, name, *, sampler=None):
        self.embedded.append((name, image.copy()))
        self.doc["textures"].append({"sampler": sampler} if sampler is not None else {})
        return len(self.embedded) - 1

    def use(self, extension):
        self.used.append(extension)


class CharacterSurfaceContracts(unittest.TestCase):
    def setUp(self):
        self.asset = Asset()
        self.prim = {"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "COLOR_0": 2}}

    def test_linear_swatch_and_detail_preserve_transparency(self):
        rgb = [10 / 255 / 12.92, .21586050011389926, 1.]
        np.testing.assert_allclose(surface.linear("#0a80ff"), rgb, atol=1e-12)
        self.assertEqual(surface.swatch(rgb).getpixel((0, 0)), (10, 128, 255))
        self.assertEqual(surface.swatch([.001, .0031308, .4]).getpixel((0, 0)), (3, 10, 170))
        image = Image.new("RGBA", (2, 1), (20, 40, 80, 255))
        image.putpixel((1, 0), (100, 120, 140, 0))
        self.assertIs(surface.detail(image, 1), image)
        self.assertEqual(surface.detail(image, .5).get_flattened_data(), ((20, 40, 80, 255), (60, 80, 110, 0)))

    def test_texture_edits_keep_texture_uv_sampler_factor_alpha_and_toon_slots(self):
        body = self.asset.doc["materials"][0]
        body["pbrMetallicRoughness"] = {"baseColorFactor": [.2, .4, .6, .35]}
        body["extensions"] = {"KHR_materials_unlit": {}}
        patch_values = {"base": 0, "shade": 1, "texture_detail": .5, "specular": .2, "specular_mask": 1,
                        "rim_mask": 1, "rim_color": "#0a80ff", "face_shadow": 1, "ramp_softness": .3}
        previous = {"controls": {"shade_tint": "#222222"}}
        result = surface.apply(self.asset, "body", 0, patch_values, previous, [self.prim])
        self.assertNotIn("COLOR_0", self.prim["attributes"])
        self.assertNotIn("shade_tint", result["controls"])
        self.assertEqual(body["pbrMetallicRoughness"], {"baseColorFactor": [1, 1, 1, .35],
                                                       "baseColorTexture": {"index": 5}, "metallicFactor": 0})
        ext = body["extensions"]
        self.assertNotIn("KHR_materials_unlit", ext)
        toon = ext[surface.MTOON]
        self.assertEqual({k: toon[k] for k in ("shadingToonyFactor", "shadeColorFactor", "shadeMultiplyTexture",
                                               "outlineWidthMode", "shadingShiftTexture", "rimMultiplyTexture")}, {
            "shadingToonyFactor": .7, "shadeColorFactor": [1, 1, 1], "shadeMultiplyTexture": {"index": 1},
            "outlineWidthMode": "none", "shadingShiftTexture": {"index": 4, "scale": -1},
            "rimMultiplyTexture": {"index": 3},
        })
        self.assertEqual(ext[surface.SPECULAR], {"specularFactor": .2, "specularTexture": {"index": 2}})
        self.assertEqual(self.asset.used, [surface.MTOON, surface.SPECULAR])
        self.assertEqual([name for name, im in self.asset.embedded],
                         ["body.base", "body.shade", "body.specular_mask", "body.rim_mask", "body.face_shadow", "body.base"])
        self.assertEqual(self.asset.embedded[2][1].getpixel((0, 0)), (64, 64, 64, 64))
        toned = surface.apply(self.asset, "body", 0, {"shade_tint": "#224488", "matcap": 1}, result, [self.prim])
        self.assertNotIn("shade", toned["controls"])
        self.assertEqual(body["extensions"][surface.MTOON]["matcapFactor"], [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "^body needs UV0 for texture maps$"):
            surface.apply(Asset(), "body", 0, {"shade": 1}, {}, [{"attributes": {"POSITION": 0}}])

    def test_inherited_texture_requires_uv0_and_replace_clears_only_old_appearance(self):
        tex = self.asset.embed(self.asset.image(0), "loaded", sampler=2)
        body = self.asset.doc["materials"][0]
        body["pbrMetallicRoughness"] = {"baseColorTexture": {"index": tex, "texCoord": 1}}
        self.prim["attributes"].pop("COLOR_0")
        with self.assertRaisesRegex(ValueError, "^Supply an untransformed UV0 base for body$"):
            surface.apply(self.asset, "body", 0, {}, {}, [self.prim])
        del body["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"]
        inherited = surface.apply(self.asset, "body", 0, {"texture_detail": .5}, {}, [self.prim])
        self.assertEqual(inherited["controls"]["base"], tex)
        self.assertEqual(self.asset.doc["textures"][-1], {"sampler": 2})
        self.assertEqual(body["extensions"][surface.MTOON]["shadeMultiplyTexture"], {"index": 1})
        body["extras"] = {"artpipeDepth": {"thresholdTexture": {"index": 3}}}
        replaced = surface.apply(self.asset, "body", 0, {"replace": True, "base": "#0a80ff"}, {
            "controls": {"base": "#ffffff", "matcap": 2, "normal_smoothing": .5},
        }, [self.prim])
        body = self.asset.doc["materials"][0]
        self.assertEqual((body["name"], body["doubleSided"]), ("body", True))
        self.assertNotIn("extras", body)
        self.assertEqual(replaced["controls"], {"base": "#0a80ff", "normal_smoothing": .5})
        self.assertEqual(body["extensions"][surface.MTOON]["shadingToonyFactor"], 0)
        np.testing.assert_allclose(body["pbrMetallicRoughness"]["baseColorFactor"],
                                   [10 / 255 / 12.92, .21586050011389926, 1., 1.], atol=1e-12)
        body["extras"] = {"artpipeDepth": {"obsolete": 1}}
        surface.apply(self.asset, "body", 0, {}, replaced, [self.prim])
        self.assertNotIn("extras", body)

    def test_proxy_hull_and_recolor_pass_exact_controls_and_keep_geometry(self):
        asset = self.asset
        with patch.object(surface, "normals") as normals, \
                patch.object(surface.hull, "build", return_value={"material": 0}) as hull:
            result = surface.apply(asset, "body", 0, {"base": "#333333", "proxy_mesh": "proxy",
                                                     "hull_width": .012, "outline_mask": 1}, {}, [self.prim])
        self.assertEqual(normals.call_args.args[-1], {"proxy_mesh": "proxy"})
        self.assertEqual(result["hull"], {"material": 0})
        self.assertEqual(hull.call_args.args[3], .012)
        width_factor = hull.call_args.args[5]
        np.testing.assert_array_equal(width_factor({"attributes": {"POSITION": 0}}), [1., 1., 1.])
        with patch.object(surface, "read", return_value=sentinel.uv), \
                patch.object(surface.depth, "sample", return_value=np.array([.25, .5, 1.])) as sample:
            np.testing.assert_array_equal(width_factor(self.prim), [.25, .5, 1.])
            self.assertEqual(sample.call_args.args[0].getpixel((0, 0)), (64, 64, 64))
            self.assertIs(sample.call_args.args[1], sentinel.uv)
        asset.doc["materials"].append({"pbrMetallicRoughness": {"baseColorFactor": [1., 1., 1., .7]}})
        result["hull"] = {"material": 1}
        result["controls"]["outline_color"] = "#0a80ff"
        with patch.object(surface, "derive", return_value={}), patch.object(surface.hull, "build") as build:
            edited = surface.apply(asset, "body", 0, {"base": "#777777"}, result, [self.prim])
        self.assertEqual(edited["hull"], {"material": 1})
        build.assert_not_called()
        np.testing.assert_allclose(asset.doc["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"],
                                   [10 / 255 / 12.92, .21586050011389926, 1., .7], atol=1e-12)
        def palette_edit(asset, name, parts, controls, patch, factor, pbr, *, rebase):
            controls["palette_tones"] = {"line": "#00ff00"}
            controls["outline_color"] = surface.PALETTE
            return {}

        with patch.object(surface, "derive", side_effect=palette_edit):
            surface.apply(asset, "body", 0, {"palette": 0}, result, [self.prim])
        self.assertEqual(asset.doc["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"], [0., 1., 0., .7])
        with patch.object(surface.hull, "build", return_value={"material": 1}) as build:
            surface.apply(asset, "body", 0, {"outline_mask": 1}, result, [self.prim])
        self.assertEqual(build.call_args.args[3], .012)
        with patch.object(surface.depth, "mesh_points", return_value=np.zeros((3, 3))):
            with self.assertRaisesRegex(ValueError, "^Supply proxies and proxy_mesh again to edit the normals of body$"):
                surface.normals(asset, "body", [self.prim], {"normal_proxy": True, "proxy_mesh": True}, {})

    def test_derive_bakes_thresholds_and_hair_mask_with_exact_caster_and_slope(self):
        asset = self.asset
        asset.doc["materials"].append({"name": "hair"})
        asset.primitives[1] = [sentinel.caster]
        controls = {"bake_size": 32}
        hair = {"casters": ["hair"], "elevation": 12, "softness": .01, "drop": .3, "strength": .6}
        threshold = Image.new("RGB", (2, 1), (100, 100, 100))
        mask = Image.new("RGB", (2, 1), (51, 23, 24))
        with patch.object(surface.depth, "threshold", return_value=threshold) as bake, \
                patch.object(surface.depth, "hair_shadow", return_value=mask) as shadow:
            extras = surface.derive(asset, "body", [self.prim], controls, {"threshold_map": "bake", "hair_shadow": hair},
                                    [1, 1, 1, 1], {})
        bake.assert_called_once_with(asset.doc, b"fixture", [self.prim], 32)
        shadow.assert_called_once_with(asset.doc, b"fixture", [self.prim], [sentinel.caster], 32, 12, .01, .3)
        self.assertEqual(extras, {"thresholdTexture": {"index": 0}, "hairShadowTexture": {"index": 1, "strength": .6}})
        controls["face_shadow"] = asset.embed(Image.new("RGB", (2, 1), (120, 10, 20)), "face")
        controls["shadow_strength"] = .4
        texture_id = surface.shift_texture(asset, "body", controls)
        self.assertEqual(asset.texture(texture_id).get_flattened_data(), ((55, 55, 55), (55, 55, 55)))
        del controls["shadow_strength"]
        texture_id = surface.shift_texture(asset, "body", controls)
        self.assertEqual(asset.texture(texture_id).getpixel((0, 0)), (91, 91, 91))
        removal = surface.derive(asset, "body", [self.prim], controls, {"threshold_map": "none", "hair_shadow": {"casters": []}},
                                 [1, 1, 1, 1], {})
        self.assertEqual(removal, {})
        palette_controls = {"palette_colors": ["#ffffff"], "palette_tones": {"line": "#123456"}}
        with patch.object(surface.palette, "roles", side_effect=AssertionError("base unchanged")):
            self.assertEqual(surface.derive(asset, "body", [], palette_controls, {}, [1, 1, 1, 1], {}), {})

    def test_maps_apply_linear_light_factors_and_supply_explicit_mask_defaults(self):
        asset = self.asset
        index = asset.embed(asset.image(0), "source")
        shifted = asset.embed(Image.new("RGB", (2, 1), (130, 30, 50)), "shift")
        asset.doc["materials"][0].update(
            pbrMetallicRoughness={"baseColorTexture": {"index": index}, "baseColorFactor": [.5, .5, .5, .7]},
            extensions={surface.MTOON: {"shadeColorFactor": [1, 1, 1], "shadingShiftTexture": {"index": shifted}}},
        )
        maps = dict(surface.maps(asset, {"material": 0, "controls": {"rim_color": "#0a80ff"}}))
        self.assertEqual(maps["base"].getpixel((0, 0)), (64, 86, 161, 128))
        self.assertEqual(maps["shade"].getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(maps["face_shadow"].getpixel((0, 0)), 0)
        self.assertEqual(maps["rim_mask"].getpixel((0, 0)), 255)
        self.assertEqual(maps["rim_color"].getpixel((0, 0)), (10, 128, 255))
        self.assertEqual(maps["rim_color"].size, (1, 1))
        self.assertEqual(maps["shading_shift"].getpixel((0, 0)), 130)
        self.assertEqual(surface.base_color(asset, [.2, .4, .6, .7], {"baseColorTexture": {"index": index}}), "#5a78dc")
