"""Tiny independent patches, skin preservation and a VRM reopen without Blender."""
import copy
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import glbcheck
import main
import registry
import vrm
from capabilities.charlook import run
from capabilities.meshparts import run as meshparts
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb


class LookTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        doc, data = _minimal_triangle_doc_and_bin(with_skin=True, with_animation=True)
        names = {"hips": 1}
        doc["nodes"][1]["name"] = "hips"
        for role, parent in vrm.PARENTS.items():
            if role not in vrm.REQUIRED or role in names:
                continue
            while parent not in names:
                parent = vrm.PARENTS[parent]
            names[role] = len(doc["nodes"])
            doc["nodes"][names[parent]].setdefault("children", []).append(names[role])
            doc["nodes"].append(dict(name=role))
        doc["skins"] = [dict(joints=list(names.values()))]
        mesh = doc["meshes"][0]
        mesh.update(extras=dict(targetNames=["Brow", "Blink"]), weights=[0, 0])
        p = mesh["primitives"][0]
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=24, target=34962))
        data.extend(struct.pack("<6f", 0, 0, 1, 0, 1, 1))
        p["attributes"]["TEXCOORD_0"] = len(doc["accessors"])
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"])-1, componentType=5126,
                                     count=3, type="VEC2"))
        p.update(material=0, targets=[{"POSITION": 0}, {"POSITION": 0, "NORMAL": 1}])
        doc["materials"] = [dict(name=k) for k in ("Skin", "Eyes", "Brows")]
        for i in (1, 2):
            mesh["primitives"].append(dict(copy.deepcopy(p), material=i))
        doc["buffers"][0]["byteLength"] = len(data)
        self.source = self.root / "source.glb"
        self.source.write_bytes(_pack_glb(doc, data))
        self.images = []
        for i in range(4):
            im = Image.new("RGBA", (7, 5), (50*i, 39, 81, 255))
            im.putpixel((1, 2), (222, 45, 0, 127))
            path = self.root / f"{i}.png"
            im.save(path)
            self.images.append(str(path))
        self.options = dict(name="Example", authors=["A"], licenseUrl=vrm.LICENSE)
        self.settings = dict(
            images=self.images, vrm=self.options,
            materials={"Skin": dict(base=2, shade="#825069", normal_smoothing=.75,
                                    outline_width=.003, outline_color="#212121", outline_mask=3,
                                    ramp_softness=.1, specular_mask=1, rim_mask=2, face_shadow=3)},
            atlases={"Eyes": [dict(name="open", image=1), dict(name="closed", image=2)],
                     "Brows": [dict(name="level", image=3)]},
            expressions={"blink": dict(tiles={"Eyes": "closed"}, morphs={"Blink": 1})})

    def apply(self, name, source, **opts):
        folder = self.root / name
        folder.mkdir()
        step = registry.normalize(dict(kind="charlook", input=str(source), **opts))
        registry.validate(step)
        result = run.run(step, folder, Path, None)
        return result, json.loads((folder / "look.json").read_text())

    def test_static_parts_keep_regions_and_require_skin_for_vrm(self):
        face = dict(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]],
                    uv=[[0, 0], [1, 0], [0, 1]], regions={"LID": [1, 2], "BROW": [0, 2]})
        base = dict(kind="meshparts", id="parts", seed=1, parts={"Face": face, "Hat": face})
        patch = dict(kind="charlook", id="paint", seed=2, input="@parts", materials={"Face": {"base": "#324567"}})
        main.validate(dict(steps=[base, patch]), slots={})
        source = meshparts.run(registry.normalize(base), self.root, Path, None)
        doc, blob, _ = glbcheck._parse_glb_container(source)
        for i, change in enumerate([dict(shade="#6b4451"), dict(base=0), dict(outline_width=.01)]):
            with self.subTest(change=change):
                out, _ = self.apply(f"edit{i}", source, images=self.images, materials={"Face": change})
                after, data, _ = glbcheck._parse_glb_container(out)
                self.assertEqual(blob, data[:len(blob)])
                self.assertEqual(after["meshes"], doc["meshes"])
                self.assertEqual(after["materials"][1], doc["materials"][1])
                self.assertIn("VRMC_materials_mtoon", after["materials"][0]["extensions"])
        with self.assertRaisesRegex(ValueError, "skin"):
            self.apply("unbound", source, vrm=self.options)

    def test_maps_and_avatar(self):
        output, look = self.apply("take", self.source, **self.settings)
        doc, data, _ = glbcheck._parse_glb_container(output)
        source, binary, _ = glbcheck._parse_glb_container(self.source)
        self.assertEqual(binary, data[:len(binary)])
        for k in ("animations", "skins", "nodes"):
            self.assertEqual(doc[k], source[k])
        before = source["meshes"][0]["primitives"]
        after = doc["meshes"][0]["primitives"]
        self.assertEqual(before[1:], after[1:])
        self.assertNotEqual(after[0]["targets"][1]["NORMAL"], 1)
        norm = glbcheck._read_accessor_array(after[0]["attributes"]["NORMAL"], doc["accessors"],
                                             doc["bufferViews"], [data])
        np.testing.assert_allclose(np.linalg.norm(norm, axis=1), 1)
        model, _, _ = vrm.read(output.with_suffix(".vrm"))
        self.assertNotIn("animations", model)
        self.assertEqual(doc["materials"], model["materials"])
        ext = model["materials"][0]["extensions"]
        toon = ext["VRMC_materials_mtoon"]
        self.assertEqual(toon["shadingToonyFactor"], .9)
        self.assertEqual(toon["shadingShiftTexture"]["scale"], -1)
        self.assertEqual(toon["outlineWidthMode"], "worldCoordinates")
        asset = run.Asset(output, [])
        spec = asset.texture(ext["KHR_materials_specular"]["specularTexture"]["index"])
        self.assertEqual(spec.getpixel((0, 0))[3], 50)
        bind = model["extensions"]["VRMC_vrm"]["expressions"]["preset"]["blink"]
        self.assertTrue(bind["isBinary"])
        self.assertEqual(bind["morphTargetBinds"], [dict(node=0, index=1, weight=1)])
        target, = bind["textureTransformBinds"]
        region = look["atlases"]["Eyes"]["regions"]["closed"]
        self.assertEqual(target, dict(material=1, offset=region["offset"], scale=region["scale"]))
        with Image.open(output.parent / look["atlases"]["Eyes"]["atlas"]) as sheet:
            with Image.open(self.images[2]) as src:
                self.assertEqual(sheet.crop(region["box"]).tobytes(), src.tobytes())
        for part in look["materials"]["Skin"]["maps"].values():
            self.assertTrue((output.parent / part).is_file())

    def test_motionlayer_and_avatar_share_expression_names(self):
        source, look = self.apply("style", self.source, **self.settings)
        folder = self.root / "motion"
        folder.mkdir()
        step = registry.normalize(dict(
            kind="motionlayer", input=str(source),
            layers=[dict(name="Close", weights={"Blink": [[0, 0], [.2, 1], [.3, 0]]}),
                    dict(name="Turn", rotations={"head": [[0, 0, 0, 0], [.5, 0, 25, 0]]})],
            vrma=[dict(clip="Close", expressions={"Blink": "blink"}), dict(clip="Turn")]))
        registry.validate(step)
        animated = registry.run_module("motionlayer").run(step, folder, Path, None)
        restyle, _ = self.apply("restyle", animated, materials={"Skin": dict(ramp_softness=.2)}, vrm=self.options)
        updated = glbcheck._parse_glb_container(restyle)[0]
        self.assertEqual(updated["animations"], glbcheck._parse_glb_container(animated)[0]["animations"])
        avatar = vrm.read(restyle.with_suffix(".vrm"))[0]["extensions"]["VRMC_vrm"]
        self.assertEqual(look["bindings"], avatar["expressions"])
        clips = [glbcheck._parse_glb_container(folder / f"clip{i}.vrma")[0] for i in (1, 2)]
        curves, body = [clip["extensions"]["VRMC_vrm_animation"] for clip in clips]
        self.assertEqual(set(curves["expressions"]["preset"]), set(avatar["expressions"]["preset"]))
        self.assertEqual(set(body["humanoid"]["humanBones"]), set(avatar["humanoid"]["humanBones"]))

    def test_patch_isolation(self):
        first, look = self.apply("first", self.source, **self.settings)
        added, second = self.apply("raise", first, expressions={"raise": dict(morphs={"Brow": .65})})
        self.assertEqual(glbcheck._parse_glb_container(first)[1], glbcheck._parse_glb_container(added)[1])
        self.assertEqual(look["bindings"]["preset"], second["bindings"]["preset"])
        self.assertFalse(second["bindings"]["custom"]["raise"]["isBinary"])
        redrawn, third = self.apply("redraw", added, images=self.images,
                                    atlases={"Eyes": [dict(name="open", image=0), dict(name="half", image=3)]})
        self.assertEqual(look["materials"], third["materials"])
        self.assertEqual(look["atlases"]["Brows"], third["atlases"]["Brows"])
        self.assertNotEqual(look["bindings"]["preset"], third["bindings"]["preset"])
        for tile, same in (("open", False), ("closed", True)):
            path = look["atlases"]["Eyes"]["tiles"][tile]
            self.assertEqual((first.parent / path).read_bytes() == (redrawn.parent / path).read_bytes(), same)
        restored, fourth = self.apply("color", redrawn, materials={"Skin": dict(shade="#e1631c", normal_smoothing=0)})
        self.assertEqual(third["bindings"], fourth["bindings"])
        self.assertEqual(fourth["materials"]["Skin"]["normals"], [1])
        self.assertEqual(third["atlases"], fourth["atlases"])
        self.assertEqual(glbcheck._parse_glb_container(restored)[1], glbcheck._parse_glb_container(redrawn)[1])
        swapped, fifth = self.apply("swap", restored, materials={"Skin": dict(replace=True, base="#e1631c")})
        skin = fifth["materials"]["Skin"]
        self.assertNotIn("face_shadow", skin["controls"])
        self.assertNotIn("KHR_materials_specular", skin["parameters"]["extensions"])
        self.assertEqual(fifth["atlases"], fourth["atlases"])
        self.assertEqual(glbcheck._parse_glb_container(swapped)[1], glbcheck._parse_glb_container(restored)[1])

    def test_sparse_shape_normals_and_non_destructive_detail(self):
        doc, blob, _ = glbcheck._parse_glb_container(self.source)
        start = len(blob)
        doc["bufferViews"].extend([dict(buffer=0, byteOffset=start, byteLength=1),
                                   dict(buffer=0, byteOffset=start+4, byteLength=12)])
        n = len(doc["bufferViews"])
        doc["accessors"].append(dict(type="VEC3", componentType=5126, count=3, sparse=dict(
            count=1, indices=dict(bufferView=n-2, componentType=5121), values=dict(bufferView=n-1))))
        prim = doc["meshes"][0]["primitives"][0]
        prim["targets"][1]["NORMAL"] = len(doc["accessors"])-1
        blob += struct.pack("<B3xfff", 2, 1, 0, -1)
        doc["buffers"][0]["byteLength"] = len(blob)
        self.source.write_bytes(_pack_glb(doc, blob))
        result, look = self.apply("smooth", self.source, images=self.images, materials={
            "Skin": dict(base=2, texture_detail=0, normal_smoothing=1)})
        doc, blob, _ = glbcheck._parse_glb_container(result)
        delta = doc["meshes"][0]["primitives"][0]["targets"][1]["NORMAL"]
        values = glbcheck._read_accessor_array(delta, doc["accessors"], doc["bufferViews"], [blob])
        self.assertGreater(values[0, 0], 0)
        np.testing.assert_allclose(values[0], values[2])
        path = look["materials"]["Skin"]["maps"]["base"]
        with Image.open(result.parent / path) as im:
            self.assertEqual(im.getpixel((0, 0))[:3], im.getpixel((1, 2))[:3])
        restored, _ = self.apply("detail", result, materials={"Skin": dict(texture_detail=1)})
        with Image.open(restored.parent / path) as im, Image.open(self.images[2]) as original:
            self.assertEqual(im.tobytes(), original.tobytes())

    def test_planner_and_rejections(self):
        step = dict(kind="charlook", id="look", input="$rig", seed=5,
                    preview=dict(views=[dict(yaw=25)]), **self.settings)
        step["images"] = ["$a", "$b", "$c", "$d"]
        main.validate(dict(steps=[step, dict(kind="charlook", id="patch", input="@look", seed=8,
                                             images=["@look/parts/material-Eyes/tile-open.png",
                                                     "@look/parts/material-Skin/base.png"],
                                             atlases={"Eyes": [dict(name="test", image=0)]},
                                             materials={"Skin": dict(base=1)}),
                                  dict(kind="glbcheck", id="check", seed=9,
                                             input="@look", compare="@look/look.vrm")]), slots={})
        self.assertEqual(registry.needs(step)["group"], "blender")
        self.assertFalse(registry.outputs(step)["view0.png"]["deliver"])
        for bad in [dict(materials={"Skin": dict(base=True)}), dict(materials={"Skin": dict(base=4)}),
                    dict(materials={"Skin": dict(replace=True)}),
                    dict(materials={"Eyes": {}}), dict(atlases={"Eyes": []}),
                    dict(expressions={"blink": dict(morphs={"Blink": -1})}),
                    dict(materials={"Skin": dict(ramp_softness=1.25)}), dict(preview=dict(views=[]))]:
            with self.subTest(bad), self.assertRaises(ValueError):
                registry.validate(dict(step, **bad))
        for i, bad in enumerate([dict(materials={"Unknown": {}}), dict(expressions={"aa": dict(morphs={"A": 1})}),
                                 dict(expressions={"blink": dict(tiles={"Brows": "lost"})})]):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.apply(f"bad{i}", self.source, **dict(self.settings, **bad))

    def test_a_normal_control_keeps_the_authored_normals_on_record(self):
        before = glbcheck._parse_glb_container(self.source)[0]["meshes"][0]["primitives"][0]
        output, look = self.apply("cheek", self.source, materials={"Skin": dict(base="#324567", cheek_shadow=.4)})
        prim = glbcheck._parse_glb_container(output)[0]["meshes"][0]["primitives"][0]
        # No smoothing, so the stored normals stay as authored, but the patch records the author's basis.
        self.assertEqual(prim["attributes"]["NORMAL"], before["attributes"]["NORMAL"])
        self.assertEqual(prim["extras"]["artpipeNormals"],
                         dict(base=before["attributes"]["NORMAL"],
                              targets=[t.get("NORMAL") for t in before["targets"]]))
        self.assertEqual(look["materials"]["Skin"]["normals"], [before["attributes"]["NORMAL"]])

    def test_depth_parts_survive_vrm_export(self):
        materials = dict(self.settings["materials"])
        materials["Skin"] = dict(materials["Skin"], hull_width=.002, threshold_map="bake", bake_size=64,
                                 shade_shift=-.1, normal_proxy=1)
        output, look = self.apply("depth", self.source, **dict(self.settings, materials=materials))
        model, _, _ = vrm.read(output.with_suffix(".vrm"))
        hull = look["hulls"]["Skin"]
        self.assertEqual(model["nodes"][hull["nodes"][0]]["skin"], 0)
        self.assertEqual(model["materials"][hull["material"]]["name"], "Skin outline")
        skin = model["materials"][0]
        self.assertIn("thresholdTexture", skin["extras"]["artpipeDepth"])
        self.assertEqual(skin["extensions"]["VRMC_materials_mtoon"]["shadingShiftFactor"], -.1)
        binds = model["extensions"]["VRMC_vrm"]["expressions"]["preset"]["blink"]["morphTargetBinds"]
        self.assertIn(dict(node=hull["nodes"][0], index=1, weight=1), binds)
        # A VRM is a GLB container, so a base character VRM takes a depth edit directly.
        again, relook = self.apply("fromvrm", output.with_suffix(".vrm"), materials={"Skin": {"hull_width": .004}})
        self.assertEqual(relook["hulls"]["Skin"]["meshes"], hull["meshes"])


class LookExecutionContractTests(unittest.TestCase):
    def test_node_matrix_affine_and_quaternion(self):
        diagonal = dict(translation=[4, 5, 6])
        np.testing.assert_array_equal(run._matrix({}), np.eye(4))
        np.testing.assert_array_equal(run._matrix(diagonal), [
            [1, 0, 0, 4], [0, 1, 0, 5], [0, 0, 1, 6], [0, 0, 0, 1],
        ])
        np.testing.assert_array_equal(run._matrix(dict(matrix=list(range(16)))), [
            [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15],
        ])
        rotation = np.array([1, 2, 3, 4]) / np.sqrt(30)
        expected = np.array([[4, -20, 22], [28, 10, 4], [-10, 20, 20]]) / 30
        result = run._matrix(dict(diagonal, rotation=rotation, scale=[2, 3, 5]))
        np.testing.assert_allclose(result[:3, :3], expected * [2, 3, 5])
        np.testing.assert_array_equal(result[:3, 3], [4, 5, 6])
        np.testing.assert_array_equal(result[3], [0, 0, 0, 1])

    def test_asset_validation_preserves_extras_and_used_extensions(self):
        from unittest.mock import patch

        source = Path("character.glb")
        parts = dict(materials={"Face": {"material": 0}}, atlases={}, expressions={})
        prim = {"material": 0}
        doc = dict(skins=[{}], meshes=[{"primitives": [prim]}],
                   extras={"author": "Example", "artpipeLook": parts},
                   extensionsUsed=["KHR_texture_transform"])
        with (patch.object(run.glb_animation, "self_contained", return_value=doc),
              patch.object(run.glb_animation, "binary_buffer", return_value=object()),
              patch.object(run.glbcheck, "inspect_glb") as inspect):
            asset = run.Asset(source, [])
            inspect.assert_called_once_with(source, require_skin=True, check_quality=False)
            self.assertIs(asset.parts, parts)
            self.assertEqual(asset.doc["extras"]["author"], "Example")
            self.assertEqual(asset.primitives, {0: [prim]})
            asset.use("KHR_texture_transform", "VRMC_materials_mtoon")
            self.assertEqual(doc["extensionsUsed"], ["KHR_texture_transform", "VRMC_materials_mtoon"])
            doc["skins"] = []
            self.assertTrue(run.Asset(source, [], avatar=True).require_skin)
            self.assertFalse(run.Asset(source, []).require_skin)
            doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]
            with self.assertRaisesRegex(ValueError, "^Expand required extensions before editing the GLB$"):
                run.Asset(source, [])

    def test_proxy_uses_active_scene_and_world_transforms(self):
        from types import SimpleNamespace
        from unittest.mock import call, patch
        from capabilities.charlook import geometry

        prim = {"attributes": {"POSITION": 0, "NORMAL": 1}}
        doc = dict(scenes=[{"nodes": [0]}, {"nodes": [3]}],
                   nodes=[dict(translation=[2, 0, 0], children=[2]), {},
                          dict(mesh=0, translation=[0, 3, 0], scale=[2, 1, 1]), {}],
                   meshes=[{"primitives": [prim]}])
        asset = run.Asset.__new__(run.Asset)
        asset.proxies = ["first.glb", "other.glb"]
        accessors = [np.array([[0, 0, 0], [1, 1, 1]]), np.array([[1, 1, 0], [0, 0, 1]])]
        with (patch.object(run.glb_animation, "self_contained", return_value=doc) as read_doc,
              patch.object(run.glb_animation, "binary_buffer", return_value=SimpleNamespace(data=b"data")) as get_buffer,
              patch.object(geometry, "read", side_effect=lambda _doc, _data, i: accessors[i]) as read):
            points, normals = asset.proxy(0)
            read_doc.assert_called_once_with("first.glb")
            get_buffer.assert_called_once_with("first.glb", doc)
            self.assertEqual(read.call_args_list, [call(doc, b"data", 0), call(doc, b"data", 1)])
            np.testing.assert_allclose(points, [[2, 3, 0], [4, 4, 1]])
            np.testing.assert_allclose(normals, [[1 / np.sqrt(5), 2 / np.sqrt(5), 0], [0, 0, 1]])
            del prim["attributes"]["NORMAL"]
            with self.assertRaisesRegex(ValueError, "^Proxy meshes need NORMAL$"):
                asset.proxy(0)
            doc["scene"] = 1
            with self.assertRaisesRegex(ValueError, "^Proxy GLB has no meshes$"):
                asset.proxy(0)

    def test_embedded_textures_preserve_pixels_and_sampler_policy(self):
        from types import SimpleNamespace

        asset = run.Asset.__new__(run.Asset)
        asset.doc = {}
        buffer = SimpleNamespace(data=bytearray(b"prefix"), views=[])

        def append(data):
            fields = dict(byteOffset=len(buffer.data), byteLength=len(data))
            buffer.views.append(fields)
            buffer.data.extend(data)
            return len(buffer.views) - 1

        buffer.append = append
        asset.buf = buffer
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.png"
            Image.new("RGB", (3, 2), (17, 29, 43)).save(source)
            asset.images = [source]
            image = asset.image(0)
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.getpixel((2, 1)), (17, 29, 43, 255))
        image.putpixel((1, 0), (23, 31, 54, 67))
        self.assertEqual(asset.embed(image, "default"), 0)
        self.assertEqual(asset.embed(image, "clamped", clamp=True), 1)
        self.assertEqual(asset.embed(image, "explicit", sampler=0), 2)
        self.assertEqual(asset.embed(image, "second clamp", clamp=True), 3)
        self.assertEqual(asset.doc["samplers"], [
            {"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071},
        ])
        self.assertEqual(asset.doc["textures"], [
            {"name": "default", "source": 0},
            {"name": "clamped", "source": 1, "sampler": 0},
            {"name": "explicit", "source": 2, "sampler": 0},
            {"name": "second clamp", "source": 3, "sampler": 0},
        ])
        self.assertEqual(asset.doc["images"][1], {"name": "clamped", "bufferView": 1, "mimeType": "image/png"})
        self.assertEqual(asset.texture(1).tobytes(), image.tobytes())
        del buffer.views[0]["byteOffset"]
        del buffer.data[:6]
        self.assertEqual(asset.texture(0).getpixel((1, 0)), (23, 31, 54, 67))

    def test_describe_writes_exact_expression_files(self):
        asset = run.Asset.__new__(run.Asset)
        asset.parts = dict(materials={}, atlases={}, expressions={"wink": {}})
        bindings = {"preset": {"wink": {"isBinary": True}}}
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            asset.describe(dest, bindings)
            self.assertEqual(json.loads((dest / "parts/expressions.json").read_text()), bindings)
            self.assertEqual(json.loads((dest / "look.json").read_text()), {
                "materials": {}, "atlases": {}, "expressions": {"wink": {}},
                "bindings": bindings, "hulls": {},
            })

    def test_runner_checks_output_and_exports_preview_and_vrm(self):
        from unittest.mock import call, patch

        dest = Path("result")
        bindings = {"preset": {"wink": {}}}
        material = {"name": "Face"}
        preview = dict(views=[dict(expression="wink"), dict(name="neutral")])
        step = dict(input="base", images=["paint"], proxies=["proxy"], vrm={"name": "Example"},
                    preview=preview, seed=43)
        model = dict(extensions={"VRMC_vrm": {"expressions": bindings}}, materials=[material])
        resolve = Path
        with (patch.object(run, "Asset") as factory,
              patch.object(run.glbcheck, "inspect_glb") as inspect,
              patch.object(run.vrm, "export") as export,
              patch.object(run.vrm, "read", return_value=(model, None, None)),
              patch.object(run.spatial, "write_json") as write_json,
              patch.object(run.spatial, "run_blender") as blender):
            asset = factory.return_value
            asset.patch.return_value = bindings
            asset.parts = {"expressions": {"wink": {}}}
            asset.doc = {"materials": [material]}
            asset.require_skin = True
            self.assertEqual(run.run(step, dest, resolve, None), dest / "look.glb")
            factory.assert_called_once_with(Path("base"), [Path("paint")], avatar=True, proxies=[Path("proxy")])
            asset.buf.write.assert_called_once_with(dest / "look.glb", asset.doc)
            inspect.assert_called_once_with(dest / "look.glb", require_skin=True, check_quality=False)
            export.assert_called_once_with(dest / "look.glb", dest / "look.vrm", step["vrm"], expressions=bindings)
            asset.describe.assert_called_once_with(dest, bindings)
            self.assertEqual(write_json.call_args_list, [call(dest / "preview.json", dict(preview, seed=43))])
            blender.assert_called_once_with(dest, "capabilities/charlook/scene.py")

            bad_preview = dict(preview, views=[dict(expression="absent")])
            with self.assertRaisesRegex(ValueError, "^Unknown preview expression absent$"):
                run.run(dict(step, preview=bad_preview), dest, resolve, None)
            model["materials"] = []
            with self.assertRaisesRegex(ValueError, "^VRM lost material or expression data$"):
                run.run(step, dest, resolve, None)

    def test_describe_keeps_correct_material_and_separates_hull_alpha(self):
        from unittest.mock import patch

        asset = run.Asset.__new__(run.Asset)
        hull = {"detached": False, "material": 1}
        asset.parts = dict(materials={"Face": {"material": 0, "hull": hull}}, atlases={}, expressions={})
        face = {"name": "Face", "doubleSided": True}
        ink = {"name": "Ink", "pbrMetallicRoughness": {"baseColorFactor": [.2, .3, .4, .75]}}
        asset.doc = {"materials": [face, ink]}
        asset.primitives = {0: [{"attributes": {"NORMAL": 3}}]}
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(run.surface, "maps", return_value=[])):
            dest = Path(directory)
            asset.describe(dest, {})
            report = json.loads((dest / "look.json").read_text())
            self.assertEqual(report["materials"]["Face"], {
                "material": 0, "maps": {}, "normals": [3], "hull": hull, "parameters": face,
            })
            self.assertEqual(report["hulls"]["Face"], dict(hull, name="Ink", color=[.2, .3, .4]))
class ContractTests(unittest.TestCase):
    """The declared plan: accepted keys, ranges and the output list. No mesh is loaded."""

    MAP_KEYS = ("base", "shade", "specular_mask", "rim_mask", "outline_mask", "face_shadow",
                "outline_color", "rim_color")

    def step(self, **opts):
        return dict(kind="charlook", id="look", seed=5, input="$rig", images=["$a", "$b"], **opts)

    def test_declared_outputs_list_a_part_per_material_map(self):
        files = registry.outputs(self.step(
            atlases={"Eyes": [dict(name="open", image=0)]},
            materials={"Skin": dict(base="#324567", threshold_map="bake", matcap="palette",
                                     ramp="palette", hair_shadow={"casters": ["Hair"]})}))
        for key in (*self.MAP_KEYS, "threshold_map", "matcap", "ramp", "hair_shadow"):
            with self.subTest(key=key):
                self.assertEqual(files[f"parts/material-Skin/{key}.png"], dict(type="image", deliver=False))
        self.assertEqual(files["parts/expressions.json"], dict(type="json", deliver=False))
        for path in ("parts/material-Eyes/atlas.png", "parts/material-Eyes/tile-open.png"):
            with self.subTest(path=path):
                self.assertEqual(files[path], dict(type="image", deliver=False))
        self.assertEqual(files["look.glb"], dict(type="glb", deliver=True))

    def test_unit_controls_take_their_whole_range(self):
        for key in ("ramp_softness", "texture_detail", "normal_smoothing", "specular", "shadow_strength",
                    "normal_proxy", "nose_shadow", "cheek_shadow"):
            with self.subTest(key=key):
                registry.validate(self.step(materials={"Skin": {key: .5}}))
                with self.assertRaisesRegex(ValueError, f"{key} must be in"):
                    registry.validate(self.step(materials={"Skin": {key: 1.25}}))

    def test_map_controls_address_an_image_index(self):
        row = dict(base=1, shade=0, specular_mask=1, rim_mask=0, outline_mask=1, face_shadow=0,
                   normal_mask=1, palette=0, threshold_map=1, matcap=0)
        registry.validate(self.step(materials={"Skin": row}))
        with self.assertRaisesRegex(ValueError, "Invalid images index"):
            registry.validate(self.step(materials={"Skin": dict(normal_mask=2)}))

    def test_hair_shadow_bounds_are_inclusive(self):
        def paint(hair):
            return self.step(materials={"Skin": {"base": "#324567", "hair_shadow": hair}})

        for hair in [{"casters": ["Hair"], "elevation": 0},
                     {"casters": ["Hair"], "elevation": 90},
                     {"casters": ["Hair"], "elevation": 45, "softness": .01, "drop": .02, "strength": 0},
                     {"casters": ["Hair"], "strength": 1},
                     {"casters": ["Hair"], "softness": 0, "drop": 0}]:
            with self.subTest(hair=hair):
                registry.validate(paint(hair))
        for hair in [{"casters": ["Hair"], "elevation": 91}, {"casters": ["Hair"], "elevation": -1},
                     {"casters": ["Hair"], "strength": 1.1}, {"casters": ["Hair"], "strength": -.1}]:
            with self.subTest(hair=hair), self.assertRaises(ValueError):
                registry.validate(paint(hair))

    def test_shade_shift_takes_both_ends_of_its_range(self):
        for value in (-1, -.5, 0, 1):
            with self.subTest(value=value):
                registry.validate(self.step(materials={"Skin": {"shade_shift": value}}))
        for value in (-1.5, 1.5):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "shade_shift must be in"):
                registry.validate(self.step(materials={"Skin": {"shade_shift": value}}))

    def test_bake_size_takes_both_ends_of_its_range(self):
        for value in (64, 1024, 4096):
            with self.subTest(value=value):
                registry.validate(self.step(materials={"Skin": {"bake_size": value}}))
        for value in (63, 4097):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "bake_size must be in"):
                registry.validate(self.step(materials={"Skin": {"bake_size": value}}))

    def test_palette_box_stays_inside_one(self):
        for box in ([0, 0, 1, 1], [0, .3, 1, .5], [.25, .25, .5, .75]):
            with self.subTest(box=box):
                registry.validate(self.step(materials={"Skin": {"palette_box": box}}))
        for box in ([0, 0, 1.5, 1], [0, 0, 1, 1.5], [-.1, 0, 1, 1], [.5, 0, .2, 1], [0, 0, 0, 1]):
            with self.subTest(box=box), self.assertRaisesRegex(ValueError, "palette_box needs fractions"):
                registry.validate(self.step(materials={"Skin": {"palette_box": box}}))

    def test_morph_weights_stay_in_range(self):
        def bind(weights):
            return self.step(materials={"Skin": {"base": "#324567"}}, expressions={"blink": {"morphs": weights}})

        for weights in ({"Blink": 0}, {"Blink": 1}, {"Blink": .65, "Brow": 0}):
            with self.subTest(weights=weights):
                registry.validate(bind(weights))
        for weights in ({"Blink": 1.5}, {"Blink": -1}, {" ": 1}):
            with self.subTest(weights=weights), self.assertRaisesRegex(ValueError, "morph weights in"):
                registry.validate(bind(weights))

    def test_a_patch_that_changes_nothing_is_refused(self):
        for empty in ({}, {"materials": {}, "atlases": {}, "expressions": {}}):
            with self.subTest(empty=empty), self.assertRaisesRegex(ValueError, "Choose materials"):
                registry.validate(self.step(**empty))

    def test_an_expression_needs_tiles_or_morphs(self):
        for row in ({}, {"tiles": {}}, {"morphs": {}}):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "Expected tiles or morphs"):
                registry.validate(self.step(materials={"Skin": {"base": "#324567"}},
                                             expressions={"blink": row}))

    def test_a_malformed_atlas_is_refused(self):
        for tiles in ([dict(name="open", image="open")], [dict(name="open")],
                      [dict(name="open", image=0, width=1)]):
            with self.subTest(tiles=tiles), self.assertRaisesRegex(ValueError, "atlases"):
                registry.validate(self.step(atlases={"Eyes": tiles}))

    def test_a_malformed_expression_is_refused(self):
        for row in ({"tiles": "Eyes"}, {"morphs": {"Blink": "half"}}, {"tiles": {}, "extra": 1}):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "expressions"):
                registry.validate(self.step(materials={"Skin": {"base": "#324567"}},
                                             expressions={"blink": row}))

    def test_preview_view_options_are_accepted(self):
        registry.validate(self.step(preview=dict(target="Skin", threshold=True, size=256,
                                                  views=[dict(yaw=10, expression="blink", light=[30, 45])])))

    def test_preview_size_and_view_count_bounds(self):
        for views in ([dict(yaw=0)], [dict(yaw=i) for i in range(32)]):
            for size in (64, 512, 2048):
                with self.subTest(size=size, views=len(views)):
                    registry.validate(self.step(preview=dict(size=size, views=views)))
        for preview in (dict(size=63, views=[dict(yaw=0)]), dict(size=2049, views=[dict(yaw=0)]),
                        dict(views=[]), dict(views=[dict(yaw=i) for i in range(33)])):
            with self.subTest(preview=preview), self.assertRaises(ValueError):
                registry.validate(self.step(preview=preview))

    def test_preview_light_elevation_bounds(self):
        for elevation in (-90, 0, 90):
            with self.subTest(elevation=elevation):
                registry.validate(self.step(preview=dict(views=[dict(yaw=0, light=[0, elevation])])))
        for elevation in (-91, 91):
            with self.subTest(elevation=elevation), self.assertRaisesRegex(ValueError, "light elevation"):
                registry.validate(self.step(preview=dict(views=[dict(yaw=0, light=[0, elevation])])))
