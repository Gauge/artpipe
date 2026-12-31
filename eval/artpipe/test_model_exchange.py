"""Small production file round trips, sharing one CPU Blender launch."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from blender_session import BlenderSession
import corpus_geometry
import glbcheck
import main
import model_exchange
import registry
import spatial
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb
import vrm
import webformats


class ExchangeTests(unittest.TestCase):
    def test_options_and_typed_handoffs(self):
        plain = dict(kind="glbpack", id="pack", seed=3, input="$source")
        self.assertEqual(registry.needs(plain)["group"], "cpu")
        self.assertNotIn("exchange.json", registry.outputs(plain))
        for args in [dict(exchange=["vrm"]), dict(exchange=["abc", "abc"]), dict(exchange=["../a"]),
                     dict(stl_scale=2), dict(exchange=["stl"], stl_scale=0),
                     dict(exchange=["vrm"], vrm=dict(name="A", authors=[], licenseUrl=vrm.LICENSE)),
                     dict(exchange=["vrm"], vrm=dict(name="A", authors=["B"], licenseUrl="other"))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                registry.validate({**plain, **args})
        with self.assertRaises(ValueError):
            registry.validate(dict(kind="vat", meshes=["a", "b"], exchange=["stl"]))
        pack = dict(plain, exchange=["usd", "abc", "stl", "usdz", "fbx"])
        self.assertEqual(registry.needs(pack)["group"], "blender")
        for path in ("usd/model.usd", "model.abc", "model.stl", "model.usdz", "model.fbx"):
            check = dict(kind="glbcheck", id="qa", seed=3, input="$source", compare="@pack/" + path)
            main.validate({"steps": [pack, check]}, slots={})
        with self.assertRaises(ValueError):
            main.validate({"steps": [pack, dict(check, compare="@pack/scale.json")]}, slots={})

    def test_vrm_skin_metadata_and_missing_animation(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True, with_skin=True)
        nodes = doc["nodes"]
        nodes[1]["name"] = "Root"
        names = {"hips": 1}
        for role in vrm.PARENTS:
            if role in vrm.REQUIRED and role != "hips":
                parent = vrm.PARENTS[role]
                while parent not in names:
                    parent = vrm.PARENTS[parent]
                names[role] = len(nodes)
                nodes[names[parent]].setdefault("children", []).append(len(nodes))
                nodes.append(dict(name=role))
        doc["skins"] = [dict(joints=list(names.values()))]
        options = dict(name="Sample", authors=["Author"], licenseUrl=vrm.LICENSE, bones=dict(hips="Root"))
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            src, target = dest / "source.glb", dest / "model.vrm"
            src.write_bytes(_pack_glb(doc, blob))
            step = dict(kind="glbpack", exchange=["vrm"], vrm=options)
            result = model_exchange.exchange(step, dest, src)["formats"]["vrm"]
            self.assertEqual(result["reimport"]["vrm"]["bones"], names)
            self.assertTrue(result["missing_or_renamed"]["clips"])
            self.assertEqual(result["bounds_delta_m"]["size"], [0, 0, 0])
            self.assertTrue(glbcheck.inspect_glb(src, check_quality=False)["action_readiness"]["ready"])
            with self.assertRaisesRegex(ValueError, "distinct"):
                vrm.export(src, target, dict(options, bones=dict(hips="Root", head="spine")))
            reopened, data, _ = glbcheck._parse_glb_container(target)
            meta = reopened["extensions"]["VRMC_vrm"]["meta"]
            # Reopened files may include optional fields that our exporter does not generate.
            meta["references"] = ["Sample"]
            for usage in ("personalNonProfit", "personalProfit", "corporation"):
                with self.subTest(usage=usage):
                    meta["commercialUsage"] = usage
                    target.write_bytes(_pack_glb(reopened, data))
                    self.assertEqual(vrm.read(target)[2]["meta"], meta)
            for usage in (True, "permit-all", None):
                with self.subTest(usage=usage):
                    with self.assertRaisesRegex(ValueError, "commercialUsage"):
                        vrm.validate(dict(options, commercialUsage=usage))
                    meta["commercialUsage"] = usage
                    target.write_bytes(_pack_glb(reopened, data))
                    with self.assertRaisesRegex(ValueError, "commercialUsage"):
                        vrm.read(target)
            del meta["commercialUsage"]
            reopened["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"].pop("head")
            target.write_bytes(_pack_glb(reopened, data))
            with self.assertRaisesRegex(ValueError, "head"):
                glbcheck.glbcheck(dict(input=str(src), compare=str(target)), dest, Path, None)
            failure = json.loads((dest / "glbcheck.json").read_text())
            self.assertFalse(failure["ok"])
            self.assertIn("Comparison failed", failure["errors"][-1])
            self.assertTrue(failure["action_readiness"]["ready"])


    def test_vrm_keeps_expressions_and_mtoon_through_export_and_pack(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_skin=True)
        nodes = doc["nodes"]
        nodes[1]["name"] = "hips"
        names = {"hips": 1}
        for role in vrm.PARENTS:
            if role in vrm.REQUIRED and role != "hips":
                parent = vrm.PARENTS[role]
                while parent not in names:
                    parent = vrm.PARENTS[parent]
                names[role] = len(nodes)
                nodes[names[parent]].setdefault("children", []).append(len(nodes))
                nodes.append(dict(name=role))
        doc["skins"] = [dict(joints=list(names.values()))]
        for i, node in enumerate(nodes):
            node.setdefault("name", f"node{i}")
        mtoon = {"specVersion": "1.0", "shadeColorFactor": [0.5, 0.2, 0.1], "outlineWidthMode": "none"}
        doc["materials"] = [dict(name="Skin", extensions={"VRMC_materials_mtoon": mtoon})]
        doc["meshes"][0]["primitives"][0]["material"] = 0
        doc["extensionsUsed"] = ["VRMC_materials_mtoon"]
        # charlook records symbolic expression sets in the GLB extras.
        doc["extras"] = {"artpipeLook": {"atlases": {}, "expressions": {"happy": {}, "wink": {}}}}
        options = dict(name="Sample", authors=["Author"], licenseUrl=vrm.LICENSE)
        expected = {"preset": {"happy": {"isBinary": False}}, "custom": {"wink": {"isBinary": False}}}
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            src = dest / "look.glb"
            src.write_bytes(_pack_glb(doc, blob))
            first, again = dest / "model.vrm", dest / "again.vrm"
            vrm.export(src, first, options)
            # Re-exporting a VRM, as glbpack does with a charlook look.vrm, keeps its data.
            vrm.export(first, again, dict(options, name="Renamed"))
            for path in (first, again):
                model, _, meta = vrm.read(path)
                self.assertEqual(model["extensions"]["VRMC_vrm"]["expressions"], expected)
                self.assertEqual(model["materials"][0]["extensions"]["VRMC_materials_mtoon"], mtoon)
            self.assertEqual(meta["meta"]["name"], "Renamed")
            # gltfpack drops unknown extensions. Simulate a pack that reorders
            # nodes and strips VRMC_vrm and MToon, then restore by name.
            packed_doc, data, _ = glbcheck._parse_glb_container(again)
            stripped = json.loads(json.dumps(packed_doc))
            stripped.pop("extensions")
            stripped["extensionsUsed"] = []
            stripped["materials"][0].pop("extensions")
            order = list(range(len(stripped["nodes"])))[::-1]
            new_index = {old: new for new, old in enumerate(order)}
            stripped["nodes"] = [stripped["nodes"][i] for i in order]
            for node in stripped["nodes"]:
                if "children" in node:
                    node["children"] = [new_index[c] for c in node["children"]]
            for scene in stripped["scenes"]:
                scene["nodes"] = [new_index[n] for n in scene["nodes"]]
            for skin in stripped["skins"]:
                skin["joints"] = [new_index[j] for j in skin["joints"]]
            packed = dest / "packed.glb"
            packed.write_bytes(_pack_glb(stripped, data))
            self.assertEqual(webformats.restore_extensions(again, packed), ["VRMC_vrm", "VRMC_materials_mtoon"])
            model, _, meta = vrm.read(packed)
            self.assertEqual(model["extensions"]["VRMC_vrm"]["expressions"], expected)
            self.assertEqual(model["materials"][0]["extensions"]["VRMC_materials_mtoon"], mtoon)
            self.assertEqual({k: model["nodes"][v]["name"] for k, v in meta["bones"].items()},
                             {k: packed_doc["nodes"][v]["name"] for k, v in names.items()})
            # Quantized packs move each mesh onto an unnamed child node. Bindings
            # to a mesh node follow it there instead of the empty named parent.
            mesh_node = next(i for i, n in enumerate(packed_doc["nodes"]) if "mesh" in n)
            moved = json.loads(json.dumps(packed_doc))
            moved.pop("extensions")
            moved["extensionsUsed"] = []
            moved["materials"][0].pop("extensions")
            holder = dict(moved["nodes"][mesh_node])
            del holder["name"]
            moved["nodes"][mesh_node] = dict(name=packed_doc["nodes"][mesh_node]["name"], children=[len(moved["nodes"])])
            moved["nodes"].append(holder)
            for skin in moved.get("skins", []):
                self.assertNotIn(mesh_node, skin["joints"])
            source_vrm = json.loads(json.dumps(packed_doc))
            source_vrm["extensions"]["VRMC_vrm"]["expressions"]["preset"]["happy"]["morphTargetBinds"] = [
                dict(node=mesh_node, index=0, weight=1.0)]
            bound, quantized = dest / "bound.vrm", dest / "quantized.glb"
            bound.write_bytes(_pack_glb(source_vrm, data))
            quantized.write_bytes(_pack_glb(moved, data))
            webformats.restore_extensions(bound, quantized)
            model, _, _ = glbcheck._parse_glb_container(quantized)
            bind = model["extensions"]["VRMC_vrm"]["expressions"]["preset"]["happy"]["morphTargetBinds"][0]
            self.assertEqual(bind["node"], len(moved["nodes"]) - 1)
            self.assertIn("mesh", model["nodes"][bind["node"]])


class BlenderExchangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        session = BlenderSession(cls.root)
        cls.addClassCleanup(session.close)
        patch = mock.patch.object(spatial, "run_blender", session.run)
        patch.start()
        cls.addClassCleanup(patch.stop)

    def test_model_dimensions_and_defects(self):
        for name in ("thin", "hole", "crossing"):
            dest = self.root / name
            dest.mkdir()
            src = dest / "input.glb"
            src.write_bytes(corpus_geometry.scene(dict(tags=["box", name, "nonuniform"])))
            doc, blob, _ = glbcheck._parse_glb_container(src)
            if name == "crossing":
                doc["nodes"].append(dict(mesh=0, translation=[.4, .3, .2]))
                doc["scenes"][0]["nodes"].append(1)
            doc["materials"] = [dict(name="Paper", extensions={"KHR_materials_unlit": {}})]
            doc["extensionsUsed"] = ["KHR_materials_unlit"]
            doc["meshes"][0]["primitives"][0]["material"] = 0
            src.write_bytes(_pack_glb(doc, blob))
            formats = ["stl", "usd", "usdz", "fbx", "abc"] if name == "thin" else ["stl"]
            step = dict(kind="glbpack", exchange=formats, stl_scale=.25)
            result = model_exchange.exchange(step, dest, src)
            for fmt, row in result["formats"].items():
                self.assertTrue((dest / model_exchange.filename(fmt, False)).stat().st_size)
                self.assertEqual(row["missing_or_renamed"]["extensions"], ["KHR_materials_unlit"])
                np.testing.assert_allclose(row["bounds_delta_m"]["size"], 0, atol=1e-6)
            stl = result["formats"]["stl"]
            self.assertEqual(stl["missing_or_renamed"]["materials"], ["Paper"])
            physical = stl["reimport"]["physical"]
            self.assertEqual(physical["holes"], int(name == "hole"))
            self.assertEqual(physical["intersecting_shell_pairs"], int(name == "crossing"))
            if name == "thin":
                record = json.loads((dest / "scale.json").read_text())
                np.testing.assert_allclose(record["size_mm"], [2.4, 10.35, 900], rtol=1e-6)
                np.testing.assert_allclose(record["size_delta_mm"], 0, atol=1e-4)
                self.assertAlmostEqual(physical["minimum_wall_mm"], 2.4, places=4)
                check = dict(input=str(src), compare=str(dest / "model.stl"), stl_scale=.25)
                path = glbcheck.glbcheck(check, dest, Path, None)
                self.assertEqual(json.loads(path.read_text())["exchange"]["formats"]["stl"], stl)

    def test_cache_reopens_every_sample(self):
        from capabilities.vat import run

        dest = self.root / "sequence"
        dest.mkdir()
        sources = [dest / f"{i}.glb" for i in range(3)]
        for path, tags in zip(sources, ([], ["nonuniform"], ["thin"])):
            path.write_bytes(corpus_geometry.scene(dict(tags=["box", *tags])))
        job = registry.normalize(dict(kind="vat", meshes=sources, fps=12, exchange=list(model_exchange.CACHES)))
        run.run(job, dest, Path, None)
        result = json.loads((dest / "exchange.json").read_text())
        for fmt in model_exchange.CACHES:
            info = result["formats"][fmt]["reimport"]
            self.assertEqual(info["frames_checked"], 3)
            self.assertLess(info["max_error_m"], 1e-6)
