"""Part edits on tiny GLBs, without launching Blender or a GPU worker."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.meshparts import plan, run
import glbcheck
import registry
import rigging
import spatial
from test_glbcheck import _minimal_triangle_doc_and_bin, _pack_glb


class MeshParts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.band = dict(rings=[[0, 0, 0, .4, .2], [0, .3, .1, .3, .2]], sides=7)
        self.tile = dict(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                         faces=[[0, 1, 2, 3]], regions={"L": [1, 2], "R": [0, 3]})

    def make(self, name, **opts):
        d = self.dest / name
        d.mkdir()
        step = registry.normalize(dict(kind="meshparts", **opts))
        registry.validate(step)
        return run.run(step, d, Path, None)

    def test_independent_edits(self):
        src = self.dest / "tile.json"
        src.write_text(json.dumps({"Panel": self.tile}))
        base = self.make("start", geometry=str(src), parts={"Panel": {"color": "#112233"}, "Ring": self.band})
        doc, blob, _ = glbcheck._parse_glb_container(base)
        original, other = run.inventory(doc, blob)
        self.assertNotEqual(original["material"], other["material"])
        self.assertEqual(original["regions"], self.tile["regions"])
        for i, change in enumerate([{"color": "#00AAEE"}, self.band,
                                    {"scale": [2, 1, 1], "pivot": [.5, 0, 0], "radius": 1}]):
            with self.subTest(change=change):
                edited = self.make(str(i), input=str(base), parts={"Panel": change})
                out, raw, _ = glbcheck._parse_glb_container(edited)
                a, b = run.inventory(out, raw)
                self.assertEqual(raw[:len(blob)], blob)
                self.assertEqual(b, other)
                self.assertEqual(out["nodes"], doc["nodes"])
                if i == 0:
                    self.assertEqual(raw, blob)
                    self.assertNotEqual(a["sha256"]["material"], original["sha256"]["material"])
                else:
                    self.assertNotEqual(a["sha256"]["POSITION"], original["sha256"]["POSITION"])
                if i == 2:
                    p = out["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
                    points = glbcheck._read_accessor_array(p, out["accessors"], out["bufferViews"], [raw])
                    np.testing.assert_allclose(points[:, 0], [-.25, 1.25, 1, 0])

    def test_donor_on_skin(self):
        original = self.dest / "original.glb"
        model, blob = _minimal_triangle_doc_and_bin(with_skin=True)
        weights = model["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"]
        acc = model["accessors"][weights]
        acc.update(componentType=5121, normalized=True)
        view = model["bufferViews"][acc["bufferView"]]
        start = view["byteOffset"]
        blob[start:start + 12] = bytes([255, 0, 0, 0] * 3)
        view["byteLength"] = 12
        original.write_bytes(_pack_glb(model, blob))
        donor = self.make("patch", parts={"New": self.tile})
        name = "MeshNode_0"
        with patch.object(glbcheck, "inspect_kept", wraps=glbcheck.inspect_kept) as inspect:
            path = self.make("copy", input=str(original), donor=str(donor), parts={name: dict(from_node="New")})
            inspect.assert_called_once_with(path, [original, donor], require_skin=True, allow_open=True)
        doc, blob, _ = glbcheck._parse_glb_container(path)
        self.assertEqual(glbcheck.inspect_glb(path, require_skin=True)["skin"]["vertices"], 4)
        idx = doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"]
        self.assertIs(doc["accessors"][idx]["normalized"], True)
        np.testing.assert_array_equal(glbcheck._read_accessor_array(idx, doc["accessors"], doc["bufferViews"], [blob]),
                                      [[255, 0, 0, 0]] * 4)
        row, = run.inventory(doc, blob)
        self.assertEqual(row["regions"], self.tile["regions"])
        self.assertEqual(row["skin"], 0)
        self.assertEqual(doc["nodes"], glbcheck._parse_glb_container(original)[0]["nodes"])
        with self.assertRaisesRegex(ValueError, "No part"):
            self.make("unknown", input=str(original), donor=str(donor), parts={name: dict(from_node="Bad")})

    def test_shared_material(self):
        p = {"material": 0, "attributes": {}}
        q = dict(p)
        doc = dict(materials=[{"pbrMetallicRoughness": {"baseColorFactor": [1., 0., .2, .6]}}],
                   meshes=[dict(primitives=[p, q])])
        run.color_material(doc, "Patch", p, "#ffffff")
        self.assertEqual(q["material"], 0)
        self.assertEqual(p["material"], 1)
        self.assertEqual(doc["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"], [1, 1, 1, .6])
        self.assertEqual(doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"], [1, 0, .2, .6])

    def test_loft_ring_positions_seam_and_normals_are_exact(self):
        points, faces, uv = run.loft([[1, 0, 3, 2, 4], [1, 1, 3, 2, 4]], 4)
        np.testing.assert_allclose(points[:5], [[1, 0, -1], [-1, 0, 3], [1, 0, 7], [3, 0, 3], [1, 0, -1]])
        self.assertEqual(faces, [[0, 1, 6, 5], [1, 2, 7, 6], [2, 3, 8, 7], [3, 4, 9, 8]])
        self.assertEqual(uv, [[u, v] for v in (1, 0) for u in (0, .25, .5, .75, 1)])
        triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        face = np.array([[0, 1, 2]])
        np.testing.assert_array_equal(run.normals(triangle, face), [[0, 0, 1]] * 3)
        np.testing.assert_array_equal(run.normals(triangle + [0, 0, 1], face), [[0, 0, 1]] * 3)
        with self.assertRaisesRegex(ValueError, "^Check unused vertices and inconsistent winding$"):
            run.normals(np.vstack((triangle, [0, 0, 1])), face)

    def test_surface_and_material_keep_existing_bindings(self):
        primitive = {"attributes": {"POSITION": 0}}
        doc = {"meshes": [{"primitives": [primitive]}]}
        run.color_material(doc, "Panel", primitive, None)
        self.assertNotIn("material", primitive)
        self.assertNotIn("materials", doc)
        run.color_material(doc, "Panel", primitive, "#808080")
        row, = doc["materials"]
        self.assertEqual(primitive["material"], 0)
        self.assertEqual(row["pbrMetallicRoughness"]["metallicFactor"], 0)
        np.testing.assert_allclose(row["pbrMetallicRoughness"]["baseColorFactor"],
                                   [.21586050011389926] * 3 + [1], rtol=0, atol=1e-10)
        scene = {"scenes": [{"nodes": []}], "nodes": [], "meshes": []}
        with self.assertRaisesRegex(ValueError, "^No part Panel[.]"):
            run.surface({**scene, "skins": [{}]}, "Panel", self.tile)
        prim = run.surface(scene, "Panel", self.tile)
        self.assertEqual(scene["scenes"], [{"nodes": [0]}])
        for nodes, prims, diagnostic in (
            ([{"name": "Panel"}], [prim], "^Expected one mesh node named Panel$"),
            ([{"name": "Panel", "mesh": 0}] * 2, [prim], "^Expected one mesh node named Panel$"),
            ([{"name": "Panel", "mesh": 0}], [prim, prim], "^Panel needs a unique mesh with one primitive$"),
            ([{"name": "Panel", "mesh": 0}], [{**prim, "mode": 3}], "^Use plain triangles for Panel$"),
            ([{"name": "Panel", "mesh": 0}], [{**prim, "extensions": {"KHR_materials_unlit": {}}}],
             "^Use plain triangles for Panel$"),
        ):
            with self.subTest(nodes=nodes, prims=prims), self.assertRaisesRegex(ValueError, diagnostic):
                run.surface({"nodes": nodes, "meshes": [{"primitives": prims}]}, "Panel", {})

    def test_authored_glb_reports_streams_and_scale_influence(self):
        uv = [[0, 0], [1, 0], [1, 1], [0, 1]]
        shape = {**self.tile, "uv": uv}
        path = self.make("authored", parts={"Panel": shape})
        doc, buf, _ = glbcheck._parse_glb_container(path)
        prim = doc["meshes"][0]["primitives"][0]
        accessor = doc["accessors"][prim["indices"]]
        self.assertEqual((accessor["componentType"], accessor["count"], doc["bufferViews"][accessor["bufferView"]]["target"]),
                         (5125, 6, 34963))
        self.assertNotIn("min", accessor)
        self.assertNotIn("max", accessor)
        position = doc["accessors"][prim["attributes"]["POSITION"]]
        self.assertEqual((position["min"], position["max"]), ([0, 0, 0], [1, 1, 0]))
        self.assertEqual(doc["bufferViews"][position["bufferView"]]["target"], 34962)
        self.assertNotIn("normalized", position)
        payload = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(payload["edited"], ["Panel"])
        self.assertEqual(set(payload["parts"][0]["sha256"]),
                         {"POSITION", "NORMAL", "TEXCOORD_0", "_REGION_L", "_REGION_R", "indices", "material"})
        pulled = run.from_node(doc, buf, {"from_node": "Panel"})
        np.testing.assert_array_equal(pulled["vertices"], shape["vertices"])
        np.testing.assert_array_equal(pulled["faces"], [[0, 1, 2], [0, 2, 3]])
        np.testing.assert_array_equal(pulled["uv"], uv)

        output = self.make("scaled", input=str(path), parts={"Panel": {"scale": [2, 1, 1], "radius": 2}})
        doc, buf, _ = glbcheck._parse_glb_container(output)
        index = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        points = glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [buf])
        np.testing.assert_allclose(points[:, 0], [0, 1.5, 1.2071067812, 0], atol=2e-7)

    def test_rejects_edits_that_cannot_preserve_mesh_streams(self):
        source = self.make("layout", parts={"Panel": self.tile})
        doc, raw, _ = glbcheck._parse_glb_container(source)
        prim = doc["meshes"][0]["primitives"][0]
        index = prim["attributes"]["POSITION"]
        buf = spatial.GLBuffer()
        buf.views = doc["bufferViews"]
        buf.data = bytearray(raw)
        doc["accessors"][index]["sparse"] = {}
        with self.assertRaisesRegex(ValueError, "^Expand sparse data before editing geometry$"):
            run.change(doc, buf, "Panel", {"scale": [2, 1, 1]})
        del doc["accessors"][index]["sparse"]
        normal = prim["attributes"]["NORMAL"]
        doc["accessors"][normal]["sparse"] = {}
        run.change(doc, buf, "Panel", {"scale": [2, 1, 1]})
        del doc["accessors"][normal]["sparse"]
        prim["targets"] = [{"POSITION": index}]
        with self.assertRaisesRegex(ValueError, "^Edit geometry before adding morph targets$"):
            run.change(doc, buf, "Panel", {"scale": [2, 1, 1]})
        del prim["targets"]
        with patch.object(glbcheck, "_read_accessor_array", return_value=np.zeros((3, 3), dtype="uint16")):
            with self.assertRaisesRegex(ValueError, "^Expand quantized donor positions first$"):
                run.from_node(doc, raw, {"from_node": "Panel"})
        with patch.object(glbcheck, "_read_accessor_array", return_value=None):
            with self.assertRaisesRegex(ValueError, "^Use dense GLB streams$"):
                run.inventory(doc, raw)
        doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
        with self.assertRaisesRegex(ValueError, "^Replacement needs uv for the existing texture$"):
            run.change(doc, buf, "Panel", self.tile)

    def test_run_validates_supplied_geometry_before_editing(self):
        dest = self.dest / "reject"
        dest.mkdir()
        with self.assertRaisesRegex(ValueError, "^Supply a nonempty parts mapping$"):
            run.run({"parts": {}}, dest, Path, None)
        path = self.make("source", parts={"Panel": self.tile})
        doc, blob, _ = glbcheck._parse_glb_container(path)
        doc["extensionsRequired"] = ["KHR_materials_unlit"]
        required = self.dest / "required.glb"
        required.write_bytes(_pack_glb(doc, blob))
        for spec, diagnostic in (
            ({"input": str(required), "parts": {"Panel": {"color": "#abcdef"}}},
             "^Use a self-contained GLB without required extensions$"),
            ({"donor": str(required), "parts": {"Panel": {"from_node": "Panel"}}},
             "^Use a self-contained donor without required extensions$"),
        ):
            with self.subTest(spec=spec):
                with patch.object(glbcheck, "inspect_glb", wraps=glbcheck.inspect_glb) as inspect:
                    with self.assertRaisesRegex(ValueError, diagnostic):
                        run.run(spec, dest, Path, None)
                    inspect.assert_called_once_with(required, check_quality=False)
        self.assertFalse((dest / "parts.glb").exists())

    def test_bad_spec(self):
        for spec in [dict(self.band, sides=2), dict(self.band, scale=[-1, 1, 1]),
                     dict(self.tile, faces=[[0, 1, 9]]), dict(self.tile, uv=[]),
                     dict(self.tile, regions={"L": [-1]}), dict(self.band, pivot=[0, 0, 0]),
                     dict(self.band, extra=8), dict(from_node="part"), dict(color="bad")]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                plan.check_parts({"Surface": spec}, True)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.make("bad", parts={"Panel": dict(self.tile, regions={"LEFT": [4]})})

    def test_plan_geometry_and_part_edit_modes(self):
        ring = self.band
        tile = self.tile
        donor = {"from_node": "DonorMesh"}
        one = lambda spec: {"parts": {"Panel": spec}}
        plan.validate({"parts": {"x" * 63: {**ring, "sides": 3}}})
        plan.validate(one({**ring, "sides": 1024}))
        plan.validate(one(tile))
        plan.validate({**one(donor), "donor": "$donor"})
        plan.validate({**one({"color": "#112233", "scale": [1, 2, 1], "radius": 1}), "input": "$mesh"})
        geometry = "Use at least two positive-radius rings and 3..1024 sides alone"
        pair = "Use vertices and faces together, sides with rings only"
        scaling = "Use positive scale and radius, pivot and radius require scale"
        regions = "Use uppercase region names with distinct nonnegative vertex indices"
        for options, diagnostic in (
            ({"parts": []}, "parts must be an object, found a list []"),
            ({"parts": {}}, "Supply a nonempty parts mapping"),
            (one(donor), "Supply donor together with from_node on the receiving part"),
            ({"parts": {"": ring}}, "Each part needs a name up to 63 bytes and a nonempty description"),
            ({"parts": {"é" * 32: ring}}, "Each part needs a name up to 63 bytes and a nonempty description"),
            (one({}), "Each part needs a name up to 63 bytes and a nonempty description"),
            ({**one({**donor, "vertices": tile["vertices"]}), "donor": "$donor"}, "from_node supplies the complete surface"),
            ({**one({**donor, "faces": tile["faces"]}), "donor": "$donor"}, "from_node supplies the complete surface"),
            ({**one({**donor, "rings": ring["rings"]}), "donor": "$donor"}, "from_node supplies the complete surface"),
            ({**one({**donor, "uv": [[0, 0]]}), "donor": "$donor"}, "from_node supplies the complete surface"),
            (one({**ring, "vertices": tile["vertices"]}), geometry),
            (one({**ring, "rings": ring["rings"][:1]}), geometry),
            (one({**ring, "rings": [[0, 0, 0, 0, 1], ring["rings"][1]]}), geometry),
            (one({**ring, "sides": 1025}), geometry),
            (one({"vertices": tile["vertices"]}), pair),
            (one({"uv": [[0, 0]]}), pair),
            (one({"sides": 8}), pair),
            (one({**tile, "faces": [[0, 1, 4]]}), "Check faces and uv against the vertex count"),
            (one({"color": "#abcdef"}), "Panel needs geometry or an existing mesh"),
            (one({**tile, "color": "white"}), "color must be #RRGGBB"),
            (one({**tile, "scale": [1, 0, 1]}), scaling),
            (one({**tile, "scale": [1, 1, 1], "radius": 0}), scaling),
            (one({**tile, "radius": 1}), scaling),
            (one({**tile, "regions": {"head": [0]}}), regions),
            (one({**tile, "regions": {"HEAD": []}}), regions),
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as error:
                    plan.validate(options)
                self.assertEqual(str(error.exception), diagnostic)

    def test_binding_options(self):
        rigging.validate(dict(kind="rig", skeleton="humanoid", rigid_parts={"Button": "chest"}))
        for fixed in ({"": "Bone"}, {"Button": []}, ["Bone"]):
            with self.assertRaisesRegex(ValueError, "rigid_parts"):
                rigging.validate(dict(kind="rig", rigid_parts=fixed))
        for kind in ("glbpack", "charfit"):
            registry.validate(registry.normalize(dict(kind=kind, allow_open=True)))
            with self.assertRaises(ValueError):
                registry.validate(registry.normalize(dict(kind=kind, allow_open=1)))
        with self.assertRaises(ValueError):
            registry.validate(registry.normalize(dict(kind="charfit", clearance=-.1)))
