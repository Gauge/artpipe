"""Offline contract tests and an end-to-end Blender bake on a textured torus."""
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from blender_session import BlenderSession
import contract
import glbcheck
from picture_choice import KLEIN  # noqa: E402
import main
import render_lock
import spatial
from testrun import cached_fixture

BUDGET = 320
SIZE = 128


def write_torus(path, hole=False):
    path.write_bytes(cached_fixture(__file__, hole, lambda: torus(hole)))


def torus(hole, rings=24, sides=12, tube=.25):
    # The Blender input has 576 triangles, UV seams and two PBR regions.
    u, v = np.meshgrid(np.linspace(0, 1, rings + 1), np.linspace(0, 1, sides + 1), indexing="ij")
    a, b = u * 2 * np.pi, v * 2 * np.pi
    radius = .8 + tube * np.cos(b)
    pos = np.stack((radius * np.cos(a), radius * np.sin(a), tube * np.sin(b)), axis=-1)
    uv = np.stack((u, v), axis=-1)
    cells = np.arange(u.size).reshape(u.shape)[:-1, :-1]
    stride = u.shape[1]
    tris = (cells.reshape(-1, 1) + [0, stride, stride+1, 0, stride+1, 1]).reshape(-1, 3)
    if hole:
        tris = tris[1:]
        tris[::3] = tris[::3, ::-1]
    blob = bytearray()
    views = []

    def append(data):
        blob.extend(bytes(-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        return len(views) - 1

    def texture(left, right):
        image = Image.new("RGB", (16, 16), left)
        image.paste(right, (8, 0, 16, 16))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return {"bufferView": append(buf.getvalue()), "mimeType": "image/png"}

    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"translation": [3, -2, 1], "children": [1]}, {"mesh": 0, "scale": [1, 1.5, 1]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                                    "indices": 2, "material": 0}]}],
        "accessors": [
            {"bufferView": append(pos.astype("<f4").tobytes()), "componentType": 5126,
             "count": u.size, "type": "VEC3", "min": [-.8-tube, -.8-tube, -tube], "max": [.8+tube, .8+tube, tube]},
            {"bufferView": append(uv.astype("<f4").tobytes()), "componentType": 5126,
             "count": u.size, "type": "VEC2"},
            {"bufferView": append(tris.astype("<u2").tobytes()), "componentType": 5123,
             "count": tris.size, "type": "SCALAR"},
        ],
        "materials": [{"pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}}}],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [texture((220, 56, 20), (30, 70, 240)), texture((0, 64, 255), (0, 192, 35))],
        "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    if hole:
        # A linear vertex tint on top of the texture must survive source repair.
        colors = np.tile(np.array([.25, 1, 1, 1], dtype="<f4"), (u.size, 1))
        doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = len(doc["accessors"])
        doc["accessors"].append({"bufferView": append(colors.tobytes()), "componentType": 5126,
                                 "count": u.size, "type": "VEC4"})
        doc["buffers"][0]["byteLength"] = len(blob)
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    blob.extend(bytes(-len(blob) % 4))
    return (struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(blob), len(header), b"JSON")
            + header + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


class MeshprepContractTests(unittest.TestCase):
    def test_corpus_topology_matches_declared_defects(self):
        import corpus
        import corpus_geometry

        cases = corpus.sample("meshprep", n=10, seed=17)
        self.assertEqual(len({c["id"] for c in cases}), 10)
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            path = Path(temp) / "sample.glb"
            for case in cases:
                with self.subTest(subject=case["id"], family=case["stratum"]):
                    # Cap tessellation, retaining each subject's shape and damage.
                    small = dict(case, rings=min(12, case.get("rings", 12)))
                    key = (case["id"], case["sha256"], small["rings"])
                    path.write_bytes(cached_fixture(corpus_geometry.__file__, key,
                                                    lambda: corpus_geometry.scene(small)))
                    geo = glbcheck.inspect_glb(path, check_quality=False)["geometry"]
                    topo = geo["topology"]
                    self.assertGreater(geo["triangles"], 0)
                    self.assertEqual(topo["checked_primitives"], geo["primitives"])
                    tags = set(case["tags"])
                    if tags & {"open", "hole"}:
                        self.assertGreater(topo["open_edges"], 0)
                    elif "solid" in tags:
                        self.assertEqual(topo["open_edges"], 0)
                    if "nonmanifold" in tags:
                        self.assertGreater(topo["nonmanifold_edges"], 0)
                    if "multiple" in tags:
                        self.assertGreater(geo["primitives"], 1)

    def test_source_topology_across_sizes_and_holes(self):
        # Exercise seam welding and open-edge detection without ten Blender bakes.
        shapes = [(4, 4, .08), (8, 4, .6), (12, 8, .15), (24, 8, .35), (24, 12, .25)]
        with tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp") as temp:
            path = Path(temp) / "mesh.glb"
            for rings, sides, tube in shapes:
                for hole in (False, True):
                    with self.subTest(rings=rings, sides=sides, tube=tube, hole=hole):
                        key = rings, sides, tube, hole
                        path.write_bytes(cached_fixture(__file__, key, lambda: torus(hole, rings, sides, tube)))
                        report = glbcheck.inspect_glb(path, check_quality=False)
                        self.assertEqual("MESH_WINDING" in report["codes"], hole)
                        self.assertTrue(report["ok"], report)
                        geo = report["geometry"]
                        self.assertEqual(geo["triangles"], rings * sides * 2 - int(hole))
                        topo = geo["topology"]
                        self.assertEqual(topo["open_edges"], 3 if hole else 0)
                        self.assertEqual(topo["degenerate_triangles"] + topo["nonmanifold_edges"], 0)

    def test_standalone_dependencies(self):
        job = main.validate({"goal": "meshprep", "input": "$source"}, slots={})
        self.assertEqual([step["kind"] for step in job["steps"]], ["meshprep"])
        needs = main.steer.dependencies(job["steps"], [])
        self.assertTrue(needs["blender"])
        self.assertEqual(needs["packages"], ["PIL", "numpy"])
        self.assertFalse(needs["nodes"])

    def test_plan(self):
        spec = contract.describe()["meshprep"]
        self.assertEqual(spec["required"], ["input"])
        supplied = {"low", "cage", "uv_set", "uv_tile", "pivot", "decal", "bake_maps"}
        self.assertEqual(set(spec["fields"]), {*supplied, "input", "max_triangles", "height", "texture_size", "samples",
                                              "glbpack", *contract.PROJECTION_LIMITS})
        for field in contract.PROJECTION_LIMITS:
            self.assertIsNone(spec["defaults"][field])
        self.assertEqual(set(spec["defaults"]), set(spec["fields"]) - {"input", "glbpack", *supplied})
        plan = main.plan({"goal": "gameprop", "prompt": "A ceramic bowl", **KLEIN, "meshprep": {"height": .2}})
        steps = plan["steps"]
        self.assertEqual([s["kind"] for s in steps], ["prop", "mesh", "meshprep", "glbcheck"])
        self.assertEqual(steps[2]["height"], .2)
        self.assertEqual(steps[3]["input"], "@" + steps[2]["id"])
        self.assertIn("blender", plan["needs"])

    def test_bad_settings_and_references(self):
        high = {"id": "high", "kind": "lathe", "profile": [[0, 0.2], [1, 0.2]]}
        prep = {"id": "low", "kind": "meshprep", "input": "@high"}
        for key in contract.PROJECTION_LIMITS:
            for value in (0, .01, .75, 1):
                with self.subTest(key=key, value=value):
                    result = main.validate({"steps": [high, {**prep, key: value}]})
                    self.assertEqual(result["steps"][1][key], value)
            for value in (True, -1, 1.01, float("nan"), ".01"):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    main.validate({"steps": [high, {**prep, key: value}]})
        for key, value in (("max_triangles", 0), ("texture_size", 0), ("texture_size", 256.0),
                           ("samples", True), ("height", -1)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                main.validate({"steps": [high, {**prep, key: value}]})
        with self.assertRaisesRegex(ValueError, "glb"):
            main.validate({"steps": [{"id": "high", "kind": "particles"}, prep]})
        with self.assertRaisesRegex(ValueError, "static"):
            main.validate({"steps": [high, prep,
                                     {"id": "action", "kind": "dirsprite", "input": "@low/prop.glb", "require_animation": True}]})


class MeshprepBlenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = ROOT / "data/artpipe/tmp"
        temp.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=temp)
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.session = BlenderSession(cls.root)
        cls.addClassCleanup(cls.session.close)

    def prepare(self, hole=False):
        source = self.root / ("hole.glb" if hole else "torus.glb")
        write_torus(source, hole)
        original = source.read_bytes()
        settings = {"input": source.name, "max_triangles": BUDGET,
                    "height": 1.25, "texture_size": SIZE, "samples": 1, "seed": 17}
        with (mock.patch.object(spatial, "run_blender", self.session.run),
              mock.patch.object(render_lock, "LOCK_PATH", self.root / "render.lock"),
              mock.patch.object(main, "ROOT", self.root),
              mock.patch.object(main, "OUT", self.root / "output/artpipe")):
            if hole:
                dest = self.root / "repair"
                dest.mkdir()
                output = spatial.meshprep(settings, dest, source)
            else:
                result = main.run({"steps": [{"kind": "meshprep", "id": "asset", **settings}]})
                self.assertTrue(result["ok"], result)
                output = self.root / result["results"]["asset"]
                self.assertEqual(output.parent.parent.parent, main.OUT)
        self.assertEqual(source.read_bytes(), original)
        report = glbcheck.inspect_glb(output, max_triangles=BUDGET)
        self.assertTrue(json.loads((output.parent / "glbcheck.json").read_text())["ok"])
        audit = json.loads((output.parent / "projection.json").read_text())
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["repaired"], hole)
        self.assertGreater(audit["wall_samples"], 0)
        self.assertLess(audit["max_ray_distance"], audit["wall_p10"] / 2)
        self.assertAlmostEqual(audit["cage_extrusion"] * 2, audit["max_ray_distance"])
        self.assertLessEqual(audit["embedded"]["negative_z_fraction"], .01)
        self.assertLessEqual(audit["embedded"]["zero_ao_fraction"], .05)
        self.assertLessEqual(audit["raw"]["fallback_fraction"], .01)
        self.assertEqual(bool(audit["raw"]["unfilled_texels"]), bool(audit["raw"]["fallback_triangles"]))
        with Image.open(output.parent / "rear.png") as rear:
            self.assertTrue(rear.getbbox())
        self.assertTrue(report["ok"])
        self.assertTrue(report["self_contained"]["ok"])
        geo = report["geometry"]
        self.assertLessEqual(geo["triangles"], BUDGET)
        self.assertTrue({"TEXCOORD_0", "NORMAL"} <= set(geo["attributes"]))
        self.assertEqual(geo["topology"]["checked_primitives"], 1)
        for key in ("open_edges", "nonmanifold_edges", "degenerate_triangles"):
            self.assertEqual(geo["topology"][key], 0)
        box = report["bounds"]
        self.assertAlmostEqual(box["min"][1], 0., delta=.001)
        self.assertAlmostEqual(box["size"][1], 1.25, delta=.0125)
        self.assertAlmostEqual(box["size"][0] / box["size"][1], 2 / 3, delta=.05)
        for axis in (0, 2):
            self.assertAlmostEqual(box["min"][axis], -box["max"][axis], delta=.001)
        return output

    def test_textured_high_to_low(self):
        output = self.prepare()
        doc, blob, _ = glbcheck._parse_glb_container(output)
        self.assertFalse(set(doc["nodes"][0]) & {"matrix", "translation", "rotation", "scale"})
        mat = doc["materials"][0]
        pbr = mat["pbrMetallicRoughness"]
        self.assertEqual(mat["occlusionTexture"]["index"], pbr["metallicRoughnessTexture"]["index"])

        def pixels(binding):
            image = doc["images"][doc["textures"][binding["index"]]["source"]]
            view = doc["bufferViews"][image["bufferView"]]
            start = view.get("byteOffset", 0)
            with Image.open(io.BytesIO(blob[start:start + view["byteLength"]])) as img:
                self.assertEqual(img.size, (SIZE, SIZE))
                rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
            self.assertGreater(rgb.var(axis=(0, 1)).max(), 0)
            return rgb

        normal = pixels(mat["normalTexture"])
        orm = pixels(mat["occlusionTexture"])
        base = pixels(pbr["baseColorTexture"])
        self.assertGreater(normal[:, :, 0].std(), 1)
        # Test actual covered pixels. Empty atlas margins must not account for the variation.
        for color, rm in (((220, 56, 20), (64, 255)), ((30, 70, 240), (192, 35))):
            mask = np.max(np.abs(base - color), axis=2) < 3
            self.assertGreater(mask.sum(), 500)
            np.testing.assert_allclose(np.median(orm[mask, 1:], axis=0), rm, atol=3)
            self.assertGreater(orm[mask, 0].std(), 1)

    def test_voxel_repair(self):
        output = self.prepare(hole=True)
        self.assertIn("meshprep: decimate,", (output.parent / "blender.log").read_text())
        doc, blob, _ = glbcheck._parse_glb_container(output)
        binding = doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]
        image = doc["images"][doc["textures"][binding["index"]]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(io.BytesIO(blob[start:start + view["byteLength"]])) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        tinted = np.max(np.abs(rgb - [117, 56, 20]), axis=2) < 4
        self.assertGreater(tinted.sum(), 500)


if __name__ == "__main__":
    unittest.main()
