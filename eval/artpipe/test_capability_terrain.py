"""Fast invariant tests for the terrain capability plugin."""

import json
import math
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
from capabilities.terrain import plan
import glbcheck
import main
import registry


class TerrainTests(unittest.TestCase):
    def test_named_layers_and_coverage(self):
        mod = registry.run_module("terrain")
        layers = [{"id": "plain"}, {"id": "ridge", "height": [.5, 1, .2]},
                  {"id": "stream", "flow": [.45, 1, .1], "slope": [0, 35, 5]}]
        step = registry.normalize(dict(kind="terrain", id="land", seed=53, size=32,
                                      hydraulic_iterations=0, thermal_iterations=0, layers=layers))
        registry.validate(step)
        for invalid in ([], layers[1:], layers[:1] * 2,
                        [layers[0], {"id": "x", "slope": [20, 91, 0]}],
                        [layers[0], {"id": "../x", "flow": [0, 1, 0]}]):
            with self.assertRaises(ValueError):
                registry.validate(dict(step, layers=invalid))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            path = mod.run(step, dest, Path, None)
            masks = [np.asarray(Image.open(dest / "masks" / (row["id"] + ".png")), dtype=int)
                     for row in layers]
            self.assertTrue(all(np.any(mask > 0) for mask in masks))
            np.testing.assert_array_equal(sum(masks), 255)
            self.assertTrue(mod.measure(step, path)["layers_valid"])
            self.assertAlmostEqual(sum(row["fraction"] for row in json.loads(path.with_name("terrain.json").read_text())["layers"]), 1)
            with Image.open(dest / "heightmap.png") as image:
                self.assertTrue(np.all(masks[1][np.asarray(image) < .3 * 65535] == 0))
            Image.new("L", (32, 32)).save(dest / "masks/ridge.png")
            with self.assertRaisesRegex(acceptance.Rejected, "layers_valid"):
                acceptance.Gates(step, {}).measure(registry.PLUGINS["terrain"], mod, path)

    def test_contract_and_validation(self):
        self.assertIn("terrain", registry.PLUGINS)
        job = main.plan({"goal": "terrain", "size": 64, "ridge": 0.5})
        self.assertEqual(job["needs"], ["cpu"])
        with self.assertRaisesRegex(ValueError, "water_level"):
            main.plan({"goal": "terrain", "water_level": 0.8, "snow_level": 0.7})
        with self.assertRaisesRegex(ValueError, "mesh_step"):
            main.plan({"goal": "terrain", "size": 16, "mesh_step": 16})
        with self.assertRaisesRegex(ValueError, "tileable"):
            main.plan({"goal": "terrain", "tileable": True, "falloff": 0.5})

    def test_plan_chunks_toon_controls_and_layer_mask_bounds(self):
        step = registry.normalize({"kind": "terrain", "size": 33, "tileable": False})
        layers = [{"id": "base"}, {"id": "pools", "height": [0, 0, 0], "flow": [0, 1, 1]},
                  {"id": "peaks", "height": [1, 1, 1], "slope": [90, 90, 90]}]
        plan.validate({**step, "layers": layers, "chunk": [1, 0, 2, 1], "mtoon": {"toony": 1}})
        self.assertEqual(plan.outputs({"layers": layers}), {
            f"masks/{row['id']}.png": {"type": "image", "deliver": True} for row in layers
        })
        self.assertEqual(plan.NESTED["layers"], [{"id": "str", "height?": "num[3]", "slope?": "num[3]", "flow?": "num[3]"}])
        self.assertIn("Later layers intersect [low,high,feather]", plan.CONDITIONS["layers"])
        for options, diagnostic in (
            ({"mtoon": {}}, r"^mtoon accepts "),
            ({"mtoon": {"toony": 1.5}}, r"^mtoon: toony must be in \[0,1\]$"),
            ({"chunk": [2, 0, 2, 1]}, r"^chunk needs \[x,z,columns,rows\]"),
            ({"chunk": [0, 1, 2, 1]}, r"^chunk needs \[x,z,columns,rows\]"),
            ({"water_level": .5, "snow_level": .5}, "^water_level must be less than snow_level$"),
            ({"layers": [{"id": "base", "height": [0, 1, 0]}]}, "^Start layers with a base containing only id$"),
            ({"layers": [layers[0], {**layers[1], "id": "base"}]}, "^Use distinct lowercase layer ids starting with a letter$"),
            ({"layers": [layers[0], {"id": "bare"}]}, "^Each layer after the base needs a height, slope or flow range$"),
            ({"layers": [layers[0], {"id": "bad", "flow": [0, 1.1, 0]}]}, r"^Use flow \[low, high, feather\] within 0..1$"),
            ({"layers": [layers[0], {"id": "bad", "height": [0, 1, 1.1]}]}, r"^Use height \[low, high, feather\] within 0..1$"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, diagnostic):
                plan.validate({**step, **options})

    def test_low_ground_gets_no_snow_cap_unless_asked(self):
        mod = registry.run_module("terrain")
        for options, snow in (({"height_scale": 3}, False), ({"height_scale": 12, "world_size": 400}, False),
                              ({"height_scale": 40}, True), ({"height_scale": 3, "snow_level": .7}, True)):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as tmp:
                step = registry.normalize({"kind": "terrain", "seed": 5, "size": 48, "hydraulic_iterations": 200, **options})
                mod.run(step, Path(tmp), None, None)
                peak = np.asarray(Image.open(Path(tmp) / "biome.png").convert("RGB"))[..., 2].max()
                self.assertEqual(bool(peak > 60), snow)

    def test_procedural_outputs_and_invariants(self):
        mod = registry.run_module("terrain")
        spec = registry.PLUGINS["terrain"]
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            dest = Path(tmp)
            step = registry.normalize({
                "id": "t1",
                "kind": "terrain",
                "seed": 17,
                "size": 48,
                "world_size": 40.0,
                "height_scale": 12.0,
                "ridge": 0.4,
                "hydraulic_iterations": 400,
                "thermal_iterations": 6,
                "mesh_step": 2,
                "skirt_depth": 2.0,
                "min_relief": 0.1,
            })
            primary = mod.run(step, dest, lambda p: Path(p), None)
            self.assertEqual(primary, dest / "terrain.glb")
            for leaf in spec["outputs"]:
                self.assertTrue((dest / leaf).is_file(), f"missing {leaf}")

            # Verify acceptance gates + measurements + glTF inspection
            gates = acceptance.Gates(step, {})
            gates.inspect(primary, solid=False)
            gates.measure(spec, mod, primary)
            glb_report = glbcheck.inspect_glb(dest / "terrain.glb", allow_open=True)
            self.assertGreater(glb_report["geometry"]["triangles"], 100)
            self.assertIn("NORMAL", glb_report["geometry"]["attributes"])
            self.assertIn("TEXCOORD_0", glb_report["geometry"]["attributes"])
            self.assertAlmostEqual(glb_report["bounds"]["min"][1], -2.0, places=2)

            # Verify determinism on a second run with the same seed
            dest2 = dest / "repeat"
            mod.run(step, dest2, lambda p: Path(p), None)
            self.assertEqual((dest / "heightmap.png").read_bytes(), (dest2 / "heightmap.png").read_bytes())

            # Verify failing threshold raises acceptance.Rejected
            strict = {**step, "min_relief": 0.9999}
            gates_fail = acceptance.Gates(strict, {})
            with self.assertRaisesRegex(acceptance.Rejected, "relief"):
                gates_fail.measure(spec, mod, primary)

    def test_input_heightfield_and_tileable(self):
        mod = registry.run_module("terrain")
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            base = Path(tmp)
            # Create a smooth periodic sine heightfield input
            y, x = np.meshgrid(np.linspace(0, 2 * np.pi, 32, endpoint=False),
                               np.linspace(0, 2 * np.pi, 32, endpoint=False))
            h = 0.5 + 0.35 * np.sin(x) * np.cos(y)
            src = base / "in_h.png"
            Image.fromarray(np.floor(h * 65535).astype(np.uint16)).save(src)

            step = registry.normalize({
                "id": "t2",
                "kind": "terrain",
                "seed": 7,
                "input": str(src),
                "size": 32,
                "tileable": True,
                "hydraulic_iterations": 200,
                "thermal_iterations": 4,
                "normal_convention": "directx",
            })
            primary = mod.run(step, base / "out", lambda p: Path(p), None)
            report = json.loads(primary.with_name("terrain.json").read_text(encoding="utf-8"))
            self.assertEqual(report["source"]["mode"], "input")
            self.assertEqual(report["conventions"]["normal"]["convention"], "directx")
            self.assertTrue(report["tileable"])

    def test_shared_edges(self):
        mod = registry.run_module("terrain")
        for chunk in ([1, 0, 1, 1], [0, 0, 3, 1], [0, -1, 2, 1], [False, 0, 1, 1]):
            with self.assertRaisesRegex(ValueError, "chunk"):
                registry.validate(dict(kind="terrain", size=33, chunk=chunk))
        with tempfile.TemporaryDirectory() as tmp:
            for periodic in (True, False):
                root = Path(tmp) / str(periodic)
                root.mkdir()
                Image.new("RGB", (64, 64), "red").save(root/"coat.png")
                step = registry.normalize(dict(kind="terrain", size=32 if periodic else 33, seed=4,
                                               mesh_step=3, tileable=periodic, world_size=64,
                                               layers=[{"id": "plain"}, {"id": "crest", "height": [.5, 1, .2]}],
                                               hydraulic_iterations=12, thermal_iterations=1))

                def build(x, z, **options):
                    dest = root / ("painted" if "albedo" in options else f"{x}_{z}")
                    job = dict(step, chunk=[x, z, 2, 4], **options)
                    registry.validate(job)
                    report = json.loads(mod.run(job, dest, Path, None).with_name("terrain.json").read_text())
                    doc, buf, _ = glbcheck._parse_glb_container(dest/"terrain.glb")
                    pos, norm, uv = (glbcheck._read_accessor_array(i, doc["accessors"], doc["bufferViews"],
                                                                  [buf]) for i in range(3))
                    pos = pos + report["pivot"]
                    return np.column_stack((pos, norm, uv)).reshape(4, 7, 8)

                a, b, c = build(0, 0), build(1, 0), build(0, 1)
                # Mesh extents vary per chunk, but the blend masks share the full field.
                for mask in ("plain.png", "crest.png"):
                    data = [(root / sub / "masks" / mask).read_bytes() for sub in ("0_0", "1_0", "0_1")]
                    self.assertEqual(len(set(data)), 1)
                np.testing.assert_array_equal(a[:, -1], b[:, 0])
                np.testing.assert_array_equal(a[-1], c[0])
                if periodic:
                    np.testing.assert_array_equal(b[:, -1, 1:6], a[:, 0, 1:6])
                    np.testing.assert_array_equal(b[:, -1, 6] - a[:, 0, 6], 1)
                edit = build(0, 0, albedo=str(root/"coat.png"))
                np.testing.assert_array_equal(a, edit)
                if not periodic:
                    # Layered detail maps and MToon change the material, never the mesh.
                    Image.new("RGB", (64, 64), (128, 128, 255)).save(root/"n.png")
                    Image.new("RGB", (64, 64), (255, 200, 0)).save(root/"orm.png")
                    lit = dict(albedo=str(root/"coat.png"), normal=str(root/"n.png"), orm=str(root/"orm.png"),
                               mtoon={"shade": "#405060", "toony": .8})
                    shutil.rmtree(root/"painted")
                    np.testing.assert_array_equal(a, build(0, 0, **lit))
                    doc = glbcheck._parse_glb_container(root/"painted/terrain.glb")[0]
                    mat = doc["materials"][0]
                    self.assertEqual(mat["occlusionTexture"], mat["pbrMetallicRoughness"]["metallicRoughnessTexture"])
                    toon = mat["extensions"]["VRMC_materials_mtoon"]
                    self.assertEqual(toon["shadeMultiplyTexture"], {"index": 0})
                    self.assertEqual(doc["extensionsUsed"], ["VRMC_materials_mtoon"])
                    self.assertEqual(json.loads((root/"painted/terrain.json").read_text())["mesh_maps"]["orm"], "input")
                    with self.assertRaisesRegex(ValueError, "mtoon"):
                        registry.validate(dict(step, mtoon={"glow": 1}))
                self.assertEqual(json.loads((root/"painted/terrain.json").read_text())["texels_per_meter"], 1)
                skirt = dict(step, chunk=[1, 1, 2, 4], skirt_depth=.5)
                mod.run(skirt, root/"skirt", Path, None)
                glbcheck.inspect_glb(root/"skirt/terrain.glb", allow_open=True)


class TerrainNumericContractTests(unittest.TestCase):
    def setUp(self):
        self.mod = registry.run_module("terrain")
        self.terrain = np.array([
            [.08, .20, .39, .71, .82, .94],
            [.13, .19, .32, .67, .82, .83],
            [.11, .15, .35, .64, .79, .88],
            [.11, .11, .36, .66, .76, .85],
            [.09, .11, .38, .71, .79, .87],
            [.14, .16, .39, .75, .80, .91],
        ])

    def test_seeded_noise_and_ridge_octaves_keep_sampling_and_falloff(self):
        step = dict(size=5, octaves=3, frequency=2.4, persistence=.37, lacunarity=1.8,
                    ridge=.65, falloff=.4)
        expected = {
            False: ([.6939330807, .3091547511, .8368666073, .2223749837, .3638533731],
                    [.2030744435, .7885482052, .8591835290, 0., .4530437957, .6, .2983590638]),
            True: ([.6939330807, .6414582209, .4112886525, .3775831355, .3944358940],
                   [.2875930430, .8310659405, .1984800856, .1176779765, .0724610589, 0., .5399915584]),
        }
        for tileable in (False, True):
            with self.subTest(tileable=tileable):
                noise = self.mod._value_noise_2d(4, 2.4, np.random.default_rng(23), tileable)
                height = self.mod._synthesize_height(dict(step, tileable=tileable), np.random.default_rng(23))
                np.testing.assert_allclose(noise.ravel()[[0, 2, 4, 6, 15]], expected[tileable][0], atol=1e-9, rtol=0)
                np.testing.assert_allclose(height.ravel()[[0, 6, 11, 12, 14, 15, 24]], expected[tileable][1],
                                           atol=1e-9, rtol=0)
        tiny = np.array([[0., 1e-8], [1e-8, 0.]])
        with patch.object(self.mod, "_value_noise_2d", return_value=tiny):
            actual = self.mod._synthesize_height(dict(step, size=2, octaves=1, ridge=0, falloff=0, tileable=False),
                                                 np.random.default_rng(1))
        np.testing.assert_array_equal(actual, tiny)

    def test_hydraulic_erosion_tracks_signed_deposition_and_periodic_edges(self):
        expected = [
            ([.08, .13, .1925921815, .4649377062, .1649978851, .2046173012,
              0., .5985454522, .09, .87, .91], -.64, .0149978851),
            ([.4976819562, .4977004269, .4968987502, .4916928936, .4982455108, .4903505928,
              .4904556584, .4949804259, .4895097252, .5064470279, .4982410160], -.4479869940, .4176819562),
        ]
        for tileable, (points, minimum, maximum) in enumerate(expected):
            with self.subTest(tileable=bool(tileable)):
                eroded, sediment = self.mod._hydraulic_erosion(
                    self.terrain, 26, .8, np.random.default_rng(17), bool(tileable))
                np.testing.assert_allclose(eroded.ravel()[[0, 6, 7, 9, 13, 14, 15, 16, 24, 29, 35]],
                                           points, atol=1e-9, rtol=0)
                np.testing.assert_array_equal(sediment, eroded - self.terrain)
                np.testing.assert_allclose([sediment.min(), sediment.max()], [minimum, maximum], atol=1e-9, rtol=0)

        flat = np.full((6, 6), .45)
        eroded, sediment = self.mod._hydraulic_erosion(flat, 3, .8, np.random.default_rng(10), True)
        np.testing.assert_allclose(eroded, flat, atol=2e-16, rtol=0)
        np.testing.assert_allclose(sediment, 0, atol=2e-16, rtol=0)

    def test_hydraulic_particles_include_the_lower_boundary_and_full_circle(self):
        height = np.tile(np.arange(6)[:, None] / 8, (1, 6))
        rng = Mock()
        rng.uniform.side_effect = [np.array([2.0]), np.array([2.0])]
        eroded, _ = self.mod._hydraulic_erosion(height, 1, .5, rng, False)
        self.assertEqual(eroded[2, 2], .20625)
        self.assertEqual(eroded[1, 2], .125)

        rng.uniform.side_effect = lambda start, stop, size: np.full(size, start)
        self.mod._hydraulic_erosion(np.zeros((6, 6)), 1, .5, rng, True)
        circle = [args for args, _ in rng.uniform.call_args_list if args[1] == 2 * np.pi]
        self.assertTrue(circle)
        self.assertTrue(all(args == (0., 2 * np.pi) for args in circle))

    def test_thermal_and_d8_flow_follow_world_slope_and_neighbor_order(self):
        expected = [
            [.0874871621, .3792127880, .6001156060, .7750069092, .8008610535],
            [.2995032124, .3798059220, .5999557486, .7692479818, .7974179255],
        ]
        for tileable, points in enumerate(expected):
            with self.subTest(tileable=bool(tileable)):
                eroded = self.mod._thermal_erosion(self.terrain, 2, 11, 8, 4, bool(tileable))
                np.testing.assert_allclose(eroded.ravel()[[0, 8, 15, 16, 34]], points, atol=1e-9, rtol=0)

        height = np.zeros((3, 3))
        height[1, 1] = .8
        low_relief = self.mod._thermal_erosion(height, 1, 10, 1, .25, False)
        talus = math.tan(math.radians(10)) * .5 / .25
        diagonal = .06 * (.8 - talus * math.sqrt(2))
        straight = .06 * (.8 - talus)
        peak = .8 - 4 * (diagonal + straight)
        np.testing.assert_allclose(low_relief, [[diagonal, straight, diagonal],
                                                [straight, peak, straight],
                                                [diagonal, straight, diagonal]])

        drain_south = np.tile(np.arange(3, 0, -1)[:, None] / 3, (1, 3))
        acc, _ = self.mod._d8_flow_accumulation(drain_south, False)
        np.testing.assert_array_equal(acc, [[1, 1, 1], [2, 2, 2], [3, 3, 3]])

        tied = np.array([[0., 0., 0.], [0., 1., 0.], [.3, .5, .2]])
        acc, flow = self.mod._d8_flow_accumulation(tied, False)
        np.testing.assert_array_equal(acc, [[1, 2, 1], [3, 1, 2], [1, 1, 1]])
        np.testing.assert_allclose(flow, np.log(acc) / np.log(3))
        acc, flow = self.mod._d8_flow_accumulation(self.terrain, True)
        np.testing.assert_array_equal(acc[[0, 3, 4]], [[17, 4, 3, 2, 1, 1], [2, 9, 4, 3, 1, 1], [17, 4, 3, 2, 1, 1]])
        np.testing.assert_allclose(flow, np.log(acc) / np.log(17))

    def test_biome_normalization_and_relief_palette_keep_exact_signed_inputs(self):
        height = np.array([[.0, .26, .3, .33, .69, .73, .76, .8, .84, 1.]])
        slope = np.array([[4, 20, 25, 31, 36, 42, 48, 55, 60, 70]])
        drainage = np.array([[0, .2, .4, .6, .65, .7, .8, .85, .9, 1]])
        sediment = 1e-6 * np.array([[.1, -.1, 0, .2, .1, .5, .2, -.3, .6, .8]])
        biome, flow, water = self.mod._biome_masks(height, slope, drainage, sediment, .3, .8, 42)
        np.testing.assert_allclose(biome.sum(axis=-1), 1.0)
        np.testing.assert_allclose(biome[0, [4, 5, 7]], [
            [.95703125, .04296875, 0.], [.4927001953, .5, .0072998047], [0., .8695652174, .1304347826],
        ], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(flow[:, :, 0], drainage)
        np.testing.assert_allclose(flow[:, :, 2], np.abs(sediment) / 1e-6)
        np.testing.assert_allclose(water, [[1., 1., .6064139942, .0553935860, 0., 0., 0., 0., 0., 0.]],
                                   atol=1e-9, rtol=0)
        normals = np.tile([0, 1, 0], (1, 10, 1))
        normals[0, 1] = [0, -1, 0]
        normals[0, 3] = [1, 0, 0]
        albedo, preview = self.mod._render_preview(height, normals, biome, flow)
        np.testing.assert_array_equal(albedo[0], [
            [41, 92, 143], [41, 92, 143], [59, 105, 114], [82, 123, 82], [82, 124, 90],
            [90, 119, 111], [93, 119, 139], [90, 124, 150], [86, 126, 159], [77, 126, 167],
        ])
        np.testing.assert_array_equal(preview[0], [
            [33, 74, 115], [12, 28, 43], [47, 84, 91], [24, 37, 25], [66, 100, 72],
            [73, 96, 89], [75, 96, 112], [73, 99, 121], [69, 102, 128], [62, 101, 134],
        ])


class TerrainFileContractTests(unittest.TestCase):
    def setUp(self):
        self.mod = registry.run_module("terrain")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.step = registry.normalize(dict(
            kind="terrain", seed=7, size=17, world_size=40., height_scale=2., mesh_step=2,
            hydraulic_iterations=0, thermal_iterations=0, chunk=[1, 0, 2, 4],
        ))

    def test_mesh_has_exact_winding_and_skirt_positions_and_glb_bindings(self):
        h = np.arange(9, dtype=np.float64).reshape((3, 3)) / 8
        normals = np.tile([0., 1., 0.], (3, 3, 1))
        step = dict(mesh_step=1, world_size=4., height_scale=2., skirt_depth=.5, tileable=False)
        class AlignedByteArray(bytearray):
            checks = 0

            def __len__(self):
                self.checks += 1
                if self.checks > 50:
                    raise AssertionError("binary assembly did not finish aligning its views")
                return super().__len__()

        with patch.object(self.mod, "bytearray", AlignedByteArray, create=True):
            count = self.mod._write_terrain_glb(self.dest, h, normals, step, b"alb", b"norm", b"orm")
        self.assertEqual(count, (33, 24))
        doc, blob, _ = glbcheck._parse_glb_container(self.dest / "terrain.glb")
        self.assertEqual(doc["nodes"], [{"name": "terrain", "mesh": 0}])
        self.assertEqual(doc["meshes"][0]["name"], "terrain")
        self.assertEqual(doc["textures"], [{"sampler": 0, "source": n} for n in range(3)])
        self.assertEqual(doc["samplers"], [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}])
        views = doc["bufferViews"]
        self.assertEqual([row["target"] for row in views[:4]], [34962, 34962, 34962, 34963])
        self.assertEqual([row["buffer"] for row in views], [0] * 7)
        albedo_offset = views[4]["byteOffset"]
        self.assertEqual(bytes(blob[albedo_offset:albedo_offset + 12]), b"alb\0normorm\0")
        self.assertEqual([row["componentType"] for row in doc["accessors"]], [5126, 5126, 5126, 5123])
        self.assertEqual([row["count"] for row in doc["accessors"]], [33, 33, 33, 72])
        pos, normal, uv, idx = (glbcheck._read_accessor_array(i, doc["accessors"], views, [blob]) for i in range(4))
        np.testing.assert_array_equal(pos[[0, 4, 8, 9, 10, 11, 12]], [
            [-2, 0, -2], [0, 1, 0], [2, 2, 2], [-2, 0, -2], [-2, -.5, -2], [0, .25, -2], [0, -.5, -2],
        ])
        np.testing.assert_array_equal(normal[[0, 9, 10, 15]], [[0, 1, 0], [0, 0, -1], [0, 0, -1], [1, 0, 0]])
        np.testing.assert_array_equal(uv[[0, 4, 8, 9, 10, 11, 12]], [
            [0, 0], [.5, .5], [1, 1], [0, 0], [0, 0], [.5, 0], [.5, 0],
        ])
        np.testing.assert_array_equal(idx.ravel()[:12], [0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5])
        np.testing.assert_array_equal(idx.ravel()[24:36], [9, 11, 10, 11, 12, 10, 11, 13, 12, 13, 14, 12])
        self.assertEqual(self.mod._write_terrain_glb(self.dest, h, normals, dict(step, skirt_depth=0), b"a", b"n"), (9, 8))

    def test_index_component_type_switches_to_unsigned_int_for_large_mesh(self):
        height = np.zeros((256, 256))
        normals = np.tile([0., 1., 0.], (256, 256, 1))
        step = dict(mesh_step=1, world_size=256., height_scale=1., skirt_depth=0, tileable=False)
        self.assertEqual(self.mod._write_terrain_glb(self.dest, height, normals, step, b"a", b"n"),
                         (65536, 130050))
        doc, blob, _ = glbcheck._parse_glb_container(self.dest / "terrain.glb")
        self.assertEqual(doc["accessors"][3]["componentType"], 5125)
        idx = glbcheck._read_accessor_array(3, doc["accessors"], doc["bufferViews"], [blob])
        np.testing.assert_array_equal(idx.ravel()[-6:], [65278, 65534, 65279, 65279, 65534, 65535])

    def test_run_preserves_16_bit_input_maps_chunk_dimensions_and_channel_metadata(self):
        raw = self.dest / "input.png"
        pixels = np.tile(np.array([0, 21845, 43690, 65535], np.uint16), (4, 1))
        Image.fromarray(pixels).save(raw)
        step = dict(self.step, input=str(raw))
        target = self.dest / "run"
        path = self.mod.run(step, target, Path, None)
        report = json.loads(path.with_name("terrain.json").read_text(encoding="utf-8"))
        with Image.open(target / "heightmap.png") as heightmap:
            self.assertEqual(heightmap.size, (17, 17))
            self.assertEqual([heightmap.getpixel((x, 0)) for x in [0, 8, 16]], [0, 32768, 65535])
        with Image.open(target / "slope.png") as slope:
            self.assertEqual([slope.getpixel((x, 0)) for x in [0, 8, 16]], [0, 10, 0])
        with Image.open(target / "flow.png") as flow:
            self.assertEqual(flow.getpixel((16, 0)), (0, 0, 0))
        self.assertEqual({k: report[k] for k in ("chunk", "grid", "mesh_step", "world_size", "height_scale", "pivot")}, {
            "chunk": [1, 0, 2, 4], "grid": 2.5, "mesh_step": 2, "world_size": 40., "height_scale": 2.,
            "pivot": [10., 0, -15.],
        })
        self.assertEqual(report["conventions"], {
            "coordinate_system": "gltf_right_handed_y_up", "bounds_x": [-10., 10.],
            "bounds_y": [-self.step["skirt_depth"], 2.], "bounds_z": [-5., 5.],
            "heightmap": {"file": "heightmap.png", "format": "uint16_linear", "range": [0, 65535]},
            "normal": {"file": "normal.png", "space": "tangent", "convention": self.step["normal_convention"]},
            "biome_channels": {"r": "lowland", "g": "cliff", "b": "highland"},
            "flow_channels": {"r": "drainage_log", "g": "water_shore", "b": "erosion_sediment"},
        })
        self.assertEqual(report["files"], {
            "heightmap": "heightmap.png", "normal": "normal.png", "slope": "slope.png", "flow": "flow.png",
            "biome": "biome.png", "mesh": "terrain.glb", "preview": "preview.png",
        })
        self.assertEqual(report["mesh_maps"], {"albedo": "biome", "normal": "heightfield", "orm": None})

        coat = self.dest / "coat.png"
        invalid = self.dest / "invalid.png"
        Image.new("RGB", (4, 4), "red").save(coat)
        Image.new("RGB", (2, 2), "blue").save(invalid)
        with self.assertRaisesRegex(ValueError, "normal must match the albedo size"):
            self.mod.run(dict(step, albedo=str(coat), normal=str(invalid)), self.dest / "bad", Path, None)

    def test_procedural_report_includes_octaves_and_invalid_layer_images_fail_measurement(self):
        layers = [{"id": "base"}]
        step = dict(self.step, layers=layers, octaves=2, ridge=.3)
        path = self.mod.run(step, self.dest, Path, None)
        self.assertEqual(json.loads(path.with_name("terrain.json").read_text())["source"], {"mode": "procedural", "octaves": 2, "ridge": .3})
        with (patch.object(self.mod, "_write_layers", return_value=[{"fraction": float("nan")}]),
              self.assertRaisesRegex(ValueError, "Out of range float values")):
            self.mod.run(step, self.dest / "non-finite", Path, None)
        mask = self.dest / "masks/base.png"
        for mode, size in (("L", (15, 17)), ("RGB", (17, 17))):
            with self.subTest(mode=mode):
                Image.new(mode, size, "white").save(mask)
                self.assertFalse(self.mod.measure(step, path)["layers_valid"])

        # The image decoder normally only supplies finite integer heights.
        # Verify the measurement contract if a numeric raster cannot be read as a populated finite grid.
        image = Mock()
        for data in (np.empty((0, 0)), np.array([[float("inf")]])):
            with patch.object(self.mod.Image, "open", return_value=image) as open_image:
                image.__enter__ = Mock(return_value=data)
                image.__exit__ = Mock(return_value=False)
                self.assertFalse(self.mod.measure(self.step, path)["height_finite"])
                open_image.assert_called_once_with(self.dest / "heightmap.png")


if __name__ == "__main__":
    unittest.main()
