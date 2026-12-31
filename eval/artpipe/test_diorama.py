"""Registered depth bands, geometry budgets, reprojection and rendered camera movement."""

# ruff: noqa: E402  (the project-local import path is set below)
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity
import contract
import diorama
import glbcheck
import held
import main
import spatial


class DioramaTests(unittest.TestCase):
    def setUp(self):
        temp = ROOT / "data/artpipe/tmp"
        temp.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=temp)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = self.folder / "source.png"
        self.depth = self.folder / "map.png"
        rgb = np.full((144, 256, 3), (35, 45, 80), np.uint8)
        rgb[25:62, 50:88] = (40, 100, 250)
        rgb[25:62, 120:156] = (50, 250, 50)
        rgb[25:62, 176:210] = (255, 15, 15)
        z = np.zeros(rgb.shape[:2], np.uint8)
        z[25:62, 120:156] = 127
        z[25:62, 176:210] = 255
        Image.fromarray(rgb).save(self.source)
        Image.fromarray(z).save(self.depth)

    def build(self, name="scene", render=None, **opts):
        job = dict(id=name, kind="diorama", seed=17, input=str(self.source), preview=False, fov=56)
        job.update(opts)
        contract.step(job, {}, main.local, inspect_media=True)
        dest = self.folder / name
        dest.mkdir()
        output = spatial.spatial(job, dest, Path, render or self.fail)
        report = glbcheck.inspect_glb(output, max_triangles=job.get("max_triangles"),
                                      allow_open=not job.get("solid", False))
        self.assertTrue(report["ok"])
        self.assertTrue(report["self_contained"]["ok"])
        self.assertEqual(report["geometry"]["topology"]["degenerate_triangles"], 0)
        doc, binary, _ = glbcheck._parse_glb_container(output)
        camera = doc["cameras"][0]["perspective"]
        self.assertAlmostEqual(math.degrees(camera["yfov"]), 56)
        self.assertAlmostEqual(camera["aspectRatio"], 256 / 144)
        scene = json.loads((dest / "scene.json").read_text())
        self.assertEqual(scene["camera"], camera)
        return dest, scene, doc, binary, report

    def test_masked_layers_fill_overlaps_and_check_coverage(self):
        back, front = self.folder / "back.png", self.folder / "front.png"
        for path, x in ((back, 120), (front, 150)):
            mask = Image.new("L", (256, 144))
            mask.paste(255, (x, 25, x+60, 62))
            mask.save(path)
        dest, scene, *_ = self.build(masks=[str(back), str(front)])
        self.assertEqual(scene["layers"][1]["filled_pixels"], 30 * 37)
        self.assertEqual(scene["coverage"]["exposed_edges"], "covered")
        self.assertNotIn("limits", scene)
        self.assertFalse((dest / "depth.png").exists())
        files = sorted((dest / "layers").glob("*.png"))
        Image.new("RGBA", (256, 144)).save(files[0])
        with self.assertRaisesRegex(ValueError, "Uncovered"):
            diorama._coverage(files, [9, 6, 3], .1)

    def test_default_cuts_follow_depth_edges(self):
        # A sloping floor from .05 to .30, a boulder from .42 to .62 across the equal cut at .5, a post at .9.
        depth = np.tile(np.linspace(.05, .30, 200)[:, None], (1, 200))
        depth[60:160, 30:110] = np.linspace(.42, .62, 80)[None, :]
        depth[40:190, 150:180] = .9
        low, high = diorama._best_cuts(depth, 3)
        self.assertTrue(.30 <= low <= .42, low)
        self.assertTrue(.62 <= high <= .9, high)
        # Nothing to choose from: equal bands.
        self.assertEqual(diorama._best_cuts(np.full((50, 50), .5), 4), [.25, .5, .75])
        # An even slope has no edges, yet every card gets a share.
        slope = np.tile(np.linspace(0, 1, 200), (50, 1))
        cuts = diorama._best_cuts(slope, 4)
        self.assertEqual(cuts, sorted(cuts))
        self.assertGreater(np.histogram(slope, [0, *cuts, 1])[0].min(), 0)

    def test_soft_rim_stays_with_its_object(self):
        # Ground at .1, an object at .9, and four pixels of fade on each side as depth models draw it.
        across = np.interp(np.arange(480), [0, 200, 204, 280, 284, 479], [.1, .1, .9, .9, .1, .1])
        depth = np.tile(across, (270, 1)).astype(np.float32)
        plain = np.searchsorted([.3, .7], depth, side="right")
        self.assertTrue((plain == 1).any())
        bands, _ = diorama._bands(depth, [.3, .7])
        self.assertEqual(set(np.unique(bands)), {0, 2})  # no shreds on the card in between
        self.assertTrue((bands[:, 201:284] == 2).all())
        self.assertTrue((bands[:, :194] == 0).all() and (bands[:, 290:] == 0).all())
        # A smooth slope is cut where it was asked for.
        slope = np.tile(np.linspace(0, 1, 480, dtype=np.float32), (270, 1))
        np.testing.assert_array_equal(diorama._bands(slope, [.3, .7])[0], np.searchsorted([.3, .7], slope, side="right"))

    def test_a_surface_runs_on_and_an_object_does_not(self):
        # An even slope that the cut at .5 crosses: the far card keeps the slope's own pixels under the near card.
        depth = np.tile(np.linspace(.3, .7, 480, dtype=np.float32), (270, 1))
        rgb = np.full((270, 480, 3), 120, np.uint8)
        visible, hidden = depth < .5, depth >= .5
        runs_on = diorama._same_surface(depth, rgb, visible, hidden, .5, 20)
        self.assertTrue(runs_on[:, 241:258].all())
        self.assertFalse(runs_on[:, 265:].any())
        # An outline in the picture ends it, so no object is copied behind itself.
        rgb[:, 245:] = 220
        self.assertFalse(diorama._same_surface(depth, rgb, visible, hidden, .5, 20)[:, 249:].any())

    def test_an_object_at_the_cut_stays_whole_up_to_the_border(self):
        depth = np.full((180, 320), 0.1)
        depth[40:150, 260:] = np.linspace(0.42, 0.48, 60)      # the cut at .45 runs through it
        depth[:, :80] = np.linspace(0.1, 0.9, 180)[:, None]     # a floor has to be cut somewhere
        _, core = diorama._bands(depth, [0.45])
        self.assertEqual(len(np.unique(core[42:148, 262:])), 1)
        self.assertEqual(core[60, 200], 0)
        np.testing.assert_array_equal(core[:, 20], (depth[:, 20] >= 0.45).astype(int))

    def test_leaf_tips_go_with_the_tree(self):
        depth, rgb = np.zeros((240, 480)), np.full((240, 480, 3), (150, 190, 230), np.uint8)
        depth[:, :200] = 1
        rgb[:, :200] = (30, 60, 20)
        for y in range(10, 230, 12):
            rgb[y : y + 2, 200:205] = (30, 60, 20)              # past the outline of the depth map
        bands, tips = diorama._tips(rgb, *diorama._bands(depth, [0.5]))
        leaves = (rgb[:, :, 0] == 30) & (depth == 0)
        self.assertTrue((bands[leaves] == 1).all() and tips[leaves].all())
        self.assertFalse(bands[:, 220:].any())

    def test_cpu_fill_continues_the_row(self):
        rgb = np.zeros((40, 60, 3), np.uint8)
        rgb[:20], rgb[20:] = (200, 180, 90), (40, 60, 120)
        mask = np.zeros((40, 60), np.uint8)
        mask[5:35, 25:40] = 255
        spoiled = rgb.copy()
        spoiled[mask > 0] = 255
        out = np.asarray(diorama._cpu_fill(Image.fromarray(spoiled), Image.fromarray(mask)))
        np.testing.assert_array_equal(out[8:14], rgb[8:14])
        np.testing.assert_array_equal(out[26:32], rgb[26:32])

    def test_cards(self):
        # Include translucent source pixels behind which repair must remain clear.
        with Image.open(self.source) as im:
            original = im.convert("RGBA")
        original.putpixel((180, 40), (10, 40, 80, 90))
        original.save(self.source)
        with mock.patch("main.api", side_effect=ConnectionRefusedError):
            dest, scene, doc, _, report = self.build(depth=str(self.depth), fill="cpu")
        self.assertEqual(scene["fill"], "cpu")
        self.assertIn("CPU", scene["warnings"][0])
        self.assertEqual(report["geometry"]["triangles"], 6)
        self.assertEqual([r["distance"] for r in scene["layers"]], [9, 6, 3])
        self.assertEqual(
            [r["depth_range"] for r in scene["layers"]], [[0, 1 / 3], [1 / 3, 2 / 3], [2 / 3, 1]]
        )
        composite = Image.new("RGBA", original.size)
        eye = doc["nodes"][-1]["translation"][2]
        for i, row in enumerate(scene["layers"]):
            node = doc["nodes"][i]
            self.assertEqual(eye - node["translation"][2], row["distance"])
            self.assertAlmostEqual(node["scale"][1], 2 * row["distance"] * math.tan(math.radians(28)))
            with Image.open(dest / row["file"]) as layer:
                composite.alpha_composite(layer)
                self.assertEqual(layer.getpixel(([55, 130, 190][i], 40))[3], 255)
                if i == 0:
                    np.testing.assert_allclose(layer.getpixel((190, 40)), (35, 45, 80, 255), atol=2)
                    self.assertGreater(row["filled_pixels"], 0)
        np.testing.assert_array_equal(np.asarray(composite), np.asarray(original))

    def test_existing_depth_and_inpaint_graphs(self):
        graphs = []

        def render(graph):
            graphs.append([n["class_type"] for n in graph.values()])
            if "DA3Inference" in graphs[-1]:
                return self.depth
            raw = self.folder / "generated.png"
            Image.new("RGB", (256, 144), (30, 50, 70)).save(raw)
            return raw

        with mock.patch("main.api", return_value={}):
            dest, scene, *_ = self.build(
                render=render, count=2, fill="inpaint", steps=7, feather=0, prompt="Complete the landscape"
            )
        self.assertEqual(len(graphs), 2)
        self.assertIn("DA3Render", graphs[0])
        self.assertNotIn("VAEEncodeForInpaint", graphs[1])
        self.assertIn("SetLatentNoiseMask", graphs[1])
        self.assertEqual(scene["fill"], "inpaint")
        self.assertEqual(scene["layers"][0]["seed"], 17)
        with Image.open(dest / "layers/00.png") as far:
            self.assertEqual(far.getpixel((180, 40)), (30, 50, 70, 255))
            # The rim beside the object goes with the object, so its fill starts one pixel earlier.
            self.assertEqual(far.getpixel((175, 40)), (30, 50, 70, 255))
            self.assertEqual(far.getpixel((174, 40)), (35, 45, 80, 255))

    def test_relief_budget_and_depth_cliffs(self):
        for solid in (False, True):
            _, scene, doc, data, report = self.build(
                "relief" + str(solid), depth=str(self.depth), mode="relief", solid=solid, max_triangles=1201
            )
            geo = report["geometry"]
            self.assertLessEqual(geo["triangles"], 1201)
            self.assertEqual(scene["layers"][0]["triangles"], geo["triangles"])
            if solid:
                self.assertEqual(geo["topology"]["open_edges"], 0)
                self.assertEqual(geo["topology"]["nonmanifold_edges"], 0)
            else:
                prim = doc["meshes"][0]["primitives"][0]
                z = self.array(doc, data, prim["attributes"]["POSITION"])[:, 2]
                idx = self.array(doc, data, prim["indices"]).reshape(-1, 3)
                self.assertAlmostEqual(z.min(), -9 * 1.01, places=5)
                self.assertIn(-9, z)
                self.assertAlmostEqual(z.max(), -3)
                self.assertLessEqual(np.ptp(z[idx], axis=1).max(), 6 * diorama.DEFAULTS["split"])

    @staticmethod
    def array(doc, data, index):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        dtype = {5126: "<f4", 5125: "<u4"}[accessor["componentType"]]
        return np.frombuffer(data, dtype, count=view["byteLength"] // 4, offset=view["byteOffset"]).reshape(
            accessor["count"], -1
        )

    def test_projection(self):
        _, scene, doc, binary, _ = self.build(mode="projection", proxies=diorama.OPTIONS["proxies"], lit=True)
        self.assertNotIn("extensionsUsed", doc)
        self.assertEqual(len(doc["images"]), 1)
        self.assertEqual(len(scene["layers"]), 3)
        for mesh in doc["meshes"]:
            attr = mesh["primitives"][0]["attributes"]
            xyz = self.array(doc, binary, attr["POSITION"])
            uv = self.array(doc, binary, attr["TEXCOORD_0"])
            x, y, z = xyz.T
            d = -z * math.tan(math.radians(28))
            np.testing.assert_allclose(uv[:, 0], 0.5 + x / (2 * d * 256 / 144), atol=1e-6)
            np.testing.assert_allclose(uv[:, 1], 0.5 - y / (2 * d), atol=1e-6)
            if "ground" in mesh["name"]:
                np.testing.assert_allclose(y, -1)
            if "wall" in mesh["name"]:
                np.testing.assert_allclose(x, 2)

    def test_plan_and_references(self):
        spec = {"goal": "diorama", "input": str(self.source), "depth": str(self.depth), "fill": "cpu"}
        self.assertEqual(main.plan(spec)["needs"], ["blender"])
        needs = main.plan(dict(spec, preview=False, fill="inpaint"))["needs"]
        self.assertEqual(needs, ["cpu", "comfy/sdxl"])
        self.assertIn("comfy/depth", main.plan({"goal": "diorama", "input": str(self.source)})["needs"])
        for bad in (
            dict(fov=0),
            dict(cuts=[0.8, 0.2]),
            dict(near=12, far=4),
            dict(count=True),
            dict(mode="projection", proxies=[]),
            dict(fill="unknown"),
            dict(depth="../map.png"),
            dict(frames=1),
            dict(mode="projection", proxies=[{"type": "wall", "x": 0}]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.validate({**spec, **bad})
        steps = [
            {"id": "z", "kind": "depth", "input": str(self.source)},
            {"id": "scene", "kind": "diorama", "input": str(self.source), "depth": "@z", "frames": 3},
            {"id": "flat", "kind": "parallax", "layers": ["@scene/layers/00.png", "@scene/layers/02.png"]},
            {"id": "check", "kind": "glbcheck", "input": "@scene"},
            {"id": "frame", "kind": "cutout", "input": "@scene/frames/0002.png"},
            {
                "id": "solid",
                "kind": "diorama",
                "mode": "relief",
                "solid": True,
                "input": "@scene/layers/00.png",
                "depth": "@scene/depth.png",
            },
            {"id": "prep", "kind": "meshprep", "input": "@solid"},
        ]
        steps = [step for step in steps if step["kind"] not in held.names()]
        main.validate({"steps": steps})
        for path in ("@scene/frames/0003.png", "@scene/layers/03.png", "@scene"):
            with self.assertRaises(ValueError):
                main.validate({"steps": steps[:2] + [dict(next(s for s in steps if s["id"] == "frame"), input=path)]})

    def test_the_default_needs_no_model_and_a_missing_painter_stops_before_work(self):
        import comfy_graphs
        import comfy_server
        import installation
        import model_registry
        import ways

        job = {"goal": "diorama", "input": str(self.source), "depth": str(self.depth), "preview": False}
        self.assertEqual(main.plan(job)["needs"], ["cpu"])
        job["fill"] = "inpaint"
        with self.assertRaisesRegex(ValueError, "choose fill from .*cpu.*inpaint"):
            main.validate({**job, "fill": "auto"})
        # Whether the server answers changes nothing in the plan.
        for answer in ({"return_value": {}}, {"side_effect": ConnectionRefusedError("refused")}):
            with mock.patch("main.api", **answer):
                self.assertEqual(main.plan(job)["needs"], ["cpu", "comfy/sdxl"])
        self.assertEqual(main.plan({**job, "fill": "cpu"})["needs"], ["cpu"])
        masked = {"goal": "diorama", "input": str(self.source), "preview": False, "masks": [str(self.source)]}
        self.assertIn("fill cpu", str(main.plan(masked)["warnings"]))
        # A run stops at the preflight and names the other way with what it loses.
        steps = main.validate(job)["steps"]
        with mock.patch.object(comfy_server, "api", side_effect=ConnectionRefusedError("refused")):
            found = comfy_graphs.preflight(steps)
            self.assertFalse(found["ok"])
            self.assertRegex(found["error"], "fill=inpaint cannot run here: ComfyUI is not running.*fill=cpu.*loses")
            self.assertTrue(comfy_graphs.preflight([{**steps[0], "fill": "cpu"}])["ok"])
        with tempfile.TemporaryDirectory() as empty:
            pinned = main.locks()
            models = model_registry.Registry(pinned)
            needs = installation.Plan(Path(empty), models, steps, lambda names: [])
            with self.assertRaisesRegex(RuntimeError, "fill=inpaint cannot run here.*fill=cpu"):
                needs.require()
            judge = ways.Judge(Path(empty), {"devices": [], "device_resolution": {}, "ram_mib": 64000,
                                             "ram_available_mib": 64000}, pinned, models, lambda names: [], idle=True)
            self.assertRegex(str(ways.warnings(steps, judge)), "fill=cpu")
            self.assertEqual(ways.warnings([{**steps[0], "fill": "cpu"}], judge), [])

    def need_blender(self):
        try:
            command = capacity.blender_command()
        except (RuntimeError, ValueError) as exc:
            self.skipTest(f"Blender unavailable: {exc}")
        if (
            len(command) > 1
            and subprocess.run(
                [command[0], "info", "org.blender.Blender"], capture_output=True, timeout=300
            ).returncode
        ):
            self.skipTest("Blender Flatpak unavailable")

    def test_blender_border(self):
        """An object cut off by the border: the front view is the source up to the border, and nothing shows past it."""
        self.need_blender()
        rgb, z = np.full((144, 256, 3), (35, 45, 80), np.uint8), np.zeros((144, 256), np.uint8)
        for side in (np.s_[:, :30], np.s_[:, -30:]):
            rgb[side], z[side] = (255, 15, 15), 255
        Image.fromarray(rgb).save(self.source)
        Image.fromarray(z).save(self.depth)
        with mock.patch.object(spatial, "ROOT", self.folder):
            dest, scene, *_ = self.build(depth=str(self.depth), fill="cpu", count=2, preview=True, frames=2, dolly=0.12)
        stack = np.zeros(rgb.shape)
        for row in scene["layers"]:
            card = np.asarray(Image.open(dest / row["file"])).astype(float)
            stack += (card[:, :, :3] - stack) * card[:, :, 3:] / 255
        np.testing.assert_array_equal(stack, rgb)
        front = np.asarray(Image.open(dest / "reference.png").convert("RGB")).astype(float)
        inner = np.ones(rgb.shape[:2], bool)
        inner[:, 28:32] = inner[:, -32:-28] = False             # the renderer blends the two colours there
        self.assertLess(np.abs(front - rgb)[inner].max(), 3)
        for i, column in ((0, 0), (1, -1)):
            frame = np.asarray(Image.open(dest / "frames" / f"{i:04d}.png"))
            self.assertTrue((frame[:, :, 3] == 255).all())
            self.assertGreater(frame[:, column, 0].min(), 250)  # the near card, not the one behind it

    def test_blender_parallax_and_matched_reference(self):
        self.need_blender()
        with mock.patch.object(spatial, "ROOT", self.folder):
            dest, scene, *_ = self.build(depth=str(self.depth), fill="cpu", preview=True, frames=3, dolly=0.12)
        with Image.open(self.source) as original, Image.open(dest / "reference.png") as matched:
            diff = np.asarray(original, dtype=float) - np.asarray(matched.convert("RGB"))
            self.assertLess(np.abs(diff).mean(), 2.0)
        centers = []
        for i in range(3):
            with Image.open(dest / "frames" / f"{i:04d}.png") as im:
                self.assertEqual(im.getchannel("A").getextrema(), (255, 255))
                red, green, blue = np.asarray(im)[:, :, :3].transpose(2, 0, 1)
                centers.append([np.where(channel > 200)[1].mean() for channel in (blue, green, red)])
        shifts = np.subtract(centers[0], centers[-1])
        expected = 256 * 0.12 / scene["preview"]["crop"]
        np.testing.assert_allclose(shifts, expected * np.array([1 / 3, 1 / 2, 1]), atol=1)
        self.assertGreater(shifts[2] - shifts[0], 10)
        self.assertTrue((dest / "preview.webp").is_file())


if __name__ == "__main__":
    unittest.main()
