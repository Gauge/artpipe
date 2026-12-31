import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layerset
import main
import registry
from capabilities.livesplash import plan
import steer


class LiveSplash(unittest.TestCase):
    def test_browser_splash_requests_route_to_the_layer_exporter(self):
        routes = {"livesplash": "capabilities.livesplash.run"}
        for goal in ("Live2D", "a live2D picture", "a Live2D splash screen in a browser",
                     "living picture", "layered animated splash", "a picture that should move in parts",
                     "an image with parts that move"):
            with self.subTest(goal=goal):
                route = steer.route(goal, {"visual": ["livesplash"]}, routes)
                self.assertEqual(route["steps"], ["livesplash"])
                self.assertIn("layerise", route["start"])
                self.assertEqual(route["outputs"]["@asset"], "directory")
                job = steer.expand({"goal": goal, "layerset": "layerset.json", "motions": {"cloth": "wave"}})
                self.assertEqual(job["steps"][0]["kind"], "livesplash")
        self.assertEqual(steer.route("Live2D Cubism rig", {}, routes)["closest"], "cutoutrig")

    def test_words_only_example_validates_without_a_preexisting_picture(self):
        route = steer.route("a living picture from words alone", main.KINDS, main.ROUTE)
        guide = next(path for path in route["guides"] if path.endswith("/workflows/images.md"))
        doc = (main.ROOT / guide).read_text(encoding="utf-8")
        block = doc.split("## Living picture from words", 1)[1].split("```json\n", 1)[1].split("```", 1)[0]
        steps = main.validate(json.loads(block))["steps"]
        picture, layers, splash = steps
        self.assertEqual([step["kind"] for step in steps], ["image", "layerise", "livesplash"])
        self.assertTrue(picture["prompt"])
        self.assertEqual(layers["input"], "@" + picture["id"])
        self.assertEqual(splash["layerset"], "@" + layers["id"] + "/layerset.json")
        self.assertEqual(set(splash["motions"]), {part["name"] for part in layers["elements"]})

    def test_attached_cast_of_a_stationary_caster_is_not_drawn(self):
        ground = np.full((32, 48, 4), (240, 230, 215, 255), np.uint8)
        piece = np.zeros_like(ground)
        piece[6:12, 8:14] = (100, 40, 20, 255)
        cast = np.zeros_like(ground)
        cast[12:16, 8:14] = (0, 0, 0, 128)
        ls = layerset.LayerSet(48, 32)
        ls.add("ground", ground, role="background")
        ls.add("caster", piece)
        ls.add("neighbour", piece)
        ls.add("rest_cast", cast, role="shadow", extra={"rest_only": True})
        ls.add("moved_cast", cast, role="shadow", visible=False, extra={"moved_only": True})
        ls.tree = {"schema": "artpipe.parttree/1", "width": 48, "height": 32, "parts": [
            {"name": "ground", "role": "scene"},
            {"name": "caster", "role": "object"},
            {"name": "neighbour", "role": "object", "motion": {"kind": "slide", "to": [1, 0],
                                                              "range": [0, 12], "seconds": 1}},
            {"name": "rest_cast", "role": "shadow", "of": "caster", "rest_only": True},
            {"name": "moved_cast", "role": "shadow", "of": "caster", "moved_only": True},
        ]}
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            path = ls.save(dest / "input")
            result = registry.run_module("livesplash").run({"layerset": "input"}, dest / "out", lambda _: path, None)
            page = (result / "index.html").read_text()
            scene = json.loads(page.split("const scene = ", 1)[1].split(";\n", 1)[0])
            self.assertNotIn("moved_cast", {row["name"] for row in scene["parts"]})
            self.assertIn("rest_cast", {row["name"] for row in scene["parts"]})

    def test_resting_patch_stays_fixed_and_switches_off_with_its_carrier(self):
        ground = np.full((32, 48, 4), 255, dtype=np.uint8)
        piece = np.zeros_like(ground)
        piece[6:12, 8:14] = (100, 40, 20, 255)
        correction = np.zeros_like(ground)
        correction[6:12, 8] = (15, 25, 35, 255)
        ls = layerset.LayerSet(48, 32)
        ls.add("ground", ground, role="background")
        ls.add("thing", piece)
        ls.add("thing_seen", correction, extra={"rest_only": True, "seen_of": "thing"})
        ls.tree = {"schema": "artpipe.parttree/1", "width": 48, "height": 32, "parts": [
            {"name": "ground", "role": "scene"},
            {"name": "thing", "role": "object", "motion": {"kind": "slide", "to": [1, 0],
                                                           "range": [0, 12], "seconds": 1}},
            {"name": "thing_seen", "role": "object", "parent": "thing"},
        ]}
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            path = ls.save(dest / "input")
            result = registry.run_module("livesplash").run({"layerset": "input"}, dest / "out", lambda _: path, None)
            page = (result / "index.html").read_text()
            scene = json.loads(page.split("const scene = ", 1)[1].split(";\n", 1)[0])
            row = next(p for p in scene["parts"] if p["name"] == "thing_seen")
            key, = row["chain"]
            frames = scene["moves"][key]
            self.assertTrue(frames["restOnly"])
            self.assertEqual(set(frames["opacities"]), {0, 1})
            self.assertTrue(all(matrix == [1, 0, 0, 0, 1, 0, 0, 0, 1] for matrix in frames["matrices"]))
            with Image.open(result / "still.png") as im:
                self.assertEqual(im.getpixel((8, 8)), (15, 25, 35, 255))

    def test_hidden_layers_are_not_published(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stack = layerset.LayerSet(32, 16)
            pixels = np.full((16, 32, 4), 255, np.uint8)
            stack.add("draft", pixels, visible=False)
            stack.add("notes", pixels, opacity=0)
            stack.add("cloth", pixels)
            src = stack.save(root / "source", masks=False)
            step = {"layerset": "stack", "motions": {"cloth": "wave"}}
            out = registry.run_module("livesplash").run(step, root, lambda _: src, None)
            parts = json.loads((out / "parts.json").read_text())["parts"]
            self.assertEqual([p["name"] for p in parts], ["cloth"])
            self.assertEqual(list((out / "parts").glob("*.png")), [out / parts[0]["image"]])

    def test_browser_background_matches_channel_values_in_still(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stack = layerset.LayerSet(32, 16, background=[10, 20, 30, 255])
            pixels = np.zeros((16, 32, 4), np.uint8)
            pixels[4:12, 5:18] = 255
            stack.add("cloth", pixels)
            src = stack.save(root / "source", masks=False)
            step = {"layerset": "stack", "motions": {"cloth": "wave"}}
            out = registry.run_module("livesplash").run(step, root, lambda _: src, None)
            with Image.open(out / "still.png") as still:
                self.assertEqual(still.getpixel((0, 0)), (10, 20, 30, 255))
            self.assertIn('"background":"#0a141eff"', (out / "index.html").read_text())

    def test_manual_splash_keeps_resting_cast_only_in_the_still(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tree = {"schema": "artpipe.parttree/1", "width": 32, "height": 16, "parts": [
                {"name": "cloth", "role": "object", "parent": None, "over": []},
                {"name": "cast", "role": "shadow", "of": "cloth", "parent": None, "over": [], "rest_only": True},
            ]}
            stack = layerset.LayerSet(32, 16, tree=tree)
            ground = np.full((16, 32, 4), 255, np.uint8)
            caster = np.zeros_like(ground)
            caster[4:12, 4:12] = (200, 20, 20, 255)
            shade = np.zeros_like(ground)
            shade[7:12, 12:21] = (95, 95, 95, 255)
            stack.add("ground", ground, role="background")
            stack.add("cast", shade, z=1, role="shadow", blend="multiply", extra={"rest_only": True})
            stack.add("cloth", caster, z=2)
            src = stack.save(root / "source")
            out = registry.run_module("livesplash").run(
                {"layerset": "stack", "motions": {"cloth": "wave"}}, root, lambda _: src, None,
            )
            with Image.open(out / "still.png") as im:
                self.assertEqual(im.getpixel((15, 9)), (95, 95, 95, 255))
            self.assertNotIn('"name":"cast"', (out / "index.html").read_text())
            parts = json.loads((out / "parts.json").read_text())["parts"]
            self.assertTrue(next(p for p in parts if p["name"] == "cast")["rest_only"])

    def test_a_lamp_flickers_unevenly_and_closes_its_loop(self):
        splash = registry.run_module("livesplash")
        lamp = {"name": "lamp", "at": [6, 6], "reach": 30, "range": [-.1, .2], "seconds": 8, "colour": "#ffd9a0"}
        (row,), values = splash.lit([lamp]), None
        values = np.array(row["values"])
        self.assertTrue(-.1 <= values.min() < 0 < values.max() <= .2)
        steps = np.abs(np.diff(np.append(values, values[0])))
        self.assertLess(steps[-1], 2 * steps[:-1].max())
        third = len(values) // 3
        self.assertGreater(np.abs(values[:third] - values[third:2 * third]).max(), .03)      # no even pulse
        for wrong in ({"range": [.1, .2]}, {"reach": 0}, {"colour": "red"}, {"start": 1}, {"glow": 1}, {"at": [1]}):
            with self.assertRaisesRegex(ValueError, "each entry of lights"):
                plan.validate({"lights": [{**lamp, **wrong}]})

    def test_parts_set_out_at_their_own_place_in_the_loop_after_the_still(self):
        ground = np.full((32, 48, 4), 255, dtype=np.uint8)
        piece = np.zeros_like(ground)
        piece[6:26, 8:14] = (100, 40, 20, 255)
        ls = layerset.LayerSet(48, 32)
        ls.add("ground", ground, role="background")
        ls.add("strand", piece)
        ls.tree = {"schema": "artpipe.parttree/1", "width": 48, "height": 32, "parts": [
            {"name": "ground", "role": "scene"},
            {"name": "strand", "role": "object", "motion": {"kind": "bend", "line": [[11, 6], [11, 26]], "range": [-8, 8], "seconds": 5, "start": .25}}]}
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            path = ls.save(dest / "input")
            result = registry.run_module("livesplash").run({"layerset": "input"}, dest / "out", lambda _: path, None)
            scene = json.loads((result / "index.html").read_text().split("const scene = ", 1)[1].split(";\n", 1)[0])
        strand = next(p for p in scene["parts"] if p["name"] == "strand")
        first = np.array(strand["frames_xy"][0]) - (np.array(strand["uv"]).reshape(-1, 2) + [strand["x"], strand["y"]]).ravel()
        self.assertGreater(np.abs(first).max(), 1)          # a quarter on, the strand is at the end of its way
        self.assertGreater(scene["settle"], 0)              # and the page comes there from the picture as drawn

    def turning_scene(self, motions, **extra):
        """The scene that the page gets for a ground and parts that turn about (24, 16)."""
        ground = np.full((32, 48, 4), 255, dtype=np.uint8)
        piece = np.zeros_like(ground)
        piece[8:24, 16:32] = (100, 40, 20, 255)
        ls = layerset.LayerSet(48, 32)
        ls.add("ground", ground, role="background")
        rows = [{"name": "ground", "role": "scene"}]
        for name, motion in motions.items():
            ls.add(name, piece)
            rows.append({"name": name, "role": "object", "joint": {"x": 24, "y": 16}, "motion": {"kind": "turn", **motion}})
        ls.tree = {"schema": "artpipe.parttree/1", "width": 48, "height": 32, "parts": rows}
        with tempfile.TemporaryDirectory() as folder:
            path = ls.save(Path(folder) / "input")
            result = registry.run_module("livesplash").run({"layerset": "input", **extra}, Path(folder) / "out", lambda _: path, None)
            return json.loads((result / "index.html").read_text().split("const scene = ", 1)[1].split(";\n", 1)[0])

    def test_a_turning_wheel_keeps_its_size_while_the_page_comes_alive(self):
        scene = self.turning_scene({"wheel": {"range": [0, 360], "seconds": 4}, "late_wheel": {"range": [0, 360], "seconds": 4, "start": .4},
                                    "sign": {"range": [-6, 6], "seconds": 5, "start": .25}},
                                   lights=[{"name": "lamp", "at": [6, 6], "reach": 30, "range": [-.1, .2], "seconds": 8}])
        moves = scene["moves"]
        self.assertGreater(scene["settle"], 0)
        self.assertFalse({"ahead", "eased"} & set(moves["wheel"]))      # it begins at rest by itself
        self.assertEqual(moves["late_wheel"]["ahead"], .4)
        self.assertTrue(moves["sign"]["eased"])
        if not (node := shutil.which("node")):
            self.skipTest("the page's own functions need Node.js")
        page = (Path(registry.__file__).parent / "capabilities/livesplash/page.html").read_text(encoding="utf-8")
        code = page[page.index("function between("):page.index("function drawMatrixImage(")]
        times = [0, .01, .5, 1, 1.5, 2, 2.5, 3, 4, 7]
        script = f"const scene = {json.dumps(scene)};\n{code}\nconsole.log(JSON.stringify(Object.keys(scene.moves).map(n => {json.dumps(times)}.map(t => carried([n], t)[0]))));"
        shown = dict(zip(moves, np.array(json.loads(subprocess.run([node, "-"], input=script, capture_output=True, text=True, check=True).stdout)).reshape(-1, len(times), 3, 3)))
        for name, matrices in shown.items():
            with self.subTest(part=name):
                size = np.sqrt(np.abs(np.linalg.det(matrices[:, :2, :2])))
                self.assertLess(np.abs(size - 1).max(), .01)
                np.testing.assert_allclose(matrices[0], np.eye(3), atol=1e-9)      # as drawn at first
                self.assertLess(np.abs(matrices[1] - matrices[0]).max(), .6)                                          # and no jump out of it

    def test_reports_a_baked_copy_and_disconnected_islands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stack = layerset.LayerSet(96, 64)
            background = np.full((64, 96, 4), (23, 64, 81, 255), np.uint8)
            cloth = np.zeros_like(background)
            cloth[8:24, 8:30] = (200, 20, 30, 255)
            cloth[10:14, 10:26] = (255, 190, 40, 255)
            background[8:24, 8:30] = cloth[8:24, 8:30]
            plant = np.zeros_like(background)
            plant[38:51, 3:15] = (27, 160, 25, 255)
            plant[51:59, 59:66] = (75, 90, 104, 255)
            stack.add("ground", background, role="background")
            stack.add("plant", plant)
            stack.add("cloth", cloth)
            src = stack.save(root / "source")
            still = root / "still.png"
            Image.new("RGB", (96, 64), (50, 70, 20)).save(still)
            step = {"kind": "livesplash", "layerset": "stack", "still": "still", "motions": {"cloth": "wave"}}
            block = registry.run_module("livesplash")
            out = block.run(step, root / "output", {"stack": src, "still": still}.__getitem__,
                            lambda _: self.fail("Browser export requested a render"))
            self.assertEqual(out.name, "splash")
            self.assertEqual(sorted(p.name for p in out.glob("*.html")), ["index.html"])
            self.assertIn("parts/002_cloth.png", (out / "index.html").read_text())
            with Image.open(out / "still.png") as comparison:
                self.assertEqual(comparison.convert("RGB").getpixel((0, 0)), (50, 70, 20))
            info = json.loads((out / "review.json").read_text())
            self.assertEqual(info["copies"][0]["layer"], "cloth")
            self.assertEqual(info["copies"][0]["behind"], "ground")
            self.assertEqual(info["islands"][0]["layer"], "plant")
            self.assertEqual(info["islands"][0]["areas"], [156, 56])
            warnings = block.warnings(step, root / "output")
            self.assertTrue(any("cloth" in warning and "ground" in warning for warning in warnings))
            self.assertTrue(any("plant" in warning for warning in warnings))

    def test_motion_names_and_layers_have_to_exist(self):
        for motions in ({}, {"cloth": "particles"}):
            with self.subTest(motions=motions), self.assertRaisesRegex(ValueError, "motions"):
                registry.validate({"kind": "livesplash", "motions": motions})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stack = layerset.LayerSet(32, 16)
            stack.add("scene", np.full((16, 32, 4), 255, np.uint8), role="background")
            src = stack.save(root / "source", masks=False)
            step = {"kind": "livesplash", "layerset": "stack", "motions": {"missing": "wave"}}
            with self.assertRaisesRegex(ValueError, "missing"):
                registry.run_module("livesplash").run(step, root, lambda _: src, None)

    def test_drift_checks_what_the_moving_edge_uncovers(self):
        for problem in ("none", "outline", "gap", "no_plate", "thin"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                stack = layerset.LayerSet(240, 160)
                plate = np.full((160, 240, 4), (35, 50, 60, 255), np.uint8)
                if problem == "outline":
                    plate[35:125, 45:180, :3] = (100, 116, 124)
                if problem in ("gap", "thin"):
                    plate[35:125, 45:180, 3] = 0
                cloud = np.zeros_like(plate)
                cloud[35:125, 45:180] = (190, 194, 200, 255 if problem != "thin" else 160)
                if problem != "no_plate":
                    stack.add("sky", plate, role="background")
                stack.add("cloud", cloud)
                src = stack.save(root / "source", masks=False)
                block = registry.run_module("livesplash")
                step = {"kind": "livesplash", "layerset": "stack", "motions": {"cloud": "drift"}}
                out = block.run(step, root, lambda _: src, None)
                findings = json.loads((out / "review.json").read_text())
                page = (out / "index.html").read_text()
                if problem == "none":
                    self.assertEqual(findings["drift"], [])
                    self.assertIn('"pixels":5.28', page)
                    continue
                row, = findings["drift"]
                self.assertEqual(row["layer"], "cloud")
                self.assertLess(row["pixels"], row["requested_pixels"])
                self.assertIn("cloud", block.warnings(step, root)[0])
                if problem == "thin":
                    self.assertEqual(row["pixels"], 0)
                    self.assertNotIn("parts/drift-001.png", page)
                    continue
                self.assertGreater(row["pixels"], 0)
                path = "parts/drift-000.png" if problem == "no_plate" else "parts/drift-001.png"
                self.assertIn(path, page)
                with Image.open(out / path) as mask:
                    alpha = np.asarray(mask.getchannel("A"))
                    self.assertTrue(np.any(alpha == 255))
                    self.assertFalse(alpha[:, :5].any())
                    self.assertFalse(alpha[:, -5:].any())
