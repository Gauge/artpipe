"""The kit for building from one picture: camera from marks, meshes from numbers, shared texture, touching parts, the sheet."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]
import assemble
import quads as q
import strips
from spatial import GLBuffer
from workbench import apart_check, closed, finish, sides, sight, touch
from workbench.posed import Model

ROOMS = bool(shutil.which("bwrap")) and subprocess.run(["bwrap", "--unshare-all", "--ro-bind", "/", "/", "true"], capture_output=True).returncode == 0


def volume(m):
    a, b, c = (m["points"][q.triangles(m)[:, i]] for i in range(3))
    return float((a * np.cross(b, c)).sum() / 6)


def looks_out(m):
    return volume(m) > 0


def stand():
    return {"foot": q.block((60, 40, 10), (0, 0, 5), bevel=1), "post": q.turned([(0, 9), (5, 9), (5, 60), (3, 62), (0, 62)], 24),
            "hoop": q.turned([(28, -2), (32, -2), (32, 2), (28, 2)], 48, at=(0, 0, 92), axis=(0, 1, 0), ring=True)}


class Temp(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)


class Quads(Temp):
    def test_tiny_export_preserves_representable_positions_and_refuses_collapse(self):
        for span in (12., .00005):
            with self.subTest(span=span):
                path = self.dir / "solid.glb"
                result = q.write(path, {"solid": q.block((span,) * 3)})
                self.assertEqual(result["triangles"], 12)
                points, faces = Model(path).parts["solid"]
                np.testing.assert_allclose(np.ptp(points, axis=0) * 1000, [span] * 3, rtol=1e-6, atol=0)
                self.assertEqual(len(faces), 12)
                self.assertTrue(touch.touch(path)["ok"])
        with self.assertRaisesRegex(ValueError, "represent"):
            q.write(self.dir / "collapsed.glb", {"solid": q.block((.00005,) * 3, at=(1e9, 0, 0))})

    def test_concave_plate_exports_an_empty_notch_and_solid_arms(self):
        outline = [(-20, -20), (20, -20), (20, 20), (10, 20),
                   (10, -10), (-10, -10), (-10, 20), (-20, 20)]
        camera = sight.Sight(0, 90, 0, 2, (0, 0, 0), (64, 64), size=(128, 128))
        for bevel in (0, 1):
            with self.subTest(bevel=bevel):
                shape = q.plate(outline, -2, 2, bevel=bevel)
                self.assertTrue(looks_out(shape))
                path = self.dir / "plate.glb"
                q.write(path, {"plate": shape})
                _, owner = sides.Scene(path).seen(camera, camera.size, 1)
                self.assertEqual(owner[54, 64], -1)
                self.assertGreaterEqual(owner[54, 34], 0)
                self.assertGreaterEqual(owner[54, 94], 0)
                self.assertGreaterEqual(owner[94, 64], 0)

    def test_hollow_rounded_bay(self):
        for steps in (1, 6):
            bay = q.bay(40, 30, 15, 3, 6, steps=steps)
            self.assertEqual(q.faults(bay), {})
            self.assertTrue(looks_out(bay))
            self.assertTrue(np.allclose(np.ptp(bay["points"], axis=0), [40, 30, 15]))
            self.assertGreater(volume(bay), 4000)
            self.assertLess(volume(bay), 40 * 30 * 15)
            body = sight.Sight(0, 90, 0, 5, (0, 0, 0), (100, 100))
            self.assertTrue(np.isnan(body.on_faces([[100, 100]], bay["points"], q.triangles(bay))).all())
        with self.assertRaises(ValueError):
            q.bay(40, 30, 15, 7, 6)

    def test_every_shape_is_closed_and_looks_out(self):
        bend = [(0, 0, 0), (0, 0, 20), (8, 0, 30), (25, 5, 33)]
        rows = [[(x, 10 * np.sin(t), 10 * np.cos(t)) for t in np.linspace(0, 3, 9)] for x in np.linspace(0, 40, 6)]
        for name, m, want in (("turned", q.turned([(0, 0), (10, 0), (10, 30), (0, 30)], 96), np.pi * 3000), ("ring", stand()["hoop"], 2 * np.pi * 30 * 16),
                              ("fluted", q.turned([(0, 0), (10, 0), (10, 30), (0, 30)], 96, wave=lambda t: 1 + .1 * np.cos(8 * t)), np.pi * 3015),
                              ("plate", q.plate([(0, 0), (30, 0), (30, 10), (10, 10), (10, 30), (0, 30)], 2, 6), 2000), ("block", q.block((10, 20, 30)), 6000),
                              ("cut block", q.block((10, 20, 30), bevel=1), 6000), ("swept", q.swept(bend, [2, 2, 1.5, 1], 12), None), ("skin", q.skin(rows, thick=1), 1200)):
            with self.subTest(name):
                self.assertEqual(q.faults(m), {})
                self.assertGreater(volume(m), 0)
                if want:
                    self.assertAlmostEqual(volume(m) / want, 1, delta=.03)
                self.assertEqual([len(f) for f in m["faces"]], [len(u) for u in m["uv"]])

    def test_a_plate_that_bends_inwards_has_no_face_outside_its_outline(self):
        t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        star = [((20 if k % 2 else 8) * np.cos(a), (20 if k % 2 else 8) * np.sin(a)) for k, a in enumerate(t)]
        for name, outline in (("star", star), ("star the other way", star[::-1]), ("comb", [(0, 0), (30, 0), (30, 20), (22, 20), (22, 5), (15, 5), (8, 5), (8, 20), (0, 20)])):
            for bevel in (0, .5):
                with self.subTest(name, bevel=bevel):
                    m = q.plate(outline, 0, 4, bevel=bevel)
                    self.assertEqual(q.faults(m), {})
                    o, p = np.array(outline), m["points"][q.triangles(m)]
                    flat = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] / 2
                    area = abs((o[:, 0] * np.roll(o[:, 1], -1) - np.roll(o[:, 0], -1) * o[:, 1]).sum()) / 2
                    self.assertAlmostEqual(np.abs(flat).sum() / 2, area, delta=1e-6 * area)      # a face outside would count on top
                    self.assertTrue(looks_out(m))
        self.assertEqual(len(q.plate([(0, 0), (9, 0), (9, 9), (0, 9)], 0, 1)["faces"]), 6)
        with self.assertRaisesRegex(ValueError, "simple, nondegenerate outline"):
            q.plate([(0, 0), (10, 10), (10, 0), (0, 10), (-5, 5)], 0, 1)

    def test_faults_are_named(self):
        whole = q.block((10, 10, 10))
        self.assertEqual(q.faults({**whole, "faces": whole["faces"][1:], "uv": whole["uv"][1:]}), {"open_edges": 4})
        self.assertIn("turned_faces", q.faults({**whole, "faces": [whole["faces"][0][::-1], *whole["faces"][1:]]}))
        bad = {**whole, "points": whole["points"] * np.nan}
        self.assertIn("not_a_number", q.faults(bad))
        with self.assertRaises(ValueError):
            q.write(self.dir / "bad.glb", {"bad": bad})

    def test_place_in_the_texture(self):
        strip = (.25, .5, .75, .625)
        for name, m in (("turned", q.turned([(0, 0), (6, 0), (6, 38), (0, 40)], 24, strip=strip, repeat=3)), ("swept", q.swept([(0, 0, z) for z in range(0, 50, 7)], 1, strip=strip, repeat=20)),
                        ("plate", q.plate([(0, 0), (30, 0), (30, 10)], 0, 4, strip=strip, bevel=.5)), ("block", q.block((9, 4, 70), bevel=.5, strip=strip)),
                        ("skin", q.skin([[(x, y, 0) for y in range(4)] for x in range(5)], strip=strip, thick=.2))):
            with self.subTest(name):
                uv = np.array([c for u in m["uv"] for c in u])
                self.assertTrue((uv >= np.array(strip[:2]) - 1e-9).all() and (uv <= np.array(strip[2:]) + 1e-9).all())

    def test_copies(self):
        one = q.block((4, 4, 4), (20, 0, 0))
        six = q.around(one, 6)
        self.assertEqual((len(six["faces"]), q.faults(six)), (36, {}))
        self.assertAlmostEqual(volume(six), 6 * 64, delta=.01)
        self.assertTrue(looks_out(q.mirrored(one)))
        self.assertAlmostEqual(q.mirrored(one)["points"][:, 0].mean(), -20)

    def test_glb_holds_names_places_and_looks(self):
        s = strips.Strips(128, {"a": (100, 40)})
        s.fill("a", "#808080")
        s.save(self.dir / "maps")
        said = q.write(self.dir / "m.glb", stand(), {"hoop": {"color": "#b08040", "metal": .9}, "*": {"maps": str(self.dir / "maps")}})
        self.assertEqual((said["parts"], said["faults"]), (3, {}))
        model = Model(self.dir / "m.glb")
        self.assertEqual(list(model.parts), ["foot", "post", "hoop"])
        hoop = sight.from_glb(model.parts["hoop"][0])
        self.assertTrue(np.allclose((hoop.min(0), hoop.max(0)), ((-32, -2, 60), (32, 2, 124)), atol=1e-3))
        self.assertEqual((len(model.doc["materials"]), len(model.doc["images"])), (2, 3))

    def test_part_from_elsewhere(self):
        q.write(self.dir / "m.glb", stand())
        hoop = q.taken(*assemble.load(self.dir / "m.glb", "hoop"))
        self.assertEqual(q.faults(hoop), {})
        self.assertAlmostEqual(volume(hoop) / volume(stand()["hoop"]), 1, places=3)

    def test_soft_and_hard_edges(self):
        p, n, _ = q.corners(q.turned([(0, 0), (10, 0), (10, 30), (0, 30)], 48))
        side = np.abs(n[:, 2]) < .5
        out = p[side] * (1, 1, 0)
        self.assertGreater(((out / np.linalg.norm(out, axis=1)[:, None]) * n[side]).sum(1).min(), .999)
        self.assertGreater(np.abs(n[~side][:, 2]).min(), .9999)


class Texture(Temp):
    def test_strips_lie_apart_and_run_on(self):
        sizes = {f"s{i}": (60 + 13 * i, 20 + 5 * i) for i in range(8)}
        s = strips.Strips(512, sizes, runs=["s7"])
        boxes = list(s.box.values())
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                self.assertTrue(a[2] + 4 <= b[0] or b[2] + 4 <= a[0] or a[3] + 4 <= b[1] or b[3] + 4 <= a[1])
        s.fill("s7", "#808080", cloud=1.)
        s.save(self.dir)
        x0, y0, x1, y1 = s.box["s7"]
        image = np.asarray(Image.open(self.dir / "color.png")).astype(int)
        self.assertLess(np.abs(image[y0:y1, x0] - image[y0:y1, x1 - 1]).max(), 12)
        self.assertTrue((image[y0:y1, x0 - 2] == image[y0:y1, x1 - 2]).all())
        self.assertGreater(np.ptp(image[y0:y1, x0:x1]), 30)
        with self.assertRaises(ValueError):
            strips.Strips(64, {"big": (90, 10)})

    def test_marks_rise_and_sink(self):
        for height, sign in ((3, 1), (-3, -1)):
            s = strips.Strips(128, {"a": (100, 100)})
            s.fill("a", "#808080", cloud=0)
            s.marks("a", lambda d, w, h: d.rectangle([30, 30, 70, 70], fill=255), height=height, color="#ff0000", metal=1.)
            s.save(self.dir)
            x0, y0, _, _ = s.box["a"]
            normal, color = (np.asarray(Image.open(self.dir / f"{n}.png")).astype(int) for n in ("normal", "color"))
            self.assertGreater(sign * (128 - normal[y0 + 50, x0 + 31, 0]), 20)          # left rim of a rise leans to the left
            self.assertGreater(sign * (normal[y0 + 31, x0 + 50, 1] - 128), 20)          # upper rim leans up
            self.assertEqual(color[y0 + 50, x0 + 50].argmax(), 0)


class Camera(Temp):
    def test_join_and_meet_register_a_shared_mark(self):
        size = (820, 600)
        first = sight.Sight(35, 18, 0, 1.5, (0, 0, 120), (480, 420), 1200)
        second = sight.Sight(-145, -10, 0, 1.6, (0, 0, 120), (450, 420), 1150)
        side = {"yaw": 120, "pitch": 8, "scale": 1500, "centre": [.1, -.025]}
        third = sight.Sight.read(side, size)
        files = []
        for index, (name, entry) in enumerate((("shot", first.told()), ("shot", second.told()), ("side", side))):
            folder = self.dir / str(index)
            folder.mkdir()
            Image.new("RGB", size).save(folder / "photo.png")
            file = folder / "views.json"
            file.write_text(json.dumps({"views": [{"name": name, "image": "photo.png", **entry}]}))
            files.append(file)
        joined = self.dir / "joined.json"
        with mock.patch("sys.stdout", io.StringIO()) as stdout:
            self.assertEqual(sight.main(["join", *map(str, files), "--out", str(joined)]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["names"], ["shot", "shot_2", "side"])
        views = json.loads(joined.read_text())["views"]
        self.assertEqual(views[0]["image"], str(self.dir / "0/photo.png"))

        target = np.array([-98.5, 12.0, 73.1])
        pixels = [cam.project(target)[0] for cam in (first, second, third)]
        fit = sight.meet([first, second], pixels[:2])
        np.testing.assert_allclose(fit["mm"], target, atol=.02)
        self.assertLess(fit["miss_mm"], .05)
        self.assertLess(max(fit["off_px"].values()), .05)
        picks = [",".join(f"{item:.3f}" for item in pixels[i]) for i in (0, 2)]
        with mock.patch("sys.stdout", io.StringIO()) as stdout:
            self.assertEqual(sight.main(["meet", str(joined), picks[0], "-", picks[1]]), 0)
        fit = json.loads(stdout.getvalue())
        np.testing.assert_allclose(fit["mm"], target, atol=.02)
        self.assertEqual(set(fit["off_px"]), {"shot", "side"})

    def test_join_and_meet_refuse_ambiguous_evidence(self):
        camera = sight.Sight(0, 0, 0, 2, (0, 0, 0), (40, 40), size=(80, 80))
        with self.assertRaisesRegex(ValueError, "parallel"):
            sight.meet([camera, camera], [[40, 40], [41, 40]])
        with self.assertRaisesRegex(ValueError, "finite X,Y"):
            sight.meet([camera, camera], [[40, 40], [41, float("nan")]])
        first, second = self.dir / "front.json", self.dir / "side.json"
        for file, light in ((first, 1), (second, 2)):
            file.write_text(json.dumps({"views": [camera.told()], "lighting": {"example": light}}))
        with self.assertRaisesRegex(ValueError, "different lighting recipes"):
            sight.join_views([first, second])
        row = {**camera.told(), "size": [80, 80]}
        mark = [row, {**row, "unanchored_axes": ["z"]}]
        first.write_text(json.dumps({"views": mark}))
        with mock.patch("sys.stdout", io.StringIO()) as stdout:
            self.assertEqual(sight.main(["meet", str(first), "40,40", "41,40"]), 1)
        self.assertIn("same measured coordinates", json.loads(stdout.getvalue())["error"])

    def seen(self, cam, noise, unknown=False):
        rng = np.random.default_rng(5)
        look = lambda p: (cam.project(np.array(p, float))[0] + rng.normal(0, noise, np.shape(p)[:-1] + (2,))).tolist()
        t = np.linspace(.2, 5.5, 14)
        rim = np.stack([40 * np.cos(t), 40 * np.sin(t), np.full(14, 90.)], -1)
        foot = np.stack([25 * np.cos(t), 25 * np.sin(t), np.zeros(14)], -1)
        side = np.stack([np.full(14, 30.), 15 * np.cos(t), 40 + 15 * np.sin(t)], -1)
        none = None if unknown else 1
        return {"rings": {"rim": {"axis": "z", "at": [0, 0, none and 90], "radius": 40, "seen": look(rim)}, "foot": {"axis": "z", "at": [0, 0, 0], "radius": none and 25, "seen": look(foot)},
                          "side": {"axis": [1, 0, 0], "at": [30, 0, 40], "radius": 15, "seen": look(side)}},
                "points": {"tip": {"at": [0, -20, 120], "seen": look((0, -20, 120))}}, "pairs": {"lamps": {"left": look((18, -30, 60)), "right": look((-18, -30, 60))}},
                "lines": {"z": [look([(40, 0, 0), (40, 0, 90)])], "x": [look([(-30, -30, 0), (30, -30, 0)])]}}

    def test_found_again(self):
        size, middle = (1000, 1200), (500, 600)
        for name, cam, lens, axis in (("long", sight.Sight(28, 14, 0, 7, (0, 0, 60), middle), "long", None), ("near", sight.Sight(-52, 22, 0, 7, (0, 0, 60), middle, 420), "free", None),
                                      ("behind", sight.Sight(160, 35, 2, 6, (0, 0, 60), middle, 600), "free", None), ("cropped", sight.Sight(35, 12, 0, 7, (5, 0, -40), (500, 1300), 450), "free", [500, 1300])):
            with self.subTest(name):
                row = {**self.seen(cam, .7, unknown=name == "near"), "lens": lens, **({"axis": axis} if axis else {})}
                got, found, _ = sight.solve(row, size)
                self.assertLess(abs((got.yaw - cam.yaw + 180) % 360 - 180), 1.5, found)
                self.assertLess(abs(got.pitch - cam.pitch), 1.5, found)
                self.assertTrue(found["sure"], found)
                corner = np.array([(30, -30, 0), (-30, 30, 0), (0, -20, 120)])
                self.assertLess(np.abs(got.project(corner)[0] - cam.project(corner)[0]).max(), 8)
                if name == "near":
                    self.assertAlmostEqual(found["found"]["foot.radius"]["mm"], 25, delta=.5)
                    self.assertAlmostEqual(found["found"]["lamps.y"]["mm"], -30, delta=2)

    def test_too_few_marks_are_said(self):
        """One level ring looks the same from every side: the yaw must not be called sure."""
        cam = sight.Sight(28, 30, 0, 7, (0, 0, 60), (500, 600))
        row = {"lens": "long", "rings": {"rim": self.seen(cam, .3)["rings"]["rim"]}}
        _, found, _ = sight.solve(row, (1000, 1200))
        self.assertFalse(found["sure"])
        self.assertIn("yaw", found["not_held_by_the_marks"])
        self.assertEqual(found["unanchored_axes"], ["z"])
        with self.assertRaisesRegex(ValueError, "No length"):
            sight.solve({"pairs": {"a": {"left": [1, 2], "right": [5, 2]}}}, (100, 100))

    def test_lift_rejects_solution_without_a_span_along_every_axis(self):
        cam = sight.Sight(28, 30, 0, 7, (0, 0, 60), (500, 600))
        Image.new("RGB", (1000, 1200)).save(self.dir / "p.png")
        row = {"picture": "p.png", "lens": "long", "rings": {"rim": self.seen(cam, .3)["rings"]["rim"]}}
        (self.dir / "marks.json").write_text(json.dumps(row))
        with mock.patch("sys.stdout", io.StringIO()):
            self.assertEqual(sight.main(["solve", str(self.dir / "marks.json"), "--out", str(self.dir / "eye")]), 0)
        with mock.patch("sys.stdout", io.StringIO()) as out:
            code = sight.main(["lift", str(self.dir / "eye/views.json"), "--plane", "0,0,90", "0,0,1", "500,600"])
        self.assertEqual(code, 1)
        self.assertIn("spans along z", json.loads(out.getvalue())["error"])

    def test_held_direction_and_free_size(self):
        """A round thing gets its yaw from the caller, and a ring of unknown place and size does not spoil a good camera."""
        cam = sight.Sight(0, -12, 0, 7, (0, 0, 60), (500, 600), 420)
        row = self.seen(cam, .3)
        row = {"rings": {k: row["rings"][k] for k in ("rim", "foot")}, "hold": {"yaw": 0}, "hint": {"pitch": -10}}
        got, found, _ = sight.solve(row, (1000, 1200))
        self.assertTrue(found["sure"], found)
        self.assertEqual(found["held_angles"], {"yaw": 0})
        self.assertLess(abs(got.pitch + 12), 1)
        cam = sight.Sight(35, 14, 0, 7, (0, 0, 60), (500, 600), 420)
        row = {**self.seen(cam, .3), "hint": {"yaw": 30}}
        row["rings"]["side"].update(at=[None] * 3, radius=None)
        _, found, _ = sight.solve(row, (1000, 1200))
        self.assertTrue(found["sure"], found)
        self.assertEqual(found["found"]["side.radius"]["give_or_take"], "not held")

    def test_mistakes_are_told_in_one_line(self):
        Image.new("RGB", (50, 50)).save(self.dir / "p.png")
        q.write(self.dir / "m.glb", stand())
        ring = {"axis": "z", "at": [0, 0, 0], "radius": 9, "seen": [[1, 1]] * 3}
        for row, said in (({"picture": "p.png", "rings": {"a": ring}}, "five places"), ({"picture": "p.png", "ring": {}}, "knows no ring"), ({"rings": {}}, "'picture' is missing")):
            (self.dir / "marks.json").write_text(json.dumps(row))
            for main, args in ((sight.main, ["solve", str(self.dir / "marks.json"), "--out", str(self.dir / "eye")]), (sides.main, [str(self.dir / "m.glb"), str(self.dir / "s.png"), "--near", "lid"]), (touch.main, [str(self.dir / "none.glb")])):
                with mock.patch("sys.stdout", io.StringIO()) as out:
                    self.assertEqual(main(args), 1)
                answer = json.loads(out.getvalue())
                self.assertFalse(answer["ok"])
                if main is sight.main:
                    self.assertIn(said, answer["error"])

    def test_zoom_has_the_pixels_of_the_whole(self):
        Image.fromarray(np.where(np.arange(200)[None, :, None] < 130, 20, 90).astype("u1").repeat(150, 0).repeat(3, 2)).save(self.dir / "p.png")
        said = sight.zoom(self.dir / "p.png", (110, 30, 400, 90), 4, self.dir / "z.png")
        self.assertEqual(said["size"], (360, 240))
        with Image.open(self.dir / "z.png") as image:
            row = np.asarray(image.convert("L"), int)[50]
        self.assertAlmostEqual(np.abs(np.diff(row))[70:90].argmax() + 70, 80, delta=2)

    def test_wrong_marks_are_not_sure(self):
        row = {**self.seen(sight.Sight(28, 14, 0, 7, (0, 0, 60), (500, 600)), .5), "lens": "long"}
        row["rings"]["side"]["seen"] = [[x + 160, y - 120] for x, y in row["rings"]["side"]["seen"]]
        found = sight.solve(row, (1000, 1200))[1]
        self.assertFalse(found["sure"])
        self.assertEqual(len(found["residuals_px"]["rings.side"]), len(row["rings"]["side"]["seen"]))
        self.assertGreater(max(found["residuals_px"]["rings.side"]), 10)
        self.assertIn("pairs.lamps.right", found["residuals_px"])

    def test_second_ring_uses_a_known_mount_plane(self):
        cam = sight.Sight(35, 14, 0, 7, (0, 0, 60), (500, 600), 420)
        row = {**self.seen(cam, .3), "hint": {"yaw": 30}}
        row["rings"]["side"].update(at=[30, None, None], radius=None)
        _, found, _ = sight.solve(row, (1000, 1200))
        self.assertAlmostEqual(found["found"]["side.radius"]["mm"], 15, delta=.5)
        self.assertNotIn("side.radius", found["not_held_by_the_marks"])

    def test_picture_points_back_in_space(self):
        for far in (None, 400):
            cam = sight.Sight(33, 18, 3, 6, (0, 0, 40), (400, 500), far)
            points = np.array([(12, -8, 30), (-20, 14, 30)], float)
            self.assertTrue(np.allclose(cam.on_plane(cam.project(points)[0], (0, 0, 30), (0, 0, 1)), points))
            ball = lambda p: np.linalg.norm(p - (0, 0, 40), axis=-1) - 25
            hit = cam.on_surface([[400, 500], [5, 5]], ball, 60)
            self.assertAlmostEqual(np.linalg.norm(hit[0] - (0, 0, 40)), 25, places=4)
            self.assertGreater((hit[0] - (0, 0, 40)) @ cam.back, 0)
            self.assertTrue(np.isnan(hit[1]).all())
            again = sight.Sight.read(json.loads(json.dumps(cam.told())), (800, 1000))
            self.assertTrue(np.allclose(again.project(points)[0], cam.project(points)[0]))

    def test_command_line(self):
        cam = sight.Sight(28, 14, 0, 7, (0, 0, 60), (500, 600))
        Image.new("RGB", (1000, 1200)).save(self.dir / "p.png")
        (self.dir / "marks.json").write_text(json.dumps({**self.seen(cam, .3), "picture": "p.png", "lens": "long"}))
        run = lambda *a: json.loads(subprocess.run([sys.executable, str(ROOT / "tools/artpipe/workbench/sight.py"), *map(str, a)], capture_output=True, text=True, check=True).stdout)
        self.assertTrue(run("solve", self.dir / "marks.json", "--out", self.dir / "eye")["sure"])
        q.write(self.dir / "m.glb", stand())
        x, y = cam.project(np.array([10., -20., 5.]))[0]
        for how in (("--model", self.dir / "m.glb", "--part", "foot"), ("--plane", "0,-20,0", "0,-1,0")):
            where = run("lift", self.dir / "eye/views.json", f"{x},{y}", *how)["mm"][0]
            self.assertLess(np.abs(np.array(where) - (10, -20, 5)).max(), .6)


class Whole(Temp):
    def test_cubic_translation_uses_glb_tangents_and_key_spacing(self):
        block = q.block((20, 10, 8))
        part = assemble.part((block["points"], block["faces"]))
        source = self.dir / "linear.glb"
        assemble.write(source, {"block": part}, poses=[{"block": np.eye(4)}] * 2, seconds=2.)
        model = Model(source)
        origin = np.array(model.doc["nodes"][0]["translation"])
        linear = list(model.moments(3))
        np.testing.assert_allclose(linear[1][0][:3, 3], origin)
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), model.doc["bufferViews"]
        sampler = model.doc["animations"][0]["samplers"][0]
        sampler["interpolation"] = "CUBICSPLINE"
        keys = np.array([[0, 0, 0], origin, [.4, 0, 0], [-.4, 0, 0], origin, [0, 0, 0]], dtype="<f4")
        model.doc["accessors"][sampler["output"]].update(bufferView=buffer.append(keys.tobytes()), count=6)
        curved = self.dir / "cubic.glb"
        buffer.write(curved, model.doc)
        motion = np.array([world[0][:3, 3] for world in Model(curved).moments(3)])
        np.testing.assert_allclose(motion - origin, [[0, 0, 0], [.2, 0, 0], [0, 0, 0]], atol=1e-6)

    def test_sparse_positions_cannot_silently_be_read_as_dense(self):
        path = self.dir / "dense.glb"
        q.write(path, {"panel": q.block((20, 20, 4))})
        model = Model(path)
        self.assertAlmostEqual(model.parts["panel"][0][:, 0].max(), .01)
        index = model.doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        points = model.read(index)
        right = np.flatnonzero(points[:, 0] > 0).astype("u1")
        values = points[right].copy()
        values[:, 0] = .025
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), model.doc["bufferViews"]
        model.doc["accessors"][index]["max"][0] = .025
        model.doc["accessors"][index]["sparse"] = {
            "count": len(right), "indices": {"bufferView": buffer.append(right.tobytes()), "componentType": 5121},
            "values": {"bufferView": buffer.append(values.astype("<f4").tobytes())}}
        sparse = self.dir / "sparse.glb"
        buffer.write(sparse, model.doc)
        with self.assertRaisesRegex(ValueError, "sparse accessor"):
            touch.touch(sparse)

    def test_animation_exports_an_exact_mixed_axis_half_turn(self):
        block = q.block((20, 10, 8))
        part = assemble.part((block["points"], block["faces"]))
        end = np.eye(4)
        end[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
        path = self.dir / "half-turn.glb"
        assemble.write(path, {"block": part}, poses=[{"block": np.eye(4)}, {"block": end}])
        first, last = (sample[0][:3, :3] for sample in Model(path).moments(2))
        np.testing.assert_allclose(first, np.eye(3), atol=1e-6)
        wanted = (assemble.TO_GLTF @ end @ assemble.TO_GLTF.T)[:3, :3]
        np.testing.assert_allclose(last, wanted, atol=1e-6)

    def test_reflecting_a_part_preserves_the_contact_verdict(self):
        path = self.dir / "gap.glb"
        mirrored = self.dir / "mirrored.glb"
        q.write(path, {"root": q.block((100, 100, 100)), "tab": q.block((10, 10, 10), (56, 0, 0))})
        control = touch.touch(path, root="root")
        self.assertFalse(control["ok"])
        model = Model(path)
        model.doc["nodes"][0]["scale"] = [-1, 1, 1]
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(model.data), model.doc["bufferViews"]
        buffer.write(mirrored, model.doc)
        reflected = touch.touch(mirrored, root="root")
        self.assertFalse(reflected["ok"])
        self.assertEqual(reflected["free"][0]["part"], "tab")
        self.assertAlmostEqual(reflected["free"][0]["gap_mm"], 1., delta=.1)
        q.write(path, {"root": q.block((100, 100, 100)), "tab": q.block((10, 10, 10), (55, 0, 0))})
        self.assertTrue(touch.touch(path, root="root")["ok"])

    def test_loose_parts_are_found(self):
        parts = stand()
        q.write(self.dir / "m.glb", parts)
        said = touch.touch(self.dir / "m.glb")
        self.assertTrue(said["ok"], said)
        q.write(self.dir / "m.glb", {**parts, "hoop": q.placed(parts["hoop"], (0, 0, 2.8))})
        said = touch.touch(self.dir / "m.glb")
        self.assertEqual([f["part"] for f in said["free"]], ["hoop"])
        self.assertEqual(said["free"][0]["nearest"], "post")
        self.assertAlmostEqual(said["free"][0]["gap_mm"], .8, delta=.15)
        self.assertTrue(touch.touch(self.dir / "m.glb", gap=1)["ok"])

    def test_sheet_beside_the_picture(self):
        q.write(self.dir / "m.glb", stand())
        cam = sight.Sight(28, 14, 0, 4, (0, 0, 60), (300, 350), 500)
        _, own = sides.Scene(self.dir / "m.glb").seen(cam, (600, 700), 1)
        Image.fromarray(np.dstack([np.full((700, 600, 3), 90, "u1"), 255 * (own >= 0).astype("u1")])).save(self.dir / "p.png")
        (self.dir / "views.json").write_text(json.dumps({"views": [{"name": "p", "image": "p.png", **cam.told()}]}))
        said = sides.sheet(self.dir / "m.glb", self.dir / "s.png", self.dir / "views.json", px=120)
        self.assertGreater(said["outline_shared"], .99)
        self.assertEqual(said["colour_in_picture"]["foot"], "#5a5a5a")
        first_sheet = (self.dir / "s.png").read_bytes()
        thick = {**stand(), "post": q.turned([(0, 9), (15, 9), (15, 60), (0, 62)], 24)}
        q.write(self.dir / "m.glb", thick)
        with self.assertRaisesRegex(ValueError, "already exists"):
            sides.sheet(self.dir / "m.glb", self.dir / "s.png", self.dir / "views.json", px=120)
        self.assertEqual((self.dir / "s.png").read_bytes(), first_sheet)
        self.assertLess(sides.sheet(self.dir / "m.glb", self.dir / "s2.png", self.dir / "views.json", px=120)["outline_shared"], .93)
        with Image.open(self.dir / "s2.png") as image:
            self.assertEqual(image.width, 600)
            self.assertTrue(400 < image.height <= 420)
        sides.sheet(self.dir / "m.glb", self.dir / "crop.png", self.dir / "views.json", px=120, crop=(250, 280, 350, 360))
        with Image.open(self.dir / "crop.png") as image:
            self.assertEqual(image.size, (600, 160))
        with self.assertRaisesRegex(ValueError, "inside the reference"):
            sides.sheet(self.dir / "m.glb", self.dir / "crop.png", self.dir / "views.json", crop=(0, 0, 601, 100))
        with self.assertRaisesRegex(ValueError, "no part"):
            sides.sheet(self.dir / "m.glb", self.dir / "s.png", near="lid")

    def test_opaque_comparison_skips_outline_and_adds_multiple_closeups(self):
        q.write(self.dir / "m.glb", stand())
        camera = sight.Sight(28, 14, 0, 4, (0, 0, 60), (300, 350), 500)
        Image.new("RGBA", (600, 700), (125, 125, 125, 255)).save(self.dir / "opaque.png")
        views = self.dir / "views.json"
        views.write_text(json.dumps({"views": [{"image": "opaque.png", **camera.told()}]}))
        base = self.dir / "base.png"
        result = sides.sheet(self.dir / "m.glb", base, views, px=120)
        self.assertNotIn("outline_shared", result)
        self.assertIn("art route cutout", result["outline_note"])
        close = self.dir / "close.png"
        with mock.patch("sys.stdout", io.StringIO()):
            code = sides.main([str(self.dir / "m.glb"), str(close), "--views", str(views),
                               "--px", "120", "--close", "foot,post", "--close", "hoop"])
        self.assertEqual(code, 0)
        with Image.open(base) as overview, Image.open(close) as sheet:
            self.assertEqual(sheet.height - overview.height, 120)
            self.assertGreater(np.asarray(sheet)[-120:, 120:240].std(), 5)

    def test_dressed_preview_applies_linear_base_color_factors(self):
        folder = self.dir / "maps"
        folder.mkdir()
        Image.new("RGB", (4, 4), (140, 140, 140)).save(folder / "color.png")
        Image.new("RGB", (4, 4), (255, 150, 0)).save(folder / "orm.png")
        Image.new("RGB", (4, 4), (128, 128, 255)).save(folder / "normal.png")
        camera = sight.Sight(0, 0, 0, 3, (0, 0, 0), (48, 48))
        for tint, channel in (("#e06030", 0), ("#30e060", 1)):
            with self.subTest(tint=tint):
                path = self.dir / "tinted.glb"
                q.write(path, {"panel": q.block((20, 4, 20))},
                        {"panel": {"maps": str(folder), "color": tint, "metal": 0}})
                scene = sides.Scene(path)
                scene.dress(path)
                image, own = scene.seen(camera, (96, 96), 1)
                self.assertGreaterEqual(own[48, 48], 0)
                center = image[48, 48].astype(int)
                self.assertEqual(center.argmax(), channel)
                self.assertGreater(center.max() - center.min(), 45)

    def test_dressed_gloss_uses_the_baked_metal_and_roughness(self):
        camera = sight.Sight(0, 15, 0, 4, (0, 0, 25), (150, 150))
        peaks = []
        for label, rough, metal in (("gloss", .08, 1), ("matte", .95, 1), ("paint", .08, 0)):
            texture = strips.Strips(128, {"body": (90, 90)})
            texture.fill("body", "#606060", rough=rough, metal=metal, cloud=0)
            texture.save(self.dir / label)
            profile = [(15 * np.sin(t), 25 - 15 * np.cos(t)) for t in np.linspace(0, np.pi, 31)]
            body = q.turned(profile, 64, strip=texture["body"])
            path = self.dir / f"{label}.glb"
            q.write(path, {"body": body}, {"body": {"maps": str(self.dir / label)}})
            scene = sides.Scene(path)
            scene.dress(path)
            image, owner = scene.seen(camera, (300, 300), 1)
            peaks.append(int(image[owner >= 0].max()))
        self.assertGreater(peaks[0], max(peaks[1:]) + 8, peaks)

    @unittest.skipUnless(ROOMS, "needs bubblewrap")
    def test_finish_preserves_authored_names_and_their_geometry(self):
        try:
            closed.blender()
        except (ValueError, OSError) as error:
            self.skipTest(str(error))
        names = ["peg", "peg.001", "seat.oak", "beam " + "extension " * 8 + "left"]
        centres = dict(zip(names, [-30, -10, 10, 30]))
        model = self.dir / "names.glb"
        q.write(model, {name: q.block((6, 6, 6), (x, 0, 0)) for name, x in centres.items()})
        (self.dir / "names.json").write_text(json.dumps(names))
        shutil.copyfile(closed.INSIDE / "finishing.py", self.dir / "finishing.py")
        script = self.dir / "roundtrip.py"
        script.write_text('''import json
import bpy
import finishing
from pathlib import Path

bpy.ops.wm.read_factory_settings(use_empty=True)
expected = set(json.loads(Path("/work/names.json").read_text()))
low = finishing.load("/work/names.glb", "_low")
high = finishing.load("/work/names.glb", "_high")
assert set(low) == expected, list(low)
assert set(high) == expected, list(high)
for body in high.values():
    bpy.data.objects.remove(body)
finishing.export(low, False)
''')
        result = closed.run("blender", script, self.dir, threads=1)
        self.assertTrue(result["ok"], result)
        parts = Model(self.dir / "model.glb").parts
        self.assertEqual(set(parts), set(names))
        for name, x in centres.items():
            self.assertAlmostEqual(parts[name][0][:, 0].mean() * 1000, x, places=3)

    @unittest.skipUnless(ROOMS, "needs bubblewrap")
    def test_unwrap_can_preserve_a_thin_closed_wall(self):
        try:
            closed.blender()
        except (ValueError, OSError) as error:
            self.skipTest(str(error))
        ring = q.turned([(6, 0), (6.0015, 0), (6.0015, 10), (6, 10)], 32, ring=True)
        source = self.dir / "source.glb"
        q.write(source, {"liner": ring})
        output = self.dir / "unwrapped"
        report = finish.finish({"parts": {"*": {"kind": "metal"}}, "bake": False,
                                "preserve_geometry": True}, source, source, output, threads=1)
        self.assertEqual((report["open_edges"], report["triangles"]), (0, len(q.triangles(ring))))
        points, faces = Model(output / "model.glb").parts["liner"]
        exported = q.taken(sight.from_glb(points), faces)
        source_points, source_faces = Model(source).parts["liner"]
        original = q.taken(sight.from_glb(source_points), source_faces)
        self.assertEqual(q.faults(exported), {})
        self.assertAlmostEqual(volume(exported), volume(original), delta=.012)

    @unittest.skipUnless(ROOMS, "needs bubblewrap")
    def test_unwrap_can_keep_the_shading_of_the_file(self):
        try:
            closed.blender()
        except (ValueError, OSError) as error:
            self.skipTest(str(error))
        block = q.block((20, 10, 4))
        points, faces = np.asarray(block["points"]), q.triangles(block)
        tilted = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        tilted = tilted / np.linalg.norm(tilted, axis=1)[:, None] + (.3, .2, .1)
        tilted /= np.linalg.norm(tilted, axis=1)[:, None]
        source = self.dir / "source.glb"
        assemble.write(source, {"tile": assemble.part((points, faces), normals=np.repeat(tilted[:, None], 3, 1))})
        for keep in (False, True):
            output = self.dir / f"kept_{keep}"
            finish.finish({"parts": {"*": {"kind": "metal"}}, "bake": False, "preserve_geometry": True, "preserve_normals": keep},
                          source, source, output, threads=1)
            given, got = (np.vstack([model.read(p["attributes"]["NORMAL"]) for m in model.doc["meshes"] for p in m["primitives"]])
                          for model in (Model(source), Model(output / "model.glb")))
            apart = np.linalg.norm(given[:, None] - got[None], axis=2).min(1).max()
            self.assertEqual(bool(apart < .01), keep)

    @unittest.skipUnless(ROOMS, "needs bubblewrap")
    def test_preserved_parts_keep_their_shading(self):
        try:
            closed.blender()
        except (ValueError, OSError) as error:
            self.skipTest(str(error))
        # A thin curved plate: the joined rim has smooth and hard neighbours at every point.
        turn = np.linspace(0, 2 * np.pi, 41)[:-1]
        rim = np.stack([3 * np.cos(turn), 3 * np.sin(turn), -.18 * np.cos(turn) ** 2], 1)
        i, n = np.arange(40), np.roll(np.arange(40), -1)
        fan = np.stack([np.zeros(38, int), np.arange(1, 39), np.arange(2, 40)], 1)
        faces = np.vstack((np.stack([i, n, n + 40], 1), np.stack([i, n + 40, i + 40], 1), fan + 40, fan[:, ::-1]))
        source, output = self.dir / "source.glb", self.dir / "out"
        assemble.write(source, {"plate": assemble.part((np.vstack((rim, rim + (0, 0, .02))), faces))})
        finish.finish({"parts": {"*": {"kind": "metal"}}, "bake": False, "preserve_geometry": True}, source, source, output, threads=1)

        def shading(path):
            model = Model(path)
            part = model.doc["meshes"][0]["primitives"][0]
            points, normal = (np.asarray(model.read(part["attributes"][k])) for k in ("POSITION", "NORMAL"))
            faces = np.asarray(model.read(part["indices"]), int).reshape(-1, 3)
            flat = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
            flat /= np.linalg.norm(flat, axis=1)[:, None]
            return np.sort((normal[faces] * flat[:, None]).sum(-1).reshape(-1))

        np.testing.assert_allclose(shading(output / "model.glb"), shading(source), atol=.01)


    @unittest.skipUnless(ROOMS, "needs bubblewrap")
    def test_slivers_do_not_take_the_whole_texture(self):
        try:
            closed.blender()
        except (ValueError, OSError) as error:
            self.skipTest(str(error))
        block = q.block((20, 10, 4))
        points, faces = np.asarray(block["points"], float), q.triangles(block)
        rows = []
        for way in np.random.default_rng(3).normal(size=(60, 3)):
            way, side = way / np.linalg.norm(way), np.cross(way, (.3, .5, .8))
            rows += [way * 9, way * 9 + 4 * side, way * 9 + .05 * side + 5e-5 * np.cross(way, side)]
        source, output = self.dir / "source.glb", self.dir / "out"
        assemble.write(source, {"tile": assemble.part((np.vstack((points, rows)), np.vstack((faces, len(points) + np.arange(180).reshape(-1, 3)))))})
        finish.finish({"parts": {"*": {"kind": "metal"}}, "bake": False, "preserve_geometry": True}, source, source, output, threads=1)
        model, share = Model(output / "model.glb"), 0
        for p in (p for m in model.doc["meshes"] for p in m["primitives"]):
            uv = model.read(p["attributes"]["TEXCOORD_0"])[np.asarray(model.read(p["indices"]), int).reshape(-1, 3)]
            a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
            share += np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2
        self.assertGreater(share, .2)

    @unittest.skipUnless(ROOMS, "needs bubblewrap")
    def test_painted_strips_go_through_the_finish(self):
        """Own maps and named surfaces end in one texture, shaded where parts meet, and the sheet shows the colours."""
        try:
            closed.blender()
        except (ValueError, OSError) as e:
            self.skipTest(str(e))
        s = strips.Strips(256, {"a": (240, 100)})
        s.fill("a", "#c02020", cloud=0)
        s.marks("a", lambda d, w, h: d.rectangle([0, 0, w, h // 2], fill=255), height=1, color="#2020c0")
        s.save(self.dir / "maps")
        parts = {"floor": q.block((100, 100, 4), (0, 0, -2)), "post": q.turned([(0, 0), (12, 0), (12, 60), (0, 60)], 32, strip=s["a"])}
        q.write(self.dir / "m.glb", parts, {"post": {"maps": str(self.dir / "maps")}})
        done = finish.finish({"parts": {"post": {"kind": "own"}, "floor": {"kind": "paint", "color": "#808080", "wear": 0, "dirt": 0}},
                              "size": 512, "samples": 2, "separate_materials": True},
                             self.dir / "m.glb", self.dir / "m.glb", self.dir / "done", threads=1)
        self.assertEqual((done["parts"], done["open_edges"]), (2, 0))
        doc = Model(self.dir / "done/model.glb").doc
        materials = doc["materials"]
        self.assertEqual({m["name"] for m in materials}, {"baked_floor", "baked_post"})
        self.assertEqual(len(doc["images"]), 3)
        self.assertEqual(len({doc["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"] for m in materials}), 1)
        cam = sight.Sight(20, 15, 0, 5, (0, 0, 25), (300, 250), 600)
        scene = sides.Scene(self.dir / "done/model.glb")
        scene.dress(self.dir / "done/model.glb")
        image, own = scene.seen(cam, (600, 500), 1)
        row = lambda z: image[tuple(np.round(cam.project(np.array([12 * np.sin(np.radians(20)), -12 * np.cos(np.radians(20)), z]))[0]).astype(int)[::-1])].astype(int)
        self.assertEqual((row(10).argmax(), row(50).argmax()), (2, 0))          # the profile runs down the strip: the foot is its upper, blue half
        floor = lambda x: image[tuple(np.round(cam.project(np.array([x, -14 if x < 5 else -40, 0.]))[0]).astype(int)[::-1])].astype(int).sum()
        self.assertLess(floor(0), .93 * floor(40))
        with self.assertRaisesRegex(ValueError, "own needs"):
            q.write(self.dir / "m.glb", parts)
            finish.finish({"parts": {"*": {"kind": "own"}}, "size": 128}, self.dir / "m.glb", self.dir / "m.glb", self.dir / "bad", threads=1)

    def test_the_example_of_the_guide_runs(self):
        guide = (ROOT / "docs/dev/3D-BUILDERS.md").read_text()
        _, heading, example = guide.partition("### Scripted example with two mesh resolutions\n")
        self.assertTrue(heading, "The builder guide must show a scripted mesh pair")
        _, opening, example = example.partition("```python\n")
        code, closing, _ = example.partition("```")
        self.assertTrue(opening and closing, "The scripted example must be a Python code block")
        done = subprocess.run([sys.executable, "-c", code], cwd=self.dir, capture_output=True, text=True,
                              env={**os.environ, "WORKBENCH": str(ROOT / "tools/artpipe/workbench")})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("open_edges", done.stdout)
        plan = {"remove": [{"part": "back_plate", "move_mm": [0, 24, 0]}], "leave": ["bay_shell"]}
        for name in ("low.glb", "high.glb"):
            result = apart_check.check(self.dir / name, plan)
            self.assertEqual(result["status"], "pass", result)
        self.assertEqual(set(Model(self.dir / "low.glb").parts), set(Model(self.dir / "high.glb").parts))
        self.assertTrue(touch.touch(self.dir / "low.glb", gap=.2)["ok"])

    def test_eased_corners(self):
        square = [(0, 0), (10, 0), (10, 10), (0, 10)]
        area = lambda o: abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(o, o[1:] + o[:1]))) / 2
        self.assertEqual(len(q.eased(square, 1, 1, closed=True)), 8)
        self.assertAlmostEqual(area(q.eased(square, 1, 1, closed=True)), 98, places=6)
        self.assertTrue(98 < area(q.eased(square, 1, 8, closed=True)) < 100)
        self.assertEqual(len(q.eased(square, 1, 4)), 2 + 2 * 5)           # both points on the axis stay
        self.assertEqual(q.faults(q.turned(q.eased(square, 1, 4), 24)), {})


if __name__ == "__main__":
    unittest.main()
