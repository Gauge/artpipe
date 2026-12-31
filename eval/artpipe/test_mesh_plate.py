"""Plates planted under and behind a subject, bases that belong to it, and the retry that answers a plate."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import mesh_plate
import mesh_subject
import spatial

QUADS = np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])


def box(size, centre):
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * size + centre
    return corners, np.concatenate([QUADS[:, [0, 1, 2]], QUADS[:, [0, 2, 3]]])


def lathe(profile, parts=24):
    """Surface of revolution around Y from (radius, height) pairs."""
    turn = np.linspace(0, 2 * np.pi, parts, endpoint=False)
    points = np.array([[r * np.cos(t), y, r * np.sin(t)] for r, y in profile for t in turn])
    faces = []
    for ring in range(len(profile) - 1):
        for i in range(parts):
            a, b = ring * parts + i, ring * parts + (i + 1) % parts
            faces += [[a, a + parts, b], [b, a + parts, b + parts]]
    return points, np.array(faces)


def join(*meshes):
    points, faces, base = [], [], 0
    for p, f in meshes:
        points.append(p)
        faces.append(f + base)
        base += len(p)
    return np.concatenate(points), np.concatenate(faces)


VASE = lathe([(.02, .0), (.2, .02), (.28, .2), (.2, .45), (.08, .55), (.12, .7), (.02, .7)])
FLOOR = box((1.2, .03, 1.2), (0, -.015, 0))
WALL = box((1.2, 1.2, .03), (0, .4, -.4))
PLINTH = lathe([(.02, -.06), (.42, -.06), (.42, 0), (.02, 0)])


def save(path, mesh):
    points, faces = mesh
    buffer = spatial.GLBuffer()
    views = buffer.append(points.astype("<f4").tobytes(), 34962), buffer.append(faces.astype("<u4").tobytes(), 34963)
    buffer.write(path, {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [{"bufferView": views[0], "componentType": 5126, "count": len(points), "type": "VEC3",
                       "min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()},
                      {"bufferView": views[1], "componentType": 5125, "count": faces.size, "type": "SCALAR"}]})
    return path


def outline(mesh, azimuth=30, elevation=20):
    """The cutout a picture of this mesh would give."""
    points, _ = mesh_plate.sample(*mesh)
    a, e = np.radians([azimuth, elevation])
    flat = np.stack([points @ [np.cos(a), 0, -np.sin(a)],
                     points @ [np.sin(a) * np.sin(e), -np.cos(e), np.cos(a) * np.sin(e)]], axis=1)
    return mesh_plate._cover(flat)


class Scratch(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(exist_ok=True, parents=True)
        temp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class PlateTests(Scratch):
    def test_front_outline_scores_the_top_in_the_same_frame(self):
        mask = np.zeros((120, 100), bool)
        mask[10:110, 25:75] = True
        points, faces = box((1, 2, 1), (0, 0, 0))
        self.assertEqual(mesh_plate.front_outline(points, faces, mask),
                         {"front_iou": 1., "top_fifth_iou": 1.})
        mask[10:30, 25:50] = False
        scores = mesh_plate.front_outline(points, faces, mask)
        self.assertAlmostEqual(scores["front_iou"], .9, delta=.01)
        self.assertAlmostEqual(scores["top_fifth_iou"], .5, delta=.02)


    def look(self, mesh, picture):
        return mesh_plate.inspect(save(self.root / "m.glb", mesh), outline(picture))

    def test_a_floor_or_a_wall_the_picture_lacks_is_found(self):
        for name, plate in (("floor", FLOOR), ("wall", WALL)):
            with self.subTest(name):
                report = self.look(join(VASE, plate), VASE)
                self.assertEqual((report["found"], report.get("explained")), (True, False), report)

    def test_a_base_in_the_picture_is_kept(self):
        for name, plate in (("plinth", PLINTH), ("tray", FLOOR)):
            with self.subTest(name):
                whole = join(VASE, plate)
                report = self.look(whole, whole)
                self.assertTrue(not report["found"] or report["explained"], report)

    def test_a_bare_sheet_is_no_model_of_a_vase(self):
        sheet = box((1, 1, .02), (0, 0, 0))
        self.assertFalse(self.look(sheet, VASE)["explained"])
        self.assertTrue(self.look(sheet, box((1, 1, .02), (0, 0, 0)))["explained"])

    def test_things_without_a_plate_pass(self):
        for name, mesh in (("vase", VASE), ("box", box((1, .6, .5), (0, 0, 0))), ("book", box((1, .1, .7), (0, 0, 0)))):
            with self.subTest(name):
                self.assertFalse(self.look(mesh, mesh)["found"])


class SubjectTests(unittest.TestCase):
    def setUp(self):
        image = Image.new("RGB", (400, 400), (90, 90, 92))
        draw = ImageDraw.Draw(image)
        draw.ellipse((120, 120, 240, 240), fill=(230, 220, 200))
        draw.line((238, 180, 350, 300), fill=(230, 220, 200), width=5)
        self.rgb = np.asarray(image)
        self.true = np.abs(self.rgb.astype(int) - [90, 90, 92]).max(axis=2) > 20

    def test_a_cord_the_model_left_out_comes_back(self):
        mask = np.asarray(self.true, np.float32).copy()
        mask[:, 246:] = 0
        clean, notes = mesh_subject.clean(self.rgb, mask)
        self.assertIn("thin_parts_added", notes)
        self.assertGreater((clean > .5)[self.true].mean(), .98)

    def test_strict_takes_the_paper_out_and_the_first_cutout_does_not_guess(self):
        mask = np.zeros(self.true.shape, np.float32)
        mask[80:330, 80:370] = 1
        clean, notes = mesh_subject.clean(self.rgb, mask, strict=True)
        self.assertIn("ground_removed", notes)
        self.assertGreater(((clean > .5) == self.true).mean(), .99)
        self.assertNotIn("ground_removed", mesh_subject.clean(self.rgb, mask)[1])

    def test_the_first_picture_keeps_its_pixels_and_the_second_fills_the_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "s.png"
            mesh_subject.write(path, self.rgb, self.true.astype(np.float32))
            with Image.open(path) as image:
                np.testing.assert_array_equal(np.asarray(image)[..., :3], self.rgb)
                np.testing.assert_array_equal(np.asarray(image)[..., 3] > 0, self.true)
            share = mesh_subject.write(path, self.rgb, self.true.astype(np.float32), soften=True)
            with Image.open(path) as image:
                self.assertEqual(image.size, (1024, 1024))
                left, top, right, bottom = image.getchannel("A").point(lambda a: 255 * (a > 128)).getbbox()
        self.assertGreater(max(right - left, bottom - top), 1010)
        self.assertLess(share, .7)


class RetryTests(Scratch):
    def run_mesh(self, meshes, *, opaque=True, flat=False, batch_size=1):
        source = self.root / "in.png"
        shape = np.asarray(Image.fromarray(outline(VASE).astype(np.uint8) * 255).resize((256, 256)))
        shape = np.pad(shape, 64) > 128
        rgb = np.where(shape[..., None], [200, 60, 40], [90, 90, 92]).astype(np.uint8)
        alpha = np.where(shape, 255, 0).astype(np.uint8)
        Image.fromarray(rgb if opaque else np.dstack([rgb, alpha])).save(source)
        dest = self.root / "out"
        dest.mkdir()
        left, seeds, count = list(meshes), [], 0

        def render(graph):
            nonlocal count
            count += 1
            types = {n["class_type"]: n["inputs"] for n in graph.values()}
            if "SaveImage" in types:
                path = dest / f"pass-{count:02d}.png"
                Image.fromarray(np.dstack([rgb, alpha])).save(path)
                return path
            seeds.append(next(n["inputs"]["seed"] for n in graph.values() if n["class_type"] == "KSampler"
                              and n["inputs"]["steps"] == 20))
            path = dest / f"pass-{count:02d}.glb"
            return save(path, left.pop(0))

        def blender(folder, script):
            (folder / "surface.glb").write_bytes((folder / "decoded.glb").read_bytes())
            triangles = spatial.glb_info(folder / "surface.glb")["accessors"][1]["count"] // 3
            stage = {"stage": "reduce", "triangles": triangles, "ok": True, "codes": []}
            stage["top_patch"] = {"flat": flat and folder == dest}
            spatial.write_json(folder / "stages.json", [stage])

        with mock.patch.object(spatial, "run_blender", side_effect=blender), \
                mock.patch("mesh_quality.quality_codes", return_value=[]):
            out = spatial.spatial({"kind": "mesh", "input": "x", "material": "clay", "seed": 5,
                                   "batch_size": batch_size}, dest,
                                  lambda value: source, render)
        self.assertFalse(left)
        self.assertEqual(out, dest / "pass-01.glb")
        return json.loads((dest / "mesh.json").read_text()), dest, seeds

    def test_flat_top_warns_without_rejecting_the_clay(self):
        report, dest, seeds = self.run_mesh([VASE, VASE], flat=True, batch_size=2)
        self.assertEqual(seeds, [5, 6])
        second = json.loads((dest / "batch/0002/mesh.json").read_text())
        self.assertEqual(second["warnings"], [])
        self.assertEqual(report["outline"], second["outline"])
        self.assertTrue(report["top_patch"]["flat"])
        self.assertGreater(report["outline"]["front_iou"], 0)
        self.assertIn("the top of the head is cut flat, try another seed", spatial.mesh_warnings(dest)[0])

    def test_a_plate_is_answered_with_another_cutout_and_seed(self):
        report, dest, seeds = self.run_mesh([join(VASE, FLOOR), VASE])
        self.assertEqual(report["kept_try"], 2)
        self.assertEqual([r["picture"] for r in report["tries"]], ["subject.png", "subject-2.png"])
        self.assertEqual(len(set(seeds)), 2)
        self.assertEqual(spatial.mesh_warnings(dest), [])
        self.assertTrue((dest / "tries/1/decoded.glb").is_file())
        self.assertFalse(mesh_plate.inspect(dest / "pass-01.glb")["found"])

    def test_the_retry_builds_from_tone_and_paints_from_the_sharp_picture(self):
        _, dest, _ = self.run_mesh([join(VASE, FLOOR), VASE])
        graph = spatial.trellis({"kind": "mesh", "seed": 5}, dest / "subject-2.png", dest / "pass-01.glb", dest / "subject.png")
        images = {k: Path(n["inputs"]["image"]).name for k, n in graph.items() if n["class_type"] == "LoadImage"}
        def picture(link):
            node = graph[link[0]]
            return images.get(link[0]) or picture(node["inputs"].get("images") or node["inputs"].get("image")
                                                  or node["inputs"]["positive"])
        by = {n["class_type"]: n["inputs"] for n in graph.values()}
        self.assertEqual(picture(by["Trellis2ShapeStage"]["positive"]), "subject-2.png")
        self.assertEqual(picture(by["Trellis2TextureStage"]["positive"]), "subject.png")

    def test_softening_turns_hatching_into_tone_and_keeps_the_outline(self):
        hatch = np.zeros((300, 300, 3), np.uint8)
        hatch[:, ::4] = hatch[:, 1::4] = 255
        alpha = np.zeros((300, 300), np.float32)
        alpha[50:250, 50:250] = 1
        spread = []
        for soften in (False, True):
            mesh_subject.write(self.root / "s.png", hatch, alpha, soften=soften)
            with Image.open(self.root / "s.png") as image:
                out = np.asarray(image)
            out = out[out[..., 3] > 128]
            spread.append(out[:, 0].std())
        self.assertLess(spread[1], spread[0] / 4)

    def test_a_full_sheet_has_no_outline_measurements(self):
        sheet = {"found": True, "sheet": True, "explained": False}
        with mock.patch.object(mesh_plate, "inspect", return_value=sheet):
            report, dest, seeds = self.run_mesh([VASE] * spatial.PLATE_TRIES)
        self.assertEqual(report["kept_try"], 1)
        self.assertIn("MESH_BASE_PLATE", spatial.mesh_warnings(dest)[0])

    def test_a_plate_that_stays_is_reported(self):
        report, dest, seeds = self.run_mesh([join(VASE, FLOOR)] * 3)
        self.assertEqual(len(set(seeds)), 3)
        self.assertIn("MESH_BASE_PLATE", spatial.mesh_warnings(dest)[0])
        self.assertTrue(report["ok"])

    def test_a_clean_mesh_is_decoded_once(self):
        for opaque in (True, False):
            with self.subTest(opaque=opaque):
                report, dest, seeds = self.run_mesh([VASE], opaque=opaque)
                self.assertEqual((seeds, report["kept_try"], (dest / "tries").exists()), ([5], 1, False))
                self.assertEqual((dest / "subject.png").exists(), opaque)
                self.setUp()


if __name__ == "__main__":
    unittest.main()
