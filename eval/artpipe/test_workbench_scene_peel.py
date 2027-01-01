"""Rebuild named and truly welded scene fixtures with touching objects."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from spatial import GLBuffer  # noqa: E402
from workbench.part_edit_scene import EditScene  # noqa: E402
from workbench.scene_peel import main, model, named_objects, extract  # noqa: E402
from workbench.sight import to_glb  # noqa: E402
from workbench.verify_edit import check  # noqa: E402

OBJECTS = ["bench", "box", "stack", "lamp"]
COLOURS = [(138, 150, 133), (102, 62, 36), (174, 91, 56), (77, 100, 176), (194, 160, 59)]
DIRECTIONS = [
    ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
    ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
    ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
]


def fixture(folder, *, welded):
    """A bench supports a box, stack and lamp, against a floor and back wall."""
    names = ["background", *OBJECTS]
    cells = {}

    def block(owner, xs, ys, zs):
        for x in xs:
            for y in ys:
                for z in zs:
                    cell = (x, y, z)
                    if cell in cells:
                        raise ValueError("fixture cells must touch at boundaries only")
                    cells[cell] = owner

    block("background", range(9), range(6), [0])
    block("background", range(9), [4], range(1, 5))
    block("bench", range(2, 7), range(1, 4), [1])
    block("box", range(2, 4), range(1, 4) if welded else range(2, 4), range(2, 4))
    block("stack", range(4, 6), range(2, 4), range(2, 4) if welded else [2])
    block("lamp", [6], [2], range(2, 6))
    faces = {name: [] for name in names}
    for cell, owner in cells.items():
        xyz = np.array(cell)
        for step, corners in DIRECTIONS:
            neighbour = cells.get(tuple(xyz + step))
            if neighbour == owner or (welded and neighbour):
                continue
            quad = xyz + np.array(corners) - [4, 2, 1]
            faces[owner].extend((quad[[0, 1, 2]], quad[[0, 2, 3]]))

    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}],
           "nodes": [], "meshes": [], "accessors": [], "materials": [], "textures": [], "images": []}
    data = GLBuffer()

    def accessor(values, kind, component):
        doc["accessors"].append({"bufferView": data.append(values.tobytes()), "componentType": component,
                                 "count": len(values), "type": kind})
        return len(doc["accessors"]) - 1

    def mesh(name, triangles, colour, offset=None):
        image = io.BytesIO()
        Image.new("RGB", (2, 2), colour).save(image, format="PNG")
        i = len(doc["images"])
        doc["images"].append({"bufferView": data.append(image.getvalue()), "mimeType": "image/png"})
        doc["textures"].append({"source": i})
        doc["materials"].append({"pbrMetallicRoughness": {"baseColorTexture": {"index": i}}})
        vertices, inverse = np.unique(np.asarray(triangles).reshape(-1, 3), axis=0, return_inverse=True)
        points = vertices * [20., 18., 16.]
        uv = ((vertices[:, :2] % 5) / 4).astype("<f4")
        if offset is None:
            offset = np.zeros(3)
        pos = accessor(to_glb(points - offset).astype("<f4"), "VEC3", 5126)
        tex = accessor(uv, "VEC2", 5126)
        idx = accessor(inverse.astype("<u4"), "SCALAR", 5125)
        doc["meshes"].append({"primitives": [{"mode": 4, "material": i, "indices": idx,
                                              "attributes": {"POSITION": pos, "TEXCOORD_0": tex}}]})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append({"mesh": i, "name": name, "translation": to_glb(offset).tolist()})

    marks = []
    if welded:
        combined = []
        for name in names:
            marks.append({"object": name, "triangles": [
                {"node": "fused", "first": len(combined), "count": len(faces[name])}]})
            combined.extend(faces[name])
        mesh("fused", combined, COLOURS[0])
    else:
        for i, name in enumerate(names):
            label = "set_shell" if name == "background" else name
            mesh(label, faces[name], COLOURS[i], np.array([20., -18., 16.]) * i)
    path = folder / ("welded.glb" if welded else "named.glb")
    data.write(path, doc)
    return path, marks


VIEWS = {"views": [
    {"name": "front", "yaw": 0, "pitch": 0, "size": [235, 167], "scale": 1100, "centre": [0, .03]},
    {"name": "diagonal", "yaw": 42, "pitch": 20, "size": [260, 210], "scale": 1100, "centre": [0, .03]},
    {"name": "overhead", "yaw": 0, "pitch": 90, "size": [250, 188], "scale": 1100, "centre": [0, 0]},
]}


class ScenePeel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = self.folder = Path(temp.name)

    def command(self, out="parts", expected="pass", **order):
        path = self.folder / "order.json"
        path.write_text(json.dumps({"version": 1, "out": out, **order}))
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main([str(path)])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], expected, report)
        self.assertEqual(code, {"pass": 0, "fail": 1, "not checked": 2}[expected])
        return report

    def test_extracted_object_keeps_metre_scale_under_an_import_transform(self):
        source, _ = fixture(self.folder, welded=False)
        original = EditScene(source)
        root = len(original.nodes)
        original.nodes.append({"children": original.doc["scenes"][0]["nodes"], "scale": [.001] * 3,
                               "rotation": [2 ** -.5, 0, 0, 2 ** -.5]})
        original.doc["scenes"][0]["nodes"] = [root]
        scaled = self.folder / "imported.glb"
        original.write(scaled)
        scene, nodes = model(scaled)
        part, _ = named_objects(scene, nodes, ["box"])
        piece = self.folder / "box.glb"
        extract(scaled, part, piece)
        extracted = EditScene(piece)
        expected = scene.geometry(nodes["box"])[0].points
        actual = extracted.geometry(extracted.find("box"))[0].points
        np.testing.assert_allclose(np.ptp(actual, axis=(0, 1)), np.ptp(expected, axis=(0, 1)), atol=1e-7)

    def verify_extraction(self, welded):
        source, marks = fixture(self.folder, welded=welded)
        original = source.read_bytes()
        args = {"source": source.name, "objects": OBJECTS, "cameras": VIEWS["views"]}
        if welded:
            args["marks"] = marks
            del args["objects"]
        report = self.command(**args)
        extracted = self.folder / "parts"
        self.assertTrue((extracted / report["background"]).is_file())
        recipe = json.loads((extracted / "recipe.json").read_text())
        self.assertEqual([x["id"] for x in recipe["assets"]], [*OBJECTS, "background"])
        self.assertEqual(len(report["reveals"]), 4)
        self.assertEqual(check(extracted / "verify.json")["status"], "pass")
        views = json.loads((extracted / "camera-check.json").read_text())["views"]
        self.assertTrue(all(row["status"] == "pass" and row["compared_pixels"] > 0 for row in views))
        proposals = []
        unbacked = []
        for reveal in report["reveals"]:
            revealed = json.loads((extracted / reveal["file"]).read_text())
            proposals.extend(revealed["targets"])
            unbacked.extend(v["unbacked"] for v in revealed["views"])
        self.assertTrue(any(target["regions"] for target in proposals))
        self.assertTrue(any(any(v["revealed"] for v in target["views"]) for target in proposals))
        self.assertTrue(any(any(v["occluded"] for v in target["views"]) for target in proposals))
        self.assertTrue(any(unbacked))
        self.assertEqual(any(target["boundary_edges_mm"] for target in proposals), welded)
        for target in proposals:
            self.assertTrue((extracted / target["file"]).is_file())
            for region in target["regions"]:
                self.assertNotIn("allow", region)
                self.assertNotIn("shape", region)
                self.assertTrue(all(r["node"] == region["part"] for r in region["triangles"]))
            identity = extracted / "identity.json"
            identity.write_text(json.dumps({
                "version": 1, "before": target["file"], "after": target["file"],
                "parts": [{"id": n, "before": [n], "after": [n]} for n in target["nodes"]],
                "regions": target["regions"],
            }))
            self.assertEqual(check(identity)["status"], "pass")
        self.command(recipe="parts/recipe.json", out="again.glb")
        self.assertEqual((self.folder / "again.glb").read_bytes(), (extracted / "rebuilt.glb").read_bytes())
        self.assertEqual(source.read_bytes(), original)

    def test_named_scene_roundtrip_and_reveals(self):
        self.verify_extraction(False)

    def test_welded_scene_roundtrip_and_reveals(self):
        self.verify_extraction(True)

    def test_underdetermined_or_overlapping_ownership_is_a_proposal(self):
        source, marks = fixture(self.folder, welded=True)
        args = {"source": source.name, "objects": OBJECTS, "cameras": VIEWS["views"]}
        result = self.command(expected="not checked", **args)
        self.assertIn("fused", result["proposals"]["meshes"])
        result = self.command(expected="not checked", **args, marks=marks[1:])
        self.assertGreater(result["proposals"]["unknown_triangles"], 0)
        result = self.command(expected="not checked", **args, marks=[*marks, marks[1]])
        self.assertIn("overlap", result["why"])
        self.assertFalse((self.folder / "parts").exists())

    def test_empty_camera_stays_unchecked_and_yields_no_witnesses(self):
        source, _ = fixture(self.folder, welded=False)
        report = self.command(expected="not checked", source=source.name, objects=OBJECTS,
                              cameras=[{**VIEWS["views"][0], "centre": [100, 100]}])
        self.assertEqual(sum(row["removal_pixels"] for row in report["reveals"]), 0)

    def test_embedded_light_cannot_be_dropped_silently(self):
        source, _ = fixture(self.folder, welded=False)
        scene = EditScene(source)
        node = scene.add_node("light")
        key = "KHR_lights_punctual"
        scene.nodes[node]["extensions"] = {key: {"light": 0}}
        scene.doc["extensionsUsed"] = [key]
        scene.doc["extensions"] = {key: {"lights": [{"type": "point"}]}}
        scene.write(self.folder / "lit.glb")
        result = self.command(expected="not checked", source="lit.glb", objects=OBJECTS, cameras=VIEWS["views"])
        self.assertIn("authored lighting", result["why"])
        self.assertFalse((self.folder / "parts").exists())

    def test_embedded_camera_cannot_be_dropped_silently(self):
        source, _ = fixture(self.folder, welded=False)
        scene = EditScene(source)
        scene.doc["cameras"] = [{"type": "perspective", "perspective": {"yfov": .8, "znear": .01}}]
        scene.nodes[scene.add_node("view")]["camera"] = 0
        scene.write(self.folder / "with-camera.glb")
        result = self.command(expected="not checked", source="with-camera.glb", objects=OBJECTS,
                              cameras=VIEWS["views"])
        self.assertIn("authored camera", result["why"])
        self.assertFalse((self.folder / "parts").exists())

    def test_vendor_node_extension_cannot_be_dropped_silently(self):
        source, _ = fixture(self.folder, welded=False)
        scene = EditScene(source)
        scene.nodes[scene.find("bench")]["extensions"] = {"VENDOR_label": {"label": "bench"}}
        scene.doc["extensionsUsed"] = ["VENDOR_label"]
        scene.write(self.folder / "extended.glb")
        result = self.command(expected="not checked", source="extended.glb", objects=OBJECTS, cameras=VIEWS["views"])
        self.assertIn("node extensions", result["why"])

    def test_touching_open_sheets_on_one_pixel_are_reported_as_ambiguous(self):
        from eval.artpipe import test_workbench_verify_edit as fixtures

        triangles = [([[-10, 0, 0], [10, 0, 0], [-10, 0, 20]], fixtures.WHITE, None)]
        fixtures.VerifyEditTests.model(self, "sheets.glb", {"a": triangles, "b": triangles})
        report = self.command(source="sheets.glb", objects=["a", "b"], cameras=[
            {"name": "front", "yaw": 0, "pitch": 0, "size": [32, 32], "scale": 1000, "centre": [0, .01]},
        ])
        for row in report["reveals"]:
            removal = json.loads((self.folder / "parts" / row["file"]).read_text())
            self.assertEqual(removal["targets"], [])
            self.assertTrue(removal["views"][0]["ambiguous"])

    def test_crossing_sheets_can_each_hide_and_reveal_the_other(self):
        from eval.artpipe import test_workbench_verify_edit as fixtures

        def sheet(slope):
            corners = np.array([[-10, -10 * slope, -10], [10, 10 * slope, -10],
                                [10, 10 * slope, 10], [-10, -10 * slope, 10]])
            return [(corners[indices], fixtures.WHITE, None) for indices in ([0, 1, 2], [0, 2, 3])]

        fixtures.VerifyEditTests.model(self, "cross.glb", {"a": sheet(.3), "b": sheet(-.3)})
        report = self.command(source="cross.glb", objects=["a", "b"], cameras=[
            {"name": "front", "yaw": 0, "pitch": 0, "size": [33, 33], "scale": 1000, "centre": [0, 0]},
        ])
        for row in report["reveals"]:
            removal = json.loads((self.folder / "parts" / row["file"]).read_text())
            self.assertEqual(len(removal["targets"]), 1)
            self.assertTrue(removal["targets"][0]["views"][0]["revealed"])
            self.assertTrue(removal["views"][0]["ambiguous"])

    def test_named_object_rejects_a_flattened_shear(self):
        source, _ = fixture(self.folder, welded=False)
        scene = EditScene(source)
        bench = scene.find("bench")
        scene.nodes[bench]["name"] = "bench_mesh"
        group = scene.add_node("bench")
        intermediate = scene.add_node("scale", parent=group)
        scene.nodes[intermediate].update(scale=[2, 1, 1], children=[bench])
        scene.nodes[bench]["rotation"] = [0, np.sin(np.pi / 8), 0, np.cos(np.pi / 8)]
        scene.doc["scenes"][0]["nodes"].remove(bench)
        scene.write(self.folder / "sheared.glb")
        result = self.command(expected="not checked", source="sheared.glb", objects=OBJECTS,
                              cameras=VIEWS["views"])
        self.assertIn("sheared", result["why"])

    def test_unwelded_coincident_edge_is_a_proposal(self):
        from eval.artpipe import test_workbench_verify_edit as fixtures

        a, b, c, d = [-10, 0, 0], [10, 0, 0], [-10, 0, 20], [10, 0, -20]
        fixtures.VerifyEditTests.model(self, "touch.glb", {
            "surface": [([a, b, c], fixtures.WHITE, None), ([b, a, d], fixtures.WHITE, None)],
        })
        marks = [{"object": name, "triangles": [{"node": "surface", "first": i, "count": 1}]}
                 for i, name in enumerate(("upper", "lower"))]
        report = self.command(source="touch.glb", marks=marks, cameras=[
            {"name": "front", "yaw": 0, "pitch": 0, "size": [48, 48], "scale": 1000, "centre": [0, 0]},
        ])
        for row in report["reveals"]:
            self.assertEqual(row["boundary_edges"], 0)
            removal = json.loads((self.folder / "parts" / row["file"]).read_text())
            self.assertEqual(len(removal["ambiguous_shared_edges"]), 1)

    def test_offscreen_triangles_do_not_expand_into_scanlines(self):
        from capabilities.retexture import raster

        outside = np.array([[40., 0.], [50., 32.], [40., 32.]])
        inside = np.array([[0., 0.], [4., 0.], [0., 3.]])
        with patch.object(raster, "_repeat", wraps=raster._repeat) as repeat:
            face, _, _ = raster.fill(np.array([outside, inside]), (32, 32))
        self.assertEqual(int(repeat.call_args_list[0].args[0].sum()), 3)
        self.assertEqual(face[0, 0], 1)

    def test_one_triangle_cannot_exceed_raster_batch_limit(self):
        from capabilities.retexture import raster

        depths = np.array([[0., 1., 2.], [1., 0., 3.]])
        for width, height in ((6, 24), (24, 6)):
            with self.subTest(size=(width, height)):
                triangles = np.array([[[0., 0.], [width, 0.], [0., height]],
                                      [[width, height], [width, 0.], [0., height]]])
                expected = raster.fill(triangles, (width, height), depths)
                with (patch.object(raster, "CHUNK", 8),
                      patch.object(raster, "_repeat", wraps=raster._repeat) as repeat):
                    actual = raster.fill(triangles, (width, height), depths)
                self.assertLessEqual(max(call.args[0].sum() for call in repeat.call_args_list), 8)
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)

    def test_multimaterial_transparent_scene_stays_unchecked(self):
        source, marks = fixture(self.folder, welded=True)
        scene = EditScene(source)
        mesh = scene.doc["meshes"][0]
        first, = mesh["primitives"]
        indices = scene.read(first["indices"])
        first["indices"] = scene.accessor(indices[:6], indices=True)
        material = scene.add_material({"alphaMode": "MASK", "alphaCutoff": .6})
        mesh["primitives"].append({**first, "indices": scene.accessor(indices[6:], indices=True),
                                   "material": material})
        scene.write(self.folder / "masked.glb")
        report = self.command(expected="not checked", source="masked.glb", marks=marks, cameras=VIEWS["views"])
        self.assertIn("opaque", report["why"])


if __name__ == "__main__":
    unittest.main()
