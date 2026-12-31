"""The measured marks of step 6 on a made-up figure of boxes: missing pieces, lost paint, bands that stand off, ends of dots."""
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import six_marks as marks
import six_page
import six_steps as six

CAMERA = {"distance_m": 4.7, "height_m": .95, "picture_size": list(six.SIZE),
          "views": {str(int(a)): {"focal_pixels": 2780., "axis_column": 416., "middle_row": 580., "turn": float(a), "tilt_down_degrees": 0.} for a in six.TURN}}
LAYERS = [("belt", "band"), ("pouch", None), ("coat", None), ("hair", None)]


def box(low, high):
    p = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return p, f, np.stack([(p[:, 0] + .1) / .2, 1 - (p[:, 1] - 1.4) / .4], 1)


def many(boxes):
    points, faces, uvs, base = [], [], [], 0
    for p, f, uv in boxes:
        points.append(p), faces.append(f + base), uvs.append(uv)
        base += len(p)
    return np.concatenate(points), np.concatenate(faces), np.concatenate(uvs)


def head(scar=True):
    im = np.full((400, 200, 3), 200, np.uint8)
    if scar:
        im[90:200, 118:122] = 60
    return im


def glb(path, parts, skin):
    """parts is {name: (points, faces, uv)}; the piece called skin carries the picture"""
    blob, doc = b"", {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "accessors": [], "bufferViews": [],
                      "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}], "textures": [{"source": 0}], "images": [{"mimeType": "image/png"}]}

    def put(data):
        nonlocal blob
        blob += b"\0" * (-len(blob) % 4)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data
        return len(doc["bufferViews"]) - 1

    def array(a, kind):
        a = np.asarray(a, {"SCALAR": "<u4"}.get(kind, "<f4"))
        doc["accessors"].append({"bufferView": put(a.tobytes()), "componentType": 5125 if kind == "SCALAR" else 5126, "count": len(a), "type": kind,
                                 **({"min": a.min(0).tolist(), "max": a.max(0).tolist()} if kind == "VEC3" else {})})
        return len(doc["accessors"]) - 1

    for name, (p, f, uv) in parts.items():
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"])})
        doc["meshes"].append({"primitives": [{"attributes": {"POSITION": array(p, "VEC3"), "TEXCOORD_0": array(uv, "VEC2")}, "indices": array(f.reshape(-1), "SCALAR"), "material": 0}]})
    png = io.BytesIO()
    Image.fromarray(skin).save(png, "PNG")
    doc["images"][0]["bufferView"] = put(png.getvalue())
    blob += b"\0" * (-len(blob) % 4)
    doc["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(blob), 0x004E4942) + blob)


class SixMarks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("1-sheet", "2-layers", "6-objects"):
            (self.root / name).mkdir()
        six.write(self.root / "1-sheet/camera.json", CAMERA)
        six.write(self.root / "2-layers/step.json", {"layers": [dict(id=i, name=f"the {i}", kind="hair" if i == "hair" else "cloth", material="wool", colour="#444444", under=[], seed=1,
                                                                      **({"form": form} if form else {})) for i, form in LAYERS]})
        self.parts = {"skin": many([box((-.1, 1.4, -.1), (.1, 1.8, .1)), box((-.08, .1, -.08), (.08, 1.4, .08))]), "coat": box((-.15, .7, -.12), (.15, 1.35, .12)),
                      "belt.leather.0": box((-.155, 1., -.125), (.155, 1.05, .125)), "pouch": box((-.2, .9, .05), (-.12, 1., .16)), "hair": box((-.1, 1.0, -.2), (.1, 1.75, -.14))}
        for a in six.ANGLES:
            near = np.minimum.reduce([marks.drawn(CAMERA, a, v)[2] for v in self.parts.values()])
            for name in ("belt", "pouch", "coat", "hair"):
                self.mark(name, a, next(v for k, v in self.parts.items() if k.startswith(name)), near)
        glb(self.root / "5-rig/rig.glb", {"skin": self.parts["skin"]}, head())

    def mark(self, name, angle, mesh, near=np.inf):
        face, _, far = marks.drawn(CAMERA, angle, mesh)
        hit = (face >= 0) & (far <= near)
        for kind in ("object", "seen"):
            path = self.root / f"2-layers/{name}/{kind}_{angle}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.dstack([np.full((*hit.shape, 3), 90, np.uint8), hit.astype(np.uint8) * 255])).save(path)

    def look(self, skin=None, left_out=None, **parts):
        worn = {k: v for k, v in {**self.parts, **parts}.items() if v is not None}
        glb(self.root / "6-objects/dressed.glb", worn, head() if skin is None else skin)
        return marks.look(self.root, left_out=left_out)

    def test_a_good_figure_has_no_marks(self):
        found = self.look()
        self.assertEqual(found["lines"], [])
        self.assertGreater(found["paint"]["000"]["marks"], 150)

    def test_a_missing_piece_is_the_first_line_and_carries_the_reason_of_the_fitting(self):
        six.write(self.root / "6-objects/fit.json", {"objects": {"pouch": {"status": "stop", "reason": "the mark misses the coat"}, "coat": {"status": "placed"}}})
        found = self.look(pouch=None)
        self.assertEqual([r["piece"] for r in found["missing"]], ["pouch"])
        self.assertTrue(found["lines"][0].startswith("MISSING: pouch (the pouch)") and "the mark misses the coat" in found["lines"][0])
        self.assertEqual(self.look(pouch=None, left_out={"pouch": "left out on purpose"})["missing"], [])

    def test_a_piece_that_lies_under_the_others_everywhere_is_missing_to_the_eye(self):
        self.assertEqual([r["piece"] for r in self.look(pouch=box((-.05, .8, -.05), (.05, .9, .05)))["missing"]], ["pouch"])

    def test_a_piece_no_view_of_the_sheet_shows_is_only_missing_without_a_node(self):
        inside = box((-.05, .8, -.05), (.05, .9, .05))
        for a in six.ANGLES:
            self.mark("pouch", a, inside, np.zeros(six.SIZE[::-1]) - 100)
        found = self.look(pouch=inside)
        self.assertEqual((found["missing"], found["lines"]), ([], []))
        self.assertEqual([r["piece"] for r in self.look(pouch=None)["missing"]], ["pouch"])

    def test_one_mark_alone_says_nothing_about_a_view(self):
        for a in ("000", "090", "270"):
            self.mark("pouch", a, box((-.2, .9, .05), (-.12, 1., .16)))
        self.mark("pouch", "180", box((0, .5, -.2), (.1, .6, -.1)))
        self.assertEqual(self.look(pouch=box((-.14, .9, .05), (-.06, 1., .16)))["part_missing"], [{"piece": "pouch", "views": ["180"]}])
        (self.root / "2-layers/pouch/seen_180.png").unlink()
        self.assertEqual(self.look(pouch=box((-.14, .9, .05), (-.06, 1., .16)))["part_missing"], [])

    def test_a_belt_that_juts_out_behind_is_named_with_its_views(self):
        found = self.look(**{"belt.leather.0": box((-.155, 1., -.15), (.155, 1.05, .125))}, hair=box((-.1, 1.1, -.2), (.1, 1.75, -.14)))
        self.assertEqual(sorted({(r["piece"], r["view"]) for r in found["stands_off"]}), [("belt", "090"), ("belt", "270")])
        self.assertAlmostEqual(found["stands_off"][0]["mm"], 30, delta=6)

    def test_a_scar_that_is_gone_is_reported_and_the_rest_of_the_paint_is_not(self):
        found = self.look(skin=head(scar=False))
        self.assertEqual(len(found["paint"]["000"]["gone"]), 1)
        self.assertIn("gone after dressing", found["lines"][0])

    def test_a_scar_under_hair_is_not_lost(self):
        self.assertEqual(self.look(skin=head(scar=False), hair=box((-.12, 1.3, .1), (.12, 1.82, .14)))["paint"]["000"]["gone"], [])

    def test_an_end_of_single_dots_dissolves_and_a_solid_one_does_not(self):
        rng = np.random.default_rng(3)
        dots = [box((-.1, 1.2, -.2), (.1, 1.75, -.14))] + [box((x, y, -.2), (x + .0015, y + .0015, -.19)) for x, y in zip(rng.uniform(-.1, .1, 1500), rng.uniform(1.0, 1.2, 1500))]
        self.assertEqual({r["view"] for r in self.look(hair=many(dots))["dissolves"]}, {"180"})

    def test_the_page_shows_them_and_drops_marks_of_an_older_figure(self):
        found = self.look(pouch=None)
        self.assertIn("MISSING: pouch", six_page.marks(self.root, {"marks": found}))
        self.look()
        self.assertIn("older dressed figure", six_page.marks(self.root, {"marks": found}))

    def test_the_command_writes_into_a_report_and_keeps_the_rest(self):
        self.look(pouch=None)
        report = self.root / "fit.json"
        six.write(report, {"status": "stop"})
        with unittest.mock.patch("sys.stdout", io.StringIO()):
            marks.main([str(self.root), "--report", str(report)])
        self.assertEqual((six.read(report)["status"], six.read(report)["marks"]["missing"][0]["piece"]), ("stop", "pouch"))

    def test_what_cannot_be_measured_stops_nobody(self):
        with unittest.mock.patch("sys.stdout", io.StringIO()) as said:
            marks.main([str(self.root)])
        answer = json.loads(said.getvalue())
        self.assertTrue(answer["ok"] and answer["marks"] is None and answer["why"])


if __name__ == "__main__":
    unittest.main()
