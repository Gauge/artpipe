import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import glb_maps
import glbcheck
import spatial
from capabilities.glbmaps import run


def box(path, *, uv=True, normal=False):
    """Two materials: Big covers two quads and shares its colour image with Small, which covers one."""
    buffer = spatial.GLBuffer()
    quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], "<f4")
    doc = dict(asset={"version": "2.0"}, scene=0, scenes=[{"nodes": [0]}], nodes=[{"mesh": 0}], accessors=[], images=[],
               textures=[{"source": 0}], materials=[], meshes=[{"primitives": []}])

    def accessor(values, kind, component):
        doc["accessors"].append(dict(bufferView=buffer.append(values.tobytes()), componentType=component,
                                     count=len(values), type=kind))
        return len(doc["accessors"]) - 1

    def picture(colour):
        out = io.BytesIO()
        Image.new("RGB", (8, 8), colour).save(out, "PNG")
        doc["images"].append({"bufferView": buffer.append(out.getvalue()), "mimeType": "image/png"})

    picture((200, 10, 10))
    if normal:
        picture((128, 128, 255))
        doc["textures"].append({"source": 1})
    for name, count in (("Small", 1), ("Big", 2)):
        doc["materials"].append({"name": name, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}})
        points = np.concatenate([quad + [0, 0, i + len(name)] for i in range(count)]).astype("<f4")
        index = np.concatenate([np.array([0, 1, 2, 0, 2, 3]) + 4*i for i in range(count)]).astype("<u2")
        at = accessor(points, "VEC3", 5126)
        doc["accessors"][at].update(min=points.min(0).tolist(), max=points.max(0).tolist())
        attributes = {"POSITION": at}
        if uv:
            attributes["TEXCOORD_0"] = accessor(np.tile(quad[:, :2], (count, 1)).astype("<f4"), "VEC2", 5126)
        doc["meshes"][0]["primitives"].append(dict(attributes=attributes, material=len(doc["materials"]) - 1,
                                                   indices=accessor(index, "SCALAR", 5123)))
    if normal:
        doc["materials"][1]["normalTexture"] = {"index": 1, "scale": .5}
    buffer.write(path, doc)
    return path


class GlbMapsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def step(self, name="out", **fields):
        dest = self.root / name
        dest.mkdir()
        return run.run(fields, dest, Path, None), dest

    def test_reads_the_maps_of_the_largest_material_and_copies_the_model(self):
        source = box(self.root / "in.glb", normal=True)
        out, dest = self.step(input=source)
        self.assertEqual(out.read_bytes(), source.read_bytes())
        report = json.loads((dest / "maps.json").read_text())
        self.assertEqual(report["material"], "Big")
        self.assertEqual(report["materials"], [{"name": "Small", "maps": {"base_color": [8, 8]}},
                                               {"name": "Big", "maps": {"base_color": [8, 8], "normal": [8, 8]}}])
        self.assertEqual(Image.open(dest / "base_color.png").copy().getpixel((0, 0)), (200, 10, 10))
        self.assertEqual(report["flat"], ["orm", "emissive"])
        self.assertEqual(Image.open(dest / "orm.png").copy().getpixel((0, 0)), (255, 255, 255))
        self.assertEqual({i: m.size for i, m in glb_maps.read_base_colors(source).items()}, {0: (8, 8), 1: (8, 8)})

    def test_replaces_one_material_and_keeps_the_other_and_the_mesh(self):
        source = box(self.root / "in.glb", normal=True)
        Image.new("RGB", (32, 32), (0, 0, 250)).save(self.root / "blue.png")
        Image.new("RGB", (16, 16), (255, 90, 0)).save(self.root / "orm.png")
        out, _ = self.step(input=source, base_color=self.root / "blue.png", orm=self.root / "orm.png")
        _, small = self.step("small", input=out, material="Small")
        _, big = self.step("big", input=out, material="Big")
        self.assertEqual(Image.open(small / "base_color.png").copy().getpixel((0, 0)), (200, 10, 10))
        self.assertEqual(Image.open(big / "base_color.png").copy().getpixel((0, 0)), (0, 0, 250))
        self.assertEqual(Image.open(big / "orm.png").copy().size, (16, 16))
        self.assertEqual(Image.open(big / "normal.png").copy().getpixel((0, 0)), (128, 128, 255))
        before, after = (glbcheck.inspect_glb(p, allow_open=True)["geometry"] for p in (source, out))
        self.assertEqual(before, after)
        doc, _, _ = glbcheck._parse_glb_container(out)
        self.assertEqual(doc["materials"][1]["normalTexture"]["scale"], .5)
        self.assertEqual(doc["materials"][1]["occlusionTexture"]["index"],
                         doc["materials"][1]["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"])

    def test_a_second_replacement_does_not_keep_the_first_map(self):
        source = box(self.root / "in.glb")
        noise = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(noise).save(self.root / "a.png")
        once, _ = self.step("once", input=source, base_color=self.root / "a.png")
        twice, _ = self.step("twice", input=once, base_color=self.root / "a.png")
        self.assertLess(abs(twice.stat().st_size - once.stat().st_size), 64)

    def test_names_what_is_wrong(self):
        flat = box(self.root / "flat.glb", uv=False)
        Image.new("RGB", (8, 8)).save(self.root / "a.png")
        with self.assertRaisesRegex(ValueError, "no UVs"):
            self.step(input=flat, normal=self.root / "a.png")
        with self.assertRaisesRegex(ValueError, "Materials: ..Small., .Big.."):
            self.step("name", input=flat, material="Middle")


if __name__ == "__main__":
    unittest.main()
