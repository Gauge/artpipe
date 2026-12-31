"""Known-answer tests for compose masks, contributions and delivered archives."""
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
import zipfile
import zlib

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import compose
import transform


def solid(rgba, size=(1, 1)):
    return Image.new("RGBA", size, rgba)


class ComposeContracts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_layer_validation_and_zero_opacity(self):
        entry = {"image": "layer.png", "at": [-4, 3.], "opacity": 0, "blend": "color-dodge", "group": "A"}
        layer = compose.normalize_layer_spec(entry, 2)
        self.assertEqual({key: layer[key] for key in ("x", "y", "opacity", "blend", "groups", "_source_index")},
                         {"x": -4, "y": 3, "opacity": 0., "blend": "color_dodge", "groups": ["A"], "_source_index": 2})
        with self.assertRaisesRegex(ValueError, "at must be two integer pixel coordinates"):
            compose.normalize_layer_spec(dict(entry, at=[.5, 2]), 0)
        with self.assertRaisesRegex(ValueError, "conflicting values"):
            compose.normalize_layer_spec(dict(entry, groups=["B"]), 0)
        with self.assertRaisesRegex(ValueError, "group/groups must be a nonempty string"):
            compose.normalize_layer_spec(dict(entry, group=["A", ""]), 0)
        for background in ([1, 2], [13, 96, 210], "#000001"):
            compose.validate_options(background=background)
        with self.assertRaisesRegex(ValueError, "^background must be"):
            compose.validate_options(background=[0, 1, 2, 3, 4])

    def test_alpha_masks_preserve_raw_channels_and_bit_depth(self):
        unit, raw, size, exact = compose._as_mask_unit(np.array([[0., .5, 1.5]]), ((3, 1),), "mask")
        self.assertEqual(size, (3, 1))
        np.testing.assert_array_equal(unit, [[0., .5, 1.]])
        np.testing.assert_array_equal(raw, [[0, 128, 255]])
        np.testing.assert_array_equal(exact, [[False, False, True]])
        unit, raw, _, _ = compose._as_mask_unit(np.array([[[1], [129]]], np.uint8), (), "mask")
        np.testing.assert_array_equal(raw, [[1, 129]])
        np.testing.assert_array_equal(unit, np.array([[1, 129]]) / 255)
        _, raw, _, _ = compose._as_mask_unit(
            Image.fromarray(np.array([[[125, 32], [125, 224]]], dtype=np.uint8)), (), "mask")
        np.testing.assert_array_equal(raw, [[32, 224]])
        _, raw, _, _ = compose._as_mask_unit(
            Image.fromarray(np.array([[[80, 64], [200, 192]]], dtype=np.uint8)), (), "mask")
        np.testing.assert_array_equal(raw, [[20, 151]])
        _, raw, _, _ = compose._as_mask_unit(solid((0, 100, 200, 255)), (), "mask")
        np.testing.assert_array_equal(raw, [[82]])
        expanded = compose._raster_to_rgba(transform.Raster(np.array([[[100, 0, 200]]], np.uint8), "RGB"), 16)
        np.testing.assert_array_equal(expanded.px, [[[25700, 0, 51400, 65535]]])
        rounded = compose._raster_to_rgba(transform.Raster(np.array([[[128, 129, 65535]]], np.uint16), "RGB"), 8)
        np.testing.assert_array_equal(rounded.px, [[[0, 1, 255, 255]]])
        invalid = SimpleNamespace(mode="CMYK", px=None, bits=8)
        with self.assertRaisesRegex(ValueError, "^unsupported raster mode CMYK$"):
            compose._raster_to_rgba(invalid, 8)

    def test_blend_edges_and_premultiplied_pixels(self):
        with np.errstate(divide="raise", invalid="raise"):
            np.testing.assert_allclose(compose.blend_separable("color_dodge", np.array([0., .3, .1]),
                                                              np.array([1., .5, 1.])), [0., .6, 1.])
        np.testing.assert_allclose(compose.blend_separable("soft_light", np.array([.25, .25]),
                                                          np.array([.8, .5])), [.4, .25])
        straight, premultiplied, alpha = compose._decode_layer_working(
            np.array([[[79, 27, 0, 0], [40, 20, 10, 80]]]), 255, space="srgb", alpha_mode="premultiplied")
        np.testing.assert_allclose(straight, [[[0., 0., 0.], [.5, .25, .125]]])
        np.testing.assert_allclose(premultiplied, np.array([[[0, 0, 0], [40, 20, 10]]]) / 255)
        np.testing.assert_allclose(alpha, np.array([[[0], [80]]]) / 255)
        straight, premultiplied, _ = compose._decode_layer_working(
            np.array([[[79, 27, 15, 0], [40, 20, 10, 80]]]), 255, space="linear", alpha_mode="premultiplied")
        np.testing.assert_allclose(straight, [[[0, 0, 0], [.2140411405, .0508760882, .0143498747]]], atol=1e-10)
        np.testing.assert_allclose(premultiplied, straight * np.array([[[0], [80 / 255]]]), atol=1e-10)

        dest = np.array([[[.25, .125, .0625, .5]]])
        retention, contribution = compose._blend_step_in_place(
            dest, np.array([[[1., .5, .25]]]), np.array([[[.5, .25, .125]]]),
            np.array([[[.5]]]), .5, "normal")
        np.testing.assert_allclose(retention, [[[.75]]])
        np.testing.assert_allclose(contribution, [[[.25, .125, .0625, .25]]])
        np.testing.assert_allclose(dest, [[[.4375, .21875, .109375, .625]]])

    def test_crop_ops_off_canvas_and_masks_are_reflected_in_layout(self):
        source = solid((70, 30, 210, 255), (3, 2))
        matte = Image.new("L", (3, 2), 255)
        matte.putpixel((0, 0), 0)
        comp, layout, state = compose.compose_layers(
            [{"image": source, "mask": matte, "at": [1, 0], "opacity": .5,
              "ops": [{"op": "crop", "box": [1, 0, 3, 1]}]},
             {"image": source, "at": [3, 0], "visible": False}],
            size=[3, 2], protect=np.array([[0, 1, 0], [0, 0, 0]], bool),
        )
        np.testing.assert_array_equal(comp.px[0], [[0, 0, 0, 0], [0, 0, 0, 0], [70, 30, 210, 128]])
        self.assertEqual((layout["protected_pixels"], layout["protected_changed"]), (1, 0))
        self.assertEqual({key: layout["layers"][0][key] for key in ("size", "opacity", "mask", "clipped_box")},
                         {"size": [2, 1], "opacity": .5, "mask": "layers/01-mask.png", "clipped_box": [1, 0, 3, 1]})
        self.assertIsNotNone(state["ordered"][0]["transform_record"])
        self.assertEqual((layout["layers"][1]["off_canvas"], layout["layers"][1]["clipped_box"]), (True, None))
        self.assertEqual(state["working_canvas"].shape, (1, 2, 4))

    def test_hidden_and_zero_opacity_layers_do_not_create_a_working_extent(self):
        comp, _, state = compose.compose_layers([
            {"image": solid((220, 90, 8, 255), (2, 2)), "visible": False},
            {"image": solid((70, 30, 220, 255), (2, 2)), "opacity": 0},
        ], size=[5, 4])
        self.assertEqual(state["working_canvas"].shape, (0, 0, 4))
        np.testing.assert_array_equal(comp.px, np.zeros((4, 5, 4), np.uint8))

    def test_nested_groups_track_contributions_through_later_occlusion(self):
        base = solid((10, 20, 30, 255), (2, 1))
        red = solid((255, 0, 0, 255), (2, 1))
        green = solid((0, 255, 0, 255))
        blue = solid((0, 0, 255, 255))
        split = compose.re_split([
            {"image": red, "groups": ["outer", "inner"]},
            {"image": green, "groups": ["outer"], "at": [1, 0]},
            {"image": blue, "at": [1, 0]},
        ], base=base, size=[2, 1])
        np.testing.assert_array_equal(split["composite"].px, [[[255, 0, 0, 255], [0, 0, 255, 255]]])
        self.assertEqual(split["base"]["visible_pixels"], 0)
        self.assertEqual(split["reconstruction_max_diff"], 0)
        self.assertEqual([(r["visible_pixels"], r["occluded_pixels"], r["clipped_pixels"], r["visible_share"])
                          for r in split["layers"]], [(1, 1, 0, .5), (0, 1, 0, 0.), (1, 0, 0, 1.)])
        np.testing.assert_array_equal(split["layers"][0]["premultiplied"], [[[1., 0., 0., 1.], [0., 0., 0., 0.]]])
        placed, _, _ = compose.compose_layers([
            {"image": blue, "groups": ["outer", "inner"], "at": [0, 2]},
        ], size=[3, 4], track_contributions=True)
        np.testing.assert_array_equal(placed.px[2, 0], [0, 0, 255, 255])

    def test_png_format_and_masked_alpha_roundtrip_exactly(self):
        profile = b"fixture ICC profile"
        image = transform.Raster(np.array([[[38, 99, 240]]], np.uint8), "RGB", info={"icc_profile": profile})
        with Image.open(BytesIO(compose._encode_png_bytes(image))) as encoded:
            self.assertEqual((encoded.getpixel((0, 0)), encoded.info["icc_profile"]), ((38, 99, 240), profile))
        rgba = transform.Raster(np.array([[[44, 88, 166, 1], [44, 88, 166, 3]]], np.uint8), "RGBA")
        mask = transform.Raster(np.array([[[128], [128]]], np.uint8), "L")
        np.testing.assert_array_equal(compose.masked_raster(rgba, mask).px[..., 3], [[1, 2]])

        def chunk(kind, data):
            body = kind + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

        header = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 3, 1, 16, 4, 0, 0, 0))
        row = struct.pack(">B6H", 0, 640, 128, 33000, 65535, 42, 0)
        blob = header + chunk(b"IDAT", zlib.compress(row)) + chunk(b"IEND", b"")
        decoded = compose._decode_png_bytes(blob)
        self.assertEqual((decoded.mode, decoded.bits, decoded.size), ("LA", 16, (3, 1)))
        np.testing.assert_array_equal(decoded.px, [[[640, 128], [33000, 65535], [42, 0]]])
        with patch("cv2.imdecode", return_value=None):
            with self.assertRaisesRegex(ValueError, "^cannot decode 16-bit PNG stream$"):
                compose._decode_png_bytes(blob)

    def test_resplit_reads_relative_base_bits_and_protection(self):
        td = self.root
        solid((20, 40, 60, 80), (2, 1)).save(td / "base.png")
        solid((255, 0, 0, 255)).save(td / "paint.png")
        Image.new("L", (2, 1), 0).save(td / "protect.png")
        path = td / "layout.json"
        doc = {"size": [2, 1], "base": "base.png", "protect": "protect.png", "bits": 16,
               "layers": [{"image": "paint.png", "at": [1, 0]}]}
        path.write_text(json.dumps(doc))
        split = compose.re_split(path)
        self.assertEqual(split["layout"]["bits"], 16)
        np.testing.assert_array_equal(split["composite"].px, [[[5140, 10280, 15420, 20560], [65535, 0, 0, 65535]]])
        np.testing.assert_array_equal(split["layers"][0]["layer_crop_rgba"].px, [[[65535, 0, 0, 65535]]])
        self.assertEqual(compose.re_split(dict(doc), resolve=td.joinpath)["layout"]["bits"], 16)
        del doc["bits"]
        path.write_text(json.dumps(doc))
        self.assertEqual(compose.re_split(path)["layout"]["bits"], 8)
        doc16 = compose.re_split([transform.Raster(np.array([[[1]]], np.uint16), "L")])
        self.assertEqual(doc16["layout"]["bits"], 16)
        clipped = compose.re_split([{"image": solid((1, 2, 3, 255), (2, 1)), "at": [-1, 0]}],
                                   size=[1, 1])["layers"][0]
        self.assertEqual((clipped["clipped_pixels"], clipped["visible_share"]), (1, .5))

    def archive(self, source, dest, *, change=None, merged=None):
        with zipfile.ZipFile(source) as original, zipfile.ZipFile(dest, "w") as modified:
            for name in original.namelist():
                data = original.read(name)
                if name == "stack.xml" and change:
                    xml = ET.fromstring(data)
                    change(xml)
                    data = ET.tostring(xml)
                if name == "mergedimage.png" and merged is not None:
                    image = BytesIO()
                    merged.save(image, format="PNG")
                    data = image.getvalue()
                modified.writestr(name, data)

    def test_openraster_preserves_duplicate_nested_group_names_on_repack(self):
        size = (6, 4)
        green = solid((0, 200, 0, 255), size)
        red = solid((200, 0, 0, 255), size)
        original = self.root / "same name.ora"
        with zipfile.ZipFile(original, "w") as archive:
            archive.writestr("mimetype", b"image/openraster")
            archive.writestr("stack.xml", '''<image w="6" h="4"><stack>
                <stack name="Scene" isolation="isolate">
                    <stack name="Même nom" isolation="isolate">
                        <layer name="green" src="data/green.png" composite-op="svg:multiply"/>
                    </stack>
                    <stack name="Même nom" isolation="isolate">
                        <layer name="red" src="data/red.png"/>
                    </stack>
                </stack></stack></image>''')
            for name, raster in (("data/green.png", green), ("data/red.png", red), ("mergedimage.png", green)):
                data = BytesIO()
                raster.save(data, format="PNG")
                archive.writestr(name, data.getvalue())
        unpacked = self.root / "unpacked"
        compose.unpack_ora(original, unpacked)
        report = json.loads((unpacked / "roundtrip.json").read_text())
        self.assertEqual(report["max_error_rgba"], [0, 0, 0, 0])
        layout = unpacked / "layout.json"
        red_row, green_row = json.loads(layout.read_text())["layers"]
        self.assertEqual(red_row["groups"], green_row["groups"])
        self.assertEqual(red_row["group_ids"][0], green_row["group_ids"][0])
        self.assertNotEqual(red_row["group_ids"][1], green_row["group_ids"][1])
        output = self.root / "repacked"
        output.mkdir()
        packed = compose.run_legacy_layers({"input": str(layout), "indexed": {}}, output, Path)
        with zipfile.ZipFile(packed) as archive:
            groups = ET.fromstring(archive.read("stack.xml")).findall("stack/stack/stack")
            self.assertEqual([group.get("name") for group in groups], ["Même nom", "Même nom"])
            self.assertEqual([group.find("layer").get("name") for group in groups], ["green", "red"])
            with Image.open(BytesIO(archive.read("mergedimage.png"))) as merged:
                self.assertEqual(merged.tobytes(), green.tobytes())
        timeline = json.loads((output / "cels/timeline.json").read_text())
        self.assertEqual([cel["group_ids"] for cel in timeline["frames"]],
                         [red_row["group_ids"], green_row["group_ids"]])

    def test_compose_refuses_to_silently_split_an_explicit_group(self):
        layers = [{"image": "one.png", "groups": ["A"], "group_ids": [1]},
                  {"image": "middle.png"},
                  {"image": "three.png", "groups": ["A"], "group_ids": [1]}]
        with self.assertRaisesRegex(ValueError, "Cannot export group 'A'.*layer order"):
            compose.validate_layers(layers)

    def test_layers_added_by_hand_join_the_group_they_lie_in(self):
        def paths(*rows):
            return [row["_group_path"] for row in compose.validate_layers([{"image": "a.png", **row} for row in rows])]
        inside = {"groups": ["A"], "group_ids": [1]}
        self.assertEqual(paths(inside, {"groups": ["A"]}, inside), [(("A", 1),)] * 3)
        self.assertEqual(paths({"groups": ["A", "B"]}, inside), [(("A", 1), ("B", None)), (("A", 1),)])
        # Layouts of two files can use the same numbers.
        self.assertEqual(paths(inside, {"groups": ["C"], "group_ids": [1]}), [(("A", 1),), (("C", 1),)])
        self.assertEqual(paths({"groups": ["A"]}, {"groups": ["A"]}), [(("A", None),)] * 2)

    def test_openraster_roundtrips_single_pixel_canvas_and_explicit_layer_metadata(self):
        base = solid((31, 40, 58, 80))
        layer = Image.new("L", (1, 1), 128)
        _, archive, layout = compose.write_composition(
            self.root, [{"image": layer, "groups": ["nest"], "opacity": .5, "alpha": "premultiplied"}],
            base=base, size=[1, 1], protect=np.ones((1, 1), bool), keep_base_alpha=True)
        self.assertEqual(layout["layers"][0]["opacity"], .5)
        with zipfile.ZipFile(archive) as zipped:
            root = ET.fromstring(zipped.read("stack.xml"))
            self.assertEqual(root.attrib[compose.EXT + "keep_base_alpha"], "true")
            self.assertEqual(root.attrib[compose.EXT + "protect"], "data/00-protect.png")
            normal, background = list(root.iter("layer"))
            self.assertEqual(normal.attrib["src"], "data/01.png")
            self.assertEqual(normal.attrib[compose.EXT + "source"], "data/01-source.png")
            self.assertEqual(normal.attrib[compose.EXT + "alpha"], "premultiplied")
            self.assertEqual((background.attrib["name"], background.attrib["opacity"], background.attrib[compose.EXT + "base"]),
                             ("base", "1.0", "true"))
        out = self.root / "split"
        folder = compose.unpack_ora(archive, out, keep_source_modes=True)
        self.assertEqual(folder, out / "layers")
        with Image.open(folder / "01.png") as output:
            self.assertEqual((output.mode, output.getpixel((0, 0))), ("L", 128))
        expected = {"max_error_rgba": [0, 0, 0, 0], "offsets": [[0, 0]]}
        self.assertEqual((out / "roundtrip.json").read_text(), json.dumps(expected, indent=2) + "\n")
        unpacked_layout = json.loads((out / "layout.json").read_text())
        self.assertEqual((unpacked_layout["base"], unpacked_layout["protect"]), ("base.png", "protect.png"))
        indexed = self.root / "indexed"
        with patch.object(compose, "_export_indexed_layers") as export:
            self.assertEqual(compose.run_legacy_layers({"input": archive, "indexed": {}}, indexed, Path), indexed / "layers")
        self.assertEqual(export.call_args.args[1], indexed)
        self.assertEqual(export.call_args.args[3:], ([indexed / "layers/01.png"], [1, 1]))
        self.assertEqual(compose.re_split(archive)["layers"][0]["visible_pixels"], 0)
        implicit = self.root / "implicit.ora"
        self.archive(archive, implicit, change=lambda node: node.find("stack/stack").attrib.pop("isolation"))
        self.assertEqual(compose.unpack_ora(implicit, self.root / "implicit").name, "layers")

        for name, change, merged, message in (
            ("empty-width", lambda node: node.set("w", "0"), None, "OpenRaster canvas dimensions"),
            ("bad-mode", lambda node: next(node.iter("layer")).set("composite-op", "unsupported"), None,
             "^Unsupported OpenRaster composite-op unsupported$"),
            ("wrong-size", None, solid((5, 6, 7, 8), (2, 1)), "^Merged image dimensions differ from canvas$"),
        ):
            with self.subTest(name=name):
                bad = self.root / f"{name}.ora"
                self.archive(archive, bad, change=change, merged=merged)
                with self.assertRaisesRegex(ValueError, message):
                    compose.unpack_ora(bad, self.root / name)

    def test_sheet_pixels_and_alignment_guides(self):
        path = self.root / "sheet.png"
        transparent = solid((0, 0, 0, 0), (16, 12))
        asset = solid((102, 3, 219, 255), (2, 4))
        self.assertEqual(compose.assemble_sheet([("A", transparent), ("B", asset), ("C", asset)],
                                                path, columns=2, ground_y_px=9, figure_height_px=6), path)
        with Image.open(path) as sheet:
            self.assertEqual(sheet.size, (56, 104))
            self.assertEqual(sheet.getpixel((0, 0)), (234, 236, 240))
            self.assertEqual(sheet.getpixel((0, 103)), (234, 236, 240))
            self.assertEqual(sheet.getpixel((8, 36)), (247, 248, 250))
            self.assertEqual(sheet.getpixel((8, 39)), (215, 220, 228))
            self.assertEqual(sheet.getpixel((8, 45)), (205, 212, 222))
            self.assertEqual(sheet.getpixel((39, 40)), (102, 3, 219))
        original_text = ImageDraw.ImageDraw.text
        labels = []

        def record_label(draw, xy, text, *args, **kwargs):
            labels.append((xy, text, kwargs.get("fill")))
            return original_text(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", record_label):
            compose.assemble_sheet([("A", transparent)], path)
        self.assertEqual(labels, [((16, 15), "A", (245, 247, 250, 255))])
        with self.assertRaisesRegex(ValueError, "^cannot assemble an empty sheet$"):
            compose.assemble_sheet([], path)

        source = self.root / "source.png"
        solid((3, 40, 100, 255), (40, 100)).save(source)
        guides = {"eye": .5, "hips": .25}
        spec = {"defaults": {"figure_scale": .4, "ground_ratio": .8}}
        labels.clear()
        with patch.object(ImageDraw.ImageDraw, "text", record_label):
            compose.guide_sheet([("A", source)], guides, (40, 100), spec, path)
        self.assertEqual(labels[:2], [((4, 76.0), "eye", (200, 30, 30, 255)),
                                      ((4, 86.0), "hips", (200, 30, 30, 255))])
        with Image.open(path) as sheet:
            self.assertEqual(sheet.size, (40, 128))
            self.assertEqual(sheet.getpixel((39, 88)), (255, 64, 64))
            self.assertEqual(sheet.getpixel((39, 98)), (64, 120, 255))
            self.assertEqual(sheet.getpixel((39, 108)), (0, 0, 0))
            self.assertEqual(sheet.getpixel((0, 108)), (0, 0, 0))
            self.assertEqual(sheet.getpixel((39, 27)), (250, 250, 250))

    def test_layout_uses_paths_relative_to_its_document(self):
        td = self.root / "source"
        td.mkdir()
        path = td / "layout.json"
        path.write_text(json.dumps({"size": [1, 1], "layers": [{"image": "pixel.png", "at": [0, 0]}]}))
        solid((8, 7, 6, 255)).save(td / "pixel.png")
        out = self.root / "out"
        out.mkdir()
        result = compose.run_legacy_layers({"input": path}, out, Path)
        self.assertEqual(result, out / "layers.ora")
        with zipfile.ZipFile(result) as archive, Image.open(BytesIO(archive.read("mergedimage.png"))) as image:
            self.assertEqual(image.getpixel((0, 0)), (8, 7, 6, 255))
        path.write_text(json.dumps({"size": [1, 1], "layers": [{"image": "../pixel.png"}]}))
        with self.assertRaisesRegex(ValueError, "^layer path outside layout folder$"):
            compose.run_legacy_layers({"input": path}, out, Path)

    def test_write_can_omit_the_openraster_archive(self):
        path, archive, _ = compose.write_composition(self.root, [solid((17, 23, 44, 255))], write_ora=False)
        self.assertIsNone(archive)
        self.assertEqual(path, self.root / "composite.png")
        self.assertFalse((self.root / "layers.ora").exists())
